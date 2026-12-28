"""Opt-in EP16 integer MegaMoE API.

Importing this module selects the INT8xINT4 buffer and forward entry points.
The existing ``deep_ep_experimental.megamoe`` API remains available for its
original FP8 paths.
"""

import threading

from deep_ep._native import npu_api
from deep_ep._runtime import integer, warn_unclosed
from ._runtime import _MegaRuntime
from .int4_runtime import EagerRuntime, TRACE_SHAPE, check_batch, check_config, int8_int4_mega_moe, preflight
from .int4_urma import UrmaKernels, UrmaPlan, symmetric_bytes
from .int4_weights import IntWeightSpec, prepare_int8_int4_weights
from .validation import collective_check

__all__ = ["SymmBuffer", "IntWeightSpec", "prepare_int8_int4_weights", "int8_int4_mega_moe"]


class SymmBuffer:
    """管理一组固定地址的 EP16 输入、每个批量的执行计划和对称通信窗口。"""

    mma_type = "int8xint4"

    def __init__(
        self,
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        *,
        mma_type="int8xint4",
        quant_spec,
        schedule="eager",
        timeout=120,
    ):
        """各卡先确认形状与权重布局一致，再分配输入和编译内核，最后建立通信。"""
        import torch
        import torch.distributed as dist

        # 1. 先在本卡检查维度、量化规格和调度方式，再由 collective_check 汇总错误并比对各卡配置。
        # 各卡按同一套参数计算通信地址，专家数或容量不一致会让收发双方算出不同的偏移。
        if not isinstance(group, dist.ProcessGroup):
            raise TypeError("INT8xINT4 requires an HCCL ProcessGroup")
        shape = (num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden)
        error = None
        try:
            if mma_type != self.mma_type:
                raise ValueError("Use int8xint4 with the integer buffer")
            integer("timeout", timeout, 1, 300)
            if schedule is None:
                schedule = "eager"
            if any(type(value) is not int for value in shape):
                raise TypeError("Integer MegaMoE dimensions must be integers")
            check_config(group, *shape, quant_spec, schedule)
        except (TypeError, ValueError, RuntimeError) as failure:
            error = str(failure)
        signature = (shape, schedule, tuple(vars(s) for s in quant_spec), timeout) if error is None else None
        collective_check(group, "integer configuration", error, signature)

        self.group = group
        self.num_experts, self.num_max_tokens_per_rank, self.num_topk, self.hidden, self.intermediate_hidden = shape
        self.schedule = schedule
        self.quant_spec = quant_spec
        self._lock = threading.RLock()
        self._runtime = None
        self._plan = self._plan_bs = None
        self._plans_by_bs = {}
        self._last_integer_backend = ""
        # static 和 urma 使用下方的 SHMEM 初始化流程，其余调度通过 HCCL 交换数据。
        self._session_backend = "urma" if schedule in ("urma", "static") else "hccl"
        try:
            self._device = torch.device(f"npu:{npu_api().current_device()}")
            # 2. 按单卡最大 token 数预分配本地输入，前向只读取当前 BS 对应的行。
            # x 和 x_sf 分别保存 INT8 激活和逐行缩放系数，两个 TopK 张量保存专家编号和路由权重。
            rows = num_max_tokens_per_rank
            self.x = torch.empty((rows, hidden), dtype=torch.int8, device=self._device)
            self.x_sf = torch.empty((rows,), dtype=torch.float32, device=self._device)
            self.topk_idx = torch.empty((rows, num_topk), dtype=torch.int32, device=self._device)
            self.topk_weights = torch.empty_like(self.topk_idx, dtype=torch.float32)
            group_k = quant_spec[0].group_k
            if self._session_backend == "urma":
                # 3. 按权重分组大小编译或加载设备库，绑定 Python 调用的 C 函数入口。
                # static 使用融合内核，urma 使用分步执行的内核。
                kernels = UrmaKernels(fused=schedule == "static", group_k=group_k)
                # 4. 按最大批量计算对称窗口的字节数，覆盖握手信号、专家前缀表、分发区和回传区。
                # 不同 BS 共用同一窗口，切换批量时仍能按固定边界找到回传区。
                capacity = symmetric_bytes(rows, hidden, num_experts)
            else:
                runtime = EagerRuntime(npu_api().current_stream(self._device), schedule, group_k)
        except Exception as failure:
            error = str(failure)
        # 任一卡分配输入或加载内核失败时，各卡一起退出，避免其余卡进入建链流程后一直等待。
        collective_check(group, "integer kernel preparation", error)
        if self._session_backend == "urma":
            # 5. 由 _MegaRuntime 按上面的容量建立 SHMEM 对称窗口，供各个 BS 的执行计划复用。
            # 默认专用队列模式下，urma_int4 为每个对端申请三条 UDMA 队列，分开处理回传和输入预取。
            runtime = _MegaRuntime(group, capacity, timeout, backend="urma_int4")
            runtime.kernels = kernels
            runtime.trace_kernels = None
        self._runtime = runtime

    @staticmethod
    def _stream_is_capturing():
        """检查调用方是否正在捕获 ACLGraph，避免在捕获期间执行同步校验。"""
        return bool(getattr(npu_api(), "is_current_stream_capturing", lambda: False)())

    def prepare(self, bs):
        """按实际 BS 复用执行计划，让所有对端采用相同的分发协议。"""
        with self._lock:
            self._runtime.ensure_alive()
            error = None
            try:
                check_batch(bs, self.num_max_tokens_per_rank, schedule=self.schedule)
            except ValueError as failure:
                error = str(failure)
            collective_check(self.group, "prepare", error, bs)
            if self._session_backend == "urma":
                plan = self._plans_by_bs.get(bs)
                try:
                    if plan is None:
                        plan = UrmaPlan(self, bs)
                except Exception as failure:
                    error = str(failure)
                collective_check(self.group, "integer URMA plan", error, None if error else plan.hybrid)
                self._plans_by_bs[bs] = self._plan = plan
            self._plan_bs = bs
            return self

    def validate_inputs(self, bs, *, x=None):
        """在计时区外检查输入、路由和比例，并跨卡报告错误。"""
        with self._lock:
            preflight(self, bs, x)

    @property
    def last_launched_backend(self):
        """返回上一次前向选择的计算和通信路径，供调用方核对。"""
        return self._last_integer_backend

    @property
    def symmetric_buffer_bytes(self):
        """报告该后端为所有批量预留的对称窗口字节数。"""
        self._runtime.ensure_alive()
        return self._runtime.native.capacity if self._session_backend == "urma" else 0

    @property
    def timer_enabled(self):
        """判断所选调度是否支持逐核流水打点。"""
        return self.schedule == "static"

    def allocate_timer(self, *, bs=None):
        """为一次独立的打点调用分配清零后的设备记录区。"""
        import torch

        self._runtime.ensure_alive()
        if not self.timer_enabled:
            raise RuntimeError("INT8xINT4 tracing requires schedule='static'")
        if bs is not None:
            check_batch(bs, self.num_max_tokens_per_rank, schedule=self.schedule)
        return torch.zeros(TRACE_SHAPE, dtype=torch.int64, device=self._device)

    def destroy(self):
        """等调用方的图执行完毕，再集体释放对称区和各批量保留的张量。"""
        with self._lock:
            if self._runtime.closed:
                return
            if self._session_backend == "urma":
                npu_api().synchronize(self._device)
            self._runtime.close()
            self._plans_by_bs.clear()
            self._plan = self._plan_bs = None
            self.x = self.x_sf = self.topk_idx = self.topk_weights = None

    def __del__(self):
        """提醒调用方在所有 rank 显式结束通信，避免析构时隐式进入集合操作。"""
        warn_unclosed(self)
