# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""One internal MegaMoE resource owner for MTE and URMA backends."""

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from deep_ep._runtime import Runtime


class _MegaRuntime(Runtime):
    _megamoe = True

    def __init__(self, group, capacity, timeout=120, *, backend="mte"):
        self._megamoe_backend = backend
        self._ranks_per_node = 16 if backend == "ep32" else 0
        super().__init__(group, capacity, timeout)


TRACE_DETAIL = os.getenv("DEEPEP_LIQUID_TRACE_DETAIL") == "1"
FIXPIPE_MODES = {"0": 0, "1": 1, "joint": 2}


# 按打点开关和权重分组编译静态设备内核。
# 缓存键覆盖源码和编译选项，文件锁避免多卡同时发布同一个库。
def _int4_forward(*, trace=False, group_k=256, fixpipe="0"):
    import deep_ep

    relative = Path("kernels/mega_moe_urma/int8_int4/liquid.hpp")
    header = Path(__file__).resolve().parents[3] / "csrc" / relative
    if not header.is_file():
        header = Path(deep_ep.__file__).resolve().parent / "_kernel_src/megamoe/urma" / relative
    compiler = shutil.which("bisheng")
    if not compiler:
        raise RuntimeError("LiquidQuant requires bisheng in PATH")
    flags = ["--npu-arch=dav-3510", "-O2", "-ffp-contract=off", "-fPIC", "-shared"]
    if group_k not in (64, 256):
        raise ValueError("LiquidQuant requires groups of 64 or 256")
    flags.append(f"-DDEEPEP_LIQUID_GROUP_K={group_k}")
    flags.append(f"-DDEEPEP_EP16_FIXPIPE_MODE={FIXPIPE_MODES[fixpipe]}")
    source_headers = [header, header.with_name("liquid_gmm.hpp"), header.with_name("exchange.hpp")]
    inputs = [*source_headers, header.with_name("liquid_trace.hpp")]
    if trace:
        flags.append("-DDEEPEP_LIQUID_TRACE=1")
        if TRACE_DETAIL:
            flags.append("-DDEEPEP_LIQUID_TRACE_DETAIL=1")
    # 静态路径把两层计算和跨卡收发一起编译，按分组规格加入短包实现。
    flags.append(f"-I{header.parents[3]}")
    sdk = Path(deep_ep.__file__).resolve().parent
    shmem = sdk / "_kernel_src/shmem"
    inputs.extend([sdk / "_build_info.json", header.parent.parent / "mega_moe_urma_tiling.hpp"])
    inputs.extend(sorted((header.parent.parent / "common").glob("*.hpp")))
    if group_k == 64:
        inputs.append(header.with_name("short_packets.hpp"))
    include = [shmem / "include", shmem / "src", shmem / "src/device", shmem / "src/device_simt"]
    flags.extend(f"-I{folder}" for folder in include)
    flags.extend(["-std=c++17", "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=1", "-DDEEPEP_MEGAMOE_URMA=1"])
    version = subprocess.check_output([compiler, "--version"])
    identity = (os.path.realpath(compiler), flags, os.getenv("ASCEND_HOME_PATH"), "liquid_forward")
    key = hashlib.sha256(b"".join(path.read_bytes() for path in inputs) + version + repr(identity).encode()).hexdigest()
    cache = Path(os.getenv("DEEPEP_MEGAMOE_INT4_CACHE", "~/.cache/deep_ep/int4")).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"liquid-{key}.so"
    if not target.is_file():
        # 同一时刻只有一个进程编译，临时文件完整写入后再发布。
        import fcntl

        with (cache / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                with tempfile.TemporaryDirectory(dir=cache) as scratch:
                    source = Path(scratch) / "liquid.asc"
                    source.write_text("".join(f'#include "{item.name}"\n' for item in source_headers))
                    library = source.with_suffix(".so")
                    # 只导出完整前向，内部设备任务由主机统一编排。
                    exports = Path(scratch) / "forward.map"
                    exports.write_text("{ global: liquid_forward; local: *; };")
                    subprocess.run(
                        [compiler, *flags, f"-Wl,--version-script={exports}", "-I", str(header.parent), str(source), "-o", str(library)],
                        cwd=scratch,
                        check=True,
                    )
                    library.replace(target)
    forward = ctypes.CDLL(str(target)).liquid_forward
    # 流、对称区、工作区，输入和路由，两层参数，输出和统计，以及本次调度信息。
    forward.argtypes = [ctypes.c_void_p] * 17 + [ctypes.c_int] * 5
    if trace:
        forward.argtypes = [*forward.argtypes, ctypes.c_void_p]
    forward.restype = None
    return forward


# 计时区按阶段、物理核和每核记录数排布，普通计时与详细计时共用同一前向入口。
INT4_TRACE_SHAPE = (24 if TRACE_DETAIL else 12, 84, 192)


class _Int4Workspace(ctypes.Structure):
    """与 C++ ForwardWorkspace 配对。缓冲区持有张量，图回放只需要其中的设备地址。"""

    _fields_ = [(name, ctypes.c_void_p) for name in (
        "inverse", "ends", "packed", "packed_scale", "groups", "index", "expert_ids", "completion",
        "rx", "rx_scale", "tx", "tx_scale", "activation", "activation_scale", "dot",
    )]

    def __init__(self, buf):
        import torch

        super().__init__()
        slots = buf.num_max_tokens_per_rank * buf.num_topk
        rows = 16 * slots
        local = buf.num_experts // 16
        self.group_k = buf.quant_spec[0].group_k
        self.rank = buf.group.rank()
        self.tensors = []

        # 所有批量复用同一组地址。保留各块独立的分配对齐，收发同时进行时不能覆盖输入。
        def reserve(shape, dtype):
            tensor = torch.empty(shape, dtype=dtype, device=buf._device)
            self.tensors.append(tensor)
            return tensor.data_ptr()

        self.inverse = reserve(slots, torch.int32)
        self.ends = reserve(buf.num_experts, torch.int32)
        self.packed = reserve((slots, buf.hidden), torch.int8)
        self.packed_scale = reserve(2 * slots + 16 * 32, torch.float32)
        self.groups = reserve(local + 1, torch.int64)
        # 短包还存储每条命中的逆向映射与权重，最多覆盖每卡 16 个输入。
        self.index = reserve(max(rows, 3 * min(rows, 16 * 16 * 8)), torch.int32)
        self.expert_ids = reserve(rows, torch.int32)
        self.completion = reserve(32, torch.int32)
        self.rx = reserve((rows, buf.hidden), torch.int8)
        # 联合加权使用固定的三段比例区，每段可用 16 位路由编号寻址。
        self.rx_scale = reserve(3 * (1 << 16) if buf.ep16_fixpipe == "joint" else rows, torch.float32)
        self.tx = reserve((rows, buf.hidden), torch.int8)
        self.tx_scale = reserve(rows, torch.float32)
        self.activation = reserve((rows, buf.intermediate_hidden), torch.int8)
        self.activation_scale = reserve(rows, torch.float32)
        self.dot = reserve((rows, buf.hidden), torch.int32)
        self.kernels = {("0", False): _int4_forward(group_k=self.group_k)}
        self.warmed = None

    def forward(self, buf, data, scales, ids, probs, w1, w2, out, stats, timer):
        """检查本次行数与协议，在调用者的流上一次提交全部设备任务。"""
        from deep_ep._native import npu_api
        from .validation import check_int4_forward, collective_check

        npu = npu_api()
        capturing = npu.is_current_stream_capturing()
        error = None
        signature = None
        try:
            bs = check_int4_forward(buf, data, scales, ids, probs, w1, w2, out, stats, timer, capturing)
            # 直接输入 INT8 且每个对端的路由头都放得下时，按组读取并在计算内建表。
            merged = scales is not None and buf._grouped_reads and bs * 8 >= 15 * 32
            mode = buf.ep16_fixpipe if merged else "0"
            tracing = timer is not None
            signature = (bs, scales is None, w1.smooth_hash, w2.smooth_hash, tracing)
            key = (mode, tracing)
            # 先在图外完成编译和列比例转换，任一卡准备失败时其他卡也要在发起通信前退出。
            if capturing:
                if self.warmed != (bs, key, id(w1), id(w2), scales is None):
                    raise RuntimeError("Warm up this INT8xINT4 batch, input mode, weights and timer before capture")
            elif key not in self.kernels:
                self.kernels[key] = _int4_forward(group_k=self.group_k, fixpipe=mode, trace=tracing)
            channels1 = w1.scales if mode == "0" else w1.fixpipe_scales
            channels2 = w2.scales if mode == "0" else w2.fixpipe_scales
            ids32 = ids.int()
        except Exception as failure:
            if capturing:
                raise
            error = str(failure)
        if not capturing:
            collective_check(buf.group, "integer forward", error, signature)
        if capturing:
            # 捕获后的图持有原始地址，直到销毁缓冲区才能释放对应张量和转换后的专家编号。
            for value in (data, scales, ids32, ids, probs, w1, w2, out, stats, timer):
                if value is not None:
                    buf._captured[id(value)] = value
        if buf._log_int4:
            print(f"[MegaMoE rank={self.rank}] BS={bs} G{self.group_k} merged={merged} "
                  f"Fixpipe={mode} trace={tracing} capture={capturing}", flush=True)

        # 设备只接收本次活跃行数，跨卡回传区始终按最大容量寻址。
        trace_args = (timer.data_ptr(),) if tracing else ()
        self.kernels[key](
            npu.current_stream(buf._device).npu_stream, buf._int4_base, ctypes.byref(self),
            data.data_ptr(), scales.data_ptr() if scales is not None else None, ids32.data_ptr(), probs.data_ptr(),
            w1.tiles.data_ptr(), w1.params.data_ptr(), channels1.data_ptr(), w1.smooth.data_ptr(),
            w2.tiles.data_ptr(), w2.params.data_ptr(), channels2.data_ptr(), w2.smooth.data_ptr(),
            out.data_ptr(), stats.data_ptr() if stats is not None else None,
            self.rank, bs, buf.num_max_tokens_per_rank, buf.num_experts // 16, merged, *trace_args,
        )
        if not capturing:
            self.warmed = (bs, key, id(w1), id(w2), scales is None)
        return out, stats
