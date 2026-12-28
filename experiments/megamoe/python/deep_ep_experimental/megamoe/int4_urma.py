"""Static-capacity EP16 plan. Actual peer counts and expert ends stay on device.

The host creates one shape-specific plan and submits device work on the
caller's stream. Route counts, ready epochs, GET ranges, and expert wave
boundaries remain device-resident during a forward call.
"""

from __future__ import annotations

import ctypes
import os
import sys

from .int4_native import LiquidKernels

PACKET_MAX_BS = 16


# 根据容量、隐藏维和专家数计算各卡必须一致的收发窗口大小。
def symmetric_bytes(capacity, hidden, experts, route_weights=False):
    # Handshake slots, source prefixes, 16 dispatch segments and one return segment.
    size = 4096 + 16 * experts * 4 + 17 * capacity * 8 * (hidden + 4)
    if route_weights:
        size += 16 * capacity * 8 * 4
    # Direct short returns align the FP32 scale and next W4A8 packet independently.
    if hidden == 3840 and experts == 384:
        size += 28 * min(capacity, PACKET_MAX_BS) * 8
    alignment = 2 << 20
    return (size + alignment - 1) // alignment * alignment


class UrmaKernels(LiquidKernels):
    # Used by cross-checkout benchmark drivers to select the matching reference.
    packet_batch_sizes = range(1, PACKET_MAX_BS + 1)

    # 验收脚本据此选择与融合计算对应的精度参考。
    fused = True

    def __init__(self, *, fused=True, trace=False, group_k=256, fixpipe="0"):
        if not fused:
            raise ValueError("INT8xINT4 only supports static kernels")
        super().__init__(trace=trace, group_k=group_k, fixpipe=fixpipe)
        for func, pointers, integers in (
            (self.lib.liquid_send, 5, 6),
            (self.lib.liquid_map, 11, 6),
            (self.lib.liquid_move, 9, 5),
        ):
            func.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers
            func.restype = None
        if group_k == 64:
            self.lib.liquid_short_input_quant.argtypes = list(self.lib.liquid_static_quant.argtypes)
            self.lib.liquid_short_input_quant.restype = None
            self.lib.liquid_short_forward.argtypes = [ctypes.c_void_p] * 24 + [ctypes.c_int] * 3
            self.lib.liquid_short_forward.restype = None
        self.lib.liquid_standalone_slots.argtypes = [ctypes.c_int]
        self.lib.liquid_standalone_slots.restype = ctypes.c_int
        self.lib.liquid_gmm_activation.argtypes = [ctypes.c_void_p] * 23 + [ctypes.c_int] * 6
        self.lib.liquid_gmm_activation.restype = None
        self.lib.liquid_route_pack.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3
        self.lib.liquid_route_pack.restype = None
        self.lib.liquid_route_pack_int8.argtypes = [
            *self.lib.liquid_route_pack.argtypes,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.liquid_route_pack_int8.restype = None
        self.lib.liquid_return.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6
        self.lib.liquid_return.restype = None
        self.lib.liquid_combine_return.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_int] * 6
        self.lib.liquid_combine_return.restype = None
        self.lib.liquid_combine.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5
        self.lib.liquid_combine.restype = None
        if trace:
            for function in (
                *((self.lib.liquid_short_forward,) if group_k == 64 else ()),
                self.lib.liquid_route_pack,
                self.lib.liquid_route_pack_int8,
                self.lib.liquid_send,
                self.lib.liquid_map,
                self.lib.liquid_move,
                self.lib.liquid_return,
                self.lib.liquid_gmm_activation,
                self.lib.liquid_combine,
                self.lib.liquid_combine_return,
            ):
                function.argtypes = [*function.argtypes, ctypes.c_void_p]


class UrmaPlan:
    """Single-stream plan. Graphs retain their own tensor arguments until buffer teardown."""

    # 将当前 BS 绑定到对称窗口，确定短包、独立计算和分组 GET 的适用条件。
    def __init__(self, buf, bs):
        from deep_ep._native import require_native

        self.bs = bs
        self.local = buf.num_experts // 16
        # Active strides within the two regions, fixed boundary across graph replays.
        self.wire = (buf.group.rank(), bs * 8, buf.hidden, self.local, buf.num_max_tokens_per_rank * 8)
        log_rank = os.getenv("DEEPEP_MEGAMOE_LOG_RANK")
        self._log_enabled = os.getenv("DEEPEP_MEGAMOE_RUN_LOG") == "1" and log_rank in (None, str(self.wire[0]))
        self.kernels = buf._runtime.kernels
        # 按批读取远端输入时，每个对端要有独立的发送队列。
        # Fifteen peer headers (32 words each) share the sixteenth scale stripe.
        self.hybrid = (
            bs * 8 >= 15 * 32
            and self.local == 24
            and os.getenv("DEEPEP_MEGAMOE_RESOURCE_MODE") != "elastic"
        )
        # 小批量或弹性资源模式使用原来的收发格式。
        self.fixpipe = buf.ep16_fixpipe if self.hybrid and buf.quant_spec[0].group_k == 64 else "0"
        self.fixpipe_kernels = buf._runtime.fixpipe_kernels
        self.small = bs * 8 <= self.kernels.lib.liquid_standalone_slots(self.local)
        self.base = require_native("integer URMA").megamoe_workspace_address(buf._runtime.native)
        self.device = buf._device
        self.warm_inputs = None
        self.graph_inputs = []

    def prepare_fixpipe(self, weights, *, trace):
        """在各卡统一检查前加载设备库和两层列比例，让编译失败的卡也能通知对端。"""
        if trace not in self.fixpipe_kernels:
            self.fixpipe_kernels[trace] = UrmaKernels(group_k=64, fixpipe=self.fixpipe, trace=trace)
        # 同一组权重只转换一次，后续批量和图回放复用相同的地址。
        for layer in (weights.w1, weights.w2):
            _ = layer.fixpipe_scales

    def _log(self, message, *args):
        """记录主机侧调度。只使用已有的元数据，避免回读设备张量或等待 NPU 完成。"""
        if self._log_enabled:
            prefix = f"[UrmaPlan.run rank={self.wire[0]} BS={self.bs}]"
            print(prefix, message % args, file=sys.stderr, flush=True)

    # 将短批输入和路由交给融合内核，由接收卡合并本卡命中后再按卡序归并。
    def _short_packets(self, buf, kernels, weights, ids, x, y, stats, trace_args):
        import torch

        rank, slots, width, local, capacity = self.wire
        if x is None:
            self._log("短包输入 复用 INT8 激活和逐 token FP32 比例")
            data, scale = buf.x[: self.bs], buf.x_sf[: self.bs]
        else:
            self._log("短包输入 通过 kernels.quantize 提交 liquid_short_input_quant，将 BF16 平滑量化为 INT8")
            data, scale = kernels.quantize(x, weights.w1.smooth, trace_args=trace_args, g64_dispatch=True)
        rows = 16 * slots
        ends = torch.empty(local, dtype=torch.int64, device=self.device)
        # Forward slot descriptor, inverse row and (BS > 1) cached per-hit weight bits.
        map_words = (3 if self.bs > 1 else 2) * rows
        index = torch.empty(map_words, dtype=torch.int32, device=self.device)
        experts = torch.empty(rows, dtype=torch.int32, device=self.device)
        completion = index.new_empty(32)
        rx = data.new_empty((rows, width))
        sx = scale.new_empty(rows)
        activation = data.new_empty((rows, buf.intermediate_hidden))
        ratios = scale.new_empty(rows)
        dot = index.new_empty((rows, width))
        self._log("提交 liquid_short_forward，融合分发、两层投影、卡内加权和跨卡规约，映射表长度=%d", map_words)
        stream = torch.npu.current_stream(self.device).npu_stream
        kernels.lib.liquid_short_forward(
            stream,
            rx.data_ptr(),
            weights.w1.tiles.data_ptr(),
            weights.w1.params.data_ptr(),
            ends.data_ptr(),
            dot.data_ptr(),
            weights.w1.scales.data_ptr(),
            sx.data_ptr(),
            experts.data_ptr(),
            weights.w2.smooth.data_ptr(),
            activation.data_ptr(),
            ratios.data_ptr(),
            completion.data_ptr(),
            self.base,
            data.data_ptr(),
            scale.data_ptr(),
            stats.data_ptr() if stats is not None else None,
            index.data_ptr(),
            weights.w2.tiles.data_ptr(),
            weights.w2.params.data_ptr(),
            weights.w2.scales.data_ptr(),
            ids.data_ptr(),
            buf.topk_weights.data_ptr(),
            y.data_ptr(),
            rank,
            slots,
            capacity,
            *trace_args,
        )
        self._log("短包前向已提交，输出 BF16")

    # 编排路由、分发、两层投影、回传和规约。
    def run(self, buf, weights, x, y, stats, *, timer=None):
        import torch

        rank, slots, width, local, capacity = self.wire
        rows = 16 * slots
        use_fixpipe = x is None and self.fixpipe != "0"
        if use_fixpipe:
            kernels = self.fixpipe_kernels[timer is not None]
        else:
            kernels = self.kernels if timer is None else buf._runtime.trace_kernels
        trace_args = () if timer is None else (timer.data_ptr(),)
        if self._log_enabled:
            self._log(
                "开始调度 schedule=%s 输入=%s TopK编号=%s H=%d I=%d 本卡专家=%d G%d "
                "路由槽位=%d 最大槽位=%d 接收行上限=%d hybrid=%s small=%s 打点=%s 专家统计=%s",
                buf.schedule,
                "INT8" if x is None else "BF16",
                buf.topk_idx.dtype,
                width,
                buf.intermediate_hidden,
                local,
                weights.w1.spec.group_k,
                slots,
                capacity,
                rows,
                self.hybrid,
                self.small,
                timer is not None,
                stats is not None,
            )
        # 专家编号只有 -1 和 0 到 639。融合计算统一用 32 位编号，原本就是 32 位时直接复用。
        ids = buf.topk_idx[: self.bs].flatten().int()
        if local == 24 and self.bs in kernels.packet_batch_sizes and weights.w1.spec.group_k == 64:
            self._log("选择 _short_packets，命中每卡 24 专家、G64、短包批量范围")
            return self._short_packets(buf, kernels, weights, ids, x, y, stats, trace_args)
        lib = kernels.lib

        # Fetch the stream immediately before every direct launch. torch_npu
        # drains pending host tasks when exposing the underlying ACL stream.
        # 在提交通信前获取当前 NPU 流和对称区基址，保证与前序张量操作按序执行。
        def context():
            return torch.npu.current_stream(self.device).npu_stream, self.base

        experts = local * 16
        fuse_smooth = x is not None
        send_in_pack = self.hybrid and not fuse_smooth
        self._log(
            "路由决策 experts=%d fuse_smooth=%s send_in_pack=%s",
            experts,
            fuse_smooth,
            send_in_pack,
        )
        # 只有分组 GET 的 INT8/G64 输入会在分发时携带第二层所需的路由权重。
        use_weight = use_fixpipe and self.fixpipe == "joint"
        up_scales = weights.w1.fixpipe_scales if use_fixpipe else weights.w1.scales
        down_scales = weights.w2.fixpipe_scales if use_fixpipe else weights.w2.scales
        inverse = torch.empty(slots, dtype=torch.int32, device=self.device)
        ends = inverse.new_empty(experts)
        # 浮点输入在打包时量化，整数输入直接使用调用方提供的比例。
        if fuse_smooth:
            self._log("输入处理 将 BF16 平滑量化合入打包")
            data, scales = x, weights.w1.smooth
        else:
            self._log("输入处理 复用缓冲区中的 INT8 激活和逐 token FP32 比例")
            data, scales = buf.x[: self.bs], buf.x_sf[: self.bs]
        # Own stripe in the symmetric inbox doubles as the GET source.
        # Each peer's scale slice starts with a 32-word route header.
        if send_in_pack:
            dispatch_q = self.base + 4096 + 16 * experts * 4 + rank * slots * width
            packed = None, scales.new_empty((2 if use_weight else 1) * slots + 16 * 32)
        else:
            packed = data.new_empty((slots, width), dtype=torch.int8), scales.new_empty(slots)
            dispatch_q = packed[0].data_ptr()
        # 建表时就记下每行的目标位置，直接按这个位置写入数据和比例。
        pack = lib.liquid_route_pack if fuse_smooth else lib.liquid_route_pack_int8
        peer_args = () if fuse_smooth else (self.base if send_in_pack else None, rank, buf.topk_weights.data_ptr())
        if self._log_enabled:
            self._log("提交 %s，融合路由建表和打包，内核负责首批分发=%s", pack.__name__, send_in_pack)
        pack(
            torch.npu.current_stream(self.device).npu_stream,
            ids.data_ptr(),
            inverse.data_ptr(),
            ends.data_ptr(),
            data.data_ptr(),
            scales.data_ptr(),
            dispatch_q,
            packed[1].data_ptr(),
            experts,
            slots,
            width,
            *peer_args,
            *trace_args,
        )

        # 按分发或回传方向将整组量化值和比例发送到对应卡。
        def send(pair, returning):
            direction = "Return" if returning else "Dispatch"
            self._log("提交 liquid_send，方向=%s", direction)
            lib.liquid_send(
                *context(), ends.data_ptr(), pair[0].data_ptr(), pair[1].data_ptr(), *self.wire, returning, *trace_args
            )

        # 首批输入已随打包发出时，接收端会在计算过程中继续收集后面的行。
        if not send_in_pack:
            send(packed, False)
        # The fused large-batch map appends the common dispatch boundary.
        group_count = local + int(not self.small)
        groups = torch.empty(group_count, device=self.device, dtype=torch.int64)
        index = torch.empty(rows, device=self.device, dtype=torch.int32)
        row_experts = torch.empty_like(index)
        # Each map warp copies a single source/expert run. Longer hot runs
        # benefit from the row-parallel gather even on the standalone path.
        gather_in_map = self.bs <= 8
        outputs = (None, None)
        gather_in_mix = not self.small
        self._log(
            "接收决策 Map=%s gather_in_map=%s gather_in_mix=%s 专家边界表长度=%d",
            "融合到 MIX" if send_in_pack else "独立提交",
            gather_in_map,
            gather_in_mix,
            group_count,
        )
        # 建表时直接取数的小批量计算需要一块额外空间，记录第一层的哪些行已经算完。
        completion = index.new_empty((1, 32)) if gather_in_map else None
        rx_q = torch.empty((rows, width), dtype=torch.int8, device=self.device)
        if use_weight:
            # 输入比例、激活比例、路由权重共用一块连续空间，偏移以路由编码容量为准。
            max_routes = 1 << 16
            scale_storage = packed[1].new_empty(3 * max_routes)
            rx_s = scale_storage[:rows]
        else:
            rx_s = packed[1].new_empty(rows)
        if gather_in_map:
            outputs = rx_q.data_ptr(), rx_s.data_ptr()
        stats_ptr = None if stats is None else stats.data_ptr()
        # ``send_in_pack`` means the fused MIX kernel consumes the published
        # metadata directly. Separate Map/Gather launches serve other plans.
        if not send_in_pack:
            self._log("提交 liquid_map，建立接收行到本地专家和回传位置的映射")
            lib.liquid_map(
                *context(),
                ends.data_ptr(),
                groups.data_ptr(),
                index.data_ptr(),
                row_experts.data_ptr(),
                stats_ptr,
                dispatch_q,
                packed[1].data_ptr(),
                *outputs,
                *self.wire,
                False,
                *trace_args,
            )
        if gather_in_mix or gather_in_map:
            # Outbound peer slots may alias still-live FC1 inputs in expert
            # order. Keep them separate until the final per-peer Quiet.
            tx = torch.empty_like(rx_q), torch.empty_like(rx_s)
            intermediate = buf.intermediate_hidden
            qa = rx_q.new_empty((rows, intermediate))
            sa = scale_storage[max_routes : max_routes + rows] if use_weight else torch.empty_like(rx_s)
            # Both shapes have H >= 2I. FC2 reuses FC1 rows after SwiGLU reads them.
            dot = index.new_empty((rows, width))
            self._log("提交 liquid_gmm_activation，FC1 → SwiGLU → FC2，融合 Map 和分段 GET=%s", send_in_pack)
            lib.liquid_gmm_activation(
                torch.npu.current_stream(self.device).npu_stream,
                rx_q.data_ptr(),
                weights.w1.tiles.data_ptr(),
                weights.w1.params.data_ptr(),
                groups.data_ptr(),
                dot.data_ptr(),
                up_scales.data_ptr(),
                rx_s.data_ptr(),
                row_experts.data_ptr(),
                weights.w2.smooth.data_ptr(),
                qa.data_ptr(),
                sa.data_ptr(),
                completion.data_ptr() if gather_in_map else stats_ptr,
                self.base,
                ends.data_ptr(),
                dispatch_q,
                packed[1].data_ptr(),
                tx[0].data_ptr(),
                tx[1].data_ptr(),
                index.data_ptr(),
                weights.w2.tiles.data_ptr(),
                weights.w2.params.data_ptr(),
                down_scales.data_ptr(),
                *self.wire,
                send_in_pack,
                *trace_args,
            )
            del completion
            if gather_in_map:
                send(tx, True)
            elif send_in_pack:
                # The large hybrid path quantizes and returns rows by wave.
                # Its return sender and deterministic TopK combine share one
                # kernel so completed prefixes can be reduced immediately.
                self._log("提交 liquid_combine_return，衔接分波回传并按 TopK 槽位顺序规约")
                lib.liquid_combine_return(
                    *context(),
                    dot.data_ptr(),
                    down_scales.data_ptr(),
                    sa.data_ptr(),
                    row_experts.data_ptr(),
                    groups.data_ptr(),
                    index.data_ptr(),
                    tx[0].data_ptr(),
                    tx[1].data_ptr(),
                    inverse.data_ptr(),
                    ends.data_ptr(),
                    buf.topk_weights.data_ptr(),
                    y.data_ptr(),
                    ids.data_ptr(),
                    *self.wire,
                    send_in_pack,
                    *trace_args,
                )
                self._log("融合前向已提交，输出 BF16")
                return
            else:
                self._log("提交 liquid_return，逐行量化并回传 FC2 结果")
                lib.liquid_return(
                    *context(),
                    dot.data_ptr(),
                    down_scales.data_ptr(),
                    sa.data_ptr(),
                    row_experts.data_ptr(),
                    groups.data_ptr(),
                    index.data_ptr(),
                    tx[0].data_ptr(),
                    tx[1].data_ptr(),
                    *self.wire,
                    send_in_pack,
                    *trace_args,
                )
        else:
            # case4 的 BS 9～80 和 case3 G256 的 BS 9～24 需要先单独收集输入，再按专家算两层。
            self._log("提交 liquid_move，按专家顺序整理输入和比例")
            lib.liquid_move(
                *context(),
                dispatch_q,
                packed[1].data_ptr(),
                rx_q.data_ptr(),
                rx_s.data_ptr(),
                ends.data_ptr(),
                groups.data_ptr(),
                index.data_ptr(),
                *self.wire,
                *trace_args,
            )
            self._log("调用 kernels.project_experts，依次提交两层计算")
            tx = kernels.project_experts(
                rx_q, rx_s, groups, row_experts, weights, destinations=index, trace_args=trace_args
            )
            send(tx, True)
        self._log("提交 liquid_combine，按原始 TopK 位置加权规约")
        lib.liquid_combine(
            *context(),
            tx[0].data_ptr(),
            tx[1].data_ptr(),
            inverse.data_ptr(),
            ends.data_ptr(),
            buf.topk_weights.data_ptr(),
            y.data_ptr(),
            *self.wire,
            *trace_args,
        )
        self._log("前向已提交，输出 BF16")


# 选择当前批次已准备的 URMA 执行计划，管理捕获期间需要保留的资源。
def forward(buf, y, weights, x, stats, *, timer=None):
    from .int4_runtime import preflight

    capturing = buf._stream_is_capturing()
    bs = buf._plan_bs
    preflight(buf, bs, x, outputs=(y, weights, stats), timer=timer, capturing=capturing)
    plan = buf._plan
    current = (weights, x, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights, timer)
    if capturing:
        if plan is None or plan.warm_inputs is None:
            raise RuntimeError("Warm up the integer URMA plan with the capture arguments first")
        if any(a is not b for a, b in zip(plan.warm_inputs, current)):
            raise ValueError("Changed URMA capture inputs require another warm-up")
        plan.graph_inputs.append((*current, y, stats))
    plan.run(buf, weights, x, y, stats, timer=timer)
    if not capturing:
        plan.warm_inputs = current
    buf._last_integer_backend = "urma_static"
