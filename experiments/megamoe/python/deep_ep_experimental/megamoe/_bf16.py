# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""BF16 validation, collective execution and per-call autograd state."""

from ctypes import c_float
from dataclasses import dataclass
import math

import torch
from ._autograd import BF16Function

from ascend_deepep._native import require_native
from ascend_deepep._runtime import integer


@dataclass(frozen=True)
class Call:
    max_recv: int
    limit: float
    save_type: str
    weight_grad_out: tuple = ()
    fp32_weight_grad: bool = True


_KIMI_SITU_BETA_GATE_DEFAULT = 4.0
_KIMI_SITU_BETA_UP_DEFAULT = 25.0


def _resolve_activation(activation, clamp):
    """Normalize (activation, activation_clamp) into (name, beta1, beta2).

    SwiGLU keeps the dsv4 hard clamp: clamp is a nonnegative float or None.
    SiTU-GLU (Kimi K3) softcaps both branches with beta * tanh(x / beta):
    clamp is a (beta_gate, beta_up) tuple, beta_gate must be positive, and
    beta_up of None or 0 selects the linear up branch (0.0 sentinel end to
    end). clamp=None defaults to Kimi K3's (4.0, 25.0). A bare float with
    situglu is rejected so the two families cannot be mixed up.
    """
    name = str(activation).strip().lower().replace("-", "").replace("_", "")
    if name not in ("swiglu", "situglu"):
        raise NotImplementedError(f"activation must be 'swiglu' or 'situglu', got {activation!r}")
    if name == "swiglu":
        if isinstance(clamp, (tuple, list)):
            raise TypeError("activation_clamp for swiglu must be a float or None, not a tuple")
        limit = 0.0 if clamp is None else float(clamp)
        if limit < 0 or not math.isfinite(limit) or not math.isfinite(c_float(limit).value):
            raise ValueError("activation_clamp must be a finite nonnegative float or None")
        return name, limit, 0.0
    if isinstance(clamp, (int, float)) and not isinstance(clamp, bool):
        raise TypeError(
            "activation='situglu' requires activation_clamp as a (gate, up) tuple of softcap betas, "
            f"got a float {clamp!r}"
        )
    if clamp is None:
        betas = (_KIMI_SITU_BETA_GATE_DEFAULT, _KIMI_SITU_BETA_UP_DEFAULT)
    else:
        if not isinstance(clamp, (tuple, list)) or len(clamp) != 2:
            raise ValueError(f"activation_clamp for situglu must be (beta_gate, beta_up), got {clamp!r}")
        betas = (
            _KIMI_SITU_BETA_GATE_DEFAULT if clamp[0] is None else float(clamp[0]),
            0.0 if clamp[1] is None else float(clamp[1]),
        )
    if betas[0] <= 0:
        raise ValueError(f"activation_clamp[0] (beta_gate) must be positive, got {betas[0]!r}")
    if betas[1] < 0:
        raise ValueError(f"activation_clamp[1] (beta_up) must be None/0 (linear up) or positive, got {betas[1]!r}")
    if not all(math.isfinite(v) and math.isfinite(c_float(v).value) for v in betas):
        raise ValueError("activation_clamp betas must be finite and representable as float32")
    return name, betas[0], betas[1]


def validate_buffer_inputs(b, bs, inputs=None):
    x, ids, p = inputs if inputs is not None else (b.x, b.topk_idx, b.topk_weights)
    for name, tensor, dtype, width in (
        ("x", x, torch.bfloat16, b.hidden),
        ("topk_idx", ids, torch.int32, b.num_topk),
        ("topk_weights", p, None, b.num_topk),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.ndim != 2
            or tensor.shape[0] < bs
            or tensor.shape[0] > b.num_max_tokens_per_rank
            or tensor.shape[1] != width
            or tensor.device != b._device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous [rows,{width}] on the buffer device, within source capacity")
        if dtype is not None and tensor.dtype != dtype:
            raise ValueError(f"{name} has unsupported dtype")
    if p.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("topk_weights must be bfloat16 or float32")


def prepare_plan(b, bs, limit, save_type, inputs=None):
    from .api import _extension

    x, _, p = inputs if inputs is not None else (b.x, None, b.topk_weights)
    mode = b.gmm1_save_type if save_type is None else save_type
    if not b.need_grad:
        mode = "none"
    k3_situ = getattr(b, "_k3_situ", False)
    pre_gmm2 = bool(getattr(b, "route_weight_before_gmm2", b.need_grad))
    key = (
        k3_situ,
        bs,
        b.hidden,
        b.intermediate_hidden,
        b.num_topk,
        b.num_experts,
        b.max_recv_tokens,
        p.dtype,
        b.need_grad,
        pre_gmm2,
        b.ranks_per_node,
        mode,
        limit,
    )
    if b._plan_key != key:
        native = require_native("BF16 MegaMoE")
        address = native.megamoe_workspace_address(b._runtime.native)
        transport = (
            dict(udma_stages=getattr(b, "_launch_udma_stages", b._udma_stages), udma_qps=b._udma_qps)
            if getattr(b, "_udma_stages", 0)
            else {}
        )
        if b._runtime._bf16_context is not None:
            transport["context"] = b._runtime._bf16_context
        plan = _extension().BF16Plan(
            address,
            b._runtime.native.capacity,
            b._runtime.rank,
            b._runtime.world_size,
            x[:bs],
            pre_gmm2,
            b.ranks_per_node,
            **transport,
        )
        if k3_situ:
            plan._use_k3_situ()
        plan.prepare(
            bs,
            b.hidden,
            b.intermediate_hidden,
            b.num_topk,
            b.num_experts // b.group.size(),
            b.max_recv_tokens,
            limit,
            mode,
            p.dtype == torch.float32,
        )
        # Publish only after prepare succeeds. Older protocol-6 wheels
        # without a context handle continue to construct standalone plans.
        if b._runtime._bf16_context is None:
            b._runtime._bf16_context = getattr(plan, "_context", None)
        b._plan, b._plan_key, b._plan_bs = plan, key, bs
    return b._plan


def run(
    y,
    w1,
    w2,
    b,
    shared_w1,
    shared_w2,
    stats,
    activation,
    clamp,
    fast_math,
    *,
    weight_grad_dtype=None,
    weight_grad_out=None,
    inputs=None,
    shared_x=None,
    shared_out=None,
):
    from .api import SymmBuffer
    from .validation import resolve_weight_grad_dtype

    if not isinstance(b, SymmBuffer) or b.mma_type != "bf16xbf16":
        raise TypeError("bf16_mega_moe requires a BF16 SymmBuffer")
    if type(b.need_grad) is not bool:
        raise TypeError("need_grad must be bool")
    if b.gmm1_save_type not in ("bf16", "mxfp8", "none"):
        raise ValueError("gmm1_save_type must be bf16, mxfp8 or none")
    integer("max_recv_tokens", b.max_recv_tokens, 1, (1 << 31) - 1)
    if activation != "swiglu" or fast_math is not True:
        raise NotImplementedError("BF16 supports SwiGLU and the default math configuration")
    limit = 0.0 if clamp is None else float(clamp)
    if limit < 0 or not math.isfinite(limit) or not math.isfinite(c_float(limit).value):
        raise ValueError("activation_clamp must be a finite nonnegative float or None")
    if not isinstance(y, torch.Tensor) or y.ndim != 2 or y.dtype != torch.bfloat16 or y.device != b._device:
        raise ValueError("y must be BF16 [M,H] on the buffer device")
    bs = y.shape[0]
    if not 0 < bs <= b.num_max_tokens_per_rank or y.shape[1] != b.hidden or not y.is_contiguous():
        raise ValueError("y must be contiguous [M,H] within the source capacity")
    if y.requires_grad:
        raise ValueError("y must not require gradients before this call")
    if inputs is None:
        validate_buffer_inputs(b, bs)
        x, ids, p = b.x[:bs], b.topk_idx[:bs], b.topk_weights[:bs]
    else:
        validate_buffer_inputs(b, bs, inputs)
        if any(t.shape[0] != bs for t in inputs):
            raise ValueError("Explicit BF16 inputs and output must have the same number of rows")
        x, ids, p = inputs
    e, f, h = b.num_experts // b.group.size(), b.intermediate_hidden, b.hidden
    extra = ()
    separate = shared_x is not None or shared_out is not None
    shared = ()
    if getattr(b, "num_shared_experts", 0):
        if not all(isinstance(t, torch.Tensor) and t.ndim == 3 for t in (shared_w1, shared_w2)):
            raise ValueError("Supply both BF16 shared weights")
        if separate or b.num_shared_experts != 1 or shared_w1.shape[-1] != h or shared_w2.shape[1] != h:
            from ._shared_training import prepare

            shared_w1, shared_w2, weight_grad_out, extra = prepare(
                b.num_shared_experts,
                x,
                y,
                shared_w1,
                shared_w2,
                shared_x,
                shared_out,
                weight_grad_out,
                other=(ids, p, w1, w2, stats),
            )
        sh = extra[0].shape[1] if separate else h
        width = shared_w2.shape[-1]
        if not width or width % 64 or shared_w1.shape != (1, 2 * width, sh) or shared_w2.shape != (1, sh, width):
            raise ValueError("Expected [1,2F,H] and [1,H,F] with shared width divisible by 64")
        shared = (shared_w1, shared_w2)
    elif separate or shared_w1 is not None or shared_w2 is not None:
        raise ValueError("Set num_shared_experts for BF16 shared weights")
    canonical = tuple(w1.shape) == (e, 2 * f, h) and tuple(w2.shape) == (e, h, f)
    legacy = tuple(w1.shape) == (e, h, 2 * f) and tuple(w2.shape) == (e, f, h)
    if not (canonical or legacy):
        raise ValueError("BF16 weights must match [E,2F,H]/[E,H,F] or [E,H,2F]/[E,F,H]")
    if any(t.dtype != torch.bfloat16 or t.device != b._device or not t.is_contiguous() for t in (w1, w2, *shared)):
        raise ValueError("BF16 weights must be contiguous on the buffer device")
    if any(y.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in (x, ids, p, w1, w2, *shared)):
        raise ValueError("y must not overlap BF16 inputs")
    if stats is not None:
        if (
            stats.dtype != torch.int32
            or stats.device != b._device
            or tuple(stats.shape) != (e,)
            or not stats.is_contiguous()
        ):
            raise ValueError("Cumulative stats must be contiguous local-expert int32 on the buffer device")
        if any(
            stats.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (x, ids, p, w1, w2, *shared, y)
        ):
            raise ValueError("Cumulative stats must not overlap inputs or output")
    gradients = torch.is_grad_enabled() and (
        any(t.requires_grad for t in (x, p, w1, w2, *shared)) or (separate and extra[0].requires_grad)
    )
    if gradients and not b.need_grad:
        raise ValueError("Use a SymmBuffer with need_grad=True for differentiable BF16 calls")
    mode = b.gmm1_save_type if gradients else "none"
    dw_dtype = resolve_weight_grad_dtype(weight_grad_dtype, weight_grad_out)
    destinations = ()
    if weight_grad_out is not None:
        if (
            not gradients
            or not isinstance(weight_grad_out, (list, tuple))
            or len(weight_grad_out) not in (2, 2 + len(shared))
        ):
            raise ValueError("weight_grad_out requires training and two routed or all four weight gradients")
        destinations = tuple(weight_grad_out)
        used = [
            (t.data_ptr(), t.data_ptr() + t.nbytes) for t in (x, ids, p, w1, w2, *shared, y, stats) if t is not None
        ]
        for dst, weight in zip(destinations, (w1, w2, *shared)):
            if (
                not isinstance(dst, torch.Tensor)
                or dst.shape != weight.shape
                or dst.dtype != dw_dtype
                or dst.device != weight.device
                or not dst.is_contiguous()
                or dst.requires_grad
            ):
                raise ValueError(
                    f"weight_grad_out must match contiguous {dw_dtype} weights and not require gradients"
                )
            ptr = dst.data_ptr()
            if any(ptr < end and ptr + dst.nbytes > start for start, end in used):
                raise ValueError("weight_grad_out must not overlap inputs or other outputs")
            used.append((ptr, ptr + dst.nbytes))
    config = Call(b.max_recv_tokens, limit, mode, destinations, dw_dtype == torch.float32)
    with b._lock:
        runtime = b._runtime
        runtime.ensure_alive()
        caller = runtime.use_bf16_caller_stream()
        plan = prepare_plan(b, bs, limit, mode, inputs)
        if gradients:
            outputs = BF16Function.apply(b, plan, config, x, ids, p, w1, w2, y, *shared, *extra)
            counts = outputs[1]
        else:
            capture = getattr(b, "_timer_capture", None)
            if capture is not None:
                capture.claim()
            options = {}
            if shared:
                options["shared"] = [extra[0] if separate else x, *shared, x.new_empty((2, bs, shared_w2.shape[-1]))]
                if separate:
                    options["shared"].append(extra[1])
            result = plan.forward(
                y, x, ids, p, w1, w2, config.max_recv, limit, mode, capture is not None, False, **options
            )
            if capture is not None:
                capture.forward = result.timer
            counts = result.counts
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
        return (y, extra[1]) if separate else counts
