# Copyright (c) 2026, Lu Lu
# Atlas A3 (Ascend910_93 / dav-c220) MegaMoE Python API, weight preparation, and CPU reference.

"""Atlas A3 MegaMoE public API, INT4 MSD weight packing, and mathematical reference.

No framework import or NPU initialization happens at module import time.
"""

from __future__ import annotations

import math
import numbers
import threading
from typing import TYPE_CHECKING

from ascend_deepep._runtime import integer
from ascend_deepep._store import StoreGroup
from .validation import check_routing, collective_check

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor

A3_MMA_TYPES = frozenset({"int8xint4", "int8xint8", "bf16xbf16"})


class A3PreparedWeight(tuple):
    """Prepared Atlas A3 weight bundle: (weight, scale, msd_or_linear_bias)."""

    def __new__(cls, weight, scale=None, bias=None, *, mma_type: str):
        obj = super().__new__(cls, (weight, scale, bias))
        obj.mma_type = mma_type
        return obj

    @property
    def weight(self):
        return self[0]

    @property
    def scale(self):
        return self[1]

    @property
    def bias(self):
        return self[2]


def _is_torch_tensor(x) -> bool:
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        return False
    tensor_cls = getattr(torch, "Tensor", None)
    return isinstance(tensor_cls, type) and isinstance(x, tensor_cls)


def _dtype_name(x) -> str:
    dt = getattr(x, "dtype", None)
    text = str(dt)
    return text.split(".")[-1] if text.startswith("torch.") else text


def _ensure_contiguous(x):
    if hasattr(x, "contiguous"):
        return x.contiguous()
    import numpy as np

    return np.ascontiguousarray(x)


def pack_int4_weights(weight_int4):
    """Pack signed INT4 values in [-8, 7] with shape [..., K] into uint8 [..., K // 2].

    Follows Ascend dav-c220 ``AscendC::int4b_t`` byte layout:
      - even K index ``2j``   -> low nibble  ``bits [3:0]``
      - odd  K index ``2j+1`` -> high nibble ``bits [7:4]``
    """
    if weight_int4.shape[-1] % 2 != 0:
        raise ValueError(f"INT4 packing requires even K dimension, got shape={tuple(weight_int4.shape)}")
    if _is_torch_tensor(weight_int4):
        import torch

        if weight_int4.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError(f"pack_int4_weights expects signed integer tensor, got {weight_int4.dtype}")
        min_val = int(weight_int4.min().item()) if weight_int4.numel() else 0
        max_val = int(weight_int4.max().item()) if weight_int4.numel() else 0
        if min_val < -8 or max_val > 7:
            raise ValueError(f"Signed INT4 values must lie in [-8, 7], got [{min_val}, {max_val}]")
        i8 = weight_int4.to(torch.int16)
        low = (i8[..., 0::2] & 0x0F).to(torch.uint8)
        high = ((i8[..., 1::2] & 0x0F) << 4).to(torch.uint8)
        return (high | low).contiguous()

    import numpy as np

    arr = np.asarray(getattr(weight_int4, "data", weight_int4))
    if not np.issubdtype(arr.dtype, np.signedinteger):
        raise TypeError(f"pack_int4_weights expects signed integer array, got {arr.dtype}")
    if arr.size and (int(arr.min()) < -8 or int(arr.max()) > 7):
        raise ValueError(f"Signed INT4 values must lie in [-8, 7], got [{int(arr.min())}, {int(arr.max())}]")
    i16 = arr.astype(np.int16)
    packed = (((i16[..., 1::2] & 0x0F) << 4) | (i16[..., 0::2] & 0x0F)).astype(np.uint8)
    packed = np.ascontiguousarray(packed)
    if not isinstance(weight_int4, np.ndarray) and hasattr(weight_int4, "data") and hasattr(weight_int4, "device"):
        return type(weight_int4)(packed, "uint8", weight_int4.device)
    return packed


def unpack_int4_weights(packed_uint8):
    """Unpack uint8 [..., K // 2] (2 signed INT4s per byte) back into int8 [..., K] in [-8, 7]."""
    if _is_torch_tensor(packed_uint8):
        import torch

        if packed_uint8.dtype != torch.uint8:
            raise TypeError(f"unpack_int4_weights expects uint8 tensor, got {packed_uint8.dtype}")
        raw = packed_uint8.to(torch.int16)
        low = raw & 0x0F
        high = (raw >> 4) & 0x0F
        low = torch.where(low >= 8, low - 16, low).to(torch.int8)
        high = torch.where(high >= 8, high - 16, high).to(torch.int8)
        out = torch.empty(
            (*packed_uint8.shape[:-1], packed_uint8.shape[-1] * 2), dtype=torch.int8, device=packed_uint8.device
        )
        out[..., 0::2] = low
        out[..., 1::2] = high
        return out

    import numpy as np

    arr = np.asarray(getattr(packed_uint8, "data", packed_uint8), dtype=np.uint8)
    low = (arr & 0x0F).astype(np.int8)
    high = ((arr >> 4) & 0x0F).astype(np.int8)
    low = np.where(low >= 8, low - 16, low).astype(np.int8)
    high = np.where(high >= 8, high - 16, high).astype(np.int8)
    out = np.empty((*arr.shape[:-1], arr.shape[-1] * 2), dtype=np.int8)
    out[..., 0::2] = low
    out[..., 1::2] = high
    if not isinstance(packed_uint8, np.ndarray) and hasattr(packed_uint8, "data") and hasattr(packed_uint8, "device"):
        return type(packed_uint8)(out, "int8", packed_uint8.device)
    return out


def compute_msd_bias(weight_int4, scale_fp32, *, is_packed: bool = False):
    """Compute offline MSD compensation bias ``8 * sum_k(W_int4[..., k]) * scale_fp32``.

    Because MSD decomposes ``Q_int8 = 16 * Q_high + Q_low + 8``, adding this bias
    before multiplying by the per-token activation scale ``s_x`` makes the W4A8
    dot product algebraically exact for ``Q_int8 @ W_int4``.
    """
    unpacked = unpack_int4_weights(weight_int4) if is_packed else weight_int4
    if _is_torch_tensor(unpacked):
        import torch

        return (8.0 * unpacked.to(torch.float32).sum(dim=-1) * scale_fp32.to(torch.float32)).contiguous()

    import numpy as np

    w_arr = np.asarray(getattr(unpacked, "data", unpacked), dtype=np.float32)
    s_arr = np.asarray(getattr(scale_fp32, "data", scale_fp32), dtype=np.float32)
    bias = np.ascontiguousarray((8.0 * w_arr.sum(axis=-1) * s_arr).astype(np.float32))
    if not isinstance(scale_fp32, np.ndarray) and hasattr(scale_fp32, "data") and hasattr(scale_fp32, "device"):
        return type(scale_fp32)(bias, "float32", scale_fp32.device)
    return bias


def is_a3_weight_input(l1_weights, l2_weights) -> bool:
    """Return True when raw weight arguments unambiguously use Atlas A3 formats."""
    for item in (l1_weights, l2_weights):
        if isinstance(item, A3PreparedWeight):
            return True
        if isinstance(item, tuple) and len(item) in (2, 3) and _dtype_name(item[0]) in ("uint8", "int8"):
            if _dtype_name(item[1]) == "float32" and getattr(item[1], "ndim", 0) in (1, 2):
                return True
    return False


def _prepare_single_a3_projection(value, name: str, mma_type: str | None) -> A3PreparedWeight:
    if isinstance(value, A3PreparedWeight):
        if mma_type is not None and value.mma_type != mma_type:
            raise ValueError(f"{name}: prepared mma_type={value.mma_type!r} differs from requested {mma_type!r}")
        return value

    if not isinstance(value, tuple):
        weight, scale, user_bias = value, None, None
    elif len(value) == 2:
        weight, scale = value
        user_bias = None
    elif len(value) == 3:
        weight, scale, user_bias = value
    else:
        raise TypeError(f"{name} must be BF16 weight, (weight, fp32_scale), or (weight, fp32_scale, fp32_bias)")

    w_dtype = _dtype_name(weight)
    if getattr(weight, "ndim", 0) == 2:
        weight = weight.reshape((1, *weight.shape))
        if scale is not None and getattr(scale, "ndim", 0) == 1:
            scale = scale.reshape((1, *scale.shape))
        if user_bias is not None and getattr(user_bias, "ndim", 0) == 1:
            user_bias = user_bias.reshape((1, *user_bias.shape))
    if getattr(weight, "ndim", 0) != 3:
        raise ValueError(f"{name}: weight must be 3D [E, N, K] (or 2D [N, K] for a single shared expert)")

    if scale is None:
        import numpy as np

        is_np_bf16 = isinstance(weight, np.ndarray) and w_dtype == "float32"
        if mma_type not in (None, "bf16xbf16") or (w_dtype != "bfloat16" and not is_np_bf16):
            raise ValueError(f"{name}: weights without scales must be bfloat16 (mma_type='bf16xbf16')")
        return A3PreparedWeight(_ensure_contiguous(weight), None, None, mma_type="bf16xbf16")

    if _dtype_name(scale) != "float32" or tuple(scale.shape) != tuple(weight.shape[:2]):
        raise ValueError(f"{name}: scale must be float32 with shape {tuple(weight.shape[:2])}")
    if hasattr(weight, "device") and hasattr(scale, "device") and weight.device != scale.device:
        raise ValueError(f"{name}: weight and scale must be on the same device")
    if user_bias is not None:
        if _dtype_name(user_bias) != "float32" or tuple(user_bias.shape) != tuple(weight.shape[:2]):
            raise ValueError(f"{name}: bias must be float32 with shape {tuple(weight.shape[:2])}")
        if hasattr(weight, "device") and hasattr(user_bias, "device") and weight.device != user_bias.device:
            raise ValueError(f"{name}: weight and bias must be on the same device")

    inferred = mma_type
    if inferred is None:
        inferred = "int8xint4" if w_dtype == "uint8" else "int8xint8"
    if inferred not in ("int8xint4", "int8xint8"):
        raise ValueError(f"{name}: unsupported quantized mma_type={inferred!r}")

    if inferred == "int8xint4":
        if w_dtype == "uint8":
            k_unpacked = weight.shape[-1] * 2
            if k_unpacked % 64 != 0:
                raise ValueError(f"{name}: unpacked K={k_unpacked} must be divisible by 64")
            packed = _ensure_contiguous(weight)
            # A pre-packed (uint8, scale, bias) 3-tuple already carries its total bias (idempotent unpack).
            final_bias = (
                _ensure_contiguous(user_bias)
                if user_bias is not None
                else compute_msd_bias(packed, scale, is_packed=True)
            )
        elif w_dtype == "int8":
            if weight.shape[-1] % 64 != 0:
                raise ValueError(f"{name}: K={weight.shape[-1]} must be divisible by 64")
            packed = pack_int4_weights(weight)
            msd_bias = compute_msd_bias(weight, scale, is_packed=False)
            final_bias = _ensure_contiguous(msd_bias + user_bias) if user_bias is not None else msd_bias
        else:
            raise TypeError(f"{name}: int8xint4 weight must be raw int8 [-8, 7] [E, N, K] or packed uint8 [E, N, K/2]")
        return A3PreparedWeight(packed, _ensure_contiguous(scale), final_bias, mma_type="int8xint4")

    if w_dtype != "int8":
        raise TypeError(f"{name}: int8xint8 weight must have dtype int8, got {w_dtype}")
    if weight.shape[-1] % 64 != 0:
        raise ValueError(f"{name}: K={weight.shape[-1]} must be divisible by 64")
    bias_out = _ensure_contiguous(user_bias) if user_bias is not None else None
    return A3PreparedWeight(_ensure_contiguous(weight), _ensure_contiguous(scale), bias_out, mma_type="int8xint8")


def transform_weights_for_a3_mega_moe(
    l1_weights,
    l2_weights,
    activation: str = "swiglu",
    *,
    mma_type: str | None = None,
    shared: bool = False,
) -> tuple[A3PreparedWeight, A3PreparedWeight]:
    """Prepare routed or shared weights for Atlas A3 MegaMoE.

    - ``mma_type="int8xint4"``: packs signed INT4 ``int8`` ``[E, N, K]`` (or accepts
      pre-packed ``uint8`` ``[E, N, K/2]``) and computes the exact FP32 MSD
      compensation bias ``8 * (1^T @ W_int4) * scale``.
    - ``mma_type="int8xint8"``: validates contiguous ``int8`` ``[E, N, K]`` + ``float32`` ``[E, N]`` scales.
    - ``mma_type="bf16xbf16"``: validates contiguous ``bfloat16`` weights.
    """
    if activation != "swiglu":
        raise NotImplementedError("Atlas A3 MegaMoE currently supports activation='swiglu' only")
    if mma_type is not None and mma_type not in A3_MMA_TYPES:
        raise ValueError(f"Atlas A3 mma_type must be one of {sorted(A3_MMA_TYPES)}, got {mma_type!r}")
    p1 = _prepare_single_a3_projection(l1_weights, "l1_weights", mma_type)
    p2 = _prepare_single_a3_projection(l2_weights, "l2_weights", p1.mma_type)
    if p1.mma_type != p2.mma_type:
        raise ValueError("l1_weights and l2_weights must use the same mma_type")
    if p1.weight.shape[0] != p2.weight.shape[0]:
        raise ValueError("l1_weights and l2_weights must have the same expert count")
    _ = shared
    return p1, p2


def init_a3_symm_buffer(
    buf,
    group,
    size: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int,
    mma_type: str,
    activation: str,
    *,
    ranks_per_node: int = 0,
    timeout: int = 120,
    need_grad: bool = False,
    max_recv_tokens: int | None = None,
    debug_collectives: bool = False,
    route_weight_before_quant: bool = False,
    variable_token_counts: bool = False,
    base=None,
    compact_prefill: bool | None = None,
):
    """Initialize a ``SymmBuffer`` instance for Atlas A3 over CANN SHMEM."""
    import torch
    import torch.distributed as dist
    from . import api as api_mod

    bf16 = mma_type == "bf16xbf16"
    cur_device = torch.device(f"npu:{api_mod.npu_api().current_device()}")
    error = None
    try:
        if activation != "swiglu":
            raise ValueError("Atlas A3 MegaMoE currently supports activation='swiglu' only")
        if mma_type not in A3_MMA_TYPES:
            raise ValueError(
                "Atlas A3 MegaMoE supports int8xint4, int8xint8 or bf16xbf16 (MX fp8/fp4 requires Ascend950)"
            )
        if compact_prefill is not None and type(compact_prefill) is not bool:
            raise TypeError("compact_prefill must be bool or None")
        if compact_prefill is True:
            raise ValueError("compact_prefill requires W4 MTE on Ascend950")
        if type(need_grad) is not bool or type(debug_collectives) is not bool:
            raise TypeError("need_grad and debug_collectives must be bool")
        if need_grad:
            raise NotImplementedError("Atlas A3 MegaMoE is inference-only (need_grad=False)")
        if route_weight_before_quant:
            raise ValueError("route_weight_before_quant is not supported on Atlas A3")
        if variable_token_counts:
            raise ValueError("Atlas A3 requires equal batch sizes across ranks")
        integer("world_size", size, 2, 1024 if bf16 else 128)
        integer("num_experts", num_experts, size, 128 * size)
        if num_experts % size != 0 or num_experts // size > 128:
            raise ValueError("num_experts must be divisible by world_size with at most 128 local experts per rank")
        integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 1, 65536)
        integer("num_topk", num_topk, 1, min(32, num_experts))
        integer("num_shared_experts", num_shared_experts, 0, 8)
        align_k = 32 if bf16 else 64
        integer("hidden", hidden, 256, 16384)
        integer("intermediate_hidden", intermediate_hidden, 128, 16384)
        if hidden % align_k != 0 or intermediate_hidden % align_k != 0:
            raise ValueError(f"hidden and intermediate_hidden must be divisible by {align_k} for {mma_type}")
        integer("ranks_per_node", ranks_per_node, 0, size)
        if ranks_per_node and size % ranks_per_node != 0:
            raise ValueError("ranks_per_node must divide world_size")
        integer("timeout", timeout, 1, 3600 if bf16 else 300)
        worst = num_max_tokens_per_rank * size * min(num_topk, num_experts // size)
        if worst > (1 << 31) - 1:
            raise ValueError("Atlas A3 receive row count must fit in int32")
        if max_recv_tokens is not None:
            integer("max_recv_tokens", max_recv_tokens, worst, worst)
        if base is not None:
            if (
                not isinstance(base, api_mod.SymmBuffer)
                or not getattr(base, "_is_a3", False)
                or getattr(base, "_ll_view", False)
                or not getattr(base, "_owns_runtime", True)
            ):
                raise TypeError("base must be a primary Atlas A3 MegaMoE SymmBuffer")
            base._check_ready()
            if base._attached:
                raise ValueError("A base SymmBuffer already has an attached buffer")
            if base._device != cur_device:
                raise ValueError("base must be on the current device")
            base_size = base.group.size() if isinstance(base.group, StoreGroup) else dist.get_world_size(base.group)
            base_rank = base.group.rank() if isinstance(base.group, StoreGroup) else dist.get_rank(base.group)
            cur_rank = group.rank() if isinstance(group, StoreGroup) else dist.get_rank(group)
            if base_size != size or base_rank != cur_rank:
                raise ValueError("base SymmBuffer must match this EP group rank and world size")
            if not api_mod._same_group_members(base.group, group):
                raise ValueError("base SymmBuffer must use the same ordered EP group members")
            if (base.mma_type == "bf16xbf16") != bf16:
                raise ValueError("base SymmBuffer precision family must match (quantized vs bf16)")
    except (TypeError, ValueError, NotImplementedError, RuntimeError) as failure:
        error = str(failure)

    config = (
        "a3",
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts,
        mma_type,
        activation,
        ranks_per_node,
        timeout,
        max_recv_tokens,
        debug_collectives,
        compact_prefill,
    )
    if base is not None:
        config += ("base", base.mma_type)
    collective_check(group, "configuration", error, config)

    ext = api_mod._extension()
    if not getattr(ext, "a3_enabled", False):
        raise RuntimeError(
            "Atlas A3 MegaMoE requires a wheel built for Ascend910_93 (DEEPEP_NPU_ARCH=Ascend910_93 or auto)"
        )
    capacity = int(ext.a3_buffer_size(size, num_experts, num_max_tokens_per_rank, num_topk, hidden, mma_type))
    ws_bytes = (
        int(
            ext.a3_workspace_size(
                size,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                num_shared_experts,
                mma_type,
                0 if max_recv_tokens is None else int(max_recv_tokens),
            )
        )
        if hasattr(ext, "a3_workspace_size")
        else 0
    )

    buf._is_a3 = True
    buf._owns_runtime = base is None
    buf._shared_base = base
    buf._lock = base._lock if base is not None else threading.Lock()
    buf._device = cur_device
    buf._plan = buf._plan_bs = buf._plan_key = None
    buf._plans_by_key = {}
    buf._retained_plan_keys = set()
    buf._prepared_protocol = None
    buf._use_ll = False
    buf._registered = None
    buf.activation = activation
    buf._graph_plans = {}
    buf._workspace_size = ws_bytes
    buf._shared_workspace = None
    buf._fallback_workspace = None
    buf._mte_context = None
    buf._mte_symm_bytes = capacity
    buf._session_backend = "mte"
    buf._mte_capable = True
    buf._urma_capable = False
    buf._urma_clos = False
    buf.group, buf.num_experts = group, num_experts
    buf.num_max_tokens_per_rank, buf.num_topk = num_max_tokens_per_rank, num_topk
    buf.hidden, buf.intermediate_hidden = hidden, intermediate_hidden
    buf.num_shared_experts, buf.mma_type = num_shared_experts, mma_type
    buf.route_weight_before_quant = False
    buf.variable_token_counts = bool(variable_token_counts)
    buf.ranks_per_node = ranks_per_node
    buf.save_dispatched_x = True
    buf.dispatch_rebuilder = None
    buf.need_grad, buf.gmm1_save_type = False, "none"
    buf.max_recv_tokens = max_recv_tokens
    buf.x = buf.x_sf = buf.topk_idx = buf.topk_weights = None

    error = None
    shared_ws = None
    try:
        if base is not None:
            base_cap = int(base._runtime.native.capacity)
            if capacity > base_cap:
                raise ValueError(f"base SymmBuffer capacity {base_cap} < required {capacity}")
        allocate_a3_inputs(buf)
        if base is None:
            if ws_bytes > 0:
                buf._shared_workspace = torch.empty((ws_bytes,), dtype=torch.uint8, device=buf._device)
        else:
            target_ws = max(getattr(base, "_workspace_size", 0), ws_bytes)
            if target_ws > 0:
                base_ws = base._shared_workspace
                if base_ws is None and base._plan is not None:
                    cand = getattr(base._plan, "workspace_tensor", None)
                    if cand is not None and getattr(cand, "numel", lambda: 0)() > 0 and not base._retained_plan_keys:
                        base_ws = cand
                if base_ws is not None and base_ws.numel() >= target_ws:
                    shared_ws = base_ws
                else:
                    shared_ws = torch.empty((target_ws,), dtype=torch.uint8, device=buf._device)
    except Exception as failure:
        error = str(failure)
    collective_check(group, "input allocation", error)
    if base is not None:
        buf._runtime = base._runtime
        if shared_ws is not None:
            if base._retained_plan_keys and base._plan is not None:
                # Never overwrite a retained ACLGraph plan's workspace on base.
                buf._shared_workspace = shared_ws
            else:
                api_mod._share_workspace((base, buf), shared_ws)
                if base._plan is not None and hasattr(base._plan, "set_workspace"):
                    base._plan.set_workspace(shared_ws)
        base._attached = True
        return
    buf._runtime = api_mod._MegaRuntime(group, capacity, timeout, bf16=bf16, debug_collectives=debug_collectives)
    if bf16:
        buf._runtime.barrier()


def allocate_a3_inputs(buf):
    """Allocate default input buffers on ``buf._device`` for Atlas A3 MegaMoE."""
    import torch

    if getattr(buf, "_destroyed", False):
        raise RuntimeError("SymmBuffer has been destroyed")
    if hasattr(buf, "_runtime"):
        buf._check_ready()
    if buf.x is not None:
        return buf
    buf.x = torch.empty((buf.num_max_tokens_per_rank, buf.hidden), dtype=torch.bfloat16, device=buf._device)
    buf.x_sf = (
        None
        if buf.mma_type == "bf16xbf16"
        else torch.empty((buf.num_max_tokens_per_rank,), dtype=torch.float32, device=buf._device)
    )
    buf.topk_idx = torch.empty((buf.num_max_tokens_per_rank, buf.num_topk), dtype=torch.int32, device=buf._device)
    buf.topk_weights = torch.empty_like(buf.topk_idx, dtype=torch.float32)
    return buf


def prepare_a3_plan(buf, bs: int):
    """Create or reuse the native ``A3Plan`` bound to ``buf``'s SHMEM symmetric window."""
    import torch
    from . import api as api_mod

    integer("BS", bs, 1, buf.num_max_tokens_per_rank)
    capturing = buf._stream_is_capturing()
    if buf._plan is None:
        if capturing:
            raise RuntimeError("Call prepare collectively before graph capture")
        if buf._shared_workspace is None and getattr(buf, "_workspace_size", 0) > 0:
            buf._shared_workspace = torch.empty((buf._workspace_size,), dtype=torch.uint8, device=buf._device)
        ext = api_mod._extension()
        runtime = buf._runtime
        symm_addr = api_mod.require_native("MegaMoE").megamoe_workspace_address(runtime.native)
        hints = {}
        if buf._shared_workspace is not None:
            hints["workspace_hint"] = buf._shared_workspace
        base_plan = getattr(getattr(buf, "_shared_base", None), "_plan", None)
        ctx = getattr(base_plan, "context_tensor", None)
        if ctx is not None and getattr(ctx, "numel", lambda: 0)() > 0:
            hints["context_hint"] = ctx
        buf._plan = ext.A3Plan(
            symm_addr,
            runtime.native.capacity,
            runtime.rank,
            runtime.world_size,
            buf.num_experts,
            buf.num_max_tokens_per_rank,
            buf.num_topk,
            buf.hidden,
            buf.intermediate_hidden,
            buf.num_shared_experts,
            buf.mma_type,
            0 if buf.max_recv_tokens is None else int(buf.max_recv_tokens),
            **hints,
        )
    elif buf._shared_workspace is not None and hasattr(buf._plan, "set_workspace") and not buf._retained_plan_keys:
        if getattr(buf._plan, "workspace_tensor", None) is not buf._shared_workspace:
            buf._plan.set_workspace(buf._shared_workspace)
    buf._plan_bs = bs
    buf._plan_key = ("a3", bs)
    if capturing:
        buf._graph_plans[id(buf._plan)] = buf._plan
    return buf._plan


def validate_a3_inputs(buf, bs: int, *, x=None, x_scales=None) -> None:
    """Collectively validate inputs and routing table on Atlas A3."""
    import torch

    error = None
    try:
        buf._check_ready()
        integer("BS", bs, 1, buf.num_max_tokens_per_rank)
        if (
            buf.topk_idx.device != buf._device
            or buf.topk_idx.dtype != torch.int32
            or tuple(buf.topk_idx.shape) != (buf.num_max_tokens_per_rank, buf.num_topk)
            or not buf.topk_idx.is_contiguous()
        ):
            raise ValueError("topk_idx must retain its contiguous int32 buffer shape on the buffer device")
        if (
            buf.topk_weights.device != buf._device
            or buf.topk_weights.dtype not in (torch.float32, torch.bfloat16)
            or tuple(buf.topk_weights.shape) != (buf.num_max_tokens_per_rank, buf.num_topk)
            or not buf.topk_weights.is_contiguous()
        ):
            raise ValueError("topk_weights must be contiguous float32/bfloat16 on the buffer device")
        src_x = buf.x[:bs] if x is None else x
        if src_x.device != buf._device or tuple(src_x.shape) != (bs, buf.hidden) or not src_x.is_contiguous():
            raise ValueError("x must be contiguous [BS, H] on the buffer device")
        if buf.mma_type == "bf16xbf16":
            if src_x.dtype != torch.bfloat16 or x_scales is not None:
                raise ValueError("BF16 MegaMoE requires BF16 x without x_scales")
        elif x_scales is not None:
            if src_x.dtype != torch.int8:
                raise ValueError("Pre-quantized x must be int8 when x_scales is provided")
            if (
                x_scales.device != buf._device
                or x_scales.dtype != torch.float32
                or tuple(x_scales.shape) != (bs,)
                or not x_scales.is_contiguous()
            ):
                raise ValueError("x_scales must be contiguous float32 [BS] on the buffer device")
        elif src_x.dtype != torch.bfloat16:
            raise ValueError("x must be BF16 [BS, H] (or int8 [BS, H] with float32 x_scales)")
        check_routing(
            buf.topk_idx[:bs].cpu().tolist(),
            buf.topk_weights[:bs].cpu().tolist(),
            buf.num_experts,
            buf.num_topk,
            allow_invalid=True,
        )
    except Exception as failure:
        error = str(failure)
    collective_check(
        buf.group,
        "input preflight",
        error,
        (None if buf.variable_token_counts else bs, x is not None, x_scales is not None),
    )


def _unpack_a3_weights(value, name: str, mma_type: str, expected_e: int, expected_n: int, expected_k: int):
    prepared = _prepare_single_a3_projection(value, name, mma_type)
    w, s, b = prepared.weight, prepared.scale, prepared.bias
    if mma_type == "bf16xbf16":
        canonical = tuple(w.shape) == (expected_e, expected_n, expected_k)
        transposed = tuple(w.shape) == (expected_e, expected_k, expected_n)
        if not (canonical or transposed):
            raise ValueError(
                f"{name}: BF16 weight shape {tuple(w.shape)} must match "
                f"({expected_e}, {expected_n}, {expected_k}) or ({expected_e}, {expected_k}, {expected_n})"
            )
    else:
        pack = 2 if mma_type == "int8xint4" else 1
        if tuple(w.shape) != (expected_e, expected_n, expected_k // pack):
            raise ValueError(
                f"{name}: weight shape {tuple(w.shape)} must match ({expected_e}, {expected_n}, {expected_k // pack})"
            )
    return w, s, b


def run_a3_mega_moe(
    x,
    topk_idx,
    topk_weights,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    shared_l1_weights=None,
    shared_l2_weights=None,
    out=None,
    timer=None,
    cumulative_stats=None,
    activation_clamp=None,
    x_scales=None,
    discard_counts: bool = False,
):
    """Execute Atlas A3 MegaMoE on ``sym_buffer`` and return ``(y, counts)``."""
    import torch
    from . import api as api_mod

    if timer is not None:
        raise NotImplementedError("Diagnostic device timer tensor is not supported on Atlas A3")
    if activation_clamp is not None:
        if (
            isinstance(activation_clamp, bool)
            or not isinstance(activation_clamp, numbers.Real)
            or not math.isfinite(activation_clamp)
            or not 0 < activation_clamp <= 3.4028234663852886e38
        ):
            raise ValueError("activation_clamp must be None or finite positive FP32")
        activation_clamp = float(activation_clamp)

    b = sym_buffer
    b._check_ready()
    if isinstance(x, tuple):
        if len(x) != 2:
            raise TypeError("x tuple must be (int8_x, fp32_x_scales)")
        if x_scales is not None:
            raise ValueError("Pass pre-quantized scales either in x=(data, scales) or x_scales=..., not both")
        data, scales = x
    else:
        data, scales = x, x_scales

    if data.ndim != 2 or not 0 < data.shape[0] <= b.num_max_tokens_per_rank or data.shape[1] != b.hidden:
        raise ValueError("x must be nonempty [BS, H] within the buffer capacity")
    if data.device != b._device or not data.is_contiguous():
        raise ValueError("x must be contiguous on the buffer's creating device")
    bs = data.shape[0]
    if b.mma_type == "bf16xbf16":
        if scales is not None or data.dtype != torch.bfloat16:
            raise ValueError("BF16 MegaMoE requires BF16 x without scales")
    elif scales is not None:
        if data.dtype != torch.int8:
            raise ValueError("Pre-quantized x must have dtype int8 on Atlas A3")
        if (
            scales.dtype != torch.float32
            or tuple(scales.shape) != (bs,)
            or scales.device != b._device
            or not scales.is_contiguous()
        ):
            raise ValueError("x_scales must be contiguous float32 [BS] on the buffer device")
    elif data.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [BS, H] or pre-quantized (INT8 [BS, H], FP32 [BS])")

    if (
        topk_idx.dtype != torch.int32
        or tuple(topk_idx.shape) != (bs, b.num_topk)
        or topk_idx.device != b._device
        or not topk_idx.is_contiguous()
    ):
        raise ValueError("topk_idx must be contiguous int32 [BS, K] on the buffer device")
    if (
        topk_weights.dtype not in (torch.float32, torch.bfloat16)
        or tuple(topk_weights.shape) != (bs, b.num_topk)
        or topk_weights.device != b._device
        or not topk_weights.is_contiguous()
    ):
        raise ValueError("topk_weights must be contiguous float32/bfloat16 [BS, K] on the buffer device")

    world = b.group.size() if isinstance(b.group, StoreGroup) else torch.distributed.get_world_size(b.group)
    local_e = b.num_experts // world
    w1, s1, bias1 = _unpack_a3_weights(
        l1_weights, "l1_weights", b.mma_type, local_e, 2 * b.intermediate_hidden, b.hidden
    )
    w2, s2, bias2 = _unpack_a3_weights(l2_weights, "l2_weights", b.mma_type, local_e, b.hidden, b.intermediate_hidden)
    if (shared_l1_weights is None) != (shared_l2_weights is None):
        raise ValueError("Supply both shared weight projections, or neither")
    if (shared_l1_weights is not None) != (b.num_shared_experts > 0):
        raise ValueError("Shared weights must match SymmBuffer num_shared_experts")
    sw1 = sw2 = ss1 = ss2 = sb1 = sb2 = None
    if shared_l1_weights is not None:
        sw1, ss1, sb1 = _unpack_a3_weights(
            shared_l1_weights,
            "shared_l1_weights",
            b.mma_type,
            b.num_shared_experts,
            2 * b.intermediate_hidden,
            b.hidden,
        )
        sw2, ss2, sb2 = _unpack_a3_weights(
            shared_l2_weights, "shared_l2_weights", b.mma_type, b.num_shared_experts, b.hidden, b.intermediate_hidden
        )

    all_inputs = (data, scales, topk_idx, topk_weights, w1, w2, s1, s2, bias1, bias2, sw1, sw2, ss1, ss2, sb1, sb2)
    for t in all_inputs:
        if t is not None and t.device != b._device:
            raise ValueError("All weights, scales, biases, and inputs must reside on the buffer device")
        if t is not None and getattr(t, "requires_grad", False):
            raise NotImplementedError("Atlas A3 MegaMoE is inference-only")

    if out is not None:
        if (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (bs, b.hidden)
            or out.device != b._device
            or not out.is_contiguous()
        ):
            raise ValueError("out must be contiguous BF16 [BS, H] on the buffer device")
        if getattr(out, "requires_grad", False):
            raise NotImplementedError("Atlas A3 MegaMoE is inference-only")
        if any(
            t is not None and out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in all_inputs
        ):
            raise ValueError("out must not overlap any input or weight storage")

    if cumulative_stats is not None:
        if (
            cumulative_stats.dtype != torch.int32
            or tuple(cumulative_stats.shape) != (local_e,)
            or cumulative_stats.device != b._device
            or not cumulative_stats.is_contiguous()
        ):
            raise ValueError("Cumulative stats must be contiguous local-expert int32 on the buffer device")
        if any(
            t is not None and cumulative_stats.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (*all_inputs, out)
        ):
            raise ValueError("Cumulative stats must not alias inputs or output")

    runtime = b._runtime
    with b._lock:
        b._check_ready()
        caller = api_mod.npu_api().current_stream(runtime.device)
        runtime.stream.wait_stream(caller)
        with api_mod.npu_api().stream(runtime.stream):
            plan = prepare_a3_plan(b, bs)
            extra = {}
            end_barrier = bool(
                getattr(b, "_attached", False) or getattr(getattr(b, "_shared_base", None), "_attached", False)
            )
            if end_barrier:
                extra["end_barrier"] = True
            if discard_counts and cumulative_stats is None:
                extra["discard_counts"] = True
            result = plan.forward(
                data,
                scales,
                topk_idx,
                topk_weights,
                w1,
                w2,
                s1,
                s2,
                bias1,
                bias2,
                sw1,
                sw2,
                ss1,
                ss2,
                sb1,
                sb2,
                out,
                cumulative_stats,
                activation_clamp,
                **extra,
            )
            if b._workspace_peers:
                ws = getattr(plan, "workspace_tensor", None)
                if ws is not None and ws is not b._shared_workspace:
                    for peer in list(b._workspace_peers):
                        peer._shared_workspace = ws
                        if peer._plan is not None and peer._plan is not plan and hasattr(peer._plan, "set_workspace"):
                            peer._plan.set_workspace(ws)
            if cumulative_stats is not None:
                cumulative_stats.record_stream(runtime.stream)
        caller.wait_stream(runtime.stream)
        for tensor in result:
            tensor.record_stream(caller)
        return result


def int8_int4_mega_moe(
    y: Tensor,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats: Tensor | None = None,
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = True,
    *,
    x: Tensor | None = None,
    x_scales: Tensor | None = None,
) -> None:
    """Write BF16 ``y`` in place on Atlas A3 (``int8xint4`` W4A8 MSD or ``int8xint8`` W8A8).

    Mirrors ``fp8_fp4_mega_moe`` on Ascend 950:
    - If ``x`` is omitted, reads ``sym_buffer.x[:BS]`` (BF16 dynamically quantized per token,
      or pre-quantized INT8 paired with ``x_scales`` / ``sym_buffer.x_sf[:BS]`` when ``sym_buffer.x.dtype == int8``).
    - If ``x`` is BF16 ``[BS, H]``, dynamically quantizes each source token once before SHMEM dispatch.
    """
    import torch
    from .api import SymmBuffer

    if activation != "swiglu" or fast_math is not True:
        raise NotImplementedError("Atlas A3 MegaMoE supports activation='swiglu' and default math only")
    if not isinstance(sym_buffer, SymmBuffer) or not getattr(sym_buffer, "_is_a3", False):
        raise TypeError("int8_int4_mega_moe requires an Atlas A3 quantized SymmBuffer")
    if sym_buffer.mma_type not in ("int8xint4", "int8xint8"):
        raise TypeError(f"int8_int4_mega_moe requires mma_type 'int8xint4' or 'int8xint8', got {sym_buffer.mma_type!r}")
    sym_buffer._check_ready()
    if y.ndim != 2 or y.dtype != torch.bfloat16:
        raise ValueError("y must be BF16 [BS, H]")
    bs = y.shape[0]
    src_x = sym_buffer.x[:bs] if x is None else x
    src_scales = x_scales
    if src_scales is None and x is None and src_x.dtype == torch.int8 and sym_buffer.x_sf is not None:
        src_scales = sym_buffer.x_sf[:bs]
    run_a3_mega_moe(
        src_x,
        sym_buffer.topk_idx[:bs],
        sym_buffer.topk_weights[:bs],
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=y,
        cumulative_stats=cumulative_local_expert_recv_stats,
        activation_clamp=activation_clamp,
        x_scales=src_scales,
        discard_counts=cumulative_local_expert_recv_stats is None,
    )


def bf16_a3_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    activation="swiglu",
    activation_clamp=None,
    fast_math=True,
) -> None:
    """Write BF16 ``y`` in place on Atlas A3 (``bf16xbf16``)."""
    import torch

    if activation != "swiglu" or fast_math is not True:
        raise NotImplementedError("Atlas A3 BF16 MegaMoE supports activation='swiglu' and default math only")
    if sym_buffer.mma_type != "bf16xbf16":
        raise TypeError("bf16_mega_moe requires a BF16 SymmBuffer")
    sym_buffer._check_ready()
    if y.ndim != 2 or y.dtype != torch.bfloat16:
        raise ValueError("y must be BF16 [BS, H]")
    bs = y.shape[0]
    run_a3_mega_moe(
        sym_buffer.x[:bs],
        sym_buffer.topk_idx[:bs],
        sym_buffer.topk_weights[:bs],
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=y,
        cumulative_stats=cumulative_local_expert_recv_stats,
        activation_clamp=activation_clamp,
        discard_counts=cumulative_local_expert_recv_stats is None,
    )


# ---------------------------------------------------------------------------
# Pure NumPy CPU Mathematical Reference for Atlas A3 MegaMoE
# ---------------------------------------------------------------------------


def quantize_per_token_int8_np(x_fp32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic per-token symmetric INT8 quantization matching ``QuantizeBf16GmRow``."""
    import numpy as np

    x = np.asarray(x_fp32, dtype=np.float32)
    row_max = np.max(np.abs(x), axis=-1)
    inv_scale = np.where(row_max > 0.0, 127.0 / np.where(row_max > 0.0, row_max, 1.0), 127.0).astype(np.float32)
    dequant_scale = np.where(row_max > 0.0, row_max / 127.0, 1.0 / 127.0).astype(np.float32)
    q = np.clip(np.rint(x * inv_scale[..., None]), -127, 127).astype(np.int8)
    return q, dequant_scale


def msd_split_int8_np(q_int8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split signed INT8 codes into MSD high/low signed INT4 arrays in [-8, 7].

    Algebraic identity for every ``q in [-128, 127]``:
        ``16 * q_high + q_low + 8 == q``.
    """
    import numpy as np

    q = np.asarray(q_int8, dtype=np.int16)
    q_high = np.floor_divide(q, 16).astype(np.int8)
    q_low = ((q & 0x0F) - 8).astype(np.int8)
    return q_high, q_low


def _a3_linear_np(
    q_or_bf16: np.ndarray,
    tok_scale: np.ndarray | None,
    prepared: A3PreparedWeight,
    mma_type: str,
) -> np.ndarray:
    import numpy as np
    from .reference import bf16 as _bf16_round

    w = np.asarray(prepared.weight[0])
    s = None if prepared.scale is None else np.asarray(prepared.scale[0], dtype=np.float32)
    b = None if prepared.bias is None else np.asarray(prepared.bias[0], dtype=np.float32)

    if mma_type == "bf16xbf16":
        x_bf = _bf16_round(q_or_bf16)
        w_bf = _bf16_round(w)
        if w_bf.shape[0] == x_bf.shape[1] and w_bf.shape[1] != x_bf.shape[1]:
            return (x_bf @ w_bf).astype(np.float32)
        return (x_bf @ w_bf.T).astype(np.float32)

    if mma_type == "int8xint8":
        acc = q_or_bf16.astype(np.int32) @ w.astype(np.int32).T
        out = acc.astype(np.float32) * s[None, :] * tok_scale[:, None]
        if b is not None:
            out = out + b[None, :]
        return out.astype(np.float32)

    w_unpacked = unpack_int4_weights(w)
    q_hi, q_lo = msd_split_int8_np(q_or_bf16)
    acc_hi = q_hi.astype(np.int32) @ w_unpacked.astype(np.int32).T
    acc_lo = q_lo.astype(np.int32) @ w_unpacked.astype(np.int32).T
    out = (16.0 * acc_hi.astype(np.float32) + acc_lo.astype(np.float32)) * s[None, :]
    if b is not None:
        out = out + b[None, :]
    return (out * tok_scale[:, None]).astype(np.float32)


def _a3_swiglu_np(gmm1_fp32: np.ndarray, clamp_limit: float | None) -> np.ndarray:
    import numpy as np

    gate, up = np.split(gmm1_fp32.astype(np.float32), 2, axis=-1)
    if clamp_limit is not None:
        limit = np.float32(clamp_limit)
        gate = np.minimum(gate, limit)
        up = np.clip(up, -limit, limit)
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-gate.astype(np.float32)))
    return (gate * sig * up).astype(np.float32)


def _slice_expert_weight(proj: A3PreparedWeight, expert_idx: int) -> A3PreparedWeight:
    w = proj.weight[expert_idx : expert_idx + 1]
    s = None if proj.scale is None else proj.scale[expert_idx : expert_idx + 1]
    b = None if proj.bias is None else proj.bias[expert_idx : expert_idx + 1]
    return A3PreparedWeight(w, s, b, mma_type=proj.mma_type)


def a3_mega_moe_reference(
    rank_inputs: list[np.ndarray],
    rank_topk_ids: list[np.ndarray],
    rank_topk_weights: list[np.ndarray],
    rank_l1_weights: list,
    rank_l2_weights: list,
    *,
    mma_type: str = "int8xint4",
    rank_x_scales: list[np.ndarray] | None = None,
    rank_shared_l1_weights: list | None = None,
    rank_shared_l2_weights: list | None = None,
    activation_clamp: float | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Simulate a full multi-rank EP Atlas A3 MegaMoE forward pass on CPU.

    Models every stage of ``MegaMoeA3Op``:
    1. Source per-token dynamic INT8 quantization (or BF16 passthrough / pre-quantized INT8).
    2. Cross-rank dispatch & expert grouping.
    3. Grouped GEMM1 (BF16 / W8A8 INT32 / W4A8 MSD ``2 x INT4 -> 16*C_hi + C_lo + msd_bias``).
    4. FP32 SwiGLU (+ optional ``activation_clamp``) + intermediate re-quantization.
    5. Grouped GEMM2 + BF16 return into source combine slots.
    6. FP32 TopK-weighted reduction (ignoring ``topk_id < 0``) + optional shared experts -> BF16 ``y``.
    """
    if mma_type not in A3_MMA_TYPES:
        raise ValueError(f"Unsupported Atlas A3 mma_type={mma_type!r}")
    import numpy as np
    from .reference import bf16 as _bf16_round

    world_size = len(rank_inputs)
    if world_size < 1:
        raise ValueError("rank_inputs must be non-empty")

    prep_l1 = [_prepare_single_a3_projection(w, "l1", mma_type) for w in rank_l1_weights]
    prep_l2 = [_prepare_single_a3_projection(w, "l2", mma_type) for w in rank_l2_weights]
    local_experts = prep_l1[0].weight.shape[0]
    total_experts = world_size * local_experts

    # Stage 1: quantize/round source tokens once per rank.
    src_payloads = []
    src_scales = []
    for r in range(world_size):
        x_r = np.asarray(rank_inputs[r])
        if mma_type == "bf16xbf16":
            src_payloads.append(_bf16_round(x_r))
            src_scales.append(None)
        elif rank_x_scales is not None and rank_x_scales[r] is not None:
            src_payloads.append(np.asarray(x_r, dtype=np.int8))
            src_scales.append(np.asarray(rank_x_scales[r], dtype=np.float32))
        else:
            q_r, s_r = quantize_per_token_int8_np(_bf16_round(x_r))
            src_payloads.append(q_r)
            src_scales.append(s_r)

    combine_slots = [
        np.zeros((rank_inputs[r].shape[0], rank_topk_ids[r].shape[1], rank_inputs[r].shape[1]), dtype=np.float32)
        for r in range(world_size)
    ]
    expert_counts = [np.zeros((local_experts,), dtype=np.int32) for _ in range(world_size)]

    # Stages 2-6a: per destination rank & local expert compute + BF16 combine slot return.
    for dst_rank in range(world_size):
        for local_e in range(local_experts):
            global_e = dst_rank * local_experts + local_e
            rows = []
            row_scales = []
            metas = []
            for src_rank in range(world_size):
                ids = np.asarray(rank_topk_ids[src_rank], dtype=np.int32)
                tok_idx, k_idx = np.where(ids == global_e)
                for tok, k_slot in zip(tok_idx.tolist(), k_idx.tolist()):
                    rows.append(src_payloads[src_rank][tok])
                    if src_scales[src_rank] is not None:
                        row_scales.append(src_scales[src_rank][tok])
                    metas.append((src_rank, tok, k_slot))
            expert_counts[dst_rank][local_e] = len(rows)
            if not rows:
                continue

            batch_in = np.stack(rows, axis=0)
            batch_sc = None if mma_type == "bf16xbf16" else np.asarray(row_scales, dtype=np.float32)
            w1_e = _slice_expert_weight(prep_l1[dst_rank], local_e)
            w2_e = _slice_expert_weight(prep_l2[dst_rank], local_e)

            gmm1 = _a3_linear_np(batch_in, batch_sc, w1_e, mma_type)
            act = _a3_swiglu_np(gmm1, activation_clamp)
            if mma_type == "bf16xbf16":
                gmm2 = _a3_linear_np(_bf16_round(act), None, w2_e, mma_type)
            else:
                act_q, act_sc = quantize_per_token_int8_np(act)
                gmm2 = _a3_linear_np(act_q, act_sc, w2_e, mma_type)
            gmm2_bf16 = _bf16_round(gmm2)

            for row_i, (src_rank, tok, k_slot) in enumerate(metas):
                combine_slots[src_rank][tok, k_slot] = gmm2_bf16[row_i]

    # Stage 6b: FP32 TopK-weighted reduction + optional shared experts -> BF16 y.
    outputs = []
    for r in range(world_size):
        ids = np.asarray(rank_topk_ids[r], dtype=np.int32)
        weights = np.asarray(rank_topk_weights[r], dtype=np.float32)
        bs, k_num = ids.shape
        h_dim = rank_inputs[r].shape[1]
        acc = np.zeros((bs, h_dim), dtype=np.float32)
        for k_slot in range(k_num):
            valid = (ids[:, k_slot] >= 0) & (ids[:, k_slot] < total_experts)
            prob = np.where(valid, weights[:, k_slot], np.float32(0.0))[:, None]
            acc = acc + combine_slots[r][:, k_slot, :] * prob

        if rank_shared_l1_weights is not None and rank_shared_l1_weights[r] is not None:
            sw1_prep = _prepare_single_a3_projection(rank_shared_l1_weights[r], "shared_l1", mma_type)
            sw2_prep = _prepare_single_a3_projection(rank_shared_l2_weights[r], "shared_l2", mma_type)
            for s_idx in range(sw1_prep.weight.shape[0]):
                sw1_s = _slice_expert_weight(sw1_prep, s_idx)
                sw2_s = _slice_expert_weight(sw2_prep, s_idx)
                sgmm1 = _a3_linear_np(src_payloads[r], src_scales[r], sw1_s, mma_type)
                sact = _a3_swiglu_np(sgmm1, activation_clamp)
                if mma_type == "bf16xbf16":
                    sgmm2 = _a3_linear_np(_bf16_round(sact), None, sw2_s, mma_type)
                else:
                    sact_q, sact_sc = quantize_per_token_int8_np(sact)
                    sgmm2 = _a3_linear_np(sact_q, sact_sc, sw2_s, mma_type)
                acc = acc + sgmm2

        outputs.append(_bf16_round(acc))
    return outputs, expert_counts
