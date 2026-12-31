# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE public inputs, collective resources and native execution plans."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache, wraps
import importlib
import math
import numbers
import os
import sys
import threading
from typing import TYPE_CHECKING, NamedTuple

from ascend_deepep._runtime import Runtime, _physical_device_id, integer, warn_unclosed  # noqa: F401
from ascend_deepep._native import npu_api, require_native
from ascend_deepep._store import StoreGroup
from .validation import check_routing, collective_check  # noqa: F401

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup

    WeightPair = tuple[Tensor, Tensor]


# Bound ordinary dynamic plans. Graphs and explicit retains own their lifetimes.
_PLAN_CACHE_LIMIT = 128


class _PreparedProtocol(NamedTuple):
    local_bs: int
    bound: int
    all_equal: bool
    max_bs: int
    mean_bs: int


@lru_cache(maxsize=1)
def _extension():
    core = require_native("MegaMoE")
    if not hasattr(core, "create_megamoe_runtime"):
        raise RuntimeError("Install a wheel with the MegaMoE inference or BF16 component enabled")
    try:
        extension = importlib.import_module(__package__ + "._C")
    except ImportError as error:
        raise ImportError("Cannot load MegaMoE Beta: check matching Torch, torch_npu, CANN and SHMEM") from error
    if getattr(extension, "api_protocol", None) != 17:
        raise RuntimeError("MegaMoE Python/native versions differ; rebuild and reinstall the complete Beta wheel")
    if getattr(extension, "jit_enabled", False):
        from pathlib import Path
        import ascend_deepep

        extension.init_megamoe_jit(
            str(Path(ascend_deepep.__file__).resolve().parent), os.environ.get("ASCEND_HOME_PATH", "")
        )
    return extension


def _matching_hccl(dist, group):
    if not dist.is_initialized():
        return None
    pg = dist.group.WORLD if isinstance(group, StoreGroup) else group
    if pg is None or dist.get_backend(pg) != "hccl" or pg.rank() != group.rank() or pg.size() != group.size():
        return None
    return pg


def build_mode() -> str:
    """Return the installed MegaMoE build mode (full, w8a8_train, or bf16_train)."""
    return getattr(_extension(), "build_mode", "full")


def _check_build_mode(bf16_training: bool, w8a8_training: bool) -> None:
    _require_build_mode(build_mode(), bf16_training, w8a8_training)


def _require_build_mode(mode, bf16_training, w8a8_training):
    if mode == "full":
        return
    if bf16_training:
        if mode == "bf16_train":
            return
        feature = "BF16 training"
    elif w8a8_training:
        if mode == "w8a8_train":
            return
        feature = "W8A8 training"
    else:
        feature = "inference (need_grad=False)"
    raise RuntimeError(
        f"MegaMoE wheel built with DEEPEP_MEGAMOE_BUILD_MODE={mode} does not include {feature}. "
        "Install a compatible wheel or rebuild with DEEPEP_MEGAMOE_BUILD_MODE=full."
    )


_SPARSE_QP_SHIFT = 30
_SPARSE_LANES_TO_MODE = {0: 0, 4: 1, 12: 2}


def _resolve_megamoe_udma_sparse_lanes(udma_qps: int, token_qps: int, world_size: int = 0) -> int:
    """Resolve MegaMoE sparse per-peer UDMA QP spec (0=dense default, 4=4+8, 12=4+12)."""
    del world_size
    if not udma_qps:
        return 0
    dense = os.environ.get("DEEPEP_SHMEM_DENSE_QPS", "0")
    if dense not in ("0", "1"):
        raise ValueError("DEEPEP_SHMEM_DENSE_QPS must be 0 or 1")
    if token_qps != 32 or dense == "1":
        return 0
    raw = os.environ.get("DEEPEP_MEGAMOE_UDMA_QP_MODE")
    mode = (raw or "").strip().lower() or "dense"
    if mode in ("dense", "auto", "0", "off", "legacy"):
        return 0
    if mode in ("on_demand", "sparse", "sparse4", "sparse_4", "4", "4+8"):
        return 4
    if mode in ("sparse4w12", "sparse_4_12", "4+12", "12"):
        return 12
    raise ValueError(
        f"DEEPEP_MEGAMOE_UDMA_QP_MODE must be one of dense (default), on_demand, or sparse4w12 (4+12); got {raw!r}"
    )


def _encode_udma_stages_with_sparse(udma_stages: int, sparse_lanes: int) -> int:
    if not udma_stages or not sparse_lanes:
        return int(udma_stages)
    return int(udma_stages) | (_SPARSE_LANES_TO_MODE[sparse_lanes] << _SPARSE_QP_SHIFT)


class _MegaRuntime(Runtime):
    _megamoe = True

    def __init__(
        self,
        group,
        capacity,
        timeout=120,
        *,
        bf16=False,
        bf16_training=False,
        w8a8_training=False,
        backend="mte",
        udma_qps=0,
        udma_sparse_lanes=0,
        ranks_per_node=0,
        udma_token_qps=0,
        weight_arena=None,
        debug_collectives=False,
        **kwargs,
    ):
        self._bf16_context = None
        self._megamoe_train = bf16 or w8a8_training
        self._megamoe = not self._megamoe_train
        self._megamoe_backend = backend
        self._megamoe_udma_qps = udma_qps
        self._megamoe_udma_port_weighted_qps = udma_qps > 0
        self._megamoe_udma_sparse_lanes = udma_sparse_lanes if udma_qps > 0 else 0
        self._megamoe_ranks_per_node = ranks_per_node if self._megamoe_udma_sparse_lanes > 0 else 0
        self._megamoe_udma_token_qps = udma_token_qps if self._megamoe_udma_sparse_lanes > 0 else 0
        self._use_caller_stream = bf16 or w8a8_training
        self._weight_arena = weight_arena
        super().__init__(group, capacity, timeout, debug_collectives=debug_collectives, **kwargs)

    def close(self):
        # Drain the buffer's streams and close the window before invalidating
        # handles retained by older plans, including outstanding graphs.
        super().close()
        ctx = getattr(self, "_bf16_context", None)
        if ctx is not None:
            ctx._release()
            self._bf16_context = None

    def use_caller_stream(self):
        self.ensure_alive()
        # The buffer lock orders submissions on the host. Order the shared SHMEM window
        # on the device as well when successive calls use different streams.
        caller = npu_api().current_stream(self.device)
        if caller != self.stream:
            caller.wait_stream(self.stream)
            self.stream = caller
        return caller

    use_bf16_caller_stream = use_caller_stream


def _default_flexbal_max_recv_tokens(max_tokens: int, topk: int, world_size: int, home_experts: int) -> int:
    avg_rows = max_tokens * topk
    # Align with moonep_rank's 1.15x home-bypass threshold and 256-row HomeRowBudget.
    min_rows = max((avg_rows * 115 + 99) // 100, avg_rows + 256)
    aligned = (min_rows + 255) // 256 * 256
    worst_rows = max_tokens * world_size * min(topk, 2 * home_experts)
    return min(aligned, worst_rows)


def _routed_weight_layout(w1, w2, dimensions=None):
    if getattr(w1, "ndim", 0) == getattr(w2, "ndim", 0) == 3:
        for legacy in (False, True):
            e, n, h = (w1.shape[0], w1.shape[2], w1.shape[1]) if legacy else w1.shape
            if n % 2 or (dimensions is not None and (e, h, n // 2) != dimensions):
                continue
            expected_w2 = (e, n // 2, h) if legacy else (e, h, n // 2)
            if tuple(w2.shape) == expected_w2:
                return legacy, (e, h, n // 2)
    raise ValueError("Routed weights must use [E,2F,H]/[E,H,F] or [E,H,2F]/[E,F,H]")


def _pair(value, name):
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be (quantized_data, E8M0_scales)")
    return value


def _check_fp4_weight_format(weight, name):
    import torch_npu

    actual = torch_npu.get_npu_format(weight)
    # 请求 NZ(29) 不等于返回码必为29：torch_npu 将 FP4 C0=32 映射成 uint8 C0=16(50)。
    # 不能放行所有 NZ 子格式，uint8 C0=32(51) 并非本路径的打包布局。
    if actual not in (29, 50):
        raise ValueError(
            f"{name}: packed FP4 weights require NZ format 29 or 50 (NZ_C0_16), "
            f"got format={actual}, dtype={weight.dtype}, shape={tuple(weight.shape)}; "
            "call transform_weights_for_mega_moe on raw ND weights once"
        )


def _check_shared_fp8_weight_format(weight, name):
    import torch_npu

    actual = torch_npu.get_npu_format(weight)
    if actual not in (29, 51):
        raise ValueError(
            f"{name}: shared FP8 weights require NZ format 29 or 51 (NZ_C0_32), got format={actual}; "
            "call transform_weights_for_mega_moe(..., shared=True) on raw ND weights once"
        )


def _check_dimensions(
    integer,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    num_shared_experts,
    mma_type,
    activation,
    size,
    ranks_per_node,
    timeout,
    *,
    max_tokens,
    check_world=True,
):
    bf16 = mma_type == "bf16xbf16"
    integer("num_experts", num_experts, 1, 2048 if bf16 else 16384)
    integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 1, max_tokens)
    integer("num_topk", num_topk, 1, min(32, num_experts))
    integer("hidden", hidden, 256 if bf16 else 1024, 131072 if bf16 else 8192)
    integer("intermediate_hidden", intermediate_hidden, 256, 131072 if bf16 else 4096)
    integer("num_shared_experts", num_shared_experts, 0, 8)
    if check_world:
        integer("world_size", size, 2, 1024 if bf16 else 128)
    integer("ranks_per_node", ranks_per_node, 0, size)
    integer("timeout", timeout, 1, 3600 if bf16 else 300)
    if hidden % (256 if bf16 else 64) or intermediate_hidden % (256 if bf16 else 128):
        divisors = (256, 256) if bf16 else (64, 128)
        raise ValueError(f"hidden must be divisible by {divisors[0]}; intermediate_hidden by {divisors[1]}")
    if activation != "swiglu" or mma_type not in {"fp8xfp4", "fp8xfp8", "bf16xbf16"}:
        raise ValueError("Only SwiGLU with fp8xfp4, fp8xfp8 or bf16xbf16 is supported")


def _check_save_options(need_grad, debug_collectives, save_dispatched_x, gmm1_save_type):
    if type(need_grad) is not bool or type(debug_collectives) is not bool or type(save_dispatched_x) is not bool:
        raise TypeError("need_grad, debug_collectives and save_dispatched_x must be bool")
    if gmm1_save_type not in {"bf16", "none", "mxfp8"}:
        raise ValueError("gmm1_save_type must be bf16, none or mxfp8")


def _bf16_buffer_size(ext, max_tokens, hidden, intermediate, topk, size, home, max_recv_tokens, need_grad):
    if not getattr(ext, "bf16_enabled", False):
        raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
    return int(ext.bf16_buffer_size(max_tokens, hidden, intermediate, topk, size, home, max_recv_tokens, need_grad))


class SymmBuffer:
    """Collective resource owner. All ranks construct/call/destroy in the same order.

    ProcessGroup and StoreGroup distribute the SHMEM UID from group rank zero.
    Set DEEPEP_SHMEM_ENDPOINT on every rank to use endpoint bootstrap instead.

    num_experts is global; intermediate_hidden is the post-SwiGLU width.
    Calls use nonempty batches and serialize on one device stream per buffer.
    A8W4 and A4W4 use the LL pre-quant route-weight path by default when
    num_max_tokens_per_rank <= 1024. Pass route_weight_before_quant=False to
    use the LL post-GMM2 route-weight path in that range.
    Set variable_token_counts=False to force the fixed-count protocol. If omitted,
    optimized W4 plans accept different local batch sizes at every capacity.
    The selected MTE or LL protocol handles actual rows without padding.
    Ordinary MTE supports capacities up to 65536 for both W4 modes, subject
    to symmetric window and workspace limits. Above 1024, both modes default
    to routing weights applied after GMM2.
    Shared experts never use route weights.
    Differentiable BF16 forwards retain independent states for their backwards.
    """

    _ll_view = False
    _ll_heap_offset = 0
    _wave_rows = 0
    # Keep access to the creating extension even for inference, where
    # _training_api is deliberately unset.
    _buffer_api = sys.modules[__name__]
    _training_api = None
    _w8a8_training = False
    _w8a8_buffer = False

    @staticmethod
    def mixed_ll(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts=1,
        *,
        ranks_per_node=None,
        timeout=120,
        variable_token_counts: bool | None = None,
        route_weight_before_quant: bool = True,
        modes: tuple[str, ...] = ("a8w4", "a4w4", "a8w8"),
    ):
        """Share one MTE session across .a4w4/.a8w4 (S0/S1) and .a8w8 (S0).

        Only selected views are allocated. The other attributes are None.
        Weighting and variable counts apply to W4 only. W4 counts may vary by default
        at every capacity. Call owner.prepare(local_bs) on every rank when
        any count changes. A8W8 requires an equal-size prepare. Submit modes
        in the same order on all ranks and destroy the owner when finished.
        """
        from .mixed_ll import MixedLL

        if ranks_per_node is None:
            ranks_per_node = min(group.size(), 8)
        return MixedLL(
            group,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            num_shared_experts,
            ranks_per_node,
            timeout,
            variable_token_counts,
            route_weight_before_quant,
            modes,
        )

    def __init__(
        self,
        group: ProcessGroup | StoreGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_shared_experts: int = 0,
        mma_type: str = "fp8xfp4",
        activation: str = "swiglu",
        *,
        ranks_per_node: int | None = None,
        timeout: int = 120,
        need_grad: bool = False,
        flexbal: bool = False,
        route_weight_before_gmm2: bool | None = None,
        gmm1_save_type: str = "bf16",
        max_recv_tokens: int | None = None,
        debug_collectives: bool = False,
        save_dispatched_x: bool = False,
        route_weight_before_quant: bool | None = None,
        variable_token_counts: bool | None = None,
        redispatch_x: bool = False,
        shared_gmm1_save_type: str = "bf16",
        forward_dispatch: str | None = None,
        forward_combine: str | None = None,
        backward_redispatch: str | None = None,
        backward_dispatch: str | None = None,
        backward_combine: str | None = None,
        _extra_symmetric_bytes: int = 0,
        _external_buffers=(),
        udma_stages: int | None = None,
        _reserve_replica_weight_qps: bool = False,
        symmetric_weight_layers: int = 0,
        _symmetric_weight_layer_bytes: int = 0,
        base: SymmBuffer | None = None,
    ):
        import torch
        import torch.distributed as dist

        if not isinstance(group, (StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or an initialized ProcessGroup explicitly")
        size = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        is_bf16 = mma_type == "bf16xbf16"
        if ranks_per_node is None:
            ranks_per_node = min(size, 8) if (is_bf16 and (size <= 8 or size % 8 == 0)) else 0
        stages = (forward_dispatch, forward_combine, backward_redispatch, backward_dispatch, backward_combine)
        mte_capable = True
        urma_capable = False
        urma_clos = False
        session_backend = "mte"
        use_ll = False
        self._use_28_core = False
        fallback_bytes = 0
        # Keep user requirements separate from defaults that may adapt to
        # an old weight layout. All ranks must agree on fallback permission.
        self._allow_legacy = route_weight_before_quant is not True and variable_token_counts is not True
        error = None
        udma_qps = token_qps = udma_sparse_lanes = 0
        # Only the most recent successful collective defines a live protocol.
        # Cached plans for older local sizes must never select the wire format.
        self._prepared_protocol = None
        try:
            integer("num_experts", num_experts, 1, 2048 if is_bf16 else 16384)
            integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 1, 65536)
            integer("num_topk", num_topk, 1, min(32, num_experts))
            integer("hidden", hidden, 256, 131072 if is_bf16 else 8192)
            integer("intermediate_hidden", intermediate_hidden, 256, 131072 if is_bf16 else 16384)
            integer("num_shared_experts", num_shared_experts, 0, 8)
            integer("world_size", size, 2, 1024 if is_bf16 else 128)
            integer("ranks_per_node", ranks_per_node, 0, size)
            integer("timeout", timeout, 1, 3600 if is_bf16 else 300)
            if activation not in ("swiglu", "swiglu_soft_clamp") or mma_type not in {
                "fp8xfp4",
                "fp4xfp4",
                "fp8xfp8",
                "bf16xbf16",
            }:
                raise ValueError("Only SwiGLU with fp8xfp4, fp4xfp4, fp8xfp8 or bf16xbf16 is supported")
            from .backend import (
                default_preweight,
                ll_eligible,
                mte_config_supported,
                select_session_backend,
                urma_config_supported,
            )

            if activation == "swiglu_soft_clamp" and mma_type != "fp8xfp4":
                raise ValueError("Soft clamp requires FP8xFP4")
            if route_weight_before_quant is None:
                route_weight_before_quant = default_preweight(mma_type, num_max_tokens_per_rank)
            elif type(route_weight_before_quant) is not bool:
                raise TypeError("route_weight_before_quant must be bool or None")
            if variable_token_counts is None:
                variable_token_counts = mma_type in ("fp8xfp4", "fp4xfp4")
            elif type(variable_token_counts) is not bool:
                raise TypeError("variable_token_counts must be bool or None")
            shape = (
                size,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                mma_type,
                num_shared_experts,
            )
            if not is_bf16:
                self._use_28_core = bool(getattr(_extension(), "_is_28_core", lambda: False)())
            if activation == "swiglu" and mma_type in ("fp8xfp4", "fp4xfp4"):
                local = ranks_per_node or int(os.environ.get("LOCAL_WORLD_SIZE") or 0)
                use_ll = ll_eligible(
                    size,
                    local,
                    num_experts,
                    num_shared_experts,
                    hidden,
                    intermediate_hidden,
                    num_topk,
                    num_max_tokens_per_rank,
                    mma_type,
                    route_weight_before_quant,
                    variable_token_counts,
                    need_grad,
                ) and (size <= 8 or _matching_hccl(dist, group) is not None)
                if use_ll:
                    ranks_per_node = local
            if is_bf16:
                if hidden % 256 or intermediate_hidden % 256:
                    raise ValueError("hidden must be divisible by 256; intermediate_hidden by 256")
            elif not use_ll:
                ext_probe = _extension()
                mte_capable = mte_config_supported(*shape)
                urma_ok = urma_config_supported(ext_probe, *shape)
                if hidden % 64 or intermediate_hidden % 128:
                    raise ValueError("hidden must be divisible by 64; intermediate_hidden by 128")
                if mma_type == "fp4xfp4" and not mte_capable:
                    raise ValueError("A4W4 MTE requires H aligned to 256, I <= 4096, S0/S1 and capacity <= 65536")
                if not mte_capable and not urma_ok:
                    if hidden < 1024 or intermediate_hidden > 4096:
                        raise ValueError("Shape outside MTE bounds [H>=1024, I<=4096] and unsupported by URMA")
                session_backend = select_session_backend(
                    ext_probe,
                    *shape,
                    require_optimized=route_weight_before_quant or variable_token_counts,
                    postweighted_28=self._use_28_core and not route_weight_before_quant,
                )
                if self._ll_view or activation == "swiglu_soft_clamp":
                    if not mte_capable:
                        raise ValueError("The requested transport requires a native MTE plan")
                    session_backend = "mte"
                urma_capable = session_backend == "urma"
                if (
                    mma_type == "fp8xfp4"
                    and hidden % 256
                    and not urma_capable
                    and (route_weight_before_quant or variable_token_counts)
                ):
                    if self._allow_legacy:
                        route_weight_before_quant = variable_token_counts = False
                    else:
                        raise ValueError("Preweighted or variable-length A8W4 on MTE requires H aligned to 256")
                if urma_capable:
                    raw_urma_clos = os.environ.get("DEEPEP_MEGAMOE_URMA_CLOS", "").strip()
                    if raw_urma_clos not in ("", "0", "1"):
                        raise ValueError("DEEPEP_MEGAMOE_URMA_CLOS must be 0 or 1")
                    urma_clos = raw_urma_clos == "1"
            if type(redispatch_x) is not bool:
                raise TypeError("redispatch_x must be bool")
            if redispatch_x and not (is_bf16 and need_grad):
                raise ValueError("redispatch_x requires BF16 training")
            if shared_gmm1_save_type != "bf16":
                raise ValueError("shared_gmm1_save_type must be bf16")
            if is_bf16 and need_grad and num_shared_experts and not save_dispatched_x:
                redispatch_x = True
            elif mma_type not in ("fp8xfp4", "fp4xfp4", "bf16xbf16") and num_shared_experts:
                raise ValueError("Shared experts currently require FP8xFP4 weights")
            if type(route_weight_before_quant) is not bool or type(variable_token_counts) is not bool:
                raise TypeError("route_weight_before_quant and variable_token_counts must be bool")
            if variable_token_counts and mma_type not in ("fp8xfp4", "fp4xfp4"):
                raise ValueError("Variable token counts require A8W4 or A4W4")
            if route_weight_before_quant and mma_type not in ("fp8xfp4", "fp4xfp4"):
                raise ValueError("Pre-quantization route weighting requires W4")
            if num_experts % size or num_experts // size > (64 if is_bf16 else 128):
                raise ValueError(f"Experts must divide EP, with at most {64 if is_bf16 else 128} local experts")
            integer("_extra_symmetric_bytes", _extra_symmetric_bytes, 0, (1 << 62) - 1)
            if _extra_symmetric_bytes and not is_bf16:
                raise ValueError("Additional symmetric storage requires BF16")
            _check_save_options(need_grad, debug_collectives, save_dispatched_x, gmm1_save_type)
            if route_weight_before_gmm2 is None:
                route_weight_before_gmm2 = bool(need_grad)
            elif type(route_weight_before_gmm2) is not bool:
                raise TypeError("route_weight_before_gmm2 must be bool or None")
            if need_grad and not route_weight_before_gmm2:
                raise ValueError("Training requires route_weight_before_gmm2=True")
            if mma_type in ("fp8xfp4", "fp4xfp4") and route_weight_before_gmm2:
                raise ValueError("route_weight_before_gmm2 is only supported for bf16xbf16 and fp8xfp8")
            if is_bf16:
                if max_recv_tokens is None and not need_grad:
                    max_recv_tokens = _extension()._inference_max_recv_tokens(
                        num_max_tokens_per_rank, size, num_topk, num_experts // size
                    )
                integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif save_dispatched_x or need_grad or max_recv_tokens is not None or gmm1_save_type != "bf16":
                raise ValueError("Training and receive-capacity settings require bf16xbf16")
            if ranks_per_node and size % ranks_per_node:
                raise ValueError("ranks_per_node must divide EP (contiguous node-major ranks)")
            bf16_training = is_bf16 and need_grad is True
            udma_available = is_bf16 and hasattr(_extension(), "training_udma_qps")
            if udma_stages is None:
                if bf16_training:
                    udma_stages = getattr(_extension(), "bf16_default_udma_stages", 0)
                elif udma_available:
                    # Default BF16 inference to ForwardDispatch | ForwardCombine UDMA.
                    # Small-BS Decode callers can explicitly pass forward_dispatch="mte", forward_combine="mte".
                    udma_stages = 3
                else:
                    udma_stages = 0
            integer("udma_stages", udma_stages, 0, 31)
            for i, engine in enumerate(stages):
                if engine not in (None, "mte", "udma"):
                    raise ValueError("Stage transport must be mte or udma")
                if engine is not None and (not is_bf16 or (i >= 2 and not need_grad)):
                    raise ValueError("Transport settings require BF16; backward stages require training")
                if engine == "udma" and not udma_available:
                    raise ValueError("UDMA requires a wheel built with DEEPEP_MEGAMOE_UDMA=ON")
                if engine == "udma":
                    udma_stages |= 1 << i
                elif engine == "mte":
                    udma_stages &= ~(1 << i)
            if _external_buffers:
                raise ValueError("Legacy external VMM buffers were replaced by SymmetricWeightArena")
            integer("symmetric_weight_layers", symmetric_weight_layers, 0, 1024)
            integer("_symmetric_weight_layer_bytes", _symmetric_weight_layer_bytes, 0, (1 << 62) - 1)
            if symmetric_weight_layers and not bf16_training:
                raise ValueError("symmetric_weight_layers requires BF16 training SymmBuffer")
            if udma_stages:
                if not is_bf16:
                    raise ValueError("UDMA stage mask requires BF16")
                if not bf16_training and (udma_stages & ~3):
                    raise ValueError("Backward UDMA stages require BF16 training")
                get_qps = getattr(_extension(), "training_udma_qps", None)
                if get_qps is None:
                    raise ValueError("UDMA requires a wheel built with DEEPEP_MEGAMOE_UDMA=ON")
                token_qps = int(get_qps())
                udma_qps = token_qps
                if _reserve_replica_weight_qps and bf16_training and udma_stages & 1:
                    # Ascend950 SDK ACLSHMEM_MAX_QP_NUM. Preserve every token QP.
                    udma_qps = max(token_qps, min(2 * token_qps, 56))
            udma_sparse_lanes = (
                _resolve_megamoe_udma_sparse_lanes(udma_qps, token_qps, world_size=size) if bf16_training else 0
            )
            if base is not None:
                if self._ll_view:
                    raise ValueError("base cannot be combined with mixed_ll views")
                if not isinstance(base, SymmBuffer) or base._ll_view:
                    raise TypeError("base must be a primary MegaMoE SymmBuffer")
                base._runtime.ensure_alive()
                base_size = base.group.size() if isinstance(base.group, StoreGroup) else dist.get_world_size(base.group)
                base_rank = base.group.rank() if isinstance(base.group, StoreGroup) else dist.get_rank(base.group)
                cur_rank = group.rank() if isinstance(group, StoreGroup) else dist.get_rank(group)
                if base_size != size or base_rank != cur_rank:
                    raise ValueError("base SymmBuffer must match this EP group rank and world size")
                # BF16 and quantized buffers initialize different runtimes. A8W4 and A4W4 can share one.
                base_is_bf16 = base.mma_type == "bf16xbf16"
                if base_is_bf16 != is_bf16:
                    raise ValueError("base SymmBuffer precision family must match (quantized vs bf16)")
                if use_ll and not base.uses_ll:
                    raise ValueError("LL SymmBuffer with base= requires a base SymmBuffer with LL enabled")
                if not is_bf16 and not use_ll:
                    if base._session_backend == "mte" and session_backend == "urma":
                        if not mte_capable:
                            raise ValueError("Cannot attach a URMA-only SymmBuffer to an MTE base SymmBuffer")
                        session_backend = "mte"
                        urma_capable = False
                    elif base._urma_capable and urma_capable:
                        # Two URMA views sharing the same symmetric URMA heap offset
                        # deadlock on device because their URMA plan metadata collides.
                        if mte_capable:
                            session_backend = "mte"
                            urma_capable = False
                        else:
                            raise ValueError(
                                "Cannot attach a URMA-only SymmBuffer to a URMA base SymmBuffer "
                                "sharing the same URMA window"
                            )
                    if base.uses_ll:
                        raise ValueError("Non-LL SymmBuffer cannot attach to an LL-only base SymmBuffer")
        except (TypeError, ValueError, ImportError, RuntimeError) as failure:
            error = str(failure)
        # 在进入 SHMEM 之前共同校验布局，不能各 rank 各自选择通信偏移。
        config = (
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
            need_grad,
            route_weight_before_gmm2,
            gmm1_save_type,
            max_recv_tokens,
            debug_collectives,
            save_dispatched_x,
            route_weight_before_quant,
            variable_token_counts,
            self._allow_legacy,
            self._use_28_core,
            session_backend,
            use_ll,
            redispatch_x,
            _extra_symmetric_bytes,
            udma_stages,
            udma_qps,
            urma_clos,
        )
        if self._ll_view:
            config += ("mixed_ll",)
        if udma_sparse_lanes:
            config += (udma_sparse_lanes,)
        if symmetric_weight_layers:
            layer_bytes = _symmetric_weight_layer_bytes or (
                ((6 * (num_experts // size) * hidden * intermediate_hidden + 511) // 512) * 512
            )
            config += (symmetric_weight_layers, layer_bytes)
        else:
            layer_bytes = 0
        if base is not None:
            config += ("base", base._session_backend, base.uses_ll)
        collective_check(group, "configuration", error, config)
        ext = _extension()
        mte_symm_bytes = 0
        urma_symm_bytes = 0
        mte_max_tokens = num_max_tokens_per_rank
        prefix_ws = 0
        if is_bf16:
            if need_grad:
                _check_build_mode(True, False)
            capacity = _bf16_buffer_size(
                ext,
                num_max_tokens_per_rank,
                hidden,
                intermediate_hidden,
                num_topk,
                size,
                num_experts // size,
                max_recv_tokens,
                route_weight_before_gmm2,
            )
        else:
            if not getattr(ext, "quantized_enabled", True):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            # A4W4 always needs Wave. Only preweighted routes carry K floats per token.
            a4_size = {}
            if mma_type == "fp4xfp4":
                a4_size = dict(is_a4w4=True, route_weight_before_quant=route_weight_before_quant)
            mte_rows = num_max_tokens_per_rank
            if mte_capable:
                req_opt = mma_type == "fp4xfp4" or route_weight_before_quant or variable_token_counts
                can_slice = (
                    self._use_28_core
                    and mma_type in ("fp8xfp4", "fp4xfp4")
                    and not use_ll
                    and not urma_capable
                    and hidden % 256 == 0
                )
                try:
                    while True:
                        try:
                            mte_symm_bytes = int(
                                ext.buffer_size(
                                    size,
                                    num_experts // size,
                                    mte_rows,
                                    num_topk,
                                    hidden,
                                    req_opt,
                                    **a4_size,
                                    **({"native_ll": True} if use_ll else {}),
                                    **({"double_combine": True} if self._wave_rows else {}),
                                )
                            )
                            break
                        except RuntimeError as error:
                            if (
                                not can_slice
                                or mte_rows <= 1
                                or not str(error).startswith(
                                    (
                                        "Wave window exceeds symmetric heap capacity",
                                        "MegaMoE legacy SHMEM needs ",
                                        "MegaMoE optimized SHMEM needs ",
                                    )
                                )
                            ):
                                raise
                            # Keep the original single window, including legacy
                            # layouts and replay, whenever it fits. Only a
                            # segmented invocation needs two BF16 return banks.
                            bank_rows = (1 << 30) // (4 * hidden * num_topk)
                            parts = max(2, (mte_rows + bank_rows - 1) // bank_rows)
                            mte_rows = (mte_rows + parts - 1) // parts
                            self._wave_rows = mte_rows
                except RuntimeError:
                    if not urma_capable:
                        raise
                    lo, hi, best_tok, best_bytes = 1, num_max_tokens_per_rank, 0, 0
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        try:
                            b_mid = int(ext.buffer_size(size, num_experts // size, mid, num_topk, hidden, req_opt))
                            best_tok, best_bytes = mid, b_mid
                            lo = mid + 1
                        except RuntimeError:
                            hi = mid - 1
                    mte_max_tokens = best_tok
                    mte_symm_bytes = best_bytes
                    if mte_max_tokens == 0:
                        mte_capable = False
            # Keep the segmented plan for routed-only execution, including the BF16 shared-expert fallback.
            # Only ordinary S1 W4 with the compact row kernel can share the
            # packed input tail with the start of a single Combine bank.
            if self._wave_rows and not self._ll_view and num_shared_experts == 1 and hasattr(ext, "_prefix_capacity"):
                prefix_window, prefix_ws = ext._prefix_capacity(
                    size,
                    num_experts // size,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    self._wave_rows,
                    mma_type == "fp4xfp4",
                    route_weight_before_quant,
                )
                mte_symm_bytes = max(mte_symm_bytes, prefix_window)
            if urma_capable:
                urma_symm_bytes = int(
                    ext.buffer_size(
                        size,
                        num_experts // size,
                        num_max_tokens_per_rank,
                        num_topk,
                        hidden,
                        False,
                        "urma",
                        route_weight_before_quant,
                    )
                )
            # In auto mode an ordinary forward may still be requested with
            # external input, RMSNorm or a different weight layout. Keep its
            # symmetric address range disjoint from the LL epoch words.
            if use_ll and not self._ll_view and base is None and mte_config_supported(*shape):
                fallback_bytes = int(
                    ext.buffer_size(
                        size, num_experts // size, num_max_tokens_per_rank, num_topk, hidden, True, **a4_size
                    )
                )
            if use_ll and not self._ll_view and base is None:
                # Reserve headroom for either Wave fallback or one child LL view
                # (e.g. DSpark draft) sharing this runtime via base=.
                ll_spare = min(mte_symm_bytes, max(0, (1152 << 20) - mte_symm_bytes))
                extra_bytes = max(fallback_bytes, ll_spare)
                capacity = mte_symm_bytes + urma_symm_bytes + extra_bytes
            else:
                capacity = mte_symm_bytes + urma_symm_bytes + fallback_bytes
        # Balanced BF16 owns an explicitly disjoint suffix. Keep the original
        # payload extent for its offset, and preserve Runtime's 2-MiB alignment.
        self._base_symmetric_bytes = capacity
        if _extra_symmetric_bytes:
            alignment = 2 << 20
            capacity = (capacity + _extra_symmetric_bytes + alignment - 1) // alignment * alignment
        self._owns_runtime = base is None and not self._ll_view
        self._shared_base = base
        self._ll_heap_end = mte_symm_bytes if (use_ll and base is None and not self._ll_view) else 0
        self._urma_heap_offset = base._mte_symm_bytes if base is not None else mte_symm_bytes
        self._lock = base._lock if base is not None else threading.Lock()
        self._device = torch.device(f"npu:{npu_api().current_device()}")
        self._plan = self._plan_bs = None
        self._plans_by_key = OrderedDict()
        self._urma_anchor = None
        self._retained_plan_keys = set()
        self._shared_workspace = None
        self._fallback_workspace = None
        self._mte_context = None
        self._mte_capable = mte_capable
        self._mte_max_tokens = mte_max_tokens
        self._urma_capable = urma_capable
        self._urma_clos = urma_clos
        self._session_backend = session_backend
        self._use_ll = use_ll
        self._fallback_bytes = fallback_bytes
        self._agreed_ll = None
        self.activation = activation
        self._registered = None
        self._mte_symm_bytes = mte_symm_bytes
        self._prefix_capable = bool(prefix_ws)
        self._urma_symm_bytes = urma_symm_bytes
        self.route_weight_before_quant = route_weight_before_quant
        self.variable_token_counts = variable_token_counts
        self.group, self.num_experts = group, num_experts
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts, self.mma_type = num_shared_experts, mma_type
        self.ranks_per_node = ranks_per_node
        self._udma_stages = udma_stages
        self._udma_qps = udma_qps
        self._udma_sparse_lanes = udma_sparse_lanes
        self._launch_udma_stages = _encode_udma_stages_with_sparse(udma_stages, udma_sparse_lanes)
        self._replica_weight_udma = udma_qps > token_qps
        self.redispatch_x = redispatch_x
        self.shared_gmm1_save_type = shared_gmm1_save_type
        self.save_dispatched_x = save_dispatched_x and not redispatch_x
        self.dispatch_rebuilder = None
        self.need_grad, self.gmm1_save_type = need_grad, gmm1_save_type
        self.route_weight_before_gmm2 = route_weight_before_gmm2
        self.max_recv_tokens = max_recv_tokens
        self._plan_key = None
        # A captured plan can outlive its cache entry when another plan
        # retains their shared scratch. Pin each distinct instance.
        self._graph_plans = {}
        self._ll_panels = None
        self._ll_graph_panels = {}
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        self._symmetric_weight_layers = symmetric_weight_layers
        self._symmetric_weight_layer_bytes = layer_bytes
        self._symmetric_weight_arena = None
        self._symmetric_weight_range = None
        error = None
        try:
            if base is not None:
                base_cap = int(base._runtime.native.capacity)
                if is_bf16:
                    if capacity > base_cap:
                        raise ValueError(f"base SymmBuffer capacity {base_cap} < required {capacity}")
                elif use_ll:
                    if base._ll_heap_end + mte_symm_bytes > base_cap:
                        raise ValueError(
                            f"base SymmBuffer has insufficient LL headroom: "
                            f"{base._ll_heap_end} + {mte_symm_bytes} > {base_cap}"
                        )
                else:
                    if mte_capable and mte_symm_bytes > base._mte_symm_bytes:
                        raise ValueError(
                            f"base SymmBuffer MTE window {base._mte_symm_bytes} < required {mte_symm_bytes}"
                        )
                    if urma_capable and urma_symm_bytes > base._urma_symm_bytes:
                        raise ValueError(
                            f"base SymmBuffer URMA window {base._urma_symm_bytes} < required {urma_symm_bytes}"
                        )
            self.allocate_inputs()
            if not is_bf16 and not urma_capable and hasattr(ext, "max_workspace_bytes"):
                ws_bytes = int(
                    ext.max_workspace_bytes(
                        hidden,
                        intermediate_hidden,
                        num_topk,
                        num_experts // size,
                        size,
                        mte_rows,
                        mma_type in ("fp8xfp4", "fp4xfp4"),
                        num_shared_experts,
                        ranks_per_node,
                        route_weight_before_quant,
                        variable_token_counts,
                        False,
                        0,
                        **({"is_a4w4": True} if mma_type == "fp4xfp4" else {}),
                        **({"native_ll": True} if use_ll else {}),
                        **({"banked": True} if self._wave_rows else {}),
                    )
                )
                ws_bytes = max(ws_bytes, prefix_ws)
                if ws_bytes > 0:
                    base_ws = None if base is None else base._shared_workspace
                    if base_ws is not None and base_ws.numel() >= ws_bytes:
                        self._shared_workspace = base_ws
                    else:
                        self._shared_workspace = torch.empty((ws_bytes,), dtype=torch.uint8, device=self._device)
                        if base is not None:
                            base._shared_workspace = self._shared_workspace
            if symmetric_weight_layers:
                physical_device = _physical_device_id(
                    self._device.index, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
                )
                self._symmetric_weight_arena = require_native("MegaMoE")._SymmetricWeightArena(
                    symmetric_weight_layers * layer_bytes, physical_device
                )
        except Exception as failure:
            error = str(failure)
        # 输入分配失败先通知所有 rank，再进入 SHMEM，避免其他 rank 已在建链等待。
        collective_check(group, "input allocation", error, bool(prefix_ws) if self._wave_rows else None)
        runtime_kwargs = dict(
            bf16=is_bf16,
            bf16_training=is_bf16 and need_grad,
            udma_qps=udma_qps,
            udma_sparse_lanes=udma_sparse_lanes,
            ranks_per_node=ranks_per_node,
            udma_token_qps=token_qps,
            weight_arena=self._symmetric_weight_arena,
            debug_collectives=debug_collectives,
        )
        if session_backend != "mte":
            runtime_kwargs["backend"] = session_backend
        if self._ll_view:
            # The owner will partition the symmetric window after collective sizing.
            return
        if base is not None:
            self._runtime = base._runtime
            if use_ll:
                offset = base._ll_heap_end
                self._ll_heap_offset = offset
                try:
                    self._bind_window(other=base._registered)
                except BaseException:
                    self._clear_layer_resources()
                    raise
                base._ll_heap_end = offset + mte_symm_bytes
                # Disable base fallback if this child LL window overlaps base's fallback range.
                if base._fallback_bytes and offset < base._mte_symm_bytes + base._fallback_bytes:
                    base._fallback_bytes = 0
            return
        self._runtime = _MegaRuntime(group, capacity, timeout, **runtime_kwargs)
        if self._symmetric_weight_arena is not None:
            arena = self._symmetric_weight_arena
            self._symmetric_weight_range = (arena.local_address(0, 1), arena.symmetric_address(0, 1), arena.size)
        if use_ll:
            try:
                self._bind_window()
            except BaseException:
                self._clear_layer_resources()
                raise
        if is_bf16:
            self._runtime.barrier()

    @wraps(__init__)
    def __new__(cls, *args, **kwargs):
        if cls is SymmBuffer:
            mma_type = args[7] if len(args) > 7 else kwargs.get("mma_type", "fp8xfp4")
            flexbal = kwargs.get("flexbal", False)
            if type(flexbal) is not bool:
                raise TypeError("flexbal must be bool")
            if mma_type == "fp8xfp8":
                if kwargs.get("need_grad", False) is False:
                    _check_build_mode(False, False)
                from ._w8a8_api import W8A8Buffer

                return object.__new__(W8A8Buffer)
            if mma_type == "bf16xbf16" and flexbal:
                from .balancing import BalancedBF16Buffer

                return object.__new__(BalancedBF16Buffer)
            if flexbal:
                raise ValueError("flexbal=True is only supported for bf16xbf16 and fp8xfp8")
        return object.__new__(cls)

    def _symmetric_weight_addresses(self, planes):
        sym_range = getattr(self, "_symmetric_weight_range", None)
        if sym_range is None:
            return ()
        local, symmetric, size = sym_range
        offsets = tuple(plane.data_ptr() - local for plane in planes)
        registered = tuple(0 <= offset <= size - plane.nbytes for offset, plane in zip(offsets, planes))
        if all(registered):
            return tuple(symmetric + offset for offset in offsets)
        if any(registered):
            raise ValueError("All weight planes must belong to the same SymmetricWeightArena")
        return ()

    def _bf16_symmetric_slot_views(self, slot: int, home: int, ffn: int, hidden: int):
        import torch

        if (
            self._symmetric_weight_arena is None
            or type(slot) is not int
            or not 0 <= slot < self._symmetric_weight_layers
        ):
            raise ValueError("Select a registered symmetric weight layer slot")
        arena = self._symmetric_weight_arena
        keepalive = arena.keepalive()
        view = _extension()._symmetric_weight_view
        w1_bytes = home * 2 * ffn * hidden * 2
        w2_bytes = home * hidden * ffn * 2
        base = slot * self._symmetric_weight_layer_bytes
        if w1_bytes + w2_bytes > self._symmetric_weight_layer_bytes:
            raise ValueError("BF16 weights exceed the registered symmetric layer slot")
        w1 = view(self.x, arena.local_address(base, w1_bytes), (home, 2 * ffn, hidden), torch.bfloat16, keepalive)
        w2 = view(
            self.x, arena.local_address(base + w1_bytes, w2_bytes), (home, hidden, ffn), torch.bfloat16, keepalive
        )
        return w1, w2

    def _ll_streams(self, compatible, routed, shared, packed, capturing, *, legacy=False):
        """Select the wire protocol once under the buffer lock, before plan lookup."""
        from .ll_weights import streams

        if self._agreed_ll is False:
            return None
        if self._agreed_ll is True:
            if not compatible:
                raise ValueError("LL inputs or epilogue changed; call prepare collectively before switching")
            return streams(self, routed, shared, packed, capturing)
        if capturing:
            raise RuntimeError("Warm up LL selection before graph capture")

        # Conversion can reject a rank's FP4 exponents. Do not let any rank
        # publish LL tickets until all have successfully prepared their weights.
        panels = error = None
        if compatible:
            try:
                panels = streams(self, routed, shared, packed, False)
            except Exception as exc:
                if not self._fallback_bytes or not isinstance(exc, ValueError):
                    error = f"{type(exc).__name__}: {exc}"
        elif not self._fallback_bytes:
            error = "LL requires registered inputs, contiguous W4 weights, SwiGLU and no replay or RMSNorm"
        local = (panels is not None, error, legacy)
        if isinstance(self.group, StoreGroup):
            choices = self.group.all_gather(local, "LL forward capabilities")
        else:
            import torch.distributed as dist

            choices = [None] * self.group.size()
            dist.all_gather_object(choices, local, group=self.group)
        failures = [f"rank={rank}: {reason}" for rank, (_, reason, _) in enumerate(choices) if reason]
        if failures:
            raise ValueError("LL warmup failed: " + "; ".join(failures))
        if any(needs_legacy != legacy for _, _, needs_legacy in choices):
            raise ValueError("All ranks must agree on the A8W4 legacy layout before LL fallback")
        self._agreed_ll = all(ready for ready, _, _ in choices)
        if not self._agreed_ll:
            return None
        return panels

    def invalidate_ll_weights(self):
        """Drop cached LL weight panels after an in-place weight or scale update.

        Inference-mode tensors do not expose a useful version counter. Call this
        method on every rank, in the same order, before the next warmup when any
        routed or shared weight/scale tensor was modified in place.
        """
        with self._lock:
            self._ll_panels = None
            self._agreed_ll = None
            # Keep _wire_pair: the registered input tensors are unchanged by a
            # weight update, and clearing it would make every later forward
            # incompatible with LL until the window is rebound.

    def _bind_window(self, *, other=None):
        """Publish the LL view only after every rank agrees on the transport."""
        if not self._use_ll:
            return
        import torch
        import torch.distributed as dist

        packed = self.mma_type == "fp4xfp4"
        signature = (self.mma_type, self._ll_heap_offset, self._mte_symm_bytes)
        lane = None

        def phase(name, operation):
            result = error = None
            try:
                result = operation()
            except BaseException as failure:
                error = f"{type(failure).__name__}: {failure}"
            collective_check(self.group, f"LL {name}", error, (name, *signature))
            return result

        def gather(value, label):
            if isinstance(self.group, StoreGroup):
                return self.group.all_gather(value, label)
            records = [None] * self.group.size()
            dist.all_gather_object(records, value, group=self.group)
            return records

        def communicator():
            pg = _matching_hccl(dist, self.group)
            if pg is None:
                raise RuntimeError("Multi-host LL needs an HCCL group with matching rank order and size")
            name = pg._get_backend(torch.device("npu")).get_hccl_comm_name(pg.rank())
            if not name:
                raise RuntimeError("Missing HCCL communicator name")
            return name

        def register():
            nonlocal lane
            name = communicator() if comm_name is None else comm_name
            raw = require_native("MegaMoE").megamoe_workspace_address(self._runtime.native)
            lane = _extension()._WaveWindow(
                raw + self._ll_heap_offset, self._mte_symm_bytes, packed, name, self.hidden, self.num_topk
            )
            return lane.target().hex()

        def post():
            # StoreGroup accepts JSON control data only. No peer SHMEM read
            # or device barrier is needed to exchange EIDs and listen ports.
            records = gather(target, "LL endpoints")
            lane.post(bytes.fromhex("".join(records)), other)

        def finish():
            lane.finish()
            data, scale = (self.x_fp4, self.x_fp4_sf) if packed else (self.x, self.x_sf)
            x, sf = lane.input(data, False), lane.input(scale, True)
            return x, sf, (x.data_ptr(), sf.data_ptr()), lane.channels

        try:
            try:
                # The original multi-host path resolves the CLOS communicator during registration.
                comm_name = None if self.group.size() > 8 else ""
                if self._use_28_core and comm_name is None:
                    comm_name = phase("communicator", communicator)
                    probe = getattr(_extension(), "_ll_direct_layers", None)
                    try:
                        layers = probe(comm_name, self.group.rank(), self.group.size()) if probe else []
                    except RuntimeError:
                        # A local probe failure must not strand other ranks in the layer exchange.
                        layers = []
                    # Only a common direct layer lets every rank skip CLOS registration.
                    if set.intersection(*(set(ids) for ids in gather(layers, "LL direct layers"))):
                        comm_name = ""
                target = phase("register", register)
            except ValueError as exc:
                # Registration is still local. All ranks saw the same failure
                # before posting a single channel. Later failures must abort.
                if not self._fallback_bytes:
                    raise
                if lane is not None:
                    lane.close()
                import warnings

                warnings.warn(f"LL registration unavailable, using ordinary Wave: {exc}", RuntimeWarning)
                self._use_ll = False
                self._ll_heap_offset = self._mte_symm_bytes
                self._mte_symm_bytes = self._fallback_bytes
                self._fallback_bytes = 0
                return
            phase("post", post)
            x, sf, wire, channels = phase("finish", finish)
        except BaseException:
            if lane is not None:
                lane.close()
            raise
        self._registered = lane
        self._ll_channels = channels
        self._wire_pair = wire
        if packed:
            self.x_fp4, self.x_fp4_sf = x, sf
        else:
            self.x, self.x_sf = x, sf

    @property
    def ctp_rows(self):
        """Synchronizing diagnostic for the latest LL forward on this rank."""
        if self._registered is None:
            return 0
        self._runtime.stream.synchronize()
        return self._registered.transmitted()

    def _unbind_window(self, *, unused=False):
        lane = getattr(self, "_registered", None)
        if lane is None:
            return
        if not unused:
            error = None
            try:
                npu_api().current_stream(self._runtime.device).synchronize()
                self._runtime.stream.synchronize()
            except BaseException as failure:
                error = f"{type(failure).__name__}: {failure}"
            # Every peer must have drained outstanding DMA reads before
            # deregistration. A failed local drain must not strand a barrier.
            collective_check(self.group, "LL drain", error, (self.mma_type, self._ll_heap_offset))
        lane.close()
        self._registered = None
        self._wire_pair = None
        self._ll_channels = None

    def mhc_outputs(self, num_tokens, *, use_a4=None):
        from .mhc import mhc_outputs

        return mhc_outputs(self, num_tokens, use_a4=use_a4)

    def allocate_inputs(self):
        """Legacy idempotent helper. Inputs are already allocated by the constructor."""
        import torch

        if hasattr(self, "_runtime"):
            self._runtime.ensure_alive()
        if self.x is not None:
            return self
        input_bf16 = self.mma_type == "bf16xbf16" or self._w8a8_training
        self.x = torch.empty(
            (self.num_max_tokens_per_rank, self.hidden),
            dtype=torch.bfloat16 if input_bf16 else torch.float8_e4m3fn,
            device=self._device,
        )
        self.x_sf = (
            None
            if input_bf16
            else torch.empty(
                (self.num_max_tokens_per_rank, self.hidden // 32), dtype=torch.float8_e8m0fnu, device=self._device
            )
        )
        self.x_fp4 = self.x_fp4_sf = None
        if self.mma_type == "fp4xfp4":
            self.x_fp4 = torch.empty(
                (self.num_max_tokens_per_rank, self.hidden // 2), device=self._device, dtype=torch.uint8
            )
            self.x_fp4_sf = torch.empty(
                (self.num_max_tokens_per_rank, self.hidden // 32), device=self._device, dtype=torch.float8_e8m0fnu
            )
        self.topk_idx = torch.empty(
            (self.num_max_tokens_per_rank, self.num_topk), dtype=torch.int32, device=self._device
        )
        self.topk_weights = torch.empty_like(self.topk_idx, dtype=torch.float32)
        return self

    def _cache_plan(self, key, plan):
        plans = self._plans_by_key
        # Dropping the last native URMA reference synchronizes all peers.
        # Keep the channels alive until the collective buffer teardown even
        # when different ranks evict plans in different orders.
        if key[1] == "urma" and self._urma_anchor is None:
            self._urma_anchor = plan
        if len(plans) >= _PLAN_CACHE_LIMIT:
            for old, candidate in plans.items():
                if candidate is not self._plan and id(candidate) not in self._graph_plans:
                    del plans[old]
                    break
        plans[key] = plan

    def _prepare(
        self,
        bs,
        limit=0.0,
        save_type=None,
        *,
        capturing=None,
        call_backend=None,
        fallback=False,
        shared_mode=None,
        force_s0_mte=False,
        shared_intermediate=0,
        legacy=False,
        collective=False,
        prepared=None,
    ):
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        if self.mma_type == "bf16xbf16":
            from ._bf16 import prepare_plan, validate_buffer_inputs

            validate_buffer_inputs(self, bs)
            return prepare_plan(self, bs, limit, save_type)
        if capturing is None:
            capturing = self._stream_is_capturing()
        if not collective:
            prepared = self._prepared_protocol
        if call_backend is None:
            from .backend import select_call_backend

            call_backend = select_call_backend(self, bs, prepared=prepared)
        if call_backend == "urma":
            raw_urma_clos = os.environ.get("DEEPEP_MEGAMOE_URMA_CLOS", "").strip()
            if raw_urma_clos not in ("", "0", "1") or (raw_urma_clos == "1") != getattr(self, "_urma_clos", False):
                raise ValueError("DEEPEP_MEGAMOE_URMA_CLOS changed after SymmBuffer initialization")
        protocol = None
        if self._ll_view and prepared is not None and not prepared.all_equal and self.mma_type == "fp8xfp8":
            raise ValueError("Mixed A8W8 requires equal BS. Call owner.prepare on all ranks with the same BS")
        if self._ll_view and self.variable_token_counts and (prepared is None or prepared.all_equal):
            # Equal-size mixed sessions can cycle prewarmed sizes.
            protocol = (bs, True)
        elif prepared is not None and call_backend == "mte":
            if bs != prepared.local_bs:
                raise ValueError("Local BS changed after collective prepare. Call prepare on all ranks before forward")
            protocol = (prepared.bound, prepared.all_equal)
        if legacy:
            if not self._allow_legacy:
                raise ValueError("Legacy A8W4 weights require fixed counts and post-GMM2 weighting")
            if self.variable_token_counts and (prepared is None or not prepared.all_equal or bs != prepared.local_bs):
                raise ValueError("Legacy A8W4 weights need equal BS. Call prepare on all ranks or use fixed counts")
        plan_key = (bs, call_backend, force_s0_mte, fallback, protocol, legacy)
        if self._plan_key == plan_key and self._plan is not None:
            if capturing:
                if getattr(self._plan, "compute_replay_enabled", False):
                    raise RuntimeError("Compute replay cannot run during graph capture")
                self._graph_plans[id(self._plan)] = self._plan
            if call_backend == "urma" and not capturing and hasattr(self._plan, "warmup_jit"):
                modes = (
                    (shared_mode,) if shared_mode is not None else ((0, 1, 2) if self.num_shared_experts > 0 else (0,))
                )
                for m in modes:
                    self._plan.warmup_jit(m)
            return
        previous = self._plan
        # Graph references pin lifetimes only. Never bypass the full plan key
        # or resurrect a borrower evicted by retain_prepared_plan().
        plan = self._plans_by_key.get(plan_key)
        if plan is not None:
            self._plans_by_key.move_to_end(plan_key)
        else:
            ext = _extension()
            # Size Wave lazily on the first LL fallback. Its receive buffers
            # can exceed even the maximum LL scratch, regardless of local BS.
            shared_ws = self._shared_workspace
            if self._shared_base is not None:
                base_ws = self._shared_base._shared_workspace
                if base_ws is not None and (shared_ws is None or base_ws.numel() > shared_ws.numel()):
                    shared_ws = base_ws
                    self._shared_workspace = base_ws
            workspace_hint = self._fallback_workspace if fallback else shared_ws
            if fallback and workspace_hint is None:
                workspace_hint = shared_ws
            if (
                (self._urma_capable or (fallback and self._fallback_workspace is None))
                and call_backend == "mte"
                and hasattr(ext, "max_workspace_bytes")
            ):
                needed_shared_ws = int(
                    ext.max_workspace_bytes(
                        self.hidden,
                        self.intermediate_hidden,
                        self.num_topk,
                        self.num_experts // self.group.size(),
                        self.group.size(),
                        self._wave_rows or self.num_max_tokens_per_rank,
                        self.mma_type in ("fp8xfp4", "fp4xfp4"),
                        self.num_shared_experts,
                        self.ranks_per_node,
                        self.route_weight_before_quant,
                        self.variable_token_counts,
                        self._urma_capable,
                        shared_intermediate,
                        True,
                        **({"is_a4w4": True} if self.mma_type == "fp4xfp4" else {}),
                    )
                )
                if needed_shared_ws > 0 and (workspace_hint is None or workspace_hint.numel() < needed_shared_ws):
                    import torch

                    workspace_hint = torch.empty((needed_shared_ws,), dtype=torch.uint8, device=self._device)
            if workspace_hint is None and previous is not None and self._plan_key not in self._retained_plan_keys:
                workspace_hint = previous.workspace_tensor
            runtime = self._runtime
            base_address = require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            if fallback:
                symm_addr = base_address + self._mte_symm_bytes
                symm_bytes = self._fallback_bytes
                plan_max_tokens = self.num_max_tokens_per_rank
            elif call_backend == "urma":
                symm_addr = base_address + getattr(self, "_urma_heap_offset", self._mte_symm_bytes)
                symm_bytes = self._urma_symm_bytes
                plan_max_tokens = self.num_max_tokens_per_rank
            else:
                symm_addr = base_address + self._ll_heap_offset
                symm_bytes = self._mte_symm_bytes
                plan_max_tokens = min(
                    self.num_max_tokens_per_rank, getattr(self, "_mte_max_tokens", self.num_max_tokens_per_rank)
                )
            extra_kwargs = {}
            if self.mma_type == "fp4xfp4":
                extra_kwargs["is_a4w4"] = True
            if self.uses_ll and not fallback:
                extra_kwargs["ll_channels"] = self._ll_channels
            if call_backend == "urma":
                extra_kwargs["backend"] = call_backend
                if shared_intermediate > 0:
                    extra_kwargs["shared_intermediate"] = shared_intermediate
            if call_backend == "mte" and self._wave_rows:
                extra_kwargs["wave_rows"] = self._wave_rows
                if self._prefix_capable and not legacy and not force_s0_mte and not fallback:
                    extra_kwargs["prefix_capable"] = True
            if protocol is not None:
                extra_kwargs["protocol_bs"] = protocol[0]
                extra_kwargs["all_equal"] = protocol[1]
            # The context embeds peer addresses. The fallback window has
            # a different base even though both plans share the MTE runtime.
            if call_backend == "mte" and not fallback and self._mte_context is not None:
                extra_kwargs["context_hint"] = self._mte_context
            effective_shared = 0 if force_s0_mte else self.num_shared_experts
            plan = ext.Plan(
                self.x[:bs],
                self.intermediate_hidden,
                self.num_topk,
                self.num_experts // self.group.size(),
                self.group.size(),
                plan_max_tokens,
                self.mma_type in ("fp8xfp4", "fp4xfp4"),
                effective_shared,
                self.ranks_per_node,
                ext.ffts_config(),
                symm_addr,
                symm_bytes,
                -1,
                self.route_weight_before_quant and not legacy,
                self.variable_token_counts and not legacy,
                workspace_hint,
                **extra_kwargs,
            )
            plan_ws = getattr(plan, "workspace_tensor", None)
            if fallback:
                self._fallback_workspace = plan_ws
            elif (
                self._urma_capable
                and plan_ws is not None
                and hasattr(plan_ws, "numel")
                and (self._shared_workspace is None or plan_ws.numel() > self._shared_workspace.numel())
            ):
                self._shared_workspace = plan_ws
                if self._shared_base is not None and (
                    self._shared_base._shared_workspace is None
                    or plan_ws.numel() > self._shared_base._shared_workspace.numel()
                ):
                    self._shared_base._shared_workspace = plan_ws
            if call_backend == "mte" and not fallback and self._mte_context is None and hasattr(plan, "context_tensor"):
                self._mte_context = plan.context_tensor
            self._cache_plan(plan_key, plan)
        if call_backend == "urma" and not capturing and hasattr(plan, "warmup_jit"):
            modes = (shared_mode,) if shared_mode is not None else ((0, 1, 2) if self.num_shared_experts > 0 else (0,))
            for m in modes:
                plan.warmup_jit(m)
        if collective:
            # The plan cache can retain this candidate, but neither replay nor
            # the active plan may change until every rank has succeeded.
            return plan, bs, plan_key
        if previous is not None and hasattr(previous, "disable_compute_replay"):
            previous.disable_compute_replay()
        self._plan, self._plan_bs, self._plan_key = plan, bs, plan_key
        if capturing:
            self._graph_plans[id(self._plan)] = self._plan

    def _prepare_gather(self, error, bs: int, reuse_ll: bool) -> tuple[int, bool, int, bool]:
        """Report prepare failures and negotiate one protocol bound in one collective.

        prepare() is already collective and off the hot path, so ragged calls can
        pick the protocol from the real token counts instead of the shared
        capacity. Equal calls negotiate back the local BS and keep the fast
        paths; forwards without a prepare() keep the capacity-based fallback.
        """
        # An invalid local BS must still participate in the collective.
        payload = (error, 0 if error else int(bs), reuse_ll is True and self._agreed_ll is True)
        if isinstance(self.group, StoreGroup):
            peers = self.group.all_gather(payload, "check:prepare")
        else:
            import torch.distributed as dist

            peers = [None] * dist.get_world_size(self.group)
            dist.all_gather_object(peers, payload, group=self.group)
        failures = [f"rank={rank}: {value[0]}" for rank, value in enumerate(peers) if value[0]]
        if failures:
            raise ValueError("MegaMoE prepare failed: " + "; ".join(failures))
        sizes = [int(value[1]) for value in peers]
        maximum = max(sizes)
        return maximum, min(sizes) == maximum, sum(sizes) // len(sizes), all(value[2] for value in peers)

    def _negotiate_protocol(self, error, bs, reuse_ll=False):
        maximum, equal, mean, keep_ll = self._prepare_gather(error, bs, reuse_ll)
        bound = maximum
        if not equal:
            # A power-of-two receive bound preserves the LL (64) and
            # Wave (256) cutoffs. The actual token rows are untouched.
            bound = min(self.num_max_tokens_per_rank, 1 << (maximum - 1).bit_length())
            if self._wave_rows:
                # Rounding must not introduce an extra window pass for a ragged batch.
                parts = (maximum + self._wave_rows - 1) // self._wave_rows
                bound = min(bound, parts * self._wave_rows)
        return _PreparedProtocol(bs, bound, equal, maximum, mean), keep_ll

    def _commit_prepared(self, candidate, prepared, keep_ll=False):
        if candidate is not None:
            if self._plan is not None and hasattr(self._plan, "disable_compute_replay"):
                self._plan.disable_compute_replay()
            self._plan, self._plan_bs, self._plan_key = candidate
        self._prepared_protocol = prepared
        if not keep_ll:
            self._agreed_ll = None

    def prepare(self, bs: int, *, reuse_ll: bool = False) -> SymmBuffer:
        """Prepare collectively before timing and whenever any rank changes BS.

        Variable W4 callers may opt into reuse_ll when only sizes or routing
        values change. Keep the same input storage, weight layout and epilogue.
        Without any prepare calls the shared capacity is used on every rank.
        """
        self._reject_frozen()
        api = self._buffer_api
        variable_token_counts = getattr(self, "variable_token_counts", False)
        variable = self._w8a8_buffer and variable_token_counts
        error = None
        with self._lock:
            try:
                self._runtime.ensure_alive()
                api.integer("BS", bs, 1, self.num_max_tokens_per_rank)
                if type(reuse_ll) is not bool:
                    raise TypeError("reuse_ll must be bool")
            except Exception as failure:
                error = str(failure)
            signature = (self.mma_type, bs) if self._ll_view else (None if variable else bs)
            prepared = None
            keep_ll = False
            if variable_token_counts and not self._ll_view and self.mma_type in ("fp8xfp4", "fp4xfp4"):
                # One collective reports failures and agrees the protocol bound.
                prepared, keep_ll = self._negotiate_protocol(error, bs, reuse_ll)
            else:
                api.collective_check(self.group, "prepare", error, signature)
                if self._ll_view and variable_token_counts:
                    prepared = _PreparedProtocol(bs, bs, True, bs, bs)
            candidate = None
            try:
                runtime = self._runtime
                if self.mma_type == "bf16xbf16" or self._w8a8_training:
                    if self._w8a8_buffer:
                        runtime.use_caller_stream()
                    else:
                        runtime.use_bf16_caller_stream()
                    self._prepare(bs)
                elif self._w8a8_buffer:
                    runtime.stream.wait_stream(api.npu_api().current_stream(runtime.device))
                    with api.npu_api().stream(runtime.stream):
                        self._prepare(bs)
                else:
                    runtime.stream.wait_stream(api.npu_api().current_stream(runtime.device))
                    with api.npu_api().stream(runtime.stream):
                        candidate = self._prepare(bs, collective=True, prepared=prepared)
            except Exception as failure:
                error = str(failure)
            stage = "prepare complete" if (variable or variable_token_counts) else f"prepare BS={bs}"
            api.collective_check(self.group, stage, error)
            if not self._w8a8_buffer:
                self._commit_prepared(candidate, prepared, keep_ll)
        return self

    @staticmethod
    def _stream_is_capturing():
        return bool(getattr(npu_api(), "is_current_stream_capturing", lambda: False)())

    def retain_prepared_plan(self):
        """Keep a prepared quantized plan alive for graph replay on its work stream."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Prepare a quantized MegaMoE plan before retaining it")
            retained_ws = getattr(self._plan, "workspace_tensor", None)
            if retained_ws is not None:
                if self._shared_workspace is retained_ws:
                    self._shared_workspace = None
                if self._shared_base is not None and self._shared_base._shared_workspace is retained_ws:
                    self._shared_base._shared_workspace = None
                if self._fallback_workspace is retained_ws:
                    self._fallback_workspace = None
                for k in [
                    k
                    for k, p in self._plans_by_key.items()
                    if p is not self._plan and getattr(p, "workspace_tensor", None) is retained_ws
                ]:
                    del self._plans_by_key[k]
            self._graph_plans[id(self._plan)] = self._plan
            self._retained_plan_keys.add(self._plan_key)

    def enable_compute_replay(self):
        """Replay local expert compute using a priming forward's dispatch data."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a quantized plan and a priming forward")
            if self._stream_is_capturing():
                raise RuntimeError("Compute replay cannot be enabled during graph capture")
            if self.uses_ll and not self._plan_key[3]:
                raise RuntimeError("LL requires live dispatch. Use ordinary MTE for local compute replay")
            if self._wave_rows:
                raise RuntimeError("Compute replay requires retaining all dispatched rows")
            self._plan.enable_compute_replay()

    def disable_compute_replay(self):
        """Restore complete forwards and require a new one before re-enabling replay."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a prepared quantized plan")
            self._plan.disable_compute_replay()

    @property
    def workspace_bytes(self) -> int:
        """Prepared local scratch only; excludes symmetric heap, inputs and weights."""
        return self._plan.workspace_bytes if self._plan is not None else 0

    @property
    def symmetric_buffer_bytes(self) -> int:
        if self._ll_view or not getattr(self, "_owns_runtime", True):
            return self._mte_symm_bytes
        return self._runtime.native.capacity

    @property
    def last_launched_backend(self) -> str:
        if self._plan is None or not hasattr(self._plan, "last_launched_backend"):
            return ""
        return self._plan.last_launched_backend

    @property
    def uses_ll(self) -> bool:
        """Whether this MTE buffer has a registered low-latency window."""
        return self._use_ll

    @property
    def last_launched_ll(self) -> bool:
        return self.uses_ll and self.last_launched_backend == "mte_optimized" and not self._plan_key[3]

    @property
    def flash_schedule(self):
        schedule = dict(getattr(self._plan, "flash_schedule", {}))
        if self._prepared_protocol is not None and schedule and self._plan_key[1] == "mte":
            schedule["max_bs"] = self._plan_bs if self._prepared_protocol.all_equal else self._prepared_protocol.max_bs
        return schedule

    @property
    def routed_mode(self) -> str:
        """Read the native plan selection, including the packed ND specialization."""
        if self._plan is None:
            raise RuntimeError("Call prepare before querying the routed mode")
        if self.mma_type == "fp8xfp8":
            return "a8w8"
        if self.mma_type == "bf16xbf16":
            return "bf16"
        return "a4w4" if getattr(self._plan, "is_a4w4", False) else "a8w4"

    @property
    def timer_enabled(self) -> bool:
        return bool(self._buffer_api._extension().timer_enabled and self.mma_type in ("fp8xfp4", "fp4xfp4"))

    def allocate_timer(self, bs: int | None = None) -> Tensor:
        """Fresh zeroed device trace; pass only to a separate diagnostic invocation."""
        import torch

        self._runtime.ensure_alive()
        if not self.timer_enabled:
            raise RuntimeError("W4A8 timer requires DEEPEP_MEGAMOE_TIMER=ON")
        ext = self._buffer_api._extension()
        if hasattr(ext, "allocate_timer"):
            from .backend import select_call_backend

            target_bs = (
                bs if bs is not None else (self._plan_bs if self._plan_bs is not None else self.num_max_tokens_per_rank)
            )
            # The warmed plan also accounts for shared weights, replay and
            # epilogues that can force MTE in a URMA-capable session.
            backend = (
                self._plan_key[1]
                if self._plan_key is not None and self._plan_bs == target_bs
                else select_call_backend(self, target_bs, prepared=self._prepared_protocol)
            )
            return ext.allocate_timer(self.x, backend=backend)
        return torch.zeros(ext.timer_numel, dtype=torch.int64, device=self._device)

    def validate_inputs(self, bs: int, *, x: Tensor | None = None) -> None:
        """Collective, synchronizing routing scan. Run after filling inputs, outside timing."""
        self._reject_frozen()
        api = self._buffer_api
        if self.mma_type == "bf16xbf16":
            error = None
            try:
                from ._bf16 import validate_buffer_inputs

                self._runtime.ensure_alive()
                api.integer("BS", bs, 1, self.num_max_tokens_per_rank)
                if x is not None:
                    raise ValueError("Assign the original BF16 input to sym_buffer.x")
                validate_buffer_inputs(self, bs)
                api.check_routing(
                    self.topk_idx[:bs].cpu().tolist(),
                    self.topk_weights[:bs].cpu().tolist(),
                    self.num_experts,
                    self.num_topk,
                    allow_invalid=not self._w8a8_buffer,
                )
            except Exception as failure:
                error = str(failure)
            api.collective_check(self.group, "input preflight", error, bs)
            return
        error = None
        try:
            import torch

            self._runtime.ensure_alive()
            api.integer("BS", bs, 1, self.num_max_tokens_per_rank)
            for name, tensor, dtype, shape in (
                ("topk_idx", self.topk_idx, torch.int32, (self.num_max_tokens_per_rank, self.num_topk)),
                ("topk_weights", self.topk_weights, torch.float32, (self.num_max_tokens_per_rank, self.num_topk)),
            ):
                if tensor.device != self._device or tensor.dtype != dtype or tuple(tensor.shape) != shape:
                    raise ValueError(f"{name} must retain its buffer dtype/device/shape")
            if getattr(self, "mma_type", None) == "fp4xfp4":
                if x is not None:
                    raise ValueError("Native A4W4 requires buffered packed input")
                for value, dtype, width in (
                    (self.x_fp4, torch.uint8, self.hidden // 2),
                    (self.x_fp4_sf, torch.float8_e8m0fnu, self.hidden // 32),
                ):
                    if (
                        value.device != self._device
                        or value.dtype != dtype
                        or not value.is_contiguous()
                        or tuple(value.shape) != (self.num_max_tokens_per_rank, width)
                    ):
                        raise ValueError("Invalid packed FP4 input or scale")
            if x is None:
                for name, tensor, dtype, shape in (
                    ("x", self.x, torch.float8_e4m3fn, (self.num_max_tokens_per_rank, self.hidden)),
                    ("x_sf", self.x_sf, torch.float8_e8m0fnu, (self.num_max_tokens_per_rank, self.hidden // 32)),
                ):
                    if (
                        tensor.device != self._device
                        or tensor.dtype != dtype
                        or tuple(tensor.shape) != shape
                        or not tensor.is_contiguous()
                    ):
                        raise ValueError(f"{name} must retain its buffer dtype/device/contiguous shape")
            if x is not None and (
                x.dtype != torch.bfloat16 or x.device != self._device or tuple(x.shape) != (bs, self.hidden)
            ):
                raise ValueError("x override must be BF16 [BS,H] on the buffer device")
            api.check_routing(
                self.topk_idx[:bs].cpu().tolist(),
                self.topk_weights[:bs].cpu().tolist(),
                self.num_experts,
                self.num_topk,
                allow_invalid=self._w8a8_buffer and self.variable_token_counts,
            )
        except Exception as failure:
            error = str(failure)
        agreed_bs = None if self._w8a8_buffer and self.variable_token_counts else bs
        api.collective_check(self.group, "input preflight", error, (agreed_bs, x is not None))

    def _check_ready(self):
        self._runtime.ensure_alive()

    @property
    def instance_id(self):
        return self._runtime.native.instance_id

    def freeze_submissions(self):
        """Signal STOP without waiting for a thread executing a device operation."""
        self._runtime._submissions_frozen = True

    def _reject_frozen(self):
        # Never turn a stale reference into an unmatched collective on the restored group.
        if getattr(self._runtime, "_submissions_frozen", False):
            self._runtime.ensure_alive()

    def abort_local(self):
        """Retire this buffer after all peers have stopped device work. Never call on a live EP group."""
        self.freeze_submissions()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("MegaMoE submission still in progress during local abort")
        try:
            self._runtime.abort_local()
            self._release_local()
        finally:
            self._lock.release()

    def _release_local(self):
        self._plan = self._plan_bs = self._plan_key = None
        if hasattr(self, "_w8a8_backward_plan"):
            self._w8a8_backward_plan = None
        graph_plans = getattr(self, "_graph_plans", None)
        if graph_plans is not None:
            graph_plans.clear()
        self._symmetric_weight_arena = self._symmetric_weight_range = None
        if hasattr(self, "_runtime") and hasattr(self._runtime, "_weight_arena"):
            self._runtime._weight_arena = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None

    def destroy(self):
        with self._lock:
            seen = set()
            plans = []
            if self._plan is not None:
                plans.append(self._plan)
            if getattr(self, "_urma_anchor", None) is not None:
                plans.append(self._urma_anchor)
            if hasattr(self, "_plans_by_key"):
                plans.extend(self._plans_by_key.values())
            if hasattr(self, "_graph_plans"):
                plans.extend(self._graph_plans.values())
            for p in plans:
                if id(p) not in seen:
                    seen.add(id(p))
                    if hasattr(p, "release_urma_channels"):
                        p.release_urma_channels()
            self._clear_layer_resources()
            self._prepared_protocol = None

    def _clear_layer_resources(self):
        self._release_local()
        if hasattr(self, "_plans_by_key"):
            self._plans_by_key.clear()
        self._urma_anchor = None
        if hasattr(self, "_retained_plan_keys"):
            self._retained_plan_keys.clear()
        self._unbind_window()
        if getattr(self, "_owns_runtime", not self._ll_view):
            self._runtime.close()
        self._shared_workspace = None
        self._fallback_workspace = None
        self._mte_context = None
        self._ll_panels = None
        self._ll_graph_panels = {}
        self.x_fp4 = self.x_fp4_sf = None

    def __del__(self):
        self._buffer_api.warn_unclosed(self)


def _interleave_gate_up_128(tensor):
    """Permute the N axis of raw [E, 2I, ...] storage without numeric conversion."""
    experts, columns, *tail = tensor.shape
    return (
        tensor.reshape((experts, 2, columns // 256, 128, *tail))
        .transpose(1, 2)
        .contiguous()
        .reshape((experts, columns, *tail))
    )


class _RoutedWeightPair(tuple):
    """Tag a single prepared weight/scale layout without retaining raw tensors."""

    _legacy_preparation_lock = threading.Lock()

    def __new__(cls, standard, planar=None, *, tiled=False, fused=True, allow_legacy_fallback=False):
        value = super().__new__(cls, standard)
        value._planar = planar
        value.tiled = tiled
        value.fused = fused
        value._versions = tuple(t._version for t in value.tensors())
        value._allow_legacy_fallback = allow_legacy_fallback
        value._legacy_layouts = None
        return value

    def tensors(self):
        return (*self, *(self._planar or ()))

    def select(self, fused):
        if tuple(t._version for t in self.tensors()) != self._versions:
            raise ValueError("Prepared routed weights/scales were modified in-place; transform raw ND weights again")
        if self.fused is None or fused == self.fused:
            return tuple(self)
        if not fused and self._planar is not None:
            return self._planar
        if self.tiled:
            return tuple(self)
        raise ValueError("Prepare the legacy routed GMM1 layout for the actual BS")

    def select_legacy(self, fused, stream, *, capturing):
        if not self._allow_legacy_fallback:
            raise ValueError('This call requires routed weights prepared with layout="auto" or layout="legacy"')
        layout = fused if self.fused is not None else None
        layouts = self._legacy_layouts
        prepared = layouts.get(layout) if layouts is not None else None
        if prepared is not None:
            return prepared.select(fused)
        if capturing:
            raise RuntimeError("Prepare the FP4 shared legacy weight layouts before graph capture")
        with self._legacy_preparation_lock:
            layouts = self._legacy_layouts
            prepared = layouts.get(layout) if layouts is not None else None
            if prepared is None:
                prepared = self._prepare_legacy(layout, stream)
                if layouts is None:
                    self._legacy_layouts = {layout: prepared}
                else:
                    layouts[layout] = prepared
        return prepared.select(fused)

    def _prepare_legacy(self, fused, stream):
        import torch
        import torch_npu

        with torch.inference_mode(False):
            weight, scale = self
            weight = _untile_fp4_weight(torch_npu.npu_format_cast(weight, 2))
            experts, columns, pairs, _ = scale.shape
            scale = (
                scale.view(torch.uint8)
                .reshape((experts, columns // 256, pairs, 256, 2))
                .transpose(2, 3)
                .contiguous()
                .reshape(scale.shape)
            )
            if fused is False:
                weight = _deinterleave_gate_up_128(weight)
                scale = _deinterleave_gate_up_128(scale)
            weight = _cast_fp4_nz(weight)
            _check_fp4_weight_format(weight, "legacy routed weights")
            prepared = _RoutedWeightPair((weight, scale.view(torch.float8_e8m0fnu)), fused=fused)
        # Other buffers can share this pair and submit on different streams.
        # Publish only after preparation finishes so cached launches need no wait.
        stream.synchronize()
        return prepared


def _cast_fp4_nz(weight):
    import torch
    import torch_npu

    return torch_npu.npu_format_cast(
        weight, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
    )


def _pack_weight_scale_blocks(scale):
    """Reorder E8M0 scale pairs within each N256 block."""
    import torch

    experts, columns, pairs, two = scale.shape
    if columns % 256 or two != 2:
        raise ValueError("Blocked FP4 scales require N divisible by 256 and two E8M0 values per pair")
    raw = scale.view(torch.uint8).reshape((experts, columns // 256, 256, pairs, 2))
    return raw.transpose(2, 3).contiguous().reshape(scale.shape).view(torch.float8_e8m0fnu)


def _tilepack_fp4_for_nz_cast(weight):
    """Invert the NZ cast's transpose to materialize K512/N256 tiles, including K tails."""
    import torch

    experts, columns, half_k = weight.shape
    if columns % 256 or half_k % 32:
        raise ValueError("FP4 tile-packing requires N divisible by 256 and K divisible by 64")

    def pack_chunk(chunk):
        c_experts = chunk.shape[0]
        source = chunk.reshape((c_experts, columns // 256, 2, 128, half_k))
        blocks = []
        for begin in range(0, half_k, 256):
            width = min(256, half_k - begin)
            tile = source[..., begin : begin + width].reshape((c_experts, columns // 256, 2, 128, width // 16, 16))
            blocks.append(tile.permute(0, 1, 2, 4, 3, 5).contiguous().reshape((c_experts, columns // 256, 256 * width)))
        physical = torch.cat(blocks, dim=2)
        return (
            physical.reshape((c_experts, half_k // 16, columns, 16))
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(chunk.shape)
        )

    chunk_size = 8
    real_torch = hasattr(torch, "Tensor") and isinstance(getattr(torch, "Tensor", None), type)
    if real_torch and experts > chunk_size and hasattr(weight, "copy_"):
        out = torch.empty_like(weight)
        for start in range(0, experts, chunk_size):
            end = min(experts, start + chunk_size)
            out[start:end].copy_(pack_chunk(weight[start:end]))
        return out
    return pack_chunk(weight)


def _untile_fp4_weight(weight):
    """Undo tile-packing after the packed FP4 NZ tensor has been cast to ND."""
    import torch

    experts, columns, half_k = weight.shape
    physical = (
        weight.reshape((experts, columns, half_k // 16, 16))
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape((experts, columns // 256, 256 * half_k))
    )
    blocks = []
    for begin in range(0, half_k, 256):
        width = min(256, half_k - begin)
        tile = physical[..., begin * 256 : (begin + width) * 256].reshape(
            (experts, columns // 256, 2, width // 16, 128, 16)
        )
        blocks.append(tile.permute(0, 1, 2, 4, 3, 5).contiguous().reshape((experts, columns, width)))
    return torch.cat(blocks, dim=2)


def _deinterleave_gate_up_128(tensor):
    """Restore the planar [gate | up] column order."""
    experts, columns, *tail = tensor.shape
    return (
        tensor.reshape((experts, columns // 256, 2, 128, *tail))
        .transpose(1, 2)
        .contiguous()
        .reshape((experts, columns, *tail))
    )


class _NativeNDPair(tuple):
    """Native ND projection, with contiguous K-scale pairs."""


class _NativeGateUpPair(_NativeNDPair):
    """Routed GMM1 weight and exponent rows alternate in groups of 128."""


class _LLWeightPair(tuple):
    """Pre-converted per-expert LL panel projection (no private cache copy; safe for in-place EPLB)."""

    def __new__(cls, pair, *, packed: bool | None, shared: bool, is_gmm1: bool):
        value = super().__new__(cls, pair)
        value.packed = packed
        value.shared = shared
        value.is_gmm1 = is_gmm1
        return value


def _native_nd_pair(pair, shared, *, pair_gate_up=False):
    import torch
    import torch_npu

    weight, scale = _pair(pair, "A4W4 ND projection")
    dtype = torch.float8_e4m3fn if shared else torch.uint8
    if weight.ndim != 3 or weight.dtype != dtype or scale.dtype != torch.float8_e8m0fnu:
        raise TypeError("Expected ND packed FP4 routed or FP8 shared weights with E8M0 scales")
    # torch_npu can label a contiguous [E,N,K/64,2] upload as NCHW.
    # Cast the underlying bytes before reinterpreting the E8M0 exponents.
    if scale.ndim == 4 and scale.is_contiguous() and torch_npu.get_npu_format(scale) == 0:
        scale = torch_npu.npu_format_cast(scale.view(torch.uint8), 2).view(torch.float8_e8m0fnu)
    if any(not t.is_contiguous() or torch_npu.get_npu_format(t) != 2 for t in (weight, scale)):
        raise ValueError("Native ND weights and scales must be contiguous ND tensors")
    e, n, width = weight.shape
    k = width if shared else width * 2
    if k % 64 or tuple(scale.shape) not in ((e, n, k // 32), (e, n, k // 64, 2)):
        raise ValueError("Native ND scales must have one E8M0 value per 32 logical channels")
    if not pair_gate_up and isinstance(pair, _NativeGateUpPair):
        raise ValueError("The paired A4W4 gate/up layout is only valid for routed GMM1")
    if pair_gate_up and not isinstance(pair, _NativeGateUpPair):
        if n % 256:
            raise ValueError("A4W4 routed GMM1 needs gate and up widths divisible by 128")
        # One ND N256 projection now produces [gate128, up128] per row.
        # Apply the same permutation to raw scale bytes, before graph capture.
        weight = _interleave_gate_up_128(weight)
        scale_bytes = _interleave_gate_up_128(scale.view(torch.uint8).reshape(e, n, k // 32))
        scale = scale_bytes.view(torch.float8_e8m0fnu)
    pair_type = _NativeGateUpPair if pair_gate_up else _NativeNDPair
    return pair_type((weight, scale.reshape((e, n, k // 64, 2))))


def transform_weights_for_mega_moe(
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    activation: str = "swiglu",
    *,
    shared: bool = False,
    keep_planar: bool = True,
    layout: str = "auto",
    legacy_batch_size: int = 256,
) -> tuple[WeightPair, WeightPair]:
    """Prepare raw ND weights and retain the planar GMM1 layout by default.

    Routed FP4 uses the GitCode tiled NZ layout for supported dimensions at every
    batch size. For the upstream compatibility kernel, request layout="legacy"
    and pass its actual BS to select the GMM1 layout. When preparing fused GMM1
    weights, keep_planar retains the planar alternative. Set keep_planar=False
    to retain only the selected layout. With layout="auto" and packed FP4 shared
    weights, the first forward for each needed layout also caches a legacy
    projection. Prime those layouts before graph capture.

    For native A4W4 use layout="a4w4_nd" on the original planar tensors.
    This pairs 128 gate rows with their 128 up rows for routed GMM1 and
    permutes their E8M0 scales identically. Shared FP8 remains planar.
    For routed FP8 either canonical or Megatron ND storage is accepted.
    """
    import torch
    import torch_npu

    if activation not in ("swiglu", "swiglu_soft_clamp"):
        raise NotImplementedError("Only SwiGLU is supported")
    if layout == "a4w4_nd":
        if activation != "swiglu":
            raise ValueError("Native A4W4 requires hard-clamped SwiGLU")
        return (
            _native_nd_pair(l1_weights, shared, pair_gate_up=not shared),
            _native_nd_pair(l2_weights, shared),
        )
    if layout in ("a4w4_ll", "a8w4_ll", "ll"):
        if activation != "swiglu":
            raise ValueError("Pre-converted LL layouts require hard-clamped SwiGLU")
        from .ll_weights import transform_raw_nd_to_ll

        w1_raw, s1_raw = _pair(l1_weights, "l1_weights")
        w2_raw, s2_raw = _pair(l2_weights, "l2_weights")
        if w1_raw.ndim == 2 and w2_raw.ndim == 2:
            shared = True
            l1_weights = (w1_raw.unsqueeze(0), s1_raw.unsqueeze(0))
            l2_weights = (w2_raw.unsqueeze(0), s2_raw.unsqueeze(0))
        norm = []
        for name, value in (("l1_weights", l1_weights), ("l2_weights", l2_weights)):
            weight, scale = _pair(value, name)
            if weight.device.type != "npu" or scale.device != weight.device:
                raise ValueError("Move weights and scales to the same NPU before preparing")
            if weight.ndim != 3:
                raise ValueError(f"{name}: weights must be [E,N,K] or packed [E,N,K/2]")
            if weight.dtype == torch.int8:
                weight = weight.view(torch.uint8)
            expected_dtype = torch.float8_e4m3fn if shared else torch.uint8
            if weight.dtype != expected_dtype:
                raise TypeError(
                    f"{name}: LL layout requires {'FP8 E4M3 shared' if shared else 'packed FP4 routed'} weights"
                )
            if torch_npu.get_npu_format(weight) in (29, 50, 51):
                raise ValueError(f"{name}: prepare LL layout from raw ND weights, not already converted NZ weights")
            if not weight.is_contiguous():
                weight = weight.contiguous()
            k = weight.shape[-1] * (1 if shared else 2)
            if k % 64:
                raise ValueError(f"{name}: K must be divisible by 64")
            expected = (*weight.shape[:2], k // 64, 2)
            int16_dtype = getattr(torch, "int16", object())
            int32_dtype = getattr(torch, "int32", object())
            if scale.dtype == int16_dtype and tuple(scale.shape) == (*weight.shape[:2], k // 64):
                scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
            elif scale.dtype == int32_dtype and tuple(scale.shape) == (*weight.shape[:2], k // 128) and k % 128 == 0:
                scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
            elif tuple(scale.shape) == (*weight.shape[:2], k // 32) and scale.dtype in (
                torch.uint8,
                torch.float8_e8m0fnu,
            ):
                scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
            if scale.dtype != torch.float8_e8m0fnu or tuple(scale.shape) != expected:
                raise ValueError(f"{name}: expected E8M0 scales {expected} or raw packed int16/int32")
            if scale.ndim == 4 and scale.is_contiguous() and torch_npu.get_npu_format(scale) == 0:
                scale = torch_npu.npu_format_cast(scale.view(torch.uint8), 2).view(torch.float8_e8m0fnu)
            norm.append((weight, scale.contiguous()))
        packed = layout == "a4w4_ll"
        u_pair, v_pair = transform_raw_nd_to_ll(norm[0], norm[1], packed=packed, shared=shared)
        tag_packed = None if shared else packed
        return (
            _LLWeightPair(u_pair, packed=tag_packed, shared=shared, is_gmm1=True),
            _LLWeightPair(v_pair, packed=tag_packed, shared=shared, is_gmm1=False),
        )
    if layout not in ("auto", "tiled", "legacy") or type(keep_planar) is not bool:
        raise ValueError(
            "layout must be auto, tiled, legacy, a4w4_nd, a4w4_ll, a8w4_ll or ll and keep_planar must be bool"
        )
    integer("legacy_batch_size", legacy_batch_size, 1, 65536)
    from .weights import _expert_group, prepare_weights_for_mega_moe

    if _expert_group(l1_weights) is not None or _expert_group(l2_weights) is not None:
        owner = prepare_weights_for_mega_moe(l1_weights, l2_weights, shared=shared)
        return owner.l1, owner.l2

    real_torch = hasattr(torch, "Tensor") and isinstance(getattr(torch, "Tensor", None), type)
    if real_torch:

        def _maybe_bf16(v):
            if isinstance(v, torch.Tensor):
                return v, None
            if isinstance(v, tuple) and len(v) == 2 and v[1] is None and isinstance(v[0], torch.Tensor):
                return v[0], None
            return None

        b1, b2 = _maybe_bf16(l1_weights), _maybe_bf16(l2_weights)
        if b1 is not None or b2 is not None:
            if b1 is None or b2 is None:
                raise ValueError("Both projections must have the same weight dtype")
            w1_bf, w2_bf = b1[0], b2[0]
            if w1_bf.dtype != torch.bfloat16 or w2_bf.dtype != torch.bfloat16:
                raise ValueError("Bare weights without scales must be BF16 shared expert weights")
            if w1_bf.ndim != w2_bf.ndim or w1_bf.ndim not in (2, 3) or (w1_bf.ndim == 3 and w1_bf.shape[0] != 1):
                raise ValueError("BF16 shared weights must be 2D [N, K] or 3D [1, N, K]")
            if w1_bf.device.type != "npu" or w2_bf.device != w1_bf.device:
                raise ValueError("Move BF16 shared weights to the same NPU before preparing")
            return (w1_bf.contiguous(), None), (w2_bf.contiguous(), None)

    w1_raw, s1_raw = _pair(l1_weights, "l1_weights")
    w2_raw, s2_raw = _pair(l2_weights, "l2_weights")
    squeeze_2d_shared = False
    if w1_raw.ndim == 2 and w2_raw.ndim == 2:
        shared = True
        squeeze_2d_shared = True
        l1_weights = (w1_raw.unsqueeze(0), s1_raw.unsqueeze(0))
        l2_weights = (w2_raw.unsqueeze(0), s2_raw.unsqueeze(0))
    raw_weights = (_pair(l1_weights, "l1_weights")[0], _pair(l2_weights, "l2_weights")[0])
    w1, w2 = raw_weights
    fp8 = all(w.ndim == 3 and w.dtype == torch.float8_e4m3fn for w in (w1, w2))
    row_major = (
        not shared and fp8 and w1.shape[2] % 2 == 0 and tuple(w2.shape) == (w1.shape[0], w1.shape[2] // 2, w1.shape[1])
    )
    tile_supported = all(w.ndim == 3 and w.shape[1] % 256 == 0 for w in raw_weights)
    tiled = not shared and layout != "legacy" and tile_supported
    if layout == "tiled" and not tiled:
        raise ValueError("Tiled layout requires routed weights with N divisible by 256")
    legacy_fused = legacy_batch_size <= 256

    transformed = []
    for name, value in (("l1_weights", l1_weights), ("l2_weights", l2_weights)):
        weight, scale = _pair(value, name)
        if weight.device.type != "npu" or scale.device != weight.device:
            raise ValueError("Move weights and scales to the same NPU before preparing")
        if weight.ndim != 3:
            raise ValueError(f"{name}: weights must be [E,N,K] or packed [E,N,K/2]")
        if weight.dtype in {torch.int8, torch.uint8} and torch_npu.get_npu_format(weight) in (29, 50):
            raise ValueError(f"{name}: prepare from raw ND weights, not already converted NZ weights")
        if weight.dtype == torch.int8:
            weight = weight.view(torch.uint8)
        if weight.dtype not in {torch.uint8, torch.float8_e4m3fn}:
            raise TypeError("Weights must be packed FP4 int8/uint8 or FP8 E4M3")
        if row_major:
            experts, k, n = weight.shape
        else:
            experts, n, width = weight.shape
            k = width * (2 if weight.dtype == torch.uint8 else 1)
        expected = (experts, n, k // 64, 2)
        if k % 64:
            raise ValueError(f"{name}: K must be divisible by 64")
        int16_dtype = getattr(torch, "int16", object())
        int32_dtype = getattr(torch, "int32", object())
        if scale.dtype == int16_dtype and tuple(scale.shape) == (experts, n, k // 64):
            scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
        elif scale.dtype == int32_dtype and tuple(scale.shape) == (experts, n, k // 128) and k % 128 == 0:
            scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
        if scale.dtype != torch.float8_e8m0fnu or tuple(scale.shape) != expected:
            raise ValueError(f"{name}: expected E8M0 scales {expected} or raw packed int32 [E,N,K/128]")
        scale = scale.contiguous()
        if weight.dtype == torch.uint8:
            if not shared:
                is_gmm1 = name == "l1_weights"
                fused = tiled or legacy_fused
                if is_gmm1 and weight.shape[1] % 256:
                    raise ValueError("Routed FP4 GMM1 requires gate/up widths divisible by 128")
                with torch.inference_mode(False):
                    alternate = None
                    raw_nd_weight = weight
                    raw_nd_scale = scale
                    if is_gmm1 and keep_planar and fused:
                        planar_weight = _cast_fp4_nz(_tilepack_fp4_for_nz_cast(weight) if tiled else weight)
                        planar_scale = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                        _check_fp4_weight_format(planar_weight, name)
                        alternate = (planar_weight, planar_scale)
                    if is_gmm1 and fused:
                        weight = _interleave_gate_up_128(weight)
                        scale = _interleave_gate_up_128(scale.view(torch.uint8)).view(torch.float8_e8m0fnu)
                    pre_urma = None
                    if tiled and layout == "auto" and real_torch:
                        std_fused_w = _cast_fp4_nz(weight)
                        std_fused_s = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                        _check_fp4_weight_format(std_fused_w, name)
                        pre_urma = {
                            (True if is_gmm1 else None): _RoutedWeightPair(
                                (std_fused_w, std_fused_s), fused=True if is_gmm1 else None
                            )
                        }
                        if is_gmm1 and keep_planar:
                            std_planar_w = _cast_fp4_nz(raw_nd_weight)
                            std_planar_s = raw_nd_scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                            _check_fp4_weight_format(std_planar_w, name)
                            pre_urma[False] = _RoutedWeightPair((std_planar_w, std_planar_s), fused=False)
                    if tiled:
                        scale = _pack_weight_scale_blocks(scale)
                        weight = _cast_fp4_nz(_tilepack_fp4_for_nz_cast(weight))
                    else:
                        weight = _cast_fp4_nz(weight)
                        if not is_gmm1 or not fused:
                            scale = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                    _check_fp4_weight_format(weight, name)
                    pair_obj = _RoutedWeightPair(
                        (weight, scale),
                        alternate,
                        tiled=tiled,
                        fused=fused if is_gmm1 else None,
                        allow_legacy_fallback=tiled and layout == "auto",
                    )
                    if pre_urma is not None:
                        pair_obj._legacy_layouts = pre_urma
                    transformed.append(pair_obj)
                continue
            weight = _cast_fp4_nz(weight)
            _check_fp4_weight_format(weight, name)
        elif shared:
            if torch_npu.get_npu_format(weight) != 2:
                raise ValueError(f"{name}: prepare shared FP8 from raw ND weights")
            weight = torch_npu.npu_format_cast(weight, 29)
            _check_shared_fp8_weight_format(weight, name)
        transformed.append((weight, scale))
    if shared and transformed[0][0].dtype != transformed[1][0].dtype:
        raise TypeError("Shared L1 and L2 weights must use the same dtype")
    if squeeze_2d_shared:
        # Preserve 3D [1, N, K] NZ storage so both 2D and 3D shared callers work zero-copy.
        return tuple(transformed)
    return tuple(transformed)


def mega_moe(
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
    activation_clamp=None,
    activation="swiglu",
    weight_grad_dtype=None,
    weight_grad_out=None,
    shared_x=None,
    shared_out=None,
):
    """Explicit-input convenience API; prefer fp8_fp4_mega_moe for DeepGEMM-style use.

    x: BF16 [B,H], or (FP8 E4M3 [B,H], E8M0 [B,H/32]).
    FP8 is copied into the original communication record, never dequantized/requantized.
    Routed work uses the prefill scheduler; W4 shared strategy switches at B=256.
    BF16 accepts explicit inputs and returns (y, counts), including fused shared training.
    W8A8 training uses the plan selected when creating the buffer.
    """
    if activation not in ("swiglu", "swiglu_soft_clamp"):
        raise NotImplementedError("Only SwiGLU and swiglu_soft_clamp are supported")
    if getattr(sym_buffer, "mma_type", None) == "bf16xbf16":
        import torch

        if timer is not None:
            raise ValueError("Use BF16 timer capture")
        if weight_grad_dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError("weight_grad_dtype must be torch.float32 or torch.bfloat16")
        if getattr(sym_buffer, "flexbal", False):
            from .balancing import fast_bf16_mega_moe

            y = fast_bf16_mega_moe(
                x,
                topk_idx,
                topk_weights,
                l1_weights,
                l2_weights,
                sym_buffer,
                shared_l1_weights=shared_l1_weights,
                shared_l2_weights=shared_l2_weights,
                activation_clamp=activation_clamp,
                out=out,
                weight_grad_dtype=weight_grad_dtype,
                weight_grad_out=weight_grad_out,
                shared_x=shared_x,
                shared_out=shared_out,
            )
            return y if shared_x is not None or shared_out is not None else (y, sym_buffer.last_counts)
        from ._bf16 import run

        y = torch.empty_like(x) if out is None else out
        counts = run(
            y,
            l1_weights,
            l2_weights,
            sym_buffer,
            shared_l1_weights,
            shared_l2_weights,
            None,
            "swiglu",
            activation_clamp,
            True,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out,
            shared_x=shared_x,
            shared_out=shared_out,
            inputs=(x, topk_idx, topk_weights),
        )
        return counts if shared_x is not None or shared_out is not None else (y, counts)
    training = getattr(sym_buffer, "_training_api", None)
    if training is not None:
        return training.mega_moe(
            x,
            topk_idx,
            topk_weights,
            l1_weights,
            l2_weights,
            sym_buffer,
            shared_l1_weights=shared_l1_weights,
            shared_l2_weights=shared_l2_weights,
            out=out,
            timer=timer,
            activation_clamp=activation_clamp,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out,
            shared_x=shared_x,
            shared_out=shared_out,
        )
    if weight_grad_dtype is not None or weight_grad_out is not None:
        raise ValueError("Training arguments require W8A8 training")
    soft_clamp = activation == "swiglu_soft_clamp" or getattr(sym_buffer, "activation", None) == "swiglu_soft_clamp"
    return _run(
        x,
        topk_idx,
        topk_weights,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=out,
        timer=timer,
        activation_clamp=activation_clamp,
        soft_clamp=soft_clamp,
        shared_x=shared_x,
        shared_out=shared_out,
    )


def _run(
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
    native_a4=False,
    rms_weight=None,
    rms_eps=1e-6,
    soft_clamp=False,
    shared_x=None,
    shared_out=None,
):
    import torch

    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    w8 = sym_buffer.mma_type == "fp8xfp8" and not getattr(sym_buffer, "_ll_view", False)
    soft_clamp = soft_clamp or getattr(sym_buffer, "activation", None) == "swiglu_soft_clamp"
    if activation_clamp is not None:
        if (
            isinstance(activation_clamp, bool)
            or not isinstance(activation_clamp, numbers.Real)
            or not math.isfinite(activation_clamp)
            or not 0 < activation_clamp <= 3.4028234663852886e38
        ):
            raise ValueError("activation_clamp must be None or finite positive FP32")
        activation_clamp = float(activation_clamp)
    from .backend import select_call_backend
    from .weights import WeightHandle

    b = sym_buffer
    ll = getattr(b, "uses_ll", False)
    if soft_clamp and (activation_clamp is None or native_a4):
        raise ValueError("Soft SwiGLU needs an A8W4 plan and a positive limit")
    if rms_weight is not None:
        if (
            not math.isfinite(rms_eps)
            or rms_eps <= 0
            or rms_weight.device != b._device
            or rms_weight.dtype not in (torch.float32, torch.bfloat16)
            or rms_weight.shape != (b.hidden,)
            or not rms_weight.is_contiguous()
            or (out is not None and out.untyped_storage().data_ptr() == rms_weight.untyped_storage().data_ptr())
        ):
            raise ValueError("Expected distinct contiguous BF16/FP32 RMS scale [H] and positive epsilon")
        if (
            cumulative_stats is not None
            and cumulative_stats.untyped_storage().data_ptr() == rms_weight.untyped_storage().data_ptr()
        ):
            raise ValueError("Cumulative stats must not alias RMS weight")
        rms_weight = rms_weight.float()
    if native_a4 != (getattr(b, "mma_type", None) == "fp4xfp4"):
        raise ValueError("Use fp4_fp4_mega_moe with an fp4xfp4 buffer")
    prepacked_ll = isinstance(l1_weights, _LLWeightPair) or isinstance(l2_weights, _LLWeightPair)
    if prepacked_ll:
        if (
            not isinstance(l1_weights, _LLWeightPair)
            or not isinstance(l2_weights, _LLWeightPair)
            or l1_weights.shared
            or l2_weights.shared
            or not l1_weights.is_gmm1
            or l2_weights.is_gmm1
            or l1_weights.packed != native_a4
            or l2_weights.packed != native_a4
        ):
            raise ValueError("Pre-converted LL routed weights must match buffer precision and (l1, l2) roles")
        if shared_l1_weights is not None or shared_l2_weights is not None:
            if (
                not isinstance(shared_l1_weights, _LLWeightPair)
                or not isinstance(shared_l2_weights, _LLWeightPair)
                or not shared_l1_weights.shared
                or not shared_l2_weights.shared
                or not shared_l1_weights.is_gmm1
                or shared_l2_weights.is_gmm1
            ):
                raise ValueError("Pre-converted LL routed weights require pre-converted LL shared weights")
        if not ll or rms_weight is not None or soft_clamp:
            raise ValueError(
                "Pre-converted LL weights require an LL-enabled SymmBuffer without Wave fallback epilogues"
            )
    elif isinstance(shared_l1_weights, _LLWeightPair) or isinstance(shared_l2_weights, _LLWeightPair):
        raise ValueError("Pre-converted LL shared weights require pre-converted LL routed weights")
    if native_a4 and not prepacked_ll:
        if not isinstance(l1_weights, _NativeGateUpPair):
            raise ValueError(
                "Prepare routed A4W4 GMM1 from planar weights and scales with this wheel's "
                "transform_weights_for_mega_moe(..., layout='a4w4_nd')"
            )
        for pair in (l2_weights, shared_l1_weights, shared_l2_weights):
            if isinstance(pair, _NativeGateUpPair):
                raise ValueError("The paired A4W4 gate/up layout is only valid for routed GMM1")
            if pair is not None and not isinstance(pair, _NativeNDPair):
                raise ValueError("A4W4 requires transform_weights_for_mega_moe(..., layout='a4w4_nd')")
    real_torch = hasattr(torch, "Tensor") and isinstance(getattr(torch, "Tensor", None), type)
    data, scales = _pair(x, "x") if isinstance(x, tuple) else (x, None)
    if data.ndim != 2 or not 0 < data.shape[0] <= b.num_max_tokens_per_rank or data.shape[1] != b.hidden:
        raise ValueError("x must be nonempty [BS,H] within the buffer capacity")
    if data.device != b._device:
        raise ValueError("x must be on the buffer's creating device")

    routed_owner = None
    shared_owner = None
    if isinstance(l1_weights, WeightHandle) or isinstance(l2_weights, WeightHandle):
        if (
            not isinstance(l1_weights, WeightHandle)
            or not isinstance(l2_weights, WeightHandle)
            or l1_weights.owner is not l2_weights.owner
            or l1_weights.index != 0
            or l2_weights.index != 1
            or l1_weights.owner.shared
        ):
            raise ValueError("Supply matching routed (owner.l1, owner.l2) WeightHandles")
        routed_owner = l1_weights.owner
        if routed_owner.count != b.num_experts // b.group.size():
            raise ValueError("Routed TensorList expert count differs from buffer local_experts")

    if (shared_l1_weights is None) != (shared_l2_weights is None):
        raise ValueError("Supply both shared weight pairs, or neither")
    if isinstance(shared_l1_weights, WeightHandle) or isinstance(shared_l2_weights, WeightHandle):
        if (
            not isinstance(shared_l1_weights, WeightHandle)
            or not isinstance(shared_l2_weights, WeightHandle)
            or shared_l1_weights.owner is not shared_l2_weights.owner
            or shared_l1_weights.index != 0
            or shared_l2_weights.index != 1
            or not shared_l1_weights.owner.shared
        ):
            raise ValueError("Supply matching shared (owner.l1, owner.l2) WeightHandles")
        shared_owner = shared_l1_weights.owner
        if shared_owner.count != b.num_shared_experts:
            raise ValueError("Shared TensorList expert count differs from buffer num_shared_experts")

    def _unpack_shared(value, name):
        if real_torch and isinstance(value, torch.Tensor):
            return value, None
        if (
            real_torch
            and isinstance(value, tuple)
            and len(value) == 2
            and value[1] is None
            and isinstance(value[0], torch.Tensor)
        ):
            return value[0], None
        return _pair(value, name)

    shared_probe_dtype = None
    if shared_owner is not None:
        p1, _, _ = shared_owner.select_for_call("tiled")
        shared_probe_dtype = p1[0].dtype
    elif shared_l1_weights is not None and not w8:
        shared_probe_dtype = _unpack_shared(shared_l1_weights, "shared_l1_weights")[0].dtype

    replay_active = bool(b._plan is not None and getattr(b._plan, "compute_replay_enabled", False))
    call_backend = (
        "mte"
        if w8
        else select_call_backend(
            b,
            data.shape[0],
            shared_dtype=shared_probe_dtype,
            compute_replay=replay_active,
            prepared=b._prepared_protocol,
        )
    )
    if soft_clamp or rms_weight is not None:
        if replay_active or not b._mte_capable or data.shape[0] > b._mte_max_tokens:
            raise ValueError("The requested epilogue requires a complete Wave forward")
        call_backend = "mte"
    urma = call_backend == "urma"
    fused = urma or data.shape[0] <= getattr(_extension(), "small_batch_max_tokens", 256)

    routed_table = None
    shared_table = None
    prepared_inputs = (b.x_fp4, b.x_fp4_sf) if native_a4 else ()
    tiled = False

    if routed_owner is not None:
        mode = "fused" if urma else ("tiled" if routed_owner.tiled else ("fused" if fused else "planar"))
        (w1, s1), (w2, s2), routed_table = routed_owner.select_for_call(mode)
        tiled = mode == "tiled" and routed_owner.tiled
    else:
        w1, s1 = _pair(l1_weights, "l1_weights")
        w2, s2 = _pair(l2_weights, "l2_weights")
        if w1.dtype == torch.uint8 and not native_a4 and not prepacked_ll:
            tiled = isinstance(l1_weights, _RoutedWeightPair) and l1_weights.tiled
            if tiled != (isinstance(l2_weights, _RoutedWeightPair) and l2_weights.tiled):
                raise ValueError("Prepare both routed FP4 projections with the same layout")
            if isinstance(l1_weights, _RoutedWeightPair):
                prepared_inputs = l1_weights.tensors()
                w1, s1 = l1_weights.select(tiled or fused)
            elif not fused:
                raise ValueError(
                    "Prefill requires a tagged GMM1 layout; call transform_weights_for_mega_moe "
                    "on raw ND weights and keep its returned l1 pair intact"
                )
            if isinstance(l2_weights, _RoutedWeightPair):
                prepared_inputs += l2_weights.tensors()
                w2, s2 = l2_weights.select(True)

    shared = (None, None, None, None)
    planes = mx_input = separate_io = ()
    expected_experts = 1 if routed_table is not None else b.num_experts // b.group.size()
    expected_n = b.intermediate_hidden * 2 + (256 if prepacked_ll and b.intermediate_hidden % 256 else 0)
    expected = (expected_experts, expected_n)
    if w8:
        _routed_weight_layout(w1, w2, (expected[0], b.hidden, b.intermediate_hidden))
    if (not w8 and tuple(w1.shape[:2]) != expected) or tuple(topk_idx.shape) != (data.shape[0], b.num_topk):
        raise ValueError("Weight/routing shapes do not match the buffer configuration")
    if w8 and shared_l1_weights is not None:
        from ._shared_inference import prepare

        shared, planes, mx_input, separate_io = prepare(
            b,
            data,
            scales,
            shared_l1_weights,
            shared_l2_weights,
            shared_x,
            shared_out,
            (out, cumulative_stats, data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer),
        )
    else:
        if shared_x is not None or shared_out is not None:
            raise ValueError("Separate outputs require W8A8 shared weights")
        if shared_owner is not None:
            (sw1, ss1), (sw2, ss2), shared_table = shared_owner.select_for_call("tiled")
            shared = (sw1, sw2, ss1, ss2)
        elif shared_l1_weights is not None:
            sw1, ss1 = _unpack_shared(shared_l1_weights, "shared_l1_weights")
            sw2, ss2 = _unpack_shared(shared_l2_weights, "shared_l2_weights")
            if sw1.ndim == 2:
                if b.num_shared_experts != 1:
                    raise ValueError("2D shared weights require num_shared_experts=1")
                sw1 = sw1.reshape((1, *sw1.shape))
                if ss1 is not None:
                    ss1 = ss1.reshape((1, *ss1.shape))
            if sw2.ndim == 2:
                if b.num_shared_experts != 1:
                    raise ValueError("2D shared weights require num_shared_experts=1")
                sw2 = sw2.reshape((1, *sw2.shape))
                if ss2 is not None:
                    ss2 = ss2.reshape((1, *ss2.shape))
            shared = (sw1, sw2, ss1, ss2)
        if shared_table is None and (shared[0].shape[0] if shared[0] is not None else 0) != b.num_shared_experts:
            raise ValueError("Shared expert count does not match the buffer configuration")
    expected_dtype = torch.uint8 if b.mma_type in ("fp8xfp4", "fp4xfp4") else torch.float8_e4m3fn
    if w1.dtype != expected_dtype:
        raise TypeError("Weight dtype differs from buffer mma_type")
    if any(t is not None and t.requires_grad for t in (data, scales, topk_weights, w1, s1, w2, s2, out, *shared)):
        raise NotImplementedError("MegaMoE Beta is inference-only")
    owner_bases = set()
    for owner in (routed_owner, shared_owner):
        if owner is not None:
            owner_bases.update(owner.storage_bases)
    if out is not None and (
        out.untyped_storage().data_ptr() in owner_bases
        or any(
            out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
            for tensor in (data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer, *shared, *prepared_inputs)
            if tensor is not None
        )
    ):
        raise ValueError("out must not overlap any input or timer storage")
    if topk_idx.dtype != torch.int32:
        raise TypeError("topk_idx must be int32; convert explicitly before timing")
    if w1.dtype == torch.uint8 and not native_a4 and not prepacked_ll:
        _check_fp4_weight_format(w1, "l1_weights")
        _check_fp4_weight_format(w2, "l2_weights")

    shared_is_nz = False
    shared_is_bf16 = False
    if shared[0] is not None and not w8:
        import torch_npu

        sw1, sw2 = shared[:2]
        if sw1.dtype != sw2.dtype:
            raise TypeError("Shared L1 and L2 weights must use the same dtype")
        if prepacked_ll:
            if sw1.dtype != torch.float8_e4m3fn:
                raise TypeError("Pre-converted LL shared weights require FP8 E4M3")
        elif native_a4:
            if sw1.dtype != torch.float8_e4m3fn:
                raise TypeError("Native A4W4 requires A8W8 shared experts")
        elif real_torch and sw1.dtype == torch.bfloat16:
            shared_is_bf16 = True
            if shared[2] is not None or shared[3] is not None:
                raise ValueError("BF16 shared weights must not carry scales")
            if torch_npu.get_npu_format(sw1) != 2 or torch_npu.get_npu_format(sw2) != 2:
                raise ValueError("BF16 shared weights require contiguous ND storage")
        elif urma and sw1.dtype == torch.float8_e4m3fn:
            fmt1, fmt2 = torch_npu.get_npu_format(sw1), torch_npu.get_npu_format(sw2)
            if fmt1 in (29, 51) and fmt2 in (29, 51):
                shared_is_nz = True
            elif fmt1 == 2 and fmt2 == 2 and sw1.is_contiguous() and sw2.is_contiguous():
                shared_is_nz = False
            else:
                raise ValueError("URMA shared FP8 weights require both NZ (29/51) or both contiguous ND (2)")
        else:
            if sw1.dtype not in (torch.uint8, torch.float8_e4m3fn):
                raise TypeError("Shared L1 and L2 weights must use the same dtype, packed FP4 or FP8 E4M3")
            check_format = _check_fp4_weight_format if sw1.dtype == torch.uint8 else _check_shared_fp8_weight_format
            check_format(sw1, "shared_l1_weights")
            check_format(sw2, "shared_l2_weights")
    if cumulative_stats is not None:
        stats = cumulative_stats
        if (
            stats.dtype != torch.int32
            or tuple(stats.shape) != (b.num_experts // b.group.size(),)
            or stats.device != b._device
            or not stats.is_contiguous()
        ):
            raise ValueError("Cumulative stats must be contiguous local-expert int32 on the buffer device")
        if stats.untyped_storage().data_ptr() in owner_bases or any(
            stats.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (data, scales, topk_idx, topk_weights, w1, w2, s1, s2, out, timer, *shared, *prepared_inputs)
            if t is not None
        ):
            raise ValueError("Cumulative stats must not alias inputs, output or timer")
    runtime = b._runtime
    with b._lock:
        runtime.ensure_alive()
        caller = npu_api().current_stream(runtime.device)
        capturing = b._stream_is_capturing()
        runtime.stream.wait_stream(caller)
        # 同一 owner 的调用串行进入专属流，禁止不同流覆盖仍在使用的对称空间。
        with npu_api().stream(runtime.stream):
            if w8:
                b._prepare(data.shape[0], capturing=capturing)
                shared_mx = ()
                if shared[0] is not None and b.shared_precision == "mxfp8":
                    from ._w8a8 import _shared_operand

                    # Only a routed BF16 input is quantized by the inline dispatch stage.
                    if separate_io and not mx_input:
                        mx_input = _shared_operand(separate_io[0])
                    if not planes:
                        planes = (*_shared_operand(shared[0]), *_shared_operand(shared[1]))
                    shared_mx = (*mx_input, *planes)
                extra_w8 = {"shared_mx": shared_mx, "udma_stages": b._udma_stages}
                if separate_io:
                    extra_w8["shared_x"] = separate_io[0]
                    extra_w8["shared_out"] = separate_io[1]
                result = b._plan.forward(
                    data,
                    scales,
                    topk_idx,
                    topk_weights,
                    w1,
                    w2,
                    s1,
                    s2,
                    timer,
                    *shared,
                    out,
                    False,
                    activation_clamp,
                    **extra_w8,
                )
            else:
                legacy = (
                    not urma
                    and not prepacked_ll
                    and b.mma_type == "fp8xfp4"
                    and (not tiled or shared_probe_dtype == torch.uint8)
                )
                if ll:
                    view = (b.x_fp4, b.x_fp4_sf) if native_a4 else (data, scales)
                    # Continuous WeightHandles expose the same tensors as direct pairs.
                    # LL packs every expert, so a TensorList's first entry is insufficient.
                    compatible = (
                        (native_a4 or tiled or prepacked_ll)
                        and routed_table is None
                        and shared_table is None
                        and not replay_active
                        and not soft_clamp
                        and rms_weight is None
                        and shared_probe_dtype in (None, torch.float8_e4m3fn)
                        and view[1] is not None
                        and (view[0].data_ptr(), view[1].data_ptr()) == b._wire_pair
                    )
                    if prepacked_ll:
                        if not compatible or urma:
                            raise ValueError("Pre-converted LL weights require registered LL inputs and no fallback")
                        b._agreed_ll = True
                        panels = ((w1, w2, s1, s2), shared)
                    else:
                        panels = b._ll_streams(compatible, (w1, w2, s1, s2), shared, native_a4, capturing, legacy=legacy)
                        if panels is None:
                            # A fallback must not inherit LL channel or graph state.
                            ll = False
                urma_shared_mode = 1 if shared_is_bf16 else (2 if shared_is_nz else 0)
                force_s0_mte = (not urma) and shared_is_bf16
                call_shared_i = int(shared[0].shape[1]) // 2 if urma and shared[0] is not None else 0
                b._prepare(
                    data.shape[0],
                    capturing=capturing,
                    call_backend=call_backend,
                    fallback=b.uses_ll and not ll,
                    legacy=legacy and (b.route_weight_before_quant or b.variable_token_counts),
                    shared_mode=urma_shared_mode if urma else None,
                    force_s0_mte=force_s0_mte,
                    shared_intermediate=call_shared_i,
                )
                if urma:
                    if tiled and routed_owner is None:
                        w1, s1 = l1_weights.select_legacy(True, runtime.stream, capturing=capturing)
                        w2, s2 = l2_weights.select_legacy(True, runtime.stream, capturing=capturing)
                    result = b._plan.forward(
                        data,
                        scales,
                        topk_idx,
                        topk_weights,
                        w1,
                        w2,
                        s1,
                        s2,
                        timer,
                        *shared,
                        out,
                        False,
                        activation_clamp,
                        routed_table,
                        shared_table,
                        shared_is_nz,
                    )
                else:
                    native_args = ()
                    optimized = getattr(b._plan, "optimized_available", False)
                    if activation_clamp is not None and not optimized:
                        raise ValueError("Activation clamp requires an optimized MegaMoE plan")
                    if (
                        tiled
                        and routed_owner is None
                        and (
                            not optimized
                            or (shared[0] is not None and not force_s0_mte and shared[0].dtype == torch.uint8)
                        )
                    ):
                        w1, s1 = l1_weights.select_legacy(fused, runtime.stream, capturing=capturing)
                        w2, s2 = l2_weights.select_legacy(True, runtime.stream, capturing=capturing)
                        legacy_storage = {t.untyped_storage().data_ptr() for t in (w1, s1, w2, s2)}
                        if out is not None and out.untyped_storage().data_ptr() in legacy_storage:
                            raise ValueError("out must not overlap any input or timer storage")
                        if (
                            cumulative_stats is not None
                            and cumulative_stats.untyped_storage().data_ptr() in legacy_storage
                        ):
                            raise ValueError("Cumulative stats must not alias inputs, output or timer")
                        tiled = False
                    elif (
                        tiled
                        and routed_owner is not None
                        and (
                            not optimized
                            or (shared[0] is not None and not force_s0_mte and shared[0].dtype == torch.uint8)
                        )
                    ):
                        (w1, s1), (w2, s2), routed_table = routed_owner.select_for_call("fused" if fused else "planar")
                        tiled = False
                    use_optimized = optimized and (native_a4 or tiled or prepacked_ll or w1.dtype == torch.float8_e4m3fn)
                    call_shared = (None, None, None, None) if force_s0_mte else shared
                    if ll and (
                        not use_optimized
                        or force_s0_mte
                        or scales is None
                        or (b.num_shared_experts and (shared[0] is None or shared[0].dtype != torch.float8_e4m3fn))
                    ):
                        raise ValueError("LL requires buffered MX inputs and FP8 shared weights")
                    if (rms_weight is not None or soft_clamp) and (not use_optimized or force_s0_mte):
                        raise ValueError("Requested epilogue needs all experts in the same Wave plan")
                    if native_a4:
                        if not use_optimized or b.routed_mode != "a4w4":
                            raise RuntimeError("Native A4W4 kernel unavailable in the active wheel")
                        bs = data.shape[0]
                        native_args = (True, activation_clamp, None, None, False, b.x_fp4[:bs], b.x_fp4_sf[:bs])
                    elif routed_table is not None or shared_table is not None:
                        native_args = (use_optimized, activation_clamp, routed_table, shared_table)
                    elif use_optimized or activation_clamp is not None:
                        native_args = (use_optimized, activation_clamp)
                    if ll:
                        (w1, w2, s1, s2), call_shared = panels
                    result = b._plan.forward(
                        data,
                        scales,
                        topk_idx,
                        topk_weights,
                        w1,
                        w2,
                        s1,
                        s2,
                        timer,
                        *call_shared,
                        out,
                        *native_args,
                        **(
                            {"rms_weight": rms_weight, "rms_eps": rms_eps, "soft_clamp": soft_clamp}
                            if rms_weight is not None or soft_clamp
                            else {}
                        ),
                    )
                    if force_s0_mte:
                        import torch.nn.functional as F

                        sw1_2d = shared[0][0]
                        sw2_2d = shared[1][0]
                        if scales is None:
                            bf16_in = data
                        else:
                            exp_u32 = scales.view(torch.uint8).to(torch.int32) << 23
                            sf_f32 = exp_u32.view(torch.float32).unsqueeze(-1)
                            x_f32 = data.to(torch.float32).reshape(data.shape[0], -1, 32) * sf_f32
                            bf16_in = x_f32.reshape(data.shape).to(torch.bfloat16)
                        proj1 = torch.matmul(bf16_in, sw1_2d.t()).float()
                        half_i = proj1.shape[1] // 2
                        gate, up = proj1[:, :half_i], proj1[:, half_i:]
                        if activation_clamp is not None:
                            gate = torch.clamp(gate, max=activation_clamp)
                            up = torch.clamp(up, min=-activation_clamp, max=activation_clamp)
                        act = F.silu(gate) * up
                        shared_out = torch.matmul(act.to(torch.bfloat16), sw2_2d.t())
                        result[0].add_(shared_out)
            if cumulative_stats is not None and not b._wave_rows:
                cumulative_stats.add_(result[1])
                cumulative_stats.record_stream(runtime.stream)
        if capturing:
            if ll and not prepacked_ll:
                # Graph replay reads the converted tensors by address, even
                # after eager weights are replaced or explicitly invalidated.
                b._ll_graph_panels[id(panels)] = panels
            # Recording a complete forward does not execute its dispatch.
            if hasattr(b._plan, "disable_compute_replay"):
                b._plan.disable_compute_replay()
        caller.wait_stream(runtime.stream)
        for tensor in result:
            tensor.record_stream(caller)
        if cumulative_stats is not None and b._wave_rows:
            # The caller already waits for the complete window sequence.
            cumulative_stats.add_(result[1])
            cumulative_stats.record_stream(caller)
        if separate_io:
            # A supplied output may have been allocated on a third stream.
            separate_io[1].record_stream(caller)
            return result[0], separate_io[1]
        return result


def fp4_fp4_mega_moe(
    y: Tensor,
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    sym_buffer: SymmBuffer,
    shared_l1_weights: WeightPair | None = None,
    shared_l2_weights: WeightPair | None = None,
    cumulative_local_expert_recv_stats: Tensor | None = None,
    recipe=(1, 1, 32),
    activation="swiglu",
    activation_clamp=10.0,
    fast_math=True,
    *,
    x=None,
    timer=None,
    rms_weight=None,
    rms_eps=1e-6,
) -> None:
    """Launch both routed GMMs in MXFP4. Shared GMMs consume independent FP8 data."""
    import torch

    if x is not None or recipe != (1, 1, 32) or activation != "swiglu" or fast_math is not True:
        raise ValueError("Native A4W4 requires buffered MX inputs and hard-clamped SwiGLU")
    if y.ndim != 2 or y.dtype != torch.bfloat16 or not 0 < y.shape[0] <= sym_buffer.num_max_tokens_per_rank:
        raise ValueError("y must be BF16 [BS,H] within the buffer capacity")
    bs = y.shape[0]
    _run(
        (sym_buffer.x[:bs], sym_buffer.x_sf[:bs]),
        sym_buffer.topk_idx[:bs],
        sym_buffer.topk_weights[:bs],
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=y,
        timer=timer,
        cumulative_stats=cumulative_local_expert_recv_stats,
        activation_clamp=activation_clamp,
        native_a4=True,
        rms_weight=rms_weight,
        rms_eps=rms_eps,
    )


def prepare_shared_w8a8_weights(*args, **kwargs):
    """Expose shared MXFP8 planes to W8A8 training without repacking W1 dgrad."""
    from ._w8a8_api import prepare_shared_w8a8_weights as prepare

    return prepare(*args, **kwargs)


def prepare_w8a8_weights(*args, **kwargs):
    """Prepare local weights or register them with the selected training buffer."""
    from ._w8a8_api import prepare_w8a8_weights as prepare

    return prepare(*args, **kwargs)


def register_w8a8_weights(*args, **kwargs):
    from ._w8a8_api import register_w8a8_weights as register

    return register(*args, **kwargs)


def prepare_quantized_w8a8_weights(*args, **kwargs):
    from ._w8a8_api import prepare_quantized_w8a8_weights as prepare

    return prepare(*args, **kwargs)


def fp8_fp4_mega_moe(
    y: Tensor,
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    sym_buffer: SymmBuffer,
    shared_l1_weights: WeightPair | None = None,
    shared_l2_weights: WeightPair | None = None,
    cumulative_local_expert_recv_stats: Tensor | None = None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = True,
    *,
    x: Tensor | None = None,
    timer: Tensor | None = None,
    rms_weight: Tensor | None = None,
    rms_eps: float = 1e-6,
    prepared_weights=None,
    prepared_shared_weights=None,
    backward_weights_provider=None,
    weight_grad_dtype=None,
    weight_grad_out=None,
    shared_x=None,
    shared_out=None,
) -> None:
    """Write BF16 y in place and accumulate stats if supplied.

    Separate W8A8 outputs return (y, shared_out). Otherwise return None.

    Positional parameters follow DeepGEMM. Ascend-only keyword extensions:
    x can be BF16 [BS,H] or an explicit W8A8 (E4M3, E8M0) pair;
    timer is a fresh buffer.allocate_timer() for a separate diagnostic call.
    The plan selects weighting before quantization or after GMM2.
    """
    training = getattr(sym_buffer, "_training_api", None)
    if training is not None:
        return training.fp8_fp4_mega_moe(
            y,
            l1_weights,
            l2_weights,
            sym_buffer,
            shared_l1_weights,
            shared_l2_weights,
            cumulative_local_expert_recv_stats,
            recipe,
            activation,
            activation_clamp,
            fast_math,
            x=x,
            timer=timer,
            prepared_weights=prepared_weights,
            prepared_shared_weights=prepared_shared_weights,
            backward_weights_provider=backward_weights_provider,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out,
            shared_x=shared_x,
            shared_out=shared_out,
        )
    if any(
        value is not None
        for value in (
            prepared_weights,
            prepared_shared_weights,
            backward_weights_provider,
            weight_grad_dtype,
            weight_grad_out,
        )
    ):
        raise ValueError("Training arguments require W8A8 training")
    if recipe != (1, 1, 32) or activation not in ("swiglu", "swiglu_soft_clamp") or fast_math is not True:
        raise NotImplementedError("Beta supports recipe=(1,1,32), SwiGLU and default math only")
    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    import torch

    sym_buffer._runtime.ensure_alive()
    soft = activation == "swiglu_soft_clamp" or getattr(sym_buffer, "activation", None) == "swiglu_soft_clamp"
    if y.ndim != 2 or y.dtype != torch.bfloat16:
        raise ValueError("y must be BF16 [BS,H]")
    bs = y.shape[0]
    if x is None and sym_buffer.mma_type == "fp8xfp8" and shared_l1_weights is not None and shared_x is None:
        raise ValueError("Pass original BF16 x or an explicit MXFP8 input for shared experts")
    if isinstance(x, tuple) and sym_buffer.mma_type == "fp8xfp8":
        if tuple(_pair(x, "x")[0].shape) != (bs, sym_buffer.hidden):
            raise ValueError("Expected MXFP8 x [BS,H]")
    elif x is not None and (x.dtype != torch.bfloat16 or tuple(x.shape) != (bs, sym_buffer.hidden)):
        raise ValueError("x override must be BF16 [BS,H]; omit x for buffered FP8 input")
    result = _run(
        (sym_buffer.x[:bs], sym_buffer.x_sf[:bs]) if x is None else x,
        sym_buffer.topk_idx[:bs],
        sym_buffer.topk_weights[:bs],
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=y,
        timer=timer,
        cumulative_stats=cumulative_local_expert_recv_stats,
        activation_clamp=activation_clamp,
        soft_clamp=soft,
        rms_weight=rms_weight,
        rms_eps=rms_eps,
        shared_x=shared_x,
        shared_out=shared_out,
    )
    if shared_x is not None or shared_out is not None:
        return result


def bf16_mega_moe(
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
    *,
    weight_grad_dtype=None,
    weight_grad_out=None,
    shared_x=None,
    shared_out=None,
    plan=None,
    peer_home_weights=None,
    backward_weights_provider=None,
    weight_version=None,
    weight_layout="canonical",
):
    """Write BF16 y in place; dispatches both Native (flexbal=False) and FlexBal (flexbal=True) BF16."""
    if getattr(sym_buffer, "flexbal", False):
        if activation != "swiglu" or fast_math is not True:
            raise NotImplementedError("BF16 supports SwiGLU and the default math configuration")
        from .balancing import balanced_bf16_mega_moe

        result = balanced_bf16_mega_moe(
            y,
            l1_weights,
            l2_weights,
            sym_buffer,
            plan=plan,
            activation_clamp=activation_clamp,
            shared_l1_weights=shared_l1_weights,
            shared_l2_weights=shared_l2_weights,
            peer_home_weights=peer_home_weights,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out,
            shared_x=shared_x,
            shared_out=shared_out,
            backward_weights_provider=backward_weights_provider,
            weight_version=weight_version,
            weight_layout=weight_layout,
        )
        if cumulative_local_expert_recv_stats is not None and sym_buffer.last_counts is not None:
            cumulative_local_expert_recv_stats.add_(sym_buffer.last_counts)
        if shared_x is not None or shared_out is not None:
            return result
        return None
    from ._bf16 import run

    result = run(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights,
        shared_l2_weights,
        cumulative_local_expert_recv_stats,
        activation,
        activation_clamp,
        fast_math,
        weight_grad_dtype=weight_grad_dtype,
        weight_grad_out=weight_grad_out,
        shared_x=shared_x,
        shared_out=shared_out,
    )
    if shared_x is not None or shared_out is not None:
        return result
