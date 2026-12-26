# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE public inputs, collective resources and native execution plans."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import importlib
import math
import numbers
import os
import threading
from typing import TYPE_CHECKING, Literal, NamedTuple

from deep_ep._runtime import Runtime, _physical_device_id, integer, warn_unclosed
from deep_ep._native import npu_api, require_native
from deep_ep._store import StoreGroup
from .validation import check_routing, collective_check

if TYPE_CHECKING:
    from collections.abc import Callable
    from torch import Tensor, dtype
    from torch.distributed import ProcessGroup
    from ._w8a8 import PreparedSharedW8A8Weights, PreparedW8A8Weight

    WeightPair = tuple[Tensor, Tensor]
    BackwardWeightsProvider = Callable[
        [], tuple[tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None, PreparedSharedW8A8Weights | None]
    ]


# Bound ordinary dynamic plans. Graphs and explicit retains own their lifetimes.
_PLAN_CACHE_LIMIT = 128


class _PreparedProtocol(NamedTuple):
    local_bs: int
    bound: int
    all_equal: bool
    max_bs: int


@lru_cache(maxsize=1)
def _extension():
    core = require_native("MegaMoE")
    if not hasattr(core, "create_megamoe_runtime"):
        raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
    try:
        extension = importlib.import_module(__package__ + "._C")
    except ImportError as error:
        raise ImportError("Cannot load MegaMoE Beta: check matching Torch, torch_npu, CANN and SHMEM") from error
    if getattr(extension, "api_protocol", None) != 16:
        raise RuntimeError("MegaMoE Python/native versions differ; rebuild and reinstall the complete Beta wheel")
    return extension


def _matching_hccl(dist, group):
    if not dist.is_initialized():
        return None
    pg = dist.group.WORLD if isinstance(group, StoreGroup) else group
    if pg is None or dist.get_backend(pg) != "hccl" or pg.rank() != group.rank() or pg.size() != group.size():
        return None
    return pg


def build_mode() -> str:
    """Return the installed MegaMoE build mode (full, train, w8a8_train, bf16_train, flexbal_train or flexbal_dev)."""
    # Wheels predating selective builds always shipped all three capabilities.
    return getattr(_extension(), "build_mode", "full")


def _check_build_mode(bf16_training: bool, w8a8_training: bool) -> None:
    mode = build_mode()
    if mode == "full":
        return
    if bf16_training:
        if mode in ("train", "bf16_train"):
            return
        feature = "BF16 training"
    elif w8a8_training:
        if mode in ("train", "w8a8_train", "flexbal_train", "flexbal_dev"):
            return
        feature = "W8A8 training"
    else:
        feature = "inference (need_grad=False)"
    raise RuntimeError(
        f"MegaMoE wheel built with DEEPEP_MEGAMOE_BUILD_MODE={mode} does not include {feature}. "
        "Install a compatible wheel or rebuild with DEEPEP_MEGAMOE_BUILD_MODE=full."
    )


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
        udma_qps=0,
        weight_arena=None,
        debug_collectives=False,
        **kwargs,
    ):
        self._megamoe_train = bf16 or w8a8_training
        self._megamoe = not self._megamoe_train
        self._megamoe_udma_qps = udma_qps
        self._megamoe_udma_port_weighted_qps = (bf16_training or w8a8_training) and udma_qps > 0
        self._use_caller_stream = bf16 or w8a8_training
        self._weight_arena = weight_arena
        super().__init__(group, capacity, timeout, debug_collectives=debug_collectives, **kwargs)

    def use_caller_stream(self):
        # The buffer lock orders submissions on the host. Order the shared SHMEM window
        # on the device as well when successive calls use different streams.
        caller = npu_api().current_stream(self.device)
        if caller != self.stream:
            caller.wait_stream(self.stream)
            self.stream = caller
        return caller


def _pair(value, name):
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be (quantized_data, E8M0_scales)")
    return value


def _flexbal_direct_home(owner):
    # Routed recompute retains a private physical W1 and scales across
    # microbatches. Only saved Gate/Up can reuse the compact replica arena.
    return (owner.fuse_shared_and_redispatch and owner.gmm1_save_type in ("bf16", "mxfp8")
            and not owner.flexbal_owner_push and not owner.dispatch_bf16)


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


def _default_flexbal_max_recv_tokens(max_tokens: int, topk: int, world_size: int, home_experts: int) -> int:
    avg_rows = max_tokens * topk
    # Align with moonep_rank's 1.15x home-bypass threshold and 256-row HomeRowBudget.
    min_rows = max((avg_rows * 115 + 99) // 100, avg_rows + 256)
    aligned = (min_rows + 255) // 256 * 256
    worst_rows = max_tokens * world_size * min(topk, 2 * home_experts)
    return min(aligned, worst_rows)


class SymmBuffer:
    """Collective resource owner. All ranks construct/call/destroy in the same order.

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
    This Beta supports nonempty, same-BS calls and one device operation at a time per buffer.
    Differentiable forwards retain independent states for their backwards.
    With fused MXFP8 shared and redispatch, shared_weight_quant="2d" selects
    32x32 block scales for the BF16 shared weights supplied to the operator.
    W8A8 training defaults to eight ranks per node. Pass the actual count for other layouts.
    """

    _ll_view = False
    _ll_heap_offset = 0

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
        gmm1_save_type: str | None = None,
        max_recv_tokens: int | None = None,
        debug_collectives: bool = False,
        save_dispatched_x: bool = True,
        route_weight_before_quant: bool | None = None,
        variable_token_counts: bool | None = None,
        save_shared_gate_up: bool = True,
        shared_gmm1_save_type: str | None = None,
        dispatch_bf16: bool = False,
        shared_precision: str = "mxfp8",
        shared_weight_quant: Literal["1d", "2d"] = "1d",
        flexbal: bool = False,
        flexbal_proportional: bool = False,
        flexbal_fixed_owner: bool = False,
        flexbal_cost_ns: tuple[int, ...] | None = None,
        flexbal_owner_push: bool = False,
        flexbal_planner: Literal["device", "device_v4", "v4", "greedy", "owner_cost"] = "device",
        flexbal_locality_quota: bool = False,
        symmetric_weight_layers: int | None = None,
        fuse_shared_and_redispatch: bool = False,
        forward_dispatch: str | None = None,
        forward_combine: str | None = None,
        backward_redispatch: str | None = None,
        backward_dispatch: str | None = None,
        backward_combine: str | None = None,
        backward_dispatch_qp_weights: tuple[int, ...] | Literal["auto"] | None = None,
    ):
        import torch
        import torch.distributed as dist

        if not isinstance(group, (StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or an initialized ProcessGroup explicitly")
        size = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        bf16 = mma_type == "bf16xbf16"
        bf16 = mma_type == "bf16xbf16"
        bf16_training = bf16 and need_grad is True
        w8a8_training = mma_type == "fp8xfp8" and need_grad is True
        zero_copy = bool(w8a8_training and flexbal)
        if symmetric_weight_layers is None:
            symmetric_weight_layers = int(zero_copy)
        if (type(symmetric_weight_layers) is not int or symmetric_weight_layers < 0
                or bool(symmetric_weight_layers) != zero_copy):
            raise ValueError("W8A8 FlexBal requires at least one symmetric weight layer, other modes require zero")
        if ranks_per_node is None:
            ranks_per_node = 8 if bf16_training or w8a8_training else 0
            if w8a8_training and flexbal:
                # Incomplete or non-node-major groups can use generic peer order.
                ranks_per_node = min(size, 8) if size <= 8 or size % 8 == 0 else 0
        stages = (forward_dispatch, forward_combine, backward_redispatch, backward_dispatch, backward_combine)
        udma_stages = 0
        qp_weights = ()
        auto_qps = 0
        if gmm1_save_type is None:
            gmm1_save_type = "bf16"
        mte_capable = True
        urma_capable = False
        urma_clos = False
        session_backend = "mte"
        use_ll = False
        fallback_bytes = 0
        # Keep user requirements separate from defaults that may adapt to
        # an old weight layout. All ranks must agree on fallback permission.
        self._allow_legacy = route_weight_before_quant is not True and variable_token_counts is not True
        error = None
        # Only the most recent successful collective defines a live protocol.
        # Cached plans for older local sizes must never select the wire format.
        self._prepared_protocol = None
        self._graph_protocol = {}
        placement_cost = None
        try:
            if shared_gmm1_save_type is None:
                shared_gmm1_save_type = "bf16" if save_shared_gate_up else "none"
            elif shared_gmm1_save_type not in ("bf16", "mxfp8", "none"):
                raise ValueError("shared_gmm1_save_type must be bf16, mxfp8 or none")
            elif not (bf16_training or w8a8_training):
                raise ValueError("shared_gmm1_save_type requires BF16 or W8A8 training")
            elif not save_shared_gate_up and shared_gmm1_save_type != "none":
                raise ValueError("save_shared_gate_up=False conflicts with saving shared GMM1")
            stage_transport = bf16 or mma_type == "fp8xfp8"
            udma_available = stage_transport and hasattr(_extension(), "training_udma_qps")
            if need_grad and udma_available:
                ext = _extension()
                udma_stages = ext.w8a8_default_udma_stages if w8a8_training else ext.bf16_default_udma_stages
            for i, engine in enumerate(stages):
                if engine not in (None, "mte", "udma"):
                    raise ValueError("Stage transport must be mte or udma")
                if engine is not None and (not stage_transport or (i >= 2 and not need_grad)):
                    raise ValueError("Transport settings require W8A8 or BF16; backward stages require training")
                if engine == "udma" and not udma_available:
                    raise ValueError("UDMA requires a wheel built with DEEPEP_MEGAMOE_UDMA=ON")
                if engine == "udma":
                    udma_stages |= 1 << i
                elif engine == "mte":
                    udma_stages &= ~(1 << i)
            integer("num_experts", num_experts, 1, 2048 if bf16 else 16384)
            integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 1, 16384 if bf16 else 65536)
            integer("num_topk", num_topk, 1, min(32, num_experts))
            integer("hidden", hidden, 256 if bf16 else 1024, 131072 if bf16 else 8192)
            integer("intermediate_hidden", intermediate_hidden, 256, 131072 if bf16 else 4096)
            integer("num_shared_experts", num_shared_experts, 0, 8)
            integer("world_size", size, 2, 1024 if bf16 else 128)
            integer("ranks_per_node", ranks_per_node, 0, size)
            integer("timeout", timeout, 1, 3600 if bf16 else 300)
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
            if bf16:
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
                session_backend = select_session_backend(ext_probe, *shape)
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
            if mma_type not in ("fp8xfp4", "fp4xfp4") and num_shared_experts:
                raise ValueError("Shared experts currently require FP8xFP4 weights")
            if hidden % (256 if bf16 else 64) or intermediate_hidden % (256 if bf16 else 128):
                divisors = (256, 256) if bf16 else (64, 128)
                raise ValueError(f"hidden must be divisible by {divisors[0]}; intermediate_hidden by {divisors[1]}")
            if activation != "swiglu" or mma_type not in {"fp8xfp4", "fp8xfp8", "bf16xbf16"}:
                raise ValueError("Only SwiGLU with fp8xfp4, fp8xfp8 or bf16xbf16 is supported")
            if bf16 and num_shared_experts > 1:
                raise ValueError("BF16 supports one local shared expert")
            if mma_type == "fp8xfp8" and num_shared_experts > 1:
                raise ValueError("W8A8 accepts one local BF16 shared MLP")
            if type(flexbal_owner_push) is not bool or (flexbal_owner_push and not flexbal):
                raise ValueError("flexbal_owner_push requires FlexBal")
            if type(flexbal_fixed_owner) is not bool or (flexbal_fixed_owner and not flexbal):
                raise ValueError("flexbal_fixed_owner requires FlexBal")
            if type(flexbal_proportional) is not bool or (flexbal_proportional and not flexbal):
                raise ValueError("flexbal_proportional requires FlexBal")
            if type(flexbal_locality_quota) is not bool or (flexbal_locality_quota and not flexbal):
                raise ValueError("flexbal_locality_quota requires FlexBal")
            if flexbal and flexbal_planner == "device":
                flexbal_planner = os.environ.get("DEEPEP_MEGAMOE_FLEXBAL_PLANNER", "device")
            if flexbal_planner == "owner_cost" and (
                not flexbal_proportional or flexbal_fixed_owner or flexbal_locality_quota
                or size != 32 or num_experts != 256 or num_topk != 8
                or num_max_tokens_per_rank != 4096 or ranks_per_node != 8
            ):
                raise ValueError("owner_cost requires EP32/8 per node, E256, M4096, Top8, proportional placement")
            if flexbal_planner not in ("device", "device_v4", "v4", "greedy", "owner_cost"):
                raise ValueError("flexbal_planner must be 'device', 'owner_cost', 'device_v4', 'v4', or 'greedy'")
            if flexbal_planner != "device" and not flexbal:
                raise ValueError("flexbal_planner requires FlexBal")
            if flexbal_cost_ns is not None and flexbal_planner != "device":
                raise ValueError("flexbal_cost_ns and flexbal_planner are mutually exclusive")
            if type(flexbal) is not bool or type(fuse_shared_and_redispatch) is not bool:
                raise TypeError("flexbal and fuse_shared_and_redispatch must be bool")
            self._flexbal_dev = build_mode() == "flexbal_dev"
            wide_layout = self._flexbal_dev and size in (2, 4) and num_experts == 256
            if flexbal and (not w8a8_training or (num_experts // size > 32 and not wide_layout)
                            or hidden % 256 or intermediate_hidden % 256):
                raise ValueError("FlexBal requires W8A8 training, a supported home layout and H/F aligned to 256")
            if flexbal and max_recv_tokens is None:
                if flexbal_fixed_owner:
                    raise ValueError("FlexBal with flexbal_fixed_owner=True requires explicit max_recv_tokens")
                max_recv_tokens = _default_flexbal_max_recv_tokens(
                    num_max_tokens_per_rank, num_topk, size, num_experts // size
                )
            if flexbal_cost_ns is not None:
                if not flexbal or size != 8 or flexbal_fixed_owner:
                    raise ValueError("flexbal_cost_ns requires EP8 FlexBal without fixed owner")
                if not isinstance(flexbal_cost_ns, (tuple, list)) or len(flexbal_cost_ns) not in (4, 5):
                    raise ValueError("flexbal_cost_ns requires four or five integer costs in ns")
                placement_cost = tuple(
                    integer("flexbal_cost_ns", value, 1 if i == 0 else 0, (1 << 31) - 1)
                    for i, value in enumerate(flexbal_cost_ns)
                )
                if len(placement_cost) == 4:
                    placement_cost += (0,)
            if fuse_shared_and_redispatch:
                if not flexbal or num_shared_experts != 1:
                    raise ValueError("FlexBal fused shared and redispatch requires one W8A8 training shared expert")
                save_dispatched_x = False
            if shared_weight_quant not in ("1d", "2d") or (
                shared_weight_quant == "2d" and not (fuse_shared_and_redispatch and shared_precision == "mxfp8")
            ):
                raise ValueError("2D shared weight quantization requires fused MXFP8 shared and redispatch")
            if type(dispatch_bf16) is not bool:
                raise ValueError("dispatch_bf16 must be a bool")
            if type(save_shared_gate_up) is not bool:
                raise TypeError("save_shared_gate_up must be bool")
            if shared_precision not in ("mxfp8", "bf16"):
                raise ValueError("shared_precision must be mxfp8 or bf16")
            if type(route_weight_before_quant) is not bool or type(variable_token_counts) is not bool:
                raise TypeError("route_weight_before_quant and variable_token_counts must be bool")
            if variable_token_counts and mma_type not in ("fp8xfp4", "fp4xfp4"):
                raise ValueError("Variable token counts require A8W4 or A4W4")
            if route_weight_before_quant and mma_type not in ("fp8xfp4", "fp4xfp4"):
                raise ValueError("Pre-quantization route weighting requires W4")
            if num_experts % size or num_experts // size > (32 if bf16 else 128):
                raise ValueError(f"Experts must divide EP, with at most {32 if bf16 else 128} local experts")
            if (
                type(need_grad) is not bool
                or type(debug_collectives) is not bool
                or type(save_dispatched_x) is not bool
            ):
                raise TypeError("need_grad, debug_collectives and save_dispatched_x must be bool")
            if gmm1_save_type not in {"bf16", "none", "mxfp8"}:
                raise ValueError("gmm1_save_type must be bf16, none or mxfp8")
            # Select by buffer contract, including training calls made inside torch.no_grad().
            _check_build_mode(bf16_training, w8a8_training)
            if self._flexbal_dev:
                # Two bits of capacity matter to the packed reduction: a 32-group
                # bitmap and a 16-bit route ordinal. Slot capacity was checked above.
                if (size not in (2, 4, 8, 16, 32, 64, 128) or num_topk > 32
                        or num_max_tokens_per_rank % 256 or num_max_tokens_per_rank // 256 > 32
                        or num_max_tokens_per_rank * num_topk > 1 << 16):
                    raise ValueError("flexbal_dev requires complete 256-row groups within token capacity")
                if (not flexbal or not fuse_shared_and_redispatch or not flexbal_proportional
                        or flexbal_fixed_owner or flexbal_owner_push or flexbal_locality_quota
                        or placement_cost is not None or flexbal_planner != "device"):
                    raise ValueError("flexbal_dev requires proportional device FlexBal with fused shared replay")
                if (shared_precision != "mxfp8" or shared_weight_quant != "2d" or gmm1_save_type == "none"
                        or shared_gmm1_save_type != "bf16" or dispatch_bf16 or udma_stages != 31
                        or backward_dispatch_qp_weights is not None):
                    raise ValueError("flexbal_dev requires 2D MXFP8, BF16 or MXFP8 routed and BF16 shared Gate/Up, "
                                     "and all five UDMA stages without QP overrides")
            if bf16:
                if max_recv_tokens is None and not need_grad:
                    max_recv_tokens = _extension()._inference_max_recv_tokens(
                        num_max_tokens_per_rank, size, num_topk, num_experts // size
                    )
                integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif w8a8_training:
                if max_recv_tokens is not None:
                    integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
                    if self._flexbal_dev:
                        routes = num_max_tokens_per_rank * num_topk
                        if max_recv_tokens < routes:
                            raise ValueError("flexbal_dev requires capacity for at least the average route count")
                        # Match InferenceMaxRecvTokens on both sides of autograd.
                        slots = 2 * num_experts // size
                        max_recv_tokens = min(max_recv_tokens, num_max_tokens_per_rank * size * min(num_topk, slots))
            elif not save_dispatched_x or need_grad or max_recv_tokens is not None or gmm1_save_type != "bf16":
                raise ValueError("Training and receive-capacity settings require BF16 or W8A8 training")
            if ranks_per_node and size % ranks_per_node:
                raise ValueError("ranks_per_node must divide EP (contiguous node-major ranks)")
            qp_weight_path = (w8a8_training and udma_stages & (1 << 3) and
                              gmm1_save_type != "none" and not dispatch_bf16)
            if isinstance(backward_dispatch_qp_weights, str) and backward_dispatch_qp_weights == "auto":
                if qp_weight_path and 0 < ranks_per_node < size:
                    qp_count = _extension().training_udma_qps()
                    auto_qps = qp_count if size > qp_count else 0
            elif backward_dispatch_qp_weights is not None:
                if not qp_weight_path:
                    raise ValueError("QP weights require saved Gate/Up and UDMA dY Dispatch with MXFP8 transport")
                if not 0 < ranks_per_node < size:
                    raise ValueError("QP weights require a multi-node EP group with explicit ranks_per_node")
                qp_count = _extension().training_udma_qps()
                qp_weights = tuple(backward_dispatch_qp_weights)
                if size <= qp_count or len(qp_weights) != qp_count:
                    raise ValueError("QP weights require one weight per local QP and more EP ranks than QPs")
                for weight in qp_weights:
                    integer("backward_dispatch_qp_weights entry", weight, 1, 255)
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
            gmm1_save_type,
            max_recv_tokens,
            debug_collectives,
            save_dispatched_x,
            shared_gmm1_save_type,
            dispatch_bf16,
            shared_precision,
            udma_stages,
            route_weight_before_quant,
            variable_token_counts,
            self._allow_legacy,
            session_backend,
            use_ll,
            urma_clos,
            getattr(self, "_flexbal_dev", False),
        )
        if self._ll_view:
            config += ("mixed_ll",)
        if flexbal:
            config += (symmetric_weight_layers, shared_weight_quant, flexbal_proportional, flexbal_fixed_owner,
                       flexbal_owner_push, flexbal_planner, flexbal_locality_quota,
                       fuse_shared_and_redispatch, placement_cost)
        # QP weights can differ by rank. They change local read ownership, not the shared window layout.
        collective_check(group, "configuration", error, config)
        ext = _extension()
        mte_symm_bytes = 0
        urma_symm_bytes = 0
        mte_max_tokens = num_max_tokens_per_rank
        if bf16:
            if not getattr(ext, "bf16_enabled", False):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            capacity = int(
                ext.bf16_buffer_size(
                    num_max_tokens_per_rank,
                    hidden,
                    intermediate_hidden,
                    num_topk,
                    size,
                    num_experts // size,
                    max_recv_tokens,
                    need_grad,
                )
            )
        elif w8a8_training:
            home = num_experts // size
            dimensions = (size, home * (2 if flexbal else 1), num_max_tokens_per_rank, num_topk, hidden)
            forward_bytes = ext.w8a8_training_buffer_size(*dimensions, save_dispatched_x and dispatch_bf16)
            backward_bytes = ext.w8a8_backward_buffer_size(*dimensions, not save_dispatched_x)
            capacity = forward_bytes + backward_bytes
            if flexbal:
                if getattr(ext, "w8a8_balance_protocol", None) != 5:
                    raise RuntimeError("Install the W8A8 FlexBal native extension for this Python package")
                balance_offset = (capacity + (1 << 21) - 1) // (1 << 21) * (1 << 21)
                capacity = (balance_offset + ext.bf16_balance_buffer_size(size, hidden, intermediate_hidden, home, home)
                            + ext.rank_planner_window_size(size, home))
                capacity = (capacity + (1 << 21) - 1) // (1 << 21) * (1 << 21)
        else:
            if not getattr(ext, "quantized_enabled", True):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            # A4W4 always needs Wave. Only preweighted routes carry K floats per token.
            a4_size = {}
            if mma_type == "fp4xfp4":
                a4_size = dict(is_a4w4=True, route_weight_before_quant=route_weight_before_quant)
            if mte_capable:
                req_opt = mma_type == "fp4xfp4" or route_weight_before_quant or variable_token_counts
                try:
                    mte_symm_bytes = int(
                        ext.buffer_size(
                            size,
                            num_experts // size,
                            num_max_tokens_per_rank,
                            num_topk,
                            hidden,
                            req_opt,
                            **a4_size,
                            **({"native_ll": True} if use_ll else {}),
                        )
                    )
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
            if use_ll and not self._ll_view and mte_config_supported(*shape):
                fallback_bytes = int(
                    ext.buffer_size(
                        size, num_experts // size, num_max_tokens_per_rank, num_topk, hidden, True, **a4_size
                    )
                )
            capacity = mte_symm_bytes + urma_symm_bytes + fallback_bytes
        self._lock = threading.Lock()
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
        self._urma_symm_bytes = urma_symm_bytes
        self.group, self.num_experts = group, num_experts
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts, self.mma_type = num_shared_experts, mma_type
        self.route_weight_before_quant = route_weight_before_quant
        self.variable_token_counts = variable_token_counts
        self.ranks_per_node = ranks_per_node
        self.shared_gmm1_save_type = shared_gmm1_save_type
        self.save_shared_gate_up = shared_gmm1_save_type != "none"
        self.shared_precision = "bf16" if bf16 else shared_precision
        # Bound per forward so interleaved microbatches keep their own shared backward provider.
        self.shared_backward = None
        self.shared_forward = None
        self.dispatch_bf16 = dispatch_bf16
        self.need_grad, self.gmm1_save_type = need_grad, gmm1_save_type
        self.flexbal = flexbal
        if flexbal:
            self._shared_weight_quant = shared_weight_quant
            self.flexbal_proportional = flexbal_proportional
            self.flexbal_fixed_owner = flexbal_fixed_owner
            self.flexbal_cost_ns = placement_cost
            self.flexbal_owner_push = flexbal_owner_push
            self.flexbal_planner = flexbal_planner
            self.flexbal_locality_quota = flexbal_locality_quota
            self._host_plan_cache = {}
            self._v4_last_opts = None
            self.fuse_shared_and_redispatch = fuse_shared_and_redispatch
            self.dispatch_rebuilder_factory = None
            self._balance = self.last_plan = None
            self._mx_replica_ready = None
            self._w8a8_standalone = True
            # FlexBal configuration validation already requires 256-aligned H/F.
            self._p1_udma_replica_pipeline = (
                udma_stages == 31 and _flexbal_direct_home(self)
                and num_shared_experts == 1 and shared_precision == "mxfp8"
                and self.save_shared_gate_up and not save_dispatched_x
            )
            self._mx_shared_weight_planes = {}
            self._weight_stream = torch.npu.Stream(device=self._device)
            self._sequence = self._gradient_epoch = 0
            self._balance_offset = balance_offset - forward_bytes
        self._udma_stages = udma_stages
        self._backward_dispatch_qp_weights = qp_weights
        self.save_dispatched_x = save_dispatched_x
        self.dispatch_rebuilder = None
        self._w8a8_training = w8a8_training
        self._w8a8_forward_bytes = forward_bytes if w8a8_training else 0
        self._w8a8_backward_plan = None
        self.max_recv_tokens = max_recv_tokens
        self._plan_key = None
        # A captured plan can outlive its cache entry when another plan
        # retains their shared scratch. Pin each distinct instance.
        self._graph_plans = {}
        self._ll_panels = None
        self._ll_graph_panels = {}
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        error = None
        self._symmetric_weight_layers = symmetric_weight_layers
        self._symmetric_weight_arena = None
        self._symmetric_weight_range = None
        self._symmetric_weight_slot_epochs = [0] * symmetric_weight_layers
        self._symmetric_weight_slot_ready = [None] * symmetric_weight_layers
        try:
            self.allocate_inputs()
            if not bf16 and not urma_capable and hasattr(ext, "max_workspace_bytes"):
                ws_bytes = int(
                    ext.max_workspace_bytes(
                        hidden,
                        intermediate_hidden,
                        num_topk,
                        num_experts // size,
                        size,
                        num_max_tokens_per_rank,
                        mma_type in ("fp8xfp4", "fp4xfp4"),
                        num_shared_experts,
                        ranks_per_node,
                        route_weight_before_quant,
                        variable_token_counts,
                        False,
                        0,
                        **({"is_a4w4": True} if mma_type == "fp4xfp4" else {}),
                        **({"native_ll": True} if use_ll else {}),
                    )
                )
                if ws_bytes < capacity:
                    capacity = ws_bytes
            if symmetric_weight_layers:
                # W1 has twice the elements of W2, with two orientations and 1/32 scale overhead.
                self._symmetric_weight_layer_bytes = 6 * home * hidden * intermediate_hidden * 33 // 32
                physical_device = _physical_device_id(self._device.index, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
                self._symmetric_weight_arena = require_native("MegaMoE")._SymmetricWeightArena(
                    symmetric_weight_layers * self._symmetric_weight_layer_bytes, physical_device
                )
        except Exception as failure:
            error = str(failure)
        # 输入分配失败先通知所有 rank，再进入 SHMEM，避免其他 rank 已在建链等待。
        collective_check(group, "input allocation", error)
        runtime_kwargs = dict(bf16=bf16, debug_collectives=debug_collectives)
        if session_backend != "mte":
            runtime_kwargs["backend"] = session_backend
        route_log = None
        if auto_qps:
            from ._dispatch_qp_routes import DispatchQpRouteLog

            route_log = DispatchQpRouteLog()
        udma_qps = ext.training_udma_qps() if udma_stages else 0
        if w8a8_training and flexbal and not flexbal_owner_push and udma_stages & 1:
            # ACLSHMEM_MAX_QP_NUM in the pinned Ascend 950 SDK is 56.
            # Preserve every original token QP and use spare IDs for forward weights.
            udma_qps = max(udma_qps, min(2 * udma_qps, 56))
        if self._ll_view:
            # The owner will partition the symmetric window after collective sizing.
            return
        self._runtime = _MegaRuntime(
            group,
            capacity,
            timeout,
            **runtime_kwargs,
            bf16_training=bf16_training,
            w8a8_training=w8a8_training,
            udma_qps=udma_qps,
            weight_arena=self._symmetric_weight_arena,
        )
        if self._symmetric_weight_arena is not None:
            arena = self._symmetric_weight_arena
            self._symmetric_weight_range = arena.local_address(0, 1), arena.symmetric_address(0, 1), arena.size
        if route_log is not None:
            self._backward_dispatch_qp_weights = route_log.weights(self._runtime.rank, size, ranks_per_node, auto_qps)
        if use_ll:
            try:
                self._bind_window()
            except BaseException:
                self._clear_layer_resources()
                raise
        if flexbal:
            address = require_native("MegaMoE").megamoe_workspace_address(self._runtime.native)
            try:
                self._balance = ext.BalancePlan(address, capacity, balance_offset, self._runtime.rank, size,
                                                self.x, hidden, intermediate_hidden, home, home)
                if placement_cost is not None:
                    self._balance.enable_rank_planner(cost_ns=placement_cost)
                elif flexbal_planner in ("device_v4", "owner_cost") or flexbal_locality_quota:
                    self._balance.enable_rank_planner(
                        planner_mode={"device_v4": 1, "owner_cost": 2}.get(flexbal_planner, 0),
                        locality_quota=flexbal_locality_quota,
                        has_shared=num_shared_experts > 0,
                    )
                    self._v4_last_opts = (
                        {"device_v4": 1, "owner_cost": 2}.get(flexbal_planner, 0),
                        flexbal_locality_quota,
                        True,
                        num_shared_experts > 0,
                    )
                else:
                    self._balance.enable_rank_planner()
            except Exception as failure:
                error = str(failure)
            try:
                collective_check(group, "FlexBal window setup", error)
                if w8a8_training:
                    self._prepare_w8a8_backward(self.x)
            except Exception:
                self.destroy()
                raise
        if bf16 or flexbal:
            self._runtime.barrier()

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
        """Publish the LL view only after every rank can use both planes."""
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

        def register():
            nonlocal lane
            comm_name = ""
            if self.group.size() > 8:
                pg = _matching_hccl(dist, self.group)
                if pg is None:
                    raise RuntimeError("Multi-host LL needs an HCCL group with matching rank order and size")
                comm_name = pg._get_backend(torch.device("npu")).get_hccl_comm_name(pg.rank())
            raw = require_native("MegaMoE").megamoe_workspace_address(self._runtime.native)
            lane = _extension()._WaveWindow(
                raw + self._ll_heap_offset, self._mte_symm_bytes, packed, comm_name, self.hidden, self.num_topk
            )
            return lane.target().hex()

        def post():
            # StoreGroup accepts JSON control data only. No peer SHMEM read
            # or device barrier is needed to exchange EIDs and listen ports.
            if isinstance(self.group, StoreGroup):
                records = self.group.all_gather(target, "LL endpoints")
            else:
                records = [None] * self.group.size()
                dist.all_gather_object(records, target, group=self.group)
            lane.post(bytes.fromhex("".join(records)), other)

        def finish():
            lane.finish()
            data, scale = (self.x_fp4, self.x_fp4_sf) if packed else (self.x, self.x_sf)
            x, sf = lane.input(data, False), lane.input(scale, True)
            return x, sf, (x.data_ptr(), sf.data_ptr()), lane.channels

        try:
            try:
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

    def _symmetric_weight_addresses(self, planes):
        if self._symmetric_weight_range is None:
            return ()
        local, symmetric, size = self._symmetric_weight_range
        offsets = tuple(plane.data_ptr() - local for plane in planes)
        registered = tuple(0 <= offset <= size - plane.nbytes for offset, plane in zip(offsets, planes))
        if all(registered):
            return tuple(symmetric + offset for offset in offsets)
        if any(registered):
            raise ValueError("All four MXFP8 planes must belong to the same registered weight arena")
        return ()

    def _wait_symmetric_slot_free(self, slot: int, stream) -> None:
        ready = getattr(self, "_symmetric_weight_slot_ready", ())
        if 0 <= slot < len(ready) and ready[slot] is not None:
            consumer_stream, done_event = ready[slot]
            if stream != consumer_stream:
                stream.wait_event(done_event)

    def _record_symmetric_slot_ready(self, slot: int, stream, event=None) -> None:
        ready = getattr(self, "_symmetric_weight_slot_ready", ())
        if 0 <= slot < len(ready):
            ready[slot] = (stream, event if event is not None else stream.record_event())

    def _mark_symmetric_slot_used(self, slot: int, stream) -> None:
        self._record_symmetric_slot_ready(slot, stream)

    def _slot_allocator(self, slot: int):
        arena = self._symmetric_weight_arena
        keepalive = arena.keepalive()
        offset = slot * self._symmetric_weight_layer_bytes
        end = offset + self._symmetric_weight_layer_bytes
        view = _extension()._symmetric_weight_view

        def allocate(weight, shape, dtype):
            nonlocal offset
            size = math.prod(shape)
            if offset + size > end:
                raise ValueError("Prepared weight planes exceed the registered layer slot")
            tensor = view(weight, arena.local_address(offset, size), shape, dtype, keepalive)
            offset += size
            return tensor

        return allocate

    def _stage_symmetric_weights(
        self,
        prepared,
        *,
        slot: int = 0,
        need_forward: bool,
        need_dgrad: bool,
        caller_stream=None,
    ):
        """D2D-copy already-quantized MXFP8 weight directions into a registered slot."""
        import torch
        from ._w8a8 import PreparedW8A8Weight, _RegisteredW8A8Weight

        if self._symmetric_weight_arena is None or type(slot) is not int or not 0 <= slot < self._symmetric_weight_layers:
            raise ValueError("Select a registered symmetric weight layer slot")
        if (
            not isinstance(prepared, (tuple, list))
            or len(prepared) != 2
            or not all(isinstance(w, PreparedW8A8Weight) for w in prepared)
        ):
            raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
        if not need_forward and not need_dgrad:
            raise ValueError("Symmetric weight staging requires forward or dgrad operands")

        home = self.num_experts // self._runtime.world_size
        h, f = self.hidden, self.intermediate_hidden
        if need_forward and prepared[0].forward_row_major != prepared[1].forward_row_major:
            raise ValueError("Both forward pairs must use the same layout")
        expected_fwd = (
            ((home, h, 2 * f), (home, h // 64, 2 * f, 2)),
            ((home, f, h), (home, f // 64, h, 2)),
        ) if prepared[0].forward_row_major else (
            ((home, 2 * f, h), (home, 2 * f, h // 64, 2)),
            ((home, h, f), (home, h, f // 64, 2)),
        )
        expected_bwd = (
            ((home, h, 2 * f), (home, h, f // 32, 2)),
            ((home, f, h), (home, f, h // 64, 2)),
        )

        def check_pair(pair, shapes, name):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Prepared routed {name} weights must contain (data, scale)")
            for tensor, shape, dtype in zip(pair, shapes, (torch.float8_e4m3fn, torch.float8_e8m0fnu)):
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.device != self._device
                    or tensor.dtype != dtype
                    or tuple(tensor.shape) != shape
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(
                        f"Prepared routed {name} weights must be contiguous on {self._device} with shape {shape}"
                    )

        for weight, fwd_shapes, bwd_shapes in zip(prepared, expected_fwd, expected_bwd):
            if need_forward:
                check_pair(weight.forward_pair, fwd_shapes, "forward")
            if need_dgrad:
                check_pair(weight.dgrad_pair, bwd_shapes, "dgrad")

        stream = caller_stream if caller_stream is not None else npu_api().current_stream(self._device)
        for weight in prepared:
            if weight.ready is not None and stream != weight.stream:
                stream.wait_event(weight.ready)
        self._wait_symmetric_slot_free(slot, stream)
        epoch = self._bump_symmetric_slot_epoch(slot)
        allocate = self._slot_allocator(slot)

        sources, destinations = [], []

        def reserve_pair(pair):
            with torch.no_grad():
                copied = []
                for src in pair:
                    dst = allocate(src, tuple(src.shape), src.dtype)
                    sources.append(src)
                    destinations.append(dst)
                    src.record_stream(stream)
                    copied.append(dst)
                return tuple(copied)

        staged_specs = [
            (
                reserve_pair(weight.forward_pair) if need_forward else None,
                reserve_pair(weight.dgrad_pair) if need_dgrad else None,
            )
            for weight in prepared
        ]
        stage = getattr(_extension(), "_stage_mx_replica", None)
        with npu_api().stream(stream):
            if stage is not None:
                stage(sources, destinations)
            else:
                # Compatibility with older wheels.
                with torch.no_grad():
                    for src, dst in zip(sources, destinations):
                        dst.view(torch.uint8).copy_(src.view(torch.uint8))
        ready_evt = stream.record_event()
        self._record_symmetric_slot_ready(slot, stream, ready_evt)
        staged = tuple(
            _RegisteredW8A8Weight(
                fwd_pair, bwd_pair, stream, ready_evt, forward_row_major=need_forward and weight.forward_row_major,
                sym_slot=slot, sym_epoch=epoch,
            )
            for weight, (fwd_pair, bwd_pair) in zip(prepared, staged_specs)
        )
        bundled = getattr(prepared, "shared", None)
        if bundled is not None:
            from ._w8a8_flexbal import _PreparedWeightsWithShared

            return _PreparedWeightsWithShared(staged, bundled)
        return staged

    def _bump_symmetric_slot_epoch(self, slot: int) -> int:
        self._symmetric_weight_slot_epochs[slot] += 1
        return self._symmetric_weight_slot_epochs[slot]

    def _check_symmetric_slot_epoch(self, slot: int, epoch: int, stage: str) -> None:
        epochs = getattr(self, "_symmetric_weight_slot_epochs", None)
        if epochs is not None and 0 <= slot < len(epochs) and epochs[slot] != epoch:
            raise ValueError(
                f"Symmetric weight slot {slot} was overwritten before {stage}; "
                "pass backward_weights_provider to reuse one slot across layers, or increase symmetric_weight_layers"
            )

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
        experts=None,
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
        if self._w8a8_training:
            return self._prepare_w8a8_training(bs, experts)
        if capturing is None:
            capturing = self._stream_is_capturing()
        if call_backend is None:
            from .backend import select_call_backend

            call_backend = select_call_backend(self, bs)
        if call_backend == "urma":
            import os

            raw_urma_clos = os.environ.get("DEEPEP_MEGAMOE_URMA_CLOS", "").strip()
            if raw_urma_clos not in ("", "0", "1") or (raw_urma_clos == "1") != getattr(self, "_urma_clos", False):
                raise ValueError("DEEPEP_MEGAMOE_URMA_CLOS changed after SymmBuffer initialization")
        protocol = None
        if not collective:
            prepared = self._prepared_protocol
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
            workspace_hint = self._fallback_workspace if fallback else self._shared_workspace
            if fallback and workspace_hint is None:
                workspace_hint = self._shared_workspace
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
                        self.num_max_tokens_per_rank,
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
                symm_addr = base_address + self._mte_symm_bytes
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
            if protocol is not None:
                extra_kwargs["protocol_bs"] = protocol[0]
                extra_kwargs["all_equal"] = protocol[1]
            # The context embeds peer addresses. The fallback window has
            # a different base even though both plans share the MTE runtime.
            if call_backend == "mte" and not fallback and self._mte_context is not None:
                extra_kwargs["context_hint"] = self._mte_context
            effective_shared = 0 if force_s0_mte else self.num_shared_experts
            address = require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            ext = _extension()
            plan = ext.Plan(
                self.x[:bs],
                self.intermediate_hidden,
                self.num_topk,
                self.num_experts // self.group.size(),
                self.group.size(),
                plan_max_tokens,
                self.mma_type in ("fp8xfp4", "fp4xfp4"),
                effective_shared,
                self.num_max_tokens_per_rank,
                self.mma_type == "fp8xfp4",
                self.num_shared_experts,
                self.ranks_per_node,
                ext.ffts_config(),
                address,
                runtime.native.capacity,
                -1,
                self.route_weight_before_quant and not legacy,
                self.variable_token_counts and not legacy,
                workspace_hint,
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
        if previous is not None:
            previous.disable_compute_replay()
        self._plan, self._plan_bs, self._plan_key = plan, bs, plan_key
        if capturing:
            self._graph_plans[id(self._plan)] = self._plan

    def _prepare_gather(self, error, bs: int, reuse_ll: bool) -> tuple[int, bool, bool]:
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
        equal = min(sizes) == maximum
        return maximum, equal, all(value[2] for value in peers)

    def _negotiate_protocol(self, error, bs, reuse_ll=False):
        maximum, equal, keep_ll = self._prepare_gather(error, bs, reuse_ll)
        bound = maximum
        if not equal:
            # A power-of-two receive bound preserves the LL (64) and
            # Wave (256) cutoffs. The actual token rows are untouched.
            bound = min(self.num_max_tokens_per_rank, 1 << (maximum - 1).bit_length())
        return _PreparedProtocol(bs, bound, equal, maximum), keep_ll

    def _commit_prepared(self, candidate, prepared, keep_ll=False):
        if candidate is not None:
            if self._plan is not None:
                self._plan.disable_compute_replay()
            self._plan, self._plan_bs, self._plan_key = candidate
        self._prepared_protocol = prepared
        if not keep_ll:
            self._agreed_ll = None

    def _prepare_w8a8_training(self, bs, experts=None):
        shared_experts = self.num_shared_experts
        if self.shared_forward is not None:
            shared_experts = 0
        if self._flexbal_dev:
            if bs != self.num_max_tokens_per_rank:
                raise ValueError("flexbal_dev requires a full configured batch")
            # prepare() and the actual launch must agree on all physical slots.
            experts = 2 * (self.num_experts // self.group.size())
        experts = experts if self.flexbal and experts is not None else self.num_experts // self.group.size()
        key = (bs, self.max_recv_tokens, shared_experts)
        if self.flexbal:
            key += (experts,)
        if self._plan_key == key:
            return
        # 只保留当前 BS 的计划，不让不同 BS 的最坏容量 workspace 累积占满 HBM。
        self._plan = self._plan_bs = self._plan_key = None
        runtime = self._runtime
        address = require_native("MegaMoE").megamoe_workspace_address(runtime.native)
        ext = _extension()
        self._plan = ext.Plan(
            self.x[:bs],
            self.intermediate_hidden,
            self.num_topk,
            experts,
            self.group.size(),
            self.num_max_tokens_per_rank,
            self.mma_type == "fp8xfp4",
            shared_experts,
            self.ranks_per_node,
            ext.ffts_config(),
            address,
            self._w8a8_forward_bytes,
            w8a8_training=True,
            max_recv_tokens=self.max_recv_tokens or 0,
        )
        self._plan_bs = bs
        self._plan_key = key

    def _prepare_w8a8_backward(self, value):
        if self._w8a8_backward_plan is None:
            runtime = self._runtime
            address = require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            ext = _extension()
            plan = None
            error = None
            try:
                topology = {}
                if self._backward_dispatch_qp_weights:
                    topology["dispatch_qp_weights"] = self._backward_dispatch_qp_weights
                plan = ext.W8A8BackwardPlan(
                    address + self._w8a8_forward_bytes,
                    runtime.native.capacity - self._w8a8_forward_bytes,
                    self.num_max_tokens_per_rank,
                    self.hidden,
                    self.intermediate_hidden,
                    self.num_topk,
                    self.num_experts // runtime.world_size,
                    runtime.world_size,
                    value,
                    ext.ffts_config(),
                    self.ranks_per_node,
                    **topology,
                )
            except (TypeError, ValueError, RuntimeError) as failure:
                error = str(failure)
            collective_check(self.group, "W8A8 backward plan", error)
            self._w8a8_backward_plan = plan
        return self._w8a8_backward_plan

    def prepare(self, bs: int, *, reuse_ll: bool = False) -> SymmBuffer:
        """Collectively prepare/reuse one BS before timing; all ranks must call together."""
        error = None
        with self._lock:
            try:
                self._runtime.ensure_alive()
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
                if type(reuse_ll) is not bool:
                    raise TypeError("reuse_ll must be bool")
            except Exception as failure:
                error = str(failure)
            signature = (self.mma_type, bs) if self._ll_view else bs
            prepared = None
            keep_ll = False
            if self.variable_token_counts and not self._ll_view and self.mma_type in ("fp8xfp4", "fp4xfp4"):
                # One collective reports failures and agrees the protocol bound.
                prepared, keep_ll = self._negotiate_protocol(error, bs, reuse_ll)
            else:
                collective_check(self.group, "prepare", error, signature)
                if self._ll_view and self.variable_token_counts:
                    prepared = _PreparedProtocol(bs, bs, True, bs)
            candidate = None
            try:
                runtime = self._runtime
                if self.mma_type == "bf16xbf16" or self._w8a8_training:
                    runtime.use_caller_stream()
                    self._prepare(bs)
                else:
                    runtime.stream.wait_stream(npu_api().current_stream(runtime.device))
                    with npu_api().stream(runtime.stream):
                        candidate = self._prepare(bs, collective=True, prepared=prepared)
            except Exception as failure:
                error = str(failure)
            stage = "prepare complete" if self.variable_token_counts else f"prepare BS={bs}"
            collective_check(self.group, stage, error)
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
            _check_build_mode(bf16_training=False, w8a8_training=False)
            self._plan.enable_compute_replay()

    def disable_compute_replay(self):
        """Restore complete forwards and require a new one before re-enabling replay."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a prepared quantized plan")
            _check_build_mode(bf16_training=False, w8a8_training=False)
            self._plan.disable_compute_replay()

    @property
    def workspace_bytes(self) -> int:
        """Prepared local scratch only; excludes symmetric heap, inputs and weights."""
        return self._plan.workspace_bytes if self._plan is not None else 0

    @property
    def symmetric_buffer_bytes(self) -> int:
        return self._mte_symm_bytes if self._ll_view else self._runtime.native.capacity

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
        return bool(_extension().timer_enabled and self.mma_type in ("fp8xfp4", "fp4xfp4"))

    def allocate_timer(self, *, bs: int | None = None) -> Tensor:
        """Fresh zeroed device trace; pass only to a separate diagnostic invocation."""
        import torch

        self._runtime.ensure_alive()
        if not self.timer_enabled:
            raise RuntimeError("W4A8 timer requires DEEPEP_MEGAMOE_TIMER=ON")
        ext = _extension()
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
                else select_call_backend(self, target_bs)
            )
            return ext.allocate_timer(self.x, backend=backend)
        return torch.zeros(ext.timer_numel, dtype=torch.int64, device=self._device)

    def validate_inputs(self, bs: int, *, x: Tensor | None = None) -> None:
        """Collective, synchronizing routing scan. Run after filling inputs, outside timing."""
        if self._w8a8_training:
            from ._w8a8 import validate_inputs

            error = None
            try:
                self._runtime.ensure_alive()
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
                value = self.x[:bs] if x is None else x
                ids, p = self.topk_idx[:bs], self.topk_weights[:bs]
                validate_inputs(self, bs, value, ids, p)
                check_routing(ids.cpu().tolist(), p.detach().cpu().tolist(), self.num_experts, self.num_topk)
            except (ValueError, RuntimeError, TypeError) as failure:
                error = str(failure)
            collective_check(self.group, "input preflight", error, bs)
            return
        if self.mma_type == "bf16xbf16":
            error = None
            try:
                from ._bf16 import validate_buffer_inputs

                self._runtime.ensure_alive()
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
                if x is not None:
                    raise ValueError("Assign the original BF16 input to sym_buffer.x")
                validate_buffer_inputs(self, bs)
                check_routing(
                    self.topk_idx[:bs].cpu().tolist(),
                    self.topk_weights[:bs].cpu().tolist(),
                    self.num_experts,
                    self.num_topk,
                    allow_invalid=True,
                )
            except Exception as failure:
                error = str(failure)
            collective_check(self.group, "input preflight", error, bs)
            return
        error = None
        try:
            import torch

            self._runtime.ensure_alive()
            integer("BS", bs, 1, self.num_max_tokens_per_rank)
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
            check_routing(
                self.topk_idx[:bs].cpu().tolist(),
                self.topk_weights[:bs].cpu().tolist(),
                self.num_experts,
                self.num_topk,
                allow_invalid=self.variable_token_counts,
            )
        except Exception as failure:
            error = str(failure)
        collective_check(
            self.group, "input preflight", error, (None if self.variable_token_counts else bs, x is not None)
        )

    def _check_ready(self):
        self._runtime.ensure_alive()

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
        self._plan = self._plan_bs = self._plan_key = None
        if hasattr(self, "_plans_by_key"):
            self._plans_by_key.clear()
        self._urma_anchor = None
        if hasattr(self, "_retained_plan_keys"):
            self._retained_plan_keys.clear()
        if hasattr(self, "_graph_plans"):
            self._graph_plans.clear()
        self._unbind_window()
        if not self._ll_view:
            self._runtime.close()
        self._shared_workspace = None
        self._fallback_workspace = None
        self._mte_context = None
        self._ll_panels = None
        self._ll_graph_panels = {}
        self.x = self.x_sf = self.x_fp4 = self.x_fp4_sf = self.topk_idx = self.topk_weights = None
        if getattr(self, "flexbal", False):
            if self._balance is not None:
                self._balance.close()
                self._balance = self.last_plan = None
            self._mx_replica_ready = None
            self._replica_execution_arena = (None, {})
            self._symmetric_weight_range = self._symmetric_weight_arena = None
            self._symmetric_weight_slot_epochs = []
            self._symmetric_weight_slot_ready = []
            self._runtime._weight_arena = None
            self._mx_shared_weight_planes.clear()
        self._w8a8_backward_plan = None

    def __del__(self):
        warn_unclosed(self)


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
    source = weight.reshape((experts, columns // 256, 2, 128, half_k))
    blocks = []
    for begin in range(0, half_k, 256):
        width = min(256, half_k - begin)
        tile = source[..., begin : begin + width].reshape((experts, columns // 256, 2, 128, width // 16, 16))
        blocks.append(tile.permute(0, 1, 2, 4, 3, 5).contiguous().reshape((experts, columns // 256, 256 * width)))
    physical = torch.cat(blocks, dim=2)
    return physical.reshape((experts, half_k // 16, columns, 16)).permute(0, 2, 1, 3).contiguous().reshape(weight.shape)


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
    if layout not in ("auto", "tiled", "legacy") or type(keep_planar) is not bool:
        raise ValueError("layout must be auto, tiled, legacy or a4w4_nd and keep_planar must be bool")
    integer("legacy_batch_size", legacy_batch_size, 1, 65536)
    raw_weights = (_pair(l1_weights, "l1_weights")[0], _pair(l2_weights, "l2_weights")[0])
    fp8_legacy = False
    if not shared and all(w.ndim == 3 and w.dtype == torch.float8_e4m3fn for w in raw_weights):
        # This helper also accepts projection pairs prepared independently.
        # Only select the alternate K axis when the full routed shapes identify it.
        w1, w2 = raw_weights
        e, h, n = w1.shape
        fp8_legacy = n % 2 == 0 and tuple(w2.shape) == (e, n // 2, h)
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
        if fp8_legacy:
            experts, k, n = weight.shape
        else:
            experts, n, width = weight.shape
            k = width * (2 if weight.dtype == torch.uint8 else 1)
        expected = (experts, n, k // 64, 2)
        if k % 64:
            raise ValueError(f"{name}: K must be divisible by 64")
        if scale.dtype == torch.int32 and tuple(scale.shape) == (experts, n, k // 128) and k % 128 == 0:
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
                    if is_gmm1 and keep_planar and fused:
                        planar_weight = _cast_fp4_nz(_tilepack_fp4_for_nz_cast(weight) if tiled else weight)
                        planar_scale = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                        _check_fp4_weight_format(planar_weight, name)
                        alternate = (planar_weight, planar_scale)
                    if is_gmm1 and fused:
                        weight = _interleave_gate_up_128(weight)
                        scale = _interleave_gate_up_128(scale.view(torch.uint8)).view(torch.float8_e8m0fnu)
                    if tiled:
                        scale = _pack_weight_scale_blocks(scale)
                        weight = _cast_fp4_nz(_tilepack_fp4_for_nz_cast(weight))
                    else:
                        weight = _cast_fp4_nz(weight)
                        if not is_gmm1 or not fused:
                            scale = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                    _check_fp4_weight_format(weight, name)
                    transformed.append(
                        _RoutedWeightPair(
                            (weight, scale),
                            alternate,
                            tiled=tiled,
                            fused=fused if is_gmm1 else None,
                            allow_legacy_fallback=tiled and layout == "auto",
                        )
                    )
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
):
    """Explicit-input convenience API; prefer fp8_fp4_mega_moe for DeepGEMM-style use.

    x: BF16 [B,H], or (FP8 E4M3 [B,H], E8M0 [B,H/32]).
    FP8 is copied into the original communication record, never dequantized/requantized.
    Routed work uses the prefill scheduler; W4 shared strategy switches at B=256.
    With an FP8xFP8 training buffer, x and the original weights are BF16.
    The weight gradient options follow fp8_fp4_mega_moe.
    """
    if activation not in ("swiglu", "swiglu_soft_clamp"):
        raise NotImplementedError("Only SwiGLU and swiglu_soft_clamp are supported")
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
        weight_grad_dtype=weight_grad_dtype,
        weight_grad_out=weight_grad_out,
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
    weight_grad_dtype=None,
    weight_grad_out=None,
):
    import torch

    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    soft_clamp = soft_clamp or getattr(sym_buffer, "activation", None) == "swiglu_soft_clamp"
    if sym_buffer._w8a8_training:
        if sym_buffer.flexbal:
            from ._w8a8_flexbal import run
        else:
            from ._w8a8 import run

        if timer is not None:
            raise ValueError("Use TimerCapture for W8A8 training")
        if out is None:
            out = torch.empty_like(x)
        return run(
            out,
            x,
            topk_idx,
            topk_weights,
            l1_weights,
            l2_weights,
            sym_buffer,
            cumulative_stats,
            activation_clamp,
            shared_l1_weights,
            shared_l2_weights,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out,
        )
    if weight_grad_dtype is not None or weight_grad_out is not None:
        raise ValueError("weight_grad_dtype and weight_grad_out require W8A8 training mode")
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
    if native_a4:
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
    data, scales = _pair(x, "x") if isinstance(x, tuple) else (x, None)
    w1, s1 = _pair(l1_weights, "l1_weights")
    w2, s2 = _pair(l2_weights, "l2_weights")
    shared = (None, None, None, None)
    if (shared_l1_weights is None) != (shared_l2_weights is None):
        raise ValueError("Supply both shared weight pairs, or neither")
    if shared_l1_weights is not None and sym_buffer.mma_type == "fp8xfp8":
        if data.dtype != torch.bfloat16 or scales is not None:
            raise ValueError("Pass original BF16 x for the BF16 shared expert")
        if not isinstance(shared_l1_weights, torch.Tensor) or not isinstance(shared_l2_weights, torch.Tensor):
            raise TypeError("W8A8 shared weights are BF16 tensors")
        shared = (shared_l1_weights, shared_l2_weights, None, None)
    elif shared_l1_weights is not None:
        sw1, ss1 = _pair(shared_l1_weights, "shared_l1_weights")
        sw2, ss2 = _pair(shared_l2_weights, "shared_l2_weights")
        shared = (sw1, sw2, ss1, ss2)
    b = sym_buffer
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
    elif shared_l1_weights is not None:
        shared_probe_dtype = _unpack_shared(shared_l1_weights, "shared_l1_weights")[0].dtype

    replay_active = bool(b._plan is not None and getattr(b._plan, "compute_replay_enabled", False))
    call_backend = select_call_backend(b, data.shape[0], shared_dtype=shared_probe_dtype, compute_replay=replay_active)
    if soft_clamp or rms_weight is not None:
        if replay_active or not b._mte_capable or data.shape[0] > b._mte_max_tokens:
            raise ValueError("The requested epilogue requires a complete Wave forward")
        call_backend = "mte"
    urma = call_backend == "urma"
    fused = urma or data.shape[0] <= _extension().small_batch_max_tokens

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
        if w1.dtype == torch.uint8 and not native_a4:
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

    expected_experts = 1 if routed_table is not None else b.num_experts // b.group.size()
    expected = (expected_experts, b.intermediate_hidden * 2)
    if tuple(w1.shape[:2]) != expected or tuple(topk_idx.shape) != (data.shape[0], b.num_topk):
        raise ValueError("Weight/routing shapes do not match the buffer configuration")
    if (shared[0].shape[0] if shared[0] is not None else 0) != b.num_shared_experts:
        raise ValueError("Shared expert count does not match the buffer configuration")

    expected_dtype = torch.uint8 if b.mma_type in ("fp8xfp4", "fp4xfp4") else torch.float8_e4m3fn
    if w1.dtype != expected_dtype:
        raise TypeError("Weight dtype differs from buffer mma_type")
    if b.mma_type == "fp8xfp8":
        _routed_weight_layout(w1, w2, (expected[0], b.hidden, b.intermediate_hidden))
    elif tuple(w1.shape[:2]) != expected:
        raise ValueError("Weight/routing shapes do not match the buffer configuration")
    prepared_inputs = ()
    tiled = False
    if w1.dtype == torch.uint8:
        tiled = isinstance(l1_weights, _RoutedWeightPair) and l1_weights.tiled
        if tiled != (isinstance(l2_weights, _RoutedWeightPair) and l2_weights.tiled):
            raise ValueError("Prepare both routed FP4 projections with the same layout")
        fused = data.shape[0] <= _extension().small_batch_max_tokens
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
    if any(t is not None and t.requires_grad for t in (data, scales, topk_weights, w1, s1, w2, s2, out, *shared)):
        raise NotImplementedError("MegaMoE Beta is inference-only")
    if out is not None and any(
        out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        for tensor in (data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer, *shared, *prepared_inputs)
        if tensor is not None
    ):
        raise ValueError("out must not overlap any input or timer storage")
    if topk_idx.dtype != torch.int32:
        raise TypeError("topk_idx must be int32; convert explicitly before timing")
    if w1.dtype == torch.uint8 and not native_a4:
        _check_fp4_weight_format(w1, "l1_weights")
        _check_fp4_weight_format(w2, "l2_weights")
    if shared[0] is not None and b.mma_type == "fp8xfp4":
        sw1, sw2 = shared[:2]
        if sw1.dtype != sw2.dtype:
            raise TypeError("Shared L1 and L2 weights must use the same dtype")
        if native_a4:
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
        if any(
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
            legacy = not urma and b.mma_type == "fp8xfp4" and (not tiled or shared_probe_dtype == torch.uint8)
            if ll:
                view = (b.x_fp4, b.x_fp4_sf) if native_a4 else (data, scales)
                # Continuous WeightHandles expose the same tensors as direct pairs.
                # LL packs every expert, so a TensorList's first entry is insufficient.
                compatible = (
                    (native_a4 or tiled)
                    and routed_table is None
                    and shared_table is None
                    and not replay_active
                    and not soft_clamp
                    and rms_weight is None
                    and shared_probe_dtype in (None, torch.float8_e4m3fn)
                    and view[1] is not None
                    and (view[0].data_ptr(), view[1].data_ptr()) == b._wire_pair
                )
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
                        not optimized or (shared[0] is not None and not force_s0_mte and shared[0].dtype == torch.uint8)
                    )
                ):
                    w1, s1 = l1_weights.select_legacy(fused, runtime.stream, capturing=capturing)
                    w2, s2 = l2_weights.select_legacy(True, runtime.stream, capturing=capturing)
                    legacy_storage = {t.untyped_storage().data_ptr() for t in (w1, s1, w2, s2)}
                    if out is not None and out.untyped_storage().data_ptr() in legacy_storage:
                        raise ValueError("out must not overlap any input or timer storage")
                    if cumulative_stats is not None and cumulative_stats.untyped_storage().data_ptr() in legacy_storage:
                        raise ValueError("Cumulative stats must not alias inputs, output or timer")
                    tiled = False
                elif (
                    tiled
                    and routed_owner is not None
                    and (
                        not optimized or (shared[0] is not None and not force_s0_mte and shared[0].dtype == torch.uint8)
                    )
                ):
                    (w1, s1), (w2, s2), routed_table = routed_owner.select_for_call("fused" if fused else "planar")
                    tiled = False
                use_optimized = optimized and (native_a4 or tiled or w1.dtype == torch.float8_e4m3fn)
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

                    shared_mx = (*_shared_operand(shared[0]), *_shared_operand(shared[1]))
                native_args = (False, activation_clamp, shared_mx, b._udma_stages)
            result = b._plan.forward(
                data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer, *shared, out, *native_args
            )
            if cumulative_stats is not None:
                cumulative_stats.add_(result[1])
                cumulative_stats.record_stream(runtime.stream)
        if capturing:
            if ll:
                # Graph replay reads the converted tensors by address, even
                # after eager weights are replaced or explicitly invalidated.
                b._ll_graph_panels[id(panels)] = panels
            # Recording a complete forward does not execute its dispatch.
            b._plan.disable_compute_replay()
        caller.wait_stream(runtime.stream)
        for tensor in result:
            tensor.record_stream(caller)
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


def prepare_w8a8_weights(
    l1_weights: Tensor,
    l2_weights: Tensor,
    *,
    weight_quant: str = "2d",
    phase: Literal["both", "forward", "backward", "backward_recompute"] = "both",
    sym_buffer: SymmBuffer | None = None, symmetric_layer: int | None = None,
    shared_weights: tuple[Tensor, Tensor] | None = None,
) -> tuple[PreparedW8A8Weight, PreparedW8A8Weight]:
    """Build the requested MXFP8 orientations from local FP32 or BF16 weights.

    "2d" uses one E8M0 scale per 32x32 block and transposes the same FP8
    values for backward. "1d" quantizes each orientation separately along K.
    The default "both" prepares forward and dgrad pairs for reuse. With
    backward_weights_provider, use "forward" for prepared_weights and
    "backward" in the provider for the same parameter version. Use
    "backward_recompute" when recomputing Gate/Up to include forward W1
    alongside both dgrad pairs. Omitted pairs are None.
    Storage contains quantized values and scales only. The positional weight
    tensors in fp8_fp4_mega_moe carry gradients back to the model parameters.
    Accepts both canonical and Megatron weights. The resulting pairs always
    use GEMM order. Reuse them until the source weight version changes.

    W8A8 FlexBal requires sym_buffer and symmetric_layer together to prepare into a registered
    layer slot. All EP ranks must select the same slot. Leave its contents
    intact until every backward that uses this snapshot has finished, or use
    phase="forward"/"backward" with backward_weights_provider to safely reuse a
    single slot (symmetric_weight_layers=1) across layers.

    Pass shared_weights=(sw1, sw2) to include an explicit native 2D MXFP8
    shared expert snapshot for fused FlexBal. Shared BF16 masters may use
    [1,2F,H]/[1,H,F] or [1,H,2F]/[1,F,H]. Keep this result with the routed
    snapshot and build it again after updating the shared parameters.
    """
    from ._w8a8 import _RegisteredW8A8Weight, prepare_weights

    if phase not in ("both", "forward", "backward", "backward_recompute"):
        raise ValueError("phase must be 'both', 'forward', 'backward' or 'backward_recompute'")
    if getattr(sym_buffer, "_flexbal_dev", False) and (
        weight_quant != "2d" or shared_weights is None or phase != "both"
    ):
        raise ValueError("flexbal_dev requires registered 2D MXFP8 weights including shared_weights and phase='both'")

    def finish(routed):
        if shared_weights is None:
            return routed
        from ._w8a8_flexbal import prepare_shared_weights
        return prepare_shared_weights(routed, shared_weights, l1_weights.device, phase=phase)

    if sym_buffer is None and symmetric_layer is None:
        return finish(prepare_weights(l1_weights, l2_weights, weight_quant, phase=phase))
    if (not isinstance(sym_buffer, SymmBuffer) or type(symmetric_layer) is not int
            or not 0 <= symmetric_layer < sym_buffer._symmetric_weight_layers):
        raise ValueError("Select a registered symmetric weight layer slot")
    with sym_buffer._lock:
        sym_buffer._runtime.ensure_alive()
        if l1_weights.device != sym_buffer.x.device or l2_weights.device != sym_buffer.x.device:
            raise ValueError("Symmetric weights must be on the buffer's device")
        home = sym_buffer.num_experts // sym_buffer._runtime.world_size
        _routed_weight_layout(l1_weights, l2_weights, (home, sym_buffer.hidden, sym_buffer.intermediate_hidden))
        stream = npu_api().current_stream(sym_buffer._device)
        sym_buffer._wait_symmetric_slot_free(symmetric_layer, stream)
        epoch = sym_buffer._bump_symmetric_slot_epoch(symmetric_layer)
        routed = prepare_weights(
            l1_weights, l2_weights, weight_quant,
            allocate=sym_buffer._slot_allocator(symmetric_layer), phase=phase,
        )
        sym_buffer._record_symmetric_slot_ready(symmetric_layer, stream, routed[-1].ready)
        routed = tuple(
            _RegisteredW8A8Weight(*w, sym_slot=symmetric_layer, sym_epoch=epoch) for w in routed
        )
        return finish(routed)


def register_w8a8_weights(
    prepared_weights: tuple[PreparedW8A8Weight, PreparedW8A8Weight],
    *,
    sym_buffer: SymmBuffer,
    symmetric_layer: int = 0,
) -> tuple[PreparedW8A8Weight, PreparedW8A8Weight]:
    """D2D-stage framework-quantized MXFP8 weights into a registered FlexBal slot without re-quantizing.

    Intended for frameworks that already quantize weights into ordinary NPU memory and want
    to overlap staging into slot 0/1 with Attention or MoE compute on an async stream.
    For raw routed [E,K,N] data and [E,K/64,N,2] scales, set forward_row_major=True
    on both PreparedW8A8Weight objects. All ranks must use the same layout.
    Dgrad pairs remain K-last. Recompute reads W1 in its original forward layout.
    """
    from ._w8a8 import PreparedW8A8Weight, _ordered_pairs

    if (
        not isinstance(sym_buffer, SymmBuffer)
        or type(symmetric_layer) is not int
        or not 0 <= symmetric_layer < sym_buffer._symmetric_weight_layers
    ):
        raise ValueError("Select a registered symmetric weight layer slot")
    if (
        not isinstance(prepared_weights, (tuple, list))
        or len(prepared_weights) != 2
        or not all(isinstance(w, PreparedW8A8Weight) for w in prepared_weights)
    ):
        raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
    if all(w.forward_pair is not None for w in prepared_weights) or all(w.dgrad_pair is not None for w in prepared_weights):
        prepared_weights = _ordered_pairs(prepared_weights)
    need_forward = all(w.forward_pair is not None for w in prepared_weights)
    need_dgrad = all(w.dgrad_pair is not None for w in prepared_weights)
    if not need_forward and not need_dgrad:
        raise ValueError("register_w8a8_weights requires at least one complete forward or dgrad pair")
    with sym_buffer._lock:
        sym_buffer._runtime.ensure_alive()
        stream = npu_api().current_stream(sym_buffer._device)
        return sym_buffer._stage_symmetric_weights(
            prepared_weights,
            slot=symmetric_layer,
            need_forward=need_forward,
            need_dgrad=need_dgrad,
            caller_stream=stream,
        )


def prepare_shared_w8a8_weights(
    l1: PreparedW8A8Weight, l2: PreparedW8A8Weight
) -> PreparedSharedW8A8Weights:
    """Pack framework-quantized shared weights once per weight version.

    Pass the routed format with one expert. W1 [1,2F,H]/[1,H,2F] and
    W2 [1,H,F]/[1,F,H] can both be given in the reverse order. Each direction has
    contiguous E4M3 values and E8M0 scales of shape [1,N,K/64,2]. Scales
    may come from 32x32 weight tiles or independent K-axis groups in
    each orientation. The helper waits on producer events and rearranges
    W1 dgrad for the shared kernel. Pass the result as prepared_shared_weights.
    With backward_weights_provider, forward can omit both dgrad pairs.
    The backward pack can omit both forward pairs unless Gate/Up must be
    recomputed, in which case include the forward W1 pair as well.
    """
    from ._w8a8 import prepare_shared_weights

    return prepare_shared_weights(l1, l2)


def fp8_fp4_mega_moe(
    y: Tensor,
    l1_weights: WeightPair | Tensor,
    l2_weights: WeightPair | Tensor,
    sym_buffer: SymmBuffer,
    shared_l1_weights: WeightPair | Tensor | None = None,
    shared_l2_weights: WeightPair | Tensor | None = None,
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
    prepared_weights: tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None = None,
    prepared_shared_weights: PreparedSharedW8A8Weights | None = None,
    backward_weights_provider: BackwardWeightsProvider | None = None,
    weight_grad_dtype: dtype | None = None,
    weight_grad_out: tuple[Tensor, ...] | None = None,
) -> None:
    """Write BF16 y in place, return None; accumulate stats if supplied.

    Positional parameters follow DeepGEMM. Ascend-only keyword extensions:
    x is optional BF16 [BS,H] (quantized internally, NOT BF16 GEMM);
    timer is a fresh buffer.allocate_timer() for a separate diagnostic call.
    The plan selects weighting before quantization or after GMM2.
    Inference applies route weights after GMM2.
    With mma_type="fp8xfp8" and need_grad=True, pass BF16 x and routed
    weights. Unprepared BF16 weights use 32x32 block quantization before
    kernel launch. Pass prepared_weights to reuse prequantized routed weights
    and bind BF16 or FP32 master weights. In fused MXFP8 shared mode,
    prepared_shared_weights supplies the shared operands and leaves the
    BF16 or FP32 shared weight slots available for autograd. Frameworks
    can use same-shaped placeholders for prepared weights and consume
    FP32 gradients directly via weight_grad_out.
    To release prepared operands after forward, pass a per-call zero-argument
    backward_weights_provider. At backward it returns (routed, shared) for
    the same weight version, with None for each unprepared group. Supply
    dgrad operands and, for Gate/Up recomputation, the forward W1 pair.
    The provider must not capture the forward tensors. Without a provider
    autograd saves the prepared operands needed by backward.
    Native dW defaults to FP32. Select BF16 with weight_grad_dtype or supply
    BF16 output buffers and omit weight_grad_dtype.
    weight_grad_out optionally supplies (dW1, dW2) or (dW1, dW2, dSW1, dSW2).
    The backward overwrites these buffers and omits their autograd gradient
    returns. The caller must order subsequent reads and reuse across streams.
    Use these buffers to consume a gradient at a different dtype than its
    autograd weight. Training applies route weights before GMM2.
    W8A8 routed weights use either [E,2F,H]/[E,H,F] or [E,H,2F]/[E,F,H].
    Prepared W8A8 training accepts K-last pairs in either order. Each scale
    follows its data. With prepared_shared_weights, the shared master slots
    support both layouts as well. Each dW follows its own master slot.
    Inference scales stay in [E,N,ceil(K/64),2] order for both layouts.
    """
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
    if x is not None and (x.dtype != torch.bfloat16 or tuple(x.shape) != (bs, sym_buffer.hidden)):
        raise ValueError("x override must be BF16 [BS,H]; omit x for buffered FP8 input")
    if sym_buffer._w8a8_training:
        if sym_buffer.flexbal:
            from ._w8a8_flexbal import run
        else:
            from ._w8a8 import run

        if timer is not None:
            raise ValueError("Use TimerCapture for W8A8 training")
        ids, p = sym_buffer.topk_idx, sym_buffer.topk_weights
        # Identity slices add a full-buffer clear and copy in SliceBackward
        # for both dX and dP. Short batches still need the zero-padded gradient.
        if x is None:
            x = sym_buffer.x
            if x.shape[0] != bs:
                x = x[:bs]
        run(
            y,
            x,
            ids if ids.shape[0] == bs else ids[:bs],
            p if p.shape[0] == bs else p[:bs],
            l1_weights,
            l2_weights,
            sym_buffer,
            cumulative_local_expert_recv_stats,
            activation_clamp,
            shared_l1_weights,
            shared_l2_weights,
            prepared_weights,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out,
            prepared_shared=prepared_shared_weights,
            backward_weights_provider=backward_weights_provider,
            **({"return_counts": False} if sym_buffer.flexbal else {}),
        )
        return
    if backward_weights_provider is not None:
        raise ValueError("backward_weights_provider requires W8A8 training mode")
    if weight_grad_dtype is not None or weight_grad_out is not None:
        raise ValueError("weight_grad_dtype and weight_grad_out require W8A8 training mode")
    if prepared_weights is not None:
        raise ValueError("prepared_weights requires W8A8 training mode")
    if prepared_shared_weights is not None:
        raise ValueError("prepared_shared_weights requires W8A8 training mode")
    if activation_clamp is not None:
        raise NotImplementedError("Quantized inference uses unclipped SwiGLU")
    _run(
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
    )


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
    weight_grad_dtype: dtype | None = None,
    weight_grad_out: tuple[Tensor, ...] | None = None,
) -> None:
    """Write BF16 y in place. Native dW defaults to FP32.

    Optional sym_buffer.shared_forward(x, sw1, sw2, save, limit) returns a
    callable yielding (shared_y, pre_clamp_gate_up). A framework forward may
    use native shared backward or a separate sym_buffer.shared_backward.
    With autograd, weight_grad_out may supply the routed dW pair and the
    optional fused shared dW pair. PyTorch .grad keeps the parameter dtype.
    """
    from ._bf16 import run

    run(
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
    )
