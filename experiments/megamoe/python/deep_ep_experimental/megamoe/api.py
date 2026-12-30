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
import weakref
from typing import TYPE_CHECKING, NamedTuple

from ascend_deepep._runtime import Runtime, integer, warn_unclosed
from ascend_deepep._native import npu_api, require_native
from ascend_deepep._store import StoreGroup
from .validation import check_routing, collective_check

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
    if getattr(extension, "api_protocol", None) != 22:
        raise RuntimeError("MegaMoE Python/native versions differ; rebuild and reinstall the complete Beta wheel")
    if getattr(extension, "jit_enabled", False):
        import os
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


def _same_group_members(left, right):
    """Prove that a base and child use the same ordered EP membership."""
    if left is right:
        return True
    if isinstance(left, StoreGroup) or isinstance(right, StoreGroup):
        return False
    try:
        import torch.distributed as dist

        getter = getattr(dist, "get_process_group_ranks", None)
        if getter is None:
            return False
        return tuple(getter(left)) == tuple(getter(right))
    except (AttributeError, RuntimeError, TypeError):
        return False


class _MegaRuntime(Runtime):
    _megamoe = True

    def __init__(self, group, capacity, timeout=120, *, bf16=False, backend="mte", debug_collectives=False, **kwargs):
        self._megamoe = not bf16
        self._megamoe_train = bf16
        self._megamoe_backend = backend
        super().__init__(group, capacity, timeout, debug_collectives=debug_collectives, **kwargs)

    def use_bf16_caller_stream(self):
        # The buffer lock orders submissions on the host. Order the shared SHMEM window
        # on the device as well when successive BF16 calls use different streams.
        caller = npu_api().current_stream(self.device)
        if caller != self.stream:
            caller.wait_stream(self.stream)
            self.stream = caller
        return caller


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


def _share_workspace(views, workspace):
    """One serial stream per owner. A retained plan can pin its allocation."""
    peers = weakref.WeakSet(views)
    for view in views:
        view._workspace_peers = peers
        view._shared_workspace = workspace


def _protocol_for(view, bs, maximum, equal, mean):
    bound = maximum
    if not equal:
        # A power-of-two receive bound preserves the LL (64) and
        # Wave (256) cutoffs. The actual token rows are untouched.
        bound = min(view.num_max_tokens_per_rank, 1 << (maximum - 1).bit_length())
        if view._wave_rows:
            # Rounding must not introduce an extra window pass for a ragged batch.
            parts = (maximum + view._wave_rows - 1) // view._wave_rows
            bound = min(bound, parts * view._wave_rows)
    return _PreparedProtocol(bs, bound, equal, maximum, mean)


def _partition_windows(views, budget):
    """Keep each view's launch counters, count packets and rail headers private.

    When the original windows do not fit, use the existing two-bank W4
    protocol. Halve the physical rows as for single-model Wave plans.
    This is a sizing query only: a failed child attach must not change its base.
    """
    original = tuple((v._mte_symm_bytes, v._wave_rows) for v in views)
    if sum(n for n, _ in original) <= budget:
        return original

    def window(v, parts):
        size = (v._mte_symm_bytes, v._wave_rows)
        if v.uses_ll or v.mma_type not in ("fp8xfp4", "fp4xfp4") or v.hidden % 256:
            return size
        rows = (v.num_max_tokens_per_rank + parts - 1) // parts
        if rows * v.num_topk * v.hidden * 4 > 1 << 30:
            return size
        world = v.group.size()
        try:
            length = _extension().buffer_size(
                world,
                v.num_experts // world,
                rows,
                v.num_topk,
                v.hidden,
                True,
                is_a4w4=v.mma_type == "fp4xfp4",
                route_weight_before_quant=v.route_weight_before_quant,
                double_combine=True,
            )
        except RuntimeError as error:
            if not str(error).startswith(_WINDOW_OVERFLOW):
                raise
            return size
        return (length, rows) if length < size[0] else size

    # Preserve even chunks and the pipelined return path for power-of-two
    # batches. Each step also handles the odd final row for other capacities.
    limit = max(v.num_max_tokens_per_rank for v in views)
    parts = 1
    while parts < limit:
        parts *= 2
        sizes = tuple(window(v, parts) for v in views)
        if sum(n for n, _ in sizes) <= budget:
            return sizes
    raise ValueError("Independent communication windows exceed the available MTE window (1 GiB maximum)")


_WINDOW_OVERFLOW = (
    "Wave window exceeds symmetric heap capacity",
    "MegaMoE legacy SHMEM needs ",
    "MegaMoE optimized SHMEM needs ",
)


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
    compact_prefill=True selects two-bank segmented W4 MTE above 1024
    rows. False preserves the previous policy. None keeps the original
    full-window-first policy on 28 cores and automatically compacts eligible
    large MTE windows on 32 cores, without overriding LL or URMA.
    Atlas A3 accepts int8xint4, int8xint8 or bf16xbf16 for inference over SHMEM MTE
    (including base= runtime and serial workspace sharing). All ranks must use the
    same batch size and precision. LL and replay are unavailable.
    Shared experts never use route weights.
    Differentiable BF16 forwards retain independent states for their backwards.
    """

    _ll_view = False
    _dual_view = False
    _ll_draft = False
    _workspace_peers = None
    _attached = False
    _destroyed = False
    _pinned_fallback = False
    _ll_registration_failed = False
    _ll_heap_offset = 0
    _ll_results_offset = 0
    _ll_bank_stride = 0
    _wave_rows = 0
    _child_window = None

    def _ll_span(self):
        # Addressable from this view, including intervening private prefixes.
        if self._ll_bank_stride:
            return self._ll_results_offset + 2 * self._ll_bank_stride
        return self._mte_symm_bytes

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
        draft: dict | None = None,
    ):
        """Share one MTE session across .a4w4/.a8w4 (S0/S1) and .a8w8 (S0).

        Pass draft as a dict to add a second model. Override hidden, num_experts,
        num_topk, intermediate_hidden, num_shared_experts or modes there. Omitted
        fields inherit the main model's settings. Both use the same token capacity.
        owner.main.a8w4 (also owner.a8w4) and owner.draft.a8w4 share transient
        scratch on one serial stream, with separate inputs and plans. LL views
        also share one result pair sized for the largest H * top-k. View
        symmetric_buffer_bytes counts private storage; the owner includes
        the result pair once. owner.prepare(bs) prepares both models.
        Use owner.main.prepare(bs) and owner.draft.prepare(bs) for different sizes.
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
            draft=draft,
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
        ranks_per_node: int = 0,
        timeout: int = 120,
        need_grad: bool = False,
        gmm1_save_type: str = "bf16",
        max_recv_tokens: int | None = None,
        debug_collectives: bool = False,
        save_dispatched_x: bool = True,
        route_weight_before_quant: bool | None = None,
        variable_token_counts: bool | None = None,
        base: SymmBuffer | None = None,
        compact_prefill: bool | None = None,
    ):
        import torch
        import torch.distributed as dist

        if not isinstance(group, (StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or an initialized ProcessGroup explicitly")
        size = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        if mma_type in ("int8xint4", "int8xint8") or getattr(_extension(), "a3_enabled", False):
            from .a3 import init_a3_symm_buffer

            init_a3_symm_buffer(
                self,
                group,
                size,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                num_shared_experts,
                mma_type,
                activation,
                ranks_per_node=ranks_per_node,
                timeout=timeout,
                need_grad=need_grad,
                max_recv_tokens=max_recv_tokens,
                debug_collectives=debug_collectives,
                route_weight_before_quant=route_weight_before_quant,
                variable_token_counts=variable_token_counts,
                base=base,
                compact_prefill=compact_prefill,
            )
            return
        is_bf16 = mma_type == "bf16xbf16"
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
        # Only the most recent successful collective defines a live protocol.
        # Cached plans for older local sizes must never select the wire format.
        self._prepared_protocol = None
        try:
            integer("num_experts", num_experts, 1, 2048 if is_bf16 else 16384)
            integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 1, 16384 if is_bf16 else 65536)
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
                get_backend_override,
                ll_eligible,
                mte_config_supported,
                select_session_backend,
                urma_config_supported,
            )

            if compact_prefill is not None and type(compact_prefill) is not bool:
                raise TypeError("compact_prefill must be bool or None")
            if compact_prefill is True and (
                mma_type not in ("fp8xfp4", "fp4xfp4")
                or hidden % 256
                or num_max_tokens_per_rank <= 1024
                or get_backend_override() == "urma"
            ):
                raise ValueError("compact_prefill requires aligned W4 MTE with capacity above 1024")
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
                self._use_28_core = _extension()._is_28_core()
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
                if self._ll_view or activation == "swiglu_soft_clamp" or compact_prefill is True:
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
            if type(route_weight_before_quant) is not bool or type(variable_token_counts) is not bool:
                raise TypeError("route_weight_before_quant and variable_token_counts must be bool")
            if variable_token_counts and mma_type not in ("fp8xfp4", "fp4xfp4"):
                raise ValueError("Variable token counts require A8W4 or A4W4")
            if route_weight_before_quant and mma_type not in ("fp8xfp4", "fp4xfp4"):
                raise ValueError("Pre-quantization route weighting requires W4")
            max_local_experts = 32 if is_bf16 else 128
            if num_experts % size or num_experts // size > max_local_experts:
                raise ValueError(f"Experts must divide EP, with at most {max_local_experts} local experts")
            if (
                type(need_grad) is not bool
                or type(debug_collectives) is not bool
                or type(save_dispatched_x) is not bool
            ):
                raise TypeError("need_grad, debug_collectives and save_dispatched_x must be bool")
            if gmm1_save_type not in {"bf16", "none", "mxfp8"}:
                raise ValueError("gmm1_save_type must be bf16, none or mxfp8")
            if is_bf16:
                if max_recv_tokens is None and not need_grad:
                    max_recv_tokens = _extension()._inference_max_recv_tokens(
                        num_max_tokens_per_rank, size, num_topk, num_experts // size
                    )
                integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif not save_dispatched_x or need_grad or max_recv_tokens is not None or gmm1_save_type != "bf16":
                raise ValueError("Training and receive-capacity settings require bf16xbf16")
            if ranks_per_node and size % ranks_per_node:
                raise ValueError("ranks_per_node must divide EP (contiguous node-major ranks)")
            if base is not None:
                if self._ll_view:
                    raise ValueError("base cannot be combined with mixed_ll views")
                if not isinstance(base, SymmBuffer) or base._ll_view or not base._owns_runtime:
                    raise TypeError("base must be a primary MegaMoE SymmBuffer")
                base._check_ready()
                if base._attached:
                    raise ValueError("A base SymmBuffer already has an attached buffer")
                if base._device != torch.device(f"npu:{npu_api().current_device()}"):
                    raise ValueError("base must be on the current device")
                if getattr(base._plan, "compute_replay_enabled", False):
                    raise ValueError("Disable compute replay before attaching another buffer")
                base_size = base.group.size() if isinstance(base.group, StoreGroup) else dist.get_world_size(base.group)
                base_rank = base.group.rank() if isinstance(base.group, StoreGroup) else dist.get_rank(base.group)
                cur_rank = group.rank() if isinstance(group, StoreGroup) else dist.get_rank(group)
                if base_size != size or base_rank != cur_rank:
                    raise ValueError("base SymmBuffer must match this EP group rank and world size")
                if not _same_group_members(base.group, group):
                    raise ValueError("base SymmBuffer must use the same ordered EP group members")
                # BF16 and quantized buffers initialize different runtimes. A8W4 and A4W4 can share one.
                base_is_bf16 = base.mma_type == "bf16xbf16"
                if base_is_bf16 != is_bf16:
                    raise ValueError("base SymmBuffer precision family must match (quantized vs bf16)")
                if use_ll and not base.uses_ll:
                    raise ValueError("LL SymmBuffer with base= requires a base SymmBuffer with LL enabled")
                if use_ll and base._pinned_fallback:
                    raise ValueError("An LL child cannot overwrite a captured or retained fallback window")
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
            gmm1_save_type,
            max_recv_tokens,
            debug_collectives,
            save_dispatched_x,
            route_weight_before_quant,
            variable_token_counts,
            self._allow_legacy,
            self._use_28_core,
            compact_prefill,
            session_backend,
            use_ll,
            urma_clos,
        )
        if self._ll_view:
            config += ("mixed_ll",)
        if base is not None:
            config += ("base", getattr(base, "_session_backend", None), getattr(base, "_use_ll", None))
        collective_check(group, "configuration", error, config)
        ext = _extension()
        mte_symm_bytes = 0
        urma_symm_bytes = 0
        mte_max_tokens = num_max_tokens_per_rank
        prefix_ws = 0
        if is_bf16:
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
        else:
            if not getattr(ext, "quantized_enabled", True):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            # A4W4 always needs Wave. Only preweighted routes carry K floats per token.
            a4_size = {}
            if mma_type == "fp4xfp4":
                a4_size = dict(is_a4w4=True, route_weight_before_quant=route_weight_before_quant)
            mte_rows = num_max_tokens_per_rank
            prefer_compact = False
            if mte_capable:
                req_opt = mma_type == "fp4xfp4" or route_weight_before_quant or variable_token_counts
                # Fix the physical window once at construction. All ranks must
                # use the same offsets, even when preparing different local BS.
                eligible = mma_type in ("fp8xfp4", "fp4xfp4") and not use_ll and not urma_capable and hidden % 256 == 0
                # Keep the legacy and routed-only replay paths when the caller
                # did not explicitly request optimized weights. Mixed sessions
                # have their own partition budget and must not be resized here.
                single = not self._ll_view and num_max_tokens_per_rank > 1024
                primary = base is None or bool(base._wave_rows)
                prefer_compact = (
                    eligible
                    and single
                    and (
                        compact_prefill is True
                        or (
                            compact_prefill is None
                            # On 28 cores try the full window and prefix reuse before segmenting.
                            and not self._use_28_core
                            and primary
                            and num_max_tokens_per_rank >= 4096
                            and (mma_type == "fp4xfp4" or (num_shared_experts and not self._allow_legacy))
                        )
                    )
                )
                can_slice = eligible and (
                    self._use_28_core or self._dual_view or (single and compact_prefill is not False)
                )
                if prefer_compact:
                    # Keep two physical BF16 return banks within 1 GiB even
                    # for high fan-out shapes. buffer_size also checks metadata.
                    bank_limit = (1 << 30) // (4 * hidden * num_topk)
                    # A8 benefits from fewer passes; keep the smaller A4
                    # window for the compact row pipeline.
                    mte_rows = min(
                        4096 if mma_type == "fp8xfp4" else 2048, (num_max_tokens_per_rank + 1) // 2, bank_limit
                    )
                    self._wave_rows = mte_rows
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
                            if not can_slice or mte_rows <= 1 or not str(error).startswith(_WINDOW_OVERFLOW):
                                raise
                            # Reduce an oversized window until both banks fit.
                            # Never retry invalid shapes or other runtime errors.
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
            if self._wave_rows and not prefer_compact and num_shared_experts == 1 and hasattr(ext, "_prefix_capacity"):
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
                ll_spare = min(mte_symm_bytes, max(0, (1 << 30) - mte_symm_bytes))
                extra_bytes = max(fallback_bytes, ll_spare)
                capacity = mte_symm_bytes + urma_symm_bytes + extra_bytes
            else:
                capacity = mte_symm_bytes + urma_symm_bytes + fallback_bytes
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
        self._workspace_size = 0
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
        self._ll_prepacked = None
        self.activation = activation
        self._registered = None
        self._mte_symm_bytes = mte_symm_bytes
        self._prefix_capable = bool(prefix_ws)
        self._urma_symm_bytes = urma_symm_bytes
        self.group, self.num_experts = group, num_experts
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts, self.mma_type = num_shared_experts, mma_type
        self.route_weight_before_quant = route_weight_before_quant
        self.variable_token_counts = variable_token_counts
        self.ranks_per_node = ranks_per_node
        self.save_dispatched_x = save_dispatched_x
        self.dispatch_rebuilder = None
        self.need_grad, self.gmm1_save_type = need_grad, gmm1_save_type
        self.max_recv_tokens = max_recv_tokens
        self._plan_key = None
        # A captured plan can outlive its cache entry when another plan
        # retains their shared scratch. Pin each distinct instance.
        self._graph_plans = {}
        self._ll_panels = None
        self._ll_graph_panels = {}
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        error = None
        partition = None
        try:
            base_bound = 0
            if base is not None:
                base_cap = int(base._runtime.native.capacity)
                if is_bf16:
                    if capacity > base_cap:
                        raise ValueError(f"base SymmBuffer capacity {base_cap} < required {capacity}")
                elif use_ll:
                    # All ranks must drain prior Wave writes before registering
                    # a child over the parent's optional fallback interval.
                    if base._fallback_bytes:
                        npu_api().current_stream(base._runtime.device).synchronize()
                        base._runtime.stream.synchronize()
                    if base._ll_heap_end + mte_symm_bytes > base_cap:
                        raise ValueError(
                            f"base SymmBuffer has insufficient LL headroom: "
                            f"{base._ll_heap_end} + {mte_symm_bytes} > {base_cap}"
                        )
                else:
                    if mte_capable:
                        # Never move live peer addresses. A reattachment may
                        # reuse only a previously reserved, identical layout.
                        if base._child_window is not None:
                            previous, partition = base._child_window
                            if previous != config:
                                raise ValueError("A different draft MTE layout needs a new owner")
                        else:
                            if mte_symm_bytes > base._mte_symm_bytes:
                                raise ValueError("Draft MTE window exceeds the base MTE window")
                            if base._plan or base._plans_by_key or base._graph_plans or base._mte_context is not None:
                                raise ValueError("Attach an ordinary MTE child before preparing the base")
                            partition = _partition_windows((base, self), base._mte_symm_bytes)
                        if not base._urma_capable:
                            base_bound = base._workspace_bound(rows=partition[0][1])
                        self._set_window(partition[1])
                        self._ll_heap_offset = base._ll_heap_offset + partition[0][0]
                        prefix_ws = 0
                    if urma_capable and urma_symm_bytes > base._urma_symm_bytes:
                        raise ValueError(
                            f"base SymmBuffer URMA window {base._urma_symm_bytes} < required {urma_symm_bytes}"
                        )
            self.allocate_inputs()
            if not is_bf16 and not urma_capable and hasattr(ext, "max_workspace_bytes"):
                ws_bytes = max(self._workspace_bound(), prefix_ws)
                # MixedLL sizes all views before allocating the owner's high-water mark.
                self._workspace_size = ws_bytes
                ws_bytes = max(ws_bytes, base_bound)
                if ws_bytes > 0 and not self._ll_view:
                    base_ws = None if base is None else base._shared_workspace
                    if base_ws is not None and base_ws.numel() >= ws_bytes:
                        self._shared_workspace = base_ws
                    else:
                        self._shared_workspace = torch.empty((ws_bytes,), dtype=torch.uint8, device=self._device)

        except Exception as failure:
            error = str(failure)
        # 输入分配失败先通知所有 rank，再进入 SHMEM，避免其他 rank 已在建链等待。
        layout = partition if partition is not None else (bool(prefix_ws) if self._wave_rows else None)
        collective_check(group, "input allocation", error, layout)
        runtime_kwargs = dict(bf16=is_bf16, debug_collectives=debug_collectives)
        if session_backend != "mte":
            runtime_kwargs["backend"] = session_backend
        if self._ll_view:
            # The owner will partition the symmetric window after collective sizing.
            return
        if base is not None:
            if partition is not None and base._child_window is None:
                base._set_window(partition[0])
                base._workspace_size = base_bound
                base._child_window = (config, partition)
            self._runtime = base._runtime
            self._base_fallback_bytes = base._fallback_bytes
            if use_ll:
                offset = base._ll_heap_end
                self._ll_heap_offset = offset
                overlaps_fallback = offset < base._mte_symm_bytes + base._fallback_bytes
                try:
                    self._ll_draft = True
                    self._bind_window(bound=(base,))
                except BaseException:
                    # Some ranks may already have cleared the parent's fallback
                    # counters. Its cached plans cannot resume with mismatched epochs.
                    if overlaps_fallback:
                        base._ll_registration_failed = True
                    self._clear_layer_resources()
                    raise
                base._ll_heap_end = offset + mte_symm_bytes
                # Disable base fallback if this child LL window overlaps base's fallback range.
                if overlaps_fallback:
                    base._fallback_bytes = 0
                    base._agreed_ll = None
            # Publish only after every rank has finished allocation and registration.
            if not is_bf16:
                shared = self._shared_workspace if self._shared_workspace is not None else base._shared_workspace
                if base._shared_workspace is not None and base._shared_workspace is not shared:
                    base._drop_workspace_plans(base._shared_workspace)
                _share_workspace((base, self), shared)
            base._attached = True
            return
        self._runtime = _MegaRuntime(group, capacity, timeout, **runtime_kwargs)
        if use_ll:
            try:
                self._bind_window()
            except BaseException:
                self._clear_layer_resources()
                raise
        if is_bf16:
            self._runtime.barrier()

    def _needs_ll_agreement(self, prepacked):
        return self._agreed_ll is None or (self._ll_prepacked is not None and self._ll_prepacked != prepacked)

    def _ll_streams(
        self,
        compatible,
        routed,
        shared,
        packed,
        capturing,
        *,
        legacy=False,
        prepared_panels=None,
        prepacked=False,
    ):
        """Select the wire protocol once under the buffer lock, before plan lookup."""
        from .ll_weights import streams

        if not self._needs_ll_agreement(prepacked):
            if not self._agreed_ll:
                return None
            if not compatible:
                raise ValueError("LL inputs or epilogue changed; call prepare collectively before switching")
            return prepared_panels if prepared_panels is not None else streams(self, routed, shared, packed, capturing)
        if capturing:
            raise RuntimeError("Warm up LL selection before graph capture")

        # Conversion can reject a rank's FP4 exponents. Do not let any rank
        # publish LL tickets until all have successfully prepared their weights.
        panels = error = None
        if prepacked and not compatible:
            error = "Pre-converted LL weights require registered LL inputs and no fallback"
        elif prepared_panels is not None:
            panels = prepared_panels
        elif compatible:
            try:
                panels = streams(self, routed, shared, packed, False)
            except Exception as exc:
                if not self._fallback_bytes or not isinstance(exc, ValueError):
                    error = f"{type(exc).__name__}: {exc}"
        elif not self._fallback_bytes:
            error = "LL requires registered inputs, contiguous W4 weights, SwiGLU and no replay or RMSNorm"
        self._agree_ll(panels is not None, error, legacy, prepacked)
        return panels if self._agreed_ll else None

    def _agree_ll(self, ready, error, legacy, prepacked):
        """Exchange validation failures and capabilities in the same first collective."""
        self._agreed_ll = self._ll_prepacked = None
        local = (ready, error, legacy, prepacked) if prepacked else (ready, error, legacy)
        if self._ll_view:
            # Check model and precision in the existing warmup exchange. There
            # is no exchange when alternating already warmed LL views.
            local += (self._ll_heap_offset, self._ll_draft, self.mma_type)
        if isinstance(self.group, StoreGroup):
            choices = self.group.all_gather(local, "LL forward capabilities")
        else:
            import torch.distributed as dist

            choices = [None] * self.group.size()
            dist.all_gather_object(choices, local, group=self.group)
        # Mixed views append their three identity fields after the optional
        # pre-conversion flag. Compare the suffix independently of the flag.
        if self._ll_view and any(value[-3:] != choices[0][-3:] for value in choices):
            raise ValueError("LL warmup: ranks disagree on the mixed model or precision")

        # Pre-converted and ordinary handles must join this same first
        # collective. Reject mixed representations after all ranks join it.
        ordinary_fields = 6 if self._ll_view else 3
        if any((len(value) > ordinary_fields and bool(value[3])) != prepacked for value in choices):
            raise ValueError("LL warmup: ranks disagree on pre-converted weight layout")
        failures = [f"rank={rank}: {value[1]}" for rank, value in enumerate(choices) if value[1]]
        if failures:
            raise ValueError("LL warmup failed: " + "; ".join(failures))
        if any(value[2] != legacy for value in choices):
            raise ValueError("All ranks must agree on the A8W4 legacy layout before LL fallback")
        self._agreed_ll = all(value[0] for value in choices)
        self._ll_prepacked = prepacked

    def invalidate_ll_weights(self):
        """Drop cached LL weight panels after an in-place weight or scale update.

        Inference-mode tensors do not expose a useful version counter. Call this
        method on every rank, in the same order, before the next warmup when any
        routed or shared weight/scale tensor was modified in place.
        """
        with self._lock:
            self._ll_panels = None
            self._agreed_ll = None
            self._ll_prepacked = None
            # Keep _wire_pair: the registered input tensors are unchanged by a
            # weight update, and clearing it would make every later forward
            # incompatible with LL until the window is rebound.

    def _bind_window(self, *, bound=()):
        """Publish the LL view only after every rank agrees on the transport."""
        if not self._use_ll:
            return
        import torch
        import torch.distributed as dist

        packed = self.mma_type == "fp4xfp4"
        signature = (
            self.mma_type,
            self._ll_heap_offset,
            self._mte_symm_bytes,
            self._ll_draft,
            self._ll_results_offset,
            self._ll_bank_stride,
        )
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
                raw + self._ll_heap_offset,
                self._ll_span(),
                packed,
                name,
                self.hidden,
                self.num_topk,
                self._ll_draft,
                *((self._ll_results_offset, self._ll_bank_stride, not bound) if self._ll_bank_stride else ()),
            )
            return lane.target().hex()

        def post():
            # StoreGroup accepts JSON control data only. No peer SHMEM read
            # or device barrier is needed to exchange EIDs and listen ports.
            records = gather(target, "LL endpoints")
            lane.post(bytes.fromhex("".join(records)), [view._registered for view in bound])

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
                # Registration is collective. A rank can have cleared the
                # LL directory before another rank fails, so falling back in
                # place would reuse a partially initialized MTE window.
                # Fail the whole owner and require a fresh runtime instead of
                # risking a rank-local count/epoch mismatch. This path is
                # reached only during LL registration, outside forward.
                raise RuntimeError(
                    "LL registration failed collectively; recreate the SymmBuffer before retrying"
                ) from exc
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

    def _set_window(self, window):
        if self._mte_symm_bytes != window[0]:
            self._mte_symm_bytes, self._wave_rows = window
            self._prefix_capable = False

    def _workspace_bound(self, *, rows=None):
        if rows is None:
            rows = self._wave_rows
        world = self.group.size()
        return int(
            _extension().max_workspace_bytes(
                self.hidden,
                self.intermediate_hidden,
                self.num_topk,
                self.num_experts // world,
                world,
                rows or self.num_max_tokens_per_rank,
                self.mma_type in ("fp8xfp4", "fp4xfp4"),
                self.num_shared_experts,
                self.ranks_per_node,
                self.route_weight_before_quant,
                self.variable_token_counts,
                False,
                0,
                **({"is_a4w4": True} if self.mma_type == "fp4xfp4" else {}),
                **({"native_ll": True} if self.uses_ll else {}),
                **({"banked": True} if rows else {}),
            )
        )

    def allocate_inputs(self):
        """Legacy idempotent helper. Inputs are already allocated by the constructor."""
        if getattr(self, "_is_a3", False):
            from .a3 import allocate_a3_inputs

            return allocate_a3_inputs(self)
        import torch

        if hasattr(self, "_runtime"):
            self._check_ready()
        if self.x is not None:
            return self
        self.x = torch.empty(
            (self.num_max_tokens_per_rank, self.hidden),
            dtype=torch.bfloat16 if self.mma_type == "bf16xbf16" else torch.float8_e4m3fn,
            device=self._device,
        )
        self.x_sf = (
            None
            if self.mma_type == "bf16xbf16"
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
        staged_workspace=None,
    ):
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        if getattr(self, "_is_a3", False):
            from .a3 import prepare_a3_plan

            return prepare_a3_plan(self, bs)
        if self.mma_type == "bf16xbf16":
            from ._bf16 import prepare_plan, validate_buffer_inputs

            validate_buffer_inputs(self, bs)
            return prepare_plan(self, bs, "swiglu", limit, 0.0, save_type)
        if capturing is None:
            capturing = self._stream_is_capturing()
        if not collective:
            prepared = self._prepared_protocol
        if call_backend is None:
            from .backend import select_call_backend

            call_backend = select_call_backend(self, bs, prepared=prepared)
        if call_backend == "urma":
            import os

            raw_urma_clos = os.environ.get("DEEPEP_MEGAMOE_URMA_CLOS", "").strip()
            if raw_urma_clos not in ("", "0", "1") or (raw_urma_clos == "1") != getattr(self, "_urma_clos", False):
                raise ValueError("DEEPEP_MEGAMOE_URMA_CLOS changed after SymmBuffer initialization")
        protocol = None
        if self._ll_view and not self.variable_token_counts and prepared is not None and not prepared.all_equal:
            raise ValueError("This mixed view requires equal BS. Call owner.prepare on all ranks with the same BS")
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
        if capturing and fallback:
            self._pinned_fallback = True
        plan_key = (bs, call_backend, force_s0_mte, fallback, protocol, legacy)
        if staged_workspace is not None and plan_key in self._retained_plan_keys:
            staged_workspace = None
        if staged_workspace is None and self._plan_key == plan_key and self._plan is not None:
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
        plan = self._plans_by_key.get(plan_key) if staged_workspace is None else None
        if plan is None:
            ext = _extension()
            # Size Wave lazily on the first LL fallback. Its receive buffers
            # can exceed even the maximum LL scratch, regardless of local BS.
            shared_ws = self._shared_workspace if staged_workspace is None else staged_workspace
            if self._workspace_peers and shared_ws is None:
                size = max(view._workspace_size for view in self._workspace_peers)
                if size:
                    import torch

                    shared_ws = torch.empty((size,), dtype=torch.uint8, device=self._device)
            workspace_hint = self._fallback_workspace if fallback else shared_ws
            if fallback and workspace_hint is None:
                workspace_hint = shared_ws
            if (
                call_backend == "mte"
                and hasattr(ext, "max_workspace_bytes")
                and (
                    (fallback and self._fallback_workspace is None)
                    or (not fallback and (self._urma_capable or self._workspace_peers))
                )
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
                        **({"native_ll": True} if self.uses_ll and not fallback else {}),
                        **({"banked": True} if self._wave_rows else {}),
                    )
                )
                if needed_shared_ws > 0 and (
                    workspace_hint is None
                    or getattr(workspace_hint, "numel", lambda: getattr(workspace_hint, "data").size)()
                    < needed_shared_ws
                ):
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
                if self._ll_bank_stride:
                    symm_bytes = self._ll_span()
                    extra_kwargs["ll_results_offset"] = self._ll_results_offset
                    extra_kwargs["ll_bank_stride"] = self._ll_bank_stride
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
            # An URMA endpoint must stay alive until collective teardown even
            # if a peer subsequently rejects the candidate. It is not active.
            if call_backend == "urma" and self._urma_anchor is None:
                self._urma_anchor = plan
        if call_backend == "urma" and not capturing and hasattr(plan, "warmup_jit"):
            modes = (shared_mode,) if shared_mode is not None else ((0, 1, 2) if self.num_shared_experts > 0 else (0,))
            for m in modes:
                plan.warmup_jit(m)
        if collective:
            # Publish the workspace, context and cache only after the final
            # collective has accepted the entire preparation.
            return plan, bs, plan_key
        self._publish_plan(plan_key, plan)
        if previous is not None:
            previous.disable_compute_replay()
        self._plan, self._plan_bs, self._plan_key = plan, bs, plan_key
        if capturing:
            self._graph_plans[id(self._plan)] = self._plan

    def _grows_workspace(self, workspace):
        return workspace is not None and (
            self._shared_workspace is None
            or (hasattr(workspace, "numel") and workspace.numel() > self._shared_workspace.numel())
        )

    def _publish_plan(self, plan_key, plan):
        if self._plans_by_key.get(plan_key) is plan:
            self._plans_by_key.move_to_end(plan_key)
            return
        call_backend, fallback = plan_key[1], plan_key[3]
        plan_ws = getattr(plan, "workspace_tensor", None)
        if fallback:
            self._fallback_workspace = plan_ws
        elif (self._urma_capable or self._workspace_peers) and self._grows_workspace(plan_ws):
            peers = tuple(self._workspace_peers or (self,))
            old_workspaces = {
                view._shared_workspace
                for view in peers
                if view._shared_workspace is not None and view._shared_workspace is not plan_ws
            }
            # A larger workspace supersedes ordinary cached plans. Drop
            # those plans before publishing the new shared allocation so
            # they cannot keep an extra HBM allocation alive. Explicitly
            # retained graph plans remain pinned by _drop_workspace_plans.
            for view in peers:
                for old_workspace in old_workspaces:
                    view._drop_workspace_plans(old_workspace)
            for view in peers:
                view._shared_workspace = plan_ws
        if call_backend == "mte" and not fallback and self._mte_context is None and hasattr(plan, "context_tensor"):
            self._mte_context = plan.context_tensor
        self._cache_plan(plan_key, plan)

    def _prepare_gather(self, error, bs: int, reuse_ll: bool, scope=None) -> tuple[int, bool, int, bool]:
        """Report prepare failures and negotiate one protocol bound in one collective.

        prepare() is already collective and off the hot path, so ragged calls can
        pick the protocol from the real token counts instead of the shared
        capacity. Equal calls negotiate back the local BS and keep the fast
        paths; forwards without a prepare() keep the capacity-based fallback.
        """
        # An invalid local BS must still participate in the collective.
        # MixedLL already checked every LL view in scope. The view gathering
        # the counts can itself be a Wave-only model with no LL agreement.
        keep_ll = reuse_ll is True and (self._ll_view or self._agreed_ll is True)
        payload = (error, 0 if error else int(bs), keep_ll)
        if scope is not None:
            payload += (scope,)
        if isinstance(self.group, StoreGroup):
            peers = self.group.all_gather(payload, "check:prepare")
        else:
            import torch.distributed as dist

            peers = [None] * dist.get_world_size(self.group)
            dist.all_gather_object(peers, payload, group=self.group)
        failures = [f"rank={rank}: {value[0]}" for rank, value in enumerate(peers) if value[0]]
        if failures:
            raise ValueError("MegaMoE prepare failed: " + "; ".join(failures))
        if scope is not None and any(len(value) != 4 or value[3] != scope for value in peers):
            raise ValueError("Mixed prepare: ranks disagree on the model")
        sizes = [int(value[1]) for value in peers]
        maximum = max(sizes)
        return maximum, min(sizes) == maximum, sum(sizes) // len(sizes), all(value[2] for value in peers)

    def _negotiate_protocol(self, error, bs, reuse_ll=False, *, scope=None):
        maximum, equal, mean, keep_ll = self._prepare_gather(error, bs, reuse_ll, scope)
        return _protocol_for(self, bs, maximum, equal, mean), keep_ll

    def _commit_prepared(self, candidate, prepared, keep_ll=False):
        if candidate is not None:
            plan, _, key = candidate
            self._publish_plan(key, plan)
            if self._plan is not None:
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
        error = None
        with self._lock:
            if self._stream_is_capturing():
                raise RuntimeError("Call prepare collectively before graph capture")
            try:
                self._check_ready()
                if self._ll_view and self._prepared_protocol is not None and not self._prepared_protocol.all_equal:
                    raise ValueError("Use owner.prepare on all ranks to change a variable-size mixed session")
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
                if getattr(self, "_is_a3", False) and reuse_ll:
                    raise ValueError("Atlas A3 does not support LL")
                if type(reuse_ll) is not bool:
                    raise TypeError("reuse_ll must be bool")
            except Exception as failure:
                error = str(failure)
            signature = (self.mma_type, self._ll_heap_offset, self._ll_draft, bs) if self._ll_view else bs
            prepared = None
            keep_ll = False
            if self.variable_token_counts and not self._ll_view and self.mma_type in ("fp8xfp4", "fp4xfp4"):
                # One collective reports failures and agrees the protocol bound.
                prepared, keep_ll = self._negotiate_protocol(error, bs, reuse_ll)
            else:
                collective_check(self.group, "prepare", error, signature)
                if self._ll_view and self.variable_token_counts:
                    prepared = _PreparedProtocol(bs, bs, True, bs, bs)
            candidate = None
            try:
                runtime = self._runtime
                if getattr(self, "_is_a3", False):
                    self._prepare(bs)
                elif self.mma_type == "bf16xbf16":
                    runtime.use_bf16_caller_stream()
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

    def _drop_workspace_plans(self, workspace, keep=None):
        """Stop handing a pinned or superseded allocation to other plans."""
        if self._shared_workspace is workspace:
            self._shared_workspace = None
        if self._fallback_workspace is workspace:
            self._fallback_workspace = None
        for key, plan in list(self._plans_by_key.items()):
            if plan is not keep and getattr(plan, "workspace_tensor", None) is workspace:
                del self._plans_by_key[key]
        if self._plan is not keep and getattr(self._plan, "workspace_tensor", None) is workspace:
            self._plan = self._plan_bs = self._plan_key = None

    def retain_prepared_plan(self):
        """Keep a prepared quantized plan alive for graph replay on its work stream."""
        with self._lock:
            self._check_ready()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Prepare a quantized MegaMoE plan before retaining it")
            if not getattr(self, "_is_a3", False) and self._plan_key[3]:
                self._pinned_fallback = True
            retained_ws = getattr(self._plan, "workspace_tensor", None)
            if retained_ws is not None:
                for view in self._workspace_peers or (self,):
                    view._drop_workspace_plans(retained_ws, keep=self._plan)
            self._graph_plans[id(self._plan)] = self._plan
            self._retained_plan_keys.add(self._plan_key)

    def enable_compute_replay(self):
        """Replay local expert compute using a priming forward's dispatch data."""
        with self._lock:
            self._check_ready()
            if getattr(self, "_is_a3", False):
                raise NotImplementedError("Atlas A3 does not support replay")
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a quantized plan and a priming forward")
            if self._stream_is_capturing():
                raise RuntimeError("Compute replay cannot be enabled during graph capture")
            if self.uses_ll and not self._plan_key[3]:
                raise RuntimeError("LL requires live dispatch. Use ordinary MTE for local compute replay")
            if self._workspace_peers:
                raise RuntimeError("Compute replay cannot preserve dispatch data across shared model workspaces")
            if self._wave_rows:
                raise RuntimeError("Compute replay requires retaining all dispatched rows")
            self._plan.enable_compute_replay()

    def disable_compute_replay(self):
        """Restore complete forwards and require a new one before re-enabling replay."""
        with self._lock:
            self._check_ready()
            if getattr(self, "_is_a3", False):
                raise NotImplementedError("Atlas A3 does not support replay")
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a prepared quantized plan")
            self._plan.disable_compute_replay()

    @property
    def workspace_bytes(self) -> int:
        """Prepared local scratch only; excludes symmetric heap, inputs and weights."""
        return self._plan.workspace_bytes if self._plan is not None else 0

    @property
    def symmetric_buffer_bytes(self) -> int:
        if self.mma_type == "bf16xbf16":
            return self._runtime.native.capacity
        if self._ll_bank_stride:
            # Only the owner accounts for the shared pair.
            return _extension()._ll_control_bytes
        if self._ll_view or not getattr(self, "_owns_runtime", True):
            return self._mte_symm_bytes
        return self._runtime.native.capacity

    @property
    def last_launched_backend(self) -> str:
        if getattr(self, "_is_a3", False):
            return "shmem_mte" if self._plan is not None else ""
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
        if self.mma_type in ("fp8xfp8", "int8xint8"):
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

        self._check_ready()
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
                else select_call_backend(self, target_bs, prepared=self._prepared_protocol)
            )
            return ext.allocate_timer(self.x, backend=backend)
        return torch.zeros(ext.timer_numel, dtype=torch.int64, device=self._device)

    def validate_inputs(self, bs: int, *, x: Tensor | None = None, x_scales: Tensor | None = None) -> None:
        """Collective, synchronizing routing scan. Run after filling inputs, outside timing."""
        if getattr(self, "_is_a3", False):
            from .a3 import validate_a3_inputs

            return validate_a3_inputs(self, bs, x=x, x_scales=x_scales)
        if x_scales is not None:
            raise ValueError("x_scales is only supported on Atlas A3 quantized SymmBuffer")
        if self.mma_type == "bf16xbf16":
            error = None
            try:
                from ._bf16 import validate_buffer_inputs

                self._check_ready()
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

            self._check_ready()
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
        if self._destroyed:
            raise RuntimeError("SymmBuffer has been destroyed")
        if self._ll_registration_failed:
            raise RuntimeError("LL child registration failed; destroy and recreate the base SymmBuffer")
        self._runtime.ensure_alive()

    def destroy(self):
        with self._lock:
            if self._destroyed:
                return
            if self._attached:
                raise RuntimeError("Destroy the attached buffer before its base")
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
                    if getattr(self, "_is_a3", False):
                        p.close()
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
        if self._workspace_peers is not None:
            self._workspace_peers.discard(self)
            self._workspace_peers = None
        base = getattr(self, "_shared_base", None)
        if base is not None and base._attached:
            base._workspace_peers = None
            if (
                base._plan is not None
                and base.mma_type != "bf16xbf16"
                and hasattr(base._plan, "disable_compute_replay")
            ):
                # A child forward may have overwritten the parent's primed rows.
                base._plan.disable_compute_replay()
            if self._ll_draft:
                base._ll_heap_end = base._mte_symm_bytes
                base._fallback_bytes = self._base_fallback_bytes
            base._attached = False
        self._shared_base = None
        if getattr(self, "_owns_runtime", not self._ll_view):
            self._runtime.close()
        self._shared_workspace = None
        self._fallback_workspace = None
        self._mte_context = None
        self._ll_panels = None
        self._ll_graph_panels = {}
        self.x = self.x_sf = self.x_fp4 = self.x_fp4_sf = self.topk_idx = self.topk_weights = None

        self._destroyed = True

    def __del__(self):
        if not self._destroyed:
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

    def __new__(
        cls,
        pair,
        *,
        packed: bool | None,
        shared: bool,
        is_gmm1: bool,
        original_hidden: int,
        original_intermediate: int,
        original_experts: int,
    ):
        value = super().__new__(cls, pair)
        value.packed = packed
        value.shared = shared
        value.is_gmm1 = is_gmm1
        value.original_hidden = original_hidden
        value.original_intermediate = original_intermediate
        value.original_experts = original_experts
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
    mma_type: str | None = None,
) -> tuple[WeightPair, WeightPair]:
    """Prepare raw ND weights and retain the planar GMM1 layout by default.

    For Atlas A3 specify mma_type and pass contiguous ND weights. Use int8xint4
    for signed INT4 values in int8 tensors, or int8xint8 for signed INT8.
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
    from .a3 import is_a3_weight_input, transform_weights_for_a3_mega_moe

    if mma_type is not None or is_a3_weight_input(l1_weights, l2_weights):
        if layout not in ("auto", "nd"):
            raise ValueError("Atlas A3 MegaMoE requires ND weights")
        return transform_weights_for_a3_mega_moe(
            l1_weights, l2_weights, activation=activation, mma_type=mma_type, shared=shared
        )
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
        original_hidden = int(norm[0][0].shape[-1] * (1 if shared else 2))
        original_intermediate = int(norm[1][0].shape[-1] * (1 if shared else 2))
        original_experts = int(norm[0][0].shape[0])
        u_pair, v_pair = transform_raw_nd_to_ll(norm[0], norm[1], packed=packed, shared=shared)
        tag_packed = None if shared else packed
        return (
            _LLWeightPair(
                u_pair,
                packed=tag_packed,
                shared=shared,
                is_gmm1=True,
                original_hidden=original_hidden,
                original_intermediate=original_intermediate,
                original_experts=original_experts,
            ),
            _LLWeightPair(
                v_pair,
                packed=tag_packed,
                shared=shared,
                is_gmm1=False,
                original_hidden=original_hidden,
                original_intermediate=original_intermediate,
                original_experts=original_experts,
            ),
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
        k = weight.shape[-1] * (2 if weight.dtype == torch.uint8 else 1)
        expected = (*weight.shape[:2], k // 64, 2)
        if k % 64:
            raise ValueError(f"{name}: K must be divisible by 64")
        int16_dtype = getattr(torch, "int16", object())
        int32_dtype = getattr(torch, "int32", object())
        if scale.dtype == int16_dtype and tuple(scale.shape) == (*weight.shape[:2], k // 64):
            scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
        elif scale.dtype == int32_dtype and tuple(scale.shape) == (*weight.shape[:2], k // 128) and k % 128 == 0:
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
):
    """Explicit-input convenience API; prefer fp8_fp4_mega_moe for DeepGEMM-style use.

    x: BF16 [B,H], or (FP8 E4M3 [B,H], E8M0 [B,H/32]).
    FP8 is copied into the original communication record, never dequantized/requantized.
    Routed work uses the prefill scheduler; W4 shared strategy switches at B=256.
    No backward or graph guarantee yet.
    """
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
        activation=activation,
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
    buffered=False,
    recipe=(1, 1, 32),
    activation="swiglu",
    fast_math=True,
    soft_clamp=False,
):
    import torch

    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    if getattr(sym_buffer, "_is_a3", False):
        from .a3 import run_a3_mega_moe

        if sym_buffer._destroyed:
            raise RuntimeError("SymmBuffer has been destroyed")
        is_soft_clamp = soft_clamp or getattr(sym_buffer, "activation", None) == "swiglu_soft_clamp"
        if is_soft_clamp or native_a4 or rms_weight is not None or activation != "swiglu" or fast_math is not True:
            raise NotImplementedError("Atlas A3 supports SwiGLU without soft clamp, A4 inputs or RMSNorm")
        if recipe != (1, 1, 32):
            raise NotImplementedError("Atlas A3 supports default recipe only")

        return run_a3_mega_moe(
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
            cumulative_stats=cumulative_stats,
            activation_clamp=activation_clamp,
        )
    from .backend import select_call_backend
    from .weights import WeightHandle

    b = sym_buffer
    if b._destroyed:
        raise RuntimeError("SymmBuffer has been destroyed")
    ll = getattr(b, "uses_ll", False)
    prepacked_ll = isinstance(l1_weights, _LLWeightPair) or isinstance(l2_weights, _LLWeightPair)
    try:
        # All rank-local argument checks must precede the same LL vote.
        # Keep the vote and the launch outside this try block: never retry either.
        if buffered:
            if native_a4:
                if x is not None or recipe != (1, 1, 32) or activation != "swiglu" or fast_math is not True:
                    raise ValueError("Native A4W4 requires buffered MX inputs and hard-clamped SwiGLU")
            elif recipe != (1, 1, 32) or activation not in ("swiglu", "swiglu_soft_clamp") or fast_math is not True:
                raise NotImplementedError("Beta supports recipe=(1,1,32), SwiGLU and default math only")
            if out.ndim != 2 or out.dtype != torch.bfloat16 or not 0 < out.shape[0] <= b.num_max_tokens_per_rank:
                raise ValueError("y must be BF16 [BS,H] within the buffer capacity")
            bs = out.shape[0]
            if x is None:
                x = b.x[:bs], b.x_sf[:bs]
            elif x.dtype != torch.bfloat16 or tuple(x.shape) != (bs, b.hidden):
                raise ValueError("x override must be BF16 [BS,H]; omit x for buffered FP8 input")
            topk_idx = b.topk_idx[:bs]
            topk_weights = b.topk_weights[:bs]
        elif activation not in ("swiglu", "swiglu_soft_clamp"):
            raise NotImplementedError("Only SwiGLU and swiglu_soft_clamp are supported")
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
            expected_local_experts = b.num_experts // b.group.size()
            if any(
                pair.original_hidden != b.hidden
                or pair.original_intermediate != b.intermediate_hidden
                or pair.original_experts != expected_local_experts
                for pair in (l1_weights, l2_weights)
            ):
                raise ValueError(
                    "Pre-converted LL routed weights retain different hidden, intermediate or local expert dimensions"
                )
            if shared_l1_weights is not None:
                if any(
                    pair.original_hidden != b.hidden
                    or pair.original_intermediate != b.intermediate_hidden
                    or pair.original_experts != b.num_shared_experts
                    for pair in (shared_l1_weights, shared_l2_weights)
                ):
                    raise ValueError(
                        "Pre-converted LL shared weights retain different hidden, intermediate or expert dimensions"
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
        data, scales = _pair(x, "x") if isinstance(x, tuple) else (x, None)
        real_torch = hasattr(torch, "Tensor") and isinstance(getattr(torch, "Tensor", None), type)
        if (
            real_torch
            and scales is not None
            and scales.dtype == torch.int16
            and tuple(scales.shape) == (data.shape[0], b.hidden // 64)
        ):
            scales = (
                scales.contiguous()
                .view(torch.uint8)
                .view(torch.float8_e8m0fnu)
                .reshape((data.shape[0], b.hidden // 32))
            )
        if data.ndim != 2 or not 0 < data.shape[0] <= b.num_max_tokens_per_rank or data.shape[1] != b.hidden:
            raise ValueError("x must be nonempty [BS,H] within the buffer capacity")
        if data.device != b._device:
            raise ValueError("x must be on the buffer's creating device")

        if ll and b._agreed_ll is None and out is not None:
            if (
                out.dtype != torch.bfloat16
                or out.shape != data.shape
                or out.device != b._device
                or not out.is_contiguous()
            ):
                raise ValueError("LL output must be contiguous BF16 [BS,H] on the buffer device")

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
        call_backend = select_call_backend(
            b,
            data.shape[0],
            shared_dtype=shared_probe_dtype,
            compute_replay=replay_active,
            prepared=b._prepared_protocol,
        )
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
        expected_n = b.intermediate_hidden * 2 + (256 if prepacked_ll and b.intermediate_hidden % 256 else 0)
        expected = (expected_experts, expected_n)
        if tuple(w1.shape[:2]) != expected or tuple(topk_idx.shape) != (data.shape[0], b.num_topk):
            raise ValueError("Weight/routing shapes do not match the buffer configuration")
        expected_shared = 1 if shared_table is not None else b.num_shared_experts
        if shared[0] is not None:
            if shared[0].shape[0] != expected_shared:
                raise ValueError("Shared expert count does not match the buffer configuration")
        elif b.num_shared_experts != 0:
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
        if urma:
            if topk_idx.dtype not in (torch.int32, torch.int64):
                raise TypeError("URMA topk_idx must be int32 or int64")
        elif topk_idx.dtype != torch.int32:
            raise TypeError("topk_idx must be int32; convert explicitly before timing")
        if w1.dtype == torch.uint8 and not native_a4 and not prepacked_ll:
            _check_fp4_weight_format(w1, "l1_weights")
            _check_fp4_weight_format(w2, "l2_weights")

        shared_is_nz = False
        shared_is_bf16 = False
        if shared[0] is not None:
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
    except Exception as exc:
        # A rank with invalid arguments joins the same exchange as valid peers.
        # Never retry a collective or a device launch from this handler.
        if ll:
            with b._lock:
                b._check_ready()
                if b._needs_ll_agreement(prepacked_ll) and not b._stream_is_capturing():
                    b._agree_ll(False, f"{type(exc).__name__}: {exc}", False, prepacked_ll)
        raise

    runtime = b._runtime
    with b._lock:
        b._check_ready()
        caller = npu_api().current_stream(runtime.device)
        capturing = b._stream_is_capturing()
        if capturing and ll and b._needs_ll_agreement(prepacked_ll):
            # Reject before the caller stream joins the runtime stream.
            raise RuntimeError("Warm up LL selection before graph capture")
        runtime.stream.wait_stream(caller)
        # 同一 owner 的调用串行进入专属流，禁止不同流覆盖仍在使用的对称空间。
        with npu_api().stream(runtime.stream):
            legacy = (
                not urma
                and not prepacked_ll
                and b.mma_type == "fp8xfp4"
                and (not tiled or shared_probe_dtype == torch.uint8)
            )
            if legacy and b._wave_rows:
                raise ValueError("Segmented A8W4 requires optimized weights and does not accept legacy layouts")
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
                    prepared_panels = ((w1, w2, s1, s2), shared)
                    panels = b._ll_streams(
                        compatible and not urma,
                        (w1, w2, s1, s2),
                        shared,
                        native_a4,
                        capturing,
                        legacy=legacy,
                        prepared_panels=prepared_panels,
                        prepacked=True,
                    )
                    if panels is None:
                        raise ValueError("Pre-converted LL weights require collective LL agreement")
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
            b._plan.disable_compute_replay()
        caller.wait_stream(runtime.stream)
        for tensor in result:
            tensor.record_stream(caller)
        if cumulative_stats is not None and b._wave_rows:
            # The caller already waits for the complete window sequence.
            cumulative_stats.add_(result[1])
            cumulative_stats.record_stream(caller)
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
    _run(
        x,
        None,
        None,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=y,
        timer=timer,
        cumulative_stats=cumulative_local_expert_recv_stats,
        buffered=True,
        recipe=recipe,
        activation=activation,
        fast_math=fast_math,
        activation_clamp=activation_clamp,
        native_a4=True,
        rms_weight=rms_weight,
        rms_eps=rms_eps,
    )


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
) -> None:
    """Write BF16 y in place, return None; accumulate stats if supplied.

    Positional parameters follow DeepGEMM. Ascend-only keyword extensions:
    x is optional BF16 [BS,H] (quantized internally, NOT BF16 GEMM);
    timer is a fresh buffer.allocate_timer() for a separate diagnostic call.
    The plan selects weighting before quantization or after GMM2.
    """
    _run(
        x,
        None,
        None,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=y,
        timer=timer,
        cumulative_stats=cumulative_local_expert_recv_stats,
        buffered=True,
        recipe=recipe,
        activation=activation,
        fast_math=fast_math,
        activation_clamp=activation_clamp,
        soft_clamp=activation == "swiglu_soft_clamp",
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
) -> None:
    """Write BF16 y in place; inputs and save configuration belong to sym_buffer.

    ``activation`` selects the FFN activation family and overloads the meaning
    of ``activation_clamp``:

    - ``"swiglu"`` (default): ``activation_clamp`` is the dsv4 hard clamp
      limit L (``gate = min(gate, L)``, ``up = clamp(up, -L, L)``) or None.
    - ``"situglu"`` (Kimi K3 SiTU-GLU): ``activation_clamp`` is a
      ``(beta_gate, beta_up)`` tuple of softcap limits
      (``softcap(x, b) = b * tanh(x / b)``); ``beta_up`` of None or 0 keeps
      the up branch linear, and ``None`` defaults to ``(4.0, 25.0)``.
      ``gmm1_save_type='mxfp8'`` is not supported with situglu yet.
    """
    if isinstance(sym_buffer, SymmBuffer) and getattr(sym_buffer, "_is_a3", False):
        from .a3 import bf16_a3_mega_moe

        return bf16_a3_mega_moe(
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
        )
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
    )
