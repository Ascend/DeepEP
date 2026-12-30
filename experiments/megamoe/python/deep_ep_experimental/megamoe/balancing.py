# Copyright (c) 2026, Wanhao Zhang

"""Fixed-owner BF16 load balancing on the native MegaMoE execution path.

The first implementation plans on the host from small per-source count tables.
Route rewriting stays on the device. Replica weights are pulled by the forward
AIV1 loop; the native backward can publish and sum replica gradient tiles in place.
No framework parameters, optimizer state, or FSDP hooks are replaced.
"""

from __future__ import annotations

from ctypes import c_float
from contextlib import nullcontext
from threading import RLock
from dataclasses import dataclass
import math
import os

from ascend_deepep._native import require_native
from ascend_deepep._runtime import integer
from ascend_deepep._store import StoreGroup
from . import api
from ._rank_plan import DeviceRankPlan, RANK_PLANNERS
from .balancing_plan import (
    FixedOwnerPlan,
    proportional_rank_plan,
    plan_expert_balance,
    plan_from_quota,
    _source_quota,
    _proportional_source_quota,
)
from .validation import collective_check


_SUPPORTED_EP_SIZES = (2, 4, 8, 16, 32, 64, 128)
_PROPORTIONAL_EP_SIZES = (8, 16, 32, 64, 128)
_PLANNER_MODES = {"default": 0, "device_v4": 1, "owner_cost": 2}


@dataclass(frozen=True)
class _BalancedCall:
    max_recv: int
    limit: float
    save_type: str
    has_replicas: bool
    execution: tuple | None = None
    gradient_return: str = "tile"
    direct_home: bool = False
    online_plan: object = None
    peer_home_weights: object = None
    rank_launch: tuple | None = None
    hy4_replay: bool = False
    weight_grad_out: tuple | None = None
    provider: object = None
    weight_version: int | None = None
    shared_width: int = 0
    recompute_shared: bool = False
    fp32_weight_grad: bool = True


def _receive_capacity(tokens, topk, world, home, replicas, planner):
    """Bound one destination; arbitrary tile plans can leave every route at home."""
    integer("num_max_tokens_per_rank", tokens, 1, (1 << 31) - 1)
    if planner in RANK_PLANNERS:
        return api._default_flexbal_max_recv_tokens(tokens, topk, world, home)
    # A token cannot select a logical expert twice, even when copied.
    return tokens * world * min(topk, home + replicas)


def _weight_shapes(experts, hidden, ffn, megatron):
    if megatron:
        return (experts, hidden, 2 * ffn), (experts, ffn, hidden)
    return (experts, 2 * ffn, hidden), (experts, hidden, ffn)


def _check_destinations(destinations, inputs):
    import torch

    # Every operand has already passed the contiguous-tensor check. Cache
    # address intervals once, including views into shared backing storage.
    spans = []
    for src in inputs:
        if isinstance(src, torch.Tensor):
            begin = src.data_ptr()
            spans.append((begin, begin + src.nbytes))
    for dst in destinations:
        if dst.requires_grad:
            raise ValueError("weight_grad_out must not require grad")
        begin = dst.data_ptr()
        end = begin + dst.nbytes
        for lo, hi in spans:
            if begin < hi and lo < end:
                raise ValueError("weight_grad_out must not overlap another operand")
        spans.append((begin, end))


def _hy4_replay_enabled(owner, bs, online_rank, peer_home_weights):
    """Schedule 0 with preloaded replicas, matching the native Hy4Pipe shape."""
    b = owner._buffer
    return (
        online_rank
        and getattr(owner, "_hy4_relay", False)
        and b.ranks_per_node == 8
        and not getattr(owner, "_k3_situ", False)
        and owner.planner == "moonep_rank_proportional"
        and owner.world_size == 64
        and owner.home_experts == owner.replica_slots == 8
        and bs == 8192
        and owner.hidden == owner.intermediate_hidden == 1536
        and owner.num_topk == 16
        and owner.gmm1_save_type == "none"
        and owner.gradient_return == "tile"
        and not owner.fuse_shared_and_redispatch
        and peer_home_weights is None
        and b.save_dispatched_x
        and b._udma_stages == 31
        and not b._replica_weight_udma
    )


def vmm_granularity() -> int:
    """Removed legacy VMM helper; symmetric weights now use SymmetricWeightArena."""
    raise RuntimeError("Legacy VmmBuffer zero-copy weights were replaced by SymmetricWeightArena")


def allocate_vmm_weight(shape, device):
    """Removed legacy VMM helper; symmetric weights now use SymmetricWeightArena."""
    raise RuntimeError("Legacy VmmBuffer zero-copy weights were replaced by SymmetricWeightArena")


def _gather(group, value, stage):
    if isinstance(group, StoreGroup):
        return group.all_gather(value, stage)
    import torch.distributed as dist

    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def remap_routes_device(logical_ids, plan: FixedOwnerPlan, source_rank: int):
    """Stable source-local assignment ordinal; callers validate actual counts.

    Each original token/TopK slot keeps its position and probability. Only its
    destination ID changes. This function has no D2H copy or scalar .item().
    """
    import numpy as np
    import torch

    integer("source_rank", source_rank, 0, plan.world_size - 1)
    if logical_ids.ndim != 2 or logical_ids.dtype != torch.int32 or not logical_ids.is_contiguous():
        raise ValueError("logical_ids must be contiguous int32 [B,K]")
    flat = logical_ids.reshape(-1).to(torch.int64)
    order = torch.argsort(flat, stable=True)
    sorted_ids = flat[order]
    counts = torch.as_tensor(plan.source_counts[source_rank].copy(), device=flat.device, dtype=torch.int64)
    starts = counts.cumsum(0) - counts
    ordinal = torch.arange(flat.numel(), device=flat.device, dtype=torch.int64) - starts[sorted_ids]
    ends = torch.as_tensor(
        plan.source_quota[source_rank].astype(np.int64).cumsum(axis=1), device=flat.device, dtype=torch.int64
    )
    # Comparison avoids a backend-specific batched searchsorted requirement
    # while preserving exact quota boundaries.
    destination = (ordinal[:, None] >= ends[sorted_ids]).sum(dim=1)
    slots = np.full((plan.num_experts, plan.world_size), -1, dtype=np.int64)
    for rank in range(plan.world_size):
        for slot, expert in enumerate(plan.physical_to_logical[rank]):
            if expert >= 0:
                slots[int(expert), rank] = slot
    table = torch.as_tensor(slots, device=flat.device, dtype=torch.int64)
    mapped = destination * plan.physical_slots + table[sorted_ids, destination]
    physical = torch.empty_like(flat)
    physical.scatter_(0, order, mapped)
    return physical.reshape(logical_ids.shape).to(torch.int32)


class BalancedBF16Buffer(api.SymmBuffer):
    """Balanced BF16 training buffer (returned by ``SymmBuffer(mma_type='bf16xbf16', flexbal=True)``).

    NOTE: Direct instantiation via ``BalancedBF16Buffer(...)`` / ``BalancedBF16Buffer.fast(...)``
    is retained as a temporary compatibility shim and is planned for removal before the official
    release merge; prefer ``SymmBuffer(..., mma_type="bf16xbf16", need_grad=True, flexbal=True)``
    together with ``bf16_mega_moe`` / ``mega_moe``.
    """

    mma_type = "bf16xbf16"
    flexbal = True

    def __init__(
        self,
        group,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_shared_experts: int | None = None,
        mma_type: str = "bf16xbf16",
        activation: str = "swiglu",
        *,
        replica_slots: int | None = None,
        max_recv_tokens: int | None = None,
        need_grad: bool = True,
        flexbal: bool = True,
        flexbal_proportional: bool = False,
        flexbal_planner: str | None = None,
        flexbal_locality_quota: bool = False,
        route_weight_before_gmm2: bool | None = None,
        gmm1_save_type: str = "bf16",
        ranks_per_node: int | None = None,
        timeout: int = 120,
        planner: str | None = None,
        save_dispatched_x: bool = True,
        fuse_shared_and_redispatch: bool | None = None,
        redispatch_x: bool = True,
        gradient_return: str = "tile",
        in_kernel_backward_restore: bool = True,
        zero_copy_home_weights: bool = False,
        external_vmm_buffers=(),
        symmetric_weight_layers: int = 0,
        udma_stages: int | None = None,
        replica_weight_udma: bool = False,
        tile_rows: int = 256,
        min_transfer_rows: int = 256,
        min_gain_rows: int = 0,
        planner_mode: str = "default",
        locality_quota: bool = False,
        async_dispatch: bool = False,
        shared_gmm1_save_type: str = "bf16",
    ):
        import torch.distributed as dist

        if not isinstance(group, (StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or initialized ProcessGroup")
        if mma_type != "bf16xbf16" or activation != "swiglu":
            raise ValueError("Balanced BF16 requires mma_type='bf16xbf16' and activation='swiglu'")
        if route_weight_before_gmm2 is False:
            raise ValueError("Balanced BF16 training requires route_weight_before_gmm2=True")
        world = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        rank = group.rank() if isinstance(group, StoreGroup) else dist.get_rank(group)
        if ranks_per_node is None:
            ranks_per_node = min(world, 8) if (world <= 8 or world % 8 == 0) else 0
        home_default = num_experts // world if world > 0 and num_experts % world == 0 else 0
        explicit_slots = replica_slots is not None
        if replica_slots is None:
            replica_slots = home_default
        if flexbal_planner is not None:
            if flexbal_planner in ("tile", "moonep_plus", *RANK_PLANNERS):
                if planner is None:
                    planner = flexbal_planner
            elif planner_mode == "default":
                planner_mode = {
                    "device": "default",
                    "device_v4": "device_v4",
                    "v4": "device_v4",
                    "owner_cost": "owner_cost",
                }.get(flexbal_planner, flexbal_planner)
        if planner is None:
            if flexbal_proportional or (not explicit_slots and world in _PROPORTIONAL_EP_SIZES and flexbal):
                planner = "moonep_rank_proportional"
            else:
                planner = "tile"
        locality_quota = bool(locality_quota or flexbal_locality_quota)
        if fuse_shared_and_redispatch is None:
            fuse_shared_and_redispatch = bool(num_shared_experts)
        elif not fuse_shared_and_redispatch and num_shared_experts == 0:
            num_shared_experts = None
        error = None
        try:
            if world not in _SUPPORTED_EP_SIZES:
                raise ValueError("Balanced BF16 currently supports EP2/4/8/16/32/64/128")
            integer("num_experts", num_experts, world, 32 * world)
            if num_experts % world:
                raise ValueError("logical experts must divide EP")
            integer("replica_slots", replica_slots, 0, 32)
            integer("num_topk", num_topk, 1, min(32, num_experts))
            if planner not in ("tile", "moonep_plus", *RANK_PLANNERS):
                raise ValueError(
                    f"unknown planner {planner!r}; supported: tile, moonep_plus, {', '.join(RANK_PLANNERS)}"
                )
            if num_experts + world * replica_slots > 2048:
                raise ValueError("at most 2048 global physical expert slots")
            if planner == "moonep_rank_proportional" and (
                world not in _PROPORTIONAL_EP_SIZES or replica_slots != num_experts // world
            ):
                raise ValueError("proportional planner requires EP8/16/32/64/128 and one replica slot per home slot")
            if planner in ("moonep_plus", "moonep_rank", "moonep_rank_prefix_proportional") and (
                world != 8 or replica_slots != num_experts // world
            ):
                raise ValueError("MoonEP+ requires EP8 and one replica slot per home slot")
            if gradient_return not in ("tile", "staged"):
                raise ValueError("gradient_return must be tile or staged")
            if type(save_dispatched_x) is not bool:
                raise TypeError("save_dispatched_x must be bool")
            if num_shared_experts is not None and (
                type(num_shared_experts) is not int
                or not 0 <= num_shared_experts <= 8
                or bool(num_shared_experts) != fuse_shared_and_redispatch
            ):
                raise ValueError("num_shared_experts must match shared fusion and be at most 8")
            if type(fuse_shared_and_redispatch) is not bool:
                raise TypeError("fuse_shared_and_redispatch must be bool")
            if type(redispatch_x) is not bool:
                raise TypeError("redispatch_x must be bool")
            if type(in_kernel_backward_restore) is not bool:
                raise TypeError("in_kernel_backward_restore must be bool")
            if type(replica_weight_udma) is not bool:
                raise TypeError("replica_weight_udma must be bool")
            if type(zero_copy_home_weights) is not bool:
                raise TypeError("zero_copy_home_weights must be bool")
            if zero_copy_home_weights or external_vmm_buffers:
                raise ValueError(
                    "Legacy zero_copy_home_weights / external_vmm_buffers were replaced by SymmetricWeightArena"
                )
            integer("symmetric_weight_layers", symmetric_weight_layers, 0, 1024)
            integer("tile_rows", tile_rows, 1, (1 << 20))
            integer("min_transfer_rows", min_transfer_rows, 1, (1 << 31) - 1)
            integer("min_gain_rows", min_gain_rows, 0, (1 << 31) - 1)
            if max_recv_tokens is None:
                max_recv_tokens = _receive_capacity(
                    num_max_tokens_per_rank, num_topk, world, num_experts // world, replica_slots, planner
                )
            if shared_gmm1_save_type not in ("bf16", "none") or (
                shared_gmm1_save_type == "none" and not fuse_shared_and_redispatch
            ):
                raise ValueError("shared_gmm1_save_type must be bf16 or none (requires shared fusion)")
            integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            if type(need_grad) is not bool:
                raise TypeError("need_grad must be bool")
            if not need_grad:
                raise ValueError(
                    "Balanced BF16 currently requires need_grad=True; "
                    "torch.no_grad() supports forward-only execution with training semantics"
                )
            if gmm1_save_type not in ("bf16", "mxfp8", "none"):
                raise ValueError("gmm1_save_type must be bf16, mxfp8, or none")
            if planner_mode not in _PLANNER_MODES:
                raise ValueError(f"unknown planner_mode {planner_mode!r}; supported: {', '.join(_PLANNER_MODES)}")
            if type(locality_quota) is not bool:
                raise TypeError("locality_quota must be bool")
            if type(async_dispatch) is not bool:
                raise TypeError("async_dispatch must be bool")
            relay = os.environ.get("HY4_P0_RELAY", "off")
            if relay not in ("off", "x"):
                raise ValueError("HY4_P0_RELAY must be off or x")
            self._hy4_relay = relay == "x"
        except (TypeError, ValueError) as failure:
            error = str(failure)
        signature = (
            os.environ.get("HY4_P0_RELAY", "off"),
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            replica_slots,
            max_recv_tokens,
            need_grad,
            gmm1_save_type,
            ranks_per_node,
            tile_rows,
            min_transfer_rows,
            min_gain_rows,
            planner,
            planner_mode,
            locality_quota,
            save_dispatched_x,
            gradient_return,
            fuse_shared_and_redispatch,
            num_shared_experts,
            redispatch_x,
            in_kernel_backward_restore,
            zero_copy_home_weights,
            len(external_vmm_buffers),
            udma_stages,
            replica_weight_udma,
        )
        if shared_gmm1_save_type != "bf16" or async_dispatch:
            signature += (shared_gmm1_save_type, async_dispatch)
        if symmetric_weight_layers:
            signature += (symmetric_weight_layers,)
        collective_check(group, "balanced configuration", error, signature)
        ext = api._extension()
        if getattr(ext, "balance_protocol", None) != 4:
            raise RuntimeError("Rebuild the complete wheel from feature/megamoe-flexbal (balance protocol 4)")
        if world > 8:
            error = None
            if world > getattr(ext, "max_balance_ep_ranks", 8):
                error = f"EP{world} needs the large-EP MegaMoE wheel on every rank"
            if planner == "moonep_rank_proportional" and not hasattr(ext, "rank_window_size"):
                error = "rebuild the wheel for large-EP rank planning"
            collective_check(group, "large-EP balance capability", error)
        home = num_experts // world
        physical = home + replica_slots
        use_sym_weights = symmetric_weight_layers > 0
        sym_layer_bytes = (((6 * home * hidden * intermediate_hidden + 511) // 512) * 512) if use_sym_weights else 0
        extra = (
            ext.bf16_balance_buffer_size(world, hidden, intermediate_hidden, home, replica_slots, True)
            if use_sym_weights
            else ext.bf16_balance_buffer_size(world, hidden, intermediate_hidden, home, replica_slots)
        )
        if planner in RANK_PLANNERS:
            extra += ext.rank_planner_window_bytes if world == 8 else ext.rank_window_size(world, home)
        sym_kw = (
            dict(symmetric_weight_layers=symmetric_weight_layers, _symmetric_weight_layer_bytes=sym_layer_bytes)
            if use_sym_weights
            else {}
        )
        self._buffer = api.SymmBuffer(
            group,
            world * physical,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            mma_type="bf16xbf16",
            need_grad=need_grad,
            gmm1_save_type=gmm1_save_type,
            max_recv_tokens=max_recv_tokens,
            ranks_per_node=ranks_per_node,
            timeout=timeout,
            save_dispatched_x=save_dispatched_x and not (fuse_shared_and_redispatch and redispatch_x),
            _extra_symmetric_bytes=int(extra),
            udma_stages=udma_stages,
            _reserve_replica_weight_qps=replica_slots > 0,
            **sym_kw,
        )
        # Keep 56 QPs allocated for backward FP32 Owner dW UDMA GET without
        # forcing forward away from stream_weights=True / fused rank_launch.
        self._buffer._replica_weight_udma = bool(replica_weight_udma and self._buffer._replica_weight_udma)
        b = self._buffer
        self.group, self.rank, self.world_size = group, rank, world
        self.num_experts, self.home_experts, self.replica_slots = num_experts, home, replica_slots
        self.physical_slots = physical
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.max_recv_tokens, self.need_grad, self.gmm1_save_type = max_recv_tokens, need_grad, gmm1_save_type
        self.route_weight_before_gmm2 = True
        self.mma_type = "bf16xbf16"
        self.flexbal = True
        self._device = b._device
        self.tile_rows, self.min_transfer_rows, self.min_gain_rows = tile_rows, min_transfer_rows, min_gain_rows
        self.x, self.topk_idx, self.topk_weights = b.x, b.topk_idx, b.topk_weights
        self.planner = planner
        self.planner_mode = planner_mode
        self.locality_quota = locality_quota
        self.gradient_return = gradient_return
        self.in_kernel_backward_restore = in_kernel_backward_restore
        self.zero_copy_home_weights = use_sym_weights
        self.symmetric_weight_layers = symmetric_weight_layers
        self.fuse_shared_and_redispatch = fuse_shared_and_redispatch
        self.num_shared_experts = int(fuse_shared_and_redispatch) if num_shared_experts is None else num_shared_experts
        self.redispatch_x = redispatch_x
        self.async_dispatch = async_dispatch
        self._slot_lock = RLock()
        self.shared_gmm1_save_type = shared_gmm1_save_type
        self.dispatch_rebuilder = None
        self.last_counts = None
        self.last_plan = None
        self._sequence = 0
        self._shared_exec_weights = None
        self._replica_ready_buf = None
        self._peer_home_weights_cache = {}
        address = require_native("balanced BF16").megamoe_workspace_address(b._runtime.native)
        error = None
        try:
            plan_args = (
                address,
                b._runtime.native.capacity,
                b._base_symmetric_bytes,
                rank,
                world,
                self.x,
                hidden,
                intermediate_hidden,
                home,
                replica_slots,
            )
            self._balance = ext.BalancePlan(*plan_args, True) if use_sym_weights else ext.BalancePlan(*plan_args)
            if planner in RANK_PLANNERS:
                self._balance.enable_rank_planner(
                    planner_mode=_PLANNER_MODES[planner_mode],
                    locality_quota=locality_quota,
                    fp32_dw=True,
                    has_shared=fuse_shared_and_redispatch,
                )
                self._native_rank_plan = self._balance
        except Exception as failure:
            error = str(failure)
        try:
            collective_check(group, "balanced allocation", error)
        except Exception:
            b.destroy()
            raise
        # BalancePlan initializes its own suffix control; no rank may enter
        # publish while a peer can still be clearing that control region.
        b._runtime.barrier()

    @property
    def symmetric_buffer_bytes(self):
        return self._buffer.symmetric_buffer_bytes

    @property
    def forward_schedule(self):
        return 0

    def _validate_inputs(self, bs, *, device_validation=False):
        import torch
        from ._bf16 import validate_buffer_inputs

        b = self._buffer
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        b._runtime.ensure_alive()
        b.x, b.topk_idx, b.topk_weights = self.x, self.topk_idx, self.topk_weights
        validate_buffer_inputs(b, bs)
        ids = self.topk_idx[:bs]
        if device_validation:
            return  # The planner checks all route values before histogram indexing.
        if bool(((ids < 0) | (ids >= self.num_experts)).any().item()):
            raise ValueError("logical expert IDs are out of range")
        sorted_ids = ids.sort(dim=1).values
        if self.num_topk > 1 and bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any().item()):
            raise ValueError("duplicate experts within one TopK are unsupported")
        if not bool(torch.isfinite(self.topk_weights[:bs]).all().item()):
            raise ValueError("route weights must be finite")

    def _plan(self, bs, supplied=None):
        import numpy as np
        import torch

        prefix_snapshot = supplied is None and self.planner == "moonep_rank_prefix_proportional"
        error, counts = None, None
        try:
            self._validate_inputs(bs)
            if prefix_snapshot:
                ids = self.topk_idx[:bs]
                if ids.numel() > self.max_recv_tokens:
                    raise ValueError("average execution count exceeds the receive capacity")
                outputs = self._balance.rank_outputs(ids)
            else:
                counts = torch.bincount(self.topk_idx[:bs].reshape(-1).to(torch.int64), minlength=self.num_experts)
                counts = counts.cpu().tolist()
            if supplied is not None and not isinstance(supplied, FixedOwnerPlan):
                raise TypeError("plan must be a FixedOwnerPlan")
        except Exception as failure:
            error = str(failure)
        collective_check(self.group, "balanced routes", error, bs)
        if prefix_snapshot:
            return self._rank_plan(bs, outputs).snapshot
        sources = np.asarray(_gather(self.group, counts, "balanced source counts"), dtype=np.int64)
        error, result = None, supplied
        try:
            if result is None and self.planner == "moonep_rank_proportional" and self.world_size > 8:
                result = proportional_rank_plan(
                    sources, home_experts=self.home_experts, max_recv_tokens=self.max_recv_tokens
                )
            if result is None and self.planner in ("moonep_plus", "moonep_rank", "moonep_rank_proportional"):
                global_counts = sources.sum(axis=0)
                if global_counts.sum() > np.iinfo(np.int32).max:
                    raise ValueError("MoonEP+ route count exceeds int32")
                counts_device = torch.as_tensor(global_counts, dtype=torch.int32, device=self.x.device)
                # The device policy owns threshold, destination quotas and replica slot order.
                destination, copies = self._balance.moonep_plus(counts_device, self.max_recv_tokens)
                quota_fn = _proportional_source_quota if self.planner == "moonep_rank_proportional" else _source_quota
                result = plan_from_quota(
                    sources,
                    copies.cpu().numpy(),
                    quota_fn(sources, destination.cpu().numpy()),
                    home_experts=self.home_experts,
                    max_recv_tokens=self.max_recv_tokens,
                )
            if result is None:
                result = plan_expert_balance(
                    sources,
                    home_experts=self.home_experts,
                    replica_slots=self.replica_slots,
                    max_recv_tokens=self.max_recv_tokens,
                    tile_rows=self.tile_rows,
                    min_transfer_rows=self.min_transfer_rows,
                    min_gain_rows=self.min_gain_rows,
                )
            result.validate()
            if (
                result.world_size != self.world_size
                or result.home_experts != self.home_experts
                or result.replica_slots != self.replica_slots
                or result.max_recv_tokens > self.max_recv_tokens
                or not np.array_equal(result.source_counts, sources)
            ):
                raise ValueError("plan resources/counts do not match this invocation")
        except Exception as failure:
            error = str(failure)
        collective_check(self.group, "balanced plan", error, None if result is None else result.digest)
        return result

    def _rank_plan(self, bs, outputs, signature=None, probabilities=None, *, defer_status=False):
        physical, mapping, work = outputs
        prefix = self.planner == "moonep_rank_prefix_proportional"
        proportional = prefix or self.planner == "moonep_rank_proportional"
        options = dict(rank_prefix=prefix)
        if defer_status and self.fuse_shared_and_redispatch:
            options["integrated_admission"] = True
        self._balance.rank_plan(
            self.topk_idx[:bs],
            physical,
            mapping,
            work,
            self.max_recv_tokens,
            proportional,
            signature=signature,
            probabilities=probabilities,
            **options,
        )
        return DeviceRankPlan(
            physical, mapping, work, self.home_experts, self.max_recv_tokens, proportional, defer_status
        )

    def make_plan(self, bs=None):
        """Collect current route counts and build a frozen, deterministic plan.

        This explicitly synchronizes count data to the host. Passing the result
        to a forward freezes the placement; that call still validates its counts.
        """
        with self._buffer._lock:
            self._buffer._runtime.ensure_alive()
            bs = self.x.shape[0] if bs is None else bs
            return self._plan(bs)

    def prepare(self, bs):
        """Prepare native per-shape scratch outside a timed invocation."""
        b = self._buffer
        b.x, b.topk_idx, b.topk_weights = self.x, self.topk_idx, self.topk_weights
        b.prepare(bs)
        return self

    def build_peer_home_weights(self, w1_index: int, w2_index: int):
        """Removed legacy VMM helper; symmetric weights now use SymmetricWeightArena."""
        raise RuntimeError("Legacy VmmBuffer zero-copy weights were replaced by SymmetricWeightArena")

    def allocate_symmetric_weights(self, slot: int = 0, *, requires_grad: bool = True, megatron: bool = False):
        """Return zero-copy BF16 (w1, w2) views backed directly by SymmetricWeightArena."""
        w1, w2 = self._buffer._bf16_symmetric_slot_views(slot, self.home_experts, self.intermediate_hidden, self.hidden)
        if megatron:
            a, b = _weight_shapes(self.home_experts, self.hidden, self.intermediate_hidden, True)
            w1, w2 = w1.view(a), w2.view(b)
        if requires_grad:
            w1.requires_grad_(True)
            w2.requires_grad_(True)
        return w1, w2

    def stage_symmetric_weights(self, w1, w2, slot: int = 0):
        """Copy a matched canonical or Megatron pair, preserving its storage layout."""
        import torch

        sym_w1, sym_w2 = self._buffer._bf16_symmetric_slot_views(
            slot, self.home_experts, self.intermediate_hidden, self.hidden
        )
        shapes = (tuple(w1.shape), tuple(w2.shape))
        if shapes == _weight_shapes(self.home_experts, self.hidden, self.intermediate_hidden, True):
            sym_w1, sym_w2 = sym_w1.view_as(w1), sym_w2.view_as(w2)
        elif shapes != (tuple(sym_w1.shape), tuple(sym_w2.shape)):
            raise ValueError("Expected a matching BF16 weight pair")
        with self._slot_lock, self._buffer._lock, torch.no_grad():
            self._buffer._runtime.ensure_alive()
            self._buffer._runtime.use_bf16_caller_stream()
            sym_w1.copy_(w1)
            sym_w2.copy_(w2)
        return sym_w1, sym_w2

    def _resolve_peer_home_weights(self, w1, w2):
        import torch

        if not getattr(self, "symmetric_weight_layers", 0):
            return None
        addrs = self._buffer._symmetric_weight_addresses((w1, w2))
        if not addrs:
            raise ValueError(
                "Weights must reside in SymmetricWeightArena when symmetric_weight_layers > 0; "
                "use allocate_symmetric_weights() or stage_symmetric_weights()"
            )
        cached = self._peer_home_weights_cache.get(addrs)
        if cached is None:
            table = torch.empty((2, 128), dtype=torch.int64, device=w1.device)
            table[0].fill_(int(addrs[0]))
            table[1].fill_(int(addrs[1]))
            self._peer_home_weights_cache[addrs] = table
            cached = table
        return cached

    @classmethod
    def fast(
        cls,
        group,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        *,
        max_recv_tokens: int | None = None,
        replica_slots: int | None = None,
        symmetric_weight_layers: int = 1,
        ranks_per_node: int | None = None,
        fuse_shared_and_redispatch: bool = True,
        timeout: int = 120,
        **overrides,
    ):
        """Performance-first BF16 training buffer aligned with W8A8 FlexBal full stack.

        Enables SymmetricWeightArena zero-copy weights, UDMA transport (udma_stages=31,
        replica_weight_udma=True), saved dispatched X (redispatch_x=False), tile gradient
        return, in-kernel backward restore, and zero-sync async_dispatch=True.
        """
        import torch.distributed as dist

        world = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        home = num_experts // world
        slots = home if replica_slots is None else replica_slots
        default_planner = "moonep_rank_proportional" if world in _PROPORTIONAL_EP_SIZES and slots == home else "tile"
        kwargs = dict(
            replica_slots=slots,
            max_recv_tokens=max_recv_tokens,
            need_grad=True,
            gmm1_save_type="bf16",
            ranks_per_node=ranks_per_node,
            timeout=timeout,
            planner=default_planner,
            save_dispatched_x=True,
            fuse_shared_and_redispatch=fuse_shared_and_redispatch,
            redispatch_x=False,
            gradient_return="tile",
            in_kernel_backward_restore=True,
            symmetric_weight_layers=max(1, int(symmetric_weight_layers)),
            udma_stages=31,
            replica_weight_udma=True,
            async_dispatch=True,
        )
        kwargs.update(overrides)
        return cls(group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden, **kwargs)

    def _get_replica_ready_buffer(self, device):
        """Return persistent forward replica-ready buffer (cleared inside forward kernel)."""
        import torch

        shape = (2, self.physical_slots, self._balance.aic_workers, 16)
        buf = getattr(self, "_replica_ready_buf", None)
        if buf is None or tuple(buf.shape) != shape or buf.device != device:
            buf = torch.zeros(shape, dtype=torch.int32, device=device)
            self._replica_ready_buf = buf
        return buf

    def _get_shared_execution_weights(self, w1, w2, *, compact: bool = False):
        """Return the single reusable replica/execution weight buffer shared across layers."""
        import torch

        if self.physical_slots == self.home_experts:
            return w1, w2
        rows = self.replica_slots if compact else self.physical_slots
        shape1 = (rows, *w1.shape[1:])
        shape2 = (rows, *w2.shape[1:])
        cached = getattr(self, "_shared_exec_weights", None)
        if (
            cached is None
            or tuple(cached[0].shape) != shape1
            or tuple(cached[1].shape) != shape2
            or cached[0].dtype != w1.dtype
            or cached[0].device != w1.device
        ):
            cached = (
                torch.empty(shape1, dtype=w1.dtype, device=w1.device),
                torch.empty(shape2, dtype=w2.dtype, device=w2.device),
            )
            self._shared_exec_weights = cached
        return cached

    @property
    def instance_id(self):
        return self._buffer.instance_id

    def freeze_submissions(self):
        self._buffer.freeze_submissions()

    def abort_local(self):
        self._buffer.abort_local()
        if getattr(self, "_balance", None) is not None:
            self._balance.close()
        self.x = self.topk_idx = self.topk_weights = None
        self.last_plan = self.last_counts = self.dispatch_rebuilder = None
        self._shared_exec_weights = None
        self._replica_ready_buf = None
        self._peer_home_weights_cache = {}

    def destroy(self):
        """Collective; call after all saved forward contexts have completed."""
        self._buffer.destroy()
        self._balance.close()
        self.x = self.topk_idx = self.topk_weights = None
        self.last_plan = self.last_counts = self.dispatch_rebuilder = None
        self._shared_exec_weights = None
        self._replica_ready_buf = None
        self._peer_home_weights_cache = {}

    def __del__(self):
        # Underlying self._buffer owns the runtime lifecycle warning.
        pass


def balanced_bf16_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    plan=None,
    activation_clamp=None,
    shared_l1_weights=None,
    shared_l2_weights=None,
    peer_home_weights=None,
    weight_grad_dtype=None,
    weight_grad_out=None,
    shared_x=None,
    shared_out=None,
    backward_weights_provider=None,
    weight_version=None,
    weight_layout="canonical",
):
    """Write BF16 Y; autograd returns dX/dP and only logical-owner dW.

    NOTE: Temporary compatibility entry planned for removal before official release;
    prefer the unified ``bf16_mega_moe(...)`` with ``SymmBuffer(mma_type="bf16xbf16", flexbal=True)``.

    Planning changes physical destinations without changing logical routing.
    Set weight_layout="megatron" for routed [E,H,2F], [E,F,H] storage.
    A single shared expert accepts either orientation, inferred from both matrices.
    Optional backward_weights_provider() returns ((w1,w2), (sw1,sw2) or None).
    With weight_version=int the provider must also return that integer as a third field.
    Every rank must participate, including empty owners and ranks without copies.
    Host planning/validation and native publication/reduction are part of this
    operator's public-call cost; no performance claim excludes them implicitly.
    """
    import torch
    from ._bf16 import prepare_plan
    from ._balanced_autograd import BalancedBF16Function, forward_call, prepare_execution
    from ._rank_plan import call_signature, rank_control
    from .validation import resolve_weight_grad_dtype

    if not isinstance(sym_buffer, BalancedBF16Buffer):
        raise TypeError("balanced_bf16_mega_moe requires a BalancedBF16Buffer")
    owner, b = sym_buffer, sym_buffer._buffer
    k3_situ = getattr(owner, "_k3_situ", False)
    with getattr(owner, "_slot_lock", nullcontext()), b._lock:
        error, bs, gradients, limit, dw_dtype = None, None, False, 0.0, torch.float32
        shared_weights, shared_width, extra = (), 0, ()
        separate = shared_x is not None or shared_out is not None
        fused = owner.fuse_shared_and_redispatch
        try:
            b._runtime.ensure_alive()
            if not isinstance(y, torch.Tensor) or y.ndim != 2 or y.dtype != torch.bfloat16:
                raise ValueError("y must be BF16 [B,H]")
            bs = y.shape[0]
            if y.device != b._device or not y.is_contiguous() or y.shape[1] != owner.hidden or y.requires_grad:
                raise ValueError("y must be contiguous BF16 [B,H] on the buffer device, requires_grad=False")
            h, f, home = owner.hidden, owner.intermediate_hidden, owner.home_experts
            if backward_weights_provider is not None and not callable(backward_weights_provider):
                raise TypeError("backward_weights_provider must be callable")
            if weight_version is not None and (type(weight_version) is not int or backward_weights_provider is None):
                raise ValueError("weight_version requires an integer and a backward_weights_provider")
            if backward_weights_provider is not None and peer_home_weights is not None:
                raise ValueError("provider must use buffer-managed peer addresses")
            if weight_layout not in ("canonical", "megatron"):
                raise ValueError("weight_layout must be canonical or megatron")
            megatron = weight_layout == "megatron"
            a, d = _weight_shapes(home, h, f, megatron)
            shared_megatron = False
            for name, weight, shape in (("W1", l1_weights, a), ("W2", l2_weights, d)):
                if (
                    not isinstance(weight, torch.Tensor)
                    or tuple(weight.shape) != shape
                    or weight.dtype != torch.bfloat16
                    or weight.device != b._device
                    or not weight.is_contiguous()
                ):
                    raise ValueError(f"{name} must be contiguous BF16 {shape} on the buffer device")
            if fused:
                sw1, sw2 = shared_l1_weights, shared_l2_weights
                if not all(isinstance(t, torch.Tensor) and t.ndim == 3 for t in (sw1, sw2)):
                    raise ValueError("Supply both BF16 shared weights")
                count = getattr(owner, "num_shared_experts", 1)
                if backward_weights_provider is not None and count != 1:
                    raise ValueError("provider requires a single fused shared expert")
                if separate or count != 1:
                    from ._shared_training import prepare

                    sw1, sw2, weight_grad_out, extra = prepare(
                        count,
                        owner.x[:bs],
                        y,
                        sw1,
                        sw2,
                        shared_x,
                        shared_out,
                        weight_grad_out,
                        other=(owner.topk_idx, owner.topk_weights, l1_weights, l2_weights),
                        native_single=True,
                    )
                sh = extra[0].shape[1] if separate else h
                shared_megatron = (sw1.shape, sw2.shape) == _weight_shapes(1, sh, sw2.shape[1], True)
                shared_width = sw2.shape[1] if shared_megatron else sw2.shape[2]
                if (
                    shared_width == 0
                    or shared_width % 64
                    or (sw1.shape, sw2.shape) != _weight_shapes(1, sh, shared_width, shared_megatron)
                    or any(
                        t.dtype != torch.bfloat16 or t.device != b._device or not t.is_contiguous() for t in (sw1, sw2)
                    )
                ):
                    raise ValueError(
                        "Shared weights must be contiguous BF16 on the buffer device, with F_shared aligned to 64"
                    )
                if owner.dispatch_rebuilder is not None:
                    raise ValueError("Clear dispatch_rebuilder when using fused shared expert and redispatch")
                shared_weights = (sw1, sw2)
            elif separate or shared_l1_weights is not None or shared_l2_weights is not None:
                raise ValueError("Set fuse_shared_and_redispatch=True to use shared weights")
            if any(
                y.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                for t in (owner.x, owner.topk_idx, owner.topk_weights, l1_weights, l2_weights, *shared_weights)
            ):
                raise ValueError("y must not alias an input")
            if k3_situ and (activation_clamp is not None or fused or owner.gmm1_save_type != "bf16"):
                raise ValueError("K3 SiTU requires unclipped BF16, with shared experts in MM")
            b._k3_situ = k3_situ
            limit = 0.0 if activation_clamp is None else float(activation_clamp)
            if limit < 0 or not math.isfinite(limit) or not math.isfinite(c_float(limit).value):
                raise ValueError("activation_clamp must be a finite nonnegative float")
            gradients = torch.is_grad_enabled() and any(
                t.requires_grad for t in (owner.x, owner.topk_weights, l1_weights, l2_weights, *shared_weights)
            )
            if gradients and not fused and not b.save_dispatched_x and not callable(owner.dispatch_rebuilder):
                raise ValueError("set dispatch_rebuilder(physical_ids) before this forward")
            if gradients and not owner.need_grad:
                raise ValueError("Use need_grad=True for differentiable balanced BF16")
            if peer_home_weights is None:
                peer_home_weights = owner._resolve_peer_home_weights(l1_weights, l2_weights)
            if separate and torch.is_grad_enabled() and extra[0].requires_grad:
                gradients = True
            dw_dtype = resolve_weight_grad_dtype(weight_grad_dtype, weight_grad_out)
            if weight_grad_out is not None:
                valid_len = (2, 4) if fused else (2,)
                if not isinstance(weight_grad_out, (tuple, list)) or len(weight_grad_out) not in valid_len:
                    raise ValueError(
                        "weight_grad_out must be (dw1, dw2)" + (" or (dw1, dw2, sdw1, sdw2)" if fused else "")
                    )
                checks = [
                    ("weight_grad_out[0]", weight_grad_out[0], a),
                    ("weight_grad_out[1]", weight_grad_out[1], d),
                ]
                if len(weight_grad_out) == 4:
                    checks.extend(
                        [
                            ("weight_grad_out[2]", weight_grad_out[2], sw1.shape),
                            ("weight_grad_out[3]", weight_grad_out[3], sw2.shape),
                        ]
                    )
                for name, grad_buf, shape in checks:
                    if (
                        not isinstance(grad_buf, torch.Tensor)
                        or tuple(grad_buf.shape) != shape
                        or grad_buf.dtype != dw_dtype
                        or grad_buf.device != b._device
                        or not grad_buf.is_contiguous()
                    ):
                        raise ValueError(f"{name} must be contiguous {dw_dtype} {shape} on the buffer device")
                if owner.gradient_return != "tile" and owner.replica_slots:
                    raise ValueError("weight_grad_out requires tile return when replicas are enabled")
                _check_destinations(
                    weight_grad_out,
                    (
                        y,
                        owner.x,
                        owner.topk_weights,
                        owner.topk_idx,
                        l1_weights,
                        l2_weights,
                        *shared_weights,
                        shared_x,
                        shared_out,
                    ),
                )
                weight_grad_out = tuple(weight_grad_out)
        except Exception as failure:
            error = str(failure)
        signature = (
            None
            if error
            else (
                bs,
                gradients,
                limit,
                str(getattr(owner.topk_weights, "dtype", None)),
                owner._sequence,
                owner.gradient_return,
                fused,
                shared_width,
                k3_situ,
                megatron,
                shared_megatron,
                backward_weights_provider is not None,
                weight_version,
                str(dw_dtype),
            )
        )
        rank_mode = owner.planner in RANK_PLANNERS
        online_rank = rank_mode and plan is None
        b._runtime.use_bf16_caller_stream()
        save_type = owner.gmm1_save_type if gradients else "none"
        hy4_replay = error is None and _hy4_replay_enabled(owner, bs, online_rank, peer_home_weights)
        call_key = (signature, online_rank, owner.planner, hy4_replay)
        recompute_shared = fused and getattr(owner, "shared_gmm1_save_type", "bf16") == "none"
        direct_home = online_rank
        # Registered home weights need no host-side identity decision or publication.
        # Enqueue the planner on the caller stream and let the routed kernel check admission.
        async_home = bool(getattr(owner, "async_dispatch", False)) and peer_home_weights is not None
        defer_status = direct_home and (fused or async_home)
        if online_rank and error is None:
            try:
                owner._validate_inputs(bs, device_validation=True)
                ids = owner.topk_idx[:bs]
                if ids.numel() > owner.max_recv_tokens:
                    raise ValueError("average execution count exceeds the receive capacity")
                outputs = owner._balance.rank_outputs(ids)
                physical_ids, physical_map, _ = outputs
                b.x, b.topk_idx, b.topk_weights = owner.x, physical_ids, owner.topk_weights
                native = prepare_plan(b, bs, limit, save_type)
                execution = prepare_execution(
                    owner,
                    True,
                    physical_map,
                    l1_weights,
                    l2_weights,
                    direct_home=direct_home,
                    peer_home_weights=peer_home_weights,
                    hy4_replay=hy4_replay,
                )
            except Exception as failure:
                error = str(failure)
        if online_rank and error is None:
            async_fast = bool(getattr(owner, "async_dispatch", False)) and defer_status
            signature_id = 0 if async_fast else call_signature("rank call", call_key)
            rank_launch = None
            if defer_status:
                if fused and (not getattr(b, "_replica_weight_udma", False) or peer_home_weights is not None):
                    prefix = owner.planner == "moonep_rank_prefix_proportional"
                    proportional = prefix or owner.planner == "moonep_rank_proportional"
                    physical, mapping, work = outputs
                    placement = DeviceRankPlan(
                        physical,
                        mapping,
                        work,
                        owner.home_experts,
                        owner.max_recv_tokens,
                        proportional,
                        defer_status=True,
                    )
                    rank_launch = (owner.topk_idx[:bs], mapping, work, signature_id, proportional, prefix)
                else:
                    placement = owner._rank_plan(bs, outputs, signature_id, owner.topk_weights[:bs], defer_status=True)
                # The main kernel checks admission and selects the replica descriptor on device.
                has_replicas = True
            else:
                placement = owner._rank_plan(bs, outputs, signature_id, owner.topk_weights[:bs])
                has_replicas = not placement.is_identity
            if not has_replicas:
                execution = (*execution[:2], None, None)
            call = _BalancedCall(
                owner.max_recv_tokens,
                limit,
                save_type,
                has_replicas,
                execution,
                owner.gradient_return,
                direct_home,
                placement if defer_status else None,
                peer_home_weights,
                rank_launch,
                hy4_replay=hy4_replay,
                weight_grad_out=weight_grad_out,
                provider=backward_weights_provider,
                weight_version=weight_version,
                shared_width=shared_width,
                recompute_shared=recompute_shared,
                fp32_weight_grad=(dw_dtype == torch.float32),
            )
        else:
            if rank_mode:
                rank_control(owner, "rank call", error, call_key)
            else:
                collective_check(owner.group, "balanced call", error, signature)
            placement = owner._plan(bs, plan)
            try:
                physical_ids = remap_routes_device(owner.topk_idx[:bs], placement, owner.rank)
                physical_map = torch.as_tensor(
                    placement.physical_to_logical.copy(), dtype=torch.int32, device=b._device
                )
                b.x, b.topk_idx, b.topk_weights = owner.x, physical_ids, owner.topk_weights
                native = prepare_plan(b, bs, limit, save_type)
                call = _BalancedCall(
                    owner.max_recv_tokens,
                    limit,
                    save_type,
                    not placement.is_identity,
                    gradient_return=owner.gradient_return,
                    peer_home_weights=peer_home_weights,
                    weight_grad_out=weight_grad_out,
                    provider=backward_weights_provider,
                    weight_version=weight_version,
                    shared_width=shared_width,
                    recompute_shared=recompute_shared,
                    fp32_weight_grad=(dw_dtype == torch.float32),
                )
            except Exception as failure:
                error = str(failure)
            collective_check(owner.group, "balanced preparation", error)
        x, p = owner.x[:bs], owner.topk_weights[:bs]
        if gradients:
            BalancedBF16Function.apply(
                owner,
                native,
                call,
                physical_ids,
                physical_map,
                x,
                p,
                l1_weights,
                l2_weights,
                y,
                *shared_weights,
                *extra,
            )
        else:
            forward_call(
                owner, native, call, physical_ids, physical_map, x, p, l1_weights, l2_weights, y, shared_weights + extra
            )
        owner.last_plan = placement
        owner._sequence += 1
        if separate:
            return y, extra[1]


def fast_bf16_mega_moe(
    x,
    topk_idx,
    topk_weights,
    l1_weights,
    l2_weights,
    sym_buffer: BalancedBF16Buffer,
    *,
    shared_l1_weights=None,
    shared_l2_weights=None,
    activation_clamp=None,
    out=None,
    weight_grad_dtype=None,
    weight_grad_out=None,
    plan=None,
    peer_home_weights=None,
    shared_x=None,
    shared_out=None,
    backward_weights_provider=None,
    weight_version=None,
    weight_layout="canonical",
):
    """Performance-first functional BF16 MegaMoE entry aligned with W8A8 mega_moe().

    NOTE: Temporary compatibility shim planned for removal before official release;
    prefer the unified ``mega_moe(...)`` with ``SymmBuffer(mma_type="bf16xbf16", flexbal=True)``.

    Accepts explicit (x, topk_idx, topk_weights) and optional pre-allocated (out, weight_grad_out),
    returning the output tensor y directly so frameworks do not need stateful buffer assignments.
    """
    import torch

    if not isinstance(sym_buffer, BalancedBF16Buffer):
        raise TypeError("fast_bf16_mega_moe requires a BalancedBF16Buffer (e.g. BalancedBF16Buffer.fast(...))")
    y = torch.empty_like(x, requires_grad=False) if out is None else out
    with getattr(sym_buffer, "_slot_lock", nullcontext()):
        sym_buffer.x = x
        sym_buffer.topk_idx = topk_idx
        sym_buffer.topk_weights = topk_weights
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
        return result if shared_x is not None or shared_out is not None else y
