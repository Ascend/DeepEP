# Copyright (c) 2026, Lu Lu

"""Unified W8A8 buffer, symmetric weight staging, and training launch contracts."""

from __future__ import annotations

import math
import os
import sys
import threading
from typing import TYPE_CHECKING, Literal

from ascend_deepep._native import npu_api, require_native
from ascend_deepep._runtime import _physical_device_id, integer
from .api import (
    SymmBuffer,
    _bf16_buffer_size,
    _check_dimensions,
    _check_save_options,
    _encode_udma_stages_with_sparse,
    _extension,
    _resolve_megamoe_udma_sparse_lanes,
    _routed_weight_layout,
)
from .validation import collective_check

if TYPE_CHECKING:
    from collections.abc import Callable
    from ascend_deepep._store import StoreGroup
    from torch import Tensor, dtype
    from torch.distributed import ProcessGroup
    from ._prepared_w8a8 import PreparedSharedW8A8Weights, PreparedW8A8Weight

    WeightPair = tuple[Tensor, Tensor]
    BackwardWeightsProvider = Callable[
        [], tuple[tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None, PreparedSharedW8A8Weights | None]
    ]


def _check_shared_fp8_weight_format(weight, name):
    import torch_npu

    actual = torch_npu.get_npu_format(weight)
    if actual not in (29, 51):
        raise ValueError(
            f"{name}: shared FP8 weights require NZ format 29 or 51 (NZ_C0_32), got format={actual}; "
            "call transform_weights_for_mega_moe(..., shared=True) on raw ND weights once"
        )


def _flexbal_direct_home(owner):
    # Direct home weights cover both saved Gate/Up and compact FlexBal recompute
    # (which retains only the guest W1 slots per call plus direct home W1).
    return (
        (
            owner.fuse_shared_and_redispatch
            or (getattr(owner, "num_shared_experts", 1) == 0 and not getattr(owner, "save_dispatched_x", True))
        )
        and owner.gmm1_save_type in ("bf16", "mxfp8", "none")
        and not owner.flexbal_owner_push
        and not owner.dispatch_bf16
    )


class W8A8Buffer(SymmBuffer):
    """Unified W8A8 buffer covering inference, Native training, and FlexBal training."""

    _w8a8_buffer = True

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
        save_dispatched_x: bool = False,
        save_shared_gate_up: bool = True,
        shared_gmm1_save_type: str | None = None,
        dispatch_bf16: bool = False,
        shared_precision: str = "mxfp8",
        shared_weight_quant: Literal["1d", "2d"] | None = None,
        flexbal: bool = False,
        flexbal_proportional: bool | None = None,
        flexbal_fixed_owner: bool = False,
        flexbal_cost_ns: tuple[int, ...] | None = None,
        flexbal_owner_push: bool = False,
        flexbal_planner: Literal["device", "device_v4", "v4", "greedy", "owner_cost"] = "device",
        flexbal_locality_quota: bool = False,
        symmetric_weight_layers: int | None = None,
        fuse_shared_and_redispatch: bool | None = None,
        forward_dispatch: str | None = None,
        forward_combine: str | None = None,
        backward_redispatch: str | None = None,
        backward_dispatch: str | None = None,
        backward_combine: str | None = None,
        route_weight_before_gmm2: bool | None = None,
        route_weight_before_quant: bool = False,
        variable_token_counts: bool = False,
        backward_dispatch_qp_weights: tuple[int, ...] | Literal["auto"] | None = None,
    ):
        import torch
        import torch.distributed as dist

        api = self._buffer_api
        if not isinstance(group, (api.StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or an initialized ProcessGroup explicitly")
        size = group.size() if isinstance(group, api.StoreGroup) else dist.get_world_size(group)
        bf16 = mma_type == "bf16xbf16"
        bf16_training = bf16 and need_grad is True
        w8a8_training = mma_type == "fp8xfp8" and need_grad is True
        self._training_api = _calls if w8a8_training else None
        zero_copy = bool(w8a8_training and flexbal)
        if symmetric_weight_layers is None:
            symmetric_weight_layers = int(zero_copy)
        if (
            type(symmetric_weight_layers) is not int
            or symmetric_weight_layers < 0
            or bool(symmetric_weight_layers) != zero_copy
        ):
            raise ValueError("W8A8 FlexBal requires at least one symmetric weight layer, other modes require zero")
        if ranks_per_node is None:
            ranks_per_node = min(size, 8) if size <= 8 or size % 8 == 0 else 0
        stages = (forward_dispatch, forward_combine, backward_redispatch, backward_dispatch, backward_combine)
        udma_stages = token_qps = udma_qps = udma_sparse_lanes = 0
        if gmm1_save_type is None:
            gmm1_save_type = "bf16"
        error = None
        placement_cost = None
        try:
            api.integer("world_size", size, 2, 1024 if bf16 else 128)
            if type(flexbal) is not bool:
                raise TypeError("flexbal and fuse_shared_and_redispatch must be bool")
            if not flexbal and (
                (flexbal_proportional is not None and flexbal_proportional is not False)
                or flexbal_fixed_owner is not False
                or flexbal_cost_ns is not None
                or flexbal_owner_push is not False
                or flexbal_planner != "device"
                or flexbal_locality_quota is not False
                or (fuse_shared_and_redispatch is not None and fuse_shared_and_redispatch is not False)
                or (shared_weight_quant is not None and shared_weight_quant != "1d")
            ):
                raise ValueError("Non-default FlexBal options require flexbal=True")
            if flexbal_proportional is None:
                flexbal_proportional = flexbal
            if fuse_shared_and_redispatch is None:
                fuse_shared_and_redispatch = bool(
                    w8a8_training and flexbal and num_shared_experts >= 1 and not save_dispatched_x
                )
            if shared_gmm1_save_type is None:
                shared_gmm1_save_type = "bf16" if save_shared_gate_up else "none"
            elif shared_gmm1_save_type not in ("bf16", "mxfp8", "none"):
                raise ValueError("shared_gmm1_save_type must be bf16, mxfp8 or none")
            elif not (bf16_training or w8a8_training):
                raise ValueError("shared_gmm1_save_type requires BF16 or W8A8 training")
            elif not save_shared_gate_up and shared_gmm1_save_type != "none":
                raise ValueError("save_shared_gate_up=False conflicts with saving shared GMM1")
            stage_transport = bf16 or mma_type == "fp8xfp8"
            udma_available = stage_transport and hasattr(api._extension(), "training_udma_qps")
            if udma_available:
                ext = api._extension()
                if need_grad:
                    udma_stages = ext.w8a8_default_udma_stages if w8a8_training else ext.bf16_default_udma_stages
                else:
                    # Default inference to ForwardDispatch | ForwardCombine UDMA.
                    # Small-BS Decode callers can explicitly pass forward_dispatch="mte", forward_combine="mte".
                    udma_stages = 3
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
            _check_dimensions(
                api.integer,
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
                max_tokens=16384 if bf16 else 65536,
                check_world=False,
            )
            if type(flexbal_owner_push) is not bool or (flexbal_owner_push and not flexbal):
                raise ValueError("flexbal_owner_push requires FlexBal")
            if type(flexbal_fixed_owner) is not bool or (flexbal_fixed_owner and not flexbal):
                raise ValueError("flexbal_fixed_owner requires FlexBal")
            if type(flexbal_proportional) is not bool or (flexbal_proportional and not flexbal):
                raise ValueError("flexbal_proportional requires FlexBal")
            if type(flexbal_locality_quota) is not bool or (flexbal_locality_quota and not flexbal):
                raise ValueError("flexbal_locality_quota requires FlexBal")
            if flexbal and flexbal_planner == "device":
                flexbal_planner = api.os.environ.get("DEEPEP_MEGAMOE_FLEXBAL_PLANNER", "device")
            if flexbal_planner == "owner_cost" and (
                not flexbal_proportional
                or flexbal_fixed_owner
                or flexbal_locality_quota
                or size != 32
                or num_experts != 256
                or num_topk != 8
                or num_max_tokens_per_rank != 4096
                or ranks_per_node != 8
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
            if flexbal and (not w8a8_training or num_experts // size > 32 or hidden % 256 or intermediate_hidden % 256):
                raise ValueError("FlexBal requires W8A8 training, a supported home layout and H/F aligned to 256")
            if flexbal and max_recv_tokens is None:
                if flexbal_fixed_owner:
                    raise ValueError("FlexBal with flexbal_fixed_owner=True requires explicit max_recv_tokens")
                max_recv_tokens = api._default_flexbal_max_recv_tokens(
                    num_max_tokens_per_rank, num_topk, size, num_experts // size
                )
            if flexbal_cost_ns is not None:
                if not flexbal or size != 8 or flexbal_fixed_owner:
                    raise ValueError("flexbal_cost_ns requires EP8 FlexBal without fixed owner")
                if not isinstance(flexbal_cost_ns, (tuple, list)) or len(flexbal_cost_ns) not in (4, 5):
                    raise ValueError("flexbal_cost_ns requires four or five integer costs in ns")
                placement_cost = tuple(
                    api.integer("flexbal_cost_ns", value, 1 if i == 0 else 0, (1 << 31) - 1)
                    for i, value in enumerate(flexbal_cost_ns)
                )
                if len(placement_cost) == 4:
                    placement_cost += (0,)
            if fuse_shared_and_redispatch:
                if not flexbal or num_shared_experts < 1:
                    raise ValueError(
                        "FlexBal fused shared and redispatch requires at least one W8A8 training shared expert"
                    )
                save_dispatched_x = False
            if shared_weight_quant is None:
                shared_weight_quant = "2d" if (fuse_shared_and_redispatch and shared_precision == "mxfp8") else "1d"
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
            if variable_token_counts and mma_type != "fp8xfp4":
                raise ValueError("Variable token counts require FP8xFP4")
            if route_weight_before_quant and (mma_type != "fp8xfp4" or num_topk > 8):
                raise ValueError("Pre-quantization route weighting requires FP8xFP4 with TopK <= 8")
            if num_experts % size or num_experts // size > (64 if bf16 else 128):
                raise ValueError(f"Experts must divide EP, with at most {64 if bf16 else 128} local experts")
            _check_save_options(need_grad, debug_collectives, save_dispatched_x, gmm1_save_type)
            if route_weight_before_gmm2 is None:
                route_weight_before_gmm2 = bool(need_grad)
            elif type(route_weight_before_gmm2) is not bool:
                raise TypeError("route_weight_before_gmm2 must be bool or None")
            if need_grad and not route_weight_before_gmm2:
                raise ValueError("Training requires route_weight_before_gmm2=True")
            api._check_build_mode(bf16_training, w8a8_training)
            if bf16:
                if max_recv_tokens is None and not need_grad:
                    max_recv_tokens = api._extension()._inference_max_recv_tokens(
                        num_max_tokens_per_rank, size, num_topk, num_experts // size
                    )
                api.integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif w8a8_training:
                if max_recv_tokens is not None:
                    api.integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif save_dispatched_x or need_grad or max_recv_tokens is not None or gmm1_save_type != "bf16":
                raise ValueError("Training and receive-capacity settings require BF16 or W8A8 training")
            if ranks_per_node and size % ranks_per_node:
                raise ValueError("ranks_per_node must divide EP (contiguous node-major ranks)")
            token_qps = api._extension().training_udma_qps() if udma_stages else 0
            udma_qps = token_qps
            if w8a8_training and flexbal and not flexbal_owner_push and udma_stages & 1:
                # ACLSHMEM_MAX_QP_NUM in the pinned Ascend 950 SDK is 56.
                # Preserve every original token QP and use spare IDs for forward weights.
                udma_qps = max(udma_qps, min(2 * udma_qps, 56))
            udma_sparse_lanes = (
                _resolve_megamoe_udma_sparse_lanes(udma_qps, token_qps, world_size=size) if need_grad else 0
            )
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
            shared_gmm1_save_type,
            dispatch_bf16,
            shared_precision,
            udma_stages,
            route_weight_before_quant,
            variable_token_counts,
        )
        if flexbal:
            config += (
                symmetric_weight_layers,
                shared_weight_quant,
                flexbal_proportional,
                flexbal_fixed_owner,
                flexbal_owner_push,
                flexbal_planner,
                flexbal_locality_quota,
                fuse_shared_and_redispatch,
                placement_cost,
            )
        if udma_stages:
            config += (token_qps, udma_qps, udma_sparse_lanes)
        api.collective_check(group, "configuration", error, config)
        ext = api._extension()
        if bf16:
            capacity = _bf16_buffer_size(
                ext,
                num_max_tokens_per_rank,
                hidden,
                intermediate_hidden,
                num_topk,
                size,
                num_experts // size,
                max_recv_tokens,
                need_grad,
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
                capacity = (
                    balance_offset
                    + ext.bf16_balance_buffer_size(size, hidden, intermediate_hidden, home, home, True, 4)
                    + ext.rank_planner_window_size(size, home)
                )
                capacity = (capacity + (1 << 21) - 1) // (1 << 21) * (1 << 21)
        else:
            if not getattr(ext, "quantized_enabled", True):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            if route_weight_before_gmm2:
                capacity = int(
                    ext.w8a8_training_buffer_size(
                        size,
                        num_experts // size,
                        num_max_tokens_per_rank,
                        num_topk,
                        hidden,
                        False,
                    )
                )
            else:
                capacity = int(
                    ext.buffer_size(
                        size,
                        num_experts // size,
                        num_max_tokens_per_rank,
                        num_topk,
                        hidden,
                        route_weight_before_quant or variable_token_counts,
                    )
                )
        self._lock = threading.Lock()
        self._device = torch.device(f"npu:{api.npu_api().current_device()}")
        self._plan = self._plan_bs = None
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
        self.route_weight_before_gmm2 = route_weight_before_gmm2
        self.flexbal = flexbal
        self.save_dispatched_x = save_dispatched_x
        if flexbal:
            self._init_flexbal(
                shared_weight_quant,
                flexbal_proportional,
                flexbal_fixed_owner,
                placement_cost,
                flexbal_owner_push,
                flexbal_planner,
                flexbal_locality_quota,
                fuse_shared_and_redispatch,
                udma_stages,
                save_dispatched_x,
                balance_offset - forward_bytes,
            )
        self._udma_stages = udma_stages
        self.dispatch_rebuilder = None
        self._w8a8_training = w8a8_training
        self._w8a8_forward_bytes = forward_bytes if w8a8_training else 0
        self._w8a8_backward_plan = None
        self.max_recv_tokens = max_recv_tokens
        self._plan_key = None
        self._graph_plans = {}
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        error = None
        self._symmetric_weight_layers = symmetric_weight_layers
        self._symmetric_weight_arena = None
        self._symmetric_weight_range = None
        self._symmetric_weight_slot_epochs = [0] * symmetric_weight_layers
        self._symmetric_weight_slot_ready = [None] * symmetric_weight_layers
        try:
            self.allocate_inputs()
            if symmetric_weight_layers:
                self._allocate_weight_arena(home)
        except Exception as failure:
            error = str(failure)
        # 输入分配失败先通知所有 rank，再进入 SHMEM，避免其他 rank 已在建链等待。
        api.collective_check(group, "input allocation", error)
        self._udma_sparse_lanes = udma_sparse_lanes
        self._launch_udma_stages = _encode_udma_stages_with_sparse(udma_stages, udma_sparse_lanes)
        self._runtime = api._MegaRuntime(
            group,
            capacity,
            timeout,
            bf16=bf16,
            bf16_training=bf16_training,
            w8a8_training=w8a8_training,
            udma_qps=udma_qps,
            udma_sparse_lanes=udma_sparse_lanes,
            ranks_per_node=ranks_per_node,
            udma_token_qps=token_qps,
            debug_collectives=debug_collectives,
            weight_arena=self._symmetric_weight_arena,
        )
        if self._symmetric_weight_arena is not None:
            arena = self._symmetric_weight_arena
            self._symmetric_weight_range = arena.local_address(0, 1), arena.symmetric_address(0, 1), arena.size
        if flexbal:
            self._setup_balance(ext, capacity, balance_offset, size, home)
        if bf16 or flexbal:
            self._runtime.barrier()

    def _init_flexbal(
        self,
        shared_weight_quant,
        flexbal_proportional,
        flexbal_fixed_owner,
        placement_cost,
        flexbal_owner_push,
        flexbal_planner,
        flexbal_locality_quota,
        fuse_shared_and_redispatch,
        udma_stages,
        save_dispatched_x,
        balance_offset,
    ):
        import torch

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
            udma_stages == 31
            and _flexbal_direct_home(self)
            and not save_dispatched_x
            and (self.num_shared_experts == 0 or self.shared_precision == "mxfp8")
        )
        self._mx_shared_weight_planes = {}
        self._weight_stream = torch.npu.Stream(device=self._device)
        self._sequence = self._gradient_epoch = 0
        self._balance_offset = balance_offset

    def _allocate_weight_arena(self, home):
        # W1 and W2 in two orientations plus one E8M0 scale per 32 values.
        self._symmetric_weight_layer_bytes = 6 * home * self.hidden * self.intermediate_hidden * 33 // 32
        physical_device = _physical_device_id(self._device.index, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
        self._symmetric_weight_arena = require_native("MegaMoE")._SymmetricWeightArena(
            self._symmetric_weight_layers * self._symmetric_weight_layer_bytes, physical_device
        )

    def _setup_balance(self, ext, capacity, balance_offset, size, home):
        address = require_native("MegaMoE").megamoe_workspace_address(self._runtime.native)
        error = None
        try:
            self._balance = ext.BalancePlan(
                address,
                capacity,
                balance_offset,
                self._runtime.rank,
                size,
                self.x,
                self.hidden,
                self.intermediate_hidden,
                home,
                home,
                True,
                4,
            )
            if self.flexbal_cost_ns is not None:
                self._balance.enable_rank_planner(cost_ns=self.flexbal_cost_ns)
            elif self.flexbal_planner in ("device_v4", "owner_cost") or self.flexbal_locality_quota:
                mode = {"device_v4": 1, "owner_cost": 2}.get(self.flexbal_planner, 0)
                self._balance.enable_rank_planner(
                    planner_mode=mode,
                    locality_quota=self.flexbal_locality_quota,
                    has_shared=self.num_shared_experts > 0,
                )
                self._v4_last_opts = (mode, self.flexbal_locality_quota, True, self.num_shared_experts > 0)
            else:
                self._balance.enable_rank_planner()
        except Exception as failure:
            error = str(failure)
        try:
            collective_check(self.group, "FlexBal window setup", error)
            if self._w8a8_training:
                self._prepare_w8a8_backward(self.x)
        except Exception:
            self.destroy()
            raise

    def _close_balance(self):
        if getattr(self, "_balance", None) is not None:
            self._balance.close()
            self._balance = self.last_plan = None
        self._mx_replica_ready = None
        self._replica_execution_arena = (None, {})
        self._symmetric_weight_range = self._symmetric_weight_arena = None
        self._symmetric_weight_slot_epochs = []
        self._symmetric_weight_slot_ready = []
        self._runtime._weight_arena = None
        if hasattr(self, "_host_plan_cache"):
            self._host_plan_cache.clear()
        if hasattr(self, "_mx_shared_weight_planes"):
            self._mx_shared_weight_planes.clear()
        self._weight_stream = None
        self.dispatch_rebuilder_factory = None
        self._v4_last_opts = None
        self._sequence = self._gradient_epoch = 0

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

        if (
            self._symmetric_weight_arena is None
            or type(slot) is not int
            or not 0 <= slot < self._symmetric_weight_layers
        ):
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
            (
                ((home, h, 2 * f), (home, h // 64, 2 * f, 2)),
                ((home, f, h), (home, f // 64, h, 2)),
            )
            if prepared[0].forward_row_major
            else (
                ((home, 2 * f, h), (home, 2 * f, h // 64, 2)),
                ((home, h, f), (home, h, f // 64, 2)),
            )
        )
        expected_bwd = (
            ((home, h, 2 * f), (home, h, f // 32, 2)),
            ((home, f, h), (home, f, h // 64, 2)),
        )

        def check_pair(pair, shapes, name):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Prepared routed {name} weights must contain (data, scale)")
            for tensor, shape, expected_dtype in zip(pair, shapes, (torch.float8_e4m3fn, torch.float8_e8m0fnu)):
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.device != self._device
                    or tensor.dtype != expected_dtype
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
                fwd_pair,
                bwd_pair,
                stream,
                ready_evt,
                forward_row_major=need_forward and weight.forward_row_major,
                sym_slot=slot,
                sym_epoch=epoch,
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

    def _prepare(self, bs, limit=0.0, save_type=None, experts=None, *, capturing=None):
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        if self.mma_type == "bf16xbf16":
            from ._bf16 import prepare_plan, validate_buffer_inputs

            validate_buffer_inputs(self, bs)
            return prepare_plan(self, bs, limit, save_type)
        if self._w8a8_training:
            return self._prepare_w8a8_training(bs, experts)
        return self._prepare_inference(bs, capturing)

    def _prepare_w8a8_training(self, bs, experts=None):
        # Shared training planes are folded into one physical FFN.
        shared_experts = int(self.num_shared_experts > 0)
        if self.shared_forward is not None:
            shared_experts = 0
        experts = experts if self.flexbal and experts is not None else self.num_experts // self.group.size()
        key = (bs, self.max_recv_tokens, shared_experts)
        if self.flexbal:
            key += (experts,)
        if self._plan_key == key:
            return
        self._create_training_plan(bs, shared_experts, key, experts)

    @staticmethod
    def _stream_is_capturing():
        return bool(getattr(npu_api(), "is_current_stream_capturing", lambda: False)())

    def _prepare_inference(self, bs, capturing):
        if capturing is None:
            capturing = self._stream_is_capturing()
        if self._plan_bs == bs:
            if capturing:
                if self._plan.compute_replay_enabled:
                    raise RuntimeError("Compute replay cannot run during graph capture")
                self._graph_plans[bs] = self._plan
            return
        previous = self._plan
        plan = self._graph_plans.get(bs)
        if plan is None:
            # A captured graph can later write its scratch without going through this method.
            workspace_hint = None
            if previous is not None and self._plan_bs not in self._graph_plans:
                workspace_hint = previous.workspace_tensor
            runtime = self._runtime
            address = self._buffer_api.require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            ext = self._buffer_api._extension()
            plan = ext.Plan(
                self.x[:bs],
                self.intermediate_hidden,
                self.num_topk,
                self.num_experts // self.group.size(),
                self.group.size(),
                self.num_max_tokens_per_rank,
                self.mma_type == "fp8xfp4",
                # W8A8 folds all local shared experts into one physical FFN.
                int(self.num_shared_experts > 0) if self.mma_type == "fp8xfp8" else self.num_shared_experts,
                self.ranks_per_node,
                ext.ffts_config(),
                address,
                runtime.native.capacity,
                -1,
                self.route_weight_before_quant,
                self.variable_token_counts,
                workspace_hint,
                route_weight_before_gmm2=self.route_weight_before_gmm2,
            )
        if previous is not None:
            previous.disable_compute_replay()
        self._plan, self._plan_bs = plan, bs
        if capturing:
            self._graph_plans[bs] = self._plan

    def _create_training_plan(self, bs, shared_experts, key, experts):
        # 只保留当前 BS 的计划，不让不同 BS 的最坏容量 workspace 累积占满 HBM。
        self._plan = self._plan_bs = self._plan_key = None
        runtime = self._runtime
        address = self._buffer_api.require_native("MegaMoE").megamoe_workspace_address(runtime.native)
        ext = self._buffer_api._extension()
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
            address = self._buffer_api.require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            ext = self._buffer_api._extension()
            plan = None
            error = None
            try:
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
                )
            except (TypeError, ValueError, RuntimeError) as failure:
                error = str(failure)
            self._buffer_api.collective_check(self.group, "W8A8 backward plan", error)
            self._w8a8_backward_plan = plan
        return self._w8a8_backward_plan

    def retain_prepared_plan(self):
        """Keep a prepared quantized plan alive for graph replay on its work stream."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Prepare a quantized MegaMoE plan before retaining it")
            self._graph_plans[self._plan_bs] = self._plan

    def enable_compute_replay(self):
        """Replay local expert compute using a priming forward's dispatch data."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a quantized plan and a priming forward")
            if self._stream_is_capturing():
                raise RuntimeError("Compute replay cannot be enabled during graph capture")
            self._buffer_api._check_build_mode(bf16_training=False, w8a8_training=False)
            self._plan.enable_compute_replay()

    def disable_compute_replay(self):
        """Restore complete forwards and require a new one before re-enabling replay."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a prepared quantized plan")
            self._buffer_api._check_build_mode(bf16_training=False, w8a8_training=False)
            self._plan.disable_compute_replay()

    def validate_inputs(self, bs: int, *, x: Tensor | None = None) -> None:
        """Collective, synchronizing routing scan. Run after filling inputs, outside timing."""
        self._reject_frozen()
        if not self._w8a8_training:
            return super().validate_inputs(bs, x=x)
        api = self._buffer_api
        from ._w8a8 import validate_inputs

        error = None
        try:
            self._runtime.ensure_alive()
            api.integer("BS", bs, 1, self.num_max_tokens_per_rank)
            value = self.x[:bs] if x is None else x
            ids, p = self.topk_idx[:bs], self.topk_weights[:bs]
            validate_inputs(self, bs, value, ids, p)
            api.check_routing(ids.cpu().tolist(), p.detach().cpu().tolist(), self.num_experts, self.num_topk)
        except (ValueError, RuntimeError, TypeError) as failure:
            error = str(failure)
        api.collective_check(self.group, "input preflight", error, bs)

    def _release_local(self):
        if getattr(self, "flexbal", False):
            self._close_balance()
        self._plan = self._plan_bs = self._plan_key = None
        self._w8a8_backward_plan = None
        self._graph_plans.clear()
        self._symmetric_weight_arena = self._symmetric_weight_range = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None


class TrainingAPI:
    """Route each entry through its own module, including framework overrides."""

    def __init__(self, api, *, flexbal):
        self.api = api
        self.flexbal = flexbal

    def mega_moe(
        self,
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
        weight_grad_dtype=None,
        weight_grad_out=None,
        shared_x=None,
        shared_out=None,
    ):
        """Explicit-input convenience API; prefer fp8_fp4_mega_moe for DeepGEMM-style use.

        x: BF16 [B,H], or (FP8 E4M3 [B,H], E8M0 [B,H/32]).
        FP8 is copied into the original communication record, never dequantized/requantized.
        With an FP8xFP8 training buffer, x and the original weights are BF16.
        The weight gradient options follow fp8_fp4_mega_moe.
        """
        return self.api._run(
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

    def _run(
        self,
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
        weight_grad_dtype=None,
        weight_grad_out=None,
        shared_x=None,
        shared_out=None,
    ):
        import torch

        if not isinstance(sym_buffer, self.api.SymmBuffer):
            raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
        if sym_buffer._w8a8_training:
            run, options = self.api._training_entry(sym_buffer, shared_x, shared_out)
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
                **options,
            )
        raise TypeError("Expected a W8A8 training buffer")

    def prepare_shared_w8a8_weights(self, l1: PreparedW8A8Weight, l2: PreparedW8A8Weight) -> PreparedSharedW8A8Weights:
        """Pack framework-quantized shared weights once per weight version.

        Pass the routed format with one expert. W1 [1,2F,H]/[1,H,2F] and
        W2 [1,H,F]/[1,F,H] can both be given in the reverse order. Each direction has
        contiguous E4M3 values and E8M0 scales of shape [1,N,K/64,2]. Scales
        may come from 32x32 weight tiles or independent K-axis groups in
        each orientation. The helper waits on producer events and preserves the
        original W1 dgrad [H,2F] storage. Pass the result as prepared_shared_weights.
        With backward_weights_provider, forward can omit both dgrad pairs.
        The backward pack can omit both forward pairs unless Gate/Up must be
        recomputed, in which case include the forward W1 pair as well.
        """
        from ._w8a8 import prepare_shared_weights

        return prepare_shared_weights(l1, l2)

    def fp8_fp4_mega_moe(
        self,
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
        prepared_weights: tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None = None,
        prepared_shared_weights: PreparedSharedW8A8Weights | None = None,
        backward_weights_provider: BackwardWeightsProvider | None = None,
        weight_grad_dtype: dtype | None = None,
        weight_grad_out: tuple[Tensor, ...] | None = None,
        shared_x: Tensor | None = None,
        shared_out: Tensor | None = None,
    ):
        """Write BF16 y in place, return None; accumulate stats if supplied.

        Positional parameters follow DeepGEMM. Ascend-only keyword extensions:
        x is optional BF16 [BS,H] (quantized internally, NOT BF16 GEMM);
        timer is a fresh buffer.allocate_timer() for a separate diagnostic call.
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
        if recipe != (1, 1, 32) or activation != "swiglu" or fast_math is not True:
            raise NotImplementedError("Beta supports recipe=(1,1,32), SwiGLU and default math")
        if not isinstance(sym_buffer, self.api.SymmBuffer):
            raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
        import torch

        sym_buffer._runtime.ensure_alive()
        if y.ndim != 2 or y.dtype != torch.bfloat16:
            raise ValueError("y must be BF16 [BS,H]")
        bs = y.shape[0]
        if x is not None and (x.dtype != torch.bfloat16 or tuple(x.shape) != (bs, sym_buffer.hidden)):
            raise ValueError("x override must be BF16 [BS,H]; omit x for buffered FP8 input")
        if sym_buffer._w8a8_training:
            run, options = self.api._training_entry(sym_buffer, shared_x, shared_out)
            if timer is not None:
                raise ValueError("Use TimerCapture for W8A8 training")
            ids, p = sym_buffer.topk_idx, sym_buffer.topk_weights
            # Identity slices add a full-buffer clear and copy in SliceBackward
            # for both dX and dP. Short batches still need the zero-padded gradient.
            if x is None:
                x = sym_buffer.x
                if x.shape[0] != bs:
                    x = x[:bs]
            if sym_buffer.flexbal:
                options["return_counts"] = False
            result = run(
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
                **options,
            )
            return result if shared_x is not None or shared_out is not None else None
        raise TypeError("Expected a W8A8 training buffer")


def _training_entry(buffer, shared_x, shared_out):
    if buffer.flexbal:
        from ._w8a8_flexbal import run

        return run, {"shared_x": shared_x, "shared_out": shared_out}
    from ._w8a8 import run

    return run, {"shared_x": shared_x, "shared_out": shared_out}


def prepare_w8a8_weights(
    l1_weights: Tensor,
    l2_weights: Tensor,
    *,
    weight_quant: str = "2d",
    phase: Literal["both", "forward", "backward", "backward_recompute"] = "both",
    sym_buffer: SymmBuffer | None = None,
    symmetric_layer: int | None = None,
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

    def finish(routed):
        if shared_weights is None:
            return routed
        from ._w8a8_flexbal import prepare_shared_weights

        return prepare_shared_weights(routed, shared_weights, l1_weights.device, phase=phase)

    if sym_buffer is None and symmetric_layer is None:
        return finish(prepare_weights(l1_weights, l2_weights, weight_quant, phase=phase))
    if (
        not isinstance(sym_buffer, W8A8Buffer)
        or type(symmetric_layer) is not int
        or not 0 <= symmetric_layer < sym_buffer._symmetric_weight_layers
    ):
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
            l1_weights,
            l2_weights,
            weight_quant,
            allocate=sym_buffer._slot_allocator(symmetric_layer),
            phase=phase,
        )
        sym_buffer._record_symmetric_slot_ready(symmetric_layer, stream, routed[-1].ready)
        routed = tuple(_RegisteredW8A8Weight(*w, sym_slot=symmetric_layer, sym_epoch=epoch) for w in routed)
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
        not isinstance(sym_buffer, W8A8Buffer)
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
    if all(w.forward_pair is not None for w in prepared_weights) or all(
        w.dgrad_pair is not None for w in prepared_weights
    ):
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


def prepare_quantized_w8a8_weights(
    w1: WeightPair,
    w2: WeightPair,
    *,
    expert_kind: Literal["routed", "shared"],
    phase: Literal["forward", "backward", "backward_recompute"],
    forward_w1: WeightPair | None = None,
) -> tuple[PreparedW8A8Weight, PreparedW8A8Weight] | PreparedSharedW8A8Weights:
    """Consume one expert group's already quantized (E4M3 data, E8M0 scale) pairs.

    Routed W1/W2 use [E,H,2F] / [E,F,H] with column scales for forward,
    row scales for backward. Shared W1/W2 use [1,2F,H] / [1,H,F] with
    row scales for forward, column scales for backward. For [E,R,C] data,
    row scales are [E,R,C/64,2] and column scales are [E,R/64,C,2].
    All inputs must be contiguous. Shared dgrad is packed on the current
    stream. The other operands borrow their input storage.

    Call on the producer stream after all inputs are ready. Pass the results
    as prepared_weights and prepared_shared_weights for forward. Return
    (routed, shared) from backward_weights_provider for the same parameter
    version. Only backward_recompute takes an extra forward_w1 pair, in
    forward layout. Do not overwrite borrowed storage while it is in use.
    """
    from ._w8a8 import prepare_quantized_weights

    return prepare_quantized_weights(w1, w2, expert_kind, phase, forward_w1)


_calls = TrainingAPI(sys.modules[__name__], flexbal=True)
mega_moe = _calls.mega_moe
_run = _calls._run
prepare_shared_w8a8_weights = _calls.prepare_shared_w8a8_weights
fp8_fp4_mega_moe = _calls.fp8_fp4_mega_moe
