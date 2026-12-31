# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""FlexBal training path for the shared W8A8 kernels."""

import math
from weakref import ref

import torch
from torch.autograd.function import once_differentiable

from .api import _extension, _routed_weight_layout
from ._w8a8_api import _flexbal_direct_home
from ._gate_up import callback_gate_up, finish_shared_forward, shared_buffer, start_shared_forward
from .validation import resolve_weight_grad_dtype, training_clamp, validate_flexbal_outputs
from ._w8a8 import (
    PreparedSharedW8A8Weights,
    PreparedW8A8Weight,
    _block_quant,
    _canonical_shared_weights,
    _check_routed_forward_pair,
    _ordered_pairs,
    _pack_shared_dgrad,
    _quantize as _quantize,
    _saved_gate_up_planes,
    _shared_operand,
    _validate_rebuilt_dispatch,
    _validate_weight_grad_out,
    quantize_dispatched_x as quantize_dispatched_x,
    validate_inputs,
    validate_shared,
)


def _shared_block_operand(value):
    q, scale, _ = _block_quant(value.reshape(-1, value.shape[-1]))
    return q, scale.view(torch.uint8).flatten(1)


def _shared_dgrad_from_blocks(first, second):
    if len(first) == 2:
        # Megatron already stores the two dgrad matrices in consumer order.
        return tuple(t for q, scale in (first, second) for t in (q, scale.view(torch.uint8).view(q.shape[0], -1)))
    q1, _, st1 = first
    q2, _, st2 = second
    return _pack_shared_dgrad(q1, st1, q2, st2)


class _PreparedSharedWeights:
    """Explicit snapshot owned by the result of prepare_w8a8_weights."""

    def __init__(self, weights, forward, dgrad, stream):
        self.weights = weights
        self.versions = tuple(t._version for t in weights)
        self.forward = forward
        self.dgrad = dgrad
        self.stream = stream
        self.ready = stream.record_event()

    def validate(self, w1, w2):
        if any(
            expected is not actual or version != actual._version
            for expected, actual, version in zip(self.weights, (w1, w2), self.versions)
        ):
            raise ValueError("Shared weights changed after prepare_w8a8_weights")


class _PreparedWeightsWithShared(tuple):
    def __new__(cls, routed, shared):
        result = super().__new__(cls, routed)
        result.shared = shared
        return result


def _prepare_shared_planes(w1, w2):
    megatron, _ = _routed_weight_layout(w1, w2)
    if megatron:
        blocks = tuple(_block_quant(weight[0]) for weight in (w1, w2))
        forward = tuple(t for q, _, scale in blocks for t in (q, scale.view(torch.uint8)))
        return forward, tuple((q, scale) for q, scale, _ in blocks)
    native = getattr(_extension(), "quantize_shared_w8a8_2d", None)
    if native is not None:
        forward, first, second = native(w1.contiguous(), w2.contiguous())
        return tuple(forward), (tuple(first), tuple(second))
    blocks = tuple(_block_quant(value[0]) for value in (w1, w2))
    forward = tuple(operand for q, scale, _ in blocks for operand in (q, scale.view(torch.uint8).flatten(1)))
    return forward, blocks


@torch.no_grad()
def prepare_shared_weights(routed, shared, device, *, phase="both"):
    if phase not in ("both", "forward", "backward", "backward_recompute"):
        raise ValueError("phase must be 'both', 'forward', 'backward' or 'backward_recompute'")
    if not isinstance(shared, (tuple, list)) or len(shared) != 2:
        raise ValueError("shared_weights must contain (shared W1, shared W2)")
    w1, w2 = shared
    if any(
        not isinstance(t, torch.Tensor)
        or t.device != device
        or t.dtype != torch.bfloat16
        or t.ndim != 3
        or not t.is_contiguous()
        or t.is_inference()
        for t in shared
    ):
        raise ValueError("shared_weights must contain two local contiguous versioned BF16 masters")
    if w1.shape[0] != 1:
        from ._shared_training import fold

        w1, w2 = fold(w1, w2)
    _, (_, h, f) = _routed_weight_layout(w1, w2)
    if min(h, f) <= 0 or h % 64 or f % 64:
        raise ValueError("shared_weights require H and F aligned to 64")
    stream = torch.npu.current_stream(device)
    w1.record_stream(stream)
    w2.record_stream(stream)
    forward, blocks = _prepare_shared_planes(w1, w2)
    fwd = forward if phase in ("both", "forward") else (forward[:2] if phase == "backward_recompute" else ())
    dgrad = () if phase == "forward" else _shared_dgrad_from_blocks(*blocks)
    snapshot = _PreparedSharedWeights(tuple(shared), fwd, dgrad, stream)
    return _PreparedWeightsWithShared(routed, snapshot)


def _shared_w1_transposed(w1, operand=None):
    gate, up = w1[0].chunk(2)
    return (operand or _shared_operand)(torch.cat((gate.T, up.T)))


def _shared_weight_snapshot(owner, weights, backward):
    if any(weight.is_inference() for weight in weights):
        return None, None
    snapshot = tuple((weight._version, weight.data_ptr()) for weight in weights)
    cached = owner._mx_shared_weight_planes.get(backward)
    if cached is not None:
        sources, saved_snapshot, _, _, _ = cached
        if snapshot == saved_snapshot and all(source() is weight for source, weight in zip(sources, weights)):
            return snapshot, cached
    return snapshot, None


def _shared_weight_planes(owner, w1, w2, *, cacheable, backward=False):
    weights = (w1, w2)
    cacheable = cacheable and not getattr(owner, "_w8a8_standalone", False)
    snapshot, cached = _shared_weight_snapshot(owner, weights, backward) if cacheable else (None, None)
    if cached is not None:
        _, _, planes, producer, ready = cached
        stream = torch.npu.current_stream(w1.device)
        if stream != producer:
            stream.wait_event(ready)
            for plane in planes:
                plane.record_stream(stream)
        return planes

    w1, w2 = _canonical_shared_weights(w1, w2)
    block_weights = getattr(owner, "_shared_weight_quant", "1d") == "2d"
    operand = _shared_block_operand if block_weights else _shared_operand
    if backward:
        first = _shared_w1_transposed(w1, operand) if block_weights else _shared_w1_transposed(w1)
        planes = (*first, *operand(w2[0].T))
    else:
        planes = (*operand(w1), *operand(w2))
    if snapshot is not None:
        # The two layouts are immutable snapshots with separate readiness events.
        stream = torch.npu.current_stream(w1.device)
        owner._mx_shared_weight_planes[backward] = (
            tuple(ref(weight) for weight in weights),
            snapshot,
            planes,
            stream,
            stream.record_event(),
        )
    return planes


def _require_symmetric_weights(
    buffer,
    prepared,
    *,
    need_forward=True,
    need_dgrad=True,
    allow_unregistered=False,
):
    """Return the live slot and verified forward addresses for this phase."""
    if prepared is not None and len(prepared) == 2:
        forward_pairs = tuple(w.forward_pair for w in prepared) if need_forward else ()
        dgrad_pairs = tuple(w.dgrad_pair for w in prepared) if need_dgrad else ()
        pairs = (*forward_pairs, *dgrad_pairs)
        if pairs and all(pair is not None and len(pair) == 2 for pair in pairs):
            planes = tuple(tensor for pair in pairs for tensor in pair)
            addresses = buffer._symmetric_weight_addresses(planes)
            if not addresses and allow_unregistered:
                return None, ()
            if addresses:
                _, base, _ = buffer._symmetric_weight_range
                stride = buffer._symmetric_weight_layer_bytes
                slot = int((addresses[0] - base) // stride)
                if all(
                    slot * stride <= addr - base <= (slot + 1) * stride - t.nbytes for addr, t in zip(addresses, planes)
                ):
                    check_epoch = getattr(buffer, "_check_symmetric_slot_epoch", None)
                    for weight in prepared:
                        weight_slot = getattr(weight, "_sym_slot", None)
                        epoch = getattr(weight, "_sym_epoch", None)
                        if weight_slot is not None and weight_slot != slot:
                            raise ValueError(
                                f"Registered weight snapshot slot {weight_slot} does not match arena slot {slot}"
                            )
                        if epoch is not None and check_epoch is not None:
                            check_epoch(slot, epoch, "execution")
                    return slot, addresses[:4] if need_forward else ()
    raise ValueError(
        "FlexBal requires registered forward and dgrad weights in one layer slot. "
        "Use prepare_w8a8_weights(..., sym_buffer=buffer, symmetric_layer=layer_id)"
    )


def _physical_weight_planes(
    owner, mapping, q1, q2, *, owner_push=False, direct_home=False, backward=False, symmetric_weights=()
):
    balance = owner._balance
    home = q1[0].shape[0]
    ready_shape = (2, 2 * home, balance.aic_workers, 16)
    ready = getattr(owner, "_mx_replica_ready", None)
    if ready is None:
        ready = mapping.new_empty(ready_shape)
        owner._mx_replica_ready = ready
    inputs = (*q1, *q2)
    shapes = tuple((2 * home, *value.shape[1:]) for value in inputs)
    staged_udma_pull = direct_home and not owner_push and getattr(owner, "_p1_udma_replica_pipeline", False)
    # The caller stream is serialized across launches. Every call overwrites
    # the slots it executes, with new readiness lines and no residency tags.
    compact = direct_home and not owner_push and (not backward or staged_udma_pull)
    if compact:
        shapes = tuple(value.shape for value in inputs)
    # GMM1 recompute saves the invocation's physical (or guest-only) W1 in autograd.
    # Allocate W1/S1 independently so retaining it does not pin W2/S2 or get overwritten.
    save_for_recompute = not backward and getattr(owner, "gmm1_save_type", "bf16") == "none"

    def alloc_group(sub_shapes, sub_inputs, persistent):
        sub_key = tuple((tuple(shape), value.dtype) for shape, value in zip(sub_shapes, sub_inputs))
        arena, views = getattr(owner, "_replica_execution_arena", (None, {})) if persistent else (None, {})
        group = views.get(sub_key)
        if group is not None:
            return group
        sizes = tuple(math.prod(shape) * value.element_size() for shape, value in zip(sub_shapes, sub_inputs))
        strides = tuple((size + 511) // 512 * 512 for size in sizes)
        required = sum(strides)
        with torch.inference_mode(False):
            if arena is None or arena.numel() < required:
                arena, views = sub_inputs[0].new_empty((required,), dtype=torch.uint8), {}
            group = []
            offset = 0
            for shape, value, size, stride in zip(sub_shapes, sub_inputs, sizes, strides):
                group.append(arena[offset : offset + size].view(value.dtype).view(shape))
                offset += stride
            group = tuple(group)
            if persistent:
                views[sub_key] = group
                owner._replica_execution_arena = arena, views
        return group

    if save_for_recompute:
        planes = alloc_group(shapes[:2], inputs[:2], False) + alloc_group(shapes[2:], inputs[2:], True)
    else:
        planes = alloc_group(shapes, inputs, True)
    if not direct_home:
        for result, source in zip(planes, inputs):
            result[:home].view(torch.uint8).copy_(source.view(torch.uint8))
    descriptor = balance.make_forward_descriptor(mapping, ready, owner_push, staged_udma_pull, symmetric_weights)
    return planes[:2], planes[2:], (descriptor, ready)


def _execution_weights(owner, q1, q2, placement, allocations, *, owner_push=False, direct_home=False, backward=False):
    if placement is None or not placement.uses_physical:
        allocations.remember((*q1, *q2))
        return q1, q2, ()
    # A saved tensor hook may unpack new dgrad storage. Always validate
    # those live addresses, even when the forward used direct home weights.
    symmetric_weights = None if backward else getattr(placement, "_forward_addresses", None)
    if symmetric_weights is None:
        symmetric_weights = owner._symmetric_weight_addresses((*q1, *q2))
    else:
        del placement._forward_addresses
    if not symmetric_weights:
        raise ValueError("FlexBal requires registered MXFP8 weights")
    first, second, replica = _physical_weight_planes(
        owner,
        placement.mapping,
        q1,
        q2,
        owner_push=owner_push,
        direct_home=direct_home,
        backward=backward,
        symmetric_weights=symmetric_weights,
    )
    caller = torch.npu.current_stream()
    # The four views share one backing allocation across caller streams.
    first[0].record_stream(caller)
    allocations.remember((first[0], replica[1]))
    return first, second, replica


def _launch_forward(
    owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, placement=None, prepared=None
):
    allocations = _extension()._StreamAllocations()
    rank_launch = getattr(placement, "rank_launch", ())
    if prepared is not None:
        caller = torch.npu.current_stream(x.device)
        for operand in prepared:
            if not rank_launch:
                if caller != operand.stream:
                    caller.wait_event(operand.ready)
                for value in operand.forward_pair:
                    value.record_stream(caller)
        q1, q2 = (operand.forward_pair for operand in prepared)
    else:
        legacy, _ = _routed_weight_layout(w1, w2)
        if legacy:
            w1, w2 = w1.transpose(-1, -2), w2.transpose(-1, -2)
        q1, q2 = _block_quant(w1)[:2], _block_quant(w2)[:2]
    direct_home = placement is not None and placement.uses_physical and _flexbal_direct_home(owner)
    home_q1 = q1
    home = (*q1, *q2) if direct_home else ()
    q1, q2, replica = _execution_weights(
        owner,
        q1,
        q2,
        placement,
        allocations,
        owner_push=owner.flexbal_owner_push,
        direct_home=direct_home,
    )
    state = owner._plan.training_forward(
        x,
        ids,
        p,
        q1[0],
        q2[0],
        q1[1],
        q2[1],
        out,
        limit,
        save_gate_up,
        save_dispatch,
        capture,
        p.dtype == torch.float32,
        allocations,
        shared,
        owner.dispatch_bf16,
        getattr(owner, "_launch_udma_stages", owner._udma_stages),
        replica[0] if replica else None,
        home,
        *rank_launch,
    )
    if rank_launch:
        placement.rank_launch = ()
    w1_saved = (*q1, *home_q1) if (direct_home and save_gate_up == "none") else q1
    return state, w1_saved, allocations


def _provided_flexbal_weights(ctx, owner, device, sw1, sw2, recompute_shared):
    # Resolve per graph outside owner._lock so providers may prepare into owner's slot.
    result = ctx.backward_weights_provider()
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise ValueError("backward_weights_provider must return (routed, shared)")
    routed, shared = result
    bundled = getattr(routed, "shared", None)
    if bundled is not None:
        if shared is not None:
            raise ValueError("Supply shared weights in either prepared_weights or prepared_shared_weights")
        if sw1 is not None and sw2 is not None:
            bundled.validate(sw1, sw2)
        shared = bundled
    if routed is None:
        raise ValueError("FlexBal backward_weights_provider must return registered routed weights")
    if (shared is not None) != ctx.has_prepared_shared:
        raise ValueError("backward_weights_provider must match the prepared weight groups used in forward")
    if (
        not isinstance(routed, (tuple, list))
        or len(routed) != 2
        or not all(isinstance(w, PreparedW8A8Weight) for w in routed)
    ):
        raise ValueError("backward_weights_provider requires both routed dgrad pairs")
    routed = _ordered_pairs(routed)
    if any(w.dgrad_pair is None or len(w.dgrad_pair) != 2 for w in routed):
        raise ValueError("backward_weights_provider requires both routed dgrad pairs")
    e = owner.num_experts // owner._runtime.world_size
    h, f = owner.hidden, owner.intermediate_hidden
    expected_dgrad = (
        ((e, h, 2 * f), (e, h, f // 32, 2)),
        ((e, f, h), (e, f, h // 64, 2)),
    )
    for w, (q_shape, s_shape) in zip(routed, expected_dgrad):
        q, scale = w.dgrad_pair
        if (
            not isinstance(q, torch.Tensor)
            or not isinstance(scale, torch.Tensor)
            or q.device != device
            or scale.device != device
            or q.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float8_e8m0fnu
            or tuple(q.shape) != q_shape
            or tuple(scale.shape) != s_shape
            or not q.is_contiguous()
            or not scale.is_contiguous()
        ):
            raise ValueError("Provided routed dgrad weights must match the local layer shape, dtype and device")
    bwd_slot, _ = _require_symmetric_weights(
        owner,
        routed,
        need_forward=False,
        allow_unregistered=True,
    )
    needs_stage = bwd_slot is None
    if needs_stage:
        bwd_slot = 0
    if shared is not None:
        if not isinstance(shared, (PreparedSharedW8A8Weights, _PreparedSharedWeights)) or len(shared.dgrad) != 4:
            raise ValueError("backward_weights_provider requires both packed shared dgrad pairs")
        if recompute_shared and len(shared.forward) < 2:
            raise ValueError("backward_weights_provider requires forward shared W1 for Gate/Up recompute")
    return routed, bwd_slot, shared, needs_stage


class W8A8Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        owner,
        limit,
        x,
        ids,
        p,
        w1,
        w2,
        out,
        sw1,
        sw2,
        placement=None,
        sequence=0,
        prepared=None,
        weight_grad_dtype=torch.float32,
        weight_grad_out=(),
        backward_weights_provider=None,
        weight_slot=None,
        *extra,
    ):
        ctx.placement, ctx.sequence = placement, sequence
        ctx.weight_grad_dtype = weight_grad_dtype
        ctx.weight_grad_out = weight_grad_out
        ctx.extended = bool(extra)
        ctx.separate = bool(extra and extra[0] is not None)
        ctx.restore = extra[2] if extra else None
        sx = extra[0] if ctx.separate else x
        ctx.legacy_weights, _ = _routed_weight_layout(w1, w2)
        ctx.rebuild_dispatch = None if owner.save_dispatched_x else owner.dispatch_rebuilder
        factory = getattr(owner, "dispatch_rebuilder_factory", None)
        if not owner.save_dispatched_x and factory is not None:
            ctx.rebuild_dispatch = factory(ids, w1.shape[0] * (2 if placement and placement.uses_physical else 1))
        replay_x = not owner.save_dispatched_x and ctx.rebuild_dispatch is None
        capture = getattr(owner, "_timer_capture", None)
        ctx.capture = capture
        if capture is not None:
            capture.claim()
        recompute = owner.gmm1_save_type == "none"
        external_forward = getattr(owner, "shared_forward", None)
        finish_forward = None
        if sw1 is not None and external_forward is not None:
            finish_forward = start_shared_forward(external_forward, x, sw1, sw2, owner.save_shared_gate_up, limit)
        shared = (
            ()
            if sw1 is None or finish_forward is not None
            else _shared_forward_inputs(sx, sw1, sw2, owner, placement, owner.shared_gmm1_save_type, limit)
        )
        if ctx.separate:
            shared = _separate_forward(shared, extra[1])
        ctx.shared_backward = getattr(owner, "shared_backward", None)
        ctx.shared_mx = sw1 is not None and owner.shared_precision == "mxfp8"
        shared_z = shared[3] if shared and owner.save_shared_gate_up else None
        state, w1_forward, allocations = _launch_forward(
            owner,
            x,
            ids,
            p,
            w1,
            w2,
            out,
            limit,
            owner.gmm1_save_type,
            owner.save_dispatched_x,
            capture is not None,
            shared,
            placement,
            prepared,
        )
        if recompute and backward_weights_provider is not None and weight_slot is not None:
            if not (placement is not None and placement.uses_physical):
                # A bypassed plan must snapshot W1 before slot 0 can be restaged.
                w1_forward = tuple(t.view(torch.uint8).clone().view(t.dtype) for t in w1_forward)
                allocations.remember(w1_forward)
            elif len(w1_forward) == 4:
                # Guest slots in w1_forward[:2] are freshly allocated per call;
                # snapshot direct home W1/S1 before slot 0 can be restaged.
                home_snap = tuple(t.view(torch.uint8).clone().view(t.dtype) for t in w1_forward[2:])
                w1_forward = (*w1_forward[:2], *home_snap)
                allocations.remember(home_snap)
        if weight_slot is not None and hasattr(owner, "_mark_symmetric_slot_used"):
            owner._mark_symmetric_slot_used(weight_slot, torch.npu.current_stream(x.device))
        prepared_shared = getattr(placement, "prepared_shared", None)
        ctx.backward_weights_provider = backward_weights_provider
        ctx.has_prepared_shared = prepared_shared is not None
        shared_dgrad = ()
        shared_w1 = ()
        ctx.has_shared_w1 = False
        ctx.shared_dgrad_ready = None
        if prepared_shared is not None:
            placement.prepared_shared = None
            if backward_weights_provider is None:
                shared_dgrad = prepared_shared.dgrad
                shared_w1 = prepared_shared.forward[:2] if shared_z is None else ()
                ctx.has_shared_w1 = bool(shared_w1)
                ctx.shared_dgrad_ready = prepared_shared.ready
        blocks = getattr(placement, "shared_blocks", None)
        if blocks is not None:
            placement.shared_blocks = None
            with torch.npu.stream(owner._weight_stream):
                shared_dgrad = _shared_dgrad_from_blocks(*blocks)
                ctx.shared_dgrad_ready = owner._weight_stream.record_event()
        if placement is not None:
            placement.physical_counts = state.counts
        if finish_forward is not None:
            shared_z = finish_shared_forward(
                finish_forward, out, sw2.numel() // x.shape[-1], owner.shared_gmm1_save_type, limit
            )
        if capture is not None:
            capture.forward = state.timer
        if placement is not None and placement.uses_physical:
            offsets = state.offsets
        else:
            offsets = torch.cat((state.counts.new_zeros(1), state.counts.cumsum(0, dtype=torch.int32)))
        ctx.dispatch_bf16 = owner.dispatch_bf16
        ctx.source_replay = replay_x
        routes = state.routes
        buffers = [routes, offsets]
        dispatch = state.dispatch if owner.save_dispatched_x else (x if replay_x else None)
        scales = state.scales if owner.save_dispatched_x else None
        token = ts = None
        if not replay_x:
            layout = state.counts if ctx.rebuild_dispatch is not None else offsets[-1:]
            ctx.backward_layout = layout.to("cpu", non_blocking=True)
            ctx.counts_ready = torch.npu.current_stream().record_event()
        if owner.save_dispatched_x:
            buffers.extend(t for t in (dispatch, scales, token, ts) if t is not None)
        if shared_z is not None:
            buffers.append(shared_z)
        if not recompute:
            buffers.append(state.gate_up)
        allocations.remember(buffers)
        ctx.allocations = allocations
        ctx.owner, ctx.limit, ctx.recompute, ctx.p_dtype = owner, limit, recompute, p.dtype
        dgrad = (
            (*prepared[0].dgrad_pair, *prepared[1].dgrad_pair)
            if prepared is not None and backward_weights_provider is None
            else ()
        )
        epochs = tuple(getattr(w, "_sym_epoch", None) for w in prepared) if prepared is not None else ()
        ctx.saved_weight_slot = (
            (weight_slot, epochs[0])
            if backward_weights_provider is None
            and epochs
            and epochs[0] is not None
            and all(e == epochs[0] for e in epochs)
            else None
        )
        ctx.save_for_backward(
            w1 if prepared is None else None,
            w2 if prepared is None else None,
            dispatch,
            scales,
            token,
            ts,
            routes,
            offsets,
            sx if ctx.separate or (sw1 is not None and not replay_x) else None,
            sw1,
            sw2,
            shared_z,
            *dgrad,
            *(w1_forward if recompute else (state.gate_up,)),
            *shared_w1,
            *shared_dgrad,
        )
        ctx.mark_non_differentiable(state.counts)
        ctx.set_materialize_grads(False)  # Backward never reads the counts gradient.
        if ctx.separate:
            ctx.set_materialize_grads(True)
            ctx.mark_dirty(out, extra[1])
            return out, state.counts, extra[1]
        ctx.mark_dirty(out)
        return out, state.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None, shared_dy=None):
        w1, w2, dispatch, scales, token, ts, routes, offsets, shared_x, sw1, sw2, shared_z, *saved = ctx.saved_tensors
        shared_dgrad = ()
        if ctx.shared_dgrad_ready is not None:
            saved, shared_dgrad = saved[:-4], saved[-4:]
        shared_w1 = ()
        if ctx.has_shared_w1:
            saved, shared_w1 = saved[:-2], saved[-2:]
        owner = ctx.owner
        provided_routed = provided_shared = None
        bwd_slot = None
        needs_bwd_stage = False
        if ctx.backward_weights_provider is not None:
            recompute_shared = sw1 is not None and shared_z is None
            provided_routed, bwd_slot, provided_shared, needs_bwd_stage = _provided_flexbal_weights(
                ctx, owner, dy.device, sw1, sw2, recompute_shared
            )
            weights = (*provided_routed[0].dgrad_pair, *provided_routed[1].dgrad_pair)
        elif w1 is None:
            weights, saved = saved[:4], saved[4:]
        capture = ctx.capture
        runtime = owner._runtime
        placement = ctx.placement
        physical = placement is not None and placement.uses_physical
        destinations = ctx.weight_grad_out
        shared_destinations = destinations[2:]
        # The packed guest plane, its ready flags and the owner's queue must
        # use the same orientation on the entire EP group. Keep the canonical
        # path for layouts without complete 256x256 producer tiles.
        direct_dw = (
            ctx.legacy_weights
            and physical
            and ctx.weight_grad_dtype == torch.float32
            and owner.hidden % 256 == 0
            and owner.intermediate_hidden % 256 == 0
        )
        transpose_output = ctx.legacy_weights and physical and not direct_dw
        routed_destinations = () if transpose_output else destinations[:2]
        with owner._lock:
            runtime.ensure_alive()
            caller = runtime.use_caller_stream()
            active_slot = None
            if provided_routed is not None:
                if needs_bwd_stage:
                    provided_routed = owner._stage_symmetric_weights(
                        provided_routed, slot=0, need_forward=False, need_dgrad=True, caller_stream=caller
                    )
                    weights = (*provided_routed[0].dgrad_pair, *provided_routed[1].dgrad_pair)
                    active_slot = 0
                else:
                    active_slot = bwd_slot
                    check_epoch = getattr(owner, "_check_symmetric_slot_epoch", None)
                    for weight in provided_routed:
                        w_epoch = getattr(weight, "_sym_epoch", None)
                        if w_epoch is not None and check_epoch is not None:
                            check_epoch(bwd_slot, w_epoch, "backward")
                        if caller != weight.stream:
                            caller.wait_event(weight.ready)
                        for tensor in weight.dgrad_pair:
                            tensor.record_stream(caller)
            elif ctx.saved_weight_slot is not None:
                active_slot, epoch = ctx.saved_weight_slot
                if hasattr(owner, "_check_symmetric_slot_epoch"):
                    owner._check_symmetric_slot_epoch(active_slot, epoch, "backward")
            replica_pipeline = not owner._udma_stages or (
                owner._p1_udma_replica_pipeline and w1 is None and dy.shape[0] % 64 == 0
            )
            shared_fast_ok = (
                (ctx.shared_mx and owner.fuse_shared_and_redispatch and ctx.shared_backward is None)
                if getattr(owner, "num_shared_experts", 1) > 0
                else (sw1 is None and ctx.shared_backward is None)
            )
            flexbal_fast_path = bool(
                physical
                and shared_fast_ok
                and ctx.source_replay
                and not ctx.dispatch_bf16
                and replica_pipeline
                and w1 is None
            )
            source = dispatch if shared_x is None else shared_x
            finish_shared = None
            if sw1 is not None and ctx.shared_backward is not None:
                external_z = callback_gate_up(shared_z, source.shape[0], ctx.limit)
                finish_shared = ctx.shared_backward(source, sw1, sw2, external_z, dy, ctx.limit)
            if ctx.source_replay:
                rows = owner.max_recv_tokens
            else:
                ctx.counts_ready.synchronize()
                if ctx.rebuild_dispatch is not None:
                    counts = ctx.backward_layout.tolist()
                    rows = sum(counts)
                else:
                    rows = int(ctx.backward_layout.item())
            maps = routes[:rows]
            # Keep the compact MXFP8 descriptor for the FlexBal kernel. BF16
            # uses separate views into the two capacity-strided raw planes.
            if not ctx.recompute and saved[0].dtype == torch.bfloat16:
                saved = _saved_gate_up_planes(saved[0], rows, owner.intermediate_hidden, ctx.limit)
            token_pair = () if token is None else (token, ts)
            if ctx.rebuild_dispatch is not None:
                padded_rows = sum((n + 63) // 64 * 64 for n in counts)
                rebuilt = ctx.rebuild_dispatch()
                if ctx.dispatch_bf16 and isinstance(rebuilt, (tuple, list)) and len(rebuilt) == 3:
                    raise ValueError("dispatch_bf16 requires raw BF16 X or a directly quantized token-axis X")
                dispatch, scales, token_pair, p = _validate_rebuilt_dispatch(
                    rebuilt, owner, rows, padded_rows, ctx.p_dtype, ctx.recompute
                )
            else:
                if flexbal_fast_path:
                    p = dy.new_empty((0,), dtype=ctx.p_dtype)
                else:
                    p = maps[:, 3].contiguous().view(torch.float32).to(ctx.p_dtype)
                if dispatch is None:
                    dispatch = token
                elif not ctx.source_replay:
                    dispatch = dispatch[:rows]
                    if scales is not None:
                        scales = scales[:rows]
            plan = owner._prepare_w8a8_backward(dy)
            contiguous_dy = dy.contiguous()
            if contiguous_dy is not dy:
                dy.record_stream(caller)
                ctx.allocations.remember((contiguous_dy,))
            if w1 is not None:
                w1.record_stream(caller)
                w2.record_stream(caller)
                dgrad_w1, dgrad_w2 = (w1, w2) if ctx.legacy_weights else (w1.transpose(-1, -2), w2.transpose(-1, -2))
                weights = (*_block_quant(dgrad_w1)[:2], *_block_quant(dgrad_w2)[:2])
            home_weights = weights if physical else ()
            q1, q2, replica = _execution_weights(
                owner,
                weights[:2],
                weights[2:],
                placement,
                ctx.allocations,
                direct_home=bool(home_weights),
                backward=True,
            )
            weights = (*q1, *q2)
            recompute_w1 = saved
            if ctx.recompute and len(saved) == 4:
                recompute_w1 = saved[:2]
                home_weights = (*home_weights, *saved[2:])
            shared = ()
            recompute_shared = sw1 is not None and shared_z is None
            dsw1 = dsw2 = None
            if sw1 is not None and ctx.shared_backward is None:
                if recompute_shared:
                    shared_z = source.new_empty((2, source.shape[0], sw2.numel() // source.shape[-1]))
                if shared_destinations:
                    dsw1, dsw2 = shared_destinations
                else:
                    dsw1 = sw1.new_empty(sw1.shape, dtype=ctx.weight_grad_dtype)
                    dsw2 = sw2.new_empty(sw2.shape, dtype=ctx.weight_grad_dtype)
                shared = (source, sw1, sw2, shared_z, dsw1, dsw2)
                if ctx.shared_mx:
                    if provided_shared is not None:
                        if caller != provided_shared.stream:
                            caller.wait_event(provided_shared.ready)
                        shared_dgrad = provided_shared.dgrad
                        shared_w1 = provided_shared.forward[:2] if recompute_shared else ()
                        for plane in shared_w1:
                            plane.record_stream(caller)
                    elif shared_dgrad:
                        caller.wait_event(ctx.shared_dgrad_ready)
                    if recompute_shared:
                        weight_operand = (
                            _shared_block_operand
                            if getattr(owner, "_shared_weight_quant", "1d") == "2d"
                            else _shared_operand
                        )
                        if not shared_w1:
                            gate_up, _ = _canonical_shared_weights(sw1, sw2)
                            shared_w1 = weight_operand(gate_up)
                    if shared_dgrad:
                        dgrad_planes = shared_dgrad
                        for plane in dgrad_planes:
                            plane.record_stream(caller)
                    else:
                        dgrad_planes = _shared_weight_planes(
                            owner,
                            sw1,
                            sw2,
                            backward=True,
                            cacheable=w1 is None and owner.flexbal and owner.fuse_shared_and_redispatch,
                        )
                    # The fused backward prepares all shared activation planes.
                    # Recompute also needs the forward Gate/Up weight and its scales.
                    if recompute_shared:
                        shared += tuple(shared_w1)
                    shared += tuple(dgrad_planes)
            if capture is not None:
                capture.begin_backward()
            if finish_shared is not None:
                shared_dx, dsw1, dsw2 = finish_shared()
            balance_args = {}
            if physical:
                balance_args = {
                    "balance_map": placement.mapping,
                    "balance_offset": owner._balance_offset,
                    "balance_epoch": owner._gradient_epoch + 1,
                    "replica": replica[0],
                    "home_weights": home_weights,
                }
                balance_args.update(flexbal_fast_path=flexbal_fast_path, route_weights_from_maps=flexbal_fast_path)
            if ctx.separate:
                shared_dx = torch.empty_like(source)
                up = shared_dx if ctx.shared_mx else torch.empty_like(source)
                shared += (shared_dy.contiguous(), shared_dx, up)
            dx, dp, dw1, dw2, timer = plan.backward(
                contiguous_dy,
                p,
                dispatch,
                scales,
                maps,
                offsets,
                () if ctx.recompute else saved,
                (*weights, *recompute_w1) if ctx.recompute else weights,
                ctx.limit,
                capture is not None,
                ctx.allocations,
                shared,
                recompute_shared,
                ctx.source_replay,
                token_pair,
                ctx.dispatch_bf16,
                getattr(owner, "_launch_udma_stages", owner._udma_stages),
                transpose_weight_grad=ctx.legacy_weights and not transpose_output,
                fp32_weight_grad=ctx.weight_grad_dtype == torch.float32,
                weight_grad_out=routed_destinations,
                **balance_args,
            )
            if physical:
                owner._gradient_epoch += 1
            if active_slot is not None and hasattr(owner, "_mark_symmetric_slot_used"):
                owner._mark_symmetric_slot_used(active_slot, caller)
            if routed_destinations or shared_destinations:
                torch.autograd.graph.increment_version((*routed_destinations, *shared_destinations))
            if capture is not None:
                capture.backward = timer
        if ctx.separate and not ctx.shared_mx:
            shared_dx.add_(up)
        if ctx.restore is not None:
            from ._shared_training import restore_grads

            restore_grads(ctx.restore, shared_destinations)
        if finish_shared is not None:
            dx = (dx.float() + shared_dx.float()).to(dx.dtype)
        if transpose_output:
            # Owner reduction writes the canonical tile layout.
            dw1, dw2 = dw1.transpose(-1, -2), dw2.transpose(-1, -2)
            if destinations:
                destinations[0].copy_(dw1)
                destinations[1].copy_(dw2)
            else:
                dw1, dw2 = dw1.contiguous(), dw2.contiguous()
        if destinations:
            dw1 = dw2 = None
        if shared_destinations:
            dsw1 = dsw2 = None
        suffix = (shared_dx if ctx.separate else None, None, None) if ctx.extended else ()
        return None, None, dx, None, dp, dw1, dw2, None, dsw1, dsw2, None, None, None, None, None, None, None, *suffix


def _separate_forward(state, output):
    if len(state) == 8:
        state = (*state[:4], *_shared_operand(state[0]), *state[4:])
    return (*state, output)


def _shared_forward_inputs(x, w1, w2, owner, placement=None, save_type="none", limit=0.0):
    if w1 is None:
        return ()
    state = (x, w1, w2, shared_buffer(x, w2.numel() // x.shape[-1], save_type, limit))
    prepared_shared = getattr(placement, "prepared_shared", None)
    if prepared_shared is not None:
        return state + prepared_shared.forward
    if owner.shared_precision == "mxfp8":
        prepared = getattr(placement, "shared_weight_planes", None)
        if prepared is None:
            state += _shared_weight_planes(owner, w1, w2, cacheable=False)
        else:
            planes, ready = prepared
            placement.shared_weight_planes = None
            caller = torch.npu.current_stream()
            caller.wait_event(ready)
            for tensor in planes:
                tensor.record_stream(caller)
            state += planes
    return state


def run(
    y,
    x,
    ids,
    p,
    w1,
    w2,
    buffer,
    stats,
    activation_clamp,
    sw1=None,
    sw2=None,
    prepared=None,
    *,
    weight_grad_dtype=None,
    weight_grad_out=None,
    return_counts=True,
    prepared_shared=None,
    backward_weights_provider=None,
    shared_x=None,
    shared_out=None,
):
    runtime = buffer._runtime
    with buffer._lock:
        runtime.ensure_alive()
        caller = runtime.use_caller_stream()
        sequence = buffer._sequence
        limit = training_clamp(activation_clamp)
        bs, h, f = y.shape[0], buffer.hidden, buffer.intermediate_hidden
        e = buffer.num_experts // runtime.world_size
        match = validate_inputs(buffer, bs, x, ids, p)
        match(y, (bs, h), (torch.bfloat16,), "y")
        weight_types = (torch.bfloat16,) if prepared is None else (torch.float32, torch.bfloat16)
        legacy, _ = _routed_weight_layout(w1, w2, (e, h, f))
        shapes = ((e, 2 * f, h), (e, h, f))
        for weight, (_, n, k), name in zip((w1, w2), shapes, ("l1_weights", "l2_weights")):
            match(weight, (e, k, n) if legacy else (e, n, k), weight_types, name, contiguous=prepared is None)
        bundled_shared = getattr(prepared, "shared", None)
        if prepared is not None:
            if len(prepared) != 2 or not all(isinstance(w, PreparedW8A8Weight) for w in prepared):
                raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
            if all(w.forward_pair is not None for w in prepared) or all(w.dgrad_pair is not None for w in prepared):
                prepared = _ordered_pairs(prepared)
            for operand, shape in zip(prepared, shapes):
                if operand.forward_row_major:
                    _check_routed_forward_pair(operand, *shape, "Routed weight")
                elif operand.forward_pair is None or tuple(operand.forward_pair[0].shape) != shape:
                    raise ValueError("Prepared routed weights must match the local layer shape and device")
                if operand.forward_pair[0].device != w1.device:
                    raise ValueError("Prepared routed weights must match the local layer shape and device")
        masters = (sw1, sw2)
        extra = ()
        separate = shared_x is not None or shared_out is not None
        if separate or buffer.num_shared_experts > 1:
            from ._shared_training import prepare

            if buffer.shared_forward is not None or buffer.shared_backward is not None:
                raise ValueError("Multiple or separate shared experts require the built-in training path")
            sw1, sw2, weight_grad_out, extra = prepare(
                buffer.num_shared_experts,
                x,
                y,
                sw1,
                sw2,
                shared_x,
                shared_out,
                weight_grad_out,
                prepared=prepared_shared is not None or bundled_shared is not None,
                other=(w1, w2, ids, p, stats),
            )
        shared = validate_shared(buffer, sw1, sw2, match, prepared_shared, extra[0].shape[1] if separate else None)
        if bundled_shared is not None:
            if prepared_shared is not None:
                raise ValueError("Supply shared weights in either prepared_weights or prepared_shared_weights")
            if (
                not shared
                or not buffer.flexbal
                or not buffer.fuse_shared_and_redispatch
                or buffer.shared_precision != "mxfp8"
                or buffer._shared_weight_quant != "2d"
            ):
                raise ValueError("Prepared shared weights require fused FlexBal with native 2D MXFP8 shared weights")
            bundled_shared.validate(*masters)
            if len(bundled_shared.forward) != 4:
                raise ValueError("prepared_shared_weights requires both forward pairs")
            prepared_shared = bundled_shared
        inputs = (x, ids, p, w1, w2, *shared)
        if prepared_shared is not None:
            inputs = (*inputs, *prepared_shared.forward, *prepared_shared.dgrad)
        if stats is not None:
            match(stats, (e,), (torch.int32,), "cumulative_local_expert_recv_stats")
        input_ranges = validate_flexbal_outputs(inputs, y, stats, collect_ranges=weight_grad_out is not None)
        gradients = torch.is_grad_enabled() and (
            any(t.requires_grad for t in (x, p, w1, w2, *shared)) or (separate and extra[0].requires_grad)
        )
        if backward_weights_provider is not None:
            if not callable(backward_weights_provider) or prepared is None:
                raise ValueError("backward_weights_provider must be callable and requires prepared weights")
        elif (
            gradients
            and prepared is not None
            and (
                any(w.dgrad_pair is None for w in prepared)
                or (prepared_shared is not None and not prepared_shared.dgrad)
            )
        ):
            raise ValueError("Forward-only prepared weights require backward_weights_provider for training")
        fwd_slot, forward_addresses = None, ()
        needs_fwd_stage = False
        if buffer.flexbal:
            require_dgrad = gradients and backward_weights_provider is None
            fwd_slot, forward_addresses = _require_symmetric_weights(
                buffer,
                prepared,
                need_dgrad=require_dgrad,
                allow_unregistered=True,
            )
            needs_fwd_stage = fwd_slot is None
            if needs_fwd_stage and require_dgrad:
                raise ValueError(
                    "FlexBal requires registered forward and dgrad weights in one layer slot, "
                    "or pass backward_weights_provider to stage framework-quantized weights into slot 0"
                )
        weight_grad_dtype = resolve_weight_grad_dtype(weight_grad_dtype, weight_grad_out)
        destinations = ()
        if weight_grad_out is not None:
            if not gradients:
                raise ValueError("weight_grad_out requires an autograd-enabled W8A8 training call")
            # Provider-backed snapshots can contain just the forward pair.
            routed = (t for operand in (prepared or ()) for t in (*operand.forward_pair, *(operand.dgrad_pair or ())))
            destinations = _validate_weight_grad_out(
                weight_grad_out,
                weight_grad_dtype,
                (w1, w2, *shared),
                routed,
                bool(shared) and getattr(buffer, "shared_backward", None) is None,
                input_ranges=input_ranges,
            )
        placement = None
        experts = e
        if buffer.fuse_shared_and_redispatch and (
            buffer.shared_forward
            or buffer.shared_backward
            or buffer.dispatch_rebuilder
            or buffer.dispatch_rebuilder_factory
            or buffer.save_dispatched_x
        ):
            raise ValueError("Fused shared and redispatch requires native shared forward/backward and source replay")
        if buffer.flexbal:
            from ._rank_plan import W8A8DeviceRankPlan as DeviceRankPlan, HostRankPlan

            if buffer.dispatch_rebuilder is not None and buffer.dispatch_rebuilder_factory is None:
                raise ValueError("Use dispatch_rebuilder_factory(physical_ids, local_slots) with FlexBal")
            if ids.numel() > buffer.max_recv_tokens:
                raise ValueError("Average execution count exceeds max_recv_tokens")
            if needs_fwd_stage:
                prepared = buffer._stage_symmetric_weights(
                    prepared, slot=0, need_forward=True, need_dgrad=False, caller_stream=caller
                )
                fwd_slot, forward_addresses = _require_symmetric_weights(buffer, prepared, need_dgrad=False)
            timer_capture = getattr(buffer, "_timer_capture", None)
            planner_mode = getattr(buffer, "flexbal_planner", "device")
            use_device_planner = planner_mode in ("device", "device_v4", "owner_cost")
            use_locality = bool(getattr(buffer, "flexbal_locality_quota", False))
            if use_device_planner:
                physical, mapping, workspace = buffer._balance.rank_outputs(ids, timer_capture is not None)
            # Registered weights must be visible before the Planner rendezvous.
            for weight in prepared:
                if caller != weight.stream:
                    caller.wait_event(weight.ready)
            # The fused rank planner consumes the same registered home planes as forward.
            defer_plan = use_device_planner and _flexbal_direct_home(buffer)
            if prepared_shared is not None and caller != prepared_shared.stream:
                caller.wait_event(prepared_shared.ready)
            prepare_shared = (
                prepared_shared is None
                and bool(shared)
                and buffer.shared_forward is None
                and buffer.shared_precision == "mxfp8"
            )
            cache_shared = (
                prepare_shared
                and prepared is not None
                and buffer.fuse_shared_and_redispatch
                and not buffer._w8a8_standalone
            )
            reuse_shared_dgrad = (
                prepare_shared
                and gradients
                and buffer.shared_backward is None
                and not cache_shared
                and buffer._shared_weight_quant == "2d"
                and h % 64 == 0
                and (sw2.numel() // h) % 64 == 0
            )
            shared_planes = shared_blocks = weights_ready = None
            if cache_shared:
                _, cached = _shared_weight_snapshot(buffer, (sw1, sw2), backward=False)
                if cached is not None:
                    _, _, shared_planes, _, weights_ready = cached
            enqueue_weights = prepare_shared and shared_planes is None
            before_plan = caller.record_event() if enqueue_weights else None
            if use_device_planner:
                v4_opts = (
                    {"device_v4": 1, "owner_cost": 2}.get(planner_mode, 0),
                    use_locality,
                    weight_grad_dtype == torch.float32,
                    bool(shared),
                )
                if defer_plan:
                    if (
                        planner_mode in ("device_v4", "owner_cost")
                        or use_locality
                        or getattr(buffer, "_v4_last_opts", None) is not None
                    ):
                        if v4_opts != getattr(buffer, "_v4_last_opts", None):
                            buffer._balance.set_v4_options(*v4_opts)
                            buffer._v4_last_opts = v4_opts
                elif planner_mode in ("device_v4", "owner_cost") or use_locality:
                    buffer._balance.rank_plan(
                        ids,
                        physical,
                        mapping,
                        workspace,
                        buffer.max_recv_tokens,
                        buffer.flexbal_proportional,
                        fixed_owner=buffer.flexbal_fixed_owner,
                        planner_mode=v4_opts[0],
                        locality_quota=v4_opts[1],
                        fp32_dw=v4_opts[2],
                        has_shared=v4_opts[3],
                    )
                else:
                    buffer._balance.rank_plan(
                        ids,
                        physical,
                        mapping,
                        workspace,
                        buffer.max_recv_tokens,
                        buffer.flexbal_proportional,
                        fixed_owner=buffer.flexbal_fixed_owner,
                    )
            else:
                import numpy as np
                import torch.distributed as dist
                from .balancing_plan import (
                    identity_plan,
                    plan_expert_balance,
                    plan_v4_minimax,
                    remap_physical_ids_fast,
                )

                world = buffer.group.size()
                ids_np = ids.detach().cpu().numpy()
                local_cnt = np.bincount(ids_np.ravel(), minlength=world * e).astype(np.int32)
                local_t = torch.from_numpy(local_cnt).to(ids.device)
                all_t = torch.empty((world, world * e), dtype=torch.int32, device=ids.device)
                dist.all_gather_into_tensor(all_t, local_t, group=buffer.group)
                source_np = all_t.cpu().numpy()
                dw_str = "fp32" if weight_grad_dtype == torch.float32 else "bf16"
                quota_mode = (
                    "locality" if use_locality else ("proportional" if buffer.flexbal_proportional else "interval")
                )
                cache_key = (
                    source_np.tobytes(),
                    planner_mode,
                    quota_mode,
                    dw_str,
                    buffer.flexbal_fixed_owner,
                    bool(shared),
                )
                plan = buffer._host_plan_cache.get(cache_key)
                if plan is None:
                    if buffer.flexbal_fixed_owner:
                        plan = identity_plan(
                            source_np, home_experts=e, replica_slots=e, max_recv_tokens=buffer.max_recv_tokens
                        )
                    elif planner_mode == "greedy":
                        plan = plan_expert_balance(
                            source_np, home_experts=e, replica_slots=e, max_recv_tokens=buffer.max_recv_tokens
                        )
                    else:
                        plan = plan_v4_minimax(
                            source_np,
                            home_experts=e,
                            replica_slots=e,
                            max_recv_tokens=buffer.max_recv_tokens,
                            hidden=buffer.hidden,
                            ffn=buffer.intermediate_hidden,
                            topk=ids.shape[1],
                            dtype="w8a8",
                            dw_dtype=dw_str,
                            has_shared=bool(shared),
                            udma_replica_pull=True,
                            quota_mode=quota_mode,
                        )
                    if len(buffer._host_plan_cache) >= 32:
                        buffer._host_plan_cache.clear()
                    buffer._host_plan_cache[cache_key] = plan
                phys_np = remap_physical_ids_fast(plan, runtime.rank, ids_np)
                physical = torch.from_numpy(np.ascontiguousarray(phys_np, dtype=np.int32)).to(ids.device)
                workspace = None
            if enqueue_weights:
                stream = buffer._weight_stream
                stream.wait_event(before_plan)
                with torch.no_grad(), torch.npu.stream(stream):
                    sw1.record_stream(stream)
                    sw2.record_stream(stream)
                    if reuse_shared_dgrad:
                        shared_planes, shared_blocks = _prepare_shared_planes(sw1, sw2)
                    else:
                        shared_planes = _shared_weight_planes(buffer, sw1, sw2, cacheable=cache_shared)
                    weights_ready = stream.record_event()
            if use_device_planner:
                placement = DeviceRankPlan(
                    physical,
                    mapping,
                    workspace,
                    e,
                    buffer.max_recv_tokens,
                    buffer.flexbal_proportional,
                    buffer.flexbal_fixed_owner,
                    locality=use_locality,
                )
            else:
                placement = HostRankPlan(plan, physical, ids.device, fixed_owner=buffer.flexbal_fixed_owner)
            placement.shared_blocks = shared_blocks
            placement.prepared_shared = prepared_shared
            if defer_plan:
                # Invocation-owned placement, under the buffer lock. Deferred
                # planning requires fully fused execution without callbacks.
                placement._forward_addresses = forward_addresses
                placement.rank_launch = (
                    buffer._balance,
                    (ids, mapping, workspace),
                    buffer.flexbal_proportional,
                    buffer.flexbal_fixed_owner,
                )
            if shared_planes is not None:
                placement.shared_weight_planes = (shared_planes, weights_ready)
            if timer_capture is not None and workspace is not None:
                timer_capture.rank_workspace = workspace
            if placement.uses_physical:
                ids, experts = physical, 2 * e
        buffer._prepare(bs, experts=experts)
        # Native forward records the tensors it reads; these originals are converted in Python.
        if prepared is None:
            w1.record_stream(caller)
            w2.record_stream(caller)
        if gradients:
            outputs = W8A8Function.apply(
                buffer,
                limit,
                x,
                ids,
                p,
                w1,
                w2,
                y,
                sw1,
                sw2,
                placement,
                sequence,
                prepared,
                weight_grad_dtype,
                destinations,
                backward_weights_provider,
                fwd_slot,
                *extra,
            )
            y, counts = outputs[:2]
        else:
            provider = getattr(buffer, "shared_forward", None)
            finish = None
            if sw1 is not None and provider is not None:
                finish = start_shared_forward(provider, x, sw1, sw2, False, limit)
            shared_inputs = (
                ()
                if finish is not None
                else _shared_forward_inputs(extra[0] if separate else x, sw1, sw2, buffer, placement)
            )
            if separate:
                shared_inputs = _separate_forward(shared_inputs, extra[1])
            counts = _launch_forward(
                buffer, x, ids, p, w1, w2, y, limit, "none", False, False, shared_inputs, placement, prepared
            )[0].counts
            if fwd_slot is not None and hasattr(buffer, "_mark_symmetric_slot_used"):
                buffer._mark_symmetric_slot_used(fwd_slot, caller)
            if prepared_shared is not None:
                placement.prepared_shared = None
            if finish is not None:
                finish_shared_forward(finish, y, sw2.numel() // x.shape[-1], "none", limit)
        if placement and placement.uses_physical and (return_counts or stats is not None):
            # Public counts describe logical home experts, including rows a replica executed.
            totals = placement.source_counts()
            counts = totals[:, runtime.rank * e : (runtime.rank + 1) * e].sum(0, dtype=torch.int32)
        if placement is not None:
            buffer._sequence += 1
            buffer.last_plan = placement
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
    if separate:
        return y, extra[1]
    return y, counts if return_counts else None
