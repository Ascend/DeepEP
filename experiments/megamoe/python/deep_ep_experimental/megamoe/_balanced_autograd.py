# Copyright (c) 2026, Wanhao Zhang

"""Per-invocation physical weights and fixed-owner gradients for BF16."""

from contextlib import nullcontext
from dataclasses import replace

import torch
from torch.autograd.function import once_differentiable
from .validation import collective_check
from ._rank_plan import RANK_PLANNERS


@torch.no_grad()
def prepare_execution(
    owner, has_replicas, physical_map, w1, w2, *, direct_home=False, peer_home_weights=None, hy4_replay=False
):
    if hy4_replay:
        # The online planner fills physical_map after allocation. Restore only
        # the mapped slots on the caller stream once the plan is admitted.
        w1e, w2e = owner._get_shared_execution_weights(w1, w2, compact=True)
        return w1e, w2e, None, None
    slots, home = owner.physical_slots, owner.home_experts
    ready = descriptor = None
    if slots == home:
        execution_w1, execution_w2 = w1, w2
    else:
        execution_w1, execution_w2 = owner._get_shared_execution_weights(w1, w2, compact=direct_home)
        if not direct_home:
            execution_w1[:home].copy_(w1)
            execution_w2[:home].copy_(w2)
    if has_replicas:
        get_ready = getattr(owner, "_get_replica_ready_buffer", None)
        if callable(get_ready):
            ready = get_ready(w1.device)
        else:
            ready = torch.zeros((2, slots, owner._balance.aic_workers, 16), dtype=torch.int32, device=w1.device)
        if peer_home_weights is not None:
            descriptor = owner._balance.make_forward_descriptor(
                physical_map, ready, stream_weights=False, peer_home_weights=peer_home_weights
            )
        elif (
            direct_home
            and owner.fuse_shared_and_redispatch
            and not getattr(owner._buffer, "_replica_weight_udma", False)
        ):
            descriptor = owner._balance.make_forward_descriptor(physical_map, ready, stream_weights=True)
        else:
            descriptor = owner._balance.make_forward_descriptor(physical_map, ready)
    return execution_w1, execution_w2, ready, descriptor


def forward_call(owner, native, call, physical_ids, physical_map, x, p, w1, w2, out, shared_weights=()):
    b = owner._buffer
    caller = b._runtime.use_bf16_caller_stream()
    execution = call.execution
    if execution is None:
        error = None
        try:
            execution = prepare_execution(
                owner,
                call.has_replicas,
                physical_map,
                w1,
                w2,
                direct_home=call.direct_home,
                peer_home_weights=call.peer_home_weights,
            )
        except Exception as failure:
            error = str(failure)
        collective_check(owner.group, "balanced execution buffers", error)
    execution_w1, execution_w2, ready, descriptor = execution
    pulls_weights = getattr(b, "_replica_weight_udma", False)
    if call.hy4_replay:
        if call.has_replicas:
            owner._balance.restore_replica_weights(w1, w2, physical_map, execution_w1, execution_w2)
    elif (
        call.has_replicas
        and call.peer_home_weights is None
        and (pulls_weights or not (call.direct_home and shared_weights))
    ):
        if call.execution is None and not pulls_weights:
            owner._balance.publish_weights(w1, w2)
        else:
            owner._balance.publish_weights(w1, w2, physical_map)
    shared = []
    if shared_weights:
        gate_up = x.new_empty((2, x.shape[0], call.shared_width or shared_weights[1].shape[-1]))
        source = shared_weights[2] if len(shared_weights) > 2 and shared_weights[2] is not None else x
        shared = [source, *shared_weights[:2], gate_up]
        if len(shared_weights) > 2 and shared_weights[3] is not None:
            shared.append(shared_weights[3])
    options = {}
    if call.direct_home:
        options["home_weights"] = [w1, w2]
        if (
            owner.physical_slots > owner.home_experts
            and execution_w1 is not w1
            and execution_w1.shape[0] == owner.replica_slots
        ):
            options["compact_replica_weights"] = True
    if call.online_plan is not None:
        options["planner_status"] = call.online_plan.status_words
    async_fast = bool(getattr(owner, "async_dispatch", False)) and (
        call.rank_launch is not None or (call.online_plan is not None and call.peer_home_weights is not None)
    )
    if call.rank_launch is not None:
        logical, mapping, work, signature, proportional, prefix = call.rank_launch
        options.update(
            rank_planner=owner._native_rank_plan,
            planner_inputs=(logical, mapping, work),
            planner_signature=signature,
            rank_proportional=proportional,
            rank_prefix=prefix,
        )
        if async_fast:
            options["async_planner"] = True
    result = native.forward(
        out,
        x,
        physical_ids,
        p,
        execution_w1,
        execution_w2,
        call.max_recv,
        call.limit,
        call.save_type,
        False,
        b.save_dispatched_x and not call.hy4_replay and not (shared and getattr(owner, "redispatch_x", True)),
        descriptor,
        shared,
        **options,
    )
    if call.online_plan is not None:
        if async_fast:
            call.online_plan.is_identity = False
        else:
            # Report admission failure before publishing counts or attaching an autograd
            # node to out. The routed launch already has its unanimous device guard.
            minimum = result.planner_min_status if call.rank_launch is not None else None
            if minimum is None:
                call.online_plan.check_status()
            else:
                call.online_plan.accept_status(minimum, result.planner_has_replicas)
    owner.last_counts = result.counts.detach()
    result.saved_state.gmm1_save_type = call.save_type
    # Native forward sees a descriptor containing raw pointers. Retain its
    # indirect allocations until the actual consumer stream is finished.
    for tensor in (physical_ids, physical_map, ready, descriptor, execution_w1, execution_w2, w1, w2):
        if tensor is not None:
            tensor.record_stream(caller)
    return result, shared


def _recover_weights(ctx):
    """Fetch on the caller stream, outside the native lock. No tensor copies here."""
    call, owner = ctx.call, ctx.owner
    result = call.provider()
    if call.weight_version is not None:
        if (
            not isinstance(result, (tuple, list))
            or len(result) != 3
            or type(result[2]) is not int
            or result[2] != call.weight_version
        ):
            raise ValueError("backward_weights_provider returned a stale weight version")
        result = result[:2]
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise ValueError("backward_weights_provider must return (routed, shared)")
    routed, shared = result
    if not isinstance(routed, (tuple, list)) or len(routed) != 2:
        raise ValueError("provider must return both routed weights")
    if len(ctx.weight_shapes) == 4:
        if not isinstance(shared, (tuple, list)) or len(shared) != 2:
            raise ValueError("provider must return both shared weights")
    elif shared is not None:
        raise ValueError("provider returned unexpected shared weights")
    weights = (*routed, *(shared or ()))
    for t, shape in zip(weights, ctx.weight_shapes):
        if (
            not isinstance(t, torch.Tensor)
            or t.device != owner._buffer._device
            or t.dtype != torch.bfloat16
            or t.shape != shape
            or not t.is_contiguous()
        ):
            raise ValueError("provider must restore contiguous BF16 weights in the forward layout")
    if call.peer_home_weights is not None:
        if owner._resolve_peer_home_weights(*routed) is not call.peer_home_weights:
            raise ValueError("provider must refill the original symmetric slot")
    if call.weight_grad_out:
        from .balancing import _check_destinations

        _check_destinations(call.weight_grad_out, weights)
    return weights


class BalancedBF16Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, native, call, physical_ids, physical_map, x, p, w1, w2, out, *shared_weights):
        result, shared = forward_call(
            owner, native, call, physical_ids, physical_map, x, p, w1, w2, out, shared_weights
        )
        dispatch = x if len(shared) == 5 and getattr(owner, "redispatch_x", True) else result.dispatch_output
        if call.hy4_replay:
            # The input view belongs to a reusable buffer. A subsequent layer
            # may overwrite it before the first layer's backward.
            dispatch = x.detach().clone(memory_format=torch.contiguous_format)
            call = replace(call, execution=None)
        if call.provider is not None:
            ctx.weight_shapes = tuple(t.shape for t in (w1, w2, *shared[1:3]))
            # Retain the autograd edges, but never pin or version-check overwritten slots.
            w1 = w2 = None
            if shared:
                shared[1] = shared[2] = None
            call = replace(call, execution=None)
        if shared and call.recompute_shared:
            shared[3] = None
        ctx.owner, ctx.native, ctx.call = owner, native, call
        ctx.sequence = owner._sequence
        ctx.rebuild = None if owner._buffer.save_dispatched_x else owner.dispatch_rebuilder
        # Home tensors also retain autograd's version checking: an optimizer
        # update between this forward and its backward must not go unnoticed.
        # Reusable replica weight buffers are NOT retained across invocations;
        # backward restores active replicas into owner._shared_exec_weights.
        ctx.save_for_backward(
            p,
            w1,
            w2,
            result.counts,
            result.saved_state,
            dispatch,
            physical_map,
            physical_ids if ctx.rebuild is not None else None,
            *shared[:4],
        )
        ctx.extended = len(shared_weights) > 2
        ctx.restore = shared_weights[4] if ctx.extended else None
        ctx.separate = len(shared) == 5
        ctx.mark_dirty(out, shared[4]) if ctx.separate else ctx.mark_dirty(out)
        return (result.y, shared[4]) if ctx.separate else result.y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, shared_dy=None):
        owner = ctx.owner
        with getattr(owner, "_slot_lock", nullcontext()):
            recovered = failure = None
            if ctx.call.provider is not None:
                try:
                    owner._buffer._runtime.ensure_alive()
                    owner._buffer._runtime.use_bf16_caller_stream()
                    recovered = _recover_weights(ctx)
                except Exception as exc:
                    failure = exc
            return BalancedBF16Function._launch_backward(ctx, dy, shared_dy, recovered, failure)

    @staticmethod
    def _launch_backward(ctx, dy, shared_dy, recovered, provider_failure):
        owner, call = ctx.owner, ctx.call
        b = owner._buffer
        with b._lock:
            error = None
            try:
                if provider_failure is not None:
                    raise provider_failure
                b._runtime.ensure_alive()
                p, _w1, _w2, counts, saved, dispatch, physical_map, ids, *shared = ctx.saved_tensors
                if recovered is not None:
                    _w1, _w2 = recovered[:2]
                    if shared:
                        shared[1:3] = recovered[2:]
                if shared and call.recompute_shared:
                    shared[3] = shared[0].new_empty((2, p.shape[0], call.shared_width))
                if (
                    dy.dtype != torch.bfloat16
                    or dy.device != b._device
                    or tuple(dy.shape) != (p.shape[0], owner.hidden)
                ):
                    raise ValueError("balanced backward requires BF16 dY matching the forward output")
                caller = b._runtime.use_bf16_caller_stream()
                contiguous_dy = dy.contiguous()
            except Exception as failure:
                error = str(failure)
            # Catch stale parameters and different microbatch backward order on
            # every rank before any rank enters a device collective.
            from ._rank_plan import rank_control
            signature = (
                None
                if error
                else (
                    ctx.sequence,
                    call.save_type,
                    call.limit,
                    bool(shared),
                    call.hy4_replay,
                    call.weight_version,
                    call.fp32_weight_grad,
                )
            )
            if owner.planner in RANK_PLANNERS:
                if getattr(owner, "async_dispatch", False) and call.provider is None:
                    if error is not None:
                        raise ValueError(error)
                else:
                    rank_control(owner, "balanced backward", error, signature)
            else:
                collective_check(owner.group, "balanced backward", error, signature)
            if contiguous_dy is not dy:
                dy.record_stream(caller)
            if ctx.rebuild is not None:
                dispatch = ctx.rebuild(ids)
            has_replicas = call.has_replicas if call.online_plan is None else not call.online_plan.is_identity
            tile_return = has_replicas and call.gradient_return == "tile"
            in_kernel_restore = (
                tile_return
                and not call.hy4_replay
                and owner.physical_slots > owner.home_experts
                and bool(getattr(owner, "in_kernel_backward_restore", False))
            )
            compact = call.direct_home and owner.physical_slots > owner.home_experts
            execution_w1, execution_w2 = owner._get_shared_execution_weights(_w1, _w2, compact=compact)
            if owner.physical_slots > owner.home_experts:
                if in_kernel_restore:
                    if not compact:
                        execution_w1[: owner.home_experts].copy_(_w1)
                        execution_w2[: owner.home_experts].copy_(_w2)
                    if call.peer_home_weights is None:
                        owner._balance.publish_weights(_w1, _w2, physical_map)
                elif has_replicas:
                    owner._balance.restore_replica_weights(_w1, _w2, physical_map, execution_w1, execution_w2)
                elif not compact:
                    execution_w1[: owner.home_experts].copy_(_w1)
                    execution_w2[: owner.home_experts].copy_(_w2)
            tile_args = (physical_map, owner._balance.base_offset, owner.home_experts) if tile_return else ()
            destinations = getattr(call, "weight_grad_out", None) or ()
            routed_destinations = destinations[:2]
            shared_destinations = destinations[2:]
            dw_dtype = torch.float32 if call.fp32_weight_grad else torch.bfloat16
            shared_grads = ()
            options = {"fp32_weight_grad": call.fp32_weight_grad}
            if call.hy4_replay:
                options["source_replay"] = True
            if shared:
                source_x, sw1, sw2, _ = shared
                shared_grads = (
                    shared_destinations
                    if shared_destinations
                    else (
                        torch.empty_like(sw1, dtype=dw_dtype),
                        torch.empty_like(sw2, dtype=dw_dtype),
                    )
                )
                use_replay = bool(getattr(owner, "redispatch_x", True))
                if use_replay and not ctx.separate:
                    dispatch = source_x
                options.update(shared=[*shared, *shared_grads], source_replay=use_replay)
                if call.recompute_shared:
                    options["recompute_shared"] = True
                if ctx.separate:
                    shared_dx = torch.empty_like(shared[0])
                    options["shared"].extend((shared_dy.contiguous(), shared_dx))
            if compact:
                options["home_weights"] = [_w1, _w2]
                options["compact_replica_weights"] = True
            if in_kernel_restore:
                options["restore_replicas_in_kernel"] = True
            if call.peer_home_weights is not None:
                options["peer_home_weights"] = call.peer_home_weights
            if routed_destinations:
                options["weight_grad_out"] = list(routed_destinations)
            result = ctx.native.backward(
                contiguous_dy,
                p,
                execution_w1,
                execution_w2,
                counts,
                saved,
                dispatch,
                call.max_recv,
                call.limit,
                call.save_type,
                False,
                *tile_args,
                **options,
            )
            if ctx.restore is not None:
                from ._shared_training import restore_grads

                restore_grads(ctx.restore, shared_grads)
            if destinations:
                torch.autograd.graph.increment_version(destinations)
            # This is an EP SUM, not an average over replicas. The owner-only
            # shapes match the original Parameters and PyTorch accumulates GA.
            if routed_destinations:
                dw1 = dw2 = None
            elif tile_return:
                dw1, dw2 = result.dw1, result.dw2
            elif has_replicas:
                dw1, dw2 = owner._balance.reduce_gradients(result.dw1, result.dw2, physical_map)
            else:
                dw1, dw2 = result.dw1[: owner.home_experts], result.dw2[: owner.home_experts]
            if shared_destinations:
                shared_grads = (None, None)
            for tensor in (physical_map, execution_w1, execution_w2, *destinations, *(recovered or ())):
                tensor.record_stream(caller)
        if ctx.extended:
            shared_grads += (shared_dx if ctx.separate else None, None, None)
        return None, None, None, None, None, result.dx, result.dtopk_weights, dw1, dw2, None, *shared_grads
