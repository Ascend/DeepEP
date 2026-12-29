"""Kimi latent MoE forward. Router and TopK belong to the caller."""

import math

from ..common.weight_layout import WeightHandle
from . import _engine
from ._engine import _extension as _extension
from .buffer import LatentSymmBuffer

transform_weights_for_latent_mega_moe = _engine.transform_weights_for_mega_moe


def _check_projection(pair, name, n, k, device):
    import torch

    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError(f"{name} requires an MXFP8 (weight, scale) pair")
    weight, scale = pair
    for tensor, shape, dtype in (
        (weight, (n, k), torch.float8_e4m3fn),
        (scale, (n, k // 64, 2), torch.float8_e8m0fnu),
    ):
        if (
            k % 64
            or not isinstance(tensor, torch.Tensor)
            or tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != device
            or tensor.requires_grad
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} requires contiguous frozen {dtype} {shape} on {device}")
        if device.type == "npu":
            import torch_npu

            if torch_npu.get_npu_format(tensor) != 2:
                raise ValueError(f"{name} requires ND storage")


def _mx_linear(x, pair):
    """A8W8 projection with E8M0 groups of 32. Only the result is BF16."""
    import torch

    weight, scale = pair
    if x.device.type == "npu":
        import torch_npu

        q, sf = torch_npu.npu_dynamic_mx_quant(x.detach(), dst_type=torch.float8_e4m3fn, block_size=32)
        result = torch_npu.npu_quant_matmul(
            q,
            weight.t(),
            scale.view(torch.uint8).transpose(0, 1),
            pertoken_scale=sf.view(torch.uint8),
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=torch.bfloat16,
            group_sizes=[1, 1, 32],
        )
    else:
        # CPU emulation for the composed tests.
        from . import reference as mx

        value = mx.round_activation(x.detach().float().numpy(), "fp8")
        w = mx.unpack_weight(tuple(v.view(torch.uint8).numpy() for v in pair), weight_bits=8)
        result = torch.from_numpy(value @ w.T).bfloat16()
    return result


def _project(y, latent, norm, eps, up, shared):
    import torch

    if norm is not None:
        # Normalize the complete weighted sum on the source rank.
        z = latent.float()
        z = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)
        latent = (z * norm.float()).to(latent.dtype)
    routed = _mx_linear(latent, up)
    y.copy_(routed if shared is None else routed + shared)


def _storage_bases(value):
    import torch

    if isinstance(value, torch.Tensor):
        yield value.untyped_storage().data_ptr()
    elif isinstance(value, WeightHandle):
        yield from value.owner.storage_bases
    elif isinstance(value, _engine._RoutedWeightPair):
        yield from _storage_bases(value.tensors())
        for pair in (value._legacy_layouts or {}).values():
            yield from _storage_bases(pair)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _storage_bases(item)


def _can_fuse(b, x, norm):
    """The AIV consumes full 64-lane chunks and holds one RMSNorm row in UB."""
    if b.need_grad or x.device.type != "npu" or x.shape[1] > 8192:
        return False
    if x.shape[1] % 64 or b.latent_hidden % 64 or x.shape[0] > 65536:
        return False
    if norm is not None and b.latent_hidden > 16384:
        return False
    from .backend import select_call_backend

    if getattr(b._plan, "compute_replay_enabled", False):
        return False
    return select_call_backend(b, x.shape[0]) == "mte"


def _forward(
    kind,
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights,
    shared_l2_weights,
    cumulative_local_expert_recv_stats,
    *,
    x,
    routed_expert_down_proj,
    routed_expert_up_proj,
    routed_expert_norm=None,
    rms_norm_eps=None,
    activation=None,
    activation_clamp=None,
    fast_math=True,
    recipe=(1, 1, 32),
    timer=None,
):
    b = sym_buffer
    if not isinstance(b, LatentSymmBuffer) or b.mma_type != kind:
        raise TypeError(f"Expected a {kind} LatentSymmBuffer")
    import torch

    if fast_math is not True or recipe != (1, 1, 32):
        raise ValueError("Only the default math and quantization recipe are supported")
    if kind != "fp8xfp4" and timer is not None:
        raise ValueError("The routed timer requires W4A8")
    name = b.activation if activation is None else activation
    if name != "swiglu":
        raise ValueError("Quantized MegaMoE requires swiglu")
    clamp = _engine._quantized_clamp(activation_clamp)
    eps = 1e-5 if rms_norm_eps is None else rms_norm_eps
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("rms_norm_eps must be finite and positive")
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not 0 < x.shape[0] <= b.num_max_tokens_per_rank:
        raise ValueError("x must be [B,H] within capacity")
    bs, h, d = x.shape[0], b._model_width(x), b.latent_hidden
    s = b.model_num_shared_experts
    r = b
    tensors = [
        ("x", x, (bs, h)),
        ("y", y, (bs, h)),
    ]
    _check_projection(routed_expert_down_proj, "routed_expert_down_proj", d, h, b._device)
    _check_projection(routed_expert_up_proj, "routed_expert_up_proj", h, d, b._device)
    if routed_expert_norm is not None:
        tensors.append(("routed_expert_norm", routed_expert_norm, (d,)))
    shared_args, shared_owner, table = _engine._resolve_shared_weights(shared_l1_weights, shared_l2_weights, s, h)
    sw1, sw2, sf1, sf2 = shared_args
    if s:
        if sw1.dtype == torch.bfloat16 or sw2.dtype == torch.bfloat16 or sf1 is None or sf2 is None:
            raise ValueError("LatentMegaMoE shared experts require A8W8 or A8W4 weights with E8M0 scales")
        _engine._check_shared_nz(sw1, sw2)
    for label, t, shape in tensors:
        if (
            not isinstance(t, torch.Tensor)
            or t.shape != shape
            or t.dtype != torch.bfloat16
            or t.device != r._device
            or not t.is_contiguous()
        ):
            raise ValueError(f"{label} must be contiguous BF16 {shape} on the buffer device")
        if t.requires_grad and (label == "y" or not b.need_grad):
            raise ValueError(f"{label} must not require gradients in inference")
    with b._lock:
        b._validate_routes(bs)
        inputs = [t for label, t, _ in tensors if label != "y"]
        inputs.extend((b.topk_idx, b.topk_weights, l1_weights, l2_weights, timer))
        inputs.extend((routed_expert_down_proj, routed_expert_up_proj))
        inputs.extend(shared_args)
        bases = set(_storage_bases(inputs))
        if shared_owner is not None:
            bases.update(shared_owner.storage_bases)
        output = y.untyped_storage().data_ptr()
        if output in bases:
            raise ValueError("y must not alias any input or timer")
        if cumulative_local_expert_recv_stats is not None:
            if any(ptr in bases or ptr == output for ptr in _storage_bases(cumulative_local_expert_recv_stats)):
                raise ValueError("Cumulative stats must not alias inputs, output or timer")
        b.last_projection_fused = False
        fused = _can_fuse(b, x, routed_expert_norm)
        latent = x.new_empty((bs, d)) if fused else _mx_linear(x, routed_expert_down_proj)
        shared = None
        defer_shared = (
            s > 0
            and fused
            and s <= 2
            and sw1.dtype == torch.float8_e4m3fn
            and not b.variable_token_counts
            and not b.route_weight_before_quant
        )
        b.last_shared_fused = False
        if s and not defer_shared:
            # Keep the standalone H-wide path for unsupported plans and FP4 shared weights.
            if table is not None:
                shared_owner.record_shared_stream()
            parts = _extension().shared_mx(x, sw1, sw2, sf1, sf2, s, table, clamp)
            shared = parts[0] if s == 1 else parts.sum(dim=0, dtype=torch.float32).to(x.dtype)
        combined = torch.empty_like(latent)
        if fused:

            def project(shared_output):
                return _extension()._Projection(
                    x, routed_expert_down_proj, routed_expert_up_proj, y, routed_expert_norm, shared_output, eps
                )

            shared_bound = False

            def prepare_shared(optimized):
                nonlocal shared_bound
                # Executed on the runtime stream, after resolving the routed weight layout.
                if table is not None:
                    shared_owner.record_shared_stream()
                args = (sw1, sw2, sf1, sf2, s, table)
                if optimized or kind == "fp4xfp4":
                    result = project(None)
                    _extension().bind_shared_mx(result, *args)
                    shared_bound = True
                    return result
                parts = _extension().shared_mx(x, *args, clamp)
                return project(parts[0] if s == 1 else parts.sum(dim=0, dtype=torch.float32).to(x.dtype))

            projection = None if defer_shared else project(shared)
            _engine._run(
                latent,
                b.topk_idx[:bs],
                b.topk_weights[:bs],
                l1_weights,
                l2_weights,
                b,
                out=combined,
                timer=timer,
                cumulative_stats=cumulative_local_expert_recv_stats,
                activation_clamp=clamp,
                projection=projection,
                projection_factory=prepare_shared if defer_shared else None,
            )
            b.last_projection_fused = True
            b.last_shared_fused = shared_bound
            return
        kwargs = dict(
            activation=name,
            activation_clamp=clamp,
            cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
        )
        _engine.fp8_fp4_mega_moe(combined, l1_weights, l2_weights, r, x=latent, timer=timer, **kwargs)
        _project(y, combined, routed_expert_norm, eps, routed_expert_up_proj, shared)


def fp8_fp4_latent_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    recipe=(1, 1, 32),
    activation=None,
    activation_clamp=None,
    fast_math=True,
    *,
    x,
    routed_expert_down_proj,
    routed_expert_up_proj,
    routed_expert_norm=None,
    rms_norm_eps=None,
    timer=None,
):
    """Quantized SwiGLU with A4W4 or A8W4 routed layers, selected by the buffer."""
    if not isinstance(sym_buffer, LatentSymmBuffer) or sym_buffer.mma_type not in ("fp8xfp4", "fp4xfp4"):
        raise TypeError("Expected a quantized LatentSymmBuffer")
    _forward(sym_buffer.mma_type, **locals())


def latent_mega_moe(x, topk_idx, topk_weights, l1_weights, l2_weights, sym_buffer, *, out=None, **kwargs):
    """Explicit routes. Return (output, per-call local expert counts)."""
    import torch

    b = sym_buffer
    if not isinstance(b, LatentSymmBuffer):
        raise TypeError("Expected a LatentSymmBuffer")
    y = torch.empty_like(x) if out is None else out
    counts = torch.zeros(b.num_experts // b.group.size(), dtype=torch.int32, device=x.device)
    with b._lock:
        old = b.topk_idx, b.topk_weights
        try:
            b.topk_idx, b.topk_weights = topk_idx, topk_weights
            fp8_fp4_latent_mega_moe(
                y, l1_weights, l2_weights, b, x=x, cumulative_local_expert_recv_stats=counts, **kwargs
            )
        finally:
            b.topk_idx, b.topk_weights = old
    return y, counts
