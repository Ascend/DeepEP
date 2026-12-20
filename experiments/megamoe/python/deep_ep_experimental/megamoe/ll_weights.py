"""Convert the native Wave weight handles once per EP64 layer and version."""


def _pair_fp4_vectors_(nz):
    """Pair two consecutive 256-lane vectors in each 256-byte NZ packet."""
    import torch

    # AIV0 expands all low nibbles, then all high nibbles. Keep the
    # conversion local to a 2 MiB slice of the private output. Powers of
    # two and byte values are exact in FP16, avoiding NPU uint8 shifts.
    for packet in nz.view(-1, 256).split(8192):
        halves = packet.view(-1, 2, 128).transpose(0, 1).contiguous().to(torch.float16)
        upper = (halves * 0.0625).floor_()
        lower = halves - upper * 16
        even = lower[0] + lower[1] * 16
        odd = upper[0] + upper[1] * 16
        packet.copy_(torch.stack((even, odd), dim=-1).reshape(-1, 256).to(torch.uint8))


def streams(owner, routed, shared, packed, capturing):
    import torch
    import torch_npu

    from .api import _interleave_gate_up_128, _pack_weight_scale_blocks, _untile_fp4_weight

    has_shared = bool(owner.num_shared_experts)
    inputs = (*routed, *shared) if has_shared else routed
    versions = tuple(None if x.is_inference() else x._version for x in inputs)
    cached = getattr(owner, "_ll_panels", None)
    if cached is not None:
        sources, revision, result = cached
        if versions == revision and all(x is y for x, y in zip(inputs, sources)):
            return result
    if capturing:
        raise RuntimeError("Warm up these LL weights with the same buffer before capture")

    def projection(value, exponent, *, dense, gate=False):
        # Input axes remain unchanged for the plan's shape checks. In memory
        # each N256 panel is a stream of K strips in issue order.
        narrow = not dense and not packed
        matrix = value if packed else torch_npu.npu_format_cast(value, 2)
        if narrow:
            matrix = _untile_fp4_weight(matrix)
            raw = exponent.view(torch.uint8)
            nan = raw == 255
            if not ((raw <= 248) | nan).all().item():
                raise ValueError("Expanded FP4 weights require representable E8M0 exponents")
            # The AIV0 expansion represents each weight at 1/64 of its value.
            # The native tiled FP4 handle already has the required SF order.
            pairs = torch.where(nan, raw, raw + 6).contiguous().view(exponent.dtype)
        else:
            # Routed ND GMM1 is paired by _native_nd_pair. Shared weights
            # retain their two planar halves until this conversion.
            if gate:
                matrix = _interleave_gate_up_128(matrix.view(torch.uint8)).view(value.dtype)
                exponent = _interleave_gate_up_128(exponent.view(torch.uint8)).view(exponent.dtype)
            pairs = _pack_weight_scale_blocks(exponent)
        e, n, width = matrix.shape
        strip = 16 if narrow else 32
        tiles = matrix.view(torch.uint8).reshape(e, n // 256, 256, width // strip, strip)
        weight = tiles.transpose(2, 3).contiguous().reshape(matrix.shape).view(value.dtype)
        if narrow:
            _pair_fp4_vectors_(weight)
        return weight, pairs

    def layer(items, dense):
        a, b, sa, sb = items
        u, su = projection(a, sa, dense=dense, gate=dense)
        v, sv = projection(b, sb, dense=dense)
        return u, v, su, sv

    result = (layer(routed, False), layer(shared, True) if has_shared else shared)
    owner._ll_panels = inputs, versions, result
    return result
