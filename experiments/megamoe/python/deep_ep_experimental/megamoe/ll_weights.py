"""Convert the native Wave weight handles once per LL layer and version."""

from weakref import ref


class _LayerPanels(dict):
    """Index by tensor identity within one buffer's work stream.

    Both tagged pairs and continuous PreparedWeights expose these tensors.
    Tensor equality is elementwise, so use ids for lookup and weak references
    for lifetime. Neither a model nor an unloaded layer is owned by the cache.
    """

    def store(self, key, inputs, versions, panels):
        cache_ref = ref(self)

        def discard(source):
            cache = cache_ref()
            if cache is not None:
                entry = cache.get(key)
                if entry is not None and any(r is source for r in entry[0]):
                    del cache[key]

        self[key] = tuple(ref(x, discard) for x in inputs), versions, panels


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


def streams(owner, routed, shared, packed, capturing, *, cache_result=True):
    import torch
    import torch_npu

    from .api import _interleave_gate_up_128, _pack_weight_scale_blocks, _untile_fp4_weight

    has_shared = bool(owner.num_shared_experts)
    inputs = (*routed, *shared) if has_shared else routed
    from .api import _tensor_version

    versions = tuple(_tensor_version(x) for x in inputs)
    cache = getattr(owner, "_ll_panels", None) if cache_result else None
    key = (packed, *map(id, inputs))
    cached = cache.get(key) if cache is not None else None
    if cached is not None:
        sources, revision, result = cached
        if versions == revision and all(x is source() for x, source in zip(inputs, sources)):
            return result
    if capturing:
        raise RuntimeError("Warm up these LL weights with the same buffer before capture")

    inner = routed[0].shape[1] // 2

    def projection(value, exponent, *, dense, up):
        # Each N256 panel is a stream of K strips in issue order.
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
            if dense and up:
                matrix = _interleave_gate_up_128(matrix.view(torch.uint8)).view(value.dtype)
                exponent = _interleave_gate_up_128(exponent.view(torch.uint8)).view(exponent.dtype)
            pairs = _pack_weight_scale_blocks(exponent)
        e, n, width = matrix.shape
        if inner % 256:
            # The last 128 channels form one extra gate/up panel and two
            # scale pairs per down panel. Pad only the private cached copy.
            pad = torch.nn.functional.pad
            if up:
                matrix = pad(matrix.view(torch.uint8), (0, 0, 0, 256))
                pairs = pad(pairs.view(torch.uint8), (0, 0, 0, 0, 0, 256), value=127)
                n += 256
            else:
                tail = 128 if dense else 64
                matrix = pad(matrix.view(torch.uint8), (0, tail))
                blocks = pairs.view(torch.uint8).reshape(e, n // 256, inner // 64, 256, 2)
                pairs = pad(blocks, (0, 0, 0, 0, 0, 2), value=127).reshape(e, n, -1, 2)
                width += tail
            pairs = pairs.view(exponent.dtype)
        strip = 16 if narrow else 32
        tiles = matrix.view(torch.uint8).reshape(e, n // 256, 256, width // strip, strip)
        weight = tiles.transpose(2, 3).contiguous().reshape(matrix.shape).view(value.dtype)
        if narrow:
            _pair_fp4_vectors_(weight)
        return weight, pairs

    def layer(items, dense):
        a, b, sa, sb = items
        if a.shape[1] != 2 * inner or b.shape[2] * (1 if dense else 2) != inner:
            raise ValueError("LL projections must use the same intermediate width")
        u, su = projection(a, sa, dense=dense, up=True)
        v, sv = projection(b, sb, dense=dense, up=False)
        return u, v, su, sv

    result = (layer(routed, False), layer(shared, True) if has_shared else shared)
    if cache_result and cache is None:
        owner._ll_panels = cache = _LayerPanels()
    if cache_result:
        cache.store(key, inputs, versions, result)
    return result
