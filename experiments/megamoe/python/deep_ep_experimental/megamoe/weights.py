"""Prepared expert weights. Updates run outside capture under caller-owned stream ordering."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, wraps
import hashlib
from typing import TYPE_CHECKING
from threading import RLock

from . import api
from .api import _SharedFp8Pair, _check_fp4_weight_format, _interleave_gate_up_128, _transform_nd_pairs


if TYPE_CHECKING:
    from torch import Tensor

_MISSING = object()


def _format_class(tensor):
    import torch_npu

    fmt = torch_npu.get_npu_format(tensor)
    return 2 if fmt in (0, 2) or (fmt == 30 and tensor.is_contiguous()) else fmt


class WeightHandle:
    def __init__(self, owner):
        self.owner = owner


def _nz_storage(weight):
    """Recover the tensor whose shape describes this full packed NZ allocation."""
    owner = getattr(weight, "_megamoe_nz_owner", None)
    if owner is None:
        owner = getattr(weight, "_base", None)
    if owner is None:
        owner = weight
    storage = owner.untyped_storage()
    nbytes = weight.numel() * weight.element_size()
    if (
        owner.dtype != weight.dtype
        or owner.device != weight.device
        or owner.ndim not in (2, 3)
        or tuple(owner.shape[-2:]) != tuple(weight.shape[-2:])
        or owner.numel() != weight.numel()
        or not owner.is_contiguous()
        or not weight.is_contiguous()
        or owner.storage_offset()
        or weight.storage_offset()
        or owner.data_ptr() != weight.data_ptr()
        or storage.data_ptr() != weight.data_ptr()
        or weight.untyped_storage().data_ptr() != storage.data_ptr()
        or storage.nbytes() != nbytes
        or weight.untyped_storage().nbytes() != nbytes
        or _format_class(owner) != _format_class(weight)
    ):
        raise ValueError("packed NZ weight requires independent zero-offset storage covering the complete allocation")
    _check_fp4_weight_format(owner, "physical expert weight")
    return owner


def _bound_weight(weight):
    # Only list normalization introduces an NZ view of a different physical shape.
    return _nz_storage(weight) if hasattr(weight, "_megamoe_nz_owner") else weight


def _fp4_cast(weight, fmt):
    import torch
    import torch_npu

    return torch_npu.npu_format_cast(
        weight, fmt, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
    )


def _copy_prepared(dst, src):
    import torch

    if dst.dtype == torch.uint8:
        dst, src = _bound_weight(dst), _bound_weight(src)
        if dst.shape != src.shape:
            # Shape changes on ND bytes are unambiguous; CANN sees actual NZ allocation shapes at both ends.
            src = _fp4_cast(_fp4_cast(src, 2).reshape(dst.shape), 29)
    if _format_class(dst) != 2 or _format_class(src) != 2:
        try:
            ext = api._extension()
        except Exception:
            ext = None
        if ext is not None and hasattr(ext, "copy_prepared_storage"):
            ext.copy_prepared_storage(dst, src)
            return
    dst.copy_(src)


def _reorder(pair, inverse):
    import torch

    weight, scale = pair
    physical = _bound_weight(weight)

    def reorder(t):
        if not inverse:
            return _interleave_gate_up_128(t)
        e, n, *tail = t.shape
        return t.reshape((e, n // 256, 2, 128, *tail)).transpose(1, 2).contiguous().reshape(t.shape)

    def linear(tensor):
        result = reorder(tensor.view(torch.uint8))
        if result.data_ptr() == tensor.data_ptr():
            result = result.clone()
        return result.view(tensor.dtype)

    if weight.dtype != torch.uint8:
        return linear(weight), linear(scale)
    nd = _fp4_cast(physical, 2).reshape(weight.shape)
    nz = _fp4_cast(reorder(nd).reshape(physical.shape), 29)
    if nz.ndim == 2:
        nz = _single((nz, scale), "prepared")[0]
    return nz, linear(scale)


def _validate(l1, l2, planar, *, shared=False, allow_fp8_nz=False):
    import torch

    w1, w2 = l1[0], l2[0]
    if shared and w1.dtype == torch.bfloat16:
        if (
            l1[1] is not None
            or l2[1] is not None
            or planar[1] is not None
            or w1.ndim != 3
            or w2.ndim != 3
            or w2.dtype != torch.bfloat16
        ):
            raise ValueError("invalid prepared BF16 shared projection shape or dtype")
        e, n, h = w1.shape
        if min(e, n, h) <= 0 or n % 256 or h % 64 or tuple(w2.shape) != (e, h, n // 2):
            raise ValueError("incompatible prepared BF16 shared projection dimensions")
        for w, _ in (l1, l2, planar):
            if w.device.type != "npu" or w.device != w1.device or not w.is_contiguous() or _format_class(w) != 2:
                raise ValueError("BF16 shared weights require contiguous ND NPU storage")
        if planar[0].shape != w1.shape or planar[0].dtype != w1.dtype:
            raise ValueError("planar and fused GMM1 must match")
        return

    fp4 = w1.dtype == torch.uint8
    if w1.ndim != 3 or w2.ndim != 3 or w2.dtype != w1.dtype or (not fp4 and w1.dtype != torch.float8_e4m3fn):
        raise ValueError("invalid prepared projection shape or dtype")
    e, n, packed = w1.shape
    h = packed * (2 if fp4 else 1)
    if min(e, n, h) <= 0 or n % 256 or h % 64 or tuple(w2.shape) != (e, h, n // (4 if fp4 else 2)):
        raise ValueError("incompatible prepared projection dimensions")
    for w, scale in (l1, l2, planar):
        if fp4:
            _check_fp4_weight_format(w, "prepared")
        elif allow_fp8_nz and shared:
            if _format_class(w) not in (2, 29):
                raise ValueError("shared FP8 weights require ND or FRACTAL_NZ storage")
        elif _format_class(w) != 2:
            raise ValueError("FP8 weights require ND storage")
        if (
            scale is None
            or w.device.type != "npu"
            or w.device != w1.device
            or scale.device != w.device
            or not w.is_contiguous()
            or not scale.is_contiguous()
            or _format_class(scale) != 2
            or scale.dtype != torch.float8_e8m0fnu
            or tuple(scale.shape) != (*w.shape[:2], (w.shape[-1] * (2 if fp4 else 1) + 63) // 64, 2)
        ):
            raise ValueError("invalid prepared weight or E8M0 scale layout")
    if planar[0].shape != w1.shape or planar[0].dtype != w1.dtype:
        raise ValueError("planar and fused GMM1 must match")


def _prepare(l1, l2, shared, layout, planar_l1, *, single_expert=False, fused_only=False, tiled=False):
    import torch

    def _raw_pair(value):
        if isinstance(value, torch.Tensor):
            return value, None
        return value

    l1_raw, l2_raw = _raw_pair(l1), _raw_pair(l2)
    if shared and isinstance(l1_raw[0], torch.Tensor) and l1_raw[0].dtype == torch.bfloat16:
        if layout not in ("nd", "prepared") or planar_l1 is not None:
            raise ValueError("BF16 shared weights require nd/prepared layout without planar_l1")
        if l1_raw[1] is not None or l2_raw[1] is not None or not isinstance(l2_raw[0], torch.Tensor):
            raise ValueError("BF16 shared weights must not supply scale tensors")
        w1, w2 = l1_raw[0], l2_raw[0]
        if not single_expert and w1.ndim == 2 and w2.ndim == 2:
            w1, w2 = w1.unsqueeze(0), w2.unsqueeze(0)
        bf16_l1, bf16_l2 = (w1.contiguous(), None), (w2.contiguous(), None)
        _validate(bf16_l1, bf16_l2, bf16_l1, shared=True)
        return bf16_l1, bf16_l2, bf16_l1

    def pair(value):
        w, s = value
        if s is None:
            raise TypeError("non-BF16 expert entries require scale tensors")
        if (tiled or layout != "nd") and s.dtype in (torch.int16, torch.int32):
            if w.ndim != 3:
                raise ValueError("prepared weights must have three dimensions")
            k = w.shape[-1] * (2 if w.dtype in (torch.int8, torch.uint8) else 1)
            pack = 64 if s.dtype == torch.int16 else 128
            if k % pack or tuple(s.shape) != (*w.shape[:2], k // pack) or not s.is_contiguous() or _format_class(s) != 2:
                raise ValueError("invalid packed int32 scale shape or storage")
            unpacked = s.view(torch.uint8).view(torch.float8_e8m0fnu).reshape((*w.shape[:2], k // 64, 2))
            if unpacked.data_ptr() != s.data_ptr() or _format_class(unpacked) != 2:
                raise ValueError("packed scale reinterpretation must preserve linear storage")
            return w, unpacked
        if s.dtype == torch.uint8 and _format_class(s) != 2:
            raise ValueError("packed E8M0 scale requires linear storage")
        return w, s.view(torch.float8_e8m0fnu) if s.dtype == torch.uint8 else s

    l1, l2 = pair(l1), pair(l2)
    dual = not shared and l1[0].dtype in (torch.uint8, torch.int8)
    allow_fp8_nz = False
    if fused_only and (not dual or planar_l1 is not None):
        raise ValueError("fused_only requires routed FP4 without planar_l1")
    if tiled:
        if layout not in ("nd", "planar_nz", "prepared"):
            raise ValueError("invalid N256 source layout")
        if shared or l1[0].ndim != 3 or l2[0].ndim != 3:
            raise ValueError("N256 requires two routed projections")
        h, intermediate = l2[0].shape[1], l2[0].shape[2] * 2
        if not (1024 <= h <= 8192 and h % 256 == 0 and 256 <= intermediate <= 4096 and intermediate % 128 == 0):
            raise ValueError("N256 requires H in 1024..8192 aligned to 256 and I in 256..4096 aligned to 128")
        slots = []
        for i, ((w, scale), (n, width)) in enumerate(zip((l1, l2), ((2 * intermediate, h // 2), (h, intermediate // 2)))):
            if (w.shape != (1, n, width) or w.dtype not in (torch.uint8, torch.int8)
                    or scale.shape != (1, n, width // 32, 2) or scale.dtype != torch.float8_e8m0fnu
                    or w.device != l1[0].device or scale.device != w.device or _format_class(scale) != 2
                    or not scale.is_contiguous() or scale.requires_grad):
                raise ValueError("N256 requires matching routed FP4 and contiguous E8M0 scales")
            w = w.view(torch.uint8) if layout == "nd" else _fp4_cast(_bound_weight(w), 2).reshape(w.shape)
            s = scale.view(torch.uint8)
            if i == 0 and layout != "prepared":
                w, s = _interleave_gate_up_128(w), _interleave_gate_up_128(s)
            # CATLASS Weight4BitnZ uses 32 FP4 values per C0. One independent slab per N256.
            raw = w.reshape(n // 256, 256, width // 16, 16).transpose(1, 2).contiguous().view(w.shape)
            slots.append((raw, s.contiguous().clone().view(scale.dtype)))
        return slots[0], slots[1], slots[0]
    if layout == "nd":
        if planar_l1 is not None:
            raise ValueError("planar_l1 belongs to prepared input")
        l1, l2 = _transform_nd_pairs(l1, l2, shared=shared, single_expert=single_expert, fused_only=fused_only)
        planar = getattr(l1, "planar", getattr(l1, "_planar", l1))
    elif layout == "planar_nz":
        if l1[0].dtype != torch.uint8 or planar_l1 is not None:
            raise ValueError("planar_nz requires packed NZ weights")
        planar = l1
        _validate(planar, l2, planar, shared=shared)
        if dual:
            l1 = _reorder(planar, False)
    elif layout == "prepared":
        if (dual and not fused_only) != (planar_l1 is not None):
            raise ValueError("prepared routed FP4 requires planar_l1")
        planar = pair(planar_l1) if planar_l1 is not None else l1
        if shared and l1[0].dtype == torch.float8_e4m3fn:
            if _format_class(l1[0]) == 29:
                allow_fp8_nz = True
                planar = l1
            else:
                planar = _reorder(l1, inverse=True)
    else:
        raise ValueError("input_layout must be nd, planar_nz or prepared")
    if fused_only:
        planar = l1
    _validate(l1, l2, planar, shared=shared, allow_fp8_nz=allow_fp8_nz)
    if shared and l1[0].dtype == torch.float8_e4m3fn:
        if not isinstance(l1, _SharedFp8Pair):
            l1 = _SharedFp8Pair(l1)
        l1.planar = planar
    else:
        l1 = tuple(l1)
    return l1, tuple(l2), tuple(planar)


def _expert_group(pair):
    """Lists contain expert pairs (or bare BF16 shared expert tensors). A tuple groups parallel weights and scales."""
    import torch

    sequences = (list, tuple)
    if isinstance(pair, list):
        if not pair:
            raise ValueError("supply a nonempty list of expert weight/scale pairs")
        if all(isinstance(item, torch.Tensor) for item in pair):
            return [(item, None) for item in pair]
        if any(not isinstance(item, sequences) or len(item) != 2 for item in pair):
            raise ValueError("supply a nonempty list of expert weight/scale pairs")
        return pair
    if isinstance(pair, tuple) and len(pair) == 2:
        weights, scales = pair
        if scales is None and isinstance(weights, sequences):
            if not weights or any(not isinstance(w, torch.Tensor) for w in weights):
                raise ValueError("supply nonempty BF16 expert weight sequence")
            return [(w, None) for w in weights]
        if isinstance(weights, sequences) or isinstance(scales, sequences):
            if (
                not isinstance(weights, sequences)
                or not isinstance(scales, sequences)
                or not weights
                or len(weights) != len(scales)
            ):
                raise ValueError("supply nonempty parallel weight and scale sequences of equal length")
            return list(zip(weights, scales))
    return None


def _single(pair, layout):
    import torch

    w, s = pair
    if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and s is None:
        if _format_class(w) != 2:
            raise ValueError("BF16 expert entries require linear ND storage")
        if w.ndim == 3 and w.shape[0] == 1:
            view = w
        elif w.ndim == 2:
            view = w.unsqueeze(0)
        else:
            raise ValueError("list entries require a single expert with an optional leading dimension of one")
        if (
            view.data_ptr() != w.data_ptr()
            or view.untyped_storage().data_ptr() != w.untyped_storage().data_ptr()
            or view.dtype != w.dtype
            or _format_class(w) != _format_class(view)
            or (layout != "nd" and not w.is_contiguous())
        ):
            raise ValueError("adding the expert dimension must preserve storage and format")
        return view, None

    if any(not isinstance(t, torch.Tensor) for t in pair):
        raise TypeError("expert entries require weight and scale tensors")
    if layout == "nd" and any(_format_class(t) != 2 for t in pair):
        raise ValueError("raw weight and scale entries require linear ND storage")

    def expand(t, rank):
        if t.ndim == rank + 1 and t.shape[0] == 1:
            return t
        if t.ndim != rank:
            raise ValueError("list entries require a single expert with an optional leading dimension of one")
        return t.unsqueeze(0)

    expanded = expand(w, 2), expand(s, 2 if s.dtype in (torch.int16, torch.int32) else 3)
    for tensor, view in zip(pair, expanded):
        if (
            view.data_ptr() != tensor.data_ptr()
            or view.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr()
            or view.dtype != tensor.dtype
            or _format_class(tensor) != _format_class(view)
            or (layout != "nd" and not tensor.is_contiguous())
        ):
            raise ValueError("adding the expert dimension must preserve storage and format")
    if layout != "nd" and w.dtype == torch.uint8:
        owner = _nz_storage(w)
        if expanded[0] is not owner:
            expanded[0]._megamoe_nz_owner = owner
    return expanded


def _records(l1, l2, shared, layout, planar, *, fused_only=False, tiled=False):
    groups = _expert_group(l1), _expert_group(l2)
    if groups == (None, None):
        if planar is not None and _expert_group(planar) is not None:
            raise ValueError("planar_l1 must match the continuous projections")
        if not tiled or layout != "nd":
            if tiled:
                raise ValueError("supply NZ weights as independent expert lists")
            return False, [_prepare(l1, l2, shared, layout, planar, fused_only=fused_only)]
        groups = tuple(list(zip(*pair, strict=True)) for pair in (l1, l2))
    if any(g is None or not len(g) for g in groups):
        raise ValueError("supply complete nonempty lists for both projections")
    planes = [None] * len(groups[0]) if planar is None else _expert_group(planar)
    if planes is None:
        raise ValueError("planar_l1 must match the routed list")

    if not (len(planes) == len(groups[0]) == len(groups[1])):
        raise ValueError("list projections and planar_l1 must have the same expert count")

    def normalized(group):
        entries = [_single(pair, layout) for pair in group]

        def signature(entry):
            # Stride of a size-one expert dimension has no effect on address calculation.
            return tuple(
                None if t is None else (t.shape, t.dtype, t.device, t.stride()[1:], _format_class(t)) for t in entry
            )

        expected = signature(entries[0])
        if any(signature(entry) != expected for entry in entries[1:]):
            raise ValueError("all list experts must share one shape, dtype, stride, device and format")
        return entries

    records = [
        _prepare(x, y, shared, layout, p, single_expert=True, fused_only=fused_only, tiled=tiled)
        for x, y, p in zip(
            normalized(groups[0]),
            normalized(groups[1]),
            normalized(planes) if planar is not None else planes,
            strict=True,
        )
    ]
    if tiled:
        _encode_scales([s for r in records for _, s in r[:2]])
    signature = _signature(records[0])
    if any(_signature(record) != signature for record in records):
        raise ValueError("all list experts must share one shape, dtype, stride and device")
    return True, records


def _outside_capture(device):
    npu = api.npu_api()
    with npu.device(device):
        if npu.is_current_stream_capturing():
            raise RuntimeError("expert weight preparation and updates require execution outside graph capture")


def _mutation(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            _outside_capture(self._device)
            return method(self, *args, **kwargs)

    return wrapped


def _slots(record, dual):
    for pair in record[: 3 if dual else 2]:
        for t in pair:
            if t is not None:
                yield t


def _extent(tensor):
    import torch

    storage = tensor.untyped_storage()
    start = tensor.data_ptr()
    if tensor.dtype == torch.uint8:
        if tensor.storage_offset():
            raise ValueError("each NZ weight needs independent zero-offset storage")
        return start, start + storage.nbytes()
    return start, start + tensor.numel() * tensor.element_size()


def _validate_slots(records, dual):
    intervals = sorted(_extent(t) for r in records for t in _slots(r, dual))
    if any(end > start for (_, end), (start, _) in zip(intervals, intervals[1:])):
        raise ValueError("expert weight and scale storage intervals overlap")


def _signature(record):
    return tuple(
        None if t is None else (t.shape, t.dtype, t.device, t.stride()[1:] if t.shape[0] == 1 else t.stride())
        for pair in record
        for t in pair
    )


def _encode_scales(scales):
    """Encode private staging slots before publishing any expert update."""
    import torch

    raw = [s.view(torch.uint8).reshape(s.shape[1], -1) for s in scales]
    # One host read for all projections, never in forward or graph replay.
    extrema = []
    for s in raw:
        v = s.int()
        extrema.extend((v.min(), v.max()))
    bounds = torch.stack(extrema).cpu().tolist()
    if 255 in bounds:
        raise ValueError("invalid E8M0 exponent 255")
    ranges = list(zip(bounds[::2], bounds[1::2]))
    headers = torch.tensor([[lo, int(hi - lo <= 3), 255, 1] for lo, hi in ranges],
                           dtype=torch.uint8, device=raw[0].device)
    for s, (lo, hi), header in zip(raw, ranges, headers):
        bits = 2 if hi - lo <= 3 else 4 if hi - lo <= 15 else 8
        tiles, width = s.shape[0] // 256, s.shape[1]
        if width % 8:  # K128 tail uses ordinary row-major MX in this projection only.
            continue
        src = s.int().view(tiles, 16, 16, width)
        if bits != 8:
            src -= lo
        slot = s.flatten()
        stride = 256 if bits == 8 else 128
        if bits != 8:
            slot.zero_()
            slot[:4].copy_(header)
            slot = slot[32:32 + s.numel() // 2]
        # K512: N16 group, K64 pair, row, K32. K256 uses four pairs.
        full = width // 16 * 16
        for start, end, pairs in ((0, full, 8), (full, width, 4)):
            if start == end:
                continue
            v = src[..., start:end].reshape(tiles, 16, 16, -1, pairs, 2).permute(0, 3, 1, 4, 2, 5)
            if bits != 8:
                v = v[..., 0] + v[..., 1] * (1 << bits)
                if bits == 2:
                    v = v[..., ::2] + v[..., 1::2] * 16
            dst = slot.view(tiles, -1)[:, start * stride:end * stride].view(tiles, -1, pairs * 2 * stride)
            dst[..., :pairs * bits * 64].copy_(v.reshape(tiles, -1, pairs * bits * 64))


class PreparedWeights:
    fused_only = use_routed_n256 = False

    def __init__(self, l1, l2, shared, layout, planar, fused_only=False, use_routed_n256=False):
        import torch

        group = _expert_group(l1)
        if group is not None:
            weight = group[0][0]
        elif isinstance(l1, torch.Tensor):
            weight = l1
        else:
            weight = api._pair(l1, "l1_weights")[0]
        if not isinstance(weight, torch.Tensor) or weight.device.type != "npu":
            raise ValueError("expert weights require an NPU tensor")
        self._device = weight.device
        _outside_capture(self._device)
        self._lock = RLock()
        self.shared = shared
        self.use_routed_n256 = use_routed_n256
        self.fused_only = fused_only or use_routed_n256
        self.list_mode, self._records = _records(l1, l2, shared, layout, planar,
                                                fused_only=self.fused_only, tiled=use_routed_n256)

        self._dual = self._records[0][0][0].data_ptr() != self._records[0][2][0].data_ptr()
        _validate_slots(self._records, self._dual)
        if use_routed_n256:
            for record in self._records:
                for t in _slots(record, False):
                    if (not t.is_contiguous() or t.storage_offset() or t.data_ptr() % 32
                            or t.untyped_storage().nbytes() != t.numel() * t.element_size()):
                        raise ValueError("N256 requires independent, aligned physical slots")
        self._remember_storage()
        self.count = len(self._records) if self.list_mode else self._records[0][0][0].shape[0]
        self.is_bf16 = self._records[0][0][0].dtype == torch.bfloat16
        if self.is_bf16 and self.list_mode and self.count != 1:
            raise ValueError("BF16 shared expert TensorList supports at most 1 shared expert")
        self.l1, self.l2 = WeightHandle(self), WeightHandle(self)
        self._tables = {}
        self._stacked = {}
        self._retired = []
        self._retirement_batches = []
        self._exported = {}
        self._valid = True
        self._pending = set()
        self._copies_complete = True
        self._staged_aliases = {}
        self._dirty_tables = False
        if use_routed_n256 and not 1 <= self.count <= 128:
            raise ValueError("N256 requires 1..128 local experts")
        if self.list_mode:
            self._publish_tables()
            self.storage_bases.update(t.data_ptr() for t in self._tables.values())
        self.commit_prepared_update()

    @property
    def native_n256(self):
        return self.use_routed_n256

    @property
    def _table(self):
        return self._tables.get(True)

    def _addresses(self):
        return tuple(
            (_bound_weight(t).untyped_storage().data_ptr(), t.data_ptr())
            for r in self._records
            for t in _slots(r, self._dual)
        )

    def _remember_storage(self):
        self._addresses_at_bind = self._addresses()
        self.storage_bases = {base for base, _ in self._addresses_at_bind}
        self.storage_bases.update(t.data_ptr() for t in getattr(self, "_tables", {}).values())

    def _check_bindings(self):
        if any(
            t is not None and (t.data_ptr() != ptr or t.untyped_storage().data_ptr() != base)
            for views in self._exported.values()
            for pair in views.values()
            for t, ptr, base in pair
        ):
            raise RuntimeError("exported expert view storage was rebound")
        try:
            addresses = self._addresses()
        except ValueError as exc:
            raise RuntimeError("prepared weight storage was rebound") from exc
        if addresses != self._addresses_at_bind:
            raise RuntimeError("prepared weight storage was rebound")

    def _publish_tables(self):
        import torch

        if getattr(self, "is_bf16", False):
            return
        for fused, index in ((True, 0), (False, 2)):
            rows = [
                [(r[p][s].data_ptr() if r[p][s] is not None else 0) for r in self._records]
                for p, s in ((index, 0), (1, 0), (index, 1), (1, 1))
            ]
            if self.use_routed_n256:
                rows.extend([*rows[:2], [1] * self.count])
            host = torch.tensor(rows, dtype=torch.int64, device="cpu", pin_memory=True)
            self._retired.append(host)
            if fused not in self._tables:
                self._tables[fused] = torch.empty_like(host, device=self._records[0][0][0].device)
            self._tables[fused].copy_(host, non_blocking=True)
            if self.fused_only:
                break

    def _stack_pairs(self, fused):
        import torch

        pairs = []
        for projection in ((0 if fused and not self.shared else 2), 1):
            weights, scales = zip(*(record[projection] for record in self._records))
            if weights[0].dtype == torch.uint8:
                flat = [_fp4_cast(_bound_weight(w), 2).reshape(w.shape) for w in weights]
                weight = _fp4_cast(torch.cat(flat), 29)
            else:
                weight = torch.cat(weights)
            scale = (
                None
                if scales[0] is None
                else torch.cat([s.view(torch.uint8) for s in scales]).view(torch.float8_e8m0fnu)
            )
            pairs.append((weight, scale))
        return pairs

    def select(self, fused, *, address_tables=True):
        if not self._valid:
            raise RuntimeError("weight update incomplete")
        if self.fused_only and not fused:
            raise ValueError("this backend requires planar GMM1")
        if self.use_routed_n256 and not address_tables:
            raise ValueError("N256 requires native EP32")
        if self.list_mode and not address_tables:
            if fused not in self._stacked:
                self._stacked[fused] = self._stack_pairs(fused)
            return self._stacked[fused][0], self._stacked[fused][1], None
        first, second, planar = self._records[0]
        if self.shared:
            first = first if (address_tables and fused) else planar
        elif not fused:
            first = planar
        return first, second, self._tables.get(fused)

    def expert_views(self, expert=None, *, layout=None):
        import torch

        if self.use_routed_n256 and layout == "n256":
            layout = "fused"
        layout = layout or ("fused" if self.fused_only else "planar")
        if self.fused_only and layout != "fused":
            raise ValueError("no planar storage for fused-only experts")
        if layout not in ("planar", "fused"):
            raise ValueError("layout must be planar or fused")
        if expert is None:
            first = 2 if layout == "planar" else 0
            if not self.list_mode:
                return self._records[0][first], self._records[0][1]
            views = [self.expert_views(i, layout=layout) for i in range(self.count)]

            def projection(index, key):
                weights = [
                    _nz_storage(record[index][0]) if record[index][0].dtype == torch.uint8 and not self.use_routed_n256 else view[key][0]
                    for record, view in zip(self._records, views)
                ]
                return weights, [view[key][1] for view in views]

            return projection(first, "planar_l1" if first == 2 else "l1"), projection(1, "l2")
        if not 0 <= expert < self.count:
            raise IndexError("expert out of range")
        if expert in self._exported:
            return {name: tuple(entry[0] for entry in pair) for name, pair in self._exported[expert].items()}
        record = self._records[expert if self.list_mode else 0]
        i = 0 if self.list_mode else expert

        views = {}
        for name, pair in zip(("l1", "l2", "planar_l1"), record):
            if self.fused_only and name == "planar_l1":
                continue
            weight, scale = pair
            single_nz = self.list_mode and weight.dtype == torch.uint8
            physical = _bound_weight(weight) if single_nz else weight
            w = physical if single_nz and physical.ndim == 2 else weight[i]
            slices = (w, None) if scale is None else (w, scale[i])
            if any(
                v is not None and v.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
                for v, t in zip(slices, pair)
            ):
                raise RuntimeError("backend did not return a zero-copy expert view")
            if w.dtype == torch.uint8 and not self.use_routed_n256:
                _check_fp4_weight_format(w, "exported expert view")
                if single_nz and w is not physical:
                    w._megamoe_nz_owner = physical
            views[name] = slices
        self._exported[expert] = {
            name: tuple((None, 0, 0) if t is None else (t, t.data_ptr(), t.untyped_storage().data_ptr()) for t in pair)
            for name, pair in views.items()
        }
        return views

    def _versions(self):
        return tuple(
            t._version if (t is not None and not t.is_inference()) else None
            for r in self._records
            for p in r
            for t in p
        )

    def check_versions(self):
        self._check_bindings()
        if not self._valid or self._versions() != self._snapshot:
            raise RuntimeError("expert weights changed without a complete update")
        return True

    @_mutation
    def commit_prepared_update(self):
        """Publish a complete externally ordered update to all weight representations."""
        self._check_bindings()
        if self._pending and not self._copies_complete:
            raise RuntimeError("retry all experts from the incomplete update before commit")
        self._valid = False
        if self._dirty_tables:
            self._publish_tables()
            self._dirty_tables = False
        for fused, pairs in self._stacked.items():
            for dest, source in zip(pairs, self._stack_pairs(fused)):
                for dst, src_tensor in zip(dest, source):
                    if dst is not None and src_tensor is not None:
                        _copy_prepared(dst, src_tensor)
        if self._dirty_tables:
            self._publish_tables()
            self._dirty_tables = False
        if self._retired:
            event = api.npu_api().Event()
            event.record(api.npu_api().current_stream(self._records[0][0][0].device))
            self._retirement_batches.append((event, self._retired))
            self._retired = []
        self._snapshot = self._versions()
        self._pending.clear()
        self._staged_aliases.clear()
        self._valid = True

    @_mutation
    def release_retired(self):
        """Call only after the framework has drained older readers and copies."""
        self._retirement_batches = [(e, refs) for e, refs in self._retirement_batches if not e.query()]

    def _update(self, indices, records, replace):
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < len(self._records) for i in indices)
        ):
            raise ValueError("invalid updated expert indices")
        for i, r in zip(indices, records, strict=True):
            if _signature(self._records[i]) != _signature(r):
                raise ValueError("replacement must preserve weight layout")
        _validate_slots(records, self._dual)
        if replace:
            future = self._records.copy()
            for i, r in zip(indices, records):
                future[i] = r
            _validate_slots(future, self._dual)
        if self._pending.difference(indices):
            raise RuntimeError("retry all experts from the incomplete update")
        self._check_bindings()
        self._valid = False
        self._copies_complete = False
        self._pending.update(indices)
        self._dirty_tables |= replace
        self._retired.extend(records)
        if replace:
            self._retired.extend(self._records[i] for i in indices)
            for i in indices:
                self._exported.pop(i, None)
            self._records = future
            self._remember_storage()
        else:
            copies = [
                (dst, src)
                for i, new in zip(indices, records)
                for dst, src in zip(_slots(self._records[i], self._dual), _slots(new, self._dual))
                if _extent(dst) != _extent(src)
            ]
            targets = [_extent(dst) for dst, _ in copies]
            staged = []
            for dst, src in copies:
                begin, end = _extent(src)
                interval = (begin, end)
                if interval in self._staged_aliases:
                    src = self._staged_aliases[interval]
                elif any(begin < stop and start < end for start, stop in targets):
                    # Keep the pre-write value across a partial failure and retry.
                    import torch

                    src = (
                        _fp4_cast(_fp4_cast(_bound_weight(src), 2).clone(), 29)
                        if src.dtype == torch.uint8 and not self.use_routed_n256
                        else src.clone()
                    )
                    self._staged_aliases[interval] = src
                    self._retired.append(src)
                staged.append((dst, src))
            for dst, src in staged:
                _copy_prepared(dst, src)
        self._copies_complete = True
        self.commit_prepared_update()

    @_mutation
    def update(self, l1, l2, *, input_layout="nd", planar_l1=None):
        if self.list_mode:
            return self.update_experts(range(self.count), l1, l2, input_layout=input_layout, planar_l1=planar_l1)
        self._update([0], [_prepare(l1, l2, self.shared, input_layout, planar_l1, fused_only=self.fused_only)], False)

    @_mutation
    def update_experts(
        self,
        experts=_MISSING,
        l1=_MISSING,
        l2=_MISSING,
        *,
        indices=_MISSING,
        replace=False,
        input_layout="nd",
        planar_l1=None,
    ):
        if (indices is _MISSING) == (experts is _MISSING) or l1 is _MISSING or l2 is _MISSING:
            raise TypeError("supply one of indices or experts and both l1 and l2")
        selected = list(experts if indices is _MISSING else indices)
        if not self.list_mode:
            raise ValueError("update_experts requires a list owner")
        if self.use_routed_n256 and replace:
            raise ValueError("N256 physical slots cannot be rebound")
        is_list, records = _records(l1, l2, self.shared, input_layout, planar_l1,
                                    fused_only=self.fused_only, tiled=self.use_routed_n256)
        if not is_list:
            raise ValueError("supply lists of changed expert tensors")
        self._update(selected, records, replace)

    @_mutation
    def refresh_gmm1(self, indices=None, experts=None, *, source_layout=None, source=None):
        if self.fused_only and not self.use_routed_n256:
            raise ValueError("fused-only weights have no alternate GMM1 layout")
        if isinstance(indices, str):
            source, indices = indices, experts
        elif experts is not None:
            indices = experts
        source = source_layout or source or ("n256" if self.use_routed_n256 else "planar")
        if self.use_routed_n256:
            if source not in ("n256", "fused"):
                raise ValueError("N256 requires an n256 or fused source")
            source = "fused"
        self._check_bindings()
        if source not in ("planar", "fused"):
            raise ValueError("source must be planar or fused")
        indices = list(range(self.count) if indices is None else indices)
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < self.count for i in indices)
        ):
            raise ValueError("invalid expert indices")
        if not self._valid:
            raise RuntimeError("restore the incomplete weight update before refreshing GMM1")
        self._valid = False
        self._pending.update(indices if self.list_mode else [0])
        for i in indices if self.list_mode else [0]:
            first, _, planar = self._records[i]
            if not self._dual:
                continue
            src, dst = (planar, first) if source == "planar" else (first, planar)
            updated = _reorder(src, source == "fused")
            self._retired.append(updated)
            for d, value in zip(dst, updated):
                _copy_prepared(d, value)
        self.commit_prepared_update()


@dataclass(frozen=True)
class IntWeightSpec:
    """Explicit checkpoint format. LiquidQuant uses folded K-packed weights and shared activation multipliers."""

    encoding: str = "signed_group"
    group_k: int = 256
    nibble_order: str = "low_first"
    zero_mode: str = "none"
    layer_id: int = 0
    smooth_id: str = ""
    folded: bool = False

    # 判断投影是否采用带步长和偏移的 LiquidQuant 权重格式。
    @property
    def is_liquid(self):
        return self.encoding in ("liquid64", "liquid256")

    # 构建每 64 个 K 元素共享参数的规格，记录层标识、平滑向量标识和半字节顺序。
    @classmethod
    def liquid64(cls, layer_id: int, smooth_id: str, *, nibble_order="low_first"):
        """Phase-one LiquidQuant with independent step and offset per 64 K values."""
        return cls(
            "liquid64", group_k=64, nibble_order=nibble_order, layer_id=layer_id, smooth_id=smooth_id, folded=True
        )

    # 构建每 256 个 K 元素共享参数的规格，供旧权重和对应内核配套使用。
    @classmethod
    def liquid256(cls, layer_id: int, smooth_id: str, *, nibble_order="low_first"):
        """Bind a projection to the layer and Smooth identity from its checkpoint."""
        return cls("liquid256", nibble_order=nibble_order, layer_id=layer_id, smooth_id=smooth_id, folded=True)

    # 在创建权重规格时校验编码方式、分组大小和存储顺序的组合。
    def __post_init__(self):
        if not self.is_liquid and self.encoding not in ("signed_group", "unsigned_group"):
            raise ValueError(f"Unsupported INT4 encoding {self.encoding!r}")
        if self.is_liquid:
            if type(self.layer_id) is not int or self.layer_id < 0:
                raise ValueError("LiquidQuant requires a nonnegative layer_id")
            if not isinstance(self.smooth_id, str) or not self.smooth_id or self.folded is not True:
                raise ValueError("LiquidQuant requires folded weights with a smooth_id")
            if self.zero_mode != "none":
                raise ValueError("LiquidQuant uses step and offset instead of zero points")
        elif self.folded or self.smooth_id:
            raise ValueError("Smooth metadata requires LiquidQuant")
        expected_k = 64 if self.encoding == "liquid64" else 256
        if type(self.group_k) is not int or self.group_k != expected_k:
            raise ValueError(f"{self.encoding} requires group_k={expected_k}, got {self.group_k}")
        if self.nibble_order not in ("low_first", "high_first"):
            raise ValueError(f"Unsupported nibble_order {self.nibble_order!r}")
        if self.zero_mode not in ("none", "integer"):
            raise ValueError(f"Unsupported zero_mode {self.zero_mode!r}")


@dataclass(frozen=True)
class Int4Projection:
    tiles: Tensor
    scales: Tensor
    zeros: Tensor | None
    spec: IntWeightSpec
    gate_up: bool
    params: Tensor | None = None
    smooth: Tensor | None = None
    smooth_hash: str = ""

    @cached_property
    def fixpipe_scales(self):
        # 在预热阶段按 Fixpipe 的每列 64 位格式打包一次，图回放时直接使用。
        import torch_npu

        return torch_npu.npu_trans_quant_param(self.scales.flatten()).contiguous()

    def __getstate__(self):
        # 只保存模型权重。与设备相关的列系数在加载后的首次预热时生成。
        return {key: value for key, value in vars(self).items() if key != "fixpipe_scales"}

    # 恢复序列化权重，并在图捕获前将旧版 K32 布局一次性转换为当前布局。
    def __setstate__(self, state):
        state.pop("fixpipe_scales", None)
        # Upgrade previously serialized K32 pairs once, before graph capture.
        tiles = state["tiles"]
        if state["spec"].group_k == 64 and tiles.ndim == 7:
            experts, nb, groups = tiles.shape[:3]
            packed = tiles.permute(0, 1, 4, 5, 2, 3, 6).reshape(experts, nb * 256, groups * 128)
            state["tiles"] = _pack_g64(packed)
        self.__dict__.update(state)

    # 返回本层投影持有的设备张量，便于统一管理存储和生命周期。
    def tensors(self):
        if self.params is not None:
            return self.tiles, self.scales, self.params, self.smooth
        return (self.tiles, self.scales) if self.zeros is None else (self.tiles, self.scales, self.zeros)

    # 将内核使用的分块权重和参数还原为逻辑布局，供参考计算或校验。
    def unpack(self):
        """Recover the exact checkpoint bytes and logical metadata, including nibble order."""
        experts, nb, groups = self.tiles.shape[:3]
        if self.tiles.ndim == 6:
            pairs = self.tiles.permute(0, 1, 4, 2, 3, 5)
            even, odd = pairs[..., ::2], pairs[..., 1::2]
            packed = pairs.new_empty((*pairs.shape[:-1], 2, 16))
            packed[..., 0, :] = (even & 15) | (odd << 4)
            packed[..., 1, :] = (even >> 4) | (odd & 240)
            packed = packed.view(experts, nb * 256, groups * 128)
        else:
            packed = self.tiles.permute(0, 1, 4, 5, 2, 3, 6).reshape(experts, nb * 256, groups * 128)
        if self.spec.nibble_order == "high_first":
            packed = _swap_nibbles(packed)
        values = [packed]
        if self.params is not None:
            values.append(self.scales.reshape(experts, nb * 256))
            metadata = self.params.unbind(-1)
        else:
            metadata = self.tensors()[1:]
        for tensor in metadata:
            values.append(tensor.transpose(2, 3).reshape(experts, nb * 256, -1))
        if self.gate_up:
            values = [_deinterleave_gate_up_128(value) for value in values]
        return tuple(value.contiguous() for value in values)


@dataclass(frozen=True)
class Int4Weights:
    w1: Int4Projection
    w2: Int4Projection

    # 提供两层投影对应的量化规格，供缓冲区检查兼容性。
    @property
    def spec(self):
        return self.w1.spec, self.w2.spec


# 交换每个字节的高低半字节，使 K 方向的编码顺序与解码逻辑一致。
def _swap_nibbles(packed):
    return (packed >> 4) | ((packed & 15) << 4)


# 按 G64 设备解码的读取顺序重排压缩权重，逐专家处理以限制临时内存。
def _pack_g64(packed):
    """Pair q[k] and q[k+32] within a channel before uploading each K256 tile."""
    experts, n, half_k = packed.shape
    tiles = packed.new_empty((experts, n // 256, half_k // 128, 4, 256, 32))
    # Bound scratch space to one expert, even for large local expert counts.
    for src, dst in zip(packed, tiles):
        planes = src.view(n // 256, 256, half_k // 128, 4, 2, 16).permute(0, 2, 3, 1, 4, 5)
        first, second = planes.unbind(-2)
        dst[..., ::2] = (first & 15) | (second << 4)
        dst[..., 1::2] = (first >> 4) | (second & 240)
    return tiles


# 检查实际出现的最大编码与步长、偏移组合，避免并行解码时跨字节进位。
def _validate_liquid(packed, step, offset, name, group_k):
    """Check actual nibble maxima in bounded chunks before using byte arithmetic."""
    import torch

    valid = (step >= 1) & (step <= 16) & (offset >= 9) & (offset <= 247)
    if not valid.all().item():
        raise ValueError(f"{name} requires LiquidQuant step in [1,16] and offset in [9,247]")
    # A legal group need not use code 15. Only the highest *present* code matters.
    pairs = packed.view(-1, group_k // 2)
    checks = []
    for start in range(0, pairs.size(0), 65536):
        block = pairs[start : start + 65536]
        maximum = torch.maximum(block & 15, block >> 4).amax(1).int()
        span = slice(start, start + block.size(0))
        value = maximum * step.view(-1)[span].int() + offset.view(-1)[span].int()
        checks.append((value <= 255).all())
    if not torch.stack(checks).all().item():
        raise ValueError(f"{name} LiquidQuant code would overflow a byte")


# 将逻辑投影权重、通道比例和分组参数转换成设备分块布局，第一层同步交错 gate 和 up。
def _pack(raw, spec, *, gate_up, smooth):
    import torch

    name = "W1" if gate_up else "W2"
    liquid = spec.is_liquid
    if not liquid and smooth is not None:
        raise ValueError("Smooth requires LiquidQuant")
    expected = 4 if liquid else (3 if spec.zero_mode == "integer" else 2)
    if not isinstance(raw, tuple) or len(raw) != expected or not all(isinstance(t, torch.Tensor) for t in raw):
        raise TypeError(f"{name} requires a tuple of {expected} tensors for {spec.encoding}")
    packed, scales = raw[:2]
    if packed.ndim != 3 or packed.dtype != torch.uint8:
        raise ValueError(f"{name} requires uint8 [E,N,K/2]")
    experts, n, half_k = packed.shape
    if min(packed.shape) <= 0 or n % 256 or half_k % 128:
        raise ValueError(f"{name} requires positive dimensions and N,K divisible by 256, got {packed.shape}")
    groups = half_k * 2 // spec.group_k
    meta_shape = (experts, n, groups)
    if any(t.device != packed.device or not t.is_contiguous() for t in raw):
        raise ValueError(f"{name} tensors must be contiguous and on one device")
    scale_shape = (experts, n) if liquid else meta_shape
    if scales.shape != scale_shape or scales.dtype != torch.float32:
        raise ValueError(f"{name} expected FP32 scales {scale_shape}, got {scales.dtype} {scales.shape}")
    if not (torch.isfinite(scales) & (scales > 0)).all().item():
        raise ValueError(f"{name} scales must be finite and positive")
    if liquid:
        step, offset = raw[2:]
        if any(t.dtype != torch.uint8 or t.shape != meta_shape for t in (step, offset)):
            raise ValueError(f"{name} requires UINT8 step and offset {meta_shape}")
        _validate_liquid(packed, step, offset, name, spec.group_k)
        if not isinstance(smooth, torch.Tensor) or smooth.shape != (half_k * 2,) or smooth.dtype != torch.float32:
            raise ValueError(f"{name} requires a shared FP32 Smooth multiplier [{half_k * 2}]")
        if smooth.device != packed.device or not smooth.is_contiguous():
            raise ValueError(f"{name} Smooth must be contiguous on {packed.device}")
        smooth = smooth.detach().clone()
        host = smooth.cpu()
        if not (torch.isfinite(host) & (host > 0)).all().item():
            raise ValueError(f"{name} Smooth must be finite and positive")
        digest = hashlib.sha256(host.numpy().tobytes()).hexdigest()
    elif expected == 3:
        zeros = raw[2]
        signed = spec.encoding == "signed_group"
        dtype = torch.int8 if signed else torch.uint8
        low, high = (-8, 7) if signed else (0, 15)
        if zeros.dtype != dtype or zeros.shape != meta_shape:
            raise ValueError(f"{name} expected {dtype} zero points {meta_shape}")
        if not ((zeros >= low) & (zeros <= high)).all().item():
            raise ValueError(f"{name} zero points must be in [{low},{high}]")

    # 将输出通道调整为该投影使用的物理顺序，使权重与比例按同一列取值。
    def physical(tensor):
        return _interleave_gate_up_128(tensor) if gate_up else tensor

    # 将分组步长和偏移按权重块的访问顺序重排。
    def metadata(tensor):
        return physical(tensor).reshape(experts, n // 256, 256, groups).transpose(2, 3).contiguous()

    if spec.nibble_order == "high_first":
        packed = _swap_nibbles(packed)
    if spec.group_k == 64:
        tiles = _pack_g64(physical(packed))
    else:
        # [E,N256,N16,ni,K256,K32,byte] -> [E,N256,K256,K32,N16,ni,byte].
        tiles = physical(packed).reshape(experts, n // 256, 16, 16, half_k // 128, 8, 16)
        tiles = tiles.permute(0, 1, 4, 5, 2, 3, 6).contiguous()
    if liquid:
        params = torch.stack((metadata(step), metadata(offset)), dim=-1)
        channel = physical(scales).reshape(experts, n // 256, 256).contiguous()
        return Int4Projection(tiles, channel, None, spec, gate_up, params, smooth, digest)
    return Int4Projection(tiles, metadata(scales), metadata(zeros) if expected == 3 else None, spec, gate_up)


def _deinterleave_gate_up_128(tensor):
    """Restore the planar [gate | up] column order."""
    experts, columns, *tail = tensor.shape
    return (
        tensor.reshape((experts, columns // 256, 2, 128, *tail))
        .transpose(1, 2)
        .contiguous()
        .reshape((experts, columns, *tail))
    )


def prepare_weights_for_mega_moe(l1_weights, l2_weights, *, shared=False, input_layout="nd", planar_l1=None,
                                 fused_only=False, use_routed_n256=False, spec1=None, spec2=None,
                                 smooth1=None, smooth2=None):
    """整数权重按两层分组规格打包。每层输入依次是压缩权重、通道比例、步长和偏移。"""
    if any(value is not None for value in (spec1, spec2, smooth1, smooth2)):
        if shared or input_layout != "nd" or planar_l1 is not None or fused_only or use_routed_n256:
            raise ValueError("INT4 weights require planar routed ND inputs")
        if not isinstance(spec1, IntWeightSpec) or not isinstance(spec2, IntWeightSpec):
            raise TypeError("Both projections require explicit IntWeightSpec values")
        if spec1.is_liquid != spec2.is_liquid or spec1.group_k != spec2.group_k or spec1.layer_id != spec2.layer_id:
            raise ValueError("Both projections must belong to the same layer and LiquidQuant mode")
        first = _pack(l1_weights, spec1, gate_up=True, smooth=smooth1)
        second = _pack(l2_weights, spec2, gate_up=False, smooth=smooth2)
        experts, double_i, hidden = first.tiles.shape[:3]
        if second.tiles.shape[:3] != (experts, hidden, double_i // 2) or double_i % 2:
            raise ValueError("W1 and W2 must represent [E,2I,H] and [E,H,I]")
        if first.tiles.device != second.tiles.device:
            raise ValueError("W1 and W2 must be on the same device")
        return Int4Weights(first, second)
    return PreparedWeights(l1_weights, l2_weights, shared, input_layout, planar_l1, fused_only, use_routed_n256)
