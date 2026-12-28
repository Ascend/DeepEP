"""Lossless INT4 checkpoint conversion for integer MegaMoE.

The public preparation API validates logical checkpoint metadata and creates
the physical tile layouts consumed by the AscendC LiquidQuant kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
from typing import TYPE_CHECKING

from .api import _interleave_gate_up_128

if TYPE_CHECKING:
    from torch import Tensor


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


# 在推理前校验并打包两层专家权重，保存各层平滑参数供多次前向复用。
def prepare_int8_int4_weights(
    w1, w2, *, spec1: IntWeightSpec, spec2: IntWeightSpec, smooth1=None, smooth2=None
) -> Int4Weights:
    """Pack planar [gate | up] and down. LiquidQuant takes (q4, channel_scale, step, offset)
    for each already-folded projection and FP32 activation multipliers [H] and [I].
    """
    if not isinstance(spec1, IntWeightSpec) or not isinstance(spec2, IntWeightSpec):
        raise TypeError("Both projections require explicit IntWeightSpec values")
    if spec1.is_liquid != spec2.is_liquid or spec1.group_k != spec2.group_k or spec1.layer_id != spec2.layer_id:
        raise ValueError("Both projections must belong to the same layer and LiquidQuant mode")
    first = _pack(w1, spec1, gate_up=True, smooth=smooth1)
    second = _pack(w2, spec2, gate_up=False, smooth=smooth2)
    experts, double_i, hidden = first.tiles.shape[:3]
    if second.tiles.shape[:3] != (experts, hidden, double_i // 2) or double_i % 2:
        raise ValueError("W1 and W2 must represent [E,2I,H] and [E,H,I]")
    if first.tiles.device != second.tiles.device:
        raise ValueError("W1 and W2 must be on the same device")
    return Int4Weights(first, second)


def _deinterleave_gate_up_128(tensor):
    """Restore the planar [gate | up] column order."""
    experts, columns, *tail = tensor.shape
    return (
        tensor.reshape((experts, columns // 256, 2, 128, *tail))
        .transpose(1, 2)
        .contiguous()
        .reshape((experts, columns, *tail))
    )
