"""Independent CPU Golden for the LiquidQuant logical checkpoint.

The reference uses logical checkpoint tensors and wide integer arithmetic.
It deliberately avoids the device tile decoder and production kernel helpers,
so layout and numerical comparisons can catch bugs in those implementations.
"""

from __future__ import annotations


# 将参考权重转换为指定 K 分组和半字节顺序的 LiquidQuant 表示。
def liquid_quantize(folded, *, group_k=256, high_first=False):
    """Create test weights from an already smoothed FP32 or BF16 [E,N,K] tensor."""
    import torch

    if group_k not in (64, 256):
        raise ValueError("LiquidQuant requires groups of 64 or 256")
    if folded.ndim != 3 or folded.shape[-1] % 256 or not folded.is_floating_point():
        raise ValueError("Expected floating point [E,N,K] with K divisible by 256")
    if folded.device.type != "cpu" or not torch.isfinite(folded).all():
        raise ValueError("Expected finite CPU weights")
    w = folded.float()
    channel = w.abs().amax(-1).clamp_min(1e-12) / 119
    w8 = torch.round(w / channel.unsqueeze(-1)).clamp(-119, 119).int().unflatten(-1, (-1, group_k))
    lo, hi = torch.aminmax(w8, dim=-1)
    step = ((hi - lo + 7) // 15).clamp_min(1)
    code = torch.round((w8 - lo.unsqueeze(-1)).float() / step.unsqueeze(-1)).clamp(0, 15).byte().flatten(-2)
    even, odd = code[..., ::2], code[..., 1::2]
    low, high = (odd, even) if high_first else (even, odd)
    return low + high * 16, channel, step.byte(), (lo + 128).byte()


# 按原始分组参数还原单个专家的权重，作为设备解码的独立对照。
def restore(raw, expert, *, high_first=False):
    """Use signed wide integers, independent of tile order and device XOR."""
    import torch

    packed, _, step, offset = raw
    low = packed[expert].int() % 16
    high = packed[expert].int() // 16
    pair = (high, low) if high_first else (low, high)
    code = torch.stack(pair, -1).reshape(low.size(0), step.size(-1), -1)
    value = code * step[expert].int().unsqueeze(-1) + offset[expert].int().unsqueeze(-1) - 128
    if value.min() < -128 or value.max() > 127:
        raise ValueError("LiquidQuant result does not fit INT8")
    return value.flatten(1)


# 按行峰值对参考激活做 INT8 量化，返回编码及反量化比例。
def quantize(values):
    """Quantize reference rows and return integer codes plus FP32 scales."""
    import torch

    scale = values.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    return torch.round(values / scale).clamp(-127, 127).int(), scale


# 按 TopK 分配逐专家计算两层投影，生成校验融合前向所需的参考结果。
def forward(x, ids, probs, w1, w2, smooth1, smooth2, *, high_first=(False, False)):
    """Evaluate logical weights in global expert order using CPU tensors.

    Each expert result is restored to its original TopK slot before the final
    weighted sum. Route execution remains independent from the device path.
    """
    import torch

    check_integer_routing(ids.tolist(), probs.tolist(), w1[0].size(0), ids.size(1))
    q, sx = quantize(x.float() * smooth1)
    slots = torch.zeros((*ids.shape, x.size(1)), dtype=torch.bfloat16)
    for e in ids[ids >= 0].unique().tolist():
        tokens, indices = torch.where(ids == e)
        dot1 = q[tokens] @ restore(w1, e, high_first=high_first[0]).T
        y1 = (dot1.float() * sx[tokens] * w1[1][e]).bfloat16()
        gate, up = y1.float().chunk(2, -1)
        act = (gate * torch.sigmoid(gate) * up).bfloat16()
        qa, sa = quantize(act.float() * smooth2)
        dot2 = qa @ restore(w2, e, high_first=high_first[1]).T
        y2 = (dot2.float() * sa * w2[1][e]).bfloat16()
        qr, sr = quantize(y2.float())
        slots[tokens, indices] = (qr.float() * sr).bfloat16()
    total = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.size(1)):
        total += slots[:, slot].float() * probs[:, slot, None]
    return total.bfloat16()


def check_integer_routing(indices, weights, num_experts, num_topk):
    """整数路径允许用 -1 屏蔽路由槽位，并要求对应权重为零。"""
    from .validation import check_routing

    check_routing(indices, weights, num_experts, num_topk, allow_mask=True)
    for token, (ids, probs) in enumerate(zip(indices, weights)):
        if any(expert == -1 and weight != 0 for expert, weight in zip(ids, probs)):
            raise ValueError(f"token={token}: invalid routes require zero weight")
