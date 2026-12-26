"""Eager INT4 integer execution for bring-up on CPU and Ascend.

This module is the readable tensor-level implementation used by the eager
diagnostic path and UTs. The production static URMA path launches the
AscendC kernels in ``liquid.hpp`` and ``liquid_gmm.hpp`` instead.
"""

from __future__ import annotations

from .int4_weights import Int4Projection


# 按 token 平滑并量化激活，返回整数行与恢复浮点值所需的比例。
def quantize_rows(x, smooth=None, *, liquid=False):
    """Quantize each activation row to signed INT8 and return its FP32 scale.

    ``smooth`` is applied before finding the row maximum. The optional
    ``liquid`` mode keeps the minimum-scale convention used by LiquidQuant
    when the input row is all zero.
    """
    import torch

    values = x.float()
    if smooth is not None:
        values = values * smooth
    maximum = values.abs().amax(dim=-1)
    # Scalar division may lower to reciprocal multiplication on NPU and flip RNE ties.
    divisor = torch.full_like(maximum, 127.0)
    if liquid or smooth is not None:
        scales = maximum.clamp_min(1e-12) / divisor
    else:
        scales = torch.where(maximum == 0, 1.0, maximum / divisor)
    codes = torch.round(values / scales[:, None]).clamp(-127, 127).to(torch.int8)
    return codes, scales


# 取出指定专家的压缩权重和分组参数，恢复整数矩阵乘需要的权重。
def _decode_groups(weight: Int4Projection, expert):
    """Expand one expert from its physical tiles to [groups,N,256]."""
    import torch

    tiles = weight.tiles[expert]
    nb, groups = tiles.shape[:2]
    if weight.tiles.ndim == 6:
        pairs = tiles.permute(1, 0, 3, 2, 4)
        codes = torch.cat((pairs & 15, pairs >> 4), dim=-1).reshape(groups, nb * 256, 256)
    else:
        pairs = tiles.permute(1, 0, 3, 4, 2, 5).reshape(groups, nb * 256, 128)
        codes = torch.stack((pairs & 15, pairs >> 4), dim=-1).reshape(groups, nb * 256, 256)
    if weight.params is not None:
        # K256 tiles contain four consecutive K64 parameter rows per output channel.
        group_k = weight.spec.group_k
        codes = codes.view(groups, nb * 256, 256 // group_k, group_k)
        params = weight.params[expert].reshape(nb, groups, 256 // group_k, 256, 2)
        params = params.permute(1, 0, 3, 2, 4).reshape(groups, nb * 256, 256 // group_k, 1, 2)
        step, offset = params.unbind(-1)
        # Preparation checked every code against the byte carry bound.
        return ((codes * step + offset) ^ 128).view(torch.int8).flatten(2)
    if weight.spec.encoding == "signed_group":
        codes = (codes ^ 8).to(torch.int8) - 8
    else:
        codes = codes.to(torch.int8)
    if weight.zeros is not None:
        zeros = weight.zeros[expert].transpose(0, 1).reshape(groups, nb * 256, 1)
        codes = codes - zeros.to(torch.int8)
    return codes


# 对整数激活和权重执行矩阵乘，保留 INT32 累加结果。
def _integer_mm(lhs, rhs):
    """Run an INT32-accumulating integer matmul on NPU or the CPU fallback."""
    import torch

    if lhs.device.type == "npu":
        import torch_npu

        unit = torch.ones(1, device=lhs.device, dtype=torch.float32)
        return torch_npu.npu_quant_matmul(lhs, rhs, unit, output_dtype=torch.int32)
    return lhs.int() @ rhs.int()


# 分组计算投影并应用量化比例，得到当前专家的浮点输出。
def _group_project(q, sx, weight, expert, codes):
    """Compute one expert projection in K-group order with FP32 rescaling.

    The explicit group loop preserves the reference accumulation order and
    makes the grouped weight format independently testable.
    """
    groups, columns, _ = codes.shape
    lhs = q.reshape(q.size(0), groups, 256).transpose(0, 1).contiguous()
    partials = _integer_mm(lhs, codes.transpose(1, 2))
    scales = weight.scales[expert].transpose(0, 1).reshape(groups, columns)
    products = partials.float() * scales[:, None, :]
    # Group order is part of the contract, including FP32 rounding after each addition.
    total = products[0]
    for group in range(1, groups):
        total = total + products[group]
    return (total * sx[:, None]).bfloat16()


# 根据权重编码方式选择投影算法，将量化激活映射到专家输出通道。
def project(q, sx, weight: Int4Projection, expert):
    """LiquidQuant restores signed bytes before one full-K INT32 dot product."""
    codes = _decode_groups(weight, expert)
    groups, columns, _ = codes.shape
    rows = q.size(0)
    if weight.params is None:
        result = _group_project(q, sx, weight, expert, codes)
    else:
        matrix = codes.transpose(0, 1).reshape(columns, groups * 256)
        dot = _integer_mm(q, matrix.T)
        channel_scale = weight.scales[expert].reshape(1, columns)
        result = (dot.float() * sx[:, None] * channel_scale).bfloat16()
    if weight.gate_up:
        result = result.reshape(rows, columns // 256, 2, 128).transpose(1, 2).reshape(rows, columns)
    return result


# 对一个专家串联 gate/up 投影、SwiGLU、中间量化和 down 投影。
def expert_forward(q, sx, weights, expert):
    """Run FC1, SwiGLU, intermediate quantization, FC2, and return quantization.

    This helper computes one expert in isolation. Routing and cross-rank
    communication are performed by the caller.
    """
    import torch

    gate, up = project(q, sx, weights.w1, expert).float().chunk(2, dim=1)
    liquid = weights.w1.params is not None
    if liquid:
        silu = gate * torch.sigmoid(gate)
    else:
        silu = gate / (1.0 + torch.exp((-gate).clamp(-80, 80)))
    qa, sa = quantize_rows((silu * up).bfloat16(), weights.w2.smooth)
    y2 = project(qa, sa, weights.w2, expert)
    return quantize_rows(y2, liquid=liquid)


# 按槽位顺序恢复各专家输出并乘路由权重求和，可在加权前复现 BF16 舍入。
def reduce_slots(q, scales, route_weights, *, round_bf16=False):
    """Accumulate dequantized expert contributions in original TopK order.

    The ordered FP32 sum makes this eager path deterministic. ``round_bf16``
    models the legacy intermediate BF16 rounding point for comparisons.
    """
    import torch

    result = torch.zeros((q.shape[0], q.shape[2]), device=q.device, dtype=torch.float32)
    for slot in range(q.shape[1]):
        contribution = q[:, slot].float() * scales[:, slot, None]
        if round_bf16:
            contribution = contribution.bfloat16().float()
        result.add_(contribution * route_weights[:, slot, None])
    return result.bfloat16()
