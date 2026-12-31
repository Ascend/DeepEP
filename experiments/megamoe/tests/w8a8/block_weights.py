# Copyright (c) 2026, Lu Lu
"""Prepare fixed 32x32 MXFP8 weights in the two layouts consumed by the training benchmark."""

from importlib import import_module
from unittest.mock import patch


def w8a8_module(op, *, balanced=False):
    """Resolve the implementation used by this buffer, including legacy flat wheels."""
    api = getattr(op, "_training_api", None)
    package = api.__package__ if api is not None else "deep_ep_experimental.megamoe"
    # flexbal_train also serves unbalanced calls. Never select a package from
    # op.flexbal alone or mask a broken split ABI by falling back to the shim.
    return import_module("._w8a8_flexbal" if balanced else "._w8a8", package)


def weight_cache_hooks(op, reference):
    """Patch the weight quantizers at their actual call sites in grouped runs."""
    common = w8a8_module(op)
    hooks = [(common, "_quantize"), (reference, "feature_quant")]
    shared = w8a8_module(op, balanced=True) if getattr(op, "flexbal", False) else common
    if hasattr(shared, "_shared_w1_transposed"):
        hooks.append((shared, "_shared_w1_transposed"))
    return hooks


def block_quant(weight):
    import torch
    import torch_npu

    return torch_npu.npu_dynamic_block_mx_quant(weight.contiguous(), dst_type=torch.float8_e4m3fn, round_mode="rint")


def row_major_operands(weights, *, backward=False, recompute=False):
    """Derive row-major operands from the exact same 2D blocks as the canonical run."""
    import torch
    from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight

    stream = torch.npu.current_stream()
    operands = []
    for index, weight in enumerate(weights):
        forward = None
        if not backward or (recompute and index == 0):
            # The [E,K,N] bytes also serve dgrad. Restore the forward scale's [E,K/64,N,2] axes.
            scale = weight.forward_pair[1]
            raw_scale = scale.view(torch.uint8).transpose(1, 2).contiguous().view(scale.dtype)
            forward = (weight.dgrad_pair[0], raw_scale)
        operands.append(
            PreparedW8A8Weight(
                forward,
                weight.dgrad_pair if backward else None,
                stream,
                stream.record_event(),
                forward_row_major=forward is not None,
            )
        )
    return tuple(operands)


def raw_training_snapshot(weights, *, sym_buffer=None):
    """Keep both directions and the version-checked shared bundle for FlexBal."""
    raw = tuple(
        opnd._replace(dgrad_pair=base.dgrad_pair)
        for opnd, base in zip(row_major_operands(weights), weights, strict=True)
    )
    if hasattr(weights, "shared"):
        from deep_ep_experimental.megamoe._w8a8_flexbal import _PreparedWeightsWithShared

        raw = _PreparedWeightsWithShared(raw, weights.shared)
    if sym_buffer is not None:
        from deep_ep_experimental.megamoe import register_w8a8_weights

        raw = register_w8a8_weights(raw, sym_buffer=sym_buffer)
    return raw


def routed_layout_info(mode, save_type, operands, sources):
    """Describe the actual execution planes after any symmetric staging."""
    return {
        "mode": mode,
        "gmm1_save_type": save_type,
        "weights": [
            {
                "name": name,
                "forward_row_major": opnd.forward_row_major,
                "data_shape": list(opnd.forward_pair[0].shape),
                "data_stride": list(opnd.forward_pair[0].stride()),
                "scale_shape": list(opnd.forward_pair[1].shape),
                "scale_stride": list(opnd.forward_pair[1].stride()),
                "reuses_fp8_storage": opnd.forward_pair[0].data_ptr() == orig.dgrad_pair[0].data_ptr(),
            }
            for name, opnd, orig in zip(("w1", "w2"), operands, sources, strict=True)
        ],
    }


class BlockWeights:
    def __init__(self):
        self.operands = {}
        self.shared_transpose = None

    @staticmethod
    def key(w):
        # The shared weight packer drops the singleton expert dimension.
        return (w.data_ptr(), w.numel(), w.shape[-2:], w.stride()[-2:])

    def register(self, w, q, scale):
        self.operands[self.key(w)] = q, scale

    def prepare(self, w, *, shared_gate_up=False):
        import torch

        q, scale, scale_t = block_quant(w)
        wt = w.transpose(-2, -1)
        qt = q.view(torch.uint8).transpose(-2, -1).contiguous().view(q.dtype)
        st = scale_t.transpose(-3, -2).contiguous()
        self.register(w, q, scale)
        self.register(wt, qt, st)
        if shared_gate_up:
            gate, up = w[0].chunk(2)
            f = gate.size(0)
            for i, half in enumerate((gate, up)):
                self.register(half, q[0].narrow(0, i * f, f), scale[0].narrow(0, i * f, f))
                self.register(
                    half.T, qt[0].narrow(1, i * f, f).contiguous(), st[0].narrow(1, i * (f // 64), f // 64).contiguous()
                )
            # The shared dX kernel consumes gate.T stacked above up.T.
            self.shared_transpose = tuple(
                torch.cat([self.operands[self.key(half.T)][j].view(torch.uint8) for half in (gate, up)]) for j in (0, 1)
            )
            data, scales = self.shared_transpose
            self.shared_transpose = data.view(q.dtype), scales.flatten(1)

    def get(self, w):
        q, scale = self.operands[self.key(w)]
        return q.view_as(w), scale.view(*w.shape[:-1], w.size(-1) // 64, 2)

    def install(self, stack, op):
        import torch

        _w8a8 = w8a8_module(op)
        row_quant = _w8a8._quantize

        def quantize(value):
            if self.key(value) in self.operands:
                q, scale = self.get(value)
                return q, scale.view(torch.float8_e8m0fnu)
            return row_quant(value)

        if hasattr(_w8a8, "_shared_weight_operand"):
            block_operand = _w8a8._shared_weight_operand

            def weight_operand(weight):
                matrix = weight.reshape(-1, weight.shape[-1])
                if self.key(matrix) not in self.operands:
                    return block_operand(matrix)
                q, scale = self.get(matrix)
                return q, scale.view(torch.uint8).flatten(1)

            stack.enter_context(patch.object(_w8a8, "_shared_weight_operand", weight_operand))
        else:
            stack.enter_context(patch.object(_w8a8, "_quantize", quantize))
        if self.shared_transpose is not None:
            stack.enter_context(patch.object(_w8a8, "_shared_w1_transposed", lambda w: self.shared_transpose))
