# Copyright (c) 2026, FlexBal contributors
"""Single-layer training adapter. No framework import or device allocation on import."""

from .api import SymmBuffer, build_mode
from ._w8a8_api import prepare_w8a8_weights
from .validation import collective_check


class FlexBalTrain:
    """Collectively prepare a registered layer, reuse it for microbatches, then close.

    Call prepare after every weight update, only after all backwards using the
    previous layer version finish. Calls on one instance must be serialized.
    """

    def __init__(self, group, *, max_recv_tokens=None, ranks_per_node=None, gmm1_save_type="bf16"):
        self._group = group
        self._capacity = max_recv_tokens
        self._gmm1_save_type = gmm1_save_type
        self._ranks_per_node = ranks_per_node
        self._buffer = self._snapshot = None

    def prepare(self, x, w1, w2, sw1, sw2):
        """Infer dimensions from BF16 X, routed W1/W2 and the matching shared expert."""
        import torch

        error = shape = None
        weights = w1, w2, sw1, sw2
        try:
            if build_mode() not in ("full", "w8a8_train"):
                raise RuntimeError("FlexBalTrain requires a full or w8a8_train wheel")
            m, h = x.shape
            home, width, f = w2.shape
            shape = m, h, f, home
            if (
                width != h
                or w1.shape != (home, 2 * f, h)
                or home * self._group.size() != 256
                or sw1.shape != (1, 2 * f, h)
                or sw2.shape != (1, h, f)
            ):
                raise ValueError("Expected routed [E/EP,2F,H], [E/EP,H,F] and one matching shared expert")
            if any(
                t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous() or t.is_inference()
                for t in (x, *weights)
            ):
                raise ValueError("Expected contiguous versioned BF16 inputs on the same device")
            if self._buffer is not None and (m, h, f) != self._shape:
                raise ValueError("Close the previous layer before changing dimensions")
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            error = str(exc)
        collective_check(self._group, "FlexBalTrain prepare", error, (shape, self._buffer is None))
        if self._buffer is None:
            self._buffer = SymmBuffer(
                self._group,
                256,
                m,
                8,
                h,
                f,
                mma_type="fp8xfp8",
                need_grad=True,
                ranks_per_node=self._ranks_per_node,
                max_recv_tokens=self._capacity,
                num_shared_experts=1,
                shared_precision="mxfp8",
                shared_weight_quant="2d",
                gmm1_save_type=self._gmm1_save_type,
                shared_gmm1_save_type="bf16",
                save_dispatched_x=False,
                flexbal=True,
                flexbal_proportional=True,
                fuse_shared_and_redispatch=True,
            )
            self._shape = m, h, f
        self._buffer.prepare(m)
        # The slot may have been partially overwritten if quantization fails.
        self._snapshot = None
        try:
            prepared = prepare_w8a8_weights(
                w1, w2, weight_quant="2d", sym_buffer=self._buffer, symmetric_layer=0, shared_weights=(sw1, sw2)
            )
            versions = tuple(t._version for t in weights)
        except Exception as exc:
            error = str(exc)
        collective_check(self._group, "FlexBalTrain weight registration", error)
        self._snapshot = weights, versions, prepared
        return self

    def __call__(
        self,
        x,
        topk_idx,
        topk_weights,
        *,
        out=None,
        activation_clamp=None,
        weight_grad_dtype=None,
        weight_grad_out=None,
    ):
        """Return the differentiable output. No registration, plan search or CPU routing here."""
        if self._snapshot is None:
            raise RuntimeError("Call prepare before FlexBalTrain")
        weights, versions, prepared = self._snapshot
        if any(t._version != version for t, version in zip(weights, versions)):
            raise RuntimeError("Weights changed after prepare. Refresh all ranks before another forward")
        import torch
        from ._w8a8_flexbal import run

        w1, w2, sw1, sw2 = weights
        y, _ = run(
            torch.empty_like(x) if out is None else out,
            x,
            topk_idx,
            topk_weights,
            w1,
            w2,
            self._buffer,
            None,
            activation_clamp,
            sw1,
            sw2,
            prepared,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out,
            return_counts=False,
        )
        return y

    def close(self):
        """Collectively release the layer after all its backwards have finished."""
        self._snapshot = None
        if self._buffer is not None:
            self._buffer.destroy()
            self._buffer = None
