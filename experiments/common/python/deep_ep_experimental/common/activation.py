# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""Activation parameters for BF16 and LatentMegaMoE, without importing torch."""

from ctypes import c_float
import math

_KIMI_SITU_BETA_GATE_DEFAULT = 4.0
_KIMI_SITU_BETA_UP_DEFAULT = 25.0


def _activation_name(activation):
    return str(activation).strip().lower().replace("-", "").replace("_", "")


def _resolve_activation(activation, clamp):
    """Normalize (activation, activation_clamp) into (name, beta1, beta2).

    SwiGLU keeps the dsv4 hard clamp: clamp is a nonnegative float or None.
    SiTU-GLU (Kimi K3) softcaps both branches with beta * tanh(x / beta):
    clamp is a (beta_gate, beta_up) tuple, beta_gate must be positive, and
    beta_up of None or 0 selects the linear up branch (0.0 sentinel end to
    end). clamp=None defaults to Kimi K3's (4.0, 25.0). A bare float with
    situglu is rejected so the two families cannot be mixed up.
    """
    name = _activation_name(activation)
    if name not in ("swiglu", "situglu"):
        raise NotImplementedError(f"activation must be 'swiglu' or 'situglu', got {activation!r}")
    if name == "swiglu":
        if isinstance(clamp, (tuple, list)):
            raise TypeError("activation_clamp for swiglu must be a float or None, not a tuple")
        limit = 0.0 if clamp is None else float(clamp)
        if limit < 0 or not math.isfinite(limit) or not math.isfinite(c_float(limit).value):
            raise ValueError("activation_clamp must be a finite nonnegative float or None")
        return name, limit, 0.0
    if isinstance(clamp, (int, float)) and not isinstance(clamp, bool):
        raise TypeError(
            "activation='situglu' requires activation_clamp as a (gate, up) tuple of softcap betas, "
            f"got a float {clamp!r}"
        )
    if clamp is None:
        betas = (_KIMI_SITU_BETA_GATE_DEFAULT, _KIMI_SITU_BETA_UP_DEFAULT)
    else:
        if not isinstance(clamp, (tuple, list)) or len(clamp) != 2:
            raise ValueError(f"activation_clamp for situglu must be (beta_gate, beta_up), got {clamp!r}")
        betas = (
            _KIMI_SITU_BETA_GATE_DEFAULT if clamp[0] is None else float(clamp[0]),
            0.0 if clamp[1] is None else float(clamp[1]),
        )
    if betas[0] <= 0:
        raise ValueError(f"activation_clamp[0] (beta_gate) must be positive, got {betas[0]!r}")
    if betas[1] < 0:
        raise ValueError(f"activation_clamp[1] (beta_up) must be None/0 (linear up) or positive, got {betas[1]!r}")
    if not all(math.isfinite(v) and math.isfinite(c_float(v).value) for v in betas):
        raise ValueError("activation_clamp betas must be finite and representable as float32")
    return name, betas[0], betas[1]


def _shared_activation(gate, up, clamp, activation_args):
    import torch
    import torch.nn.functional as F

    if activation_args.get("activation") == "situglu":
        beta_gate, beta_up = activation_args["beta_gate"], activation_args["beta_up"]
        if beta_up:
            up = beta_up * torch.tanh(up / beta_up)
        return beta_gate * torch.tanh(gate / beta_gate) * torch.sigmoid(gate) * up
    if clamp is not None:
        gate = torch.clamp(gate, max=clamp)
        up = torch.clamp(up, min=-clamp, max=clamp)
    return F.silu(gate) * up


def shared_ffn(x, w1, w2, betas, *, activation="swiglu", fused_situ=None):
    import torch.nn.functional as F

    # Preserve each expert's [gate, up] ordering. Sum all expert outputs in FP32.
    total = None
    if fused_situ is not None:
        # One dense projection for all experts; each [token, expert] row is [Gate | Up].
        s, width, _ = w1.shape
        gate_up = F.linear(x, w1.flatten(0, 1)).reshape(-1, width)
        tmp = fused_situ(gate_up, *betas).view(x.shape[0], s, width // 2)
    for index, (first, second) in enumerate(zip(w1.unbind(), w2.unbind())):
        if fused_situ is not None:
            act = tmp[:, index].contiguous()
        else:
            gate, up = F.linear(x, first).float().chunk(2, dim=-1)
            if activation == "swiglu":
                act = _shared_activation(gate, up, betas, {})
            else:
                act = _shared_activation(
                    gate, up, None, dict(activation="situglu", beta_gate=betas[0], beta_up=betas[1])
                )
        contribution = F.linear(act.to(x.dtype), second).float()
        total = contribution if total is None else total + contribution
    return total.to(x.dtype)
