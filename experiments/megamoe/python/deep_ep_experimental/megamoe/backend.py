# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""MegaMoE backend dispatch policy (Roofline-calibrated EP/shape/BS selection with automatic MTE fallback)."""

from __future__ import annotations

import math
import os

# Maximum per-rank BS supported by URMA symmetric layouts.
URMA_MAX_BS: int = 16384


def get_backend_override() -> str | None:
    raw = os.environ.get("DEEPEP_MEGAMOE_BACKEND", "").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("urma", "mte"):
        return raw
    raise ValueError("DEEPEP_MEGAMOE_BACKEND must be auto, urma, or mte")


def _board_supports_udma() -> bool:
    try:
        from deep_ep._machine import board_id, physical_device

        product = board_id(physical_device())
    except Exception:
        return True
    # 0x6C is PCIe-only (mesh_pcie) without UDMA; POD/UBX boards support MTE+UDMA.
    return product != 0x6C


def urma_min_bs(world: int, intermediate: int, topk: int, num_shared_experts: int = 0) -> int | None:
    """Roofline-calibrated minimum per-rank BS where URMA outperforms MTE.

    Communication-to-compute ratio scales inversely with effective intermediate width
    I_eff = I * (1 + 0.15 * S). URMA amortizes its fixed route/pack/CV overhead once
    total routed tokens (BS * K) reach:
      - EP4: 4.0 * I_eff
      - EP8: 4.0 * I_eff * max(1.0, I_eff / 1792.0) ** 3

    Returns None for EP sizes without a calibrated performance crossover (e.g. EP16),
    which stay on MTE unless MTE cannot support the shape or exceeds its 1 GiB SHMEM limit.
    """
    if world not in (4, 8) or intermediate <= 0 or topk <= 0 or num_shared_experts < 0:
        return None
    i_eff = float(intermediate) * (1.0 + 0.15 * float(num_shared_experts))
    scale = 1.0 if world == 4 else max(1.0, i_eff / 1792.0) ** 3
    return math.ceil(4.0 * i_eff * scale / float(topk))


def urma_config_supported(
    ext,
    world: int,
    num_experts: int,
    max_tokens: int,
    topk: int,
    hidden: int,
    intermediate: int,
    mma_type: str,
    num_shared_experts: int,
) -> bool:
    if not hasattr(ext, "urma_shape_supported"):
        return False
    if mma_type != "fp8xfp4":
        return False
    if num_experts % world != 0:
        return False
    return bool(
        ext.urma_shape_supported(
            world,
            num_experts // world,
            max_tokens,
            topk,
            hidden,
            intermediate,
            True,
            num_shared_experts,
        )
    )


def mte_config_supported(
    world: int,
    num_experts: int,
    max_tokens: int,
    topk: int,
    hidden: int,
    intermediate: int,
    mma_type: str,
    num_shared_experts: int,
) -> bool:
    if not (2 <= world <= 128 and 1 <= max_tokens <= 65536 and 1 <= topk <= 32):
        return False
    if num_experts % world != 0 or not (1 <= num_experts // world <= 128):
        return False
    if mma_type == "fp4xfp4":
        return (num_experts in (384, 448) and max_tokens <= 1024 and topk == 6
                and hidden == 5120 and intermediate == 2304 and num_shared_experts in (0, 1))
    if mma_type not in ("fp8xfp4", "fp8xfp8"):
        return False
    if not (1024 <= hidden <= 8192 and hidden % 64 == 0):
        return False
    if not (256 <= intermediate <= 4096 and intermediate % 128 == 0):
        return False
    if not (0 <= num_shared_experts <= 8) or (num_shared_experts > 0 and mma_type != "fp8xfp4"):
        return False
    return True


def select_session_backend(
    ext,
    world: int,
    num_experts: int,
    max_tokens: int,
    topk: int,
    hidden: int,
    intermediate: int,
    mma_type: str,
    num_shared_experts: int,
) -> str:
    """Decide whether SymmBuffer initializes a URMA-capable session ('urma') or pure MTE ('mte')."""
    override = get_backend_override()
    if override == "mte":
        return "mte"
    if not urma_config_supported(
        ext, world, num_experts, max_tokens, topk, hidden, intermediate, mma_type, num_shared_experts
    ):
        return "mte"
    if not _board_supports_udma():
        return "mte"
    if override == "urma":
        return "urma"
    min_bs = urma_min_bs(world, intermediate, topk, num_shared_experts)
    if min_bs is not None and min_bs <= URMA_MAX_BS and max_tokens >= min_bs:
        return "urma"
    # If MTE cannot run this shape (e.g. intermediate > 4096, hidden < 1024, or >1GiB SHMEM) while URMA can, use URMA.
    if not mte_config_supported(
        world, num_experts, max_tokens, topk, hidden, intermediate, mma_type, num_shared_experts
    ):
        return "urma"
    if hasattr(ext, "buffer_size"):
        try:
            ext.buffer_size(world, num_experts // world, max_tokens, topk, hidden, False)
        except RuntimeError:
            return "urma"
    return "mte"


def select_call_backend(
    sym_buffer,
    bs: int,
    *,
    shared_dtype=None,
    compute_replay: bool = False,
) -> str:
    """Select 'urma' or 'mte' for a specific BS/call, falling back to 'mte' when unsupported."""
    if not getattr(sym_buffer, "_urma_capable", False):
        return "mte"
    if compute_replay:
        return "mte"
    import torch

    # Shared A8W4 (uint8 packed FP4) is unsupported on URMA -> automatic fallback to MTE.
    if shared_dtype is not None and shared_dtype == torch.uint8:
        return "mte"
    override = get_backend_override()
    if override == "mte":
        return "mte"
    if not getattr(sym_buffer, "_mte_capable", True):
        return "urma"
    mte_max = getattr(sym_buffer, "_mte_max_tokens", None)
    if mte_max is not None and bs > mte_max:
        return "urma"
    if override == "urma":
        return "urma"
    world = sym_buffer.group.size()
    min_bs = urma_min_bs(
        world,
        getattr(sym_buffer, "intermediate_hidden", 0),
        getattr(sym_buffer, "num_topk", 0),
        getattr(sym_buffer, "num_shared_experts", 0),
    )
    if min_bs is None or min_bs > URMA_MAX_BS:
        return "mte"
    # Under variable_token_counts, ranks have independent local BS values and cannot do
    # a host collective on the hot/graph path; decide uniformly from buffer capacity.
    effective_bs = sym_buffer.num_max_tokens_per_rank if sym_buffer.variable_token_counts else bs
    if min_bs <= effective_bs <= URMA_MAX_BS:
        return "urma"
    return "mte"


def validate_peer_wave(world, ranks_per_node, experts, shared, hidden, intermediate, topk, capacity, mma_type,
                       preweighted, variable, need_grad):
    """Only a collective explicit request can allocate the peer queues."""
    if not (
        world == 64 and ranks_per_node == 8 and 1 <= capacity <= 1024
        and experts % world == 0 and 1 <= experts // world <= 16 and shared in (0, 1)
        and 1024 <= hidden <= 8192 and hidden % 512 == 0
        and 256 <= intermediate <= 4096 and intermediate % 256 == 0
        # Final reduction keeps all routed BF16 rows and the optional shared row in UB.
        and 1 <= topk <= 16 and (topk + shared) * hidden * 2 <= 208 * 1024
        and mma_type in ("fp8xfp4", "fp4xfp4") and preweighted and not variable and not need_grad
    ):
        raise ValueError(
            "Hybrid Wave requires fixed EP64 (8 per host), preweighted A8W4/A4W4 inference, "
            "capacity 1..1024, 1..16 routed experts per rank, S0/S1, H=1024..8192 in steps of 512, "
            "I=256..4096 in steps of 256, K=1..16 and 2 * H * (K + S) <= 208 KiB"
        )
    if (get_backend_override() is not None or not _board_supports_udma()
            or os.getenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "") not in ("", "dedicated")):
        raise ValueError("Hybrid Wave requires the auto backend and dedicated UDMA queues")

def check_wave_options(world, per_host, experts, shared, width, inner, topk, capacity, mma, pre, variable, training,
                       transport, ll, early, activation, options):
    """Resolve transport collectively, before constructing any device state."""
    if transport not in {"mte", "hybrid", "auto"} or type(ll) is not bool or (
        early is not None and type(early) is not bool
    ):
        raise ValueError("Expected auto/mte/hybrid transport and Boolean LL/reduction controls")
    for option, bound in zip(options, (32, 16, 16383, 15)):
        if type(option) is not int or not 0 <= option <= bound:
            raise ValueError(f"Schedule option must be an integer in [0,{bound}]")
    groups, slots, schedule, packed = options
    w4 = mma in {"fp4xfp4", "fp8xfp4"}
    if activation == "swiglu_soft_clamp" and mma != "fp8xfp4":
        raise ValueError("Soft clamp requires FP8xFP4")
    if mma == "fp4xfp4" and not pre:
        raise ValueError("A4W4 requires route_weight_before_quant=True")
    if (any(options) and (not w4 or variable or training)) or slots == 1:
        raise ValueError("Invalid Wave policy for this plan")
    if packed and (mma != "fp4xfp4" or world not in (8, 16, 32) or schedule or transport == "hybrid"):
        raise ValueError("A4 MTE tuning requires EP8, EP16 or EP32")
    if ll:
        if transport != "hybrid" or any(options) or early is not None or activation != "swiglu":
            raise ValueError("Explicit LL owns its schedule, activation and completion policy")
        validate_peer_wave(world, per_host, experts, shared, width, inner, topk, capacity, mma, pre, variable, training)
        return True
    shape = (world == 64 and per_host == 8 and (width, inner, topk) == (5120, 2304, 6) and experts in (384, 448)
             and shared <= 1 and capacity <= 1024 and w4 and pre and not variable and not training)
    if transport == "hybrid" or (shape and transport == "auto" and shared):
        enabled = (shape and get_backend_override() is None and _board_supports_udma()
                   and os.getenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "") in ("", "dedicated"))
        if transport == "hybrid" and not enabled:
            raise ValueError("No dedicated EP64 Hybrid transport for this shape")
    else:
        enabled = False
    if (schedule or early) and not (enabled and shared):
        raise ValueError("Wave schedule and early reduction require Hybrid S1")
    return enabled
