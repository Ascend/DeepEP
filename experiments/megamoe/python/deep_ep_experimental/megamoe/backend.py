# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""MegaMoE session and per-call backend selection."""

from __future__ import annotations

import os

# Maximum per-rank BS supported by URMA symmetric layouts.
URMA_MAX_BS: int = 16384


def default_preweight(mma_type: str, capacity: int) -> bool:
    """Ordinary W4 placement. Mixed_model and model presets specify their own defaults."""
    return mma_type in ("fp8xfp4", "fp4xfp4") and capacity <= 1024


def get_backend_override() -> str | None:
    raw = os.environ.get("DEEPEP_MEGAMOE_BACKEND", "").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("urma", "mte"):
        return raw
    raise ValueError("DEEPEP_MEGAMOE_BACKEND must be auto, urma, or mte")


def _board_supports_udma() -> bool:
    try:
        from ascend_deepep._machine import board_id, physical_device

        product = board_id(physical_device())
    except Exception:
        return True
    # 0x6C is PCIe-only (mesh_pcie) without UDMA; POD/UBX boards support MTE+UDMA.
    return product != 0x6C


def urma_min_bs(world: int, intermediate: int, topk: int, num_shared_experts: int = 0) -> int | None:
    """Minimum per-rank batch for automatic URMA selection when both paths are available.

    Empirical guard bands for POD inference. Never preempt an LL-sized
    session. None disables only the performance preference, not URMA itself.
    """
    if world not in (4, 8) or intermediate <= 0 or topk <= 0 or num_shared_experts not in (0, 1):
        return None
    if world == 4:
        # Without a shared projection, defer the switch for wide experts.
        factor = 5 if num_shared_experts else 8
        minimum = max(1280, (factor * intermediate + topk - 1) // topk)
    else:
        if not num_shared_experts:
            return None
        # The EP8 advantage narrows for wider experts. Scale the floor
        # quadratically in I/K, reaching 4096 at I/K = 512.
        divisor = 64 * topk * topk
        minimum = max(2048, (intermediate * intermediate + divisor - 1) // divisor)
    return ((minimum + 255) // 256) * 256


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
    if mma_type not in ("fp4xfp4", "fp8xfp4", "fp8xfp8"):
        return False
    if not (1024 <= hidden <= 8192 and hidden % 64 == 0):
        return False
    if not (256 <= intermediate <= 4096 and intermediate % 128 == 0):
        return False
    if mma_type == "fp4xfp4":
        return hidden % 256 == 0 and topk <= num_experts and num_shared_experts in (0, 1)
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
    *,
    require_optimized: bool = False,
    postweighted_28: bool = False,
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
    # Flash prefill on 28 cores favors MTE from 3072 rows. Its segmented
    # window also handles the 16K capacity without reserving a second heap.
    if (
        postweighted_28
        and world in (8, 16)
        and 3072 <= max_tokens <= URMA_MAX_BS
        and (hidden, intermediate, topk, num_experts, num_shared_experts) == (5120, 2304, 6, 384, 1)
    ):
        return "mte"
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
            ext.buffer_size(world, num_experts // world, max_tokens, topk, hidden, require_optimized)
        except RuntimeError:
            return "urma"
    return "mte"


def select_call_backend(
    sym_buffer,
    bs: int,
    *,
    shared_dtype=None,
    compute_replay: bool = False,
    prepared=None,
) -> str:
    """Select 'urma' or 'mte' for a specific BS/call, falling back to 'mte' when unsupported."""
    if not getattr(sym_buffer, "_urma_capable", False):
        return "mte"
    if compute_replay:
        return "mte"
    # Shared A8W4 (uint8 packed FP4) is unsupported on URMA -> automatic fallback to MTE.
    if shared_dtype is not None:
        import torch

        if shared_dtype == torch.uint8:
            return "mte"
    override = get_backend_override()
    if override == "mte":
        return "mte"
    if override == "urma" or not getattr(sym_buffer, "_mte_capable", True):
        return "urma"
    world = sym_buffer.group.size()
    effective_bs = required = bs
    if sym_buffer.variable_token_counts:
        # Use the same mean load on every rank, but size MTE for the
        # negotiated upper bound. Unprepared calls only share the capacity.
        if prepared is None:
            effective_bs = required = sym_buffer.num_max_tokens_per_rank
        else:
            if bs != prepared.local_bs:
                raise ValueError("Local BS changed after collective prepare. Call prepare on all ranks before forward")
            effective_bs, required = prepared.mean_bs, prepared.bound
    mte_max = getattr(sym_buffer, "_mte_max_tokens", None)
    if mte_max is not None and required > mte_max:
        return "urma"
    min_bs = urma_min_bs(
        world,
        getattr(sym_buffer, "intermediate_hidden", 0),
        getattr(sym_buffer, "num_topk", 0),
        getattr(sym_buffer, "num_shared_experts", 0),
    )
    if min_bs is None or min_bs > URMA_MAX_BS:
        return "mte"
    if min_bs <= effective_bs <= URMA_MAX_BS:
        return "urma"
    return "mte"


def _ll_geometry(world, per_host, experts, shared, width, inner, topk, capacity, mma, pre, variable, training):
    # The directory holds one list per global expert. The reduction frame
    # includes every routed BF16 row and the optional shared output.
    return (
        2 <= world <= 64
        and per_host == min(world, 8)
        and world % per_host == 0
        and 1 <= capacity <= 1024
        and 1 <= experts <= 1024
        and experts % world == 0
        and experts // world <= 128
        and shared in (0, 1)
        and 1024 <= width <= 8192
        and width % 512 == 0
        and 256 <= inner <= 4096
        and inner % 128 == 0
        and 1 <= topk <= min(16, experts)
        and (topk + shared) * width * 2 <= 208 * 1024
        and mma in ("fp8xfp4", "fp4xfp4")
        and not training
    )


def _ll_resources(world):
    if get_backend_override() is not None:
        return False
    # Single-host LL publishes directly to SHMEM. It has no CTP queues.
    return world <= 8 or (_board_supports_udma() and os.getenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "") in ("", "dedicated"))


def ll_eligible(
    world,
    ranks_per_node,
    experts,
    shared,
    hidden,
    intermediate,
    topk,
    capacity,
    mma_type,
    preweighted,
    variable=False,
    need_grad=False,
):
    if not _ll_geometry(
        world,
        ranks_per_node,
        experts,
        shared,
        hidden,
        intermediate,
        topk,
        capacity,
        mma_type,
        preweighted,
        variable,
        need_grad,
    ):
        return False
    if not _ll_resources(world):
        return False
    from .api import _extension

    ext = _extension()
    if not ext.ll_device_supported():
        return False
    # Keep the main URMA crossover and its int64 routing.
    if mma_type == "fp8xfp4" and topk <= 8 and world in (4, 8):
        return (
            select_session_backend(
                ext,
                world,
                experts,
                capacity,
                topk,
                hidden,
                intermediate,
                mma_type,
                shared,
                require_optimized=preweighted or variable,
            )
            == "mte"
        )
    return True
