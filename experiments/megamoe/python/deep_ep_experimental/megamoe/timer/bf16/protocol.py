# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""Training Timer layouts. The public FIXED_NAMES and DYNAMIC_NAMES retain the BF16 ABI."""

MAGIC = 0x44455054524E5431
VERSION = 1
FORWARD_WAVE_VERSION = 2
BACKWARD_WAVE_VERSION = 3
HEADER_WORDS = 16
METADATA_WORDS = 7
CYCLE_TO_US = 1000.0
FIXED_NAMES = [
    "KERNEL_TIMING",
    "AIV_INPUT_CROSS_RANK_SYNC",
    "AIV_INIT_ROUTING",
    "AIV_GATHER_TOPK_WEIGHTS",
    "AIV_BUFFER_INIT",
    "AIV_COUNT_EXCHANGE",
    "AIV_SAVE_STATE",
    "AIV_FINAL_CROSS_RANK_WAIT",
    "AIV_UNPERMUTE",
    "AIV_BW_GATHER",
    "AIV_BW_RESTORE_TABLE",
    "AIV_BW_UNPERMUTE",
    "AIV_BW_DP_REDUCE",
    "AIV_BW_TOPK_UNPERMUTE",
    "AIV_RESET",
    "AIV_SAVE_DISPATCH_WEIGHTS",
    "AIC_SHARED_GATE_UP",
    "AIV_SHARED_SWIGLU",
    "AIC_SHARED_DOWN",
    "AIV_SHARED_ADD",
    "AIC_BW_SHARED_INPUTS",
    "AIV_BW_SHARED_SWIGLU",
    "AIC_BW_SHARED_GRADS",
    "AIV_BW_SHARED_ADD",
    "AIV_BW_REPLAY_PUBLISH",
    "AIV_BW_REDISPATCH_X",
    "AIC_ROUTE_PREP_WAIT",
    "AIV_SHARED_GATE_WAIT",
    "AIC_SHARED_ACTIVATION_WAIT",
    "AIC_BW_SHARED_DX",
]
DYNAMIC_NAMES = [
    "AIV_DISPATCH",
    "AIC_GMM1_WAIT",
    "AIC_GMM1_UB_WAIT",
    "AIC_GMM1",
    "AIV_SWIGLU_WAIT",
    "AIV_SWIGLU",
    "AIV_SAVE_GATE_UP",
    "AIC_GMM2_WAIT",
    "AIC_GMM2_UB_WAIT",
    "AIC_GMM2",
    "AIV_COMBINE_WAIT",
    "AIV_COMBINE",
    "AIV_BW_DISPATCH",
    "AIC_BW_RECOMPUTE",
    "AIC_BW_DHP_WAIT",
    "AIC_BW_DHP_UB_WAIT",
    "AIC_BW_DHP",
    "AIV_BW_SWIGLU_GRAD_WAIT",
    "AIV_BW_SWIGLU_GRAD",
    "AIV_BW_DECODE_GATE_UP",
    "AIC_BW_DX_WAIT",
    "AIC_BW_DO_REUSE_WAIT",
    "AIC_BW_DX_UB_WAIT",
    "AIC_BW_DX",
    "AIV_BW_COMBINE_WAIT",
    "AIV_BW_COMBINE",
    "AIC_BW_DW1",
    "AIC_BW_DW2_WAIT",
    "AIC_BW_DW2",
    "AIV_BW_DP_SEND",
    "AIV_SYNC_WAIT",
    "AIC_SYNC_WAIT",
    "AIV_BW_OWNER_DW1_WAIT",
    "AIV_BW_OWNER_DW2_WAIT",
    "AIV_BW_OWNER_DW1_SUM",
    "AIV_BW_OWNER_DW2_SUM",
    "AIV_W1_STRIPE_READY",
    "AIV_W2_STRIPE_READY",
    "AIV_W1_FIRST_STRIPE_COPY",
    "AIV_W2_FIRST_STRIPE_COPY",
    "AIC_REPLICA_INPUT_WAIT",
    "AIC_REPLICA_W1_WAIT",
    "AIV_OWNER_W1_PUSH",
    "AIV_OWNER_W2_PUSH",
    "AIV_BW_REPLICA_W2_PREFETCH",
    "AIV_BW_REPLICA_W1_PREFETCH",
    "AIC_BW_REPLICA_WAIT",
]


def layout(cores, capacity, *, with_waves=False, fixed_count=len(FIXED_NAMES), dynamic_count=len(DYNAMIC_NAMES)):
    if not 0 < cores <= 192 or cores % 3 or not 0 < capacity <= 16384:
        raise ValueError("invalid training Timer lane count or capacity")
    items = fixed_count + dynamic_count * capacity
    stride = (items * 2 + 15) // 16 * 16
    count_stride = (dynamic_count + 15) // 16 * 16
    counts = HEADER_WORDS + cores * stride
    metadata = counts + cores * count_stride
    waves = metadata + cores * dynamic_count * capacity * METADATA_WORDS
    wave_stride = (items + 15) // 16 * 16
    return dict(
        cores=cores,
        capacity=capacity,
        stride=stride,
        count_stride=count_stride,
        counts=counts,
        metadata=metadata,
        waves=waves,
        wave_stride=wave_stride,
        elements=waves + (cores * wave_stride if with_waves else 0),
    )


# Keep the stable prefix shared, then follow the two distinct device enums.
# The P50 renderer also loads this file directly, without importing Torch.
W8A8_FIXED_NAMES = FIXED_NAMES[:20] + [
    "AIV_BW_REDISPATCH_X",
    "AIC_BW_SHARED_INPUTS",
    "AIV_BW_SHARED_SWIGLU",
    "AIC_BW_SHARED_GRADS",
    "AIV_BW_SHARED_ADD",
    "AIC_BW_SHARED_DW2",
    "AIC_BW_SHARED_DW1_GATE",
    "AIC_BW_SHARED_DX_GATE",
    "AIC_BW_SHARED_DW1_UP",
    "AIC_BW_SHARED_DX_UP",
]
W8A8_DYNAMIC_NAMES = DYNAMIC_NAMES[:32] + [
    "AIV_BW_OWNER_DW1_WAIT",
    "AIV_BW_OWNER_DW1_SUM",
    "AIV_BW_OWNER_DW2_WAIT",
    "AIV_BW_OWNER_DW2_SUM",
    "AIV_REPLICA_W1",
    "AIV_REPLICA_W2",
    "AIV_OWNER_W1_PUSH",
    "AIV_OWNER_W2_PUSH",
    "AIC_BW_SHARED_MX_GRAD",
    "AIV_BW_SHARED_TOKEN_QUANT",
    "AIC_PIPELINE_WAIT",
    "AIV_PIPELINE_WAIT",
    "AIC_PIPELINE_PUBLISH",
    "AIV_PIPELINE_PUBLISH",
]
UNIFIED_FIXED_NAMES = FIXED_NAMES[:20] + [
    "AIV_BW_REPLAY_PUBLISH",
    "AIV_BW_REDISPATCH_X",
    "AIC_ROUTE_PREP_WAIT",
    "AIV_SHARED_GATE_WAIT",
    "AIC_SHARED_ACTIVATION_WAIT",
    "AIC_BW_SHARED_DX",
    "AIC_BW_SHARED_INPUTS",
    "AIV_BW_SHARED_SWIGLU",
    "AIC_BW_SHARED_GRADS",
    "AIV_BW_SHARED_ADD",
    "AIC_BW_SHARED_DW2",
    "AIC_BW_SHARED_DW1_GATE",
    "AIC_BW_SHARED_DX_GATE",
    "AIC_BW_SHARED_DW1_UP",
    "AIC_BW_SHARED_DX_UP",
]
UNIFIED_DYNAMIC_NAMES = DYNAMIC_NAMES[:32] + [
    "AIV_BW_OWNER_DW1_WAIT",
    "AIV_BW_OWNER_DW1_SUM",
    "AIV_BW_OWNER_DW2_WAIT",
    "AIV_BW_OWNER_DW2_SUM",
    "AIV_W1_STRIPE_READY",
    "AIV_W2_STRIPE_READY",
    "AIV_W1_FIRST_STRIPE_COPY",
    "AIV_W2_FIRST_STRIPE_COPY",
    "AIC_REPLICA_INPUT_WAIT",
    "AIC_REPLICA_W1_WAIT",
    "AIV_REPLICA_W1",
    "AIV_REPLICA_W2",
    "AIV_OWNER_W1_PUSH",
    "AIV_OWNER_W2_PUSH",
    "AIV_BW_REPLICA_W2_PREFETCH",
    "AIV_BW_REPLICA_W1_PREFETCH",
    "AIC_BW_REPLICA_WAIT",
    "AIC_BW_SHARED_MX_GRAD",
    "AIV_BW_SHARED_TOKEN_QUANT",
    "AIC_PIPELINE_WAIT",
    "AIV_PIPELINE_WAIT",
    "AIC_PIPELINE_PUBLISH",
    "AIV_PIPELINE_PUBLISH",
]


def dynamic_names(count):
    # Upstream detail captures append four families directly to the base 32.
    if count == 36:
        return W8A8_DYNAMIC_NAMES[:32] + W8A8_DYNAMIC_NAMES[-4:]
    before_shared = W8A8_DYNAMIC_NAMES.index("AIC_BW_SHARED_MX_GRAD")
    if count == before_shared + 4:
        return W8A8_DYNAMIC_NAMES[:before_shared] + W8A8_DYNAMIC_NAMES[-4:]
    before_shared_tokens = W8A8_DYNAMIC_NAMES.index("AIV_BW_SHARED_TOKEN_QUANT")
    if count == before_shared_tokens + 4:
        return W8A8_DYNAMIC_NAMES[:before_shared_tokens] + W8A8_DYNAMIC_NAMES[-4:]
    if count in (51, 55):
        return UNIFIED_DYNAMIC_NAMES[:count]
    if count not in (
        32,
        W8A8_DYNAMIC_NAMES.index("AIV_OWNER_W1_PUSH"),
        before_shared,
        before_shared_tokens,
        W8A8_DYNAMIC_NAMES.index("AIC_PIPELINE_WAIT"),
        len(W8A8_DYNAMIC_NAMES),
    ):
        raise ValueError("unsupported training Timer dynamic family count")
    return W8A8_DYNAMIC_NAMES[:count]


# Device checkpoints from DEEPEP_RANK_MARKS, in writer order.
RANK_PLANNER_LANES = 32
RANK_PLANNER_MARKS = (
    "ENTRY",
    "HIST_BEGIN",
    "HIST_CORE",
    "HIST_JOIN",
    "HIST_PUBLISH",
    "PUBLISH_LOCAL",
    "PUBLISH_SIGNAL",
    "PUBLISH_PEER",
    "PUBLISH_JOIN",
    "GATHER_DMA",
    "INIT_TRANSFERS",
    "GATHER_JOIN",
    "OWNER_LOAD",
    "OWNER_JOIN",
    "DEST_QUOTA",
    "QUOTA_JOIN",
    "EXPERT_ALLOC",
    "ALLOC_JOIN",
    "REPLICA_MAP",
    "SOURCE_QUOTA",
    "SOURCE_PREFIX",
    "PREFIX_JOIN",
    "CURSOR_TOTAL",
    "TOTAL_JOIN",
    "CURSOR_PREFIX",
    "CURSOR_JOIN",
    "ROUTE_IDS",
    "RETIRE_LOCAL",
    "RETIRE_SIGNAL",
    "RETIRE_PEER",
    "RETIRE_JOIN",
)


def schema(flags, count):
    """Header revision, explicit detail bit, original low path flags.

    The old 36-family layout was used both with and without the four
    detail slots. Keep its historical name mapping but never claim detail
    for such an ambiguous capture.
    """
    revision = flags >> 16
    if revision == 0:
        return (0, None if count == 36 else count in (44, 45, 46), flags)
    if revision != 1 or flags & 0xFE00:
        raise ValueError("unsupported Timer capture revision or flags")
    detail = bool(flags & 0x100)
    if count not in ((36, 46, 55) if detail else (32, 42, 51)):
        raise ValueError("Timer detail bit disagrees with family layout")
    return revision, detail, flags & 255


def training_layout(fixed, count, flags, abi=None):
    """Select the writer before interpreting event numbers or path flags.

    Revision-tagged recordings are W8A8. Older BF16 and native W8A8
    share some family counts. Use the capture manifest when present.
    """
    if fixed == len(UNIFIED_FIXED_NAMES):
        if flags >> 16:
            revision, detail, path_flags = schema(flags, count)
            resolved = abi or "w8a8"
            names = (
                UNIFIED_DYNAMIC_NAMES[:32] + UNIFIED_DYNAMIC_NAMES[-4:]
                if count == 36
                else UNIFIED_DYNAMIC_NAMES[:count]
            )
            return resolved, UNIFIED_FIXED_NAMES, names, revision, detail, path_flags
        if count not in (32, 36, 51, 55):
            raise ValueError("inconsistent unified training Timer event schema")
        return abi or "bf16", UNIFIED_FIXED_NAMES, UNIFIED_DYNAMIC_NAMES[:count], 0, count in (36, 55), flags
    if abi is None:
        if flags >> 16 or count in (41, 42, 45, 46) or (count == 44 and fixed != 29):
            abi = "w8a8"
        elif fixed in (25, 30) and flags in (0, 2) and count in (32, 36, 38, 40):
            # Unversioned W8A8 writers record 0 (recompute) or 2 (saved).
            abi = "w8a8"
        else:
            abi = "bf16"
    if abi == "bf16":
        # A BF16 header uses bit 8 for decoupled SwiGLU, not Timer detail.
        if flags >> 16 or fixed not in (15, 16, 26, 29, 30) or count not in (32, 36, 38, 40, 44, 47):
            raise ValueError("inconsistent BF16 training Timer event schema")
        return abi, FIXED_NAMES[:fixed], DYNAMIC_NAMES[:count], 0, None, flags
    if abi not in ("w8a8", "flexbal", "native") or fixed not in (15, 16, 25, 30):
        raise ValueError("inconsistent W8A8 training Timer event schema")
    revision, detail, path_flags = schema(flags, count)
    if abi == "native":
        if count not in (32, 36):
            raise ValueError("inconsistent W8A8 native Timer event schema")
        detail = count == 36
    return abi, W8A8_FIXED_NAMES[:fixed], dynamic_names(count), revision, detail, path_flags
