# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""BF16 training Timer protocol; matrix coordinates are stage-specific."""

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


def dynamic_names(count):
    # Upstream detail captures append four families directly to the base 32.
    if count == 36:
        return DYNAMIC_NAMES[:32] + DYNAMIC_NAMES[-4:]
    before_shared = DYNAMIC_NAMES.index("AIC_BW_SHARED_MX_GRAD")
    if count == before_shared + 4:
        return DYNAMIC_NAMES[:before_shared] + DYNAMIC_NAMES[-4:]
    before_shared_tokens = DYNAMIC_NAMES.index("AIV_BW_SHARED_TOKEN_QUANT")
    if count == before_shared_tokens + 4:
        return DYNAMIC_NAMES[:before_shared_tokens] + DYNAMIC_NAMES[-4:]
    if count not in (32, DYNAMIC_NAMES.index("AIV_OWNER_W1_PUSH"), before_shared, before_shared_tokens,
                     DYNAMIC_NAMES.index("AIC_PIPELINE_WAIT"), len(DYNAMIC_NAMES)):
        raise ValueError("unsupported training Timer dynamic family count")
    return DYNAMIC_NAMES[:count]


def layout(cores, capacity, *, with_waves=False, fixed_count=len(FIXED_NAMES), dynamic_count=len(DYNAMIC_NAMES)):
    if not 0 < cores <= 192 or cores % 3 or not 0 < capacity <= 16384:
        raise ValueError("invalid training Timer lane count or capacity")
    dynamic_names(dynamic_count)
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

# Device checkpoints from DEEPEP_RANK_MARKS, in writer order.
RANK_PLANNER_LANES = 32
RANK_PLANNER_MARKS = (
    "ENTRY", "HIST_BEGIN", "HIST_CORE", "HIST_JOIN", "HIST_PUBLISH",
    "PUBLISH_LOCAL", "PUBLISH_SIGNAL", "PUBLISH_PEER", "PUBLISH_JOIN", "GATHER_DMA",
    "INIT_TRANSFERS", "GATHER_JOIN", "OWNER_LOAD", "OWNER_JOIN", "DEST_QUOTA",
    "QUOTA_JOIN", "EXPERT_ALLOC", "ALLOC_JOIN", "REPLICA_MAP", "SOURCE_QUOTA",
    "SOURCE_PREFIX", "PREFIX_JOIN", "CURSOR_TOTAL", "TOTAL_JOIN", "CURSOR_PREFIX",
    "CURSOR_JOIN", "ROUTE_IDS", "RETIRE_LOCAL", "RETIRE_SIGNAL", "RETIRE_PEER",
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
    if revision != 1 or flags & 0xfe00:
        raise ValueError("unsupported Timer capture revision or flags")
    detail = bool(flags & 0x100)
    if count not in ((36, 46) if detail else (32, 42)):
        raise ValueError("Timer detail bit disagrees with family layout")
    return revision, detail, flags & 255
