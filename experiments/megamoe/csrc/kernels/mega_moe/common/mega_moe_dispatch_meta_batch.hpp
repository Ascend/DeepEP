// Copyright (c) 2026, FlexBal contributors
#pragma once
#include <cstdint>

namespace MegaMoeImpl {
using namespace AscendC;

// A single ring slot is enough to gather one 32-byte Top8 suffix per GET.
// The kernel supplies the types here so a host test can replay the same DMA
// shapes, metadata layout and publication order against synchronous tensors.
template <class Context, class Parameters, class Segment>
__aicore__ inline bool UseDispatchMetaBatch(const Context& context, const Parameters& params, const Segment& segment)
{
    constexpr uint32_t window = MegaMoeTransport::kLegacyDispatchWindowRows;
    const auto& ws = params.workspaceInfo;
    const auto& t = *params.tilingData;
    const uint32_t required = MegaMoeTransport::kFlexMetaBatch | MegaMoeTransport::kFlexDirectRows;
    const uint32_t offset = context.quantTokenAlignBytes + context.quantScaleAlignBytes;
    const uint32_t probAlign = t.topK ? ((t.topK * 4U + 31U) / 32U) * 32U : 0U;
    return (t.udmaStages & required) == required && t.topK >= 1U && t.topK <= 32U && !t.bf16Dispatch && !t.scratchWaveSlots &&
           ws.dispatchStaging && ws.dispatchRowPitch && !ws.waveRowDelta && ws.savedRoutesPtr &&
           !ws.savedDispatchBf16Ptr && !ws.savedDispatchFp8Ptr && !ws.savedDispatchScalePtr &&
           segment.sourceRank != ws.trainingRank && segment.rowCount > 1 &&
           context.receiveRows == window && context.slotBytes >= window * probAlign &&
           offset % 32U == 0U && offset + probAlign <= context.wireBytes && context.wireBytes <= ws.dispatchRowPitch;
}

// PrefetchDispatchRows has retired all GETs for [done, done+count). Touch
// only the Top8 bits. The MX payload and scales stay in their final GM layout.
template <class Context, class Workspace, class Segment>
__aicore__ inline void StoreDispatchMetaBatch(const Context& context, const Workspace& ws,
                                              const Segment& segment, LocalTensor<int32_t> indices,
                                              LocalTensor<int32_t> rows, uint32_t done, uint32_t count,
                                              uint32_t topK = 8U)
{
    static_assert(INT32_PER_256B == 8);
    const uint32_t first = uint32_t(segment.dstRow) + done;
    const uint32_t saved = uint32_t(segment.savedRow) + done;
    const uint32_t offset = context.quantTokenAlignBytes + context.quantScaleAlignBytes;
    const uint32_t probAlign = ((topK * 4U + 31U) / 32U) * 32U;
    const uint32_t probInts = probAlign / 4U;
    GlobalTensor<int32_t> packet;
    packet.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
        ws.dispatchRevDataPtr + uint64_t(first) * ws.dispatchRowPitch + offset));
    packet.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    DataCopyPad(rows, packet, {static_cast<uint16_t>(count), probAlign, ws.dispatchRowPitch - probAlign, 0U, 0U},
                {false, 0U, 0U, 0U});
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID0>();
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t index = indices.GetValue(segment.indexOffset + done + i);
        const uint32_t slot = topK == 8U ? (index & 7U) : (index % topK);
        const uint32_t tokenId = topK == 8U ? (index >> 3U) : (index / topK);
        const uint32_t at = i * INT32_PER_256B;
        // Read before replacing this row in place. Because probInts >= 8,
        // writing row i at i*8 never overwrites unread row j>i at j*probInts.
        const int32_t bits = rows.GetValue(i * probInts + slot);
        rows.SetValue(at + RANK_ID, int32_t(segment.sourceRank));
        rows.SetValue(at + TOKEN_ID, int32_t(tokenId));
        rows.SetValue(at + TOPK_INDEX, int32_t(slot));
        rows.SetValue(at + WEIGHT_INDEX, bits);
        rows.SetValue(at + SAVED_ROW_INDEX, int32_t(saved + i));
        rows.SetValue(at + SAVED_RUN_LENGTH_INDEX, ws.savedGateUpPtr ? int32_t(segment.rowCount - done - i) : 0);
        rows.SetValue(at + 6U, 0);
        rows.SetValue(at + 7U, 0);
    }
    GlobalTensor<int32_t> metadata, routes;
    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws.metaInfoPtr));
    routes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws.savedRoutesPtr));
    SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID0>();
    DataCopy(metadata[uint64_t(first) * INT32_PER_256B], rows, count * INT32_PER_256B);
    DataCopy(routes[uint64_t(saved) * INT32_PER_256B], rows, count * INT32_PER_256B);
    // The next receive (batch or ordinary ring) starts with an MTE2 write
    // to this same slot. PublishGmm1TileReady still fences MTE3 to Scalar.
    SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID0>();
}
}  // namespace MegaMoeImpl
