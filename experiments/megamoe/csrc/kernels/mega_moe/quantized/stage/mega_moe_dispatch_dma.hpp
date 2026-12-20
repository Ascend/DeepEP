// Peer-epoch dispatch within Wave. The caller retains owner partitioning,
// prefix calculation and publication of the GMM1 tile completion counters.
#pragma once
#include <c_api/asc_simd.h>

#include "../common/mega_moe_hybrid_prefix.hpp"
#include "../common/mega_moe_utils.hpp"
#include "../common/mega_moe_peer_rows.hpp"

namespace MegaMoeOptimizedImpl {
using namespace AscendC;

// One vector covers every source. The sum counts distinct missing peers,
// independent of the number of stale expert words in each 32-byte record.
// Only a single stale peer permits a partial refresh on the next iteration.
__simd_vf__ inline void CheckPeerCountVF(__ubuf__ uint32_t* records, __ubuf__ uint32_t* counts,
                                         __ubuf__ uint32_t* status, uint32_t experts, uint32_t expectedEpoch,
                                         uint32_t nativeLengths)
{
    static_assert(AscendC::GetVecLen() == hybrid_prefix::Ranks * sizeof(uint32_t));
    auto full = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<int32_t> source, base, offset, tags;
    AscendC::Reg::RegTensor<uint32_t> mask, one, missing, word, tag, length;
    AscendC::Reg::Arange(source, 0);
    AscendC::Reg::Muls(base, source, static_cast<int32_t>(hybrid_prefix::Stride), full);
    AscendC::Reg::Muls(tags, source, 256, full);
    AscendC::Reg::Adds(tags, tags, 1, full);
    AscendC::Reg::Duplicate(mask, 0x00ffffffU, full);
    AscendC::Reg::Duplicate(one, 1U, full);
    AscendC::Reg::Duplicate(missing, 0U, full);
    for (uint32_t expert = 0U; expert < experts; ++expert) {
        AscendC::Reg::Adds(offset, base, static_cast<int32_t>(expert), full);
        AscendC::Reg::Gather(word, records, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(offset), full);
        AscendC::Reg::ShiftRights(tag, word, static_cast<int16_t>(24), full);
        AscendC::Reg::MaskReg stale, inlined;
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::NE>(stale, tag, expectedEpoch, full);
        AscendC::Reg::Select(missing, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(tags), missing, stale);

        // 00 = ordinary count, 10 = one route, 11 = two routes. Leave
        // records intact so dispatch can use the original flattened index.
        AscendC::Reg::And(word, word, mask, full);
        if (!nativeLengths) {
            AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::GE>(inlined, word, hybrid_prefix::InlineOne, full);
            AscendC::Reg::ShiftRights(tag, word, static_cast<int16_t>(hybrid_prefix::DataBits), full);
            AscendC::Reg::Sub(length, tag, one, full);
            AscendC::Reg::Select(word, length, word, inlined);
        }
        AscendC::Reg::StoreAlign(counts + expert * hybrid_prefix::Ranks, word, full);
    }
    AscendC::Reg::RegTensor<uint32_t> total;
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(total, missing, full);
    AscendC::Reg::UnalignRegForStore tail;
    AscendC::Reg::StoreUnAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(status, total, tail, 1U);
    AscendC::Reg::StoreUnAlignPost(status, tail, 0);
}

// A descriptor lives at the head of its row(s) in the existing metadata
// scratch. MTE2 publishes one read-completion event per descriptor. MTE3
// releases each physical slot, even when the next reader uses a different
// grouping. This works for a single slot and for an odd number of slots.
template <typename Config, typename Scratch, typename Progress>
__aicore__ inline void FlushPeerRows(const Config& context, const Params& params, Scratch& scratch, Progress& progress,
                                     uint32_t keep)
{
    static_assert(WEIGHT_INDEX >= hybrid_prefix::TopK && WEIGHT_INDEX < META_INFO_SIZE);
    const uint32_t bytes = context.quantTokenScaleAlignBytes;
    const uint32_t tokens = context.quantTokenAlignBytes;
    const uint32_t scales = context.quantScaleAlignBytes;
    while (progress.issuedRows - progress.retiredRows > keep) {
        const uint32_t slot = progress.retiredRows % context.bufferConfig.bufferCount;
        const uint32_t row = scratch.metaInfoTensor.GetValue(slot * INT32_PER_256B + TOKEN_ID);
        const uint32_t descriptor = scratch.metaInfoTensor.GetValue(slot * INT32_PER_256B + TOPK_INDEX);
        const uint16_t n = static_cast<uint16_t>(1U + (descriptor >> 6U));
        LocalTensor<uint8_t> data(TPosition::VECCALC, scratch.copyTmpBaseAddr + slot * bytes, n * bytes);
        WaitFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
        if (!params.tilingData->nativeLl) for (uint32_t j = 0U; j < n; ++j) {
            // The complete weight block is aligned. Copy a prefix ending
            // at word 7 so the selected weight never touches route word 0.
            const uint32_t k = (descriptor >> (3U * j)) & 7U;
            auto bits = data[j * bytes + tokens + scales].template ReinterpretCast<int32_t>();
            auto* metadata = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr) +
                             static_cast<uint64_t>(row + j) * META_INFO_SIZE;
            GlobalTensor<int32_t> weights;
            weights.SetGlobalBuffer(metadata + WEIGHT_INDEX - k);
            DataCopyPad(weights, bits, {1U, (k + 1U) * 4U, 0U, 0U, 0U});
        }
        GlobalTensor<uint8_t> payload, scale;
        payload.SetGlobalBuffer(params.workspaceInfo.dispatchRevDataPtr);
        scale.SetGlobalBuffer(params.workspaceInfo.dispatchRevScalePtr);
        DataCopyPad(payload[static_cast<uint64_t>(row) * tokens], data, {n, tokens, (bytes - tokens) / 32U, 0U, 0U});
        DataCopyPad(scale[static_cast<uint64_t>(row) * scales], data[tokens],
                    {n, scales, (bytes - scales) / 32U, 0U, 0U});
        for (uint32_t j = 0U; j < n; ++j) {
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot + j));
        }
        progress.retiredRows += n;
    }
}

__aicore__ inline uint32_t PeerRouteIndex(uint32_t word, __gm__ int32_t* indices, uint32_t ordinal)
{
    if ((word & hybrid_prefix::InlineOne) != 0U) return hybrid_prefix::Index(word, ordinal);
    return static_cast<uint32_t>(ReadGmByPassDCache(indices + ordinal));
}

__aicore__ inline uint64_t ReadRoutePair(__gm__ int32_t* list, uint32_t ordinal, uint32_t stamp, bool wait)
{
    auto* field = reinterpret_cast<__gm__ uint64_t*>(list) + ordinal;
    do {
        const uint64_t pair = asc_load_dev(field);
        if ((static_cast<uint32_t>(pair) & ~8191U) == stamp) return pair;
    } while (wait);
    return 0U;
}

template <typename Config, typename Scratch, typename Progress>
__aicore__ inline void SubmitPeerRows(const Config& context, const Params& params, GM_ADDR* winRankAddr,
                                      Scratch& scratch, uint32_t expert, const PeerTransfer& transfer,
                                      Progress& progress)
{
    const uint32_t peer = transfer.sourceRank;
    const uint32_t bytes = context.quantTokenScaleAlignBytes;
    const uint32_t capacity = context.bufferConfig.bufferCount;
    const uint32_t slotId = expert * hybrid_prefix::Ranks + peer;
    auto* indices = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.maskRecvPtr +
                                                      static_cast<uint64_t>(slotId) * context.routeIndexAlignSize);
    uint32_t word = 0U;
    const bool direct = params.tilingData->nativeLl;
    if (!direct && transfer.sourceOrdinalBegin + transfer.rowCount <= 2U) {
        const uint32_t pos = peer * hybrid_prefix::Stride + expert;
        // A compressed UB layout may borrow the start of the DMA ring for
        // the count snapshot. Its original words remain available in GM.
        if (static_cast<uint32_t>(context.bufferConfig.routeItemsPerBatch) >=
            hybrid_prefix::Ranks * hybrid_prefix::Stride) {
            word = static_cast<uint32_t>(scratch.validTopkIndexTensor.GetValue(pos));
        } else {
            auto* wire = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr);
            word = static_cast<uint32_t>(ReadGmByPassDCache(wire + pos));
        }
    }
    const uint32_t begin =
        expert == 0U ? 0U
                     : static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(expert * hybrid_prefix::Ranks - 1U));
    GlobalTensor<uint8_t> remote;
    remote.SetGlobalBuffer(winRankAddr[peer] + context.quantWinOffset);
    for (uint32_t i = 0U; i < transfer.rowCount;) {
        const uint32_t row = transfer.destinationRow + i;
        const uint32_t ordinal = transfer.sourceOrdinalBegin + i;
        const uint32_t slot = progress.issuedRows % capacity;
        const uint32_t stamp = params.peermemInfo.recordEpoch;
        const uint64_t a = direct ? ReadRoutePair(indices, ordinal, stamp, true) : 0U;
        const uint32_t first = direct ? (a & 8191U) : PeerRouteIndex(word, indices, ordinal);
        uint64_t b = 0U;
        const uint32_t token = first / hybrid_prefix::TopK;
        uint32_t second = 0U;
        uint32_t delta = 0U;
        // A 2D transfer cannot wrap the ring, the expert or an M tile.
        // Consecutive ordinals may be far apart in the source token array.
        if (i + 1U < transfer.rowCount && slot + 1U < capacity && (row - begin) % L1_TILE_M_256 != L1_TILE_M_256 - 1U &&
            row + 1U < context.maxOutputSize) {
            if (direct) b = ReadRoutePair(indices, ordinal + 1U, stamp, false);
            second = direct ? (b & 8191U) : PeerRouteIndex(word, indices, ordinal + 1U);
            if (!direct || b) delta = second / hybrid_prefix::TopK - token;
        }
        const uint32_t rows = (delta > 0U && delta <= 128U) ? 2U : 1U;
        FlushPeerRows(context, params, scratch, progress, capacity - rows);
        if (progress.issuedRows >= capacity) {
            for (uint32_t j = 0; j < rows; ++j) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot + j));
            }
        }
        LocalTensor<uint8_t> data(TPosition::VECCALC, scratch.copyTmpBaseAddr + slot * bytes, rows * bytes);
        const uint64_t offset = static_cast<uint64_t>(token) * bytes;
        if (direct) {
            // Direct inputs are two contiguous planes. The UB ring still has a
            // fixed row pitch so normal and LL share completion and retirement.
            const uint32_t x = context.quantTokenAlignBytes;
            const uint32_t sf = context.quantScaleAlignBytes;
            const uint16_t lines = static_cast<uint16_t>(rows);
            const uint32_t gap = rows == 2U ? delta - 1U : 0U;
            DataCopyPad(data, remote[token * x],
                        {lines, x, gap * x, (bytes - x) / 32U, 0U}, {false, 0U, 0U, 0U});
            DataCopyPad(data[x], remote[NativeWave::Window::Rows * x + token * sf],
                        {lines, sf, gap * sf, (bytes - sf) / 32U, 0U}, {false, 0U, 0U, 0U});
        } else if (rows == 2U) {
            DataCopyPad(data, remote[offset], {2U, bytes, (delta - 1U) * bytes, 0U, 0U}, {false, 0U, 0U, 0U});
        } else {
            DataCopy(data, remote[offset], bytes);
        }
        SetFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));

        // All supported flattened route IDs fit in the low 16 bits.
        const uint32_t tag = 0x80000000U | (peer << 16U);
        auto* metadata = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr) +
                         static_cast<uint64_t>(row) * META_INFO_SIZE;
        WriteGmByPassDCache(metadata + RANK_ID, static_cast<int32_t>(tag | first));
        if (rows == 2U) {
            WriteGmByPassDCache(metadata + META_INFO_SIZE + RANK_ID, static_cast<int32_t>(tag | second));
        }
        if (direct) {
            WriteGmByPassDCache(metadata + WEIGHT_INDEX, static_cast<int32_t>(a >> 32U));
            if (rows == 2U) WriteGmByPassDCache(metadata + META_INFO_SIZE + WEIGHT_INDEX, static_cast<int32_t>(b >> 32U));
            // One consumer per source ordinal. Clear on actual consumption, never on probe.
            WriteGmByPassDCache(indices + 2U * ordinal, 0);
            if (rows == 2U) WriteGmByPassDCache(indices + 2U * ordinal + 2U, 0);
            // The dispatch owner is the only reader of a consumed ordinal.
            // Both synchronous and deferred retirement fence these clears and
            // the immutable metadata once in PublishGmm1TileReady.
        }
        const uint32_t descriptor =
            ((rows - 1U) << 6U) | ((second % hybrid_prefix::TopK) << 3U) | (first % hybrid_prefix::TopK);
        scratch.metaInfoTensor.SetValue(slot * INT32_PER_256B + TOKEN_ID, static_cast<int32_t>(row));
        scratch.metaInfoTensor.SetValue(slot * INT32_PER_256B + TOPK_INDEX, static_cast<int32_t>(descriptor));
        progress.issuedRows += rows;
        i += rows;
    }
}
}  // namespace MegaMoeOptimizedImpl
