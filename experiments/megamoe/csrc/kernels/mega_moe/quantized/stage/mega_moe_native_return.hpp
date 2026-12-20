// Return transport for the native EP64 Wave. Reuse the main URMA queue
// implementation so SQ publication, CQ ownership and wrap handling stay shared.
#pragma once

#include "../common/mega_moe_utils.hpp"
#include "../common/mega_moe_peer_policy.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"

namespace MegaMoeOptimizedImpl {

// One input and one output advance per invocation, including empty experts.
__aicore__ inline __gm__ int32_t* PeerEpochSlot(const PeermemInfo& mem, uint32_t core)
{
    return reinterpret_cast<__gm__ int32_t*>(mem.rankSyncInWorldPtr + RANK_SYNC_COUNTER_OFFSET_BYTES +
                                             static_cast<uint64_t>(core) * RANK_SYNC_COUNTER_SLOT_BYTES);
}

namespace NativeReturns {
constexpr uint32_t ReadyBytes = 32U;
constexpr uint32_t ListRows = 64U;
constexpr uint32_t TagsBase = 2U * ListRows;
constexpr uint32_t RowBytes = FLASH_PEER_HIDDEN * sizeof(bfloat16_t);
static_assert(NativeWave::Window::Width == FLASH_PEER_HIDDEN && NativeWave::Window::Routes == FLASH_PEER_TOPK);

// At one token per AIV the existing ordered rank close is enough to
// qualify each of its six contributors. All ranks use the same launch BS.
__aicore__ inline bool RankRelease(uint32_t bs)
{
    return bs <= NativeWave::Window::Peers;
}

// Each token has six independent writers and a 32-byte readiness record.
// Use the odd input epoch as the row stamp, leaving zero for unused slots.
__aicore__ inline uint32_t ReadyByte(uint32_t flat)
{
    return (flat / FLASH_PEER_TOPK) * ReadyBytes + (flat % FLASH_PEER_TOPK) * sizeof(uint32_t);
}

__aicore__ inline void RecordRows(const PeermemInfo& mem, uint32_t owner, uint32_t rows)
{
    auto* slot = mem.rankSyncInWorldPtr + (NativeWave::Window::Statistics - EXCEPTION_DUMP_REGION_SIZE) + owner * 64U;
    WriteGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(slot), rows);
}

struct State {
    MegaMoeUrma::DirectUrmaLane links[2];
    uint32_t active = 0U;
    uint32_t rows = 0U;
    uint32_t pending[2]{};
    uint32_t limit[2]{};
    uint32_t threshold = 0U;
    bool rankRelease = false;
    int32_t stamp = 0;
    uint64_t marker = 0U;
    uint64_t resultBase = 0U;
    uint64_t readyBase = 0U;
    uint64_t rankSignal = 0U;

    __aicore__ inline uint32_t Init(const Params& params, uint32_t rank, uint32_t owner)
    {
        const auto& mem = params.peermemInfo;
        const auto& t = *params.tilingData;
        const auto plane = ReturnPlane(rank, owner);
        auto* table = reinterpret_cast<__gm__ uint64_t*>(t.llChannels);
        for (uint32_t i = 0U; i < 2U; ++i) {
            const uint32_t peer = owner + i * FLASH_PEER_OWNERS;
            if (UseLocalCombine(rank, peer, t.dispatchRanksPerNode) || !table ||
                !asc_load_dev(table + plane * NativeWave::Window::Peers + peer))
                continue;
            auto& link = links[i];
            link.Init(t.llChannels, peer, plane, NativeWave::Window::Peers);
            limit[i] = ReturnBatchRows(t.bs, link.sqDepth);
            if (limit[i] && link.cqDepth > 1U) active |= 1U << i;
        }
        auto* epoch = PeerEpochSlot(mem, GetBlockIdx());
        stamp = ReadGmByPassDCache(epoch);
        if (active) {
            // The counter itself advances while the final CQE can still be in
            // flight. Keep the DMA source in the unused half until Drain().
            static_assert(RANK_SYNC_COUNTER_SLOT_BYTES >= 64U);
            marker = reinterpret_cast<uint64_t>(epoch + 8U);
            WriteGmByPassDCache(epoch + 8U, static_cast<int32_t>(static_cast<uint32_t>(stamp) + 1U));
            WriteGmByPassDCache(epoch + 9U, stamp);
            asc_sync_data_barrier(DSB_DDR);
            resultBase = EXCEPTION_DUMP_REGION_SIZE + (mem.combineSendPtr - mem.rankSyncInWorldPtr);
            readyBase = EXCEPTION_DUMP_REGION_SIZE + (mem.llReadyPtr - mem.rankSyncInWorldPtr);
            rankSignal = EXCEPTION_DUMP_REGION_SIZE + rank * INT_CACHELINE * sizeof(int32_t);
            rankRelease = RankRelease(t.bs);
            threshold = rankRelease ? (t.bs <= 32U ? 2U : 3U) : ReturnFlushThreshold(t.bs);
        }
        return active;
    }

    // RO payloads first, then ordered releases. Exactly one CQE is requested
    // per doorbell, including the rank close when the last batch was full.
    __aicore__ inline void Submit(uint32_t i, const LocalTensor<int32_t>& list, bool close)
    {
        auto& link = links[i];
        const uint32_t n = pending[i];
        if (rankRelease) {
            // A partial doorbell must still produce one ordered CQE. The
            // extra word in this sender's cache line is never a release.
            // Only the final SO below may publish the even output epoch.
            static_assert(INT_CACHELINE > 1);
            if (!close)
                link.WriteWqe(rankSignal + sizeof(int32_t), marker + sizeof(int32_t), sizeof(int32_t), true, true);
        } else {
            for (uint32_t r = 0U; r < n; ++r) {
                const uint32_t dst = list.GetValue(i * ListRows + r);
                link.WriteWqe(readyBase + dst, marker + sizeof(int32_t), sizeof(int32_t), true, !close && r + 1U == n);
            }
        }
        if (close) {
            if (n == 0U) link.EnsureSpace(1U, 1U);
            link.WriteWqe(rankSignal, marker, sizeof(int32_t), true, true);
        }
        link.Commit();
        pending[i] = 0U;
    }

    __aicore__ inline void Append(uint32_t i, uint32_t flat, uint64_t source, LocalTensor<int32_t>& list)
    {
        auto& link = links[i];
        // Reserve a full batch up front. Polling for a credit held by an
        // unsubmitted row on this same queue would never make progress.
        if (pending[i] == 0U) link.EnsureSpace((rankRelease ? 1U : 2U) * limit[i] + 1U, 1U);
        link.WriteWqe(resultBase + flat * RowBytes, source, RowBytes, false, false);
        if (!rankRelease) list.SetValue(i * ListRows + pending[i], static_cast<int32_t>(ReadyByte(flat)));
        if (++pending[i] == limit[i]) Submit(i, list, false);
    }

    __aicore__ inline void Progress(const LocalTensor<int32_t>& list)
    {
        for (uint32_t i = 0U; i < 2U; ++i) {
            if (!(active & (1U << i))) continue;
            if (pending[i] >= threshold)
                Submit(i, list, false);
            else
                links[i].PollOne();
        }
    }

    // Retire pending source reads without sending the end-of-rank marker.
    // The same owner and monotonic SQ/CQ cursors continue on the next slice.
    __aicore__ inline void RetireSources(const LocalTensor<int32_t>& list)
    {
        for (uint32_t lane = 0U; lane < 2U; ++lane) {
            if (pending[lane] != 0U) Submit(lane, list, false);
        }
        Drain(active);
    }

    __aicore__ inline void Poll()
    {
        if (active & 1U) links[0].PollOne();
        if (active & 2U) links[1].PollOne();
    }

    __aicore__ inline void Drain(uint32_t posted)
    {
        Poll();
        if (posted & 1U) links[0].Drain();
        if (posted & 2U) links[1].Drain();
    }
};

}  // namespace NativeReturns
}  // namespace MegaMoeOptimizedImpl
