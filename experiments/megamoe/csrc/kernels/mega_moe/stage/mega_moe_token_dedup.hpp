// Copyright (c) 2026, Lu Lu

#ifndef MEGA_MOE_TOKEN_DEDUP_HPP
#define MEGA_MOE_TOKEN_DEDUP_HPP

#include "mega_moe_token_dispatch.hpp"

namespace MegaMoeImpl {

__aicore__ inline uint32_t DedupRouteLowerBound(const LocalTensor<int32_t>& routes, uint32_t end, uint32_t target)
{
    uint32_t begin = 0;
    while (begin < end) {
        const uint32_t mid = begin + (end - begin) / 2U;
        if (static_cast<uint32_t>(routes.GetValue(mid)) < target) {
            begin = mid + 1U;
        } else {
            end = mid;
        }
    }
    return begin;
}

// The order follows the prefix in prepass UB. Only SHMEM addresses
// use physical IDs. FIRST/LAST, buckets and synchronization stay in exec order.
template <bool ExpertOrder>
__aicore__ inline uint32_t LoadEp4Order(const Params& params, uint32_t prefixWords)
{
    if constexpr (!ExpertOrder) {
        (void)params;
        (void)prefixWords;
        return 0U;
    } else {
        auto* ptr = params.workspaceInfo.expertExecOrderPtr;
        if (ptr == nullptr) return 0U;
        LocalTensor<int32_t> local(TPosition::VECCALC, prefixWords * sizeof(int32_t), EP4_ORDER_WORDS);
        GlobalTensor<int32_t> global;
        global.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ptr));
        DataCopy(local, global, EP4_ORDER_WORDS);
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        return EP4_ORDER_WORDS;
    }
}

template <bool ExpertOrder>
__aicore__ inline uint32_t RoutePair(uint32_t exec, uint32_t world, uint32_t rank, uint32_t prefixWords)
{
    if constexpr (!ExpertOrder) {
        (void)prefixWords;
        return exec * world + rank;
    } else {
        LocalTensor<int32_t> order(TPosition::VECCALC, prefixWords * sizeof(int32_t), EP4_ORDER_WORDS);
        return static_cast<uint32_t>(order.GetValue(exec)) * world + rank;
    }
}

struct CachedDedupRoutes {
    uint32_t expert;
    uint32_t expertBegin;
    uint32_t firstRow;
    uint32_t count;
};

struct CachedDedupScratch {
    LocalTensor<int32_t> groups;
    LocalTensor<int32_t> routes;
    LocalTensor<int32_t> matches;
    LocalTensor<int32_t> experts;
    LocalTensor<int32_t> desc;
};

template <typename ActivationType, bool ExpertOrder = false>
__aicore__ inline CachedDedupRoutes IssueCachedDedupRoutes(const Params& params, const MoeStageCommonConfig& common,
                                                           const TokenDispatchConfig& config,
                                                           const TokenDispatchScratch<ActivationType>& dispatch,
                                                           uint32_t srcRank, uint32_t& expert,
                                                           LocalTensor<int32_t> routes, TEventID event,
                                                           uint32_t prefixWords = 0U)
{
    while (expert < common.moeExpertPerRank) {
        const uint32_t localExpert = expert++;
        const uint32_t pair = localExpert * common.worldSize + srcRank;
        const uint32_t begin = pair == 0U ? 0U : dispatch.cumsumInfoTensor.GetValue(pair - 1U);
        const uint32_t end = dispatch.cumsumInfoTensor.GetValue(pair);
        if (begin == end) continue;
        const uint32_t expertBegin =
            localExpert == 0U ? 0U : dispatch.cumsumInfoTensor.GetValue(localExpert * common.worldSize - 1U);
        const uint32_t physicalPair = RoutePair<ExpertOrder>(localExpert, common.worldSize, srcRank, prefixWords);
        GlobalTensor<int32_t> route;
        route.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.maskRecvPtr +
                                                                physicalPair * config.routeIndexAlignSize));
        WaitFlag<HardEvent::S_MTE2>(event);
        DataCopyPad(routes, route, {1U, (end - begin) * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(event);
        return {localExpert, expertBegin, begin, end - begin};
    }
    return {};
}

template <uint32_t TileM>
__aicore__ inline void CacheDedupMatches(const MoeStageCommonConfig& common, const MoeSyncWorkspaceLayout& sync,
                                         uint32_t tokenBegin, uint32_t tokenEnd, const CachedDedupRoutes& current,
                                         LocalTensor<int32_t> route, const CachedDedupScratch& scratch, uint32_t& used,
                                         uint32_t srcRank)
{
    const uint32_t groupWords = DedupGroupWords(common.topK);
    const uint32_t lo = tokenBegin == 0U ? 0U : DedupRouteLowerBound(route, current.count, tokenBegin * common.topK);
    // Packed EP4 strips usually match few sorted routes per expert. Test the
    // exclusive upper bound while scanning instead of a second binary search.
    if (lo == current.count) return;
    auto bucket = scratch.experts[current.expert * 3U];
    bucket.SetValue(0U, current.firstRow + lo);
    bucket.SetValue(1U, used);
    uint32_t i = lo;
    for (; i < current.count; ++i) {
        const uint32_t flat = route.GetValue(i);
        if (flat >= tokenEnd * common.topK) break;
        const uint32_t token = flat / common.topK;
        const uint32_t slot = flat - token * common.topK;
        const uint32_t row = current.firstRow + i;
        auto group = scratch.groups[(token - tokenBegin) * groupWords];
        const uint32_t mask = group.GetValue(GROUP_MASK);
        if (mask == 0U) group.SetValue(GROUP_FIRST_ROW, row);
        group.SetValue(GROUP_LAST_ROW, row);
        group.SetValue(GROUP_MASK, mask | (1U << slot));
        const uint32_t tile = (row - current.expertBegin) / TileM;
        const uint32_t readyTile = current.expertBegin / TileM + current.expert + tile;
        // Both the expert stride and tile stride are multiples of INT_CACHELINE.
        static_assert(INT_CACHELINE == (1U << EP4_COUNTER_SHIFT));
        const uint32_t counter = current.expert * sync.dispatchFlagSlotCountPerExpert + tile * INT_CACHELINE;
        auto member = group[DEDUP_GROUP_HEADER_WORDS + slot * DEDUP_MEMBER_WORDS];
        member.SetValue(MEMBER_ROW, row);
        member.SetValue(MEMBER_TILE, readyTile);
        member.SetValue(MEMBER_COUNTER, counter);
        // Keep only the latest UB descriptor index per token. The second
        // occurrence marks FIRST and each later one moves LAST forward.
        const uint32_t local = token - tokenBegin;
        if (mask) {
            const uint32_t previous = scratch.matches.GetValue(local);
            const uint32_t first = (mask & (mask - 1U)) ? 0U : DEDUP_FIRST;
            scratch.desc.SetValue(previous * DEDUP_ROW_WORDS + ROW_FLAGS, DEDUP_GROUP | first);
        }
        scratch.matches.SetValue(local, used);
        auto desc = scratch.desc[used++ * DEDUP_ROW_WORDS];
        desc.SetValue(ROW_RANK, (flat << EP4_RANK_BITS) | srcRank);
        desc.SetValue(ROW_TOPK, Ep4ReadyWord(readyTile, counter));
        desc.SetValue(ROW_FLAGS, mask ? DEDUP_GROUP | DEDUP_LAST : 0U);
    }
    bucket.SetValue(2U, i - lo);
}

__aicore__ inline void PackEp4LastRows(const CachedDedupScratch& scratch, uint32_t count, uint32_t groupWords)
{
    for (uint32_t token = 0; token < count; ++token) {
        const auto group = scratch.groups[token * groupWords];
        const uint32_t mask = group.GetValue(GROUP_MASK);
        if (!(mask & (mask - 1U))) continue;
        const uint32_t last = scratch.matches.GetValue(token);
        auto desc = scratch.desc[last * DEDUP_ROW_WORDS];
        uint32_t high = 0U, upper = 0U, top = 0U;
        // Missing members are zero from the group initialization.
        for (uint32_t slot = 0; slot < EP4_TOPK; slot += 2U) {
            const uint32_t offset = DEDUP_GROUP_HEADER_WORDS + slot * DEDUP_MEMBER_WORDS + MEMBER_ROW;
            const uint32_t lo = group.GetValue(offset);
            const uint32_t hi = group.GetValue(offset + DEDUP_MEMBER_WORDS);
            desc.SetValue(EP4_PAIR_BASE + slot / 2U, Ep4PackPair(lo, hi, slot, high, upper, top));
        }
        desc.SetValue(ROW_RANK, uint32_t(desc.GetValue(ROW_RANK)) | (upper << EP4_UPPER_SHIFT) |
                                    ((top & EP4_SPILL_BIT) << EP4_SPILL_SHIFT));
        desc.SetValue(ROW_FLAGS, DEDUP_GROUP | DEDUP_LAST | (mask << EP4_MASK_SHIFT) | (high << EP4_HIGH_SHIFT) |
                                     (top << EP4_TOP_SHIFT));
    }
}

__aicore__ inline void EmitCachedDedupRows(const Params& params, const MoeStageCommonConfig& common,
                                           const CachedDedupScratch& scratch)
{
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.dedupRowsPtr));
    // The group copy's S_MTE3 fence covers the entire descriptor table.
    for (uint32_t expert = 0; expert < common.moeExpertPerRank; ++expert) {
        const auto bucket = scratch.experts[expert * 3U];
        const uint32_t count = bucket.GetValue(2U);
        if (count == 0U) continue;
        const uint32_t first = bucket.GetValue(0U);
        const uint32_t offset = bucket.GetValue(1U);
        DataCopy(gm[uint64_t(first) * DEDUP_ROW_WORDS], scratch.desc[offset * DEDUP_ROW_WORDS],
                 count * DEDUP_ROW_WORDS);
    }
}

template <typename ActivationType, uint32_t TileM, bool ExpertOrder = false>
__aicore__ __attribute__((noinline)) void BuildCachedDedupRowDescriptors(
    const Params& params, const MoeStageCommonConfig& runtime, const MoeSyncWorkspaceLayout& sync,
    const TokenDispatchConfig& config, const TokenDispatchScratch<ActivationType>& dispatch, const AivJobContext& job)
{
    if constexpr (g_coreType == AIV) {
        static_assert(TileM == 256U);
        const auto common = Ep4StageConfig(runtime);
        const uint32_t maxTokens = DedupTokenCapacity(params.tilingData);
        const uint32_t groupWords = DedupGroupWords(common.topK);
        const uint32_t expertWords = Ops::Base::CeilAlign(common.moeExpertPerRank * 3U, 8U);
        const uint32_t prefixWords = Ops::Base::CeilAlign(common.moeExpertPerRank * common.worldSize, 8U);
        const uint32_t routeWords = Ops::Base::CeilAlign(maxTokens, 8U);
        const uint32_t orderWords = LoadEp4Order<ExpertOrder>(params, prefixWords);
        const uint32_t fixedWords = expertWords + prefixWords + orderWords + 2U * routeWords;
        // Packed EP4 keeps one previous descriptor index per token.
        constexpr uint32_t matchWords = 1U;
        const uint32_t descSlots = common.topK;
        const uint32_t wordsPerToken = groupWords + matchWords + descSlots * DEDUP_ROW_WORDS;
        const uint32_t capacity = (DEDUP_MIN_UB_BYTES / sizeof(int32_t) - fixedWords) / wordsPerToken / 32U * 32U;
        const uint32_t lanesPerRank = Ops::Base::CeilDiv(job.totalJobs, common.worldSize);
        const uint32_t tokensPerLane = Ops::Base::CeilDiv(maxTokens, lanesPerRank);
        const uint32_t target = Ops::Base::CeilAlign(tokensPerLane, 32U);
        const uint32_t chunk = target < capacity ? target : capacity;
        const uint32_t groupChunk = chunk * groupWords;
        uint32_t pos = prefixWords + orderWords;
        CachedDedupScratch scratch{};
        scratch.groups = LocalTensor<int32_t>(TPosition::VECCALC, pos * sizeof(int32_t), groupChunk);
        pos += groupChunk;
        scratch.routes = LocalTensor<int32_t>(TPosition::VECCALC, pos * sizeof(int32_t), 2U * routeWords);
        pos += 2U * routeWords;
        scratch.matches = LocalTensor<int32_t>(TPosition::VECCALC, pos * sizeof(int32_t), chunk * matchWords);
        pos += chunk * matchWords;
        scratch.experts = LocalTensor<int32_t>(TPosition::VECCALC, pos * sizeof(int32_t), expertWords);
        pos += expertWords;
        scratch.desc =
            LocalTensor<int32_t>(TPosition::VECCALC, pos * sizeof(int32_t), descSlots * chunk * DEDUP_ROW_WORDS);
        GlobalTensor<int32_t> groups;
        groups.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.dedupGroupsPtr));
        // A 192 B packed group permits arbitrary token boundaries. The
        // strided loop also covers extra strips if lanes or UB are scarce.
        const uint32_t strip = tokensPerLane < chunk ? tokensPerLane : chunk;
        const uint32_t chunks = Ops::Base::CeilDiv(maxTokens, strip);
        for (uint32_t work = job.jobIndex; work < common.worldSize * chunks; work += job.totalJobs) {
            const uint32_t rank = work / chunks;
            const uint32_t lo = (work % chunks) * strip;
            const uint32_t hi = lo + strip < maxTokens ? lo + strip : maxTokens;
            SyncFuncStatic<HardEvent::S_V, SYNC_EVENT_ID2>();
            Duplicate(scratch.groups, int32_t{0}, (hi - lo) * groupWords);
            Duplicate(scratch.experts, int32_t{0}, expertWords);
            // scratch.desc words[0..2] are overwritten by CacheDedupMatches and words[3..7]
            // are only read on DEDUP_LAST after PackEp4LastRows fills all 5 pair words.
            uint32_t expert = 0U, slot = 0U, used = 0U;
            // Both ping-pong route slots start free for MTE2; IssueCachedDedupRoutes waits on S_MTE2
            // only when it actually issues a copy, and CacheDedupMatches releases the consumed slot.
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
            auto current = IssueCachedDedupRoutes<ActivationType, ExpertOrder>(
                params, common, config, dispatch, rank, expert, scratch.routes, EVENT_ID0, prefixWords);
            SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
            while (current.count != 0U) {
                const uint32_t next = slot ^ 1U;
                auto following = IssueCachedDedupRoutes<ActivationType, ExpertOrder>(
                    params, common, config, dispatch, rank, expert, scratch.routes[next * routeWords],
                    static_cast<TEventID>(next), prefixWords);
                WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
                CacheDedupMatches<TileM>(common, sync, lo, hi, current, scratch.routes[slot * routeWords], scratch,
                                         used, rank);
                SetFlag<HardEvent::S_MTE2>(static_cast<TEventID>(slot));
                slot = next;
                current = following;
            }
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
            const uint64_t groupOffset = (uint64_t(rank) * maxTokens + lo) * groupWords;
            PackEp4LastRows(scratch, hi - lo, groupWords);
            SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID3>();
            DataCopy(groups[groupOffset], scratch.groups, (hi - lo) * groupWords);
            EmitCachedDedupRows(params, common, scratch);
            SyncFuncStatic<HardEvent::MTE3_V, SYNC_EVENT_ID2>();
        }
        SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID3>();
        auto* done = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.flagDedupPrepassPtr);
        AscendC::AtomicAdd(done, int32_t{1});
        if (GetSubBlockIdx() == 1U) WaitUntilGmFlagAtLeast(done, job.totalJobs);
    }
}

}  // namespace MegaMoeImpl

#endif
