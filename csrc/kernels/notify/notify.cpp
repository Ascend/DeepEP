// Copyright (c) 2026, Lu Lu

#include "kernel_operator.h"
#include "simt_api/device_functions.h"
#include "shmem.h"
#include "../common.hpp"
#include "launch.hpp"
#include "tiling.hpp"
#include "profile.hpp"
#include "../dispatch/tiling.hpp"
#include "../dispatch/peer_order.hpp"

using namespace AscendC;
namespace {
#if !defined(CATLASS_ARCH) || CATLASS_ARCH == 3510
#include "../dispatch/peer_plan.hpp"
constexpr uint32_t kSimtThreads = 128U;
constexpr uint32_t kSimtCores = ascend_deepep::kNotifyCores;
constexpr uint32_t kTileTokens = ascend_deepep::kNotifyLocalTopkTileTokens;
constexpr uint32_t kMetaFields = ascend_deepep::kNotifyLocalTopkRouteMetaFields;
// Wire fields pack rank <= 511 and top-k positions <= 15.
// Forward column 0 stores token_end; source rank is the partition index.
// Weight return IDs encode (src_rank * tokens + token_id) * topk + topk_id.
constexpr uint32_t kWireRankMask = 0x1ffU;
constexpr uint32_t kWireTopkMask = 0xfU;
constexpr uint32_t kWirePrimaryTopkShift = 9U;
constexpr uint32_t kWireSecondaryTopkShift = 13U;

template <uint32_t CoreCount = kSimtCores, bool RankDedup = false>
__simt_vf__ __launch_bounds__(128) inline void ParseLocalTopkTokensVf(__gm__ ascend_deepep::topk_idx_t* topk_idx,
                                                                      __gm__ int64_t* server_mask,
                                                                      __gm__ int32_t* route_meta, uint32_t rank,
                                                                      uint32_t world, uint32_t tokens, uint32_t topk,
                                                                      uint32_t experts, uint32_t chunk_tokens,
                                                                      uint32_t core, __ubuf__ int32_t* routes_ub)
{
    const uint32_t local_experts = experts / world;
    const uint32_t tiles = (uint64_t(tokens) + kTileTokens - 1U) / kTileTokens;
    const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
    // 每个线程独占一个 token，沿用原 tile/core 归属，方便后续本核有序计数。
    for (uint32_t local_token = threadIdx.x; local_token < local_tiles * kTileTokens; local_token += kSimtThreads) {
        const uint32_t token = (core + local_token / kTileTokens * CoreCount) * kTileTokens + local_token % kTileTokens;
        if (token >= tokens) {
            continue;
        }
        int32_t expert_ids[16];
        int32_t rank_primary[16];
        int32_t rank_slot[16];
        int32_t first_slot[64];
        for (uint32_t server = 0; server < 64U; ++server) {
            first_slot[server] = -1;
        }
        const uint64_t base = uint64_t(token) * topk;
        uint64_t mask = 0;
        int32_t local_primary = -1;
        for (uint32_t k = 0; k < topk; ++k) {
            const int64_t value = asc_ldcg(topk_idx + base + k);
            const int32_t expert = value >= 0 && uint64_t(value) < experts ? int32_t(value) : -1;
            expert_ids[k] = expert;
            if (expert >= 0) {
                if constexpr (RankDedup) {
                    int32_t primary = int32_t(k), slot = 0;
                    for (uint32_t previous = 0; previous < k; ++previous) {
                        if (expert_ids[previous] < 0) continue;
                        if (expert_ids[previous] / int32_t(local_experts) == expert / int32_t(local_experts)) {
                            primary = rank_primary[previous];
                            slot = rank_slot[previous];
                            break;
                        }
                        slot += rank_primary[previous] == int32_t(previous);
                    }
                    rank_primary[k] = primary;
                    rank_slot[k] = slot;
                    mask |= uint64_t(1) << uint32_t(slot);
                } else {
                    const uint32_t peer = uint32_t(expert) / local_experts;
                    const uint32_t server = peer / 8U;
                    mask |= uint64_t(1) << server;
                    if (first_slot[server] < 0) first_slot[server] = int32_t(k);
                    if (peer == rank && local_primary < 0) local_primary = int32_t(k);
                }
            }
        }
        if constexpr (!RankDedup) {
            if (local_primary >= 0) first_slot[rank / 8U] = local_primary;
        }
        asc_stcg(server_mask + token, int64_t(mask));
        for (uint32_t k = 0; k < topk; ++k) {
            const int32_t expert = expert_ids[k];
            int32_t primary = -1;
            int32_t gateway = -1;
            int32_t flags = 0;
            if (expert >= 0) {
                primary = RankDedup ? rank_primary[k] : first_slot[uint32_t(expert) / local_experts / 8U];
                gateway = expert_ids[primary] / int32_t(local_experts);
                flags = int32_t(k) == primary ? 7 : 9;
            }
            auto* cached = routes_ub + (uint64_t(local_token) * topk + k) * 2U;
            cached[0] = expert;
            cached[1] = expert >= 0 ? gateway * 16 + primary : -1;
            auto* row = route_meta + (base + k) * kMetaFields;
            asc_stcg(row, expert);
            asc_stcg(row + 1U, gateway);
            asc_stcg(row + 2U, primary);
            asc_stcg(row + 3U, RankDedup ? (expert >= 0 ? rank_slot[k] : -1) : int32_t(token / chunk_tokens));
            // 索引 4 的 ordinal 留给下一步：不能用并行原子分配改变接收顺序。
            asc_stcg(row + 5U, flags);
        }
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void CountLocalTopkTilesVf(__gm__ int32_t* route_meta, uint32_t world,
                                                                     uint32_t tokens, uint32_t topk, uint32_t experts,
                                                                     uint32_t core, __ubuf__ int32_t* hist_ub,
                                                                     __ubuf__ int32_t* routes_ub)
{
    const uint32_t tiles = (uint64_t(tokens) + kTileTokens - 1U) / kTileTokens;
    const uint32_t hist_stride = (experts + world + 15U) / 16U * 16U;
    // 每个 tile 唯一写者，严格按 token -> slot 累加，重复专家的槽位也分别计数。
    for (uint32_t tile = threadIdx.x * CoreCount + core; tile < tiles; tile += (CoreCount * kSimtThreads)) {
        auto* counts = hist_ub + uint64_t(tile / CoreCount) * hist_stride;
        const uint32_t begin = tile * kTileTokens;
        const uint32_t count = tokens - begin < kTileTokens ? tokens - begin : kTileTokens;
        auto* cached = routes_ub + uint64_t(tile / CoreCount) * kTileTokens * topk * 2U;
        for (uint32_t route = 0; route < count * topk; ++route) {
            const int32_t expert = cached[route * 2U];
            int32_t ordinal = -1;
            if (expert >= 0) {
                ordinal = counts[expert];
                counts[expert] = ordinal + 1;
                const uint32_t packed = uint32_t(cached[route * 2U + 1U]);
                if (route % topk == packed % 16U) {
                    ++counts[experts + packed / 16U];
                }
            }
            asc_stcg(route_meta + (uint64_t(begin) * topk + route) * kMetaFields + 4U, ordinal);
        }
    }
    asc_threadfence();
}

template <bool CachedHist = false, uint32_t CoreCount = kSimtCores, bool RankDedup = false>
__simt_vf__ __launch_bounds__(128) inline void ParseLocalTopkVf(__gm__ ascend_deepep::topk_idx_t* topk_idx,
                                                                __gm__ int64_t* server_mask, __gm__ int32_t* route_meta,
                                                                __gm__ int32_t* hist, uint32_t rank, uint32_t world,
                                                                uint32_t tokens, uint32_t topk, uint32_t experts,
                                                                uint32_t chunk_tokens, uint32_t core,
                                                                __ubuf__ int32_t* hist_ub = nullptr)
{
    const uint32_t local_experts = experts / world;
    const uint32_t columns = experts + world;
    const uint32_t hist_stride = (columns + 15U) / 16U * 16U;
    const uint32_t tiles = (tokens + kTileTokens - 1U) / kTileTokens;
    // tile 按线程与核交错分配；同一 tile 的计数只有一个线程更新，无需原子操作。
    for (uint32_t tile = threadIdx.x * CoreCount + core; tile < tiles; tile += (CoreCount * kSimtThreads)) {
        auto* counts = hist + uint64_t(tile) * hist_stride;
        // 同核 tile 按 core、core+CoreCount... 排列，各线程使用互不重叠的 UB 行。
        __ubuf__ int32_t* local_counts = hist_ub;
        if constexpr (CachedHist) {
            local_counts += uint64_t(tile / CoreCount) * hist_stride;
        }
        // UB 路径由调用方先用 SIMD Duplicate 清零，各线程只更新自己的计数行。
        if constexpr (!CachedHist) {
            for (uint32_t col = 0; col < hist_stride; ++col) {
                asc_stcg(counts + col, int32_t(0));
            }
        }
        const uint32_t begin = tile * kTileTokens;
        const uint32_t end = tokens - begin < kTileTokens ? tokens : begin + kTileTokens;
        for (uint32_t token = begin; token < end; ++token) {
            int32_t expert_ids[16];
            int32_t rank_primary[16];
            int32_t rank_slot[16];
            int32_t first_slot_per_server[64];
            for (uint32_t server = 0; server < 64U; ++server) {
                first_slot_per_server[server] = -1;
            }
            const uint64_t base = uint64_t(token) * topk;
            uint64_t mask = 0;
            int32_t local_primary = -1;
            // Prefer the source rank when selected; otherwise use the server's first hit.
            // 非法专家跳过；server_mask 的第 s 位表示该 token 是否需要发往 server s。
            for (uint32_t k = 0; k < topk; ++k) {
                const int64_t value = asc_ldcg(topk_idx + base + k);
                const int32_t expert = value >= 0 && uint64_t(value) < experts ? int32_t(value) : -1;
                expert_ids[k] = expert;
                if (expert < 0) {
                    continue;
                }
                if constexpr (RankDedup) {
                    int32_t primary = int32_t(k), slot = 0;
                    for (uint32_t previous = 0; previous < k; ++previous) {
                        if (expert_ids[previous] < 0) continue;
                        if (expert_ids[previous] / int32_t(local_experts) == expert / int32_t(local_experts)) {
                            primary = rank_primary[previous];
                            slot = rank_slot[previous];
                            break;
                        }
                        slot += rank_primary[previous] == int32_t(previous);
                    }
                    rank_primary[k] = primary;
                    rank_slot[k] = slot;
                    mask |= uint64_t(1) << uint32_t(slot);
                } else {
                    const uint32_t peer = uint32_t(expert) / local_experts;
                    const uint32_t server = peer / 8U;
                    mask |= uint64_t(1) << server;
                    if (first_slot_per_server[server] < 0) first_slot_per_server[server] = int32_t(k);
                    if (peer == rank && local_primary < 0) local_primary = int32_t(k);
                }
            }
            if constexpr (!RankDedup) {
                if (local_primary >= 0) first_slot_per_server[rank / 8U] = local_primary;
            }
            asc_stcg(server_mask + token, int64_t(mask));
            // 每条有效路由都有专家内序号，重复专家的不同 top-k 槽也分别计数。
            // 此时 ordinal 只在 tile 内有效，第三阶段再加上前面所有 tile 的数量。
            for (uint32_t k = 0; k < topk; ++k) {
                auto* row = route_meta + (base + k) * kMetaFields;
                const int32_t expert = expert_ids[k];
                int32_t gateway = -1;
                int32_t primary = -1;
                int32_t ordinal = -1;
                int32_t flags = 0;
                if (expert >= 0) {
                    primary =
                        RankDedup ? rank_primary[k] : first_slot_per_server[uint32_t(expert) / local_experts / 8U];
                    gateway = expert_ids[primary] / int32_t(local_experts);
                    if constexpr (CachedHist) {
                        ordinal = local_counts[expert];
                        local_counts[expert] = ordinal + 1;
                    } else {
                        ordinal = asc_ldcg(counts + expert);
                        asc_stcg(counts + expert, ordinal + 1);
                    }
                    // 每个 token/server 只直发一份数据，其余路由由 gateway 转发。
                    // 7 = valid | direct | primary；9 = valid | relay。
                    flags = int32_t(k) == primary ? 7 : 9;
                    if (int32_t(k) == primary) {
                        if constexpr (CachedHist) {
                            ++local_counts[experts + uint32_t(gateway)];
                        } else {
                            auto* count = counts + experts + uint32_t(gateway);
                            asc_stcg(count, asc_ldcg(count) + 1);
                        }
                    }
                }
                // 六列依次为 expert、gateway、首槽、原始 chunk、专家内序号、标记。
                asc_stcg(row, expert);
                asc_stcg(row + 1, gateway);
                asc_stcg(row + 2, primary);
                asc_stcg(row + 3, RankDedup ? (expert >= 0 ? rank_slot[k] : -1) : int32_t(token / chunk_tokens));
                asc_stcg(row + 4, ordinal);
                asc_stcg(row + 5, flags);
            }
        }
    }
    asc_threadfence();
}

// 一个任务独占 (segment, column)，先计算段内前缀和及段总量。
// 段最多 16 个 tile；不同任务没有交叉写，不依赖线程执行顺序。
constexpr uint32_t kPrefixSegmentTiles = 16U;
template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void PrefixLocalTopkSegmentsVf(__gm__ int32_t* hist,
                                                                         __gm__ int32_t* segment_prefix, uint32_t world,
                                                                         uint32_t tokens, uint32_t experts,
                                                                         uint32_t core)
{
    const uint32_t columns = experts + world;
    const uint32_t stride = (columns + 15U) / 16U * 16U;
    const uint32_t tiles = (uint64_t(tokens) + kTileTokens - 1U) / kTileTokens;
    const uint32_t segments = (tiles + kPrefixSegmentTiles - 1U) / kPrefixSegmentTiles;
    for (uint64_t task = threadIdx.x * CoreCount + core; task < uint64_t(segments) * columns;
         task += (CoreCount * kSimtThreads)) {
        const uint32_t segment = task / columns;
        const uint32_t col = task % columns;
        const uint32_t begin = segment * kPrefixSegmentTiles;
        const uint32_t end = tiles - begin < kPrefixSegmentTiles ? tiles : begin + kPrefixSegmentTiles;
        int32_t sum = 0;
        for (uint32_t tile = begin; tile < end; ++tile) {
            auto* value = hist + uint64_t(tile) * stride + col;
            const int32_t count = asc_ldcg(value);
            asc_stcg(value, sum);
            sum += count;
        }
        asc_stcg(segment_prefix + uint64_t(segment) * stride + col, sum);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void PrefixLocalTopkSegmentTotalsVf(__gm__ int32_t* segment_prefix,
                                                                              __gm__ int32_t* expert_counts,
                                                                              __gm__ int32_t* gateway_counts,
                                                                              uint32_t world, uint32_t tokens,
                                                                              uint32_t experts, uint32_t core)
{
    const uint32_t columns = experts + world;
    const uint32_t stride = (columns + 15U) / 16U * 16U;
    const uint32_t tiles = (uint64_t(tokens) + kTileTokens - 1U) / kTileTokens;
    const uint32_t segments = (tiles + kPrefixSegmentTiles - 1U) / kPrefixSegmentTiles;
    for (uint32_t col = threadIdx.x * CoreCount + core; col < columns; col += (CoreCount * kSimtThreads)) {
        int32_t sum = 0;
        for (uint32_t segment = 0; segment < segments; ++segment) {
            auto* value = segment_prefix + uint64_t(segment) * stride + col;
            const int32_t count = asc_ldcg(value);
            asc_stcg(value, sum);
            sum += count;
        }
        // 空输入也完整覆盖计数；finalize 直接合并段内、段间两级偏移。
        if (col < experts) {
            asc_stcg(expert_counts + col, sum);
        } else {
            asc_stcg(gateway_counts + col - experts, sum);
        }
    }
    asc_threadfence();
}

// 每个任务独占块中的一列。相邻线程读取相邻列，在 UB 中按行有序扫描，
// 不再对每一个前缀元素执行 GM 标量读写。GM 矩形块由外层 MTE 统一搬入/写回。
constexpr uint32_t kPrefixBlockColumns = 16U;
template <bool Totals, uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void PrefixLocalTopkBlocksVf(
    __ubuf__ int32_t* cache, __gm__ int32_t* segment_prefix, __gm__ int32_t* expert_counts,
    __gm__ int32_t* gateway_counts, uint32_t rows, uint32_t block_rows, uint32_t world, uint32_t experts, uint32_t core)
{
    const uint32_t columns = experts + world;
    const uint32_t column_blocks = (columns + kPrefixBlockColumns - 1U) / kPrefixBlockColumns;
    const uint32_t stride = column_blocks * kPrefixBlockColumns;
    const uint64_t blocks = (uint64_t(rows) + block_rows - 1U) / block_rows * column_blocks;
    const uint64_t local_blocks = core < blocks ? (blocks - core + CoreCount - 1U) / CoreCount : 0U;
    for (uint64_t task = threadIdx.x; task < local_blocks * kPrefixBlockColumns; task += kSimtThreads) {
        const uint64_t local_block = task / kPrefixBlockColumns;
        const uint32_t lane = task % kPrefixBlockColumns;
        const uint64_t block = core + local_block * CoreCount;
        const uint32_t col = block % column_blocks * kPrefixBlockColumns + lane;
        if (col >= columns) {
            continue;
        }
        const uint32_t begin = block / column_blocks * block_rows;
        const uint32_t count = rows - begin < block_rows ? rows - begin : block_rows;
        auto* values = cache + local_block * block_rows * kPrefixBlockColumns + lane;
        int32_t sum = 0;
        for (uint32_t row = 0; row < count; ++row) {
            const int32_t value = values[row * kPrefixBlockColumns];
            values[row * kPrefixBlockColumns] = sum;
            sum += value;
        }
        if constexpr (Totals) {
            if (col < experts) {
                asc_stcg(expert_counts + col, sum);
            } else {
                asc_stcg(gateway_counts + col - experts, sum);
            }
        } else {
            asc_stcg(segment_prefix + (block / column_blocks) * stride + col, sum);
        }
    }
    asc_threadfence();
}

template <bool Segmented = false, uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void FinalizeLocalTopkVf(__gm__ int32_t* route_meta,
                                                                   __gm__ int32_t* local_dst, __gm__ int32_t* hist,
                                                                   uint32_t world, uint32_t tokens, uint32_t topk,
                                                                   uint32_t experts, uint32_t core,
                                                                   __gm__ int32_t* segment_prefix = nullptr)
{
    const uint32_t hist_stride = (experts + world + 15U) / 16U * 16U;
    const uint64_t routes = uint64_t(tokens) * topk;
    // prefix 已完成，route 之间没有依赖；每个线程独占 route，避免串行处理整个 tile。
    for (uint64_t route = threadIdx.x * CoreCount + core; route < routes; route += (CoreCount * kSimtThreads)) {
        const uint64_t tile = route / topk / kTileTokens;
        auto* prefix = hist + uint64_t(tile) * hist_stride;
        auto* row = route_meta + route * kMetaFields;
        const int32_t expert = asc_ldcg(row);
        int32_t destination = -1;
        if (expert >= 0) {
            int32_t ordinal = asc_ldcg(row + 4) + asc_ldcg(prefix + expert);
            if constexpr (Segmented) {
                ordinal += asc_ldcg(segment_prefix + (tile / kPrefixSegmentTiles) * hist_stride + expert);
            }
            asc_stcg(row + 4, ordinal);
            // 仅直发槽写 local_dst；转发槽和非法槽保持 -1。
            // 该值仍是本地专家流内序号，尚不是交换路由后的最终接收偏移。
            if ((asc_ldcg(row + 5) & 2) != 0) {
                destination = ordinal;
            }
        }
        asc_stcg(local_dst + route, destination);
    }
    asc_threadfence();
}

using NotifyTiling = ascend_deepep::NotifyTiling;

// 所有 GM 区间由主机 MakeNotifyTiling 以 512B 对齐划分。
// R1/R2 接收区由 source rank 独占一行；R3 由本 server gateway lane 独占一行。
// F 发包按 token tile 划分，接收端逐行写回；B 行按 lane/source/chunk 划分。
// 前缀和确定独占写区间，各级本地偏移 scratch 不与通信接收区重叠。
// 各阶段复用 tiling 中声明的通信、meta 和 bases UB。
// forward 阶段 meta/bases 由 MTE2 写；计划和 uint16 token 前缀矩阵位于 meta 后方。
// count、核内 token prefix、row writer 之间显式 V 同步；跨 tile 的 prefix 使用原有全核同步。
// parse 在更早阶段暂借 meta UB 更新 histogram，经 V_MTE3 搬出，排空后才供 MTE2 复用。
// 每轮由 peer%CoreCount 核发送，MTE 完成后才复用 UB 或进入 collective。
constexpr uint32_t kNotifySimtThreads = 128U;
template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyPackCountsVf(__gm__ int32_t* counts, __gm__ int32_t* send,
                                                                  uint32_t experts, uint32_t core)
{
    for (uint32_t e = threadIdx.x * CoreCount + core; e < experts; e += (CoreCount * kNotifySimtThreads)) {
        asc_stcg(send + e, asc_ldcg(counts + e));
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyExpertTotalsVf(__gm__ int32_t* inbox, __gm__ int32_t* bases,
                                                                    __gm__ int32_t* expert_totals, uint32_t rank,
                                                                    uint32_t world, uint32_t experts, uint64_t stride,
                                                                    uint32_t core)
{
    // 每个 expert 独占一个任务；跨 source 累加总量和当前 source 之前的数量。
    // bases 暂存 source 前缀，下一阶段才补上同 rank 中前面 expert 的总量。
    for (uint32_t e = threadIdx.x * CoreCount + core; e < experts; e += (CoreCount * kNotifySimtThreads)) {
        int32_t total = 0;
        int32_t source_prefix = 0;
        for (uint32_t source = 0; source < world; ++source) {
            const int32_t count = asc_ldcg(inbox + uint64_t(source) * stride + e);
            if (source < rank) {
                source_prefix += count;
            }
            total += count;
        }
        asc_stcg(expert_totals + e, total);
        asc_stcg(bases + e, source_prefix);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyBasesVf(__gm__ int32_t* expert_totals, __gm__ int32_t* bases,
                                                             __gm__ int32_t* rank_rows, uint32_t world,
                                                             uint32_t experts, uint32_t core)
{
    // 每个 peer 独占一段 expert；保持 expert/source/token/slot 的接收顺序。
    for (uint32_t peer = threadIdx.x * CoreCount + core; peer < world; peer += (CoreCount * kNotifySimtThreads)) {
        int32_t total = 0;
        for (uint32_t e = peer * (experts / world); e < (peer + 1U) * (experts / world); ++e) {
            asc_stcg(bases + e, total + asc_ldcg(bases + e));
            total += asc_ldcg(expert_totals + e);
        }
        asc_stcg(rank_rows + peer, total);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyAddressStrideVf(__gm__ int32_t* rank_rows,
                                                                     __gm__ int32_t* address_stride, uint32_t world,
                                                                     uint32_t core)
{
    // 全部 route 使用同一个编码步长，仅 core 0/thread 0 计算一次。
    // 全空路由仍写入 1，覆盖上一轮的值。
    if (core == 0U && threadIdx.x == 0U) {
        int32_t stride = 1;
        for (uint32_t rank = 0; rank < world; ++rank) {
            const int32_t count = asc_ldcg(rank_rows + rank);
            stride = count > stride ? count : stride;
        }
        asc_stcg(address_stride, stride);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyResolveDstVf(__gm__ int32_t* meta, __gm__ int32_t* bases,
                                                                  __gm__ int32_t* address_stride, __gm__ int64_t* dst,
                                                                  uint32_t world, uint32_t experts, uint64_t routes,
                                                                  uint32_t core,
                                                                  __gm__ int64_t* dispatch_dst = nullptr)
{
    const int32_t stride = asc_ldcg(address_stride);
    uint32_t pow2_stride = 1U;
    while (pow2_stride < uint32_t(stride)) pow2_stride <<= 1U;
    const int32_t local_experts = int32_t(experts / world);
    for (uint64_t route = threadIdx.x * CoreCount + core; route < routes; route += (CoreCount * kNotifySimtThreads)) {
        auto* row = meta + route * 6U;
        const int32_t expert = asc_ldcg(row);
        int64_t encoded = INT64_MIN;
        int64_t d_encoded = INT64_MIN;
        if (expert >= 0) {
            const int64_t peer = int64_t(expert / local_experts);
            const int64_t off = int64_t(asc_ldcg(bases + expert)) + int64_t(asc_ldcg(row + 4U));
            const bool neg = (asc_ldcg(row + 5U) & 2) == 0;
            encoded = peer * stride + off;
            d_encoded = peer * int64_t(pow2_stride) + off;
            if (neg) {
                encoded = ~encoded;
                d_encoded = ~d_encoded;
            }
        }
        asc_stcg(dst + route, encoded);
        if (dispatch_dst != nullptr) asc_stcg(dispatch_dst + route, d_encoded);
    }
    asc_threadfence();
}

// 发送端按 32 token 分块；接收端按 32 行统计 gather，最终 forward 逐行写回。
// 与 NotifyTiling 的 scratch 大小保持一致；每个 tile 只写自己分配的区间。
constexpr uint32_t kForwardTile = 32U;

template <bool Write, bool Cached = false, bool SavePlan = false, uint32_t CoreCount = kSimtCores,
          bool CachedCounts = false, bool RankDedup = false>
__simt_vf__ __launch_bounds__(128) inline void NotifyForwardTilesVf(
    __gm__ int32_t* meta, __gm__ int32_t* bases, __gm__ int32_t* offsets, __gm__ int32_t* packets, uint32_t rank,
    uint32_t world, uint32_t experts, uint32_t tokens, uint32_t topk, uint64_t packet_words, uint32_t core,
    __ubuf__ int32_t* meta_ub, __ubuf__ int32_t* bases_ub, __ubuf__ int32_t* plan_ub = nullptr,
    __ubuf__ int32_t* counts_ub = nullptr)
{
    static_assert(!SavePlan || (Cached && !Write));
    static_assert(!CachedCounts || SavePlan);
    const uint32_t tiles = (uint64_t(tokens) + kForwardTile - 1U) / kForwardTile;
    const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
    const uint32_t worker = threadIdx.x * CoreCount + core;
    for (uint32_t tile = worker; tile < tiles; tile += (CoreCount * kNotifySimtThreads)) {
        // Each tile owns its GM cursor; Write consumes the prefix in place.
        if constexpr (!Write && !CachedCounts) {
            for (uint32_t gateway = 0; gateway < world; ++gateway) {
                asc_stcg(offsets + uint64_t(gateway) * tiles + tile, int32_t(0));
            }
        }
        const uint32_t begin = tile * kForwardTile;
        const uint32_t end = tokens - begin < kForwardTile ? tokens : begin + kForwardTile;
        for (uint32_t token = begin; token < end; ++token) {
            // 本核的 tile 为 core、core+CoreCount……，UB 紧凑存放，保留完整 tile 步长。
            const uint64_t ub_token = (uint64_t(tile / CoreCount) * kForwardTile + token - begin) * topk * 6U;
            int32_t gateways[16];
            int32_t primaries[16];
            int32_t hits[16];
            for (uint32_t k = 0; k < topk; ++k) {
                hits[k] = 0;
            }
            for (uint32_t k = 0; k < topk; ++k) {
                if constexpr (Cached) {
                    gateways[k] = meta_ub[ub_token + k * 6U + 1U];
                    primaries[k] = meta_ub[ub_token + k * 6U + 2U];
                } else {
                    auto* row = meta + (uint64_t(token) * topk + k) * 6U;
                    gateways[k] = asc_ldcg(row + 1U);
                    primaries[k] = asc_ldcg(row + 2U);
                }
                if (gateways[k] >= 0) {
                    ++hits[primaries[k]];
                }
            }
            // 单贡献保留首槽；多贡献只输出非首槽。重复专家仍保留独立行。
            for (uint32_t k = 0; k < topk; ++k) {
                const uint64_t plan_index = (ub_token / 6U + k) * 2U;
                if constexpr (SavePlan) {
                    // 每次覆盖所有真实 route，包括非法槽及多贡献的首槽。
                    plan_ub[plan_index] = -1;
                    plan_ub[plan_index + 1U] = 0;
                }
                const int32_t gateway = gateways[k];
                if (gateway < 0) {
                    continue;
                }
                const uint32_t primary = uint32_t(primaries[k]);
                const bool direct = hits[primary] == 1;
                if (!direct && k == primary) {
                    continue;
                }
                uint32_t index;
                if constexpr (CachedCounts) {
                    auto* cursor = counts_ub + uint64_t(gateway) * local_tiles + tile / CoreCount;
                    index = uint32_t(*cursor);
                    *cursor = int32_t(index + 1U);
                } else {
                    auto* cursor = offsets + uint64_t(gateway) * tiles + tile;
                    index = uint32_t(asc_ldcg(cursor));
                    asc_stcg(cursor, int32_t(index + 1U));
                }
                if constexpr (SavePlan) {
                    // 沿 token/slot 原顺序确定行号，后续写线程的调度不改变排列。
                    plan_ub[plan_index] = int32_t(index);
                    plan_ub[plan_index + 1U] = direct ? 1 : 0;
                }
                if constexpr (Write) {
                    int32_t expert;
                    int32_t primary_row;
                    int32_t peer_row = -1;
                    int32_t return_slot = -1;
                    if constexpr (Cached) {
                        auto* row = meta_ub + ub_token + k * 6U;
                        auto* first = meta_ub + ub_token + primary * 6U;
                        expert = row[0];
                        primary_row = bases_ub[first[0]] + first[4];
                        if constexpr (RankDedup) return_slot = first[3];
                        if (!direct) {
                            peer_row = bases_ub[expert] + row[4];
                        }
                    } else {
                        auto* row = meta + (uint64_t(token) * topk + k) * 6U;
                        auto* first = meta + (uint64_t(token) * topk + primary) * 6U;
                        expert = asc_ldcg(row);
                        primary_row = asc_ldcg(bases + asc_ldcg(first)) + asc_ldcg(first + 4U);
                        if constexpr (RankDedup) return_slot = asc_ldcg(first + 3U);
                        if (!direct) {
                            peer_row = asc_ldcg(bases + expert) + asc_ldcg(row + 4U);
                        }
                    }
                    auto* out = packets + uint64_t(gateway) * packet_words + 16U + uint64_t(index) * 6U;
                    asc_stcg(out, int32_t(rank | (primary << kWirePrimaryTopkShift) | (k << kWireSecondaryTopkShift)));
                    asc_stcg(out + 1U, int32_t(token));
                    asc_stcg(out + 2U, primary_row);
                    asc_stcg(out + 3U, direct ? -1 : expert / int32_t(experts / world));
                    asc_stcg(out + 4U, peer_row);
                    asc_stcg(out + 5U, return_slot);
                }
            }
        }
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyExportForwardCountsVf(__gm__ int32_t* offsets, uint32_t tokens,
                                                                           uint32_t world, uint32_t core,
                                                                           __ubuf__ int32_t* counts_ub)
{
    const uint32_t tiles = (uint64_t(tokens) + kForwardTile - 1U) / kForwardTile;
    const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
    // Different threads may read counts produced by another thread in the prior
    // VF. The caller drains that VF and orders PIPE_V before reaching this one.
    // Every (gateway, tile) has one writer, including zero-count and tail tiles.
    for (uint32_t task = threadIdx.x; task < world * local_tiles; task += kNotifySimtThreads) {
        const uint32_t gateway = task / local_tiles;
        const uint32_t tile = core + task % local_tiles * CoreCount;
        asc_stcg(offsets + uint64_t(gateway) * tiles + tile, counts_ub[task]);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyForwardTokensVf(uint32_t tokens, uint32_t topk, uint32_t world,
                                                                     uint32_t core, __ubuf__ int32_t* meta_ub,
                                                                     __ubuf__ int32_t* plan_ub,
                                                                     __ubuf__ uint16_t* token_prefix_ub)
{
    const uint32_t tiles = (uint64_t(tokens) + kForwardTile - 1U) / kForwardTile;
    const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
    // 每线程独占一个 token 的全部 top-k 槽，仍按 slot 顺序分配 token 内行号。
    // 矩阵由调用方 Duplicate 清零；尾 tile 的无效 token 保持零计数。
    for (uint32_t local_token = threadIdx.x; local_token < local_tiles * kForwardTile;
         local_token += kNotifySimtThreads) {
        const uint32_t local_tile = local_token / kForwardTile;
        const uint32_t token_in_tile = local_token % kForwardTile;
        const uint32_t token = (core + local_tile * CoreCount) * kForwardTile + token_in_tile;
        if (token >= tokens) {
            continue;
        }
        int32_t hits[16];
        for (uint32_t k = 0; k < topk; ++k) {
            hits[k] = 0;
        }
        const uint64_t first_route = uint64_t(local_token) * topk;
        for (uint32_t k = 0; k < topk; ++k) {
            auto* row = meta_ub + (first_route + k) * 6U;
            if (row[1] >= 0) {
                ++hits[uint32_t(row[2])];
            }
        }
        for (uint32_t k = 0; k < topk; ++k) {
            auto* row = meta_ub + (first_route + k) * 6U;
            auto* plan = plan_ub + (first_route + k) * 2U;
            plan[0] = -1;
            plan[1] = 0;
            if (row[1] < 0) {
                continue;
            }
            const uint32_t primary = uint32_t(row[2]);
            const bool direct = hits[primary] == 1;
            if (!direct && k == primary) {
                continue;
            }
            auto* count =
                token_prefix_ub + (uint64_t(local_tile) * world + uint32_t(row[1])) * kForwardTile + token_in_tile;
            plan[0] = int32_t(*count);
            plan[1] = direct ? 1 : 0;
            *count = uint16_t(*count + 1U);
        }
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyForwardTokenPrefixVf(__gm__ int32_t* offsets, uint32_t tokens,
                                                                          uint32_t world, uint32_t core,
                                                                          __ubuf__ uint16_t* token_prefix_ub)
{
    const uint32_t tiles = (uint64_t(tokens) + kForwardTile - 1U) / kForwardTile;
    const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
    // 每个任务独占 (local_tile, gateway) 的 32 个 token，顺序不依赖调度。
    for (uint32_t task = threadIdx.x; task < local_tiles * world; task += kNotifySimtThreads) {
        uint32_t sum = 0;
        auto* row = token_prefix_ub + uint64_t(task) * kForwardTile;
        for (uint32_t token = 0; token < kForwardTile; ++token) {
            const uint32_t count = row[token];
            row[token] = uint16_t(sum);
            sum += count;
        }
        const uint32_t tile = core + (task / world) * CoreCount;
        asc_stcg(offsets + uint64_t(task % world) * tiles + tile, int32_t(sum));
    }
    asc_threadfence();
}

template <bool TokenPrefix = false, uint32_t CoreCount = kSimtCores, bool RankDedup = false>
__simt_vf__ __launch_bounds__(128) inline void NotifyForwardRowsVf(
    __gm__ int32_t* offsets, __gm__ int32_t* packets, uint32_t rank, uint32_t world, uint32_t experts, uint32_t tokens,
    uint32_t topk, uint64_t packet_words, uint32_t core, __ubuf__ int32_t* meta_ub, __ubuf__ int32_t* bases_ub,
    __ubuf__ int32_t* plan_ub, __ubuf__ uint16_t* token_prefix_ub = nullptr)
{
    const uint32_t tiles = (uint64_t(tokens) + kForwardTile - 1U) / kForwardTile;
    const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
    // 一核的全部 route 分给 128 个线程，每个有效计划独占一个最终输出行。
    const uint64_t routes = uint64_t(local_tiles) * kForwardTile * topk;
    for (uint64_t route = threadIdx.x; route < routes; route += kNotifySimtThreads) {
        const uint64_t local_token = route / topk;
        const uint32_t tile = core + uint32_t(local_token / kForwardTile) * CoreCount;
        const uint32_t token = tile * kForwardTile + uint32_t(local_token % kForwardTile);
        if (token >= tokens) {
            continue;
        }
        const int32_t local_row = plan_ub[route * 2U];
        if (local_row < 0) {
            continue;
        }
        const bool direct = (plan_ub[route * 2U + 1U] & 1) != 0;
        auto* row = meta_ub + route * 6U;
        const uint32_t gateway = uint32_t(row[1]);
        auto* first = meta_ub + (route - route % topk + uint32_t(row[2])) * 6U;
        const int32_t primary_row = bases_ub[first[0]] + first[4];
        const int32_t return_slot = RankDedup ? first[3] : -1;
        const int32_t expert = row[0];
        const int32_t peer_row = direct ? -1 : bases_ub[expert] + row[4];
        uint32_t index = uint32_t(asc_ldcg(offsets + uint64_t(gateway) * tiles + tile)) + uint32_t(local_row);
        if constexpr (TokenPrefix) {
            index += token_prefix_ub[(local_token / kForwardTile * world + gateway) * kForwardTile +
                                     local_token % kForwardTile];
        }
        auto* out = packets + uint64_t(gateway) * packet_words + 16U + uint64_t(index) * 6U;
        asc_stcg(out, int32_t(rank | (uint32_t(row[2]) << kWirePrimaryTopkShift) |
                              (uint32_t(route % topk) << kWireSecondaryTopkShift)));
        asc_stcg(out + 1U, int32_t(token));
        asc_stcg(out + 2U, primary_row);
        asc_stcg(out + 3U, direct ? -1 : expert / int32_t(experts / world));
        asc_stcg(out + 4U, peer_row);
        asc_stcg(out + 5U, return_slot);
    }
    asc_threadfence();
}

template <bool Cached = false, uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyForwardPrefixVf(__gm__ int32_t* offsets, __gm__ int32_t* packets,
                                                                     uint32_t world, uint32_t tokens,
                                                                     uint64_t packet_words, uint32_t core,
                                                                     __ubuf__ int32_t* offsets_ub = nullptr)
{
    const uint32_t tiles = (uint64_t(tokens) + kForwardTile - 1U) / kForwardTile;
    for (uint32_t gateway = threadIdx.x * CoreCount + core; gateway < world;
         gateway += (CoreCount * kNotifySimtThreads)) {
        int32_t total = 0;
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            int32_t count;
            if constexpr (Cached) {
                // 每个 gateway 只有一个线程写，串行 UB 扫描保持原来的 tile 顺序。
                const uint32_t stride = (tiles + 7U) / 8U * 8U;
                auto* slot = offsets_ub + uint64_t(gateway / CoreCount) * stride + tile;
                count = *slot;
                *slot = total;
            } else {
                auto* slot = offsets + uint64_t(gateway) * tiles + tile;
                count = asc_ldcg(slot);
                asc_stcg(slot, total);
            }
            total += count;
        }
        // 零 token 时也写 header=0，不能沿用上轮 packet 数量。
        asc_stcg(packets + uint64_t(gateway) * packet_words, total);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyGatherCountTilesVf(__gm__ int32_t* packets,
                                                                        __gm__ int32_t* offsets,
                                                                        __gm__ int32_t* forward, uint32_t rank,
                                                                        uint32_t world, uint32_t capacity,
                                                                        uint64_t packet_words, uint32_t core)
{
    const uint32_t tiles = (uint64_t(capacity) + kForwardTile - 1U) / kForwardTile;
    // source 放在任务低位，各 source 分到相同数量的线程，只遍历实际收到的行。
    const uint32_t worker = threadIdx.x * CoreCount + core;
    const uint32_t source = worker % world;
    const uint32_t source_worker = worker / world;
    // 主机只接受 2/4/8/16/32/64/128/256 卡，均可整除总线程数。
    const uint32_t source_workers = (CoreCount * kNotifySimtThreads) / world;
    auto* packet = packets + uint64_t(source) * packet_words;
    const uint32_t count = uint32_t(asc_ldcg(packet));
    const uint32_t used_tiles = (uint64_t(count) + kForwardTile - 1U) / kForwardTile;
    for (uint32_t tile = source_worker; tile < used_tiles; tile += source_workers) {
        const uint64_t task = uint64_t(source) * tiles + tile;
        const uint32_t begin = tile * kForwardTile;
        const uint32_t end = begin + kForwardTile < count ? begin + kForwardTile : count;
        int32_t gather_count = 0;
        for (uint32_t i = begin; i < end; ++i) {
            const int32_t peer = asc_ldcg(packet + 16U + uint64_t(i) * 6U + 3U);
            // 每行唯一写者；将 tile 内序号暂存到最终输出的第六列，供逐行写回读取。
            auto* slot = forward + (uint64_t(source) * capacity + i) * 6U + 5U;
            if (peer >= 0 && peer != int32_t(rank)) {
                asc_stcg(slot, gather_count++);
            } else {
                asc_stcg(slot, int32_t(-1));
            }
        }
        asc_stcg(offsets + task, gather_count);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyGatherSourcePrefixVf(__gm__ int32_t* packets,
                                                                          __gm__ int32_t* offsets,
                                                                          __gm__ int32_t* prefix, uint32_t world,
                                                                          uint32_t capacity, uint64_t packet_words,
                                                                          uint32_t core)
{
    const uint32_t tiles = (uint64_t(capacity) + kForwardTile - 1U) / kForwardTile;
    for (uint32_t source = threadIdx.x * CoreCount + core; source < world; source += (CoreCount * kNotifySimtThreads)) {
        const uint32_t count = uint32_t(asc_ldcg(packets + uint64_t(source) * packet_words));
        const uint32_t used_tiles = (uint64_t(count) + kForwardTile - 1U) / kForwardTile;
        int32_t total = 0;
        for (uint32_t tile = 0; tile < used_tiles; ++tile) {
            auto* slot = offsets + uint64_t(source) * tiles + tile;
            const int32_t value = asc_ldcg(slot);
            asc_stcg(slot, total);
            total += value;
        }
        asc_stcg(prefix + source, total);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyGatherPrefixVf(__gm__ int32_t* prefix, __gm__ int32_t* gather_send,
                                                                    uint32_t rank, uint32_t world, uint32_t core)
{
    // 此线程只扫描 world 个计数，不再串行扫描全部 forward 行。
    if (core == 0U && threadIdx.x == 0U) {
        int32_t total = 0;
        for (uint32_t source = 0; source < world; ++source) {
            const int32_t count = asc_ldcg(prefix + source);
            asc_stcg(prefix + source, total);
            total += count;
        }
        asc_stcg(prefix + world, total);
        asc_stcg(gather_send + rank, total);
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores, bool RankDedup = false>
__simt_vf__ __launch_bounds__(128) inline void NotifyBuildForwardRowsVf(
    __gm__ int32_t* packets, __gm__ int32_t* offsets, __gm__ int32_t* prefix, __gm__ int32_t* forward,
    __gm__ int32_t* counts, __gm__ int32_t* weight_return_meta, uint32_t rank, uint32_t world, uint32_t capacity,
    uint64_t packet_words, uint32_t core, uint32_t tokens, uint32_t topk)
{
    const uint32_t tiles = (uint64_t(capacity) + kForwardTile - 1U) / kForwardTile;
    const uint32_t worker = threadIdx.x * CoreCount + core;
    const uint32_t source = worker % world;
    const uint32_t source_worker = worker / world;
    const uint32_t source_workers = (CoreCount * kNotifySimtThreads) / world;
    auto* packet = packets + uint64_t(source) * packet_words;
    const uint32_t count = uint32_t(asc_ldcg(packet));
    if (source_worker == 0U) {
        asc_stcg(counts + source, int32_t(count));
    }
    const int32_t source_base = RankDedup ? 0 : asc_ldcg(prefix + source);
    // 一个线程每次写一行。EP32 每个 source 有 128 个线程，不再让一个线程串行写 32 行。
    for (uint32_t i = source_worker; i < count; i += source_workers) {
        auto* row = packet + 16U + uint64_t(i) * 6U;
        auto* out = forward + (uint64_t(source) * capacity + i) * 6U;
        const int32_t local_gather = RankDedup ? -1 : asc_ldcg(out + 5U);
        const uint32_t wire_source = uint32_t(asc_ldcg(row));
        const int32_t source_rank = int32_t(wire_source & kWireRankMask);
        const int32_t token = asc_ldcg(row + 1U);
        // Column 0 is filled with token_end by NotifyChunkRangesVf.
        for (uint32_t field = 1; field < 5U; ++field) {
            asc_stcg(out + field, asc_ldcg(row + field));
        }
        if constexpr (RankDedup) {
            const uint32_t servers = (world + 7U) / 8U;
            const uint32_t slots = servers > topk ? servers : topk;
            asc_stcg(out + 1U, -int32_t(uint32_t(token) * slots + uint32_t(asc_ldcg(row + 5U))) - 1);
        }
        const uint64_t task = uint64_t(source) * tiles + i / kForwardTile;
        asc_stcg(out + 5U, local_gather >= 0 ? source_base + asc_ldcg(offsets + task) + local_gather : -1);
        // A primary is repeated in its token's secondary records. Only the
        // first record owns its metadata, including across thread/tile splits.
        if (i == 0U || asc_ldcg(row - 6U + 1U) != token) {
            const uint32_t slot = (wire_source >> kWirePrimaryTopkShift) & kWireTopkMask;
            asc_stcg(weight_return_meta + asc_ldcg(row + 2U),
                     int32_t((uint64_t(source_rank) * tokens + token) * topk + slot));
        }
        // Local secondaries have no backward record. Remote secondaries are
        // written by NotifyCollectBackwardVf on their expert rank instead.
        if (asc_ldcg(row + 3U) == int32_t(rank)) {
            const uint32_t slot = (wire_source >> kWireSecondaryTopkShift) & kWireTopkMask;
            asc_stcg(weight_return_meta + asc_ldcg(row + 4U),
                     int32_t((uint64_t(source_rank) * tokens + token) * topk + slot));
        }
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyChunkRangesVf(
    __gm__ int32_t* packets, __gm__ int32_t* forward, uint32_t capacity, __gm__ int32_t* ranges, __gm__ int32_t* masks,
    __gm__ int32_t* backward_counts, __gm__ int32_t* backward_ordinals, uint32_t rank, uint32_t world, uint32_t chunks,
    uint32_t chunk_tokens, uint32_t tokens, uint64_t packet_words, uint32_t core)
{
    const uint32_t lanes = world < 8U ? world : 8U;
    const uint64_t lane_stride = uint64_t(world) * chunks;
    const uint32_t segments = ascend_deepep::NotifyChunkSegments(capacity, chunks, chunk_tokens);
    const uint32_t workers = kNotifySimtThreads / segments;
    const uint32_t segment = threadIdx.x % segments;
    const uint32_t worker = threadIdx.x / segments;
    for (uint64_t task = uint64_t(worker) * CoreCount + core; worker < workers && task < uint64_t(world) * chunks;
         task += CoreCount * workers) {
        const uint32_t source = task / chunks;
        const uint32_t chunk = task % chunks;
        const uint32_t first = tokens < chunk_tokens ? tokens : chunk_tokens;
        const uint32_t splits = first < 4U ? first : 4U;
        const uint32_t chunk_begin =
            chunk < splits ? (chunk * first + splits - 1U) / splits : (chunk + 1U - splits) * chunk_tokens;
        const uint32_t chunk_end =
            chunk < splits ? ((chunk + 1U) * first + splits - 1U) / splits : (chunk + 2U - splits) * chunk_tokens;
        const uint32_t segment_begin = chunk_begin + segment * ascend_deepep::kNotifyChunkSegmentTokens;
        const uint32_t token_begin_bound = segment_begin < chunk_end ? segment_begin : chunk_end;
        const uint32_t segment_end = token_begin_bound + ascend_deepep::kNotifyChunkSegmentTokens;
        const uint32_t token_end_bound = segments == 1U || segment_end > chunk_end ? chunk_end : segment_end;
        auto* packet = packets + uint64_t(source) * packet_words;
        const uint32_t count = uint32_t(asc_ldcg(packet));
        uint32_t begin = 0;
        uint32_t end = count;
        // 二分找到本 chunk 起点，避免每个 chunk 从 source 第一行重新扫描。
        while (begin < end) {
            const uint32_t mid = begin + (end - begin) / 2U;
            const uint32_t token = uint32_t(asc_ldcg(packet + 16U + uint64_t(mid) * 6U + 1U));
            if (uint32_t(token) < token_begin_bound) {
                begin = mid + 1U;
            } else {
                end = mid;
            }
        }
        end = begin;
        int32_t mask = 0;
        uint32_t token_begin = begin;
        int32_t previous_token = -1;
        // Static indices keep the eight counters in registers after unrolling.
        uint32_t counts[8]{};
        while (end < count) {
            auto* row = packet + 16U + uint64_t(end) * 6U;
            const int32_t token = asc_ldcg(row + 1U);
            if (uint32_t(token) >= token_end_bound) {
                break;
            }
            if (token != previous_token) {
                for (uint32_t i = token_begin; i < end; ++i) {
                    asc_stcg(forward + (uint64_t(source) * capacity + i) * 6U, int32_t(end));
                }
                token_begin = end;
                previous_token = token;
            }
            const int32_t peer = asc_ldcg(row + 3U);
            if (peer >= 0 && peer != int32_t(rank)) {
                mask |= 1 << (peer % 8);
                // This is also NotifyGatherCountTilesVf's gather-row predicate.
                // Read the immutable packet, not forward columns still being
                // written by another core in NotifyBuildForwardRowsVf.
                uint32_t ordinal = 0U;
#pragma unroll
                for (uint32_t lane = 0; lane < 8U; ++lane) {
                    const bool matches = uint32_t(peer) == rank / 8U * 8U + lane;
                    ordinal += matches ? counts[lane] : 0U;
                    counts[lane] += matches;
                }
                if (uint32_t(peer) / 8U == rank / 8U) {
                    asc_stcg(backward_ordinals + uint64_t(source) * packet_words + 16U + end, int32_t(ordinal));
                }
            }
            ++end;
        }
        // A token never crosses raw-token chunks. Each column-0 cell has
        // exactly one writer; the other columns are built from packets above.
        for (uint32_t i = token_begin; i < end; ++i) {
            asc_stcg(forward + (uint64_t(source) * capacity + i) * 6U, int32_t(end));
        }
        auto* partial = backward_ordinals;
        if (segments > 1U) {
            partial += uint64_t(source) * packet_words + 16U + capacity +
                       (uint64_t(chunk) * segments + segment) * ascend_deepep::kNotifyChunkSegmentWords;
            asc_stcg(partial, int32_t(begin));
            asc_stcg(partial + 1U, int32_t(end));
            asc_stcg(partial + 2U, mask);
        } else {
            asc_stcg(ranges + task * 2U, int32_t(begin));
            asc_stcg(ranges + task * 2U + 1U, int32_t(end));
            asc_stcg(masks + task, mask);
        }
#pragma unroll
        for (uint32_t lane = 0; lane < 8U; ++lane) {
            if (segments > 1U) {
                asc_stcg(partial + 3U + lane, int32_t(counts[lane]));
            } else if (lane < lanes) {
                // One (source, chunk) owner writes every lane, including zeros.
                asc_stcg(backward_counts + uint64_t(lane) * lane_stride + task, int32_t(counts[lane]));
            }
        }
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyPrefixChunkSegmentsVf(
    __gm__ int32_t* scratch, __gm__ int32_t* ranges, __gm__ int32_t* masks, __gm__ int32_t* backward_counts,
    uint32_t capacity, uint32_t world, uint32_t chunks, uint32_t chunk_tokens, uint64_t packet_words, uint32_t core)
{
    const uint32_t segments = ascend_deepep::NotifyChunkSegments(capacity, chunks, chunk_tokens);
    if (segments == 1U) {
        return;
    }
    const uint32_t lanes = world < 8U ? world : 8U;
    const uint64_t lane_stride = uint64_t(world) * chunks;
    for (uint64_t task = uint64_t(threadIdx.x) * CoreCount + core; task < uint64_t(world) * chunks;
         task += CoreCount * kNotifySimtThreads) {
        const uint32_t source = task / chunks, chunk = task % chunks;
        auto* first = scratch + uint64_t(source) * packet_words + 16U + capacity +
                      uint64_t(chunk) * segments * ascend_deepep::kNotifyChunkSegmentWords;
        uint32_t counts[8]{};
        int32_t mask = 0;
        for (uint32_t segment = 0; segment < segments; ++segment) {
            auto* partial = first + segment * ascend_deepep::kNotifyChunkSegmentWords;
            mask |= asc_ldcg(partial + 2U);
#pragma unroll
            for (uint32_t lane = 0; lane < 8U; ++lane) {
                const uint32_t count = uint32_t(asc_ldcg(partial + 3U + lane));
                asc_stcg(partial + 3U + lane, int32_t(counts[lane]));
                counts[lane] += count;
            }
        }
        asc_stcg(ranges + task * 2U, asc_ldcg(first));
        asc_stcg(ranges + task * 2U + 1U,
                 asc_ldcg(first + (segments - 1U) * ascend_deepep::kNotifyChunkSegmentWords + 1U));
        asc_stcg(masks + task, mask);
#pragma unroll
        for (uint32_t lane = 0; lane < 8U; ++lane) {
            if (lane < lanes) {
                asc_stcg(backward_counts + uint64_t(lane) * lane_stride + task, int32_t(counts[lane]));
            }
        }
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyPrefixBackwardChunksVf(
    __gm__ int32_t* offsets, __gm__ int32_t* group_offsets, __gm__ int32_t* source_masks, __gm__ int32_t* group_masks,
    uint32_t rank, uint32_t world, uint32_t chunks, uint32_t core)
{
    const uint32_t lanes = world < 8U ? world : 8U;
    const uint32_t groups = world / (world < 64U ? world : 64U);
    // One owner per (lane, chunk, group). Sources stay in ascending rank order.
    for (uint32_t task = threadIdx.x * CoreCount + core; task < lanes * chunks * groups;
         task += CoreCount * kNotifySimtThreads) {
        const uint32_t lane = task / (chunks * groups);
        const uint32_t chunk = task / groups % chunks, group = task % groups;
        int32_t total = 0, mask = 0;
        for (uint32_t source = 0; source < world; ++source) {
            if (first_hit_schedule::CombineGroup(rank, world, source) != group) {
                continue;
            }
            auto* slot = offsets + (uint64_t(lane) * world + source) * chunks + chunk;
            const int32_t count = asc_ldcg(slot);
            asc_stcg(slot, total);
            total += count;
            if (lane == 0U) {
                mask |= asc_ldcg(source_masks + uint64_t(source) * chunks + chunk);
            }
        }
        asc_stcg(group_offsets + uint64_t(task) * 2U, total);
        if (lane == 0U) {
            asc_stcg(group_masks + group * chunks + chunk, mask);
        }
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyPrefixBackwardTasksVf(__gm__ int32_t* group_offsets,
                                                                           __gm__ int64_t* packets, uint32_t world,
                                                                           uint32_t chunks, uint64_t packet_words,
                                                                           uint32_t core)
{
    const uint32_t lanes = world < 8U ? world : 8U;
    const uint32_t groups = world / (world < 64U ? world : 64U);
    const uint32_t lane = threadIdx.x * CoreCount + core;
    if (lane < lanes) {
        uint32_t total = 0U;
        for (uint32_t task = 0; task < chunks * groups; ++task) {
            auto* slot = group_offsets + (uint64_t(lane) * chunks * groups + task) * 2U;
            const uint32_t count = uint32_t(asc_ldcg(slot));
            asc_stcg(slot, int32_t(total));
            total += count;
            asc_stcg(slot + 1U, int32_t(total));
        }
        asc_stcg(packets + uint64_t(lane) * packet_words, int64_t(total));
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyWriteBackwardTasksVf(
    __gm__ int32_t* forward, __gm__ int32_t* ordinals, __gm__ int32_t* offsets, __gm__ int32_t* group_offsets,
    __gm__ int64_t* packets, __gm__ int32_t* forward_packets, uint32_t rank, uint32_t world, uint32_t chunks,
    uint32_t chunk_tokens, uint32_t tokens, uint32_t topk, uint32_t packet_capacity, uint64_t packet_words,
    uint64_t forward_packet_words, uint32_t core)
{
    const uint32_t worker = threadIdx.x * CoreCount + core;
    const uint32_t source = worker % world;
    const uint32_t source_worker = worker / world;
    const uint32_t source_workers = (CoreCount * kNotifySimtThreads) / world;
    const uint32_t groups = world / (world < 64U ? world : 64U);
    const uint32_t group = first_hit_schedule::CombineGroup(rank, world, source);
    const uint32_t first = tokens < chunk_tokens ? tokens : chunk_tokens;
    const uint32_t splits = first < 4U ? first : 4U;
    const uint32_t segments = ascend_deepep::NotifyChunkSegments(packet_capacity, chunks, chunk_tokens);
    auto* received = forward_packets + uint64_t(source) * forward_packet_words;
    const uint32_t count = uint32_t(asc_ldcg(received));
    for (uint32_t i = source_worker; i < count; i += source_workers) {
        auto* row = forward + (uint64_t(source) * packet_capacity + i) * 6U;
        const int32_t peer = asc_ldcg(row + 3U);
        const int32_t gather = asc_ldcg(row + 5U);
        if (peer < 0 || peer == int32_t(rank) || uint32_t(peer) / 8U != rank / 8U || gather < 0) {
            continue;
        }
        const uint32_t lane = uint32_t(peer) % 8U;
        const uint32_t token = uint32_t(asc_ldcg(row + 1U));
        const uint32_t chunk = token < first ? token * splits / first : token / chunk_tokens + splits - 1U;
        const uint64_t task = (uint64_t(lane) * world + source) * chunks + chunk;
        auto* bounds = group_offsets + ((uint64_t(lane) * chunks + chunk) * groups + group) * 2U;
        uint32_t ordinal = uint32_t(asc_ldcg(ordinals + uint64_t(source) * forward_packet_words + 16U + i));
        if (segments > 1U) {
            const uint32_t chunk_begin =
                chunk < splits ? (chunk * first + splits - 1U) / splits : (chunk + 1U - splits) * chunk_tokens;
            const uint32_t segment = (token - chunk_begin) / ascend_deepep::kNotifyChunkSegmentTokens;
            const uint64_t offset = uint64_t(source) * forward_packet_words + 16U + packet_capacity +
                                    (uint64_t(chunk) * segments + segment) * ascend_deepep::kNotifyChunkSegmentWords;
            ordinal += uint32_t(asc_ldcg(ordinals + offset + 3U + lane));
        }
        const uint32_t output = uint32_t(asc_ldcg(offsets + task)) + uint32_t(asc_ldcg(bounds)) + ordinal;
        auto* out = packets + uint64_t(lane) * packet_words + 8U + uint64_t(output) * 3U;
        // Prefix and stable lane ordinal give each row a unique output, including
        // the chunk-tail marker. The received wire slots remain immutable.
        const uint32_t wire_source = uint32_t(asc_ldcg(received + 16U + uint64_t(i) * 6U));
        const uint32_t topk_id = (wire_source >> kWireSecondaryTopkShift) & kWireTopkMask;
        const uint32_t weight_offset = token * topk + topk_id;
        const uint64_t flag =
            output + 1U == uint32_t(asc_ldcg(bounds + 1U)) ? uint64_t(group * chunks + chunk + 1U) << 32U : 0U;
        asc_stcg(out, int64_t(uint64_t(source) | (uint64_t(weight_offset) << 32U)));
        asc_stcg(out + 1U, int64_t(asc_ldcg(row + 4U)));
        asc_stcg(out + 2U, int64_t(uint64_t(gather) | flag));
    }
    asc_threadfence();
}

template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyCollectBackwardVf(
    __gm__ int64_t* packets, __gm__ int64_t* backward, __gm__ int32_t* counts, __gm__ int32_t* gather_recv,
    __gm__ int32_t* gather_rows, __gm__ int32_t* weight_return_meta, uint32_t world, uint32_t topk, uint32_t capacity,
    uint64_t packet_words, uint32_t core, uint32_t tokens)
{
    const uint32_t worker = threadIdx.x * CoreCount + core;
    for (uint32_t lane = 0; lane < (world < 8U ? world : 8U); ++lane) {
        auto* packet = packets + uint64_t(lane) * packet_words;
        const uint32_t count = asc_ldcg(packet);
        if (worker == lane) {
            asc_stcg(counts + lane, int32_t(count));
        }
        for (uint64_t word = worker; word < uint64_t(count) * 3U; word += (CoreCount * kNotifySimtThreads)) {
            int64_t value = asc_ldcg(packet + 8U + word);
            if (word % 3U == 0U) {
                const uint32_t source = uint32_t(value);
                const uint32_t weight_offset = uint32_t(uint64_t(value) >> 32U);
                // Read the published packet, not another thread's new output.
                asc_stcg(weight_return_meta + asc_ldcg(packet + 8U + word + 1U),
                         int32_t(uint64_t(source) * tokens * topk + weight_offset));
                value = int64_t(source);
            }
            asc_stcg(backward + uint64_t(lane) * capacity * 3U + word, value);
        }
    }
    for (uint32_t peer = worker; peer < world; peer += (CoreCount * kNotifySimtThreads)) {
        asc_stcg(gather_rows + peer, asc_ldcg(gather_recv + peer));
    }
    asc_threadfence();
}

__aicore__ inline void NotifyTransfer(GM_ADDR destination, GM_ADDR source, uint64_t bytes, uint32_t peer,
                                      const NotifyTiling& t, LocalTensor<uint8_t> scratch)
{
    auto* mapped = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(destination, peer));
    GlobalTensor<uint8_t> src;
    GlobalTensor<uint8_t> dst;
    src.SetGlobalBuffer(source);
    if (peer == t.rank) {
        dst.SetGlobalBuffer(destination);
    } else {
        dst.SetGlobalBuffer(mapped);
    }
    for (uint64_t offset = 0; offset < bytes; offset += ascend_deepep::kNotifyCommunicationUbBytes) {
        const uint32_t count = bytes - offset < ascend_deepep::kNotifyCommunicationUbBytes
                                   ? bytes - offset
                                   : ascend_deepep::kNotifyCommunicationUbBytes;
        const DataCopyExtParams copy(1, count, 0, 0, 0);
        DataCopyPad(scratch, src[offset], copy, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyPad(dst[offset], scratch, copy);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    if (peer != t.rank) {
        // Flush remote MTE stores before the next rank-wide barrier.
        aclshmemx_mte_quiet();
    }
}

__aicore__ inline uint32_t NotifyPacketCount(GM_ADDR packet)
{
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packet));
    dcci_cacheline(packet);
    return gm.GetValue(0);
}

// histogram / segment_prefix 的 GM 行本身按 16 个 int32 对齐，包含尾部 padding。
// 每个矩形块只有一个核负责；UB 行固定 64B，不发生尾行自动补齐导致的地址偏移。
template <bool Totals, uint32_t CoreCount>
__aicore__ inline void PrefixLocalTopkCached(__gm__ int32_t* matrix, __gm__ int32_t* segment_prefix,
                                             __gm__ int32_t* counts, __gm__ int32_t* gateways, uint32_t rows,
                                             uint32_t block_rows, uint32_t world, uint32_t experts, uint32_t core,
                                             LocalTensor<int32_t> cache)
{
    static_assert(kPrefixBlockColumns == ascend_deepep::kNotifyPrefixBlockColumns);
    const uint32_t column_blocks = (experts + world + kPrefixBlockColumns - 1U) / kPrefixBlockColumns;
    const uint32_t stride = column_blocks * kPrefixBlockColumns;
    const uint64_t blocks = (uint64_t(rows) + block_rows - 1U) / block_rows * column_blocks;
    GlobalTensor<int32_t> matrix_gm;
    matrix_gm.SetGlobalBuffer(matrix);
    // 上一阶段的 VF 可能读写这块 UB，先排空，再由 MTE2 覆盖。
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    for (uint64_t block = core; block < blocks; block += CoreCount) {
        const uint32_t begin = block / column_blocks * block_rows;
        const uint32_t count = rows - begin < block_rows ? rows - begin : block_rows;
        const uint64_t gm_offset = uint64_t(begin) * stride + block % column_blocks * kPrefixBlockColumns;
        const uint64_t ub_offset = block / CoreCount * block_rows * kPrefixBlockColumns;
        const DataCopyExtParams copy(uint16_t(count), kPrefixBlockColumns * sizeof(int32_t),
                                     (stride - kPrefixBlockColumns) * sizeof(int32_t), 0, 0);
        DataCopyPad(cache[ub_offset], matrix_gm[gm_offset], copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
    asc_vf_call<PrefixLocalTopkBlocksVf<Totals, CoreCount>>(
        dim3(128), reinterpret_cast<__ubuf__ int32_t*>(cache.GetPhyAddr()), segment_prefix, counts, gateways, rows,
        block_rows, world, experts, core);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    for (uint64_t block = core; block < blocks; block += CoreCount) {
        const uint32_t begin = block / column_blocks * block_rows;
        const uint32_t count = rows - begin < block_rows ? rows - begin : block_rows;
        const uint64_t gm_offset = uint64_t(begin) * stride + block % column_blocks * kPrefixBlockColumns;
        const uint64_t ub_offset = block / CoreCount * block_rows * kPrefixBlockColumns;
        const DataCopyExtParams copy(uint16_t(count), kPrefixBlockColumns * sizeof(int32_t), 0,
                                     (stride - kPrefixBlockColumns) * sizeof(int32_t), 0);
        DataCopyPad(matrix_gm[gm_offset], cache[ub_offset], copy);
    }
    // 所有 GM 前缀必须先写回，才能到达外层 SyncAll 并交给下一阶段读取。
    SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
}

namespace diagnostics = ascend_deepep::notify_diagnostics;
// Profile-only UB: one 512B row owned by this AIV, exported once to disjoint GM.
// Ordinary path: 8KiB communication + 176KiB metadata + 24KiB bases/routes UB.
// Scalar stamps follow existing VF drains; entry alignment is diagnostic-only.
template <bool Enabled>
struct NotifyProfile {
    TBuf<TPosition::VECOUT> buffer;
    LocalTensor<uint64_t> words;
    GlobalTensor<uint64_t> output;
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR address, uint64_t sample, const NotifyTiling& t, uint32_t core)
    {
        pipe.InitBuffer(buffer, diagnostics::kUbBytes);
        words = buffer.template Get<uint64_t>();
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(address) + uint64_t(core) * diagnostics::kWords);
        for (uint32_t i = 0; i < diagnostics::kWords; ++i) words.SetValue(i, 0);
        words.SetValue(0, diagnostics::kMagic);
        words.SetValue(1, diagnostics::kVersion);
        words.SetValue(2, t.rank);
        words.SetValue(3, core);
        words.SetValue(4, t.world);
        words.SetValue(5, t.tokens);
        words.SetValue(6, t.topk);
        words.SetValue(7, t.experts);
        words.SetValue(8, t.chunk_tokens);
        words.SetValue(9, sample);
        words.SetValue(10, t.num_cores);
        words.SetValue(11, diagnostics::End);
        words.SetValue(12, (t.cache_parse_hist != 0U) | ((t.cache_parse_routes != 0U) << 1U) |
                               ((t.cache_forward_inputs != 0U) << 2U) | ((t.cache_local_prefix != 0U) << 3U) |
                               ((t.cache_local_prefix_totals != 0U) << 4U) |
                               ((t.forward_count_offset_words != 0U) << 5U));
    }
    __aicore__ inline void Mark(uint32_t phase)
    {
        words.SetValue(diagnostics::kHeaderWords + phase, GetSystemCycle());
    }
    __aicore__ inline void Skip(uint32_t begin, uint32_t end)
    {
        const uint64_t stamp = GetSystemCycle();
        for (uint32_t phase = begin; phase <= end; ++phase) words.SetValue(diagnostics::kHeaderWords + phase, stamp);
    }
    __aicore__ inline void AlignRanks()
    {
        // Diagnostic-only collective. It reduces launch skew but does not calibrate
        // different devices' clocks. Record its wait outside measured work stages.
        words.SetValue(13, GetSystemCycle());
        aclshmemx_barrier_all_vec();
        words.SetValue(14, GetSystemCycle());
        words.SetValue(15, 1U);
    }
    __aicore__ inline void Save()
    {
        // Scalar producer -> MTE3 reader; wait before releasing the profile UB.
        SetFlag<HardEvent::S_MTE3>(EVENT_ID4);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
        DataCopy(output, words, diagnostics::kWords);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
    }
};
template <>
struct NotifyProfile<false> {
    __aicore__ inline void Init(TPipe&, GM_ADDR, uint64_t, const NotifyTiling&, uint32_t) {}
    __aicore__ inline void AlignRanks() {}
    __aicore__ inline void Mark(uint32_t) {}
    __aicore__ inline void Skip(uint32_t, uint32_t) {}
    __aicore__ inline void Save() {}
};

template <uint32_t CoreCount>
__simt_vf__ __launch_bounds__(128) inline void NotifyFinalizeOutputsVf(__gm__ int32_t* totals, __gm__ int32_t* output,
                                                                       uint32_t experts, __gm__ uint32_t* plan,
                                                                       uint32_t header_words, uint64_t mailbox_offset,
                                                                       uint32_t mailbox_words, uint32_t core)
{
    const uint32_t worker = threadIdx.x * CoreCount + core;
    for (uint32_t i = worker; i < experts; i += CoreCount * 128U) asc_stcg(output + i, asc_ldcg(totals + i));
    if (plan != nullptr) {
        // All valid row/prefix ranges are overwritten by the plan builders.
        // Only headers and generation mailboxes need initialization.
        for (uint32_t i = worker; i < header_words; i += CoreCount * 128U) asc_stcg(plan + i, 0U);
        auto* mailbox = reinterpret_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ uint8_t*>(plan) + mailbox_offset);
        for (uint32_t i = worker; i < mailbox_words; i += CoreCount * 128U) asc_stcg(mailbox + i, 0U);
    }
    asc_threadfence();
}

template <uint32_t CoreCount>
__simt_vf__ __launch_bounds__(128) inline void NotifyFinalizeFastOutputsVf(
    __gm__ int32_t* totals, __gm__ int32_t* output, uint32_t experts,
    __gm__ int64_t* input, __gm__ int64_t* topk_copy, uint64_t routes,
    __gm__ int32_t* rank_rows, __gm__ int32_t* gather_rows, __gm__ int32_t* summary,
    uint32_t rank, uint32_t world, uint32_t core)
{
    const uint32_t worker = threadIdx.x * CoreCount + core;
    for (uint32_t i = worker; i < experts; i += CoreCount * 128U) asc_stcg(output + i, asc_ldcg(totals + i));
    if (topk_copy != nullptr) {
        for (uint64_t i = worker; i < routes; i += CoreCount * 128U) asc_stcg(topk_copy + i, asc_ldcg(input + i));
    }
    if (summary != nullptr) {
        const uint32_t local_experts = experts / world;
        const uint32_t begin = rank * local_experts;
        for (uint32_t i = worker; i < local_experts; i += CoreCount * 128U)
            asc_stcg(summary + i, asc_ldcg(totals + begin + i));
        for (uint32_t i = worker; i < world; i += CoreCount * 128U)
            asc_stcg(summary + local_experts + i, asc_ldcg(rank_rows + i));
        for (uint32_t i = worker; i < world; i += CoreCount * 128U)
            asc_stcg(summary + local_experts + world + i, asc_ldcg(gather_rows + i));
    }
    asc_threadfence();
}

template <uint32_t CoreCount, bool Profile>
__aicore__ inline void FinishNotify(GM_ADDR workspace, GM_ADDR dst, GM_ADDR input, GM_ADDR rank_rows,
                                    GM_ADDR gather_rows, const NotifyTiling& t,
                                    NotifyProfile<Profile>& profile)
{
    // CountExchange and ForwardExchange already retired count_send readers.
    // Publish local final outputs and reuse UB without another cross-rank join.
    profile.Mark(diagnostics::FinalizeOutputs);
    if (t.topk_copy_output != 0ULL || t.summary_output != 0ULL) {
        asc_vf_call<NotifyFinalizeFastOutputsVf<CoreCount>>(
            dim3(128), reinterpret_cast<__gm__ int32_t*>(workspace + t.expert_totals),
            reinterpret_cast<__gm__ int32_t*>(t.expert_totals_output), t.experts,
            reinterpret_cast<__gm__ int64_t*>(input),
            reinterpret_cast<__gm__ int64_t*>(t.topk_copy_output),
            uint64_t(t.tokens) * t.topk,
            reinterpret_cast<__gm__ int32_t*>(rank_rows),
            reinterpret_cast<__gm__ int32_t*>(gather_rows),
            reinterpret_cast<__gm__ int32_t*>(t.summary_output),
            t.rank, t.world, GetBlockIdx());
    } else {
        asc_vf_call<NotifyFinalizeOutputsVf<CoreCount>>(
            dim3(128), reinterpret_cast<__gm__ int32_t*>(workspace + t.expert_totals),
            reinterpret_cast<__gm__ int32_t*>(t.expert_totals_output), t.experts, nullptr, 0U, 0U, 0U, GetBlockIdx());
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    // Construction is included in ForwardCount/Prefix/Write/Exchange. Keep
    // the old diagnostic slot empty so it cannot imply a tail plan kernel.
    profile.Skip(diagnostics::DispatchPlan, diagnostics::DispatchPlan);
    profile.Mark(diagnostics::End);
    profile.Save();
}


// Optimization 1: Fused ExpertTotals + RankBases + AddressStride inside UB.
template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyCountReduceFusedVf(
    __ubuf__ int32_t* inbox_ub, __ubuf__ int32_t* bases_ub, __ubuf__ int32_t* rank_rows_ub,
    __ubuf__ int32_t* stride_ub, __gm__ int32_t* bases, __gm__ int32_t* expert_totals, __gm__ int32_t* rank_rows,
    __gm__ int32_t* address_stride, uint32_t rank, uint32_t world, uint32_t experts, uint32_t stride_words,
    uint32_t core)
{
    const uint32_t local_experts = experts / world;
    for (uint32_t peer = threadIdx.x; peer < world; peer += kNotifySimtThreads) {
        const uint32_t e_begin = peer * local_experts;
        const uint32_t e_end = e_begin + local_experts;
        int32_t rank_total = 0;
        const bool owner = (peer % CoreCount) == core;
        for (uint32_t e = e_begin; e < e_end; ++e) {
            int32_t total = 0;
            int32_t source_prefix = 0;
            for (uint32_t s = 0U; s < world; ++s) {
                const int32_t c = inbox_ub[uint64_t(s) * stride_words + e];
                if (s < rank) source_prefix += c;
                total += c;
            }
            const int32_t base_val = rank_total + source_prefix;
            bases_ub[e] = base_val;
            if (owner) {
                asc_stcg(expert_totals + e, total);
                asc_stcg(bases + e, base_val);
            }
            rank_total += total;
        }
        rank_rows_ub[peer] = rank_total;
        if (owner) asc_stcg(rank_rows + peer, rank_total);
    }
    asc_syncthreads();
    if (threadIdx.x == 0U) {
        int32_t stride = 1;
        for (uint32_t p = 0U; p < world; ++p) {
            const int32_t c = rank_rows_ub[p];
            if (c > stride) stride = c;
        }
        stride_ub[0] = stride;
        if (core == 0U) asc_stcg(address_stride, stride);
    }
    asc_threadfence();
}

// Optimization 2: ResolveDst reading meta/bases/stride entirely from UB.
template <uint32_t CoreCount = kSimtCores, bool HasStrideUb = false>
__simt_vf__ __launch_bounds__(128) inline void NotifyResolveDstCachedVf(
    __ubuf__ int32_t* meta_ub, __ubuf__ int32_t* bases_ub, __ubuf__ int32_t* stride_ub,
    __gm__ int32_t* address_stride, __gm__ int64_t* dst, __gm__ int64_t* dispatch_dst,
    uint32_t world, uint32_t experts, uint32_t tokens,
    uint32_t topk, uint32_t core)
{
    const int32_t stride = HasStrideUb ? stride_ub[0] : asc_ldcg(address_stride);
    uint32_t pow2_stride = 1U;
    while (pow2_stride < uint32_t(stride)) pow2_stride <<= 1U;
    const uint32_t local_experts = experts / world;
    const uint32_t tiles = (uint64_t(tokens) + kForwardTile - 1U) / kForwardTile;
    const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
    const uint64_t local_routes = uint64_t(local_tiles) * kForwardTile * topk;
    for (uint64_t lr = threadIdx.x; lr < local_routes; lr += kNotifySimtThreads) {
        const uint32_t lt = uint32_t(lr / (kForwardTile * topk));
        const uint32_t rem = uint32_t(lr % (kForwardTile * topk));
        const uint32_t tok_in_tile = rem / topk;
        const uint32_t k = rem % topk;
        const uint32_t token = (core + lt * CoreCount) * kForwardTile + tok_in_tile;
        if (token >= tokens) continue;
        auto* row = meta_ub + lr * 6U;
        const int32_t expert = row[0];
        int64_t encoded = INT64_MIN;
        int64_t d_encoded = INT64_MIN;
        if (expert >= 0) {
            const int64_t peer = int64_t(uint32_t(expert) / local_experts);
            const int64_t off = int64_t(bases_ub[expert]) + int64_t(row[4]);
            const bool neg = (row[5] & 2) == 0;
            encoded = peer * stride + off;
            d_encoded = peer * int64_t(pow2_stride) + off;
            if (neg) {
                encoded = ~encoded;
                d_encoded = ~d_encoded;
            }
        }
        const uint64_t route_idx = uint64_t(token) * topk + k;
        asc_stcg(dst + route_idx, encoded);
        if (dispatch_dst != nullptr) asc_stcg(dispatch_dst + route_idx, d_encoded);
    }
    asc_threadfence();
}

// Optimization 4 - Stage D1: UB-resident GatherCount + GatherSourcePrefix + ChunkRanges + token_end + bwd_ordinal + weight_return_meta.
template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyUbGatherAndChunksVf(
    __ubuf__ int32_t* packet_ub, __ubuf__ int32_t* local_gather_ub, __ubuf__ int32_t* bwd_ordinal_ub,
    __ubuf__ int32_t* wire_source_ub, __ubuf__ int32_t* warp_sums, __ubuf__ int32_t* seg_partials,
    __gm__ int32_t* prefix, __gm__ int32_t* forward_counts, __gm__ int32_t* ranges, __gm__ int32_t* source_masks,
    __gm__ int32_t* backward_counts, __gm__ int32_t* weight_return_meta, uint32_t rank, uint32_t world,
    uint32_t source, uint32_t sub_core, uint32_t cores_per_source, uint32_t count, uint32_t chunks,
    uint32_t chunk_tokens, uint32_t tokens, uint32_t topk, uint32_t ub_segments)
{
    const uint32_t lanes = world < 8U ? world : 8U;
    const uint64_t lane_stride = uint64_t(world) * chunks;
    if (count > 0U) {
        const uint32_t per = (count + 127U) / 128U;
        const uint32_t begin = threadIdx.x * per;
        const uint32_t end = begin + per < count ? begin + per : count;
        int32_t local_cnt = 0;
        for (uint32_t i = begin; i < end; ++i) {
            wire_source_ub[i] = packet_ub[i * 6U];
            const int32_t peer = packet_ub[i * 6U + 3U];
            if (peer >= 0 && peer != int32_t(rank)) ++local_cnt;
        }
        const uint32_t lane = threadIdx.x & 31U;
        const uint32_t warp = threadIdx.x >> 5U;
        int32_t incl = local_cnt;
        for (uint32_t d = 1U; d < 32U; d <<= 1U) {
            const int32_t p = asc_shfl_up(incl, d, 32);
            if (lane >= d) incl += p;
        }
        if (lane == 31U) warp_sums[warp] = incl;
        asc_syncthreads();
        int32_t warp_base = 0;
        for (uint32_t w = 0U; w < warp; ++w) warp_base += warp_sums[w];
        int32_t total_gather = 0;
        for (uint32_t w = 0U; w < 4U; ++w) total_gather += warp_sums[w];
        int32_t cursor = warp_base + incl - local_cnt;
        for (uint32_t i = begin; i < end; ++i) {
            const int32_t peer = packet_ub[i * 6U + 3U];
            if (peer >= 0 && peer != int32_t(rank)) {
                local_gather_ub[i] = cursor++;
            } else {
                local_gather_ub[i] = -1;
            }
        }
        if (sub_core == 0U && threadIdx.x == 0U) {
            asc_stcg(prefix + source, total_gather);
            asc_stcg(forward_counts + source, int32_t(count));
        }
    } else {
        if (sub_core == 0U && threadIdx.x == 0U) {
            asc_stcg(prefix + source, 0);
            asc_stcg(forward_counts + source, 0);
        }
    }
    asc_syncthreads();

    const uint32_t first = tokens < chunk_tokens ? tokens : chunk_tokens;
    const uint32_t splits = first < 4U ? first : 4U;
    const uint32_t total_tasks = chunks * ub_segments;
    for (uint32_t t_idx = threadIdx.x; t_idx < total_tasks; t_idx += 128U) {
        const uint32_t chunk = t_idx / ub_segments;
        const uint32_t segment = t_idx % ub_segments;
        const uint32_t chunk_begin =
            chunk < splits ? (chunk * first + splits - 1U) / splits : (chunk + 1U - splits) * chunk_tokens;
        const uint32_t chunk_end =
            chunk < splits ? ((chunk + 1U) * first + splits - 1U) / splits : (chunk + 2U - splits) * chunk_tokens;
        const uint32_t seg_begin = chunk_begin + segment * ascend_deepep::kNotifyChunkSegmentTokens;
        const uint32_t tok_lo = seg_begin < chunk_end ? seg_begin : chunk_end;
        const uint32_t seg_end = tok_lo + ascend_deepep::kNotifyChunkSegmentTokens;
        const uint32_t tok_hi = (ub_segments == 1U || seg_end > chunk_end) ? chunk_end : seg_end;
        uint32_t begin = 0U, end = count;
        while (begin < end) {
            const uint32_t mid = begin + (end - begin) / 2U;
            if (uint32_t(packet_ub[mid * 6U + 1U]) < tok_lo) {
                begin = mid + 1U;
            } else {
                end = mid;
            }
        }
        end = begin;
        int32_t mask = 0;
        uint32_t token_begin = begin;
        int32_t previous_token = -1;
        uint32_t counts[8]{};
        while (end < count) {
            auto* row = packet_ub + end * 6U;
            const int32_t token = row[1];
            if (uint32_t(token) >= tok_hi) break;
            if (token != previous_token) {
                for (uint32_t k = token_begin; k < end; ++k) packet_ub[k * 6U] = int32_t(end);
                token_begin = end;
                previous_token = token;
            }
            const int32_t peer = row[3];
            if (peer >= 0 && peer != int32_t(rank)) {
                mask |= 1 << (peer % 8);
                uint32_t ordinal = 0U;
#pragma unroll
                for (uint32_t lane = 0U; lane < 8U; ++lane) {
                    const bool matches = uint32_t(peer) == rank / 8U * 8U + lane;
                    ordinal += matches ? counts[lane] : 0U;
                    counts[lane] += matches;
                }
                if (uint32_t(peer) / 8U == rank / 8U) bwd_ordinal_ub[end] = int32_t(ordinal);
            }
            ++end;
        }
        for (uint32_t k = token_begin; k < end; ++k) packet_ub[k * 6U] = int32_t(end);
        const uint64_t task = uint64_t(source) * chunks + chunk;
        if (ub_segments > 1U) {
            auto* partial = seg_partials + (chunk * ub_segments + segment) * ascend_deepep::kNotifyChunkSegmentWords;
            partial[0] = int32_t(begin);
            partial[1] = int32_t(end);
            partial[2] = mask;
#pragma unroll
            for (uint32_t lane = 0U; lane < 8U; ++lane) partial[3U + lane] = int32_t(counts[lane]);
        } else if (sub_core == 0U) {
            asc_stcg(ranges + task * 2U, int32_t(begin));
            asc_stcg(ranges + task * 2U + 1U, int32_t(end));
            asc_stcg(source_masks + task, mask);
#pragma unroll
            for (uint32_t lane = 0U; lane < 8U; ++lane) {
                if (lane < lanes) {
                    asc_stcg(backward_counts + uint64_t(lane) * lane_stride + task, int32_t(counts[lane]));
                }
            }
        }
    }
    if (ub_segments > 1U) {
        asc_syncthreads();
        for (uint32_t chunk = threadIdx.x; chunk < chunks; chunk += 128U) {
            auto* first_p = seg_partials + chunk * ub_segments * ascend_deepep::kNotifyChunkSegmentWords;
            uint32_t counts[8]{};
            int32_t mask = 0;
            for (uint32_t seg = 0U; seg < ub_segments; ++seg) {
                auto* p = first_p + seg * ascend_deepep::kNotifyChunkSegmentWords;
                mask |= p[2];
#pragma unroll
                for (uint32_t lane = 0U; lane < 8U; ++lane) {
                    const uint32_t c = uint32_t(p[3U + lane]);
                    p[3U + lane] = int32_t(counts[lane]);
                    counts[lane] += c;
                }
            }
            if (sub_core == 0U) {
                const uint64_t task = uint64_t(source) * chunks + chunk;
                asc_stcg(ranges + task * 2U, first_p[0]);
                asc_stcg(ranges + task * 2U + 1U,
                         first_p[(ub_segments - 1U) * ascend_deepep::kNotifyChunkSegmentWords + 1U]);
                asc_stcg(source_masks + task, mask);
#pragma unroll
                for (uint32_t lane = 0U; lane < 8U; ++lane) {
                    if (lane < lanes) {
                        asc_stcg(backward_counts + uint64_t(lane) * lane_stride + task, int32_t(counts[lane]));
                    }
                }
            }
        }
        asc_syncthreads();
        for (uint32_t i = threadIdx.x; i < count; i += 128U) {
            const int32_t peer = packet_ub[i * 6U + 3U];
            if (peer >= 0 && peer != int32_t(rank) && uint32_t(peer) / 8U == rank / 8U) {
                const uint32_t token = uint32_t(packet_ub[i * 6U + 1U]);
                const uint32_t chunk = token < first ? token * splits / first : token / chunk_tokens + splits - 1U;
                const uint32_t chunk_begin =
                    chunk < splits ? (chunk * first + splits - 1U) / splits : (chunk + 1U - splits) * chunk_tokens;
                const uint32_t seg = (token - chunk_begin) / ascend_deepep::kNotifyChunkSegmentTokens;
                const uint32_t lane = uint32_t(peer) % 8U;
                bwd_ordinal_ub[i] +=
                    seg_partials[(chunk * ub_segments + seg) * ascend_deepep::kNotifyChunkSegmentWords + 3U + lane];
            }
        }
    }

    for (uint32_t i = sub_core * 128U + threadIdx.x; i < count; i += cores_per_source * 128U) {
        const int32_t token = packet_ub[i * 6U + 1U];
        const uint32_t ws = uint32_t(wire_source_ub[i]);
        const int32_t source_rank = int32_t(ws & kWireRankMask);
        if (i == 0U || packet_ub[(i - 1U) * 6U + 1U] != token) {
            const uint32_t slot = (ws >> kWirePrimaryTopkShift) & kWireTopkMask;
            asc_stcg(weight_return_meta + packet_ub[i * 6U + 2U],
                     int32_t((uint64_t(source_rank) * tokens + token) * topk + slot));
        }
        if (packet_ub[i * 6U + 3U] == int32_t(rank)) {
            const uint32_t slot = (ws >> kWireSecondaryTopkShift) & kWireTopkMask;
            asc_stcg(weight_return_meta + packet_ub[i * 6U + 4U],
                     int32_t((uint64_t(source_rank) * tokens + token) * topk + slot));
        }
    }
    asc_threadfence();
}

// Optimization 4 - Stage D2a: compute source_base and fill col 5 in UB.
template <uint32_t CoreCount = kSimtCores>
__simt_vf__ __launch_bounds__(128) inline void NotifyUbFillGatherColVf(
    __ubuf__ int32_t* packet_ub, __ubuf__ int32_t* local_gather_ub, __ubuf__ int32_t* source_base_ub,
    __gm__ int32_t* prefix, __gm__ int32_t* gather_send, uint32_t rank, uint32_t world, uint32_t source,
    uint32_t slice_begin, uint32_t slice_end, uint32_t core)
{
    if (threadIdx.x == 0U) {
        int32_t total = 0;
        int32_t my_base = 0;
        for (uint32_t s = 0U; s < world; ++s) {
            const int32_t c = asc_ldcg(prefix + s);
            if (s == source) my_base = total;
            total += c;
        }
        if (core == 0U) {
            asc_stcg(prefix + world, total);
            asc_stcg(gather_send + rank, total);
        }
        source_base_ub[0] = my_base;
    }
    asc_syncthreads();
    const int32_t source_base = source_base_ub[0];
    for (uint32_t i = slice_begin + threadIdx.x; i < slice_end; i += 128U) {
        const int32_t lg = local_gather_ub[i];
        packet_ub[i * 6U + 5U] = lg >= 0 ? source_base + lg : -1;
    }
    asc_threadfence();
}

// Optimization 4 - Stage D2b: fused BackwardChunkPrefix + BackwardTaskPrefix inside UB on cores 0..lanes-1.
__simt_vf__ __launch_bounds__(128) inline void NotifyUbBackwardPrefixFusedVf(
    __ubuf__ int32_t* offsets_ub, __ubuf__ int32_t* masks_ub, __ubuf__ int32_t* group_off_ub,
    __gm__ int32_t* group_offsets, __gm__ int32_t* group_masks, __gm__ int64_t* bwd_packets, uint32_t rank,
    uint32_t world, uint32_t chunks, uint32_t lane, uint64_t bwd_packet_words)
{
    const uint32_t groups = world / (world < 64U ? world : 64U);
    const uint32_t cg_count = chunks * groups;
    for (uint32_t cg = threadIdx.x; cg < cg_count; cg += 128U) {
        const uint32_t chunk = cg / groups;
        const uint32_t group = cg % groups;
        int32_t total = 0;
        int32_t mask = 0;
        for (uint32_t s = 0U; s < world; ++s) {
            if (first_hit_schedule::CombineGroup(rank, world, s) != group) continue;
            auto* slot = offsets_ub + s * chunks + chunk;
            const int32_t c = *slot;
            *slot = total;
            total += c;
            if (lane == 0U) mask |= masks_ub[s * chunks + chunk];
        }
        group_off_ub[cg * 2U] = total;
        if (lane == 0U) asc_stcg(group_masks + group * chunks + chunk, mask);
    }
    asc_syncthreads();
    if (threadIdx.x == 0U) {
        uint32_t total = 0U;
        for (uint32_t cg = 0U; cg < cg_count; ++cg) {
            const uint32_t c = uint32_t(group_off_ub[cg * 2U]);
            auto* gdst = group_offsets + (uint64_t(lane) * cg_count + cg) * 2U;
            asc_stcg(gdst, int32_t(total));
            total += c;
            asc_stcg(gdst + 1U, int32_t(total));
        }
        asc_stcg(bwd_packets + uint64_t(lane) * bwd_packet_words, int64_t(total));
    }
    asc_threadfence();
}

// Optimization 4 - Stage D3: 100% UB-resident BackwardWrite.
__simt_vf__ __launch_bounds__(128) inline void NotifyUbWriteBackwardTasksVf(
    __ubuf__ int32_t* packet_ub, __ubuf__ int32_t* local_gather_ub, __ubuf__ int32_t* bwd_ordinal_ub,
    __ubuf__ int32_t* wire_source_ub, __ubuf__ int32_t* offsets_ub, __ubuf__ int32_t* group_ub,
    __ubuf__ int32_t* source_base_ub, __gm__ int64_t* bwd_packets, uint32_t rank, uint32_t world, uint32_t source,
    uint32_t sub_core, uint32_t cores_per_source, uint32_t count, uint32_t chunks, uint32_t chunk_tokens,
    uint32_t tokens, uint32_t topk, uint32_t cpad_c, uint32_t cpad_cg, uint64_t bwd_packet_words)
{
    const uint32_t groups = world / (world < 64U ? world : 64U);
    const uint32_t group = first_hit_schedule::CombineGroup(rank, world, source);
    const uint32_t first = tokens < chunk_tokens ? tokens : chunk_tokens;
    const uint32_t splits = first < 4U ? first : 4U;
    const int32_t source_base = source_base_ub[0];
    for (uint32_t i = sub_core * 128U + threadIdx.x; i < count; i += cores_per_source * 128U) {
        const int32_t lg = local_gather_ub[i];
        if (lg < 0) continue;
        const int32_t peer = packet_ub[i * 6U + 3U];
        if (uint32_t(peer) / 8U != rank / 8U) continue;
        const uint32_t lane = uint32_t(peer) % 8U;
        const uint32_t token = uint32_t(packet_ub[i * 6U + 1U]);
        const uint32_t chunk = token < first ? token * splits / first : token / chunk_tokens + splits - 1U;
        const uint32_t ord = uint32_t(bwd_ordinal_ub[i]);
        const uint32_t task_off = uint32_t(offsets_ub[lane * cpad_c + chunk]);
        const uint32_t g_idx = lane * cpad_cg + (chunk * groups + group) * 2U;
        const uint32_t b_lo = uint32_t(group_ub[g_idx]);
        const uint32_t b_hi = uint32_t(group_ub[g_idx + 1U]);
        const uint32_t output = task_off + b_lo + ord;
        const uint32_t ws = uint32_t(wire_source_ub[i]);
        const uint32_t topk_id = (ws >> kWireSecondaryTopkShift) & kWireTopkMask;
        const uint32_t weight_offset = token * topk + topk_id;
        const uint64_t flag = (output + 1U == b_hi) ? (uint64_t(group * chunks + chunk + 1U) << 32U) : 0U;
        const int32_t gather = source_base + lg;
        auto* out = bwd_packets + uint64_t(lane) * bwd_packet_words + 8U + uint64_t(output) * 3U;
        asc_stcg(out, int64_t(uint64_t(source) | (uint64_t(weight_offset) << 32U)));
        asc_stcg(out + 1U, int64_t(packet_ub[i * 6U + 4U]));
        asc_stcg(out + 2U, int64_t(uint64_t(gather) | flag));
    }
    asc_threadfence();
}

template <uint32_t CoreCount>
__simt_vf__ __launch_bounds__(128) inline void NotifyClearRankGatherVf(__gm__ int32_t* prefix, __gm__ int32_t* gathered,
                                                                       __gm__ int32_t* backward_counts,
                                                                       __gm__ int32_t* masks, uint32_t world,
                                                                       uint32_t chunks, uint32_t core)
{
    const uint32_t worker = threadIdx.x * CoreCount + core;
    const uint32_t lanes = world < 8U ? world : 8U;
    const uint32_t groups = world / (world < 64U ? world : 64U);
    for (uint32_t i = worker; i <= world; i += CoreCount * kNotifySimtThreads) {
        asc_stcg(prefix + i, int32_t(0));
        if (i < world) asc_stcg(gathered + i, int32_t(0));
    }
    if (worker < lanes) asc_stcg(backward_counts + worker, int32_t(0));
    for (uint32_t i = worker; i < groups * chunks; i += CoreCount * kNotifySimtThreads) asc_stcg(masks + i, int32_t(0));
    asc_threadfence();
}

template <uint32_t CoreCount, bool ProfileEnabled = false, bool RankDedup = false>
__aicore__ inline void FullNotify(GM_ADDR input, GM_ADDR workspace, GM_ADDR meta_address, GM_ADDR hist_address,
                                  GM_ADDR bases_address, GM_ADDR prefix_address, GM_ADDR counts_address,
                                  GM_ADDR gateways_address, GM_ADDR local_dst, GM_ADDR mask, GM_ADDR dst,
                                  GM_ADDR forward, GM_ADDR forward_counts, GM_ADDR backward, GM_ADDR backward_counts,
                                  GM_ADDR ranges, GM_ADDR masks, GM_ADDR rank_rows, GM_ADDR gather_rows,
                                  GM_ADDR weight_return_meta, const NotifyTiling& t, GM_ADDR profile_address = nullptr,
                                  uint64_t sample = 0)
{
    const uint32_t core = GetBlockIdx();
    TPipe pipe;
    NotifyProfile<ProfileEnabled> profile;
    profile.Init(pipe, profile_address, sample, t, core);
    profile.AlignRanks();
    profile.Mark(diagnostics::Setup);
    TBuf<TPosition::VECOUT> scratch_buffer;
    pipe.InitBuffer(scratch_buffer, ascend_deepep::kNotifyCommunicationUbBytes);
    auto scratch = scratch_buffer.Get<uint8_t>();
    TBuf<TPosition::VECIN> forward_meta_buffer;
    TBuf<TPosition::VECIN> forward_bases_buffer;
    TBuf<TPosition::VECCALC> dispatch_plan_buffer;
    LocalTensor<int32_t> dispatch_plan_ub;
    static_assert(ascend_deepep::kNotifyDynamicUbBytes + ascend_deepep::kNotifyDispatchPlanUbBytes +
                      (ProfileEnabled ? diagnostics::kUbBytes : 0U) <=
                  216U * 1024U);
    const auto& dp = t.dispatch_plan;
    if (dp.address) {
        pipe.InitBuffer(dispatch_plan_buffer, ascend_deepep::kNotifyDispatchPlanUbBytes);
        dispatch_plan_ub = dispatch_plan_buffer.Get<int32_t>();
        asc_vf_call<NotifyDispatchInitVf<CoreCount>>(
            dim3(128), reinterpret_cast<__gm__ uint32_t*>(dp.address), uint32_t(dp.rows_offset / 4U), dp.mailbox_offset,
            ascend_deepep::kClosSplitMailboxBytes / 4U, uint32_t(dp.phase_bytes / 4U),
            ascend_deepep::DefaultClosPeerTableOptions(t.world), core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
    }
    pipe.InitBuffer(forward_meta_buffer, ascend_deepep::kNotifyForwardMetaUbBytes);
    pipe.InitBuffer(forward_bases_buffer, ascend_deepep::kNotifyForwardBasesUbBytes);
    auto forward_meta_ub = forward_meta_buffer.Get<int32_t>();
    auto forward_bases_ub = forward_bases_buffer.Get<int32_t>();
    const bool cache_forward = t.cache_forward_inputs != 0U;
    auto* forward_plan =
        reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()) + t.forward_plan_offset_words;
    auto* forward_token_prefix =
        reinterpret_cast<__ubuf__ uint16_t*>(forward_meta_ub.GetPhyAddr()) + t.forward_token_prefix_offset_words * 2U;
    auto* forward_tile_counts =
        reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()) + t.forward_count_offset_words;
    auto* meta = reinterpret_cast<__gm__ int32_t*>(meta_address);
    auto* hist = reinterpret_cast<__gm__ int32_t*>(hist_address);
    auto* counts = reinterpret_cast<__gm__ int32_t*>(counts_address);
    auto* gateways = reinterpret_cast<__gm__ int32_t*>(gateways_address);
    auto* bases = reinterpret_cast<__gm__ int32_t*>(bases_address);
    auto* rank_counts = reinterpret_cast<__gm__ int32_t*>(rank_rows);
    auto* prefix = reinterpret_cast<__gm__ int32_t*>(prefix_address);
    // 独立的本地 scratch，避免快卡提前发送 gather 数据覆盖慢卡的任务偏移。
    auto* backward_task_offsets = reinterpret_cast<__gm__ int32_t*>(workspace + t.backward_task_offsets);
    auto* forward_offsets = reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_tile_offsets);
    auto* gather_offsets = reinterpret_cast<__gm__ int32_t*>(workspace + t.gather_tile_offsets);
    auto* backward_group_offsets = reinterpret_cast<__gm__ int32_t*>(workspace + t.backward_group_offsets);
    auto* expert_totals = reinterpret_cast<__gm__ int32_t*>(workspace + t.expert_totals);
    auto* address_stride = reinterpret_cast<__gm__ int32_t*>(workspace + t.address_stride);
    auto* local_segments = reinterpret_cast<__gm__ int32_t*>(workspace + t.local_prefix_segments);
    static_assert(kPrefixSegmentTiles == ascend_deepep::kNotifyPrefixSegmentTiles);
    static_assert(kForwardTile == ascend_deepep::kNotifyForwardTileRows);
    profile.Mark(diagnostics::ParseTopk);
    if (t.cache_parse_hist != 0U) {
        // 保持 tile/token/slot 顺序，UB 只替代计数的存储位置，不使用原子分配序号。
        const uint32_t hist_stride = (t.experts + t.world + 15U) / 16U * 16U;
        const uint32_t tiles = (uint64_t(t.tokens) + kTileTokens - 1U) / kTileTokens;
        if (core < tiles) {
            const uint32_t local_tiles = (tiles - core + CoreCount - 1U) / CoreCount;
            Duplicate(forward_meta_ub, int32_t(0), local_tiles * hist_stride);
            PipeBarrier<PIPE_V>();
        }
        if (t.cache_parse_routes != 0U) {
            // bases UB is available for cached routes until the forward phase.
            auto* routes_ub = reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr());
            asc_vf_call<ParseLocalTopkTokensVf<CoreCount, RankDedup>>(
                dim3(128), reinterpret_cast<__gm__ ascend_deepep::topk_idx_t*>(input),
                reinterpret_cast<__gm__ int64_t*>(mask), meta, t.rank, t.world, t.tokens, t.topk, t.experts,
                t.chunk_tokens, core, routes_ub);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            // 下一 VF 的 tile 线程读取多个 token 线程的结果，显式保护 V 到 V 依赖。
            PipeBarrier<PIPE_V>();
            asc_vf_call<CountLocalTopkTilesVf<CoreCount>>(
                dim3(128), meta, t.world, t.tokens, t.topk, t.experts, core,
                reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()), routes_ub);
            // 排空最后一个 route UB 读者，之后才允许 MTE2 预取 bases 到同一缓冲。
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        } else {
            asc_vf_call<ParseLocalTopkVf<true, CoreCount, RankDedup>>(
                dim3(128), reinterpret_cast<__gm__ ascend_deepep::topk_idx_t*>(input),
                reinterpret_cast<__gm__ int64_t*>(mask), meta, hist, t.rank, t.world, t.tokens, t.topk, t.experts,
                t.chunk_tokens, core, reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()));
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        GlobalTensor<int32_t> hist_gm;
        hist_gm.SetGlobalBuffer(hist);
        for (uint32_t tile = core; tile < tiles; tile += CoreCount) {
            DataCopy(hist_gm[uint64_t(tile) * hist_stride], forward_meta_ub[uint64_t(tile / CoreCount) * hist_stride],
                     hist_stride);
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        // 排空全部 histogram 存储，再允许后面的 forward 预取覆盖这块 UB。
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    } else {
        asc_vf_call<ParseLocalTopkVf<false, CoreCount, RankDedup>>(
            dim3(128), reinterpret_cast<__gm__ ascend_deepep::topk_idx_t*>(input),
            reinterpret_cast<__gm__ int64_t*>(mask), meta, hist, t.rank, t.world, t.tokens, t.topk, t.experts,
            t.chunk_tokens, core, reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()));
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    profile.Mark(diagnostics::LocalWaitParseTopk);
    SyncAll<true>();
    profile.Mark(diagnostics::LocalPrefixSegments);
    const uint32_t prefix_tiles = (uint64_t(t.tokens) + kTileTokens - 1U) / kTileTokens;
    const uint32_t prefix_segments = (prefix_tiles + kPrefixSegmentTiles - 1U) / kPrefixSegmentTiles;
    if (t.cache_local_prefix != 0U) {
        PrefixLocalTopkCached<false, CoreCount>(hist, local_segments, counts, gateways, prefix_tiles,
                                                kPrefixSegmentTiles, t.world, t.experts, core, forward_meta_ub);
    } else {
        asc_vf_call<PrefixLocalTopkSegmentsVf<CoreCount>>(dim3(128), hist, local_segments, t.world, t.tokens, t.experts,
                                                          core);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    profile.Mark(diagnostics::LocalWaitLocalPrefixSegments);
    SyncAll<true>();
    profile.Mark(diagnostics::LocalPrefixTotals);
    if (t.cache_local_prefix_totals != 0U) {
        PrefixLocalTopkCached<true, CoreCount>(local_segments, local_segments, counts, gateways, prefix_segments,
                                               prefix_segments, t.world, t.experts, core, forward_meta_ub);
    } else {
        asc_vf_call<PrefixLocalTopkSegmentTotalsVf<CoreCount>>(dim3(128), local_segments, counts, gateways, t.world,
                                                               t.tokens, t.experts, core);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    profile.Mark(diagnostics::LocalWaitLocalPrefixTotals);
    SyncAll<true>();
    profile.Mark(diagnostics::FinalizeTopk);
    asc_vf_call<FinalizeLocalTopkVf<true, CoreCount>>(dim3(128), meta, reinterpret_cast<__gm__ int32_t*>(local_dst),
                                                      hist, t.world, t.tokens, t.topk, t.experts, core, local_segments);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    profile.Mark(diagnostics::PackCounts);
    asc_vf_call<NotifyPackCountsVf<CoreCount>>(
        dim3(128), counts, reinterpret_cast<__gm__ int32_t*>(workspace + t.count_send), t.experts, core);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    profile.Mark(diagnostics::LocalWaitFinalizeTopk);
    SyncAll<true>();
    profile.Mark(diagnostics::CountExchange);
    for (uint32_t peer = core; peer < t.world; peer += CoreCount) {
        NotifyTransfer(workspace + t.count_recv + uint64_t(t.rank) * t.count_stride, workspace + t.count_send,
                       uint64_t(t.experts) * 4U, peer, t, scratch);
    }
    profile.Mark(diagnostics::GlobalWaitCountExchange);
    aclshmemx_barrier_all_vec();
    const uint32_t tiles = (uint64_t(t.tokens) + kForwardTile - 1U) / kForwardTile;
    const bool opt_count_reduce =
        uint64_t(t.world) * t.count_stride <= ascend_deepep::kNotifyForwardMetaUbBytes &&
        uint64_t(t.experts) * sizeof(int32_t) <= ascend_deepep::kNotifyForwardBasesUbBytes &&
        t.world <= 128U &&
        uint64_t(t.world + 1U) * sizeof(int32_t) <= ascend_deepep::kNotifyCommunicationUbBytes;
    profile.Mark(diagnostics::ExpertTotals);
    auto scratch_i32 = scratch.ReinterpretCast<int32_t>();
    if (opt_count_reduce) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        GlobalTensor<int32_t> count_recv_gm;
        count_recv_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace + t.count_recv));
        const DataCopyExtParams inbox_copy(1U, uint32_t(uint64_t(t.world) * t.count_stride), 0U, 0U, 0U);
        DataCopyPad(forward_meta_ub, count_recv_gm, inbox_copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        asc_vf_call<NotifyCountReduceFusedVf<CoreCount>>(
            dim3(128), reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(scratch_i32.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(scratch_i32[t.world].GetPhyAddr()),
            bases, expert_totals, rank_counts, address_stride,
            t.rank, t.world, t.experts, uint32_t(t.count_stride / 4U), core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        profile.Skip(diagnostics::LocalWaitExpertTotals, diagnostics::LocalWaitAddressStride);
    } else {
        asc_vf_call<NotifyExpertTotalsVf<CoreCount>>(dim3(128),
                                                     reinterpret_cast<__gm__ int32_t*>(workspace + t.count_recv), bases,
                                                     expert_totals, t.rank, t.world, t.experts, t.count_stride / 4U,
                                                     core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        profile.Mark(diagnostics::LocalWaitExpertTotals);
        SyncAll<true>();
        profile.Mark(diagnostics::RankBases);
        asc_vf_call<NotifyBasesVf<CoreCount>>(dim3(128), expert_totals, bases, rank_counts, t.world, t.experts, core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        profile.Mark(diagnostics::LocalWaitRankBases);
        SyncAll<true>();
        profile.Mark(diagnostics::AddressStride);
        asc_vf_call<NotifyAddressStrideVf<CoreCount>>(dim3(128), rank_counts, address_stride, t.world, core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        profile.Mark(diagnostics::LocalWaitAddressStride);
        SyncAll<true>();
    }
    profile.Mark(diagnostics::ResolveDst);
    if (cache_forward) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (!opt_count_reduce) {
            GlobalTensor<int32_t> bases_gm;
            bases_gm.SetGlobalBuffer(bases);
            const DataCopyExtParams bases_copy(1, t.experts * sizeof(int32_t), 0, 0, 0);
            DataCopyPad(forward_bases_ub, bases_gm, bases_copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        }
        GlobalTensor<int32_t> meta_gm;
        meta_gm.SetGlobalBuffer(meta);
        const uint32_t tile_words = kForwardTile * t.topk * 6U;
        for (uint32_t tile = core; tile < tiles; tile += CoreCount) {
            const uint32_t token_begin = tile * kForwardTile;
            const uint32_t token_count = t.tokens - token_begin < kForwardTile ? t.tokens - token_begin : kForwardTile;
            const uint32_t local_tile = tile / CoreCount;
            const DataCopyExtParams meta_copy(1, token_count * t.topk * 6U * sizeof(int32_t), 0, 0, 0);
            DataCopyPad(forward_meta_ub[local_tile * tile_words], meta_gm[uint64_t(token_begin) * t.topk * 6U],
                        meta_copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        if (opt_count_reduce) {
            asc_vf_call<NotifyResolveDstCachedVf<CoreCount, true>>(
                dim3(128), reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(scratch_i32[t.world].GetPhyAddr()), address_stride,
                reinterpret_cast<__gm__ int64_t*>(dst),
                reinterpret_cast<__gm__ int64_t*>(t.dispatch_dst_output),
                t.world, t.experts, t.tokens, t.topk, core);
        } else {
            asc_vf_call<NotifyResolveDstCachedVf<CoreCount, false>>(
                dim3(128), reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), nullptr, address_stride,
                reinterpret_cast<__gm__ int64_t*>(dst),
                reinterpret_cast<__gm__ int64_t*>(t.dispatch_dst_output),
                t.world, t.experts, t.tokens, t.topk, core);
        }
    } else {
        if (opt_count_reduce) {
            SyncAll<true>();
        }
        asc_vf_call<NotifyResolveDstVf<CoreCount>>(dim3(128), meta, bases, address_stride,
                                                   reinterpret_cast<__gm__ int64_t*>(dst),
                                                   t.world, t.experts, uint64_t(t.tokens) * t.topk, core,
                                                   reinterpret_cast<__gm__ int64_t*>(t.dispatch_dst_output));
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    profile.Mark(diagnostics::ForwardCount);
    if (cache_forward) {
        if (t.forward_token_prefix_offset_words != 0U) {
            const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
            if (local_tiles != 0U) {
                Duplicate(forward_meta_ub[t.forward_token_prefix_offset_words], int32_t(0),
                          local_tiles * t.world * kForwardTile / 2U);
                PipeBarrier<PIPE_V>();
            }
            asc_vf_call<NotifyForwardTokensVf<CoreCount>>(
                dim3(128), t.tokens, t.topk, t.world, core,
                reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()), forward_plan, forward_token_prefix);
        } else if (t.forward_count_offset_words != 0U) {
            // Parse routes are already drained before this phase. Count storage
            // starts after the aligned bases, which ForwardWrite must preserve.
            const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
            if (local_tiles != 0U) {
                Duplicate(forward_bases_ub[t.forward_count_offset_words], int32_t(0), local_tiles * t.world);
                PipeBarrier<PIPE_V>();
            }
            asc_vf_call<NotifyForwardTilesVf<false, true, true, CoreCount, true, RankDedup>>(
                dim3(128), meta, bases, forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send),
                t.rank, t.world, t.experts, t.tokens, t.topk, t.forward_stride / 4U, core,
                reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), forward_plan, forward_tile_counts);
        } else if (t.forward_plan_offset_words != 0U) {
            asc_vf_call<NotifyForwardTilesVf<false, true, true, CoreCount, false, RankDedup>>(
                dim3(128), meta, bases, forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send),
                t.rank, t.world, t.experts, t.tokens, t.topk, t.forward_stride / 4U, core,
                reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), forward_plan, forward_tile_counts);
        } else {
            asc_vf_call<NotifyForwardTilesVf<false, true, false, CoreCount, false, RankDedup>>(
                dim3(128), meta, bases, forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send),
                t.rank, t.world, t.experts, t.tokens, t.topk, t.forward_stride / 4U, core,
                reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), forward_plan, forward_tile_counts);
        }
    } else {
        asc_vf_call<NotifyForwardTilesVf<false, false, false, CoreCount, false, RankDedup>>(
            dim3(128), meta, bases, forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send),
            t.rank, t.world, t.experts, t.tokens, t.topk, t.forward_stride / 4U, core,
            reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), forward_plan, forward_tile_counts);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    if (t.forward_token_prefix_offset_words != 0U) {
        // token 计数和前缀只在本核 UB 内交接，无需增加全核同步。
        PipeBarrier<PIPE_V>();
        asc_vf_call<NotifyForwardTokenPrefixVf<CoreCount>>(dim3(128), forward_offsets, t.tokens, t.world, core,
                                                           forward_token_prefix);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
    } else if (t.forward_count_offset_words != 0U) {
        PipeBarrier<PIPE_V>();
        asc_vf_call<NotifyExportForwardCountsVf<CoreCount>>(dim3(128), forward_offsets, t.tokens, t.world, core,
                                                            forward_tile_counts);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
    }
    if (dp.address) {
        const uint32_t max_fwd_tiles = (tiles + CoreCount - 1U) / CoreCount;
        const uint32_t max_sub_tiles = max_fwd_tiles * 2U;
        const uint32_t wpad = (t.world + 7U) / 8U * 8U;
        const bool opt_dp_rows_fast =
            t.world <= 64U && t.forward_token_prefix_offset_words != 0U && max_sub_tiles <= 8U &&
            uint64_t(wpad) * (1U + uint64_t(max_sub_tiles) * 4U) * sizeof(int32_t) <=
                ascend_deepep::kNotifyDispatchPlanUbBytes &&
            uint64_t(max_sub_tiles) * 16U * sizeof(uint64_t) <= ascend_deepep::kNotifyCommunicationUbBytes;
        if (opt_dp_rows_fast) {
            const uint32_t sub_tiles_all = (t.tokens + 15U) / 16U;
            const uint32_t local_tiles = core < tiles ? (tiles - core + CoreCount - 1U) / CoreCount : 0U;
            const uint32_t hist_stride = (t.experts + t.world + 15U) / 16U * 16U;
            GlobalTensor<int32_t> gw_gm, hist_gm, seg_gm;
            gw_gm.SetGlobalBuffer(gateways);
            hist_gm.SetGlobalBuffer(hist);
            seg_gm.SetGlobalBuffer(local_segments);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            const DataCopyExtParams gw_copy(1U, t.world * sizeof(int32_t), 0U, 0U, 0U);
            DataCopyPad(dispatch_plan_ub, gw_gm, gw_copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            for (uint32_t lt_sub = 0U; lt_sub < local_tiles * 2U; ++lt_sub) {
                const uint32_t sub_t = (core + lt_sub / 2U * CoreCount) * 2U + lt_sub % 2U;
                const uint32_t off = wpad + lt_sub * 4U * wpad;
                if (sub_t < sub_tiles_all) {
                    DataCopyPad(dispatch_plan_ub[off], hist_gm[uint64_t(sub_t) * hist_stride + t.experts], gw_copy,
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    DataCopyPad(dispatch_plan_ub[off + wpad],
                                seg_gm[uint64_t(sub_t / 16U) * hist_stride + t.experts], gw_copy,
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    if (sub_t + 1U < sub_tiles_all) {
                        DataCopyPad(dispatch_plan_ub[off + 2U * wpad],
                                    hist_gm[uint64_t(sub_t + 1U) * hist_stride + t.experts], gw_copy,
                                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                        DataCopyPad(dispatch_plan_ub[off + 3U * wpad],
                                    seg_gm[uint64_t((sub_t + 1U) / 16U) * hist_stride + t.experts], gw_copy,
                                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    }
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            PipeBarrier<PIPE_V>();
            asc_vf_call<NotifyDispatchRowsFastVf<CoreCount>>(
                dim3(128), reinterpret_cast<__gm__ int32_t*>(dp.address + dp.scratch_offset), t.rank, t.world, wpad,
                t.tokens, t.topk, core, reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                forward_plan, reinterpret_cast<__ubuf__ int32_t*>(dispatch_plan_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint64_t*>(scratch.GetPhyAddr()));
        } else if (t.forward_plan_offset_words != 0U) {
            asc_vf_call<NotifyDispatchRowsVf<false, CoreCount, true, true>>(
                dim3(128), meta, hist, local_segments, gateways, bases,
                reinterpret_cast<__gm__ int32_t*>(dp.address + 64U),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.rows_offset),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.scratch_offset), t.rank, t.world, t.tokens, t.topk,
                t.experts, RankDedup ? 1U : 8U, core, reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                forward_plan);
        } else if (cache_forward) {
            asc_vf_call<NotifyDispatchRowsVf<false, CoreCount, true>>(
                dim3(128), meta, hist, local_segments, gateways, bases,
                reinterpret_cast<__gm__ int32_t*>(dp.address + 64U),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.rows_offset),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.scratch_offset), t.rank, t.world, t.tokens, t.topk,
                t.experts, RankDedup ? 1U : 8U, core, reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                forward_plan);
        } else {
            asc_vf_call<NotifyDispatchRowsVf<false, CoreCount>>(
                dim3(128), meta, hist, local_segments, gateways, bases,
                reinterpret_cast<__gm__ int32_t*>(dp.address + 64U),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.rows_offset),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.scratch_offset), t.rank, t.world, t.tokens, t.topk,
                t.experts, RankDedup ? 1U : 8U, core, reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                forward_plan);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
    }
    profile.Mark(diagnostics::LocalWaitResolveDst);
    SyncAll<true>();
    profile.Mark(diagnostics::ForwardPrefix);
    if (dp.address) NotifyDispatchPrefix<CoreCount>(t, dispatch_plan_ub);
    // count 交换已排空，此处复用通信 scratch，不覆盖仍供 row writer 使用的 meta/plan。
    // 每核拥有 gateway=core,core+CoreCount,...，每个 UB 行起点按 32B 对齐。
    const uint32_t prefix_stride = t.forward_prefix_ub_stride;
    if (prefix_stride != 0U) {
        auto prefix_ub = scratch.ReinterpretCast<int32_t>();
        GlobalTensor<int32_t> offsets_gm;
        offsets_gm.SetGlobalBuffer(forward_offsets);
        const DataCopyExtParams prefix_copy(1, tiles * sizeof(int32_t), 0, 0, 0);
        for (uint32_t gateway = core; gateway < t.world; gateway += CoreCount) {
            DataCopyPad(prefix_ub[(gateway / CoreCount) * prefix_stride], offsets_gm[uint64_t(gateway) * tiles],
                        prefix_copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        asc_vf_call<NotifyForwardPrefixVf<true, CoreCount>>(
            dim3(128), forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send), t.world,
            t.tokens, t.forward_stride / 4U, core, reinterpret_cast<__ubuf__ int32_t*>(prefix_ub.GetPhyAddr()));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t gateway = core; gateway < t.world; gateway += CoreCount) {
            // 只回写有效 tile，不将 UB 行尾 padding 写入相邻 gateway 的 GM 区域。
            DataCopyPad(offsets_gm[uint64_t(gateway) * tiles], prefix_ub[(gateway / CoreCount) * prefix_stride],
                        prefix_copy);
        }
        // 先排空 prefix 写回，再允许后续发送用 MTE2 覆盖同一 scratch。
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    } else {
        asc_vf_call<NotifyForwardPrefixVf<false, CoreCount>>(
            dim3(128), forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send), t.world,
            t.tokens, t.forward_stride / 4U, core, nullptr);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    profile.Mark(diagnostics::LocalWaitForwardPrefix);
    SyncAll<true>();
    profile.Mark(diagnostics::ForwardWrite);
    bool dp_dir_cached = false;
    if (dp.address) dp_dir_cached = NotifyDispatchDirectory<CoreCount>(t, dispatch_plan_ub);
    if (t.forward_plan_offset_words != 0U) {
        // count VF 写出的 UB 计划将由同核不同线程读取，显式保证 V 到 V 的依赖。
        PipeBarrier<PIPE_V>();
        if (t.forward_token_prefix_offset_words != 0U) {
            asc_vf_call<NotifyForwardRowsVf<true, CoreCount, RankDedup>>(
                dim3(128), forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send), t.rank,
                t.world, t.experts, t.tokens, t.topk, t.forward_stride / 4U, core,
                reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), forward_plan, forward_token_prefix);
        } else {
            asc_vf_call<NotifyForwardRowsVf<false, CoreCount, RankDedup>>(
                dim3(128), forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send), t.rank,
                t.world, t.experts, t.tokens, t.topk, t.forward_stride / 4U, core,
                reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), forward_plan, forward_token_prefix);
        }
    } else if (cache_forward) {
        asc_vf_call<NotifyForwardTilesVf<true, true, false, CoreCount, false, RankDedup>>(
            dim3(128), meta, bases, forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send),
            t.rank, t.world, t.experts, t.tokens, t.topk, t.forward_stride / 4U, core,
            reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), forward_plan, forward_tile_counts);
    } else {
        asc_vf_call<NotifyForwardTilesVf<true, false, false, CoreCount, false, RankDedup>>(
            dim3(128), meta, bases, forward_offsets, reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send),
            t.rank, t.world, t.experts, t.tokens, t.topk, t.forward_stride / 4U, core,
            reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()), forward_plan, forward_tile_counts);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    profile.Mark(diagnostics::LocalWaitForwardWrite);
    SyncAll<true>();
    profile.Mark(diagnostics::ForwardExchange);
    if (dp.address) {
        if (t.forward_plan_offset_words != 0U) {
            if (dp_dir_cached) {
                asc_vf_call<NotifyDispatchEmitCachedVf<CoreCount, true>>(
                    dim3(128), reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()), forward_plan,
                    reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()),
                    reinterpret_cast<__gm__ int32_t*>(dp.address + 64U),
                    reinterpret_cast<__gm__ int32_t*>(dp.address + dp.rows_offset),
                    reinterpret_cast<__gm__ int32_t*>(dp.address + dp.scratch_offset), t.rank, t.world, t.tokens, t.topk,
                    t.experts, core, reinterpret_cast<__ubuf__ int32_t*>(dispatch_plan_ub.GetPhyAddr()));
            } else {
                asc_vf_call<NotifyDispatchEmitCachedVf<CoreCount, false>>(
                    dim3(128), reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()), forward_plan,
                    reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr()),
                    reinterpret_cast<__gm__ int32_t*>(dp.address + 64U),
                    reinterpret_cast<__gm__ int32_t*>(dp.address + dp.rows_offset),
                    reinterpret_cast<__gm__ int32_t*>(dp.address + dp.scratch_offset), t.rank, t.world, t.tokens, t.topk,
                    t.experts, core, nullptr);
            }
        } else if (cache_forward) {
            asc_vf_call<NotifyDispatchRowsVf<true, CoreCount, true>>(
                dim3(128), meta, hist, local_segments, gateways, bases,
                reinterpret_cast<__gm__ int32_t*>(dp.address + 64U),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.rows_offset),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.scratch_offset), t.rank, t.world, t.tokens, t.topk,
                t.experts, RankDedup ? 1U : 8U, core, reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                forward_plan);
        } else {
            asc_vf_call<NotifyDispatchRowsVf<true, CoreCount>>(
                dim3(128), meta, hist, local_segments, gateways, bases,
                reinterpret_cast<__gm__ int32_t*>(dp.address + 64U),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.rows_offset),
                reinterpret_cast<__gm__ int32_t*>(dp.address + dp.scratch_offset), t.rank, t.world, t.tokens, t.topk,
                t.experts, RankDedup ? 1U : 8U, core, reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr()),
                forward_plan);
        }
    }
    for (uint32_t peer = core; peer < t.world; peer += CoreCount) {
        auto* packet = workspace + t.forward_send + uint64_t(peer) * t.forward_stride;
        NotifyTransfer(workspace + t.forward_recv + uint64_t(t.rank) * t.forward_stride, packet,
                       64U + uint64_t(NotifyPacketCount(packet)) * 24U, peer, t, scratch);
    }
    if (dp.address) {
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
    }
    profile.Mark(diagnostics::GlobalWaitForwardExchange);
    aclshmemx_barrier_all_vec();
    const uint32_t cores_per_source =
        (t.world != 0U && t.world <= CoreCount && CoreCount % t.world == 0U) ? (CoreCount / t.world) : 0U;
    bool opt_post_fwd_ub = false;
    if constexpr (!RankDedup) {
        const uint32_t lanes = t.world < 8U ? t.world : 8U;
        const uint32_t groups = t.world / (t.world < 64U ? t.world : 64U);
        const uint32_t cpad_wc = (t.world * t.chunks + 7U) / 8U * 8U;
        const uint32_t cpad_gc = (t.chunks * groups * 2U + 7U) / 8U * 8U;
        const uint32_t cpad_c = (t.chunks + 7U) / 8U * 8U;
        const uint32_t cpad_cg = (t.chunks * groups * 2U + 7U) / 8U * 8U;
        const uint32_t ub_words = ascend_deepep::kNotifyCommunicationUbBytes / 4U;
        if (cores_per_source > 0U && t.world <= 64U &&
            uint64_t(t.world) * t.chunks * sizeof(int32_t) <= 4096U &&
            uint64_t(2U) * cpad_wc + cpad_gc <= ub_words &&
            uint64_t(lanes) * (cpad_c + cpad_cg) <= ub_words) {
            uint32_t max_fwd_count = 0U;
            for (uint32_t s = 0U; s < t.world; ++s) {
                const uint32_t c = NotifyPacketCount(workspace + t.forward_recv + uint64_t(s) * t.forward_stride);
                if (c > max_fwd_count) max_fwd_count = c;
            }
            opt_post_fwd_ub = max_fwd_count <= 5120U;
        }
    }
    if constexpr (!RankDedup) {
        if (opt_post_fwd_ub) {
            const uint32_t source = core % t.world;
            const uint32_t sub_core = core / t.world;
            const uint32_t lanes = t.world < 8U ? t.world : 8U;
            const uint32_t groups = t.world / (t.world < 64U ? t.world : 64U);
            const uint32_t cpad_wc = (t.world * t.chunks + 7U) / 8U * 8U;
            const uint32_t cpad_c = (t.chunks + 7U) / 8U * 8U;
            const uint32_t cpad_cg = (t.chunks * groups * 2U + 7U) / 8U * 8U;
            const uint32_t count =
                NotifyPacketCount(workspace + t.forward_recv + uint64_t(source) * t.forward_stride);
            const uint32_t raw_seg = ascend_deepep::NotifyChunkSegments(t.forward_capacity, t.chunks, t.chunk_tokens);
            const uint32_t ub_segments =
                (uint64_t(t.chunks) * raw_seg * ascend_deepep::kNotifyChunkSegmentWords <= 1000U) ? raw_seg : 1U;
            static_assert(5120U * 8U * 4U <= ascend_deepep::kNotifyForwardMetaUbBytes);
            static_assert((5120U + 8U + 1000U) * 4U <= ascend_deepep::kNotifyForwardBasesUbBytes);
            auto* packet_ub_ptr = reinterpret_cast<__ubuf__ int32_t*>(forward_meta_ub.GetPhyAddr());
            auto* local_gather_ub_ptr = packet_ub_ptr + 5120U * 6U;
            auto* bwd_ordinal_ub_ptr = packet_ub_ptr + 5120U * 7U;
            auto* wire_source_ub_ptr = reinterpret_cast<__ubuf__ int32_t*>(forward_bases_ub.GetPhyAddr());
            auto* warp_sums_ptr = wire_source_ub_ptr + 5120U;
            auto* seg_partials_ptr = wire_source_ub_ptr + 5128U;

            profile.Mark(diagnostics::GatherCount);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            if (count > 0U) {
                GlobalTensor<int32_t> pkt_gm;
                pkt_gm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_recv + uint64_t(source) * t.forward_stride) +
                    16U);
                DataCopyPad(forward_meta_ub, pkt_gm, DataCopyExtParams(1U, count * 24U, 0U, 0U, 0U),
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
            asc_vf_call<NotifyUbGatherAndChunksVf<CoreCount>>(
                dim3(128), packet_ub_ptr, local_gather_ub_ptr, bwd_ordinal_ub_ptr, wire_source_ub_ptr, warp_sums_ptr,
                seg_partials_ptr, prefix, reinterpret_cast<__gm__ int32_t*>(forward_counts),
                reinterpret_cast<__gm__ int32_t*>(ranges),
                reinterpret_cast<__gm__ int32_t*>(workspace + t.source_chunk_masks), backward_task_offsets,
                reinterpret_cast<__gm__ int32_t*>(weight_return_meta), t.rank, t.world, source, sub_core,
                cores_per_source, count, t.chunks, t.chunk_tokens, t.tokens, t.topk, ub_segments);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            profile.Mark(diagnostics::LocalWaitGatherCount);
            SyncAll<true>();
            profile.Skip(diagnostics::GatherSourcePrefix, diagnostics::LocalWaitGatherPrefix);

            profile.Mark(diagnostics::BuildForwardRows);
            const uint32_t slice_per =
                count > 0U ? (((count + cores_per_source - 1U) / cores_per_source + 3U) & ~3U) : 0U;
            const uint32_t slice_begin = sub_core * slice_per < count ? sub_core * slice_per : count;
            const uint32_t slice_end = slice_begin + slice_per < count ? slice_begin + slice_per : count;
            asc_vf_call<NotifyUbFillGatherColVf<CoreCount>>(
                dim3(128), packet_ub_ptr, local_gather_ub_ptr, warp_sums_ptr, prefix,
                reinterpret_cast<__gm__ int32_t*>(workspace + t.gather_send), t.rank, t.world, source, slice_begin,
                slice_end, core);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            if (slice_end > slice_begin) {
                GlobalTensor<int32_t> fwd_gm;
                fwd_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(forward) +
                                       (uint64_t(source) * t.forward_capacity + slice_begin) * 6U);
                DataCopyPad(fwd_gm, forward_meta_ub[slice_begin * 6U],
                            DataCopyExtParams(1U, (slice_end - slice_begin) * 24U, 0U, 0U, 0U));
            }
            if (core < lanes) {
                const uint32_t lane = core;
                GlobalTensor<int32_t> bo_gm;
                bo_gm.SetGlobalBuffer(backward_task_offsets + uint64_t(lane) * t.world * t.chunks);
                const DataCopyExtParams bo_copy(1U, t.world * t.chunks * sizeof(int32_t), 0U, 0U, 0U);
                DataCopyPad(scratch_i32, bo_gm, bo_copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                if (lane == 0U) {
                    GlobalTensor<int32_t> sm_gm;
                    sm_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace + t.source_chunk_masks));
                    DataCopyPad(scratch_i32[cpad_wc], sm_gm, bo_copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                asc_vf_call<NotifyUbBackwardPrefixFusedVf>(
                    dim3(128), reinterpret_cast<__ubuf__ int32_t*>(scratch_i32.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int32_t*>(scratch_i32[cpad_wc].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int32_t*>(scratch_i32[2U * cpad_wc].GetPhyAddr()), backward_group_offsets,
                    reinterpret_cast<__gm__ int32_t*>(masks),
                    reinterpret_cast<__gm__ int64_t*>(workspace + t.backward_send), t.rank, t.world, t.chunks, lane,
                    t.backward_stride / 8U);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyPad(bo_gm, scratch_i32, bo_copy);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            profile.Skip(diagnostics::ChunkRangesBackwardCount, diagnostics::ChunkRangesBackwardCount);
            profile.Mark(diagnostics::LocalWaitBuildForwardRows);
            SyncAll<true>();
            profile.Skip(diagnostics::BackwardChunkPrefix, diagnostics::LocalWaitBackwardTaskPrefix);

            profile.Mark(diagnostics::BackwardWrite);
            GlobalTensor<int32_t> bto_gm, bgo_gm;
            bto_gm.SetGlobalBuffer(backward_task_offsets);
            bgo_gm.SetGlobalBuffer(backward_group_offsets);
            const DataCopyExtParams c_copy(1U, t.chunks * sizeof(int32_t), 0U, 0U, 0U);
            const DataCopyExtParams cg_copy(1U, t.chunks * groups * 2U * sizeof(int32_t), 0U, 0U, 0U);
            for (uint32_t lane = 0U; lane < lanes; ++lane) {
                DataCopyPad(scratch_i32[lane * cpad_c],
                            bto_gm[(uint64_t(lane) * t.world + source) * t.chunks], c_copy,
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                DataCopyPad(scratch_i32[lanes * cpad_c + lane * cpad_cg],
                            bgo_gm[uint64_t(lane) * t.chunks * groups * 2U], cg_copy,
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            asc_vf_call<NotifyUbWriteBackwardTasksVf>(
                dim3(128), packet_ub_ptr, local_gather_ub_ptr, bwd_ordinal_ub_ptr, wire_source_ub_ptr,
                reinterpret_cast<__ubuf__ int32_t*>(scratch_i32.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(scratch_i32[lanes * cpad_c].GetPhyAddr()), warp_sums_ptr,
                reinterpret_cast<__gm__ int64_t*>(workspace + t.backward_send), t.rank, t.world, source, sub_core,
                cores_per_source, count, t.chunks, t.chunk_tokens, t.tokens, t.topk, cpad_c, cpad_cg,
                t.backward_stride / 8U);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            profile.Mark(diagnostics::LocalWaitBackwardWrite);
            SyncAll<true>();
        }
    }
    if (!opt_post_fwd_ub) {
        if constexpr (RankDedup) {
            profile.Skip(diagnostics::GatherCount, diagnostics::LocalWaitGatherPrefix);
            profile.Mark(diagnostics::BuildForwardRows);
            asc_vf_call<NotifyClearRankGatherVf<CoreCount>>(
                dim3(128), prefix, reinterpret_cast<__gm__ int32_t*>(gather_rows),
                reinterpret_cast<__gm__ int32_t*>(backward_counts), reinterpret_cast<__gm__ int32_t*>(masks), t.world,
                t.chunks, core);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
        } else {
            profile.Mark(diagnostics::GatherCount);
            asc_vf_call<NotifyGatherCountTilesVf<CoreCount>>(
                dim3(128), reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_recv), gather_offsets,
                reinterpret_cast<__gm__ int32_t*>(forward), t.rank, t.world, t.forward_capacity, t.forward_stride / 4U,
                core);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            profile.Mark(diagnostics::LocalWaitGatherCount);
            SyncAll<true>();
            profile.Mark(diagnostics::GatherSourcePrefix);
            asc_vf_call<NotifyGatherSourcePrefixVf<CoreCount>>(
                dim3(128), reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_recv), gather_offsets, prefix, t.world,
                t.forward_capacity, t.forward_stride / 4U, core);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            profile.Mark(diagnostics::LocalWaitGatherSourcePrefix);
            SyncAll<true>();
            profile.Mark(diagnostics::GatherPrefix);
            asc_vf_call<NotifyGatherPrefixVf<CoreCount>>(
                dim3(128), prefix, reinterpret_cast<__gm__ int32_t*>(workspace + t.gather_send), t.rank, t.world, core);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            profile.Mark(diagnostics::LocalWaitGatherPrefix);
            SyncAll<true>();
        }
        if constexpr (!RankDedup) profile.Mark(diagnostics::BuildForwardRows);
        asc_vf_call<NotifyBuildForwardRowsVf<CoreCount, RankDedup>>(
            dim3(128), reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_recv), gather_offsets, prefix,
            reinterpret_cast<__gm__ int32_t*>(forward), reinterpret_cast<__gm__ int32_t*>(forward_counts),
            reinterpret_cast<__gm__ int32_t*>(weight_return_meta), t.rank, t.world, t.forward_capacity,
            t.forward_stride / 4U, core, t.tokens, t.topk);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        profile.Mark(diagnostics::ChunkRangesBackwardCount);
        auto* backward_ordinals = reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_send);
        asc_vf_call<NotifyChunkRangesVf<CoreCount>>(
            dim3(128), reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_recv),
            reinterpret_cast<__gm__ int32_t*>(forward), t.forward_capacity, reinterpret_cast<__gm__ int32_t*>(ranges),
            reinterpret_cast<__gm__ int32_t*>(workspace + t.source_chunk_masks), backward_task_offsets,
            backward_ordinals, t.rank, t.world, t.chunks, t.chunk_tokens, t.tokens, t.forward_stride / 4U, core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        if (ascend_deepep::NotifyChunkSegments(t.forward_capacity, t.chunks, t.chunk_tokens) > 1U) {
            PipeBarrier<PIPE_V>();
            asc_vf_call<NotifyPrefixChunkSegmentsVf<CoreCount>>(
                dim3(128), backward_ordinals, reinterpret_cast<__gm__ int32_t*>(ranges),
                reinterpret_cast<__gm__ int32_t*>(workspace + t.source_chunk_masks), backward_task_offsets,
                t.forward_capacity, t.world, t.chunks, t.chunk_tokens, t.forward_stride / 4U, core);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
        }
        profile.Mark(diagnostics::LocalWaitBuildForwardRows);
        SyncAll<true>();
        if constexpr (RankDedup) {
            profile.Skip(diagnostics::BackwardChunkPrefix, diagnostics::CollectBackward);
            FinishNotify<CoreCount>(workspace, dst, input, rank_rows, gather_rows, t, profile);
            return;
        }
        profile.Mark(diagnostics::BackwardChunkPrefix);
        asc_vf_call<NotifyPrefixBackwardChunksVf<CoreCount>>(
            dim3(128), backward_task_offsets, backward_group_offsets,
            reinterpret_cast<__gm__ int32_t*>(workspace + t.source_chunk_masks),
            reinterpret_cast<__gm__ int32_t*>(masks), t.rank, t.world, t.chunks, core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        profile.Mark(diagnostics::LocalWaitBackwardChunkPrefix);
        SyncAll<true>();
        profile.Mark(diagnostics::BackwardTaskPrefix);
        asc_vf_call<NotifyPrefixBackwardTasksVf<CoreCount>>(
            dim3(128), backward_group_offsets, reinterpret_cast<__gm__ int64_t*>(workspace + t.backward_send), t.world,
            t.chunks, t.backward_stride / 8U, core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        profile.Mark(diagnostics::LocalWaitBackwardTaskPrefix);
        SyncAll<true>();
        profile.Mark(diagnostics::BackwardWrite);
        asc_vf_call<NotifyWriteBackwardTasksVf<CoreCount>>(
            dim3(128), reinterpret_cast<__gm__ int32_t*>(forward), backward_ordinals, backward_task_offsets,
            backward_group_offsets, reinterpret_cast<__gm__ int64_t*>(workspace + t.backward_send),
            reinterpret_cast<__gm__ int32_t*>(workspace + t.forward_recv), t.rank, t.world, t.chunks, t.chunk_tokens,
            t.tokens, t.topk, t.forward_capacity, t.backward_stride / 8U, t.forward_stride / 4U, core);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        profile.Mark(diagnostics::LocalWaitBackwardWrite);
        SyncAll<true>();
    }
    profile.Mark(diagnostics::BackwardGatherExchange);
    for (uint32_t peer = core; peer < t.world; peer += CoreCount) {
        if (peer / 8U == t.rank / 8U) {
            auto* packet = workspace + t.backward_send + uint64_t(peer % 8U) * t.backward_stride;
            NotifyTransfer(workspace + t.backward_recv + uint64_t(t.rank % 8U) * t.backward_stride, packet,
                           64U + uint64_t(NotifyPacketCount(packet)) * 24U, peer, t, scratch);
        }
        NotifyTransfer(workspace + t.gather_recv + uint64_t(t.rank) * sizeof(int32_t),
                       workspace + t.gather_send + uint64_t(t.rank) * sizeof(int32_t), sizeof(int32_t), peer, t,
                       scratch);
    }
    profile.Mark(diagnostics::GlobalWaitBackwardGatherExchange);
    aclshmemx_barrier_all_vec();
    profile.Mark(diagnostics::CollectBackward);
    asc_vf_call<NotifyCollectBackwardVf<CoreCount>>(
        dim3(128), reinterpret_cast<__gm__ int64_t*>(workspace + t.backward_recv),
        reinterpret_cast<__gm__ int64_t*>(backward), reinterpret_cast<__gm__ int32_t*>(backward_counts),
        reinterpret_cast<__gm__ int32_t*>(workspace + t.gather_recv), reinterpret_cast<__gm__ int32_t*>(gather_rows),
        reinterpret_cast<__gm__ int32_t*>(weight_return_meta), t.world, t.topk, t.backward_capacity,
        t.backward_stride / 8U, core, t.tokens);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    FinishNotify<CoreCount>(workspace, dst, input, rank_rows, workspace + t.gather_recv, t, profile);
}
#endif
}  // namespace

// Notify 的输出会交给后续 dispatch/combine 使用。这个 barrier kernel 负责
// 跨 rank 的阶段交接，确保元数据就绪后再进入 payload 通信。
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void notify_dispatch_barrier_kernel(uint32_t instance_id)
{
    aclshmemx_instance_ctx_set(instance_id);
#if !defined(CATLASS_ARCH) || CATLASS_ARCH == 3510
    util_set_ffts_config(0U);
    aclshmemx_barrier_all_vec();
#endif
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void notify_full_kernel(
    GM_ADDR input, GM_ADDR workspace, GM_ADDR meta, GM_ADDR hist, GM_ADDR bases, GM_ADDR prefix, GM_ADDR counts,
    GM_ADDR gateways, GM_ADDR local_dst, GM_ADDR mask, GM_ADDR dst, GM_ADDR forward, GM_ADDR forward_counts,
    GM_ADDR backward, GM_ADDR backward_counts, GM_ADDR ranges, GM_ADDR masks, GM_ADDR rank_rows, GM_ADDR gather_rows,
    GM_ADDR weight_return_meta, ascend_deepep::NotifyTiling t)
{
    aclshmemx_instance_ctx_set(t.instance_id);
#if !defined(CATLASS_ARCH) || CATLASS_ARCH == 3510
    util_set_ffts_config(0U);
    // 核数在入口选择编译期特化，SIMT 热循环中的除法仍可优化成常量移位。
    if (t.num_cores == 64U) {
        if (t.rank_dedup) {
            FullNotify<64U, false, true>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask,
                                         dst, forward, forward_counts, backward, backward_counts, ranges, masks,
                                         rank_rows, gather_rows, weight_return_meta, t);
        } else {
            FullNotify<64U>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask, dst,
                            forward, forward_counts, backward, backward_counts, ranges, masks, rank_rows, gather_rows,
                            weight_return_meta, t);
        }
    } else {
        if (t.rank_dedup) {
            FullNotify<32U, false, true>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask,
                                         dst, forward, forward_counts, backward, backward_counts, ranges, masks,
                                         rank_rows, gather_rows, weight_return_meta, t);
        } else {
            FullNotify<32U>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask, dst,
                            forward, forward_counts, backward, backward_counts, ranges, masks, rank_rows, gather_rows,
                            weight_return_meta, t);
        }
    }
#endif
}

extern "C" ASCEND_DEEPEP_EXPORT void notify_full_kernel_do(
    void* stream, uint8_t* input, uint8_t* workspace, uint8_t* meta, uint8_t* hist, uint8_t* bases, uint8_t* prefix,
    uint8_t* counts, uint8_t* gateways, uint8_t* local_dst, uint8_t* mask, uint8_t* dst, uint8_t* forward,
    uint8_t* forward_counts, uint8_t* backward, uint8_t* backward_counts, uint8_t* ranges, uint8_t* masks,
    uint8_t* rank_rows, uint8_t* gather_rows, uint8_t* weight_return_meta, uint8_t* tiling)
{
    // SIMD 主核调用的 SIMT VF 也访问这些 TPipe buffer，必须在启动时声明动态 UB 范围。
    const auto& config = *reinterpret_cast<ascend_deepep::NotifyTiling*>(tiling);
    notify_full_kernel<<<config.num_cores,
                         ASCEND_DEEPEP_KERNEL_LAUNCH_UB(
                             ascend_deepep::kNotifyDynamicUbBytes +
                             (config.dispatch_plan.address ? ascend_deepep::kNotifyDispatchPlanUbBytes : 0U)),
                         stream>>>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask, dst,
                                   forward, forward_counts, backward, backward_counts, ranges, masks, rank_rows,
                                   gather_rows, weight_return_meta, config);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void notify_profile_kernel(
    GM_ADDR input, GM_ADDR workspace, GM_ADDR meta, GM_ADDR hist, GM_ADDR bases, GM_ADDR prefix, GM_ADDR counts,
    GM_ADDR gateways, GM_ADDR local_dst, GM_ADDR mask, GM_ADDR dst, GM_ADDR forward, GM_ADDR forward_counts,
    GM_ADDR backward, GM_ADDR backward_counts, GM_ADDR ranges, GM_ADDR masks, GM_ADDR rank_rows, GM_ADDR gather_rows,
    GM_ADDR weight_return_meta, GM_ADDR profile, uint64_t sample, ascend_deepep::NotifyTiling t)
{
    aclshmemx_instance_ctx_set(t.instance_id);
#if !defined(CATLASS_ARCH) || CATLASS_ARCH == 3510
    util_set_ffts_config(0U);
    // 核数在入口选择编译期特化，SIMT 热循环中的除法仍可优化成常量移位。
    if (t.num_cores == 64U) {
        if (t.rank_dedup) {
            FullNotify<64U, true, true>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask,
                                        dst, forward, forward_counts, backward, backward_counts, ranges, masks,
                                        rank_rows, gather_rows, weight_return_meta, t, profile, sample);
        } else {
            FullNotify<64U, true>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask, dst,
                                  forward, forward_counts, backward, backward_counts, ranges, masks, rank_rows,
                                  gather_rows, weight_return_meta, t, profile, sample);
        }
    } else {
        if (t.rank_dedup) {
            FullNotify<32U, true, true>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask,
                                        dst, forward, forward_counts, backward, backward_counts, ranges, masks,
                                        rank_rows, gather_rows, weight_return_meta, t, profile, sample);
        } else {
            FullNotify<32U, true>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask, dst,
                                  forward, forward_counts, backward, backward_counts, ranges, masks, rank_rows,
                                  gather_rows, weight_return_meta, t, profile, sample);
        }
    }
#endif
}

extern "C" ASCEND_DEEPEP_EXPORT void notify_profile_kernel_do(
    void* stream, uint8_t* input, uint8_t* workspace, uint8_t* meta, uint8_t* hist, uint8_t* bases, uint8_t* prefix,
    uint8_t* counts, uint8_t* gateways, uint8_t* local_dst, uint8_t* mask, uint8_t* dst, uint8_t* forward,
    uint8_t* forward_counts, uint8_t* backward, uint8_t* backward_counts, uint8_t* ranges, uint8_t* masks,
    uint8_t* rank_rows, uint8_t* gather_rows, uint8_t* weight_return_meta, uint8_t* profile, uint64_t sample,
    uint8_t* tiling)
{
    // SIMD 主核调用的 SIMT VF 也访问这些 TPipe buffer，必须在启动时声明动态 UB 范围。
    const auto& config = *reinterpret_cast<ascend_deepep::NotifyTiling*>(tiling);
    notify_profile_kernel<<<config.num_cores,
                            ASCEND_DEEPEP_KERNEL_LAUNCH_UB(
                                ascend_deepep::kNotifyDynamicUbBytes + ascend_deepep::notify_diagnostics::kUbBytes +
                                (config.dispatch_plan.address ? ascend_deepep::kNotifyDispatchPlanUbBytes : 0U)),
                            stream>>>(input, workspace, meta, hist, bases, prefix, counts, gateways, local_dst, mask,
                                      dst, forward, forward_counts, backward, backward_counts, ranges, masks, rank_rows,
                                      gather_rows, weight_return_meta, profile, sample, config);
}

extern "C" ASCEND_DEEPEP_EXPORT void notify_dispatch_barrier_kernel_do(void* stream, uint32_t num_cores,
                                                                       uint32_t instance_id)
{
    notify_dispatch_barrier_kernel<<<num_cores, ASCEND_DEEPEP_KERNEL_LAUNCH_UB(0), stream>>>(instance_id);
}
