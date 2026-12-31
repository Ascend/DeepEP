// Adapted from Ascend/MoonEP d8495c4, npu_patch/native/kernels/planning.cpp.
// Copyright (c) 2026 Moonshot AI. See moonep_rank.LICENSE.
// Preserve rank histogram, peer reduction, greedy allocation, prefetch selection
// and stable SIMT assignment. MegaMoE consumes physical IDs before dispatch.
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "common/moonep_cost_placement.hpp"
#include "common/moonep_owner_cost.hpp"
#include "common/moonep_placement_v4.hpp"
#include "common/moonep_rank_layout.hpp"
#include "kernels/mega_moe/common/moonep_small_replicas.hpp"
#if defined(__NPU_DEVICE__)
#include "mc2_common/mc2_moe_context.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "common/moonep_rank_barrier.hpp"
#define MOONEP_PREFIX_INLINE __aicore__ inline
#include "common/moonep_rank_prefix.hpp"
#undef MOONEP_PREFIX_INLINE
using namespace AscendC;
namespace {

constexpr int32_t kFillTileElems = 1024; // must be 32B aligned
constexpr int32_t kInt32Bytes = 4;
constexpr int32_t kMaxPlanningCores = 56;
constexpr int32_t kMaxPlanningRanks = 1024;
constexpr int32_t kAscend950MixedUbSizeBytes = 216 * 1024;
constexpr int32_t kPlanningUbSizeBytes = 216 * 1024;
constexpr int32_t kCoreCursorSimtMaxThreads = 256;
constexpr int32_t kCoreCursorThreadPrefixBytes =
    kCoreCursorSimtMaxThreads * kInt32Bytes;
constexpr int32_t kCoreCursorCarryBytes = 32;
constexpr int32_t kCursorWorkerScratchRowElems = 32 / kInt32Bytes;
constexpr int32_t kDupSrcTileElems = 1024;
constexpr int32_t kSourceDupSimtMaxThreads = 1024;
constexpr int32_t kSourceDupInboxSlotElems = 8;
constexpr int32_t kPrefetchSimtMaxThreads = 1024;
constexpr int32_t kPrefetchSimtItemsPerThread = 32;
constexpr int32_t kRouteHistogramTileElems = 4096;
constexpr int32_t kTpeReduceExpertsPerCore = 64;
constexpr int32_t kTpeReduceRegRowBytes =
    kTpeReduceExpertsPerCore * kInt32Bytes;
constexpr int32_t kSourceDupPackTinyChunkGroups = 16;
constexpr int32_t kSourceDupPackSmallChunkGroups = 32;
constexpr int32_t kSourceDupPackMediumChunkGroups = 64;
constexpr int32_t kSourceDupPackLargeChunkGroups = 128;
constexpr int32_t kSourceDupPackXLargeChunkGroups = 256;
constexpr int32_t kDstSimtMaxThreads = 1024;
constexpr int32_t kDstSimtMinChunkElems = 32;
constexpr int32_t kDstSimtMaxChunkElems = 128;
constexpr int32_t kDstSimtContextElems = 16;
constexpr int32_t kDstSimtContextBytes = kDstSimtContextElems * kInt32Bytes;
constexpr int32_t kMaxDuplicateInt32Elems =
    kPlanningUbSizeBytes / kInt32Bytes;
static_assert(kPlanningUbSizeBytes <= kAscend950MixedUbSizeBytes);
static_assert((kDupSrcTileElems * kInt32Bytes) % 32 == 0);
static_assert(
    (kPrefetchSimtMaxThreads & (kPrefetchSimtMaxThreads - 1)) == 0);
static_assert(kDstSimtContextBytes % 32 == 0);
static_assert((kRouteHistogramTileElems * kInt32Bytes) % 32 == 0);
static_assert(
    kRouteHistogramTileElems * kInt32Bytes < kPlanningUbSizeBytes);
static_assert(MegaMoeBalance::kMaxWorld * kTpeReduceRegRowBytes + 32 <= kPlanningUbSizeBytes);
static_assert(kTpeReduceRegRowBytes == 256);
static_assert(
    kTpeReduceRegRowBytes + kMaxPlanningRanks * 32 <=
    kPlanningUbSizeBytes);
static_assert(
    (kMaxPlanningCores + 1) * 32 + kCoreCursorThreadPrefixBytes +
            kCoreCursorCarryBytes <=
        kPlanningUbSizeBytes);
static_assert(kCoreCursorThreadPrefixBytes % 32 == 0);
static_assert(kCoreCursorCarryBytes % 32 == 0);
static_assert(kCursorWorkerScratchRowElems * kInt32Bytes == 32);
static_assert(kSourceDupInboxSlotElems * kInt32Bytes == 32);
static_assert(
    kMaxPlanningRanks * kSourceDupInboxSlotElems * kInt32Bytes + 32 <=
    kPlanningUbSizeBytes);

// Pointer fields are int32 element offsets from the single UB workspace base.
enum DstSimtContextIndex : int32_t {
    kDstSimtTopkOffset = 0,
    kDstSimtHistOffset,
    kDstSimtOrdinalOffset,
    kDstSimtAllocCumsumOffset,
    kDstSimtExpertOffsetsOffset,
    kDstSimtDstOffset,
    kDstSimtChunkSize = 9,
    kDstSimtHistStride,
    kDstSimtRankCount,
    kDstSimtExpertCount,
    kDstSimtMaxTokensPerRank,
};

struct DstUbLayout {
    int32_t context_offset;
    int32_t dst_tile_offset;
    int32_t lookup_offset;
    int32_t gm_simt_topk_offset;
    int32_t lookup_table_elems;
    int32_t lookup_table_bytes;
    int32_t simt_topk_offset;
    int32_t simt_hist_offset;
    int32_t simt_hist_stride;
    int32_t simt_chunk_size;
    bool use_simt;
};

struct PlanningAscend950 : Catlass::Arch::Ascend950 {
    static constexpr uint32_t UB_SIZE = kPlanningUbSizeBytes;
};

using PlanningResource = Catlass::Arch::Resource<PlanningAscend950>;
struct MatrixTaskPartition {
    bool parallel;
    int quota_workers;
    int token_begin, token_workers;
};

struct PrefetchUbLayout {
    int32_t group_counts_offset;
    int32_t group_counts_bytes;
    int32_t selected_experts_offset;
    int32_t selected_experts_bytes;
    int32_t scratch_counts_offset;
    int32_t scratch_experts_offset;
    int32_t scratch_row_elems;
    int32_t scratch_row_bytes;
    int32_t total_bytes;
};

__simd_vf__ inline void ReduceTpeRowsReg(
    __ubuf__ int32_t* dst,
    __ubuf__ int32_t* src,
    uint32_t row_count,
    uint32_t column_count,
    uint32_t row_stride_elems) {
    AscendC::Reg::RegTensor<int32_t> accumulator;
    AscendC::Reg::RegTensor<int32_t> row_value;
    AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<int32_t>(column_count);

    AscendC::Reg::LoadAlign(accumulator, src);
    for (uint32_t row = 1; row < row_count; ++row) {
        AscendC::Reg::LoadAlign(row_value, src + row * row_stride_elems);
        AscendC::Reg::Add(accumulator, accumulator, row_value, mask);
    }
    AscendC::Reg::StoreAlign(dst, accumulator, mask);
}

__simd_vf__ inline void ReduceTpeOwnerRowsReg(
    __ubuf__ int32_t* dst,
    __ubuf__ int32_t* total_dst,
    __ubuf__ int32_t* src,
    uint32_t row_count,
    uint32_t column_count,
    uint32_t row_stride_elems) {
    AscendC::Reg::RegTensor<int32_t> accumulator;
    AscendC::Reg::RegTensor<int32_t> row_value;
    AscendC::Reg::RegTensor<int32_t> total_value;
    AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<int32_t>(column_count);

    AscendC::Reg::LoadAlign(accumulator, src);
    for (uint32_t row = 1; row < row_count; ++row) {
        AscendC::Reg::LoadAlign(row_value, src + row * row_stride_elems);
        AscendC::Reg::Add(accumulator, accumulator, row_value, mask);
    }
    AscendC::Reg::StoreAlign(dst, accumulator, mask);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(
        total_value, accumulator, mask);
    uint32_t total_count = 1;
    AscendC::Reg::MaskReg total_mask = AscendC::Reg::UpdateMask<int32_t>(total_count);
    AscendC::Reg::StoreAlign(total_dst, total_value, total_mask);
}

__simt_vf__ __launch_bounds__(kSourceDupSimtMaxThreads) inline void BuildRouteHistogramSimt(
    __ubuf__ int32_t* routes,
    __ubuf__ int32_t* expert_counts,
    int32_t route_count) {
    for (int32_t route = static_cast<int32_t>(threadIdx.x);
         route < route_count;
         route += kSourceDupSimtMaxThreads) {
        const int32_t expert = routes[route];
        asc_atomic_add(expert_counts + expert, 1);
    }
}


// Fused route/weight admission + histogram across all expert counts:
// Mode 0: <=64 experts (1x uint64 bitmap), Mode 1: <=256 experts (4x uint64 bitmap),
// Mode 2: >256 experts (per-row seen[32] scan for topk <= 32).
template <int Mode>
__simt_vf__ __launch_bounds__(64) inline void BuildCheckedHistogramSimt(
    __ubuf__ int32_t* ids, __ubuf__ int32_t* hist, __ubuf__ int32_t* errors,
    __gm__ uint8_t* weights, int rows, int topk, int experts, bool fp32)
{
    int mask = 0;
    for (int row = threadIdx.x; row < rows; row += 64) {
        uint64_t seen0 = 0, seen1 = 0, seen2 = 0, seen3 = 0;
        int32_t seen[Mode == 2 ? 32 : 1];
        for (int slot = 0; slot < topk; ++slot) {
            const int i = row * topk + slot;
            const auto expert = static_cast<uint32_t>(ids[i]);
            if (expert >= static_cast<uint32_t>(experts)) {
                mask |= 1;
            } else {
                if constexpr (Mode == 0) {
                    const uint64_t bit = uint64_t{1} << expert;
                    if (seen0 & bit) mask |= 2;
                    seen0 |= bit;
                } else if constexpr (Mode == 1) {
                    const uint64_t bit = uint64_t{1} << (expert & 63U);
                    const uint32_t word = expert >> 6U;
                    uint64_t& target = word == 0U ? seen0 : (word == 1U ? seen1 : (word == 2U ? seen2 : seen3));
                    if (target & bit) mask |= 2;
                    target |= bit;
                } else {
                    for (int prior = 0; prior < slot; ++prior)
                        if (seen[prior] == static_cast<int32_t>(expert)) mask |= 2;
                    seen[slot] = static_cast<int32_t>(expert);
                }
                asc_atomic_add(hist + expert, 1);
            }
            const uint32_t bits = fp32 ? reinterpret_cast<__gm__ uint32_t*>(weights)[i] >> 16 :
                                         reinterpret_cast<__gm__ uint16_t*>(weights)[i];
            if ((bits & 0x7f80U) == 0x7f80U) mask |= 4;
        }
    }
    if (mask & 1) asc_atomic_add(errors, 1);
    if (mask & 2) asc_atomic_add(errors + 1, 1);
    if (mask & 4) asc_atomic_add(errors + 2, 1);
}

__simt_vf__ __launch_bounds__(kSourceDupSimtMaxThreads) inline void BuildAllocCumsumSimt(
    __ubuf__ int32_t* alloc,
    __gm__ int32_t* alloc_cumsum,
    int32_t rank_count,
    int32_t experts_per_rank,
    int32_t alloc_row_elems,
    int32_t expert_base,
    int32_t thread_count) {
    const int32_t thread = static_cast<int32_t>(threadIdx.x);

    for (int32_t local_expert = thread;
         local_expert < experts_per_rank;
         local_expert += thread_count) {
        int32_t prefix = 0;
        for (int32_t dest = 0; dest < rank_count; ++dest) {
            const int32_t offset = dest * alloc_row_elems + local_expert;
            prefix += alloc[offset];
            alloc[offset] = prefix;
        }
    }
    asc_syncthreads();

    const int32_t total_elems = rank_count * experts_per_rank;
    for (int32_t index = thread; index < total_elems; index += thread_count) {
        const int32_t local_expert = index / rank_count;
        const int32_t dest = index - local_expert * rank_count;
        alloc_cumsum[(expert_base + local_expert) * rank_count + dest] =
            alloc[dest * alloc_row_elems + local_expert];
    }
}

// EP32, eight experts per owner. A lane handles one source of one
// expert. Use the rank of each remainder instead of serially finding
// and erasing the largest remainder once per leftover row. Ties still
// favor the lower source index. The last active destination takes all
// remaining rows without another division.
__simt_vf__ __launch_bounds__(256) inline void BuildEp32ProportionalBoundaries(
    __gm__ int32_t* sources, __gm__ int32_t* allocation, __gm__ int32_t* boundaries,
    __ubuf__ int32_t* scratch, int32_t first, int32_t rank)
{
    constexpr int ranks = 32;
    constexpr int home = 8;
    constexpr int stride = 6 * ranks;
    const int tid = static_cast<int>(threadIdx.x);
    const int e = tid / ranks;
    const int lane = tid % ranks;
    auto* counts = scratch + home * stride;
    // Each aligned GM transfer covers eight neighboring experts.
    const int index = (tid / home) * (ranks * home) + first + tid % home;
    auto* load = scratch + (tid % home) * stride + tid / home;
    load[0] = sources[index];
    load[ranks] = allocation[index];
    auto* state = scratch + e * stride;
    auto* dest = state + 2 * ranks;
    auto* floorRows = state + 3 * ranks;
    auto* residues = state + 4 * ranks;
    auto* localRows = state + 5 * ranks;
    localRows[lane] = 0;
    asc_syncthreads();

    int total = 0, prefix = 0, active = 0, ordinal = 0;
    int last_dest = 0;
    for (int i = 0; i < ranks; ++i) {
        const int src = state[i];
        const int present = state[ranks + i] > 0;
        if (present) last_dest = i;
        total += src;
        if (i < rank) prefix += src;
        if (i < lane) ordinal += present;
        active += present;
    }
    if (state[ranks + lane] > 0) dest[ordinal] = lane;
    if (lane == 0) counts[e] = active;
    asc_syncthreads();
    // Keep the loop trip count uniform across the entire invocation.
    int rounds = 0;
    for (int i = 0; i < home; ++i) {
        const int n = counts[i] - 1;
        rounds = n > rounds ? n : rounds;
    }
    int remaining = state[lane];
    for (int pass = 0; pass < rounds; ++pass) {
        const bool split = pass + 1 < active;
        int demand = 0, take = 0, residue = 0;
        if (split) {
            demand = state[ranks + dest[pass]];
            const int64_t product = static_cast<int64_t>(remaining) * demand;
            take = static_cast<int>(product / total);
            residue = static_cast<int>(product - static_cast<int64_t>(take) * total);
            floorRows[lane] = take;
            residues[lane] = residue;
        }
        asc_syncthreads();
        if (split) {
            int extra = demand, higher = 0;
            for (int s = 0; s < ranks; ++s) {
                extra -= floorRows[s];
                const int other = residues[s];
                higher += other > residue || (other == residue && s < lane);
            }
            take += higher < extra;
            if (lane == rank) localRows[dest[pass]] = take;
            remaining -= take;
            total -= demand;
        }
        asc_syncthreads();
    }
    if (active > 1 && lane == rank) localRows[last_dest] = remaining;
    asc_syncthreads();
    // Keep the UB read sequence uniform. Only the prefix contribution varies by lane.
#pragma unroll
    for (int d = 0; d < ranks; ++d) {
        const int value = localRows[d];
        prefix += d <= lane ? value : 0;
    }
    // Unsplit experts retain the original allocation boundaries.
    if (active > 1) {
        boundaries[(first + e) * ranks + lane] = prefix;
    }
}

// Each destination takes its share from the outstanding source rows. Integer
// floors plus largest remainders preserve both margins, including sparse loads.
template<int MaxRanks>
__simt_vf__ __launch_bounds__(32) inline void BuildSourceQuotaBoundaries(
    __gm__ int32_t* sources, __gm__ int32_t* allocation, __gm__ int32_t* boundaries,
    int32_t experts, int32_t first, int32_t count, int32_t rank, int32_t ranks) {
    for (int local = static_cast<int>(threadIdx.x); local < count; local += 32) {
        const int e = first + local;
        int active = 0;
        for (int d = 0; d < ranks; ++d) active += allocation[d * experts + e] > 0;
        if (active <= 1) continue;
        int remaining[MaxRanks], total = 0, boundary = 0;
        for (int s = 0; s < ranks; ++s) {
            remaining[s] = sources[s * experts + e];
            total += remaining[s];
            if (s < rank) boundary += remaining[s];
        }
        for (int d = 0; d < ranks; ++d) {
            const int demand = allocation[d * experts + e];
            if (demand > 0 && demand == total) {
                boundary += remaining[rank];
            } else if (demand > 0) {
                int residues[MaxRanks], extra = demand;
                for (int s = 0; s < ranks; ++s) {
                    const int64_t product = static_cast<int64_t>(remaining[s]) * demand;
                    const int take = static_cast<int>(product / total);
                    residues[s] = static_cast<int>(product - static_cast<int64_t>(take) * total);
                    remaining[s] -= take;
                    extra -= take;
                    if (s == rank) boundary += take;
                }
                while (extra > 0) {
                    int best = 0;
                    for (int s = 1; s < ranks; ++s)
                        if (residues[s] > residues[best]) best = s;
                    --remaining[best];
                    if (best == rank) ++boundary;
                    residues[best] = -1;
                    --extra;
                }
            }
            total -= demand;
            boundaries[e * ranks + d] = boundary;
        }
    }
}

// Locality-aware source quota: retain local routes q[r, e, r] = min(src[r, e], dst[e, r])
// first, then apportion remaining cross-rank demand proportionally across remaining supply.
template<int MaxRanks>
__simt_vf__ __launch_bounds__(32) inline void BuildLocalitySourceQuotaBoundaries(
    __gm__ int32_t* sources, __gm__ int32_t* allocation, __gm__ int32_t* boundaries,
    int32_t experts, int32_t first, int32_t count, int32_t rank, int32_t ranks) {
    for (int local = static_cast<int>(threadIdx.x); local < count; local += 32) {
        const int e = first + local;
        int active = 0;
        for (int d = 0; d < ranks; ++d) active += allocation[d * experts + e] > 0;
        if (active <= 1) continue;
        int remSrc[MaxRanks], remDst[MaxRanks], localKeep[MaxRanks];
        int total = 0, boundary = 0;
        for (int s = 0; s < ranks; ++s) {
            const int srcVal = sources[s * experts + e];
            const int dstVal = allocation[s * experts + e];
            const int keep = srcVal < dstVal ? srcVal : dstVal;
            localKeep[s] = keep;
            remSrc[s] = srcVal - keep;
            remDst[s] = dstVal - keep;
            total += remSrc[s];
            if (s < rank) boundary += srcVal;
        }
        for (int d = 0; d < ranks; ++d) {
            if (d == rank) boundary += localKeep[rank];
            const int demand = remDst[d];
            if (demand > 0 && demand == total) {
                boundary += remSrc[rank];
            } else if (demand > 0) {
                int residues[MaxRanks], extra = demand;
                for (int s = 0; s < ranks; ++s) {
                    const int64_t product = static_cast<int64_t>(remSrc[s]) * demand;
                    const int take = static_cast<int>(product / total);
                    residues[s] = static_cast<int>(product - static_cast<int64_t>(take) * total);
                    remSrc[s] -= take;
                    extra -= take;
                    if (s == rank) boundary += take;
                }
                while (extra > 0) {
                    int best = 0;
                    for (int s = 1; s < ranks; ++s)
                        if (residues[s] > residues[best]) best = s;
                    --remSrc[best];
                    if (best == rank) ++boundary;
                    residues[best] = -1;
                    --extra;
                }
            }
            total -= demand;
            boundaries[e * ranks + d] = boundary;
        }
    }
}

// Four eight-thread groups process four experts. Each source rank computes
// its own exact quotient/remainder; lane zero applies stable remainder ties.
// All 32 threads visit every barrier, including inactive tail expert groups.
__simt_vf__ __launch_bounds__(32) inline void BuildSourceQuotaBoundariesCooperative(
    __ubuf__ int32_t* sources, __ubuf__ int32_t* allocation, __ubuf__ int32_t* scratch,
    __gm__ int32_t* boundaries, int32_t first, int32_t count, int32_t rank) {
    const int thread = static_cast<int>(threadIdx.x);
    const int e = thread / 8, source = thread % 8;
    auto* state = scratch + e * 32;
    if (e < count) {
        state[source] = sources[source * 8 + e];
        if (source == 0) {
            int total = 0, boundary = 0, active = 0;
            for (int s = 0; s < 8; ++s) {
                const int value = sources[s * 8 + e];
                total += value;
                if (s < rank) boundary += value;
                active += allocation[s * 8 + e] > 0;
            }
            state[24] = total;
            state[25] = boundary;
            state[26] = active;
        }
    }
    asc_syncthreads();
    for (int d = 0; d < 8; ++d) {
        if (e < count && state[26] > 1) {
            const int demand = allocation[d * 8 + e], total = state[24];
            if (demand > 0 && demand != total) {
                const int64_t product = static_cast<int64_t>(state[source]) * demand;
                const int take = static_cast<int>(product / total);
                state[8 + source] = take;
                state[16 + source] = static_cast<int>(product - static_cast<int64_t>(take) * total);
            }
        }
        asc_syncthreads();
        if (e < count && state[26] > 1 && source == 0) {
            const int demand = allocation[d * 8 + e];
            if (demand > 0 && demand == state[24]) {
                state[25] += state[rank];
            } else if (demand > 0) {
                int extra = demand;
                for (int s = 0; s < 8; ++s) extra -= state[8 + s];
                while (extra > 0) {
                    int best = 0;
                    for (int s = 1; s < 8; ++s)
                        if (state[16 + s] > state[16 + best]) best = s;
                    ++state[8 + best];
                    state[16 + best] = -1;
                    --extra;
                }
                state[25] += state[8 + rank];
                for (int s = 0; s < 8; ++s) state[s] -= state[8 + s];
            }
            state[24] -= demand;
            boundaries[(first + e) * 8 + d] = state[25];
        }
        asc_syncthreads();
    }
}

__simt_vf__ __launch_bounds__(kPrefetchSimtMaxThreads) inline void SelectPrefetchExpertsSimt(
    __ubuf__ int32_t* group_counts,
    __ubuf__ int32_t* selected_experts,
    __ubuf__ int32_t* candidate_counts,
    __ubuf__ int32_t* candidate_experts,
    int32_t expert_count,
    int32_t prefetch_count,
    int32_t local_expert_begin,
    int32_t local_expert_end,
    int32_t thread_count) {
    const int32_t thread = static_cast<int32_t>(threadIdx.x);

    for (int32_t slot = thread; slot < prefetch_count; slot += thread_count) {
        selected_experts[slot] = -1;
        group_counts[expert_count + slot] = 0;
    }
    asc_syncthreads();

    for (int32_t slot = 0; slot < prefetch_count; ++slot) {
        int32_t best_count = 0;
        int32_t best_expert = -1;
        for (int32_t expert = thread;
             expert < expert_count;
             expert += thread_count) {
            if (expert >= local_expert_begin && expert < local_expert_end) {
                continue;
            }
            const int32_t count = group_counts[expert];
            if (count > best_count ||
                (count == best_count && count > 0 && expert > best_expert)) {
                best_count = count;
                best_expert = expert;
            }
        }
        candidate_counts[thread] = best_count;
        candidate_experts[thread] = best_expert;
        asc_syncthreads();

        for (int32_t stride = thread_count >> 1; stride > 0; stride >>= 1) {
            if (thread < stride) {
                const int32_t other_count = candidate_counts[thread + stride];
                const int32_t other_expert = candidate_experts[thread + stride];
                const int32_t current_count = candidate_counts[thread];
                const int32_t current_expert = candidate_experts[thread];
                if (other_count > current_count ||
                    (other_count == current_count && other_count > 0 &&
                     other_expert > current_expert)) {
                    candidate_counts[thread] = other_count;
                    candidate_experts[thread] = other_expert;
                }
            }
            asc_syncthreads();
        }

        if (thread == 0) {
            const int32_t selected_count = candidate_counts[0];
            const int32_t selected_expert = candidate_experts[0];
            if (selected_count > 0 && selected_expert >= 0) {
                selected_experts[slot] = selected_expert;
                group_counts[expert_count + slot] = selected_count;
                group_counts[selected_expert] = 0;
            }
        }
        asc_syncthreads();
        if (selected_experts[slot] < 0) {
            break;
        }
    }
}

// Small-E specialization: each candidate independently computes its exact
// order. Read all original counts before any selected entry is cleared.
__simt_vf__ __launch_bounds__(64) inline void SelectPrefetchExpertsSmallSimt(
    __ubuf__ int32_t* counts, __ubuf__ int32_t* selected,
    int experts, int copies, int local_begin, int local_end)
{
    const int e = static_cast<int>(threadIdx.x);
    if (e < copies) {
        selected[e] = -1;
        counts[experts + e] = 0;
    }
    int order = copies;
    int value = 0;
    if (e < experts && (e < local_begin || e >= local_end)) {
        value = counts[e];
        if (value > 0) {
            order = 0;
            for (int other = 0; other < experts; ++other) {
                if (other >= local_begin && other < local_end) continue;
                const int v = counts[other];
                if (v > value || (v == value && other > e)) ++order;
            }
        }
    }
    asc_syncthreads();
    if (order < copies) {
        selected[order] = e;
        counts[experts + order] = value;
        counts[e] = 0;
    }
    asc_syncthreads();
}

// Build independent expert slots in SIMT; counts still contains every
// unselected expert's original allocation after prefetch selection.
__simt_vf__ __launch_bounds__(kPrefetchSimtMaxThreads) inline void BuildReplicaMapSimt(
    __ubuf__ int32_t* counts, __ubuf__ int32_t* selected, __ubuf__ int32_t* flags,
    __gm__ int32_t* mapping, __gm__ int32_t* offsets,
    int experts, int stride, int copies, int dest, int threads)
{
    const int thread = static_cast<int>(threadIdx.x);
    if (thread < 2) flags[thread] = 0;
    asc_syncthreads();
    for (int j = thread; j < copies; j += threads) {
        const int copy = selected[j];
        mapping[dest * (2 * copies) + j] = dest * copies + j;
        mapping[dest * (2 * copies) + copies + j] = copy;
        if (copy >= 0) asc_atomic_add(flags, 1);
    }
    for (int e = thread; e < experts; e += threads) {
        int slot = e / copies == dest ? e % copies : -1;
        for (int j = 0; j < copies; ++j)
            if (selected[j] == e) slot = copies + j;
        if (slot < 0 && counts[e] > 0) asc_atomic_add(flags + 1, 1);
        offsets[dest * stride + e] = slot < 0 ? -1 : dest * (2 * copies) + slot;
    }
}

// Only the difference between a core cursor and core 0 is consumed.
// The common expert-major base cancels, so compute that difference directly.
__simt_vf__ __launch_bounds__(kCoreCursorSimtMaxThreads) inline void BuildCoreExpertRelativeCursorsSimt(
    __ubuf__ int32_t* counts, int cores, int experts, int stride, int threads)
{
    for (int e = static_cast<int>(threadIdx.x); e < experts; e += threads) {
        int prefix = 0;
        for (int core = 0; core < cores; ++core) {
            const int offset = core * stride + e;
            const int count = counts[offset];
            counts[offset] = prefix;
            prefix += count;
        }
    }
}

__simt_vf__ __launch_bounds__(kDstSimtMaxThreads) inline void BuildDstTileSimt(
    __ubuf__ int32_t* workspace,
    int32_t context_offset,
    int32_t tile_base,
    int32_t tile_len) {
    (void)tile_base;
    const int32_t thread = static_cast<int32_t>(threadIdx.x);
    __ubuf__ int32_t* context = workspace + context_offset;
    __ubuf__ int32_t* topk_tile = workspace + context[kDstSimtTopkOffset];
    __ubuf__ int32_t* chunk_prefix = workspace + context[kDstSimtHistOffset];
    __ubuf__ int32_t* ordinal_base = workspace + context[kDstSimtOrdinalOffset];
    __ubuf__ int32_t* alloc_cumsum = workspace + context[kDstSimtAllocCumsumOffset];
    __ubuf__ int32_t* expert_offsets = workspace + context[kDstSimtExpertOffsetsOffset];
    __ubuf__ int32_t* dst_tile = workspace + context[kDstSimtDstOffset];
    const int32_t chunk_size = context[kDstSimtChunkSize];
    const int32_t hist_stride = context[kDstSimtHistStride];
    const int32_t rank_count = context[kDstSimtRankCount];
    const int32_t expert_count = context[kDstSimtExpertCount];
    const int32_t max_tokens_per_rank = context[kDstSimtMaxTokensPerRank];
    const int32_t chunk_count = (tile_len + chunk_size - 1) / chunk_size;

    if (thread < chunk_count) {
        const int32_t route_begin = thread * chunk_size;
        const int32_t route_end =
            route_begin + chunk_size < tile_len ? route_begin + chunk_size : tile_len;
        __ubuf__ int32_t* hist_row = chunk_prefix + thread * hist_stride;
        for (int32_t route = route_begin; route < route_end; ++route) {
            const int32_t expert = topk_tile[route];
            // Reuse the output tile for the stable ordinal inside this chunk.
            const int32_t rank_in_chunk = hist_row[expert];
            hist_row[expert] = rank_in_chunk + 1;
            dst_tile[route] = rank_in_chunk;
        }
    }
    asc_syncthreads();

    for (int32_t expert = thread; expert < expert_count;
         expert += kDstSimtMaxThreads) {
        int32_t prefix = 0;
        for (int32_t chunk = 0; chunk < chunk_count; ++chunk) {
            const int32_t offset = chunk * hist_stride + expert;
            prefix += chunk_prefix[offset];
            chunk_prefix[offset] = prefix;
        }
    }
    asc_syncthreads();

    if (thread < tile_len) {
        const int32_t route = thread;
        const int32_t expert = topk_tile[route];
        const int32_t chunk = route / chunk_size;
        const int32_t rank_in_chunk = dst_tile[route];

        const int32_t prior_chunk_count =
            chunk == 0 ? 0 : chunk_prefix[(chunk - 1) * hist_stride + expert];
        const int32_t global_ordinal =
            ordinal_base[expert] + prior_chunk_count + rank_in_chunk;

        int32_t dst_rank = rank_count - 1;
        int32_t previous_boundary = 0;
        for (int32_t dst = 0; dst < rank_count; ++dst) {
            const int32_t current_boundary = alloc_cumsum[expert * rank_count + dst];
            if (global_ordinal < current_boundary) {
                dst_rank = dst;
                break;
            }
            previous_boundary = current_boundary;
        }
        const int32_t dst_base = expert_offsets[dst_rank * expert_count + expert];
        dst_tile[route] = dst_base;
    }
    asc_syncthreads();
}

__simt_vf__ __launch_bounds__(kDstSimtMaxThreads) inline void BuildDstTileFromGmSimt(
    __ubuf__ int32_t* topk_tile,
    __ubuf__ int32_t* expert_ordinal,
    __ubuf__ int32_t* dst_tile,
    __gm__ int32_t* alloc_cumsum,
    __gm__ int32_t* expert_offsets,
    int32_t tile_len,
    int32_t rank_count,
    int32_t expert_count,
    int32_t max_tokens_per_rank) {
    const int32_t thread = static_cast<int32_t>(threadIdx.x);

    // A single thread assigns stable ordinals in input-route order. The
    // expensive rank lookup below remains parallel across the whole tile.
    if (thread == 0) {
        for (int32_t route = 0; route < tile_len; ++route) {
            const int32_t expert = topk_tile[route];
            const int32_t ordinal = expert_ordinal[expert];
            expert_ordinal[expert] = ordinal + 1;
            dst_tile[route] = ordinal;
        }
    }
    asc_syncthreads();

    for (int32_t route = thread; route < tile_len;
         route += kDstSimtMaxThreads) {
        const int32_t expert = topk_tile[route];
        const int32_t global_ordinal = dst_tile[route];
        const int32_t cumsum_base = expert * rank_count;

        int32_t low = 0;
        int32_t high = rank_count;
        while (low < high) {
            const int32_t mid = low + (high - low) / 2;
            if (global_ordinal < alloc_cumsum[cumsum_base + mid]) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }

        const int32_t dst_rank = low < rank_count ? low : rank_count - 1;
        const int32_t previous_boundary = dst_rank == 0
            ? 0
            : alloc_cumsum[cumsum_base + dst_rank - 1];
        const int32_t dst_base =
            expert_offsets[dst_rank * expert_count + expert];
        dst_tile[route] = dst_base;
    }
    asc_syncthreads();
}

__aicore__ inline int32_t IntMin(int32_t a, int32_t b) {
    return a < b ? a : b;
}

__aicore__ inline int32_t AlignUpBytes(int32_t value, int32_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__aicore__ inline int32_t AlignUpInt32(int32_t value) {
    return ((value + 7) / 8) * 8;
}

// All outputs are disjoint rows/columns of the admitted R*E matrices.
// Restrict the fused schedule to EP8 with spare AIVs and aligned expert rows.
__aicore__ inline void InitMatrixTaskPartition(int ranks, int experts, int workers, MatrixTaskPartition& plan)
{
    plan.parallel = ranks == 8 && experts >= 8 && experts % 8 == 0 && workers >= ranks + 2;
    plan.token_workers = plan.parallel ? IntMin(8, IntMin(experts / 8, (workers-ranks)/2)) : 0;
    plan.quota_workers = plan.parallel ? workers-ranks-plan.token_workers : 0;
    plan.token_begin = ranks + plan.quota_workers;
}

__aicore__ inline void PartitionExpertBlocks(int experts, int workers, int lane, int& begin, int& end)
{
    const int blocks = (experts+7)/8;
    const int per_worker = blocks/workers, tail = blocks%workers;
    const int first = lane*per_worker + IntMin(lane,tail);
    const int count = per_worker + (lane<tail ? 1 : 0);
    begin = IntMin(experts,first*8);
    end = IntMin(experts,(first+count)*8);
}

__aicore__ inline void InitDstUbLayout(
    int32_t rank_count,
    int32_t expert_count,
    int32_t expert_row_bytes,
    DstUbLayout& layout) {
    layout.context_offset = expert_row_bytes;
    const int32_t dst_tile_bytes =
        AlignUpBytes(kFillTileElems * kInt32Bytes, 32);
    layout.dst_tile_offset =
        layout.context_offset + kDstSimtContextBytes;
    layout.lookup_offset = layout.dst_tile_offset + dst_tile_bytes;
    layout.gm_simt_topk_offset = layout.lookup_offset;

    const int64_t lookup_table_elems =
        static_cast<int64_t>(rank_count) * expert_count;
    const int64_t lookup_table_data_bytes =
        lookup_table_elems * kInt32Bytes;
    const int64_t lookup_table_bytes =
        ((lookup_table_data_bytes + 31) / 32) * 32;
    const int64_t lookup_end_offset =
        static_cast<int64_t>(layout.lookup_offset) +
        lookup_table_bytes * 2;
    const bool lookup_fits = lookup_end_offset <= kPlanningUbSizeBytes;
    layout.lookup_table_elems = lookup_fits
        ? static_cast<int32_t>(lookup_table_elems)
        : 0;
    layout.lookup_table_bytes = lookup_fits
        ? static_cast<int32_t>(lookup_table_bytes)
        : 0;

    const int32_t simt_topk_bytes =
        AlignUpBytes(kFillTileElems * kInt32Bytes, 32);
    layout.simt_topk_offset = lookup_fits
        ? AlignUpBytes(static_cast<int32_t>(lookup_end_offset), 32)
        : 0;
    layout.simt_hist_offset = lookup_fits
        ? layout.simt_topk_offset + simt_topk_bytes
        : 0;
    layout.simt_hist_stride = AlignUpInt32(expert_count);
    layout.simt_chunk_size = kDstSimtMinChunkElems;
    if (lookup_fits) {
        int64_t simt_end_offset = 0;
        while (true) {
            const int32_t chunk_count =
                (kFillTileElems + layout.simt_chunk_size - 1) /
                layout.simt_chunk_size;
            simt_end_offset =
                static_cast<int64_t>(layout.simt_hist_offset) +
                static_cast<int64_t>(chunk_count) *
                    layout.simt_hist_stride * kInt32Bytes;
            if (simt_end_offset <= kPlanningUbSizeBytes ||
                layout.simt_chunk_size >= kDstSimtMaxChunkElems) {
                break;
            }
            layout.simt_chunk_size *= 2;
        }
        layout.use_simt = simt_end_offset <= kPlanningUbSizeBytes;
    } else {
        layout.use_simt = false;
    }
}

__aicore__ inline int32_t SelectPrefetchSimtThreadCount(int32_t expert_count) {
    int32_t required_threads =
        (expert_count + kPrefetchSimtItemsPerThread - 1) /
        kPrefetchSimtItemsPerThread;
    int32_t thread_count = 32;
    while (thread_count < required_threads &&
           thread_count < kPrefetchSimtMaxThreads) {
        thread_count <<= 1;
    }
    return thread_count;
}

__aicore__ inline void InitPrefetchUbLayout(
    int32_t expert_count,
    int32_t prefetch_count,
    PrefetchUbLayout& layout) {
    layout.group_counts_offset = 0;
    layout.group_counts_bytes =
        AlignUpBytes((expert_count + prefetch_count) * kInt32Bytes, 32);
    layout.selected_experts_offset = layout.group_counts_bytes;
    layout.selected_experts_bytes =
        AlignUpBytes(prefetch_count * kInt32Bytes, 32);
    layout.scratch_counts_offset =
        layout.selected_experts_offset + layout.selected_experts_bytes;
    const int32_t scratch_elems =
        prefetch_count > kPrefetchSimtMaxThreads
            ? prefetch_count
            : kPrefetchSimtMaxThreads;
    layout.scratch_row_elems = AlignUpInt32(scratch_elems);
    layout.scratch_row_bytes = layout.scratch_row_elems * kInt32Bytes;
    layout.scratch_experts_offset =
        layout.scratch_counts_offset + layout.scratch_row_bytes;
    layout.total_bytes =
        layout.scratch_experts_offset + layout.scratch_row_bytes;
}

__aicore__ inline void CleanInvalidDataCache() {
    AscendC::GlobalTensor<uint8_t> global;
    __asm__ __volatile__("");
    AscendC::DataCacheCleanAndInvalid<
        uint8_t,
        AscendC::CacheLine::ENTIRE_DATA_CACHE,
        AscendC::DcciDst::CACHELINE_OUT>(global);
    __asm__ __volatile__("");
}

// Complete the cache operation before other cores can consume the GM rows
// through MTE2. Writers fence after VF completion and before the join.
__aicore__ inline void CleanAndFencePlannerCache() {
    CleanInvalidDataCache();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
}

__aicore__ inline void StoreContiguousGmThroughUb(
    AscendC::GlobalTensor<int32_t>& gm,
    AscendC::LocalTensor<int32_t>& ub,
    int32_t gm_offset,
    int32_t elem_count) {
    // Submission only: the caller owns producer and UB-reuse synchronization.
    if (elem_count <= 0) {
        return;
    }

    AscendC::DataCopyExtParams copy_params(
        1, static_cast<uint32_t>(elem_count * sizeof(int32_t)), 0, 0, 0);
    AscendC::DataCopyPad(gm[gm_offset], ub, copy_params);
}

// Partition by 32-byte data blocks so concurrent cores never update different
// parts of the same GM block. Only the final owner may issue a short tail.
__aicore__ inline void FillContiguousGm(
    AscendC::GlobalTensor<int32_t>& gm,
    AscendC::LocalTensor<int32_t>& fill_ub,
    int32_t gm_offset,
    int32_t elem_count,
    int32_t value,
    int32_t core_idx,
    int32_t core_num) {
    (void)fill_ub;
    if (elem_count <= 0) {
        return;
    }

    constexpr int32_t kElemsPerDataBlock = 32 / kInt32Bytes;
    const int32_t block_count =
        (elem_count + kElemsPerDataBlock - 1) / kElemsPerDataBlock;
    const int32_t blocks_per_core = block_count / core_num;
    const int32_t tail_cores = block_count - blocks_per_core * core_num;
    const int32_t block_begin =
        core_idx * blocks_per_core + IntMin(core_idx, tail_cores);
    const int32_t assigned_blocks =
        blocks_per_core + (core_idx < tail_cores ? 1 : 0);
    if (assigned_blocks <= 0) {
        return;
    }
    const int32_t begin = block_begin * kElemsPerDataBlock;
    const int32_t end = IntMin(
        elem_count,
        (block_begin + assigned_blocks) * kElemsPerDataBlock);

    for (int32_t base = begin; base < end; base += kFillTileElems) {
        int32_t len = IntMin(kFillTileElems, end - base);
        AscendC::Duplicate(fill_ub, value, len);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        StoreContiguousGmThroughUb(gm, fill_ub, gm_offset + base, len);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}


template <bool UseBitset, bool CheckWeights = true>
__simt_vf__ __launch_bounds__(64) inline void CheckRoutesSimt(__gm__ int32_t* ids, __gm__ uint8_t* weights,
    __ubuf__ int32_t* errors, int rows, int topk, int experts, bool fp32, int core, int cores)
{
    int mask = 0;
    for (int row = core * 64 + threadIdx.x; row < rows; row += cores * 64) {
        int seen[UseBitset ? 1 : 32];
        uint32_t seen_lo = 0, seen_hi = 0;
        for (int slot = 0; slot < topk; ++slot) {
            const int i = row * topk + slot, id = ids[i];
            if (static_cast<uint32_t>(id) >= static_cast<uint32_t>(experts)) {
                mask |= 1;
            } else {
                if constexpr (UseBitset) {
                    if (id < 32) {
                        const uint32_t bit = uint32_t(1) << id;
                        if (seen_lo & bit) mask |= 2;
                        seen_lo |= bit;
                    } else {
                        const uint32_t bit = uint32_t(1) << (id - 32);
                        if (seen_hi & bit) mask |= 2;
                        seen_hi |= bit;
                    }
                } else {
                    for (int prior = 0; prior < slot; ++prior)
                        if (seen[prior] == id) mask |= 2;
                }
            }
            if constexpr (!UseBitset) seen[slot] = id;
            if constexpr (CheckWeights) {
                const uint32_t bits = fp32 ? reinterpret_cast<__gm__ uint32_t*>(weights)[i] >> 16 :
                                             reinterpret_cast<__gm__ uint16_t*>(weights)[i];
                if ((bits & 0x7f80U) == 0x7f80U) mask |= 4;
            }
        }
    }
    if (mask & 1) asc_atomic_add(errors, 1);
    if (mask & 2) asc_atomic_add(errors + 1, 1);
    if (mask & 4) asc_atomic_add(errors + 2, 1);
}

__simt_vf__ __launch_bounds__(64) inline void CheckWeightsSimt(__gm__ uint8_t* weights,
    __ubuf__ int32_t* errors, int elements, bool fp32, int core, int cores)
{
    bool invalid = false;
    for (int i = core * 64 + threadIdx.x; i < elements; i += cores * 64) {
        const uint32_t bits = fp32 ? reinterpret_cast<__gm__ uint32_t*>(weights)[i] >> 16 :
                                     reinterpret_cast<__gm__ uint16_t*>(weights)[i];
        invalid |= (bits & 0x7f80U) == 0x7f80U;
    }
    if (invalid) asc_atomic_add(errors + 2, 1);
}

template <typename Trace = MegaMoeBalance::NoBarrierTrace>
__aicore__ inline int32_t RankAdmission(GM_ADDR peerContext, uint64_t offset, int rank, int world, int home,
                                        uint64_t signature, GM_ADDR routeFlags, int32_t localError, Trace trace = {},
                                        GM_ADDR const* suppliedRegions = nullptr)
{
    using namespace MegaMoeBalance;
    const RankWindow window(world, home);
    auto* ctx = reinterpret_cast<__gm__ Mc2Aclnn::Bf16MoeContext*>(peerContext);
    GM_ADDR regionStorage[kMaxWorld];
    GM_ADDR const* regions = suppliedRegions;
    if (!regions) {
        for (int peer = 0; peer < world; ++peer)
            regionStorage[peer] = reinterpret_cast<GM_ADDR>(ctx->epHcclBuffer[peer]) + offset;
        regions = regionStorage;
    }
    const int lane = get_block_idx() * get_subblockdim() + get_subblockid();
    const int workers = get_block_num() * get_subblockdim();
    if (lane == 0) {
        auto* row = reinterpret_cast<__gm__ uint32_t*>(regions[rank] + window.admission);
        WriteGmByPassDCache(row, static_cast<uint32_t>(signature));
        WriteGmByPassDCache(row + 1, static_cast<uint32_t>(signature >> 32));
        const int flags = routeFlags ? ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(routeFlags)) : 0;
        WriteGmByPassDCache(row + 2, static_cast<uint32_t>(localError ? 8 : flags));
    }
    trace(0);
    CrossRankBarrier(regions, window.counters, rank, world, lane, workers,
        [&](int i) __aicore__ { trace(1 + i); });
    int failure = 0;
    const int readers = IntMin(world, workers);
    if (lane < readers) {
        auto* root = reinterpret_cast<__gm__ uint32_t*>(regions[0] + window.admission);
        const uint64_t root_signature = ReadGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(root));
        for (int peer = lane; peer < world; peer += workers) {
            auto* row = reinterpret_cast<__gm__ uint32_t*>(regions[peer] + window.admission);
            int code = ReadGmByPassDCache(row + 2);
            if (code == 0) {
                if (ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(row)) != root_signature) code = 9;
            }
            if (code != 0 && failure == 0) failure = -(16 + peer * 16 + code);
        }
        auto* partial = reinterpret_cast<__gm__ int32_t*>(regions[rank] + window.counters) +
                        lane * kReadyLineInts + 1;
        WriteGmByPassDCache(partial, failure);
    }
    trace(5);
    CrossRankBarrier(regions, window.counters, rank, world, lane, workers,
        [&](int i) __aicore__ {
            trace(6 + i);
            if (i == 0 && lane == 0) {
                int merged = 0;
                for (int reader = 0; reader < readers; ++reader) {
                    auto* partial = reinterpret_cast<__gm__ int32_t*>(regions[rank] + window.counters) +
                                    reader * kReadyLineInts + 1;
                    const int code = ReadGmByPassDCache(partial);
                    if (code != 0 && (merged == 0 || code > merged)) merged = code;
                }
                WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(regions[rank] + window.counters) + 2, merged);
            }
        });
    failure = ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(regions[rank] + window.counters) + 2);
    return failure;
}

} // namespace
#endif

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void mega_moe_rank_control(
    GM_ADDR peers, GM_ADDR result, int rank, int world, int home, uint64_t offset, uint64_t signature, int error)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    const auto failure = RankAdmission(peers, offset, rank, world, home, signature, nullptr, error);
    if (get_block_idx() == 0 && get_subblockid() == 0)
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(result), failure);
#endif
}

extern "C" __attribute__((visibility("default"))) void moonep_control_do(uint32_t blocks, void* stream,
    uint8_t* peers, uint8_t* result, int rank, int world, int home, uint64_t offset, uint64_t signature, int error)
{
    mega_moe_rank_control<<<blocks, 216 * 1024, stream>>>(peers, result, rank, world, home, offset, signature, error);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void mega_moe_moonep_rank(
    GM_ADDR topk_idx, GM_ADDR peer_context, GM_ADDR dst, GM_ADDR physical_map, GM_ADDR work,
    int32_t rank, int32_t world, int32_t N, int32_t epn, int32_t capacity, uint64_t symmetric_offset, bool capture, bool proportional,
    bool fixed_owner, int32_t row_ns, int32_t owner_replica_ns, int32_t worker_replica_ns,
    int32_t active_ns, int32_t uncertainty_ns, int32_t homeBudget, int32_t planner_mode, bool locality_quota, int32_t hidden, int32_t ffn,
    int32_t topk, bool fp32_dw, bool has_shared, bool use_rank_prefix, bool admit, uint64_t signature,
    GM_ADDR probabilities, bool fp32, bool integrated_admission, bool trap_on_failure) {
#if defined(__NPU_DEVICE__)
#ifdef DEEPEP_MEGAMOE_TIMER
    uint64_t cycles[MegaMoeBalance::kRankMarkCount];
    auto stamp = [&](int mark) __aicore__ {
        if (capture) {
            asm volatile("" ::: "memory");
            cycles[mark] = AscendC::GetSystemCycle();
            asm volatile("" ::: "memory");
        }
    };
#define RANK_STAMP(name) stamp(MegaMoeBalance::name)
#define RANK_BARRIER(first) MegaMoeBalance::CrossRankBarrier(regions, window.counters, rank, R, core_idx, core_num, \
        [&](int i) __aicore__ { stamp(MegaMoeBalance::first + i); })
#else
#define RANK_STAMP(name) ((void)0)
#define RANK_BARRIER(first) MegaMoeBalance::CrossRankBarrier(regions, window.counters, rank, R, core_idx, core_num)
#endif
    RANK_STAMP(ENTRY);
    InitSocState();
    const int32_t R = world;
    const int32_t B = epn, logicalExperts = R * B;
    const int32_t E = MegaMoeBalance::RankExpertStride(R, B);
    const MegaMoeBalance::RankWindow window(R, B);
    const int32_t NvS = N;
    const int32_t core_idx = get_block_idx() * get_subblockdim() + get_subblockid();
    const int32_t core_num = get_block_num() * get_subblockdim();
    auto* ctx = reinterpret_cast<__gm__ Mc2Aclnn::Bf16MoeContext*>(peer_context);
    GM_ADDR regions[MegaMoeBalance::kMaxWorld];
    for (int d = 0; d < R; ++d)
        regions[d] = reinterpret_cast<GM_ADDR>(ctx->epHcclBuffer[d]) + symmetric_offset;
    const int32_t tpe_off = window.counts / sizeof(int32_t);
    // ReduceTpeOwnerRowsReg consumes one vector of int32 lanes. EP2/E256
    // must run two independent tiles and accumulate both owner totals.
    const int32_t owner_reduce_tile_elems = IntMin(epn, kTpeReduceExpertsPerCore);
    const MegaMoeBalance::RankWorkspace ws(E, R);
    auto base = reinterpret_cast<__gm__ int32_t*>(work);
    RANK_STAMP(ENTRY_INIT);
    using ArchTag = PlanningAscend950;
    Catlass::Arch::Resource<ArchTag> resource;
    const bool combineAdmission = integrated_admission && admit &&
                                  (AlignUpBytes(E * kInt32Bytes, 32) + 32 +
                                       kRouteHistogramTileElems * kInt32Bytes <= kPlanningUbSizeBytes);
    auto* rankCounters = reinterpret_cast<__gm__ int32_t*>(regions[rank] + window.counters);
#ifdef DEEPEP_MEGAMOE_TIMER
    if (combineAdmission && capture) {
        for (int i = MegaMoeBalance::VALIDATE_LOCAL; i < MegaMoeBalance::ADMIT_DONE; ++i)
            cycles[i] = cycles[MegaMoeBalance::ENTRY_INIT];
    }
#endif
    if (admit && !combineAdmission) {
        auto flags = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        Duplicate(flags, int32_t(0), 8);
        PipeBarrier<PIPE_V>();
        const int weight_workers = core_num / 2;
        const int id_workers = core_num - weight_workers;
        if (weight_workers && core_idx >= id_workers) {
            asc_vf_call<CheckWeightsSimt>(dim3(64), probabilities,
                (__ubuf__ int32_t*)flags.GetPhyAddr(), N, fp32, core_idx - id_workers, weight_workers);
        } else if (weight_workers) {
            if (logicalExperts <= 64) {
                asc_vf_call<CheckRoutesSimt<true, false>>(dim3(64), reinterpret_cast<__gm__ int32_t*>(topk_idx), probabilities,
                    (__ubuf__ int32_t*)flags.GetPhyAddr(), N / topk, topk, logicalExperts, fp32, core_idx, id_workers);
            } else {
                asc_vf_call<CheckRoutesSimt<false, false>>(dim3(64), reinterpret_cast<__gm__ int32_t*>(topk_idx), probabilities,
                    (__ubuf__ int32_t*)flags.GetPhyAddr(), N / topk, topk, logicalExperts, fp32, core_idx, id_workers);
            }
        } else if (logicalExperts <= 64) {
            asc_vf_call<CheckRoutesSimt<true>>(dim3(64), reinterpret_cast<__gm__ int32_t*>(topk_idx), probabilities,
                (__ubuf__ int32_t*)flags.GetPhyAddr(), N / topk, topk, logicalExperts, fp32, core_idx, core_num);
        } else {
            asc_vf_call<CheckRoutesSimt<false>>(dim3(64), reinterpret_cast<__gm__ int32_t*>(topk_idx), probabilities,
                (__ubuf__ int32_t*)flags.GetPhyAddr(), N / topk, topk, logicalExperts, fp32, core_idx, core_num);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        int mask = int(flags.GetValue(0) != 0) | (int(flags.GetValue(1) != 0) << 1) |
                   (int(flags.GetValue(2) != 0) << 2);
        RANK_STAMP(VALIDATE_LOCAL);
        WriteGmByPassDCache(base + core_idx, mask);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if (core_idx == 0) {
            for (int i = 1; i < core_num; ++i) mask |= ReadGmByPassDCache(base + i);
            WriteGmByPassDCache(base, mask);
        }
        RANK_STAMP(VALIDATE_JOIN);
        const int failure = RankAdmission(peer_context, symmetric_offset, rank, R, epn, signature,
                                          reinterpret_cast<GM_ADDR>(base), 0,
            [&](int i) __aicore__ {
#ifdef DEEPEP_MEGAMOE_TIMER
                stamp(MegaMoeBalance::ADMIT_PUBLISH + i);
#endif
            }, regions);
        if (failure) {
            for (int d = core_idx; d < R; d += core_num)
                WriteGmByPassDCache(base + ws.status + (capture ? MegaMoeBalance::kRankTimerInts : 0) + d, failure);
            return;
        }
    }
    RANK_STAMP(ADMIT_DONE);
    auto alloc_cumsum = base + ws.boundaries;
    auto expert_offsets = base + ws.slots;
    auto core_expert_counts = base + ws.coreCounts;
    auto tpe_all = base + ws.sources;
    auto mapping = reinterpret_cast<__gm__ int32_t*>(physical_map);
    const int32_t route_core_num = IntMin(core_num, kMaxPlanningCores);
    const int32_t items_per_core = MegaMoeBalance::RankRouteSlice(N, route_core_num, combineAdmission ? topk : 1);
    const int32_t begin = IntMin(core_idx * items_per_core, N);
    const int32_t end = begin + IntMin(items_per_core, N - begin);
    AscendC::GlobalTensor<int32_t> topk_gm;
    topk_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_idx));
    AscendC::GlobalTensor<int32_t> tpe_gm;
    tpe_gm.SetGlobalBuffer(tpe_all + rank * E);
    AscendC::GlobalTensor<int32_t> dst_gm;
    dst_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dst));
    AscendC::GlobalTensor<int32_t> tpe_all_gm;
    tpe_all_gm.SetGlobalBuffer(tpe_all);
    AscendC::GlobalTensor<int32_t> tpe_prefix_gm;
    tpe_prefix_gm.SetGlobalBuffer(base + ws.prefix);
    AscendC::GlobalTensor<int32_t> balance_gm;
    balance_gm.SetGlobalBuffer(base + ws.balance);
    AscendC::GlobalTensor<int32_t> z_gm;
    z_gm.SetGlobalBuffer(base + ws.transfers);
    AscendC::GlobalTensor<int32_t> alloc_gm;
    alloc_gm.SetGlobalBuffer(base + ws.alloc);
    AscendC::GlobalTensor<int32_t> alloc_cumsum_gm;
    alloc_cumsum_gm.SetGlobalBuffer(alloc_cumsum);
    AscendC::GlobalTensor<int32_t> expert_offsets_gm;
    expert_offsets_gm.SetGlobalBuffer(expert_offsets);
    AscendC::GlobalTensor<int32_t> core_expert_counts_gm;
    core_expert_counts_gm.SetGlobalBuffer(core_expert_counts);
    AscendC::GlobalTensor<int32_t> cursor_worker_scratch_gm;
    cursor_worker_scratch_gm.SetGlobalBuffer(core_expert_counts + kMaxPlanningCores * E);
    AscendC::GlobalTensor<int32_t> local_shmem_gm;
    local_shmem_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(regions[rank]));
    AscendC::LocalTensor<int32_t> work_ub =
        resource.ubBuf.template GetBufferByByte<int32_t>(0);


    int32_t tpe_elems_per_core = E / core_num;
    int32_t tpe_tail_cores = E - tpe_elems_per_core * core_num;
    int32_t tpe_begin = core_idx * tpe_elems_per_core + IntMin(core_idx, tpe_tail_cores);
    int32_t tpe_assigned = tpe_elems_per_core + (core_idx < tpe_tail_cores ? 1 : 0);
    int32_t tpe_end = tpe_begin + tpe_assigned;

    RANK_STAMP(HIST_BEGIN);
    // Stage 1: build one expert histogram per route-processing core. The same
    // rows later become exclusive per-core expert prefixes for dst ordinals.
    if (core_idx < route_core_num) {
        const int32_t histogram_bytes = AlignUpBytes(E * kInt32Bytes, 32);
        const int32_t scratch_bytes = combineAdmission ? 32 : 0;
        AscendC::LocalTensor<int32_t> route_tile_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(
                static_cast<uint32_t>(histogram_bytes + scratch_bytes));
        const int32_t tileElems = combineAdmission
            ? kRouteHistogramTileElems / topk * topk : kRouteHistogramTileElems;
        AscendC::Duplicate(work_ub, static_cast<int32_t>(0), E + scratch_bytes / sizeof(int32_t));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        for (int32_t base = begin; base < end; base += tileElems) {
            const int32_t len = IntMin(tileElems, end - base);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopyExtParams copy_params(
                1,
                static_cast<uint32_t>(len * kInt32Bytes),
                0,
                0,
                0);
            AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
            AscendC::DataCopyPad(
                route_tile_ub,
                topk_gm[base],
                copy_params,
                pad_params);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            const uint32_t thread_count = static_cast<uint32_t>(IntMin(
                ((len + 31) / 32) * 32,
                kSourceDupSimtMaxThreads));
            if (combineAdmission) {
                auto* histogram = (__ubuf__ int32_t*)work_ub.GetPhyAddr();
                auto* probs = probabilities + static_cast<uint64_t>(base) * (fp32 ? 4 : 2);
                if (logicalExperts <= 64) {
                    asc_vf_call<BuildCheckedHistogramSimt<0>>(
                        dim3(64), (__ubuf__ int32_t*)route_tile_ub.GetPhyAddr(), histogram,
                        histogram + E, probs, len / topk, topk, logicalExperts, fp32);
                } else if (logicalExperts <= 256) {
                    asc_vf_call<BuildCheckedHistogramSimt<1>>(
                        dim3(64), (__ubuf__ int32_t*)route_tile_ub.GetPhyAddr(), histogram,
                        histogram + E, probs, len / topk, topk, logicalExperts, fp32);
                } else {
                    asc_vf_call<BuildCheckedHistogramSimt<2>>(
                        dim3(64), (__ubuf__ int32_t*)route_tile_ub.GetPhyAddr(), histogram,
                        histogram + E, probs, len / topk, topk, logicalExperts, fp32);
                }
            } else
            {
                asc_vf_call<BuildRouteHistogramSimt>(
                    dim3(thread_count),
                    (__ubuf__ int32_t*)route_tile_ub.GetPhyAddr(),
                    (__ubuf__ int32_t*)work_ub.GetPhyAddr(),
                    len);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t base = 0; base < E; base += kFillTileElems) {
            const int32_t len = IntMin(kFillTileElems, E - base);
            AscendC::DataCopyExtParams copy_params(
                1,
                static_cast<uint32_t>(len * kInt32Bytes),
                0,
                0,
                0);
            AscendC::DataCopyPad(
                core_expert_counts_gm[core_idx * E + base],
                work_ub[base],
                copy_params);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        if (combineAdmission) {
            const int mask = int(work_ub.GetValue(E) != 0) |
                             (int(work_ub.GetValue(E + 1) != 0) << 1) |
                             (int(work_ub.GetValue(E + 2) != 0) << 2);
            WriteGmByPassDCache(core_expert_counts + kMaxPlanningCores * E + core_idx * 8, mask);
        }
    }
    RANK_STAMP(HIST_CORE);
    AscendC::SyncAll<true>();
    RANK_STAMP(HIST_JOIN);
    if (combineAdmission && core_idx == 0) {
        int errors = 0;
        for (int lane = 0; lane < route_core_num; ++lane)
            errors |= ReadGmByPassDCache(core_expert_counts + kMaxPlanningCores * E + lane * 8);
        auto* row = reinterpret_cast<__gm__ uint32_t*>(regions[rank] + window.admission);
        WriteGmByPassDCache(row, static_cast<uint32_t>(signature));
        WriteGmByPassDCache(row + 1, static_cast<uint32_t>(signature >> 32));
        WriteGmByPassDCache(row + 2, static_cast<uint32_t>(errors));
    }

    // Reduce [route_core_num, E] by expert slices. A 64-expert slice is one
    // 256-byte vector width, while multiple cores remove the core-0 bottleneck.
    const int32_t tpe_reduce_core_num = IntMin(
        core_num, (E + kTpeReduceExpertsPerCore - 1) / kTpeReduceExpertsPerCore);

    if (core_idx < tpe_reduce_core_num) {
        constexpr int32_t kTpeReduceTmpOffsetBytes =
            ((kFillTileElems * kInt32Bytes + 31) / 32) * 32;
        AscendC::LocalTensor<int32_t> tpe_reduce_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(
                static_cast<uint32_t>(kTpeReduceTmpOffsetBytes));
        static_assert(
            kTpeReduceTmpOffsetBytes +
                    kMaxPlanningCores * kTpeReduceRegRowBytes <=
                kPlanningUbSizeBytes);

        // EVENT_ID1 owns tpe_reduce_ub. The next MTE2 load must not overwrite
        // it until the previous Reg VF has finished reading the matrix.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        for (int32_t base = core_idx * kTpeReduceExpertsPerCore;
             base < E;
             base += tpe_reduce_core_num * kTpeReduceExpertsPerCore) {
            const int32_t len = IntMin(kTpeReduceExpertsPerCore, E - base);
            AscendC::DataCopyExtParams copy_params(
                1,
                static_cast<uint32_t>(len * kInt32Bytes),
                0,
                0,
                0);
            AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};

            const int32_t aligned_row_bytes =
                ((len * kInt32Bytes + 31) / 32) * 32;
            AscendC::DataCopyExtParams matrix_copy_params(
                static_cast<uint16_t>(route_core_num),
                static_cast<uint32_t>(len * kInt32Bytes),
                static_cast<uint32_t>((E - len) * kInt32Bytes),
                static_cast<uint32_t>(
                    (kTpeReduceRegRowBytes - aligned_row_bytes) / 32),
                0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::DataCopyPad(
                tpe_reduce_ub,
                core_expert_counts_gm[base],
                matrix_copy_params,
                pad_params);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            asc_vf_call<ReduceTpeRowsReg>(
                (__ubuf__ int32_t*)work_ub.GetPhyAddr(),
                (__ubuf__ int32_t*)tpe_reduce_ub.GetPhyAddr(),
                static_cast<uint32_t>(route_core_num),
                static_cast<uint32_t>(len),
                static_cast<uint32_t>(kTpeReduceExpertsPerCore));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(
                local_shmem_gm[tpe_off + base],
                work_ub,
                copy_params);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }
    RANK_STAMP(HIST_PUBLISH);
    RANK_BARRIER(PUBLISH_LOCAL);
    if (combineAdmission) {
        if (core_idx == 0) {
            auto* root = reinterpret_cast<__gm__ uint64_t*>(regions[0] + window.admission);
            const uint64_t expected = ReadGmByPassDCache(root);
            int failure = 0;
            for (int peer = 0; peer < R; ++peer) {
                auto* row = reinterpret_cast<__gm__ uint32_t*>(regions[peer] + window.admission);
                int reason = ReadGmByPassDCache(row + 2);
                if (!reason && ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(row)) != expected)
                    reason = 9;
                if (reason) {
                    failure = -(16 + peer * 16 + reason);
                    break;
                }
            }
            WriteGmByPassDCache(rankCounters + 2, failure);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        const int failure = ReadGmByPassDCache(rankCounters + 2);
        if (failure) {
            for (int d = core_idx; d < R; d += core_num)
                WriteGmByPassDCache(base + ws.status + (capture ? MegaMoeBalance::kRankTimerInts : 0) + d, failure);
            RANK_BARRIER(RETIRE_LOCAL);
            return;
        }
    }

    // Stage 2: allgather tpe by contiguous (peer, expert-tile) tasks. This
    // avoids issuing one tiny copy per peer from every core when E is small.
    constexpr int32_t kTpeGatherTileBytes = ((kFillTileElems * kInt32Bytes + 31) / 32) * 32;
    static_assert(kTpeGatherTileBytes * 2 <= kPlanningUbSizeBytes);
    AscendC::LocalTensor<int32_t> tpe_gather_pingpong_ub =
        resource.ubBuf.template GetBufferByByte<int32_t>(0);
    const int32_t tpe_tiles_per_peer = (E + kFillTileElems - 1) / kFillTileElems;
    const int32_t tpe_gather_task_count = R * tpe_tiles_per_peer;
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    int32_t local_task_idx = 0;
    for (int32_t task_idx = core_idx; task_idx < tpe_gather_task_count;
         task_idx += core_num, ++local_task_idx) {
        const int32_t peer = task_idx / tpe_tiles_per_peer;
        const int32_t tile_idx = task_idx - peer * tpe_tiles_per_peer;
        const int32_t base = tile_idx * kFillTileElems;
        const int32_t len = IntMin(kFillTileElems, E - base);
        const int32_t buffer_idx = local_task_idx & 1;
        const auto event_id = buffer_idx == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<int32_t> tpe_gather_ub =
            tpe_gather_pingpong_ub[buffer_idx * kFillTileElems];
        AscendC::GlobalTensor<int32_t> peer_shmem_gm;
        peer_shmem_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(regions[peer]));
        AscendC::DataCopyExtParams copy_params(
            1,
            static_cast<uint32_t>(len * kInt32Bytes),
            0,
            0,
            0);
        AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event_id);
        AscendC::DataCopyPad(
            tpe_gather_ub,
            peer_shmem_gm[tpe_off + base],
            copy_params,
            pad_params);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event_id);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event_id);

        AscendC::DataCopyPad(
            tpe_all_gm[peer * E + base],
            tpe_gather_ub,
            copy_params);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event_id);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    // Keep the V-produced fill tile separate from both gather buffers. The
    RANK_STAMP(GATHER_DMA);
    // gather completion events order MTE3 against MTE2, not against PIPE_V.
    constexpr int32_t kZFillUbOffsetBytes = kTpeGatherTileBytes * 2;
    static_assert(kZFillUbOffsetBytes + kFillTileElems * kInt32Bytes <= kPlanningUbSizeBytes);
    AscendC::LocalTensor<int32_t> z_fill_ub =
        resource.ubBuf.template GetBufferByByte<int32_t>(static_cast<uint32_t>(kZFillUbOffsetBytes));
    FillContiguousGm(z_gm, z_fill_ub, 0, R * R, 0, core_idx, core_num);

    RANK_STAMP(INIT_TRANSFERS);
    AscendC::SyncAll<true>();
    RANK_STAMP(GATHER_JOIN);

    // balance[owner] and the home alloc row are independent per owner rank.
    {
        const int32_t reduce_tile_elems = owner_reduce_tile_elems;
        const int32_t reduce_row_bytes = ((reduce_tile_elems * kInt32Bytes + 31) / 32) * 32;
        const int32_t reduce_row_elems = reduce_row_bytes / kInt32Bytes;
        const int32_t reduce_matrix_bytes = R * reduce_row_bytes;
        // The tile total follows the aligned owner matrix.
        AscendC::LocalTensor<int32_t> tpe_owner_matrix_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::LocalTensor<int32_t> tile_total_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(
                static_cast<uint32_t>(reduce_matrix_bytes));

        const int32_t owners_per_core = R / core_num;
        const int32_t owner_tail_cores = R - owners_per_core * core_num;
        const int32_t owner_begin =
            core_idx * owners_per_core + IntMin(core_idx, owner_tail_cores);
        const int32_t owner_assigned = owners_per_core + (core_idx < owner_tail_cores ? 1 : 0);
        const int32_t owner_end = owner_begin + owner_assigned;

        // Each core accumulates token counts for its owner_assigned ranks.
        for (int32_t owner = owner_begin; owner < owner_end; ++owner) {
            int32_t total = 0;
            int32_t e_begin = owner * epn;
            int32_t e_end = e_begin + epn;

            for (int32_t base = e_begin; base < e_end; base += reduce_tile_elems) {
                const int32_t len = IntMin(reduce_tile_elems, e_end - base);
                const int32_t aligned_row_bytes =
                    ((len * kInt32Bytes + 31) / 32) * 32;
                AscendC::DataCopyExtParams matrix_copy_params(
                    static_cast<uint16_t>(R),
                    static_cast<uint32_t>(len * kInt32Bytes),
                    static_cast<uint32_t>((E - len) * kInt32Bytes),
                    static_cast<uint32_t>(
                        (reduce_row_bytes - aligned_row_bytes) / 32),
                    0);
                AscendC::DataCopyPadExtParams<int32_t> pad_params{
                    false, 0, 0, 0};
                AscendC::DataCopyPad(
                    tpe_owner_matrix_ub,
                    tpe_all_gm[base],
                    matrix_copy_params,
                    pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                asc_vf_call<ReduceTpeOwnerRowsReg>(
                    (__ubuf__ int32_t*)tpe_owner_matrix_ub.GetPhyAddr(),
                    (__ubuf__ int32_t*)tile_total_ub.GetPhyAddr(),
                    (__ubuf__ int32_t*)tpe_owner_matrix_ub.GetPhyAddr(),
                    static_cast<uint32_t>(R),
                    static_cast<uint32_t>(len),
                    static_cast<uint32_t>(reduce_row_elems));

                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                total += tile_total_ub.GetValue(0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                StoreContiguousGmThroughUb(
                    alloc_gm,
                    tpe_owner_matrix_ub,
                    owner * E + base,
                    len);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            // Adjacent owners share a 32-byte GM block. Avoid concurrent
            // short MTE3 stores to different words of that block.
            AscendC::WriteGmByPassDCache<int32_t>(balance_gm.GetPhyAddr(owner), total - N);
        }
        if (owner_assigned > 0) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
    RANK_STAMP(OWNER_LOAD);
    AscendC::SyncAll<true>();
    RANK_STAMP(OWNER_JOIN);

    const bool useV4Device =
        (planner_mode == 1 || planner_mode == 3) && row_ns == 0 && !fixed_owner && R >= 2 && R <= MegaMoeBalance::kV4MaxRanks &&
        epn >= 1 && epn <= MegaMoeBalance::kV4MaxHome && logicalExperts <= MegaMoeBalance::kV4MaxExperts &&
        core_num >= MegaMoeBalance::kV4NumStarts;

    bool useGreedy = !useV4Device;
    if (useV4Device) {
        // 2 concurrent multi-start groups (Start 0 Identity + Start 1 Acyclic Pair-Spread)
        // x P parallel workers per group (P=16 -> 32 AIV cores active concurrently).
        // Keep V4Scratch on scalar stack (7.3 KiB fits in L1 D-Cache) and exchange 4 int32s/worker via ws.boundaries.
        const int32_t maxP = (R * E) / (2 * 4);
        int32_t P = 1;
        if (core_num >= 32 && maxP >= 16) P = 16;
        else if (core_num >= 16 && maxP >= 8) P = 8;
        else if (core_num >= 8 && maxP >= 4) P = 4;
        const int32_t group = core_idx / P;
        const int32_t wid = core_idx - group * P;
        const bool active = (core_idx < 2 * P);
        // Double-buffer scratch across ws.boundaries and ws.slots (both >= R*E ints, unused until ALLOC_JOIN)
        // so consecutive barriers never overwrite a buffer another core is still reading.
        __gm__ int32_t* candBufs[2] = {alloc_cumsum, expert_offsets};
        int32_t candSlot = 0;

        MegaMoeBalance::V4EvalCtx ctx;
        MegaMoeBalance::V4StepTimeConfig cfg;
        MegaMoeBalance::V4Scratch v4Scratch;
        int32_t totalReps = 0;
        float bestTot = 1.0e30f;
        bool valid = false;

        if (active) {
            int32_t v4Counts[MegaMoeBalance::kV4MaxExperts];
            int64_t totalTok = 0;
            for (int32_t e = 0; e < logicalExperts; ++e) {
                v4Counts[e] = AscendC::ReadGmByPassDCache(base + ws.alloc + (e / epn) * E + e);
                totalTok += v4Counts[e];
            }
            cfg.seq = topk > 0 ? (N / topk) : (N / 8);
            cfg.hidden = hidden > 0 ? hidden : 7168;
            cfg.ffn = ffn > 0 ? ffn : 2560;
            cfg.topk = topk > 0 ? topk : 8;
            cfg.isBf16 = (planner_mode == 3);
            cfg.fp32Dw = fp32_dw;
            cfg.hasShared = has_shared;
            cfg.udmaReplicaPull = true;
            cfg.v24fKernelOpt = true;
            cfg.sustainedTdp = true;
            if (totalTok <= int64_t(R) * capacity) {
                MegaMoeBalance::InitV4Ctx(ctx, R, epn, epn, capacity, cfg);
                if (group == 0) {
                    for (int32_t e = 0; e < logicalExperts; ++e) {
                        const int32_t o = e / epn;
                        for (int32_t r = 0; r < R; ++r) {
                            v4Scratch.candStart[e * R + r] = (r == o) ? v4Counts[e] : 0;
                        }
                    }
                } else {
                    MegaMoeBalance::BuildAcyclicPairSpreadStartV4(ctx, v4Counts, cfg.tileRows, v4Scratch.candStart);
                }
                valid = MegaMoeBalance::RepairCapacityV4(ctx, v4Scratch.candStart);
                if (valid) {
                    MegaMoeBalance::LoadScratchFromDest(ctx, &v4Scratch, v4Scratch.candStart, totalReps);
                    bestTot = MegaMoeBalance::CurrentTotalTime(ctx, &v4Scratch);
                }
            }
            if (wid == 0) {
                AscendC::WriteGmByPassDCache<int32_t>(z_gm.GetPhyAddr(group), valid ? 1 : 0);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            }
        }
        AscendC::SyncAll<true>();
        bool groupDone[MegaMoeBalance::kV4NumStarts];
        useGreedy = !MegaMoeBalance::InitV4Groups(
            AscendC::ReadGmByPassDCache(base + ws.transfers + 0),
            AscendC::ReadGmByPassDCache(base + ws.transfers + 1), groupDone);

        const int32_t maxSteps = (12 < logicalExperts) ? 12 : logicalExperts;
        const int32_t capG[2] = {(8 < maxSteps) ? 8 : maxSteps, maxSteps};
        for (int32_t step = 0; step < maxSteps; ++step) {
            if (step >= capG[0]) groupDone[0] = true;
            if (step >= capG[1]) groupDone[1] = true;
            if (groupDone[0] && groupDone[1]) break;

            __gm__ int32_t* candGm = candBufs[candSlot];
            if (active && !groupDone[group]) {
                MegaMoeBalance::V4MoveCand mv;
                MegaMoeBalance::PolishV4EvalMainSlice(ctx, cfg, &v4Scratch, totalReps, wid, P, mv);
                const int32_t sc = (mv.e >= 0) ? MegaMoeBalance::V4PackScore(mv.bestScore) : 0x7fffffff;
                const int32_t pk = (mv.e >= 0) ? ((mv.e << 16) | (mv.src << 8) | mv.dst) : -1;
                const int32_t off = core_idx * 4;
                AscendC::WriteGmByPassDCache(candGm + off + 0, sc);
                AscendC::WriteGmByPassDCache(candGm + off + 1, pk);
                AscendC::WriteGmByPassDCache(candGm + off + 2, mv.take);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            }
            AscendC::SyncAll<true>();
            candSlot ^= 1;

            int32_t bestSc[2] = {0x7fffffff, 0x7fffffff};
            int32_t bestPk[2] = {-1, -1};
            int32_t bestTk[2] = {0, 0};
            for (int32_t g = 0; g < 2; ++g) {
                if (groupDone[g]) continue;
                for (int32_t w = 0; w < P; ++w) {
                    const int32_t off = (g * P + w) * 4;
                    const int32_t sc = AscendC::ReadGmByPassDCache(candGm + off + 0);
                    if (sc < bestSc[g]) {
                        bestSc[g] = sc;
                        bestPk[g] = AscendC::ReadGmByPassDCache(candGm + off + 1);
                        bestTk[g] = AscendC::ReadGmByPassDCache(candGm + off + 2);
                    }
                }
            }

            const bool needCol[2] = {!groupDone[0] && bestPk[0] < 0, !groupDone[1] && bestPk[1] < 0};
            if (needCol[0] || needCol[1]) {
                __gm__ int32_t* colGm = candBufs[candSlot];
                if (active && needCol[group]) {
                    MegaMoeBalance::V4MoveCand mv;
                    MegaMoeBalance::PolishV4EvalCollapseSlice(ctx, cfg, &v4Scratch, totalReps, wid, P, mv);
                    const int32_t sc = (mv.e >= 0) ? MegaMoeBalance::V4PackScore(mv.bestScore) : 0x7fffffff;
                    const int32_t pk = (mv.e >= 0) ? ((mv.e << 16) | (mv.src << 8) | mv.dst) : -1;
                    const int32_t off = core_idx * 4;
                    AscendC::WriteGmByPassDCache(colGm + off + 0, sc);
                    AscendC::WriteGmByPassDCache(colGm + off + 1, pk);
                    AscendC::WriteGmByPassDCache(colGm + off + 2, mv.take);
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                }
                AscendC::SyncAll<true>();
                candSlot ^= 1;
                for (int32_t g = 0; g < 2; ++g) {
                    if (!needCol[g]) continue;
                    for (int32_t w = 0; w < P; ++w) {
                        const int32_t off = (g * P + w) * 4;
                        const int32_t sc = AscendC::ReadGmByPassDCache(colGm + off + 0);
                        if (sc < bestSc[g]) {
                            bestSc[g] = sc;
                            bestPk[g] = AscendC::ReadGmByPassDCache(colGm + off + 1);
                            bestTk[g] = AscendC::ReadGmByPassDCache(colGm + off + 2);
                        }
                    }
                }
            }

            if (bestPk[0] < 0) groupDone[0] = true;
            if (bestPk[1] < 0) groupDone[1] = true;
            if (active && !groupDone[group]) {
                const int32_t pk = bestPk[group];
                MegaMoeBalance::V4MoveCand win;
                win.e = (pk >> 16) & 0xff;
                win.src = (pk >> 8) & 0xff;
                win.dst = pk & 0xff;
                win.take = bestTk[group];
                MegaMoeBalance::PolishV4ApplyMove(ctx, &v4Scratch, totalReps, v4Scratch.candStart, bestTot, win);
            }
        }

        // If neither seed fits, the two validity words and the rest of the
        // transfer table are still zero. Keep them intact and retain the
        // joins before core 0 reuses that table for the ordinary planner.
        if (!useGreedy && active && wid == 0) {
            const int32_t sc = valid ? MegaMoeBalance::V4PackScore(bestTot) : 0x7fffffff;
            AscendC::WriteGmByPassDCache<int32_t>(z_gm.GetPhyAddr(group), sc);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        RANK_STAMP(DEST_QUOTA);
        AscendC::SyncAll<true>();
        RANK_STAMP(QUOTA_JOIN);

        if (!useGreedy && active && wid == 0) {
            const int32_t sc0 = AscendC::ReadGmByPassDCache(base + ws.transfers + 0);
            const int32_t sc1 = AscendC::ReadGmByPassDCache(base + ws.transfers + 1);
            const int32_t winner = (sc1 < sc0) ? 1 : 0;
            const int32_t bestScore = (winner == 0) ? sc0 : sc1;
            if (group == winner && bestScore < 0x7fffffff) {
                for (int32_t e = 0; e < logicalExperts; ++e) {
                    int32_t prefix = 0;
                    for (int32_t d = 0; d < R; ++d) {
                        const int32_t v = v4Scratch.candStart[e * R + d];
                        prefix += v;
                        AscendC::WriteGmByPassDCache(base + ws.alloc + d * E + e, v);
                        AscendC::WriteGmByPassDCache(alloc_cumsum + e * R + d, prefix);
                    }
                }
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            }
        }
        RANK_STAMP(EXPERT_ALLOC);
        AscendC::SyncAll<true>();
        RANK_STAMP(ALLOC_JOIN);
    }
    if (useGreedy) {
    const bool rank_prefix = R == MoonEPRankPrefix::MaxRanks && use_rank_prefix && row_ns == 0 && !fixed_owner;
    MoonEPRankPrefix::Order prefix_order;
    int32_t supply[MoonEPRankPrefix::MaxRanks + 1], demand[MoonEPRankPrefix::MaxRanks + 1];
    bool bypass = false;
    if (rank_prefix ? core_idx < R : core_idx == 0) {
        // The previous work_ub users have completed and synchronized here, so
        // the balance planner can reuse UB from offset 0 with a semantic name.
        AscendC::LocalTensor<int32_t> balance_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(0);
        int32_t cost_move_count = -1;
        if (row_ns > 0 && R == MegaMoeBalance::kCostRanks && !fixed_owner) {
            // One DMA reads the home-expert block of each destination row.
            const int32_t stride = ((epn + 7) / 8) * 8;
            AscendC::DataCopyExtParams copy_params(
                static_cast<uint16_t>(R), static_cast<uint32_t>(epn * kInt32Bytes),
                static_cast<uint32_t>(E * kInt32Bytes), 0, 0);
            AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
            AscendC::DataCopyPad(balance_ub, alloc_gm[0], copy_params, pad_params);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t counts[MegaMoeBalance::kCostMaxMoves];
            MegaMoeBalance::PlacementMove moves[MegaMoeBalance::kCostMaxMoves];
            for (int32_t owner = 0; owner < R; ++owner) {
                for (int32_t slot = 0; slot < epn; ++slot) {
                    counts[owner * epn + slot] = balance_ub.GetValue(owner * stride + slot);
                }
            }
            const MegaMoeBalance::RankPlacementCost cost{row_ns, owner_replica_ns, worker_replica_ns, active_ns,
                                                        uncertainty_ns};
            cost_move_count = MegaMoeBalance::ChoosePlacementMoves(counts, epn, capacity, cost, moves);
            if (cost_move_count >= 0) {
                // The slots workspace is unused until allocation joins. The
                // diagonal of the rank quota table is unused by MoonEP.
                for (int32_t i = 0; i < cost_move_count; ++i) {
                    AscendC::WriteGmByPassDCache(expert_offsets + 3 * i, moves[i].expert);
                    AscendC::WriteGmByPassDCache(expert_offsets + 3 * i + 1, moves[i].worker);
                    AscendC::WriteGmByPassDCache(expert_offsets + 3 * i + 2, moves[i].rows);
                }
                AscendC::WriteGmByPassDCache(z_gm.GetPhyAddr(0), -1 - cost_move_count);
            }
        }
        if (cost_move_count < 0) {
            AscendC::DataCopyExtParams copy_params(
                1,
                static_cast<uint32_t>(R * kInt32Bytes),
                0,
                0,
                0);
            AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
            AscendC::DataCopyPad(balance_ub, balance_gm[0], copy_params, pad_params);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }

        if (rank_prefix) {
            int32_t maximum = balance_ub.GetValue(0);
            for (int32_t r = 1; r < R; ++r) {
                const int32_t value = balance_ub.GetValue(r);
                if (value > maximum) maximum = value;
            }
            const int64_t peak = int64_t(N) + maximum;
            bypass = peak <= capacity && peak * 100 <= int64_t(N) * 115;
            if (!bypass) {
                MoonEPRankPrefix::Prefixes(balance_ub, R, supply, demand, prefix_order);
            }
        } else {
        for (int32_t iter = 0; cost_move_count < 0 && iter < R * R; ++iter) {
            int32_t surplus_rank = 0;
            int32_t deficit_rank = 0;
            int32_t max_balance = balance_ub.GetValue(0);
            int32_t min_balance = balance_ub.GetValue(0);
            for (int32_t r = 1; r < R; ++r) {
                int32_t v = balance_ub.GetValue(r);
                if (v > max_balance) {
                    max_balance = v;
                    surplus_rank = r;
                }
                if (v < min_balance) {
                    min_balance = v;
                    deficit_rank = r;
                }
            }
            // MoonEP+ home bypass is valid only when the hottest owner fits.
            const int64_t peak = int64_t(N) + max_balance;
            if (fixed_owner || (iter == 0 && peak <= capacity && peak * 100 <= int64_t(N) * 115)) break;
            if (max_balance <= 0 || min_balance >= 0) {
                break;
            }
            int32_t move_tokens = -min_balance;
            AscendC::WriteGmByPassDCache<int32_t>(
                z_gm.GetPhyAddr(surplus_rank * R + deficit_rank),
                move_tokens);
            balance_ub.SetValue(surplus_rank, max_balance - move_tokens);
            balance_ub.SetValue(deficit_rank, 0);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
    }
    RANK_STAMP(DEST_QUOTA);
    if (!rank_prefix) {
        AscendC::SyncAll<true>();
    }
    RANK_STAMP(QUOTA_JOIN);

    {
        const int32_t cost_moves = row_ns > 0 ? -1 - AscendC::ReadGmByPassDCache(z_gm.GetPhyAddr(0)) : -1;
        const int32_t s_alloc_row_bytes = ((epn * kInt32Bytes + 31) / 32) * 32;
        const int32_t s_alloc_row_elems = s_alloc_row_bytes / kInt32Bytes;
        const int32_t s_alloc_elems = s_alloc_row_elems * R;
        const int32_t s_alloc_bytes = s_alloc_row_bytes * R;
        AscendC::LocalTensor<int32_t> s_alloc_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::LocalTensor<int32_t> quota_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(static_cast<uint32_t>(s_alloc_bytes));

        // A non-aligned owner segment shares a destination cache line with
        // its neighbor. Serialize those writes when home is not a full block.
        const int32_t ownerCores = epn % (32 / kInt32Bytes) == 0 ? core_num : 1;
        for (int32_t owner = core_idx; core_idx < ownerCores && owner < R; owner += ownerCores) {
            const int32_t expert_base = owner * epn;
            const int32_t owner_row_offset = owner * s_alloc_row_elems;

            AscendC::Duplicate(s_alloc_ub, static_cast<int32_t>(0), s_alloc_elems);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyExtParams copy_params(
                    1,
                    static_cast<uint32_t>(epn * kInt32Bytes),
                    0,
                    0,
                    0);
                AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
                AscendC::DataCopyPad(
                    s_alloc_ub[owner_row_offset],
                    alloc_gm[owner * E + expert_base],
                    copy_params,
                    pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            }

            if (rank_prefix) {
                if (!bypass) {
                    MoonEPRankPrefix::Quotas(supply, demand, R, owner, quota_ub, prefix_order);
                    for (int32_t d = 0; d < R; ++d) {
                        AscendC::WriteGmByPassDCache<int32_t>(z_gm.GetPhyAddr(owner * R + d), quota_ub.GetValue(d));
                    }
                    MoonEPRankPrefix::Select(s_alloc_ub, quota_ub, R, epn, owner, s_alloc_row_elems);
                }
            } else if (cost_moves >= 0) {
                for (int32_t i = 0; i < cost_moves; ++i) {
                    const int32_t slot = AscendC::ReadGmByPassDCache(expert_offsets + 3 * i) - expert_base;
                    if (slot < 0 || slot >= epn) continue;
                    const int32_t worker = AscendC::ReadGmByPassDCache(expert_offsets + 3 * i + 1);
                    const int32_t rows = AscendC::ReadGmByPassDCache(expert_offsets + 3 * i + 2);
                    const int32_t local = owner_row_offset + slot;
                    s_alloc_ub.SetValue(local, s_alloc_ub.GetValue(local) - rows);
                    s_alloc_ub.SetValue(worker * s_alloc_row_elems + slot, rows);
                }
            } else {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyExtParams copy_params(
                    1,
                    static_cast<uint32_t>(R * kInt32Bytes),
                    0,
                    0,
                    0);
                AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
                AscendC::DataCopyPad(quota_ub, z_gm[owner * R], copy_params, pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            }

            // Each owner owns a disjoint expert range, so different cores write
            // disjoint alloc_gm columns.  Inside one owner, follow MoonEP's
            // greedy policy: largest remaining destination quota first, then
            // largest remaining local expert segment.
            // Consume the original greedy quotas unchanged. Credit retained rows
            // only after the last choice so they cannot be donated a second time.
            constexpr int retainedSlots = MegaMoeBalance::kMaxHomeExperts;
            const bool retain = epn <= retainedSlots;
            int32_t retained[retainedSlots] = {};
            int32_t left = retain ? homeBudget : 0;
            for (int32_t iter = 0; !rank_prefix && cost_moves < 0 && iter < R + epn; ++iter) {
                int32_t target_rank = 0;
                int32_t max_quota = quota_ub.GetValue(0);
                for (int32_t r = 1; r < R; ++r) {
                    const int32_t quota = quota_ub.GetValue(r);
                    if (quota > max_quota) {
                        max_quota = quota;
                        target_rank = r;
                    }
                }
                if (max_quota <= 0) {
                    break;
                }

                int32_t selected_local_expert = 0;
                int32_t max_remaining = s_alloc_ub.GetValue(owner_row_offset);
                for (int32_t local_expert = 1; local_expert < epn; ++local_expert) {
                    const int32_t remaining = s_alloc_ub.GetValue(owner_row_offset + local_expert);
                    if (remaining > max_remaining) {
                        max_remaining = remaining;
                        selected_local_expert = local_expert;
                    }
                }
                if (max_remaining <= 0) {
                    break;
                }

                const int32_t take = IntMin(max_remaining, max_quota);
                const int32_t owner_offset = owner_row_offset + selected_local_expert;
                const int32_t target_offset =
                    target_rank * s_alloc_row_elems + selected_local_expert;
                if (left > 0 && MegaMoeBalance::KeepAtHome(owner, target_rank, take, left)) {
                    retained[selected_local_expert] += take;
                    left -= take;
                } else {
                    s_alloc_ub.SetValue(target_offset, s_alloc_ub.GetValue(target_offset) + take);
                }
                s_alloc_ub.SetValue(owner_offset, max_remaining - take);
                quota_ub.SetValue(target_rank, max_quota - take);
            }

            if (retain && left < homeBudget) {
                for (int32_t e = 0; e < epn; ++e) {
                    const int32_t pos = owner_row_offset + e;
                    s_alloc_ub.SetValue(pos, s_alloc_ub.GetValue(pos) + retained[e]);
                }
            }

            // One owner contributes one compact expert segment to every
            // destination row. UB rows are 32-byte aligned; DataCopyPad keeps
            // only the logical bytes when scattering them into compact GM.
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyExtParams alloc_store_params(
                static_cast<uint16_t>(R),
                static_cast<uint32_t>(epn * kInt32Bytes),
                0,
                static_cast<uint32_t>((E - epn) * kInt32Bytes),
                0);
            AscendC::DataCopyPad(
                alloc_gm[expert_base],
                s_alloc_ub,
                alloc_store_params);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            const uint32_t cumsum_thread_count = static_cast<uint32_t>(
                IntMin(((E + 31) / 32) * 32, kSourceDupSimtMaxThreads));
            asc_vf_call<BuildAllocCumsumSimt>(
                dim3(cumsum_thread_count),
                (__ubuf__ int32_t*)s_alloc_ub.GetPhyAddr(),
                reinterpret_cast<__gm__ int32_t*>(alloc_cumsum),
                R,
                epn,
                s_alloc_row_elems,
                expert_base,
                static_cast<int32_t>(cumsum_thread_count));
        }
        if (core_idx < ownerCores && core_idx < R) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            CleanAndFencePlannerCache();
        }
    }
    RANK_STAMP(EXPERT_ALLOC);
    AscendC::SyncAll<true>();
    RANK_STAMP(ALLOC_JOIN);
    }
    // All workers see an identical incumbent. One seed per AIV, then a
    // deterministic reduction over (peak, cross-node, copies, padding, seed).
    // ws.slots is scratch until replica mapping below. Do not touch alloc or
    // its prefix matrix if no candidate strictly beats the incumbent.
    if (planner_mode == 2 && R == 32 && epn == 8 && E == 256 && N == 32768 &&
        core_num >= 32 && proportional && !locality_quota && !fixed_owner && row_ns == 0) {
        constexpr int stride = 112;
        static_assert(stride * 32 <= 256 * 32);
        auto incumbent = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        if (core_idx < 32) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(incumbent, alloc_gm, 32 * 256);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            MegaMoeBalance::OwnerCost::Candidate choice;
            int64_t score = MegaMoeBalance::OwnerCost::Trial(incumbent, core_idx, capacity, choice);
            auto* record = expert_offsets + core_idx * stride;
            AscendC::WriteGmByPassDCache<int32_t>(record, static_cast<int32_t>(score >> 32));
            AscendC::WriteGmByPassDCache<int32_t>(record + 1, static_cast<int32_t>(score));
            AscendC::WriteGmByPassDCache<int32_t>(record + 2, choice.count);
            for (int i = 0; i < choice.count; ++i) {
                AscendC::WriteGmByPassDCache<int32_t>(record + 3 + 3*i, choice.expert[i]);
                AscendC::WriteGmByPassDCache<int32_t>(record + 4 + 3*i, choice.receiver[i]);
                AscendC::WriteGmByPassDCache<int32_t>(record + 5 + 3*i, choice.rows[i]);
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        AscendC::SyncAll<true>();
        if (core_idx < 32) {
            int winner = -1;
            int64_t best = INT64_MAX;
            for (int i = 0; i < 32; ++i) {
                auto* record = expert_offsets + i * stride;
                int64_t key = (int64_t(AscendC::ReadGmByPassDCache(record)) << 32) |
                              uint32_t(AscendC::ReadGmByPassDCache(record + 1));
                if (key < best) { winner = i; best = key; }
            }
            if (winner >= 0) {
                const int first = core_idx * 8;
                auto segment = resource.ubBuf.template GetBufferByByte<int32_t>(32 * 256 * sizeof(int32_t));
                for (int e = 0; e < 8; ++e) {
                    int sum = 0;
                    for (int d = 0; d < 32; ++d) {
                        sum += incumbent.GetValue(d * 256 + first + e);
                        segment.SetValue(d * 8 + e, 0);
                    }
                    segment.SetValue(first + e, sum);
                }
                auto* record = expert_offsets + winner * stride;
                const int count = AscendC::ReadGmByPassDCache(record + 2);
                for (int i = 0; i < count; ++i) {
                    int e = AscendC::ReadGmByPassDCache(record + 3 + 3*i);
                    if (e < first || e >= first + 8) continue;
                    int d = AscendC::ReadGmByPassDCache(record + 4 + 3*i);
                    int n = AscendC::ReadGmByPassDCache(record + 5 + 3*i);
                    segment.SetValue(e, segment.GetValue(e) - n);
                    segment.SetValue(d * 8 + e - first, n);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::DataCopyExtParams pp(32, 8 * kInt32Bytes, 0, (256 - 8) * kInt32Bytes, 0);
                AscendC::DataCopyPad(alloc_gm[first], segment, pp);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                asc_vf_call<BuildAllocCumsumSimt>(dim3(256), (__ubuf__ int32_t*)segment.GetPhyAddr(),
                    reinterpret_cast<__gm__ int32_t*>(alloc_cumsum), R, epn, 8, first, 256);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                CleanAndFencePlannerCache();
            }
        }
        AscendC::SyncAll<true>();
    }
    MatrixTaskPartition matrix_plan;
    InitMatrixTaskPartition(R, E, core_num, matrix_plan);
    // The selected experts are moved from their original E slots to the B
    // trailing slots in one in-place E+B count row. The scratch rows hold
    // Top-B reduction candidates, then are reused by prefix/offset building.
    PrefetchUbLayout prefetch_layout;
    InitPrefetchUbLayout(E, B, prefetch_layout);
    AscendC::LocalTensor<int32_t> group_counts_ub =
        resource.ubBuf.template GetBufferByByte<int32_t>(
            static_cast<uint32_t>(prefetch_layout.group_counts_offset));
    AscendC::LocalTensor<int32_t> selected_experts_ub =
        resource.ubBuf.template GetBufferByByte<int32_t>(
            static_cast<uint32_t>(prefetch_layout.selected_experts_offset));
    AscendC::LocalTensor<int32_t> scratch_counts_ub =
        resource.ubBuf.template GetBufferByByte<int32_t>(
            static_cast<uint32_t>(prefetch_layout.scratch_counts_offset));
    AscendC::LocalTensor<int32_t> scratch_experts_ub =
        resource.ubBuf.template GetBufferByByte<int32_t>(
            static_cast<uint32_t>(prefetch_layout.scratch_experts_offset));
    const int32_t prefetch_thread_count = SelectPrefetchSimtThreadCount(logicalExperts);
    int32_t placementFailure = 0;
    for (int32_t d = core_idx; d < R; d += core_num) {
        AscendC::DataCopyExtParams copy_params(
            1,
            static_cast<uint32_t>(logicalExperts * kInt32Bytes),
            0,
            0,
            0);
        AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
        AscendC::DataCopyPad(
            group_counts_ub,
            alloc_gm[d * E],
            copy_params,
            pad_params);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        const int32_t local_expert_begin = d * epn;
        const int32_t local_expert_end = local_expert_begin + epn;
        if (logicalExperts <= 64) {
            asc_vf_call<SelectPrefetchExpertsSmallSimt>(dim3(64),
                (__ubuf__ int32_t*)group_counts_ub.GetPhyAddr(),
                (__ubuf__ int32_t*)selected_experts_ub.GetPhyAddr(),
                logicalExperts, B, local_expert_begin, local_expert_end);
        } else {
            asc_vf_call<SelectPrefetchExpertsSimt>(
                dim3(static_cast<uint32_t>(prefetch_thread_count)),
                (__ubuf__ int32_t*)group_counts_ub.GetPhyAddr(),
                (__ubuf__ int32_t*)selected_experts_ub.GetPhyAddr(),
                (__ubuf__ int32_t*)scratch_counts_ub.GetPhyAddr(),
                (__ubuf__ int32_t*)scratch_experts_ub.GetPhyAddr(),
                logicalExperts,
                B,
                local_expert_begin,
                local_expert_end,
                prefetch_thread_count);
        }

        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<BuildReplicaMapSimt>(dim3(static_cast<uint32_t>(prefetch_thread_count)),
            (__ubuf__ int32_t*)group_counts_ub.GetPhyAddr(),
            (__ubuf__ int32_t*)selected_experts_ub.GetPhyAddr(),
            (__ubuf__ int32_t*)scratch_counts_ub.GetPhyAddr(),
            mapping, expert_offsets, logicalExperts, E, epn, d, prefetch_thread_count);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        int status = scratch_counts_ub.GetValue(1) ? -1 :
                           (scratch_counts_ub.GetValue(0) ? 1 : 0);

        // The selector moves picked counts to the trailing slots. Summing both
        // ranges retains the per-destination capacity check before dispatch.
        int64_t received = 0;
        for (int e = 0; e < logicalExperts + epn; ++e)
            received += group_counts_ub.GetValue(e);
        if (received > capacity) status = -2;
        if (status < 0) placementFailure = status;
        WriteGmByPassDCache(base + ws.status + (capture ? MegaMoeBalance::kRankTimerInts : 0) + d, status);
    }
    CleanAndFencePlannerCache();
    RANK_STAMP(REPLICA_MAP);
    // Destination mapping uses lanes [0,R). Give independent source quotas
    // to the remaining AIVs so they can execute while mapping is still running.
    auto buildSourceQuota = [&](int first, int count) __aicore__ {
        if (R == 32 && epn == 8 && count == 8 && proportional && !locality_quota) {
            auto scratch = resource.ubBuf.template GetBufferByByte<int32_t>(0);
            asc_vf_call<BuildEp32ProportionalBoundaries>(
                dim3(256), tpe_all, base + ws.alloc, alloc_cumsum,
                (__ubuf__ int32_t*)scratch.GetPhyAddr(), first, rank);
            return;
        }
        if (locality_quota) {
            if (R <= MegaMoeBalance::kMoonEpWorld) {
                asc_vf_call<BuildLocalitySourceQuotaBoundaries<MegaMoeBalance::kMoonEpWorld>>(
                    dim3(32), tpe_all, base + ws.alloc, alloc_cumsum, E, first, count, rank, R);
            } else {
                asc_vf_call<BuildLocalitySourceQuotaBoundaries<MegaMoeBalance::kMaxWorld>>(
                    dim3(32), tpe_all, base + ws.alloc, alloc_cumsum, E, first, count, rank, R);
            }
        } else if (R <= MegaMoeBalance::kMoonEpWorld) {
            asc_vf_call<BuildSourceQuotaBoundaries<MegaMoeBalance::kMoonEpWorld>>(
                dim3(32), tpe_all, base + ws.alloc, alloc_cumsum, E, first, count, rank, R);
        } else {
            asc_vf_call<BuildSourceQuotaBoundaries<MegaMoeBalance::kMaxWorld>>(
                dim3(32), tpe_all, base + ws.alloc, alloc_cumsum, E, first, count, rank, R);
        }
    };
    const bool useSourceQuota = proportional || locality_quota;
    if (useSourceQuota && core_num > R) {
        const int quota_workers = matrix_plan.parallel ? matrix_plan.quota_workers : core_num - R;
        if (core_idx >= R && core_idx < R + quota_workers) {
            const int quota_lane = core_idx - R;
            const auto slice = MegaMoeBalance::SourceQuotaSlice(logicalExperts, quota_workers, quota_lane);
            const int first = slice.first;
            const int count = slice.count;
            if (count > 0) {
                if (R == 8 && count <= 4 && !locality_quota) {
                    auto quota_sources = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                    auto quota_allocation = resource.ubBuf.template GetBufferByByte<int32_t>(256);
                    auto quota_scratch = resource.ubBuf.template GetBufferByByte<int32_t>(512);
                    AscendC::DataCopyExtParams load(8, count * kInt32Bytes,
                        (E-count) * kInt32Bytes, 0, 0);
                    AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
                    AscendC::DataCopyPad(quota_sources, tpe_all_gm[first], load, pad);
                    AscendC::DataCopyPad(quota_allocation, alloc_gm[first], load, pad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    asc_vf_call<BuildSourceQuotaBoundariesCooperative>(dim3(32),
                        (__ubuf__ int32_t*)quota_sources.GetPhyAddr(),
                        (__ubuf__ int32_t*)quota_allocation.GetPhyAddr(),
                        (__ubuf__ int32_t*)quota_scratch.GetPhyAddr(), alloc_cumsum, first, count, rank);
                } else {
                    buildSourceQuota(first, count);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            }
        }
    } else {
        for (int owner = core_idx; useSourceQuota && owner < R; owner += core_num) {
            buildSourceQuota(owner * epn, epn);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        }
    }
    if (useSourceQuota) CleanAndFencePlannerCache();
    RANK_STAMP(SOURCE_QUOTA);
    const bool token_prepare = !matrix_plan.parallel || core_idx >= matrix_plan.token_begin;
    int source_begin = tpe_begin, source_end = tpe_end;
    if (matrix_plan.parallel && token_prepare) {
        PartitionExpertBlocks(E, matrix_plan.token_workers, core_idx - matrix_plan.token_begin,
            source_begin, source_end);
    }
    if (token_prepare) {
        if (rank == 0 && matrix_plan.parallel) {
            FillContiguousGm(tpe_prefix_gm, work_ub, source_begin, source_end - source_begin, 0, 0, 1);
        } else if (rank == 0) {
            FillContiguousGm(
                tpe_prefix_gm,
                work_ub,
                0,
                E,
                0,
                core_idx,
                core_num);
        } else {
            constexpr int32_t kTpePrefixMatrixOffsetBytes = kTpeReduceRegRowBytes;
            const int32_t tpe_prefix_row_bytes = IntMin(
                kTpeReduceRegRowBytes,
                ((kPlanningUbSizeBytes - kTpePrefixMatrixOffsetBytes) / R / 32) * 32);
            const int32_t tpe_prefix_tile_elems = tpe_prefix_row_bytes / kInt32Bytes;
            AscendC::LocalTensor<int32_t> tpe_prefix_matrix_ub = resource.ubBuf.template GetBufferByByte<int32_t>(
                static_cast<uint32_t>(kTpePrefixMatrixOffsetBytes));
            AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            for (int32_t base = source_begin;
                 base < source_end;
                 base += tpe_prefix_tile_elems) {
                const int32_t len =
                    IntMin(tpe_prefix_tile_elems, source_end - base);
                const int32_t aligned_row_bytes =
                    AlignUpBytes(len * kInt32Bytes, 32);
                AscendC::DataCopyExtParams matrix_copy_params(
                    static_cast<uint16_t>(rank),
                    static_cast<uint32_t>(len * kInt32Bytes),
                    static_cast<uint32_t>((E - len) * kInt32Bytes),
                    static_cast<uint32_t>(
                        (tpe_prefix_row_bytes - aligned_row_bytes) / 32),
                    0);
                AscendC::DataCopyExtParams output_copy_params(
                    1,
                    static_cast<uint32_t>(len * kInt32Bytes),
                    0,
                    0,
                    0);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopyPad(
                    tpe_prefix_matrix_ub,
                    tpe_all_gm[base],
                    matrix_copy_params,
                    pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                asc_vf_call<ReduceTpeRowsReg>(
                    (__ubuf__ int32_t*)work_ub.GetPhyAddr(),
                    (__ubuf__ int32_t*)tpe_prefix_matrix_ub.GetPhyAddr(),
                    static_cast<uint32_t>(rank),
                    static_cast<uint32_t>(len),
                    static_cast<uint32_t>(tpe_prefix_row_bytes / kInt32Bytes));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(
                    tpe_prefix_gm[base],
                    work_ub,
                    output_copy_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    } // token_prepare
    RANK_STAMP(SOURCE_PREFIX);
    // In the matrix schedule these consumers only need the earlier ALLOC_JOIN
    // inputs. Defer the single producer join until all token prefixes finish.
    if (!matrix_plan.parallel) AscendC::SyncAll<true>();
    RANK_STAMP(PREFIX_JOIN);

    // Split 32-byte-aligned expert columns across AIV cores. If an expert row
    // itself is not 32-byte aligned, keep one worker so two MTE3 writers cannot
    // touch the same GM cache line at a row boundary.
    const int32_t cursor_expert_block_count = (E + 7) / 8;
    const int32_t cursor_worker_num = matrix_plan.parallel ? matrix_plan.token_workers :
        (E % 8 == 0 ? IntMin(route_core_num, cursor_expert_block_count) : 1);
    const int cursor_lane = matrix_plan.parallel ? core_idx - matrix_plan.token_begin : core_idx;
    const bool cursor_active = cursor_lane >= 0 && cursor_lane < cursor_worker_num;
    int cursor_expert_begin = 0, cursor_expert_end = 0;
    if (cursor_active) PartitionExpertBlocks(E, cursor_worker_num, cursor_lane,
        cursor_expert_begin, cursor_expert_end);
    const int cursor_expert_count = cursor_expert_end - cursor_expert_begin;

    // No expert-major total/carry is needed for relative cursors. Preserve
    // mark names for trace compatibility, but no total pass or barrier remains.
    RANK_STAMP(CURSOR_TOTAL);
    RANK_STAMP(TOTAL_JOIN);
    if (cursor_active) {
        const int max_row_bytes = (kPlanningUbSizeBytes / route_core_num / 32) * 32;
        const int tile_elems = IntMin(cursor_expert_count, max_row_bytes / kInt32Bytes);
        const int row_bytes = AlignUpBytes(tile_elems * kInt32Bytes, 32);
        auto matrix = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        for (int first = cursor_expert_begin; first < cursor_expert_end; first += tile_elems) {
            const int len = IntMin(tile_elems, cursor_expert_end - first);
            const int active_bytes = len * kInt32Bytes;
            const int aligned_bytes = AlignUpBytes(active_bytes, 32);
            AscendC::DataCopyExtParams load(static_cast<uint16_t>(route_core_num),
                static_cast<uint32_t>(active_bytes), static_cast<uint32_t>((E-len)*kInt32Bytes),
                static_cast<uint32_t>((row_bytes-aligned_bytes)/32), 0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::DataCopyPad(matrix, core_expert_counts_gm[first], load, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            const int threads = IntMin(kCoreCursorSimtMaxThreads, ((len + 31) / 32) * 32);
            asc_vf_call<BuildCoreExpertRelativeCursorsSimt>(dim3(static_cast<uint32_t>(threads)),
                (__ubuf__ int32_t*)matrix.GetPhyAddr(), route_core_num, len, row_bytes / kInt32Bytes, threads);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyExtParams store(static_cast<uint16_t>(route_core_num),
                static_cast<uint32_t>(active_bytes), static_cast<uint32_t>((row_bytes-aligned_bytes)/32),
                static_cast<uint32_t>((E-len)*kInt32Bytes), 0);
            AscendC::DataCopyPad(core_expert_counts_gm[first], matrix, store);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    RANK_STAMP(CURSOR_PREFIX);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<true>();
    RANK_STAMP(CURSOR_JOIN);
    const int32_t expert_row_bytes = AlignUpBytes(E * kInt32Bytes, 32);
    AscendC::LocalTensor<int32_t> expert_ordinal_ub =
        resource.ubBuf.template GetBufferByByte<int32_t>(0);
    if (core_idx < route_core_num) {
        static_assert((kFillTileElems * kInt32Bytes) % 32 == 0);
        constexpr int32_t kOrdinalScratchBytes =
            kFillTileElems * kInt32Bytes;
        AscendC::LocalTensor<int32_t> current_core_count_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(
                static_cast<uint32_t>(expert_row_bytes));
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t base = 0; base < E; base += kFillTileElems) {
            const int32_t len = IntMin(kFillTileElems, E - base);
            AscendC::DataCopyExtParams copy_params(
                1,
                static_cast<uint32_t>(len * kInt32Bytes),
                0,
                0,
                0);
            AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
            AscendC::DataCopyPad(
                expert_ordinal_ub[base],
                tpe_prefix_gm[base],
                copy_params,
                pad_params);
            AscendC::DataCopyPad(
                current_core_count_ub,
                core_expert_counts_gm[core_idx * E + base],
                copy_params,
                pad_params);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Add(
                expert_ordinal_ub[base],
                expert_ordinal_ub[base],
                current_core_count_ub,
                len);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        DstUbLayout dst_layout{};
        InitDstUbLayout(R, E, expert_row_bytes, dst_layout);
        AscendC::LocalTensor<int32_t> dst_tile_ub =
            resource.ubBuf.template GetBufferByByte<int32_t>(
                static_cast<uint32_t>(dst_layout.dst_tile_offset));

        if (dst_layout.use_simt) {
            AscendC::LocalTensor<int32_t> alloc_cumsum_lookup_ub =
                resource.ubBuf.template GetBufferByByte<int32_t>(
                    static_cast<uint32_t>(dst_layout.lookup_offset));
            AscendC::LocalTensor<int32_t> expert_offsets_lookup_ub =
                resource.ubBuf.template GetBufferByByte<int32_t>(
                    static_cast<uint32_t>(
                        dst_layout.lookup_offset +
                        dst_layout.lookup_table_bytes));
            {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyExtParams copy_params(
                    1,
                    static_cast<uint32_t>(
                        dst_layout.lookup_table_elems * kInt32Bytes),
                    0,
                    0,
                    0);
                AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
                AscendC::DataCopyPad(alloc_cumsum_lookup_ub, alloc_cumsum_gm[0], copy_params, pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            }
            {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyExtParams copy_params(
                    1,
                    static_cast<uint32_t>(
                        dst_layout.lookup_table_elems * kInt32Bytes),
                    0,
                    0,
                    0);
                AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
                AscendC::DataCopyPad(expert_offsets_lookup_ub, expert_offsets_gm[0], copy_params, pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            }
            {
                AscendC::LocalTensor<int32_t> dst_simt_context_ub =
                    resource.ubBuf.template GetBufferByByte<int32_t>(
                        static_cast<uint32_t>(dst_layout.context_offset));
                AscendC::LocalTensor<int32_t> dst_simt_topk_ub =
                    resource.ubBuf.template GetBufferByByte<int32_t>(
                        static_cast<uint32_t>(dst_layout.simt_topk_offset));
                AscendC::LocalTensor<int32_t> dst_simt_hist_ub =
                    resource.ubBuf.template GetBufferByByte<int32_t>(
                        static_cast<uint32_t>(dst_layout.simt_hist_offset));

                dst_simt_context_ub.SetValue(
                    kDstSimtTopkOffset,
                    dst_layout.simt_topk_offset / kInt32Bytes);
                dst_simt_context_ub.SetValue(
                    kDstSimtHistOffset,
                    dst_layout.simt_hist_offset / kInt32Bytes);
                dst_simt_context_ub.SetValue(
                    kDstSimtOrdinalOffset,
                    0);
                dst_simt_context_ub.SetValue(
                    kDstSimtAllocCumsumOffset,
                    dst_layout.lookup_offset / kInt32Bytes);
                dst_simt_context_ub.SetValue(
                    kDstSimtExpertOffsetsOffset,
                    (dst_layout.lookup_offset +
                     dst_layout.lookup_table_bytes) /
                        kInt32Bytes);
                dst_simt_context_ub.SetValue(
                    kDstSimtDstOffset,
                    dst_layout.dst_tile_offset / kInt32Bytes);
                dst_simt_context_ub.SetValue(
                    kDstSimtChunkSize,
                    dst_layout.simt_chunk_size);
                dst_simt_context_ub.SetValue(
                    kDstSimtHistStride,
                    dst_layout.simt_hist_stride);
                dst_simt_context_ub.SetValue(kDstSimtRankCount, R);
                dst_simt_context_ub.SetValue(kDstSimtExpertCount, E);
                dst_simt_context_ub.SetValue(kDstSimtMaxTokensPerRank, NvS);

                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

                // MTE2 reuses dst_simt_topk_ub on every tile. Keep the next
                // load behind the preceding SIMT reader of that same buffer.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                for (int32_t base = begin; base < end; base += kFillTileElems) {
                    const int32_t len = IntMin(kFillTileElems, end - base);
                    const int32_t chunk_count =
                        (len + dst_layout.simt_chunk_size - 1) /
                        dst_layout.simt_chunk_size;
                    const int32_t hist_elems =
                        chunk_count * dst_layout.simt_hist_stride;

                    for (int32_t clear_base = 0; clear_base < hist_elems;
                         clear_base += kMaxDuplicateInt32Elems) {
                        const int32_t clear_len = IntMin(
                            kMaxDuplicateInt32Elems,
                            hist_elems - clear_base);
                        AscendC::Duplicate(
                            dst_simt_hist_ub[clear_base],
                            static_cast<int32_t>(0),
                            clear_len);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::DataCopyExtParams copy_params(
                        1,
                        static_cast<uint32_t>(len * kInt32Bytes),
                        0,
                        0,
                        0);
                    AscendC::DataCopyPadExtParams<int32_t> pad_params{false, 0, 0, 0};
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopyPad(
                        dst_simt_topk_ub,
                        topk_gm[base],
                        copy_params,
                        pad_params);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                    asc_vf_call<BuildDstTileSimt>(
                        dim3(static_cast<uint32_t>(kDstSimtMaxThreads)),
                        (__ubuf__ int32_t*)work_ub.GetPhyAddr(),
                        dst_layout.context_offset / kInt32Bytes,
                        base,
                        len);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                    const int32_t total_row =
                        (chunk_count - 1) * dst_layout.simt_hist_stride;
                    AscendC::Add(
                        expert_ordinal_ub,
                        expert_ordinal_ub,
                        dst_simt_hist_ub[total_row],
                        E);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

                    AscendC::DataCopyPad(
                        dst_gm[base],
                        dst_tile_ub,
                        copy_params);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            }
        } else {
            // Host validation guarantees that the ordinal row and both route
            // tiles fit when the complete lookup-SIMT layout does not.
            AscendC::LocalTensor<int32_t> dst_gm_simt_topk_ub =
                resource.ubBuf.template GetBufferByByte<int32_t>(
                    static_cast<uint32_t>(
                        dst_layout.gm_simt_topk_offset));

            // Drop stale reader lines after the join before direct SIMT loads.
            CleanAndFencePlannerCache();

            for (int32_t base = begin; base < end;
                 base += kFillTileElems) {
                const int32_t len = IntMin(kFillTileElems, end - base);
                AscendC::DataCopyExtParams copy_params(
                    1,
                    static_cast<uint32_t>(len * kInt32Bytes),
                    0,
                    0,
                    0);
                AscendC::DataCopyPadExtParams<int32_t> pad_params{
                    false, 0, 0, 0};
                AscendC::DataCopyPad(
                    dst_gm_simt_topk_ub,
                    topk_gm[base],
                    copy_params,
                    pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                asc_vf_call<BuildDstTileFromGmSimt>(
                    dim3(static_cast<uint32_t>(kDstSimtMaxThreads)),
                    (__ubuf__ int32_t*)dst_gm_simt_topk_ub.GetPhyAddr(),
                    (__ubuf__ int32_t*)expert_ordinal_ub.GetPhyAddr(),
                    (__ubuf__ int32_t*)dst_tile_ub.GetPhyAddr(),
                    reinterpret_cast<__gm__ int32_t*>(alloc_cumsum),
                    reinterpret_cast<__gm__ int32_t*>(expert_offsets),
                    len,
                    R,
                    E,
                    NvS);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

                AscendC::DataCopyPad(
                    dst_gm[base],
                    dst_tile_ub,
                    copy_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    RANK_STAMP(ROUTE_IDS);
    // Retire every reader before any rank can overwrite its published histogram.
    RANK_BARRIER(RETIRE_LOCAL);
    // Reject infeasible placement before any rank starts dispatch.
    if (placementFailure && trap_on_failure) trap();
#ifdef DEEPEP_MEGAMOE_TIMER
    if (capture) {
        auto* row = reinterpret_cast<__gm__ uint64_t*>(base + ws.status) + core_idx * MegaMoeBalance::kRankMarkCount;
        for (int i = 0; i < MegaMoeBalance::kRankMarkCount; ++i) WriteGmByPassDCache(row + i, cycles[i]);
    }
#endif
#undef RANK_STAMP
#undef RANK_BARRIER
#endif
}

extern "C" __attribute__((visibility("default"))) void moonep_rank_budget_do(
    uint32_t blocks, void* stream, uint8_t* ids, uint8_t* peers, uint8_t* mapped, uint8_t* slots,
    uint8_t* work, int32_t rank, int32_t world, int32_t n, int32_t home, int32_t capacity,
    uint64_t offset, bool capture, bool proportional,
    bool fixed_owner, int32_t row_ns, int32_t owner_replica_ns, int32_t worker_replica_ns,
    int32_t active_ns, int32_t uncertainty_ns, int32_t homeBudget, int32_t planner_mode, bool locality_quota, int32_t hidden,
    int32_t ffn, int32_t topk, bool fp32_dw, bool has_shared, bool use_rank_prefix, bool admit, uint64_t signature,
    uint8_t* probabilities, bool fp32, bool integrated_admission, bool trap_on_failure) {
    mega_moe_moonep_rank<<<blocks, 216 * 1024, stream>>>(ids, peers, mapped, slots, work, rank, world, n, home,
        capacity, offset, capture, proportional, fixed_owner, row_ns, owner_replica_ns, worker_replica_ns,
        active_ns, uncertainty_ns, homeBudget, planner_mode, locality_quota, hidden, ffn, topk, fp32_dw, has_shared,
        use_rank_prefix, admit, signature, probabilities, fp32, integrated_admission, trap_on_failure);
}

#include "common/mega_moe_stage_mx.hpp"

// One stream-ordered launch for W1/W2 and both scales, optionally both directions.
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void mega_moe_stage_mx_replica(
    MegaMoeImpl::StageMxArgs args)
{
#if defined(__NPU_DEVICE__)
    constexpr uint32_t chunk = MegaMoeImpl::kStageChunk;
    const uint32_t worker = get_block_idx() * get_subblockdim() + get_subblockid();
    const uint32_t workers = get_block_num() * get_subblockdim();
    PlanningResource resource;
    uint32_t slot = 0;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (uint32_t plane = 0; plane < args.count; ++plane) {
        GlobalTensor<uint8_t> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.sources[plane]));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.destinations[plane]));
        dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        for (uint64_t off = uint64_t(worker) * chunk; off < args.bytes[plane]; off += uint64_t(workers) * chunk) {
            const uint64_t left = args.bytes[plane] - off;
            const uint32_t bytes = left < chunk ? static_cast<uint32_t>(left) : chunk;
            const auto event = slot ? EVENT_ID1 : EVENT_ID0;
            auto tile = resource.ubBuf.template GetBufferByByte<uint8_t>(slot * chunk);
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            DataCopy(tile, src[off], bytes);
            SetFlag<HardEvent::MTE2_MTE3>(event);
            WaitFlag<HardEvent::MTE2_MTE3>(event);
            DataCopy(dst[off], tile, bytes);
            SetFlag<HardEvent::MTE3_MTE2>(event);
            slot ^= 1U;
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
#endif
}

extern "C" __attribute__((visibility("default"))) void stage_mx_replica_do(
    void* stream, const MegaMoeImpl::StageMxArgs* args)
{
    mega_moe_stage_mx_replica<<<MegaMoeBalance::kRankBlocks, 0, stream>>>(*args);
}
