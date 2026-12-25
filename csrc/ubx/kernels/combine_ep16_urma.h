// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <simt_api/device_warp_functions.h>
#include <shmem.h>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <ubx/kernels/combine_ep16_reduce.h>
#include <ubx/kernels/dispatch_server_dedup_magic.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <ubx/kernels/combine_ep16_codec.h>
#include <ubx/kernels/combine_ep16_layout.h>
#include <simt_api/device_atomic_functions.h>

namespace UbxCombine::Ep16::Urma {
using namespace AscendC;
constexpr uint32_t kHidden = Row::width;
static_assert(Row::payload <= kRowBytes && !EP16_FP16 && EP16_TOPK == 8);
// The second tile uses a separate pair of banks in the existing Combine window.
// In particular it cannot overwrite tile 0 notifications on slower ranks.
constexpr uint64_t kWideBase = deep_ep::kEp16CombineMemBase + (1ULL << 30U);
static_assert(Layout::BankOffset(0U) + 7U * Layout::stripeBytes + deep_ep::kEp16MaxPeerBiasBytes <= kWideBase);
static_assert(kWideBase + deep_ep::kEp16CombineUrmaBytes <= Layout::BankOffset(1U));
// One compression helper for each native sender. The row-count
// prefetch and the two selection sites must agree on the producer set.
__aicore__ inline constexpr bool IsDirectHelper(uint32_t core)
{
    return WaveCodec::compress && (core == 9U || core - 42U < 6U);
}
// Core 9 is free only on the local-index path. One producer per native SQ,
// but the sole SQ owner remains the original sender.
__aicore__ inline constexpr uint32_t HelperSender(uint32_t core)
{
    return core == 9U ? 6U : core - 42U;
}
// Two writers per Clos peer split both offloaded DIRECT waves.
__aicore__ inline bool IsRoceWriter(uint32_t core)
{
    return core >= 48U;
}
constexpr uint32_t kFirstNic = 3U;
constexpr uint32_t kSecondNic = kMaxWaves - 2U;
template <class T>
__aicore__ inline GlobalTensor<T> Gm(uint64_t address, bool bypassL2 = true)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    if (bypassL2) t.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    return t;
}
template <HardEvent E>
__aicore__ inline void Fence(event_t ev = EVENT_ID6)
{
    SetFlag<E>(ev);
    WaitFlag<E>(ev);
}
template <class T>
__aicore__ inline void ReadGm(LocalTensor<T> dst, uint64_t src, uint32_t bytes)
{
    Fence<HardEvent::S_MTE2>(EVENT_ID6);
    DataCopy(dst, Gm<T>(src), bytes / sizeof(T));
    Fence<HardEvent::MTE2_S>(EVENT_ID6);
}
__aicore__ inline void WriteMarker(LocalTensor<uint64_t> scratch, uint64_t dst, uint64_t epoch)
{
    for (uint32_t i = 0; i < 4U; ++i) scratch.SetValue(i, epoch);
    Fence<HardEvent::S_MTE3>(EVENT_ID6);
    DataCopy(Gm<uint64_t>(dst, true), scratch, 4U);
    Fence<HardEvent::MTE3_S>(EVENT_ID6);
}
// One warp buckets a directory slice per lane, preserving reducer order.
static_assert(kReducers == 32U && kScanCompactStride == 32U && kMaxWaves == 8U && kWaveTokens == 64U);
__simt_vf__ __launch_bounds__(32) inline void BucketOwner(__ubuf__ const uint16_t* counts,
                                                          __ubuf__ const uint32_t* compact, __ubuf__ uint32_t* out,
                                                          __ubuf__ uint32_t* sizes, uint32_t owner)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t n = counts[lane * 32U + owner];
    if (asc_ballot(n > kScanCompactStride)) {
        if (lane == 0U) sizes[0] = 0xFFFFFFFFU;
        return;
    }
    const auto* src = compact + lane * kScanCompactStride;
    // Four 16-bit counters per register. A valid owner has at most 512 * 8 rows.
    uint64_t lo = 0, hi = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t w = (src[i] >> 9U) & 7U;
        const uint64_t unit = 1ULL << (16U * (w & 3U));
        lo += w < 4U ? unit : 0ULL;
        hi += w < 4U ? 0ULL : unit;
    }
    uint64_t scanLo = lo, scanHi = hi;
    for (uint32_t d = 1U; d < 32U; d <<= 1U) {
        const uint64_t a = asc_shfl_up(scanLo, d, 32);
        const uint64_t b = asc_shfl_up(scanHi, d, 32);
        if (lane >= d) {
            scanLo += a;
            scanHi += b;
        }
    }
    const uint64_t allLo = asc_shfl(scanLo, 31, 32);
    const uint64_t allHi = asc_shfl(scanHi, 31, 32);
    if (lane < 8U) sizes[lane] = uint32_t(((lane < 4U ? allLo : allHi) >> (16U * (lane & 3U))) & 65535ULL);
    // Exclusive wave base + number of entries of that wave on earlier lanes.
    // Multiplication by [1,1,1,0] sums the preceding fields modulo 2^64.
    constexpr uint64_t ones = 0x0001000100010001ULL;
    constexpr uint64_t prior = ones - 1ULL;
    uint64_t posLo = allLo * prior + (scanLo - lo);
    uint64_t posHi = allHi * prior + ((allLo * ones) >> 48U) * ones + (scanHi - hi);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t packed = src[i];
        const uint32_t w = (packed >> 9U) & 7U;
        const uint32_t shift = 16U * (w & 3U);
        out[((w < 4U ? posLo : posHi) >> shift) & 65535ULL] = packed;
        const uint64_t unit = 1ULL << shift;
        posLo += w < 4U ? unit : 0ULL;
        posHi += w < 4U ? 0ULL : unit;
    }
}
// Eight warps read disjoint contiguous slices of the original route triples.
// The two RoCE writers for each peer select complementary halves of each
// wave each, counting the full peer and D3 to match the sender's fallback.
constexpr uint32_t kSliceRows = 640U;
static_assert(kMaxWaves == 8U && kSlots == 8U && kWaveTokens == 64U);
// Both writers scan once. A 32-token slice owns exactly four 64-bit
// format words. Counts include the other slice for the native fallback.
static_assert(kSecondNic == 6U);
__simt_vf__ __launch_bounds__(256) inline void SelectOrderedRows(__ubuf__ const uint32_t* routes,
                                                                 __ubuf__ uint32_t* slices, __ubuf__ uint32_t* out,
                                                                 __ubuf__ uint32_t* sizes, uint32_t peer, uint32_t rows,
                                                                 uint32_t half)
{
    const uint32_t warp = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const uint32_t span = ((rows + 255U) >> 8U) * 32U;
    uint32_t total = 0, both = 0, mine = 0;
    for (uint32_t off = 0; off < span; off += 32U) {
        const uint32_t i = warp * span + off + lane;
        const uint32_t owner = i < rows ? routes[3U * i] : kRanks;
        const uint32_t t = i < rows ? routes[3U * i + 1U] : 0U;
        const uint32_t a = asc_ballot(owner == peer && (t >> 6U) == kFirstNic);
        const uint32_t b = asc_ballot(owner == peer && (t >> 6U) == kSecondNic);
        const uint32_t selected = asc_ballot(((t >> 5U) & 1U) == half);
        total += __popc(asc_ballot((owner & ~8U) == (peer & ~8U)));
        both += __popc(a) + (__popc(b) << 16U);
        if ((((a | b) & selected) >> lane) & 1U) {
            const bool later = (t >> 6U) == kSecondNic;
            const uint32_t prior = ((later ? b : a) & selected) & ((1U << lane) - 1U);
            const uint32_t pos = (later ? mine >> 16U : mine & 65535U) + __popc(prior);
            slices[(8U * uint32_t(later) + warp) * kSliceRows + pos] = (i << 12U) | (t << 3U) | routes[3U * i + 2U];
        }
        mine += __popc(a & selected) + (__popc(b & selected) << 16U);
    }
    if (!lane) {
        sizes[16U + warp] = total;
        sizes[24U + warp] = both;
        sizes[32U + warp] = mine;
    }
    asc_threadfence();
    asc_syncthreads();
    uint32_t matched = 0, counts = 0, owned = 0, prefix = 0;
#pragma unroll
    for (uint32_t j = 0; j < 8U; ++j) {
        matched += sizes[16U + j];
        counts += sizes[24U + j];
        owned += sizes[32U + j];
        prefix += j < warp ? sizes[32U + j] : 0U;
    }
    const uint32_t offset = half ? counts - owned : 0U;
    if (!threadIdx.x) {
        sizes[0] = matched;
        sizes[1] = counts;
        sizes[2] = owned;
        sizes[3] = offset;
    }
#pragma unroll
    for (uint32_t w = 0; w < 2U; ++w) {
        const uint32_t shift = w * 16U;
        if (((counts >> shift) & 65535U) > kWaveTokens) continue;
        const uint32_t dst = w * kWaveTokens + (((offset + prefix) >> shift) & 65535U);
        for (uint32_t j = lane; j < ((mine >> shift) & 65535U); j += 32U)
            out[dst + j] = slices[(8U * w + warp) * kSliceRows + j];
    }
}
// Each reducer owns token % 32 on both planes. Row+1 leaves zero for inbox inputs.
__simt_vf__ __launch_bounds__(256) inline void IndexLocalRows(__ubuf__ const uint32_t* routes, __ubuf__ uint16_t* index,
                                                              uint32_t rank, uint32_t lane, uint32_t rows)
{
    for (uint32_t i = threadIdx.x; i < rows; i += 256U) {
        const uint32_t owner = routes[3U * i];
        const uint32_t t = routes[3U * i + 1U];
        if ((owner & ~8U) == (rank & ~8U) && t % kReducers == lane) {
            const uint32_t plane = uint32_t(owner == rank) * (kMaxTokens / kReducers);
            index[(plane + t / kReducers) * kSlots + routes[3U * i + 2U]] = uint16_t(i + 1U);
        }
    }
}
// A valid route has a unique (owner, token, K) even if experts repeat.
// Store row+1 in a private 16 KiB index. Zero denotes a masked-out slot.
__simt_vf__ __launch_bounds__(256) inline void IndexPeerSlots(__ubuf__ const uint32_t* routes, __ubuf__ uint16_t* index,
                                                              __ubuf__ uint32_t* out, __ubuf__ uint32_t* sizes,
                                                              uint32_t peer, uint32_t rows)
{
    constexpr uint32_t slots = kWaveTokens * kSlots;
    for (uint32_t i = threadIdx.x; i < rows; i += 256U) {
        const uint32_t owner = routes[3U * i];
        if ((owner & ~8U) == (peer & ~8U)) {
            const uint32_t t = routes[3U * i + 1U];
            const uint32_t k = routes[3U * i + 2U];
            const uint32_t b = 2U * (t / kWaveTokens) + uint32_t(owner == peer);
            index[b * slots + (t % kWaveTokens) * kSlots + k] = uint16_t(i + 1U);
        }
    }
    asc_threadfence();
    asc_syncthreads();
    // One warp per wave. Only the order within one bucket changes.
    const uint32_t w = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t before = (1U << lane) - 1U;
    const uint32_t start = 2U * w * slots;
    uint32_t n = 0U, m = 0U;
#pragma unroll 4
    for (uint32_t off = 0; off < slots; off += 32U) {
        const uint32_t pos = off + lane;
        const uint32_t r = index[start + pos];
        const uint32_t d = index[start + slots + pos];
        const uint32_t rm = asc_ballot(r != 0U);
        const uint32_t dm = asc_ballot(d != 0U);
        const uint32_t dest = w * slots + pos;
        if (r) out[start + n + __popc(rm & before)] = ((r - 1U) << 12U) | dest;
        if (d) out[start + slots + m + __popc(dm & before)] = ((d - 1U) << 12U) | dest;
        n += __popc(rm);
        m += __popc(dm);
    }
    if (lane == 0U) sizes[w] = n | (m << 16U);
}
// For a single tile, lane j keeps the running length for owner j. A
// rank selection mask and a prefix within each group of 32 preserve row
// order even if every row targets one owner. Inactive lanes still vote.
static_assert(kRanks == 16U && kScanChunkRows == 256U);
__simt_vf__ __launch_bounds__(32) inline void PartitionRoutes(__ubuf__ const int32_t* routes, __ubuf__ uint32_t* out,
                                                              __ubuf__ uint16_t* counts, uint32_t first, uint32_t rows)
{
    const uint32_t lane = threadIdx.x;
    uint32_t running = 0U;
    for (uint32_t off = 0U; off < rows; off += 32U) {
        const uint32_t i = off + lane;
        const uint32_t owner = i < rows ? uint32_t(routes[3U * i]) : 0U;
        uint32_t mask = asc_ballot(i < rows);
        for (uint32_t bit = 1U; bit < kRanks; bit <<= 1U) {
            const uint32_t set = asc_ballot((owner & bit) != 0U);
            mask &= (lane & bit) ? set : ~set;
        }
        const uint32_t matching = asc_shfl(mask, int32_t(owner), 32);
        const uint32_t start = asc_shfl(running, int32_t(owner), 32);
        if (i < rows) {
            const uint32_t index = start + __popc(matching & ((1U << lane) - 1U));
            const uint32_t token = uint32_t(routes[3U * i + 1U]);
            const uint32_t slot = uint32_t(routes[3U * i + 2U]);
            out[owner * kScanChunkRows + index] = ((first + i) << 12U) | (token << 3U) | slot;
        }
        running += __popc(mask);
    }
    if (lane < kRanks) counts[lane] = uint16_t(running);
    // The epoch replaces this temporary mask before publication.
    const uint32_t wide = asc_ballot(lane < kRanks && running > kScanCompactStride);
    if (lane == 0U) counts[kRanks] = uint16_t(wide);
}
// A single snapshot supplies both the stager and sender offsets. Neither
// 16-bit sum can carry into the other (at most 512 tokens x 8 slots).
static_assert(kMaxTokens * kSlots < 65535U);
__simt_vf__ __launch_bounds__(32) inline void ReadDirectory(__ubuf__ const uint64_t* meta, __ubuf__ uint32_t* totals,
                                                            uint64_t epoch, uint32_t peer)
{
    const uint32_t lane = threadIdx.x;
    if (asc_ballot(meta[lane * 8U + 4U] < epoch)) {
        if (lane == 0U) totals[0] = 0xFFFFFFFFU;
        return;
    }
    auto* row = reinterpret_cast<__ubuf__ const uint16_t*>(meta) + lane * 32U;
    uint32_t packed = uint32_t(row[peer]) | (uint32_t(row[peer ^ 8U]) << 16U);
    for (uint32_t d = 1U; d < 32U; d <<= 1U) {
        const uint32_t prior = asc_shfl_up(packed, d, 32);
        if (lane >= d) packed += prior;
    }
    if (lane == 31U) totals[0] = packed;
}

// One SQ owner per native peer or subtotal stream. The public aggregate
// API requires 64 bytes of UB per operation, including the final submit.
constexpr uint32_t kBatchOpBytes = 64U;
inline constexpr aclshmemx_udma_op_config_t kRoDefer{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
static_assert(kWaveTokens == 64U && kSlots == 8U);

template <bool Helper>
__simt_vf__ __launch_bounds__(32) inline void MarkJoinedRows(__ubuf__ const uint32_t* rows,
                                                             __ubuf__ const uint16_t* lengths, __ubuf__ uint32_t* bits,
                                                             uint32_t n, uint64_t epoch, uint64_t good)
{
    const uint32_t lane = threadIdx.x;
    bool fits;
    if constexpr (Helper) {
        // Keep the packed subset in joined storage even when raw rows remain.
        fits = good != 0ULL;
    } else {
        const auto lo = asc_ballot(lane < n && lengths[16U * lane] > WaveCodec::wireBytes - WaveCodec::body);
        const auto hi =
            asc_ballot(lane + 32U < n && lengths[16U * (lane + 32U)] > WaveCodec::wireBytes - WaveCodec::body);
        fits = !(lo | hi);
    }
    auto* meta = reinterpret_cast<__ubuf__ uint64_t*>(bits - 8U);
    if (lane < 4U) meta[lane] = lane == 0U ? epoch : uint64_t(lane == 1U && fits);
    for (uint32_t i = lane; i < n; i += 32U) {
        if constexpr (Helper) {
            if (((good >> i) & 1ULL) == 0ULL) continue;
        }
        const uint32_t bit = rows[i] & 511U;
        asc_atomic_or(bits + (bit >> 5U), 1U << (bit & 31U));
    }
}

__simt_vf__ __launch_bounds__(32) inline void ActiveSubtotals(__ubuf__ const uint32_t* ids, __ubuf__ uint64_t* mask,
                                                              uint32_t first, uint32_t n)
{
    const uint32_t lane = threadIdx.x;
    bool a = false, b = false;
#pragma unroll
    for (uint32_t k = 0; k < kSlots; ++k) {
        a |= lane < n && ids[16U * lane + 2U * k] - first < EP16_EXPERTS / 2U;
        b |= lane + 32U < n && ids[16U * (lane + 32U) + 2U * k] - first < EP16_EXPERTS / 2U;
    }
    const uint32_t lo = asc_ballot(a);
    const uint32_t hi = asc_ballot(b);
    if (!lane) *mask = (uint64_t(hi) << 32U) | lo;
}

__simt_vf__ __launch_bounds__(32) inline void ReplicateSubtotal(__ubuf__ uint64_t* lines, uint64_t epoch, uint64_t raw)
{
    const uint32_t start = 4U * threadIdx.x;
    lines[start] = epoch;
    lines[start + 1U] = raw;
    lines[start + 2U] = lines[start + 3U] = 0ULL;
}
// One warp per writer. Prefix popcount reconstructs the ordinal of each
// short row in slot order. RoCE rows use bit 15 and retain their inbox slots.
__simt_vf__ __launch_bounds__(256) inline void FoldJoined(__ubuf__ uint16_t* keys, __ubuf__ uint64_t* lines,
                                                          __ubuf__ const uint64_t* maps, uint64_t epoch)
{
    constexpr uint32_t writers = 7U;
    const uint32_t tid = threadIdx.x, writer = tid >> 5U, lane = tid & 31U;
    keys[tid] = 0U;
    keys[tid + 256U] = 0U;
    asc_threadfence();
    asc_syncthreads();
    if (writer < writers) {
        const auto* map = maps + writer * 12U;
        const uint32_t bits =
            lane < 16U && map[0] == epoch ? reinterpret_cast<__ubuf__ const uint32_t*>(map + 4U)[lane] : 0U;
        uint32_t prefix = __popc(bits);
#pragma unroll
        for (uint32_t d = 1U; d < 16U; d <<= 1U) {
            const uint32_t v = asc_shfl_up(prefix, d, 32);
            if (lane >= d) prefix += v;
        }
        uint32_t row = 1U + writer * kWaveTokens + prefix - __popc(bits);
        for (uint32_t x = bits; x; x &= x - 1U) {
            keys[lane * 32U + __builtin_ctz(x)] = uint16_t(0x8000U | (map[1] ? row : 0U));
            ++row;
        }
    }
    asc_threadfence();
    asc_syncthreads();
    if (tid >= kReducers) return;
    // Each reducer still polls exactly one 32 B line. Two tokens x eight
    // indices, one high bit and one compression bit per slot.
    auto* line = lines + tid * 4U;
    uint64_t flags = 0U;
#pragma unroll
    for (uint32_t halfId = 0U; halfId < 2U; ++halfId) {
        const uint32_t t = tid + halfId * kReducers;
        uint64_t bytes = 0U;
#pragma unroll
        for (uint32_t k = 0U; k < kSlots; ++k) {
            const uint32_t v = keys[t * kSlots + k];
            bytes |= uint64_t(v & 255U) << (8U * k);
            flags |= uint64_t(((v >> 8U) & 1U) | ((v >> 15U) << 16U)) << (halfId * 8U + k);
        }
        line[2U + halfId] = bytes;
    }
    line[1] = flags;
    line[0] = epoch;
}
// Compression helpers publish row-order bits. The SQ owner converts
// them to destination slots once.
__simt_vf__ __launch_bounds__(32) inline void PackFmStatus(__ubuf__ uint64_t* line, __ubuf__ const uint16_t* status,
                                                           uint32_t n, uint64_t epoch)
{
    const uint32_t i = threadIdx.x;
    const uint32_t lo = asc_ballot(i < n && status[16U * i] <= WaveCodec::wireBytes - WaveCodec::body);
    const uint32_t hi = asc_ballot(i + 32U < n && status[16U * (i + 32U)] <= WaveCodec::wireBytes - WaveCodec::body);
    if (!i) {
        line[0] = epoch;
        line[1] = (uint64_t(hi) << 32U) | lo;
        line[2] = 0;
        line[3] = 0;
    }
}

class WaveQueue {
    static constexpr uint32_t kRowsPerPut = 32U;

public:
    __aicore__ inline WaveQueue(uint64_t base, uint32_t peer, uint32_t qp, LocalTensor<uint8_t> storage)
        : base_(base), peer_(peer), qp_(qp), scratch_(reinterpret_cast<__ubuf__ uint8_t*>(storage.GetPhyAddr()))
    {
    }

    // Consecutive packed rows share a PUT. A bucket
    // that fails compression reads the original expert rows without staging.
    template <bool HasMap = false>
    __aicore__ inline void Experts(__ubuf__ const uint32_t* rows, uint32_t n, uint64_t expert, uint64_t dst,
                                   uint64_t epoch, uint64_t ready, uint64_t packedSrc = 0, uint64_t packedDst = 0,
                                   uint64_t packedMask = 0)
    {
        aclshmemx_submit_state_t batch{};
        if (HasMap && packedSrc && packedMask) {
            uint32_t dense = 0U;
            for (uint32_t i = 0; i < n;) {
                if (((packedMask >> i) & 1ULL) == 0ULL) {
                    const uint32_t key = rows[i++];
                    Append(batch, expert + uint64_t(key >> 12U) * Row::bytes,
                           dst + uint64_t(key & 4095U) * kRowBytes, Row::payload);
                    continue;
                }
                uint32_t len = 1U;
                while (i + len < n && len < kRowsPerPut && ((packedMask >> (i + len)) & 1ULL) != 0ULL) ++len;
                Append(batch, packedSrc + uint64_t(i) * WaveCodec::wireBytes,
                       packedDst + uint64_t(dense) * WaveCodec::wireBytes, len * WaveCodec::wireBytes);
                dense += len;
                i += len;
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t key = rows[i];
                Append(batch, expert + uint64_t(key >> 12U) * Row::bytes, dst + uint64_t(key & 4095U) * kRowBytes,
                       Row::payload);
            }
        }
        // SO orders the deferred puts. The format map and locally encoded
        // rows use MTE3, so finish those copies before submitting this batch.
        if constexpr (HasMap) WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
        Commit(batch, epoch, ready, sizeof(uint64_t));
    }

    __aicore__ inline void Returns(uint64_t active, uint64_t raw, uint64_t src, uint64_t dst, uint64_t delta,
                                   uint64_t maskLine, uint64_t ready)
    {
        aclshmemx_submit_state_t batch{};
        for (uint64_t todo = active; todo;) {
            const uint32_t t = __builtin_ctzll(todo);
            const uint32_t len = active == ~0ULL ? DenseRun(raw, t) : 1U;
            const bool plain = (raw >> t) & 1U;
            const uint32_t stride = plain ? Row::payload : WaveCodec::wireBytes;
            const uint64_t off = (plain ? 0ULL : delta) + uint64_t(t) * stride;
            Append(batch, src + off, dst + off, len * stride);
            todo &= ~(((1ULL << len) - 1ULL) << t);
        }
        // An empty wave still publishes its epoch and fallback bits.
        Commit(batch, maskLine, ready, kLine);
    }

    __aicore__ inline void Quiet()
    {
        aclshmemx_udma_qp_quiet(peer_, qp_);
    }

private:
    // Stop at a format change or the next contiguous group boundary.
    __aicore__ static inline uint32_t DenseRun(uint64_t raw, uint32_t token)
    {
        const uint32_t span = kRowsPerPut - (token & (kRowsPerPut - 1U));
        const uint64_t bits = raw >> token;
        return __builtin_ctzll((bits ^ (0ULL - (bits & 1ULL))) | (1ULL << span));
    }

    __aicore__ inline void Append(aclshmemx_submit_state_t& batch, uint64_t src, uint64_t dst, uint32_t bytes)
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoDefer>(reinterpret_cast<__gm__ uint8_t*>(base_ + dst),
                                                                reinterpret_cast<__gm__ uint8_t*>(src), scratch_, bytes,
                                                                peer_, qp_, EVENT_ID5, aclshmemx_defer_t(batch));
    }

    __aicore__ inline void Commit(aclshmemx_submit_state_t& batch, uint64_t src, uint64_t dst, uint32_t bytes)
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
            reinterpret_cast<__gm__ uint8_t*>(base_ + dst), reinterpret_cast<__gm__ uint8_t*>(src), scratch_, bytes,
            peer_, qp_, EVENT_ID5, aclshmemx_submit_t(batch));
    }

    uint64_t base_;
    uint32_t peer_, qp_;
    __ubuf__ uint8_t* scratch_;
};

// Each relay needs only the K bits belonging to its half, not
// the individual expert IDs. The source keeps its original ids and weights.
__simt_vf__ __launch_bounds__(32) inline void DecodeOwnerSlots(__ubuf__ const uint32_t* ids, __ubuf__ uint32_t* masks,
                                                               uint32_t rank, uint32_t ownCount, uint32_t peerCount)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t count = lane < 16U ? ownCount : peerCount;
    const uint32_t j = lane & 15U;
    if (j >= count) {
        masks[lane * 16U] = 0U;
        return;
    }
    const uint32_t ownerHalf = (rank >> 3U) ^ (lane >> 4U);
    uint32_t bits = 0;
#pragma unroll
    for (uint32_t k = 0; k < kSlots; ++k) {
        const uint32_t id = ids[lane * 16U + 2U * k];
        const uint32_t remote = uint32_t(id >= EP16_EXPERTS / 2U) ^ ownerHalf;
        bits |= uint32_t(id < EP16_EXPERTS) << (k + remote * 8U);
    }
    masks[lane * 16U] = bits;
}

class Kernel : private Mailbox {
    // Shared control UB offsets (for senders / stagers / coordinator)
    static constexpr uint32_t kMarkerUb = 0U;
    static constexpr uint32_t kStatusUb = 64U;  // up to 2048 B
    static constexpr uint32_t kBatchUb = 2560U;
    static constexpr uint32_t kPayloadUb = 4608U;     // 2 ping-pong banks * 4 * kRowBytes (<= 65536 B)
    static constexpr uint32_t kRouteTileUb = 70144U;  // compact slices
    static constexpr uint32_t kSizesUb = kRouteTileUb + kReducers * kScanCompactStride * 4U;
    static constexpr uint32_t kMatchedUb = 76288U;                      // 8192 * 4 = 32768 B
    static constexpr uint32_t kSkewUb = kMatchedUb + kMaxMatched * 4U;  // one owner on overflow
    static_assert(kSizesUb + kScanChunkRows * 4U <= kMatchedUb);
    static_assert(kMaxWaves <= kScanChunkRows);
    static constexpr uint32_t kSubtotalIdsUb = 4608U;
    static constexpr uint32_t kReturnBatchUb = kSubtotalIdsUb + kWaveTokens * 64U;
    // The largest bucket can hold all eight slots of each token. The
    // final SO ready is part of that same batch, even for an empty bucket.
    static_assert(kBatchUb + (kMaxWaveWrites + 1U) * kBatchOpBytes <= kRouteTileUb);
    static_assert(kReturnBatchUb + (kWaveTokens + 1U) * kBatchOpBytes <= kRouteTileUb);
    static_assert(kSkewUb + kMaxTokens * kSlots * 4U <= kUbBytes);
    static constexpr uint32_t kLocalRows = 5120U;
    // The two outputs occupy the low input scratch and the dedicated output row.
    static constexpr uint32_t kAccumulatorUb = 0U;                                   // kHidden * 4 (<= 16384 B)
    static constexpr uint32_t kMemberInputsUb = Layout::maxTile * 4U;                // 2 * kHidden * 2 (<= 16384 B)
    static constexpr uint32_t kSubtotalOutputUb = kMemberInputsUb + 2U * kRowBytes;  // kRowBytes (<= 8192 B)
    // Two free lines immediately before the marker hold the peer poll and immutable epoch.
    static constexpr uint32_t kReducerMarkerUb = kSubtotalOutputUb + kRowBytes + 2U * kLine;
    // Each reducer caches local and peer slot masks and FP32 weights.
    static constexpr uint32_t kRecordWords = 16U;
    static constexpr uint32_t kRecordBytes = kRecordWords * sizeof(int32_t);
    static constexpr uint32_t kLocalRoutesUb = kReducerMarkerUb + kLine;
    static constexpr uint32_t kRouteSliceBytes = ((kMaxTokens + kReducers - 1U) / kReducers) * kRecordBytes;
    static constexpr uint32_t kPeerRoutesUb = kLocalRoutesUb + kRouteSliceBytes;
    static constexpr uint32_t kScanOutputUb = 45056U;                                            // 16 * 32 * 4 = 2048 B
    static constexpr uint32_t kScanCountsUb = kScanOutputUb + kRanks * kScanCompactStride * 4U;  // 64 B
    // Live only before reduction. Share storage with the later final inputs.
    static constexpr uint32_t kPartitionUb = kScanCountsUb + 64U;
    static_assert(kPartitionUb + kRanks * kScanChunkRows * 4U <= kUbBytes);
    // The reducer's owner-scan scratch is dead before any wave can be consumed.
    static constexpr uint32_t kFinalInputsUb = kScanOutputUb;
    static constexpr uint32_t kFinalBankBytes = (kSlots + 1U) * kRowBytes;
    static constexpr uint32_t kFinalInputsEnd = kFinalInputsUb + kFinalBanks * kFinalBankBytes;
    static_assert(kPeerRoutesUb + kRouteSliceBytes <= kFinalInputsUb && kFinalInputsEnd <= kUbBytes);
    // The stager has finished partitioning before it uses this scratch.
    static constexpr uint32_t kNicUb = kSkewUb;
    static constexpr uint32_t kNicBatch = kWaveTokens + 2U;  // payload, format map, ready
    static constexpr uint32_t kNicWorkspace = 64U + kNicBatch * 128U;
    // The two submits share one QP but cannot reuse workspace until Quiet.
    static constexpr uint32_t kSecondNicUb = (kNicUb + kNicWorkspace + 511U) & ~511U;
    static constexpr uint32_t kDrainUb = kSecondNicUb + kNicWorkspace;
    static_assert(kDrainUb + 128U <= kUbBytes - 512U);
    static_assert(kNicBatch <= ACLSHMEM_ROCE_QP_AGGREGATE_MAX_OPS);
    // The stager and sender both have this owner's counts. Keep empty and
    // unusually dense waves on URMA, including their ready notifications.
    __aicore__ inline bool OffloadFirst(uint32_t peer, uint32_t rows) const
    {
        return (rank_ ^ peer) - 4U < 8 && rows && rows <= kWaveTokens;
    }
    __aicore__ inline bool OffloadSecond(uint32_t peer, uint32_t rows) const
    {
        constexpr uint32_t peers = 4U;
        return (rank_ ^ peer) - 4U < peers && rows && rows <= kWaveTokens;
    }
    template <bool Previous>
    __aicore__ inline uint32_t DirectQp(uint32_t peer) const
    {
        return 1U + (((rank_ ^ peer) - 4U) ^ (Previous ? 2U : 0U));
    }
    static constexpr uint32_t kCodecSlots = 3U;
    static constexpr uint32_t kCodecSlotBytes = kRowBytes + WaveCodec::scratch;
    static constexpr uint32_t kNicMapUb = kPayloadUb + kCodecSlots * kCodecSlotBytes;
    static constexpr uint32_t kNicMapBytes = 96U;
    static constexpr uint64_t kNicMapCtrl = 384U * 1024U;
    static constexpr uint32_t kNicControlBytes = kNicMapBytes + kLine;
    static constexpr uint32_t kNicWriters = 8U;
    static constexpr uint64_t kNicControl = kControlOffset + 408U * 1024U;
    // Two RoCE writers of one peer publish their compressed row counts here.
    // The region is after the existing producer tickets and before scan data.
    static constexpr uint64_t kRoceMeta = kControlOffset + 481U * 1024U;
    static constexpr uint32_t kRoceRowsPerPut = 2U; // keep each RoCE WQE 512B aligned by shape.
    static_assert(kNicMapUb + kNicControlBytes <= kRouteTileUb);
    static_assert(kRoceMeta + 2ULL * kMaxWaves * 4U * 2U * kLine <= kScanDataOffset);
    // A fixed stride across both policies. Slots 0..3 are indexed by
    // remote quad lane, 4..6 by the unique same-quad sender rotation.
    static constexpr uint32_t kMapStride = 7U;

    // A separate pair of map banks. Members and DIRECT can have the same
    // token and K on different owners and both can be live at the same time.
    static_assert(kControlOffset + kNicMapCtrl + 4U * kMaxWaves * kMapStride * kNicMapBytes <= kNicControl);
    static constexpr uint32_t kRelayFirst = 3U;
    __aicore__ static constexpr bool PackRelay(uint32_t w)
    {
        return w >= kRelayFirst;
    }
    static_assert(kWaveTokens == 64U);
    __aicore__ static constexpr uint64_t NicMapOffset(uint32_t bank, uint32_t wave, uint32_t producer)
    {
        return kControlOffset + kNicMapCtrl + ((bank * kMaxWaves + wave) * kMapStride + (producer & 3U)) * kNicMapBytes;
    }
    __aicore__ static constexpr uint64_t RoceMetaOffset(uint32_t bank, uint32_t wave, uint32_t peer, bool high)
    {
        return kRoceMeta + ((((uint64_t(bank) * kMaxWaves + wave) * 4U + peer) * 2U + uint32_t(high)) * kLine);
    }
    __aicore__ inline uint64_t StagePacked(GlobalTensor<uint16_t>& expert, uint32_t start, uint32_t n, uint32_t sender, uint32_t wave, bool high, __ubuf__ const uint32_t* order)
    {
        constexpr uint32_t scratch = kPayloadUb;
        auto* table = order;
        auto map = ub_[scratch + kCodecSlots * kCodecSlotBytes].ReinterpretCast<uint64_t>();
        map.SetValue(0U, epoch_);
        for (uint32_t i = 1; i < 12U; ++i) map.SetValue(i, 0ULL);
        uint64_t packedRows = 0;
        uint32_t dense = 0U;
        // Issue a second row before consuming the first vector completion.
        // A slot may be reused only after its raw or encoded store has retired.
        for (uint32_t i = 0; i <= n; ++i) {
            if (i < n) {
                const auto slot = i % kCodecSlots;
                const auto ev = static_cast<event_t>(slot);
                auto raw = ub_[scratch + slot * kCodecSlotBytes];
                if (i >= kCodecSlots) WaitFlag<HardEvent::MTE3_MTE2>(ev);
                ReadExpert(raw.ReinterpretCast<uint16_t>(), expert, table[i] >> 12U);
                Fence<HardEvent::MTE2_V>(ev);
                WaveCodec::Encode(reinterpret_cast<__ubuf__ uint8_t*>(raw.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ uint8_t*>(raw[kRowBytes].GetPhyAddr()));
                SetFlag<HardEvent::V_S>(ev);
                SetFlag<HardEvent::V_MTE3>(ev);
            }
            if (i == 0U) continue;
            const uint32_t j = i - 1U;
            const auto slot = j % kCodecSlots;
            const auto ev = static_cast<event_t>(slot);
            auto raw = ub_[scratch + slot * kCodecSlotBytes];
            auto packet = raw[kRowBytes];
            WaitFlag<HardEvent::V_S>(ev);
            const bool packed = WaveCodec::Fits(packet.ReinterpretCast<uint32_t>().GetValue(WaveCodec::body / 4U - 1U));
            const uint32_t key = table[j] & 511U;
            auto bits = map.ReinterpretCast<uint32_t>();
            const uint32_t word = 8U + (key >> 5U);
            bits.SetValue(word, bits.GetValue(word) | (uint32_t(packed) << (key & 31U)));
            packedRows |= uint64_t(packed) << j;
            WaitFlag<HardEvent::V_MTE3>(ev);
            if (packed) {
                // Keep compressed rows only in the dense source. Fallback
                // RoCE reads packed rows from this source by prefix rank.
                DataCopy(Gm<uint8_t>(base_ + DenseOffset(bank_, sender, wave, high, dense), true),
                         packet, WaveCodec::wireBytes);
                ++dense;
            } else {
                DataCopy(Gm<uint8_t>(base_ + ExpertStageOffset(bank_, sender, start + j), true),
                         raw, Row::payload);
            }
            if (j + kCodecSlots < n) SetFlag<HardEvent::MTE3_MTE2>(ev);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        return packedRows;
    }


    __aicore__ inline uint32_t SliceQp(uint32_t peer) const
    {
        return core_ & 1U ? DirectQp<true>(peer) : DirectQp<false>(peer);
    }

    template <bool Later, bool Split>
    __aicore__ inline void PostDirect(GlobalTensor<uint16_t>& expert, uint32_t peer, uint32_t qp, uint32_t sender,
                                      uint32_t start, uint32_t n)
    {
        const uint32_t wave = Later ? kSecondNic : kFirstNic;
        const bool high = Split && (core_ & 1U);
        auto* rows = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr()) + start;
        auto* order = reinterpret_cast<__ubuf__ const uint32_t*>(rows);
        if (Split && n > 1U) {
            bool sorted = true;
            for (uint32_t i = 1; i < n; ++i) {
                if ((rows[i - 1U] & 511U) > (rows[i] & 511U)) {
                    sorted = false;
                    break;
                }
            }
            if (!sorted) {
                // Stable 9-bit radix sort keeps row order deterministic without
                // a route-dependent O(n^2) insertion-sort worst case.
                uint32_t tmp[kWaveTokens];
                uint16_t count[32];
                for (uint32_t b = 0; b < 16U; ++b) count[b] = 0U;
                for (uint32_t i = 0; i < n; ++i) ++count[rows[i] & 15U];
                uint32_t pos = 0U;
                for (uint32_t b = 0; b < 16U; ++b) {
                    const uint32_t c = count[b];
                    count[b] = static_cast<uint16_t>(pos);
                    pos += c;
                }
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t v = rows[i];
                    tmp[count[v & 15U]++] = v;
                }
                for (uint32_t b = 0; b < 32U; ++b) count[b] = 0U;
                for (uint32_t i = 0; i < n; ++i) ++count[(tmp[i] >> 4U) & 31U];
                pos = 0U;
                for (uint32_t b = 0; b < 32U; ++b) {
                    const uint32_t c = count[b];
                    count[b] = static_cast<uint16_t>(pos);
                    pos += c;
                }
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t v = tmp[i];
                    rows[count[(v >> 4U) & 31U]++] = v;
                }
            }
            order = reinterpret_cast<__ubuf__ const uint32_t*>(rows);
        }
        const uint64_t packed = StagePacked(expert, start, n, sender, wave, high, rows);
        const uint32_t pair = sender - 3U;
        const uint32_t selfPacked = __popc(uint32_t(packed)) + __popc(uint32_t(packed >> 32U));
        const bool selfAll = selfPacked == n;
        const uint32_t localMinKey = n ? (order[0] & 511U) : 0U;
        const uint32_t localMaxKey = n ? (order[n - 1U] & 511U) : 0U;
        auto meta = ub_[kNicMapUb + kNicMapBytes].ReinterpretCast<uint64_t>();
        const uint32_t packedN = __popc(uint32_t(packed)) + __popc(uint32_t(packed >> 32U));
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(ub_[Later ? kSecondNicUb : kNicUb].GetPhyAddr());
        aclshmemx_submit_state_t state{};
        if (Split) {
            meta.SetValue(0U, epoch_);
            meta.SetValue(1U, packed);
            meta.SetValue(2U, uint64_t(n) | (uint64_t(selfAll) << 32U));
            meta.SetValue(3U, uint64_t(localMinKey) | (uint64_t(localMaxKey) << 16U));
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(base_ + RoceMetaOffset(bank_, wave, pair, high), true), meta, 4U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            const bool otherHigh = !high;
            do {
                ReadGm(meta, base_ + RoceMetaOffset(bank_, wave, pair, otherHigh), kLine);
            } while (meta.GetValue(0U) != epoch_);
        }
        const uint32_t lowN = Split ? (high ? uint32_t(meta.GetValue(2U)) : n) : 0U;
        const uint32_t highN = Split ? (high ? n : uint32_t(meta.GetValue(2U))) : 0U;
        const uint32_t otherMinKey = Split ? uint32_t(meta.GetValue(3U) & 0xFFFFULL) : 0U;
        const uint32_t otherMaxKey = Split ? uint32_t(meta.GetValue(3U) >> 16U) : 0U;
        const bool otherEmpty = high ? (lowN == 0U) : (highN == 0U);
        const bool rangesOrdered =
            !Split || !n || otherEmpty ||
            ((high && otherMaxKey < localMinKey) || (!high && localMaxKey < otherMinKey));
        const uint64_t otherPacked = Split ? meta.GetValue(1U) : 0ULL;
        const uint32_t otherPackedN = __popc(uint32_t(otherPacked)) + __popc(uint32_t(otherPacked >> 32U));
        const bool joined = Split && lowN + highN <= kWaveTokens && rangesOrdered &&
                            (packedN + otherPackedN) != 0U;
        auto joinMap = ub_[kNicMapUb].ReinterpretCast<uint64_t>();
        auto words = reinterpret_cast<__ubuf__ uint32_t*>(joinMap.GetPhyAddr()) + 8U;
        if (Split) {
            Duplicate(joinMap.ReinterpretCast<uint32_t>()[8U], 0U, 16U);
            joinMap.SetValue(0U, epoch_);
            joinMap.SetValue(1U, 0ULL);
            if (joined) {
                auto* status =
                    reinterpret_cast<__ubuf__ uint16_t*>(ub_[kDirectMapUb + kNicMapBytes + kLine].GetPhyAddr());
                asc_vf_call<MarkJoinedRows<true>>(dim3(32), order, status, words, n, epoch_, packed);
            }
            Fence<HardEvent::V_S>(EVENT_ID6);
        }
        const uint32_t skip = high ? 64U : 0U;
        const uint32_t bytes = Split ? (high ? 32U : 64U) : kNicMapBytes;
        const uint32_t line = high ? 8U + (rank_ & 3U) : (rank_ & 7U);
        const uint64_t ready = Split && !high ? ~epoch_ : epoch_;
        // Each writer keeps both wave sources immutable until its SQ drains.
        const uint32_t writer = core_ - (kCores - kNicWriters);
        const uint64_t ctrl =
            base_ + kNicControl + ((bank_ * 2U + uint32_t(Later)) * kNicWriters + writer) * kNicControlBytes;
        auto map = ub_[kNicMapUb].ReinterpretCast<uint64_t>();
        if (joined && !high && (packedN + otherPackedN) != 0U) map.SetValue(1U, 1ULL);
        auto fragment = ub_[kNicMapUb + skip].ReinterpretCast<uint64_t>();
#pragma unroll
        for (uint32_t j = 0; j < kLine / sizeof(uint64_t); ++j) fragment.SetValue(bytes / sizeof(uint64_t) + j, ready);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(ctrl, true), fragment, (bytes + kLine) / sizeof(uint64_t));

        if (joined) {
            const uint64_t packedSrc = base_ + DenseOffset(bank_, sender, wave, high, 0U);
            const uint64_t packedDst = base_ + JoinedOffset(bank_, wave, (rank_ & 3U) * kWaveTokens);
            const uint64_t remoteOff = high ? uint64_t(otherPackedN) * WaveCodec::wireBytes : 0ULL;
            for (uint32_t j = 0; j < packedN; j += kRoceRowsPerPut) {
                const uint32_t len = packedN - j < kRoceRowsPerPut ? packedN - j : kRoceRowsPerPut;
                aclshmemx_roce_qp_put_nbi(
                    reinterpret_cast<__gm__ uint8_t*>(packedDst + remoteOff + uint64_t(j) * WaveCodec::wireBytes),
                    reinterpret_cast<__gm__ uint8_t*>(packedSrc + uint64_t(j) * WaveCodec::wireBytes), scratch,
                    len * WaveCodec::wireBytes, peer, qp, 6U, aclshmemx_defer_t(state));
            }
            const uint64_t rawSrc = base_ + ExpertStageOffset(bank_, sender, start);
            const uint64_t rawDst = base_ + DirectOffset(bank_, 0U, 0U);
            for (uint32_t j = 0; j < n; ++j) {
                if ((packed >> j) & 1U) continue;
                aclshmemx_roce_qp_put_nbi(
                    reinterpret_cast<__gm__ uint8_t*>(rawDst + uint64_t(rows[j] & 4095U) * kRowBytes),
                    reinterpret_cast<__gm__ uint8_t*>(rawSrc + uint64_t(j) * kRowBytes), scratch,
                    Row::payload, peer, qp, 6U, aclshmemx_defer_t(state));
            }
        } else {
            const uint64_t fixed = base_ + ExpertStageOffset(bank_, sender, start);
            const uint64_t dst = base_ + DirectOffset(bank_, 0U, 0U);
            uint32_t dense = 0U;
            for (uint32_t j = 0; j < n; ++j) {
                const bool isPacked = (packed >> j) & 1U;
                const uint64_t src = isPacked
                    ? base_ + DenseOffset(bank_, sender, wave, high, dense++)
                    : fixed + uint64_t(j) * kRowBytes;
                const uint32_t len = isPacked ? WaveCodec::wireBytes : Row::payload;
                aclshmemx_roce_qp_put_nbi(reinterpret_cast<__gm__ uint8_t*>(dst + uint64_t(rows[j] & 4095U) * kRowBytes),
                                          reinterpret_cast<__gm__ uint8_t*>(src), scratch, len, peer, qp, 6U,
                                          aclshmemx_defer_t(state));
            }
        }
        aclshmemx_roce_qp_put_nbi(reinterpret_cast<__gm__ uint8_t*>(base_ + NicMapOffset(bank_, wave, rank_) + skip),
                                  reinterpret_cast<__gm__ uint8_t*>(ctrl), scratch, bytes, peer, qp, 6U,
                                  aclshmemx_defer_t(state));
        // Requires ordered HNS 1825 writes across addresses on this SQ. Publish
        // ready last on that same SQ, after all local source stores complete.
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        aclshmemx_roce_qp_put_nbi(
            reinterpret_cast<__gm__ uint8_t*>(base_ + WaveDirectOffset(bank_, 0U, wave) + line * kLine),
            reinterpret_cast<__gm__ uint8_t*>(ctrl + bytes), scratch, kLine, peer, qp, 6U, aclshmemx_submit_t(state));
    }

    __aicore__ inline void DrainRoce(uint32_t peer, uint32_t qp)
    {
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kDrainUb].GetPhyAddr());
        aclshmemx_roce_qp_quiet(peer, qp, scratch, 6U);
    }

    uint64_t expertBase_, window_;
    uint32_t expertRows_;
    bool useLocalIndex_;

public:
    __aicore__ Kernel(uint64_t previousEpoch, uint32_t rows) : expertRows_(rows), epoch_(previousEpoch) {}
    __aicore__ static inline void PrefetchEpoch(LocalTensor<uint64_t> dst, GM_ADDR local, uint32_t rank, uint32_t core)
    {
        // The wave control area uses the unbiased symmetric base.
        const uint64_t base = reinterpret_cast<uint64_t>(local) - uint64_t(rank) * 1024ULL + kUrmaBase;
        DataCopy(dst, Gm<uint64_t>(base + EpochOffset(core), true), kLine / sizeof(uint64_t));
    }
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR ids, GM_ADDR weights,
                               GM_ADDR output, uint32_t ownBs, uint32_t peerBs, uint32_t high, uint32_t tile)
    {
        args_ = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = args_->rank;
        util_set_ffts_config(args_->fftsVal);
        core_ = GetBlockIdx();
        // Undo peer_buffer_base()'s per-rank 1024B bias to recover the exact symmetric SHMEM heap base.
        window_ = tile ? kWideBase : kUrmaBase;
        base_ = PeerUrmaBase(rank_);
        ownBs_ = ownBs;
        peerBs_ = peerBs;
        // Every SQ publishes the same wave sequence, even for empty buckets.
        waves_ = Layout::WaveCount(high);
        rawWeights_ = reinterpret_cast<uint64_t>(weights);
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kUbBytes);
        useLocalIndex_ = expertRows_ && expertRows_ <= kLocalRows;
        expertBase_ = reinterpret_cast<uint64_t>(expert);
        const bool isReducer = core_ - 10U < kReducers;
        auto m = ub_[isReducer ? kReducerMarkerUb : kMarkerUb].ReinterpretCast<uint64_t>();
        // Each AIV advances its own generation once per launch.
        ++epoch_;
        if (!epoch_) {
            Trap();
            return;
        }
        bank_ = uint32_t(epoch_ & 1ULL);
        // The row selector uses high UB only. Its V->S event is consumed
        // by the matching writer before the first count read.
        if (useLocalIndex_) {
            if (core_ < 7U) {
                ScanPeer<false>(destinations, PeerForSender(core_));
            } else if (IsDirectHelper(core_)) {
                ScanPeer<false>(destinations, PeerForSender(HelperSender(core_)));
            } else if (IsRoceWriter(core_)) {
                ScanPeer<true>(destinations, PeerForSender((core_ - 42U) >> 1U));
            }
        }
        WriteMarker(m, base_ + EpochOffset(core_), epoch_);
        if (useLocalIndex_ && IsDirectHelper(core_)) {
            PrepareDirect();
        } else if (IsRoceWriter(core_)) {
            const uint32_t sender = (core_ - 42U) >> 1U;
            if (useLocalIndex_)
                SendRoceWaves(expert, sender);
            else if (core_ & 1U)
                SendRoceRows<false>(expert, sender);
            else
                SendRoceRows<true>(expert, sender);
        } else if (!useLocalIndex_ && (core_ == 9U || core_ == 42U)) {
            CopyLocalRows(expert);
        } else if (core_ < 7U) {
            SendExpertRows();
        } else if (core_ == 7U) {
            SendSubtotals(ids);
        } else if (core_ == 8U) {
            RunCoordinator();
        } else if (isReducer) {
            RunReducer(destinations, ids, output);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void ReadExpert(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t>& src, uint32_t row)
    {
        DataCopy(dst, src[uint64_t(row) * EP16_HIDDEN], Row::elements);
    }
    __aicore__ inline uint64_t PeerUrmaBase(uint32_t peer) const
    {
        return reinterpret_cast<uint64_t>(args_->peerMems[peer]) - uint64_t(peer) * 1024ULL + window_;
    }
    __aicore__ inline uint32_t SenderQp(uint32_t sender, uint32_t peer) const
    {
        // Distinct indices even on a shared jetty. QP4 returns subtotals.
        return sender < 3U ? 4U + (rank_ ^ peer) : sender - 3U;
    }
    __aicore__ inline uint32_t PeerForSender(uint32_t senderCore) const
    {
        const uint32_t quadBase = rank_ & ~3U;
        const uint32_t quadPos = rank_ & 3U;
        const uint32_t otherQuadBase = quadBase ^ 4U;
        if (senderCore < 3U) return quadBase + ((quadPos + senderCore + 1U) & 3U);
        return otherQuadBase + (senderCore - 3U);
    }
    __aicore__ inline void WaitScanDoneAndReadCounts()
    {
        // Each 64-byte record holds 16 owner counts followed by the epoch at byte 32.
        auto meta = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint64_t metaAddr = base_ + ScanMetaOffset(bank_, 0U);
        while (true) {
            ReadGm(meta, metaAddr, kReducers * 64U);
            bool ok = true;
            for (uint32_t r = 0; r < kReducers; ++r) {
                if (meta.GetValue(r * 8U + 4U) < epoch_) {
                    ok = false;
                    break;
                }
            }
            if (ok) return;
        }
    }
    __aicore__ inline uint32_t WaitClosCounts(uint32_t peer)
    {
        constexpr uint32_t tmp = kStatusUb + kReducers * 64U;
        static_assert(tmp + kLine <= kBatchUb);
        auto meta = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        auto totals = ub_[tmp].ReinterpretCast<uint32_t>();
        const uint64_t addr = base_ + ScanMetaOffset(bank_, 0U);
        uint32_t packed;
        do {
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(meta, Gm<uint64_t>(addr, true), kReducers * 8U);
            Fence<HardEvent::MTE2_V>(EVENT_ID6);
            asc_vf_call<ReadDirectory>(dim3(32), reinterpret_cast<__ubuf__ const uint64_t*>(meta.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ uint32_t*>(totals.GetPhyAddr()), epoch_, peer);
            Fence<HardEvent::V_S>(EVENT_ID6);
            packed = totals.GetValue(0U);
        } while (packed == 0xFFFFFFFFU);
        return packed;
    }
    // A slice larger than 32 entries exists only in the full directory.
    // Gather each row once in reducer order, then scatter the UB copy.
    __aicore__ inline uint32_t CollectSkewedOwner(uint32_t owner, uint32_t phase, uint16_t* head, uint16_t* count,
                                                  uint32_t rowCount)
    {
        auto* meta = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr());
        auto* compact = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kRouteTileUb].GetPhyAddr());
        auto* scratch = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kSkewUb].GetPhyAddr());
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto tile = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        uint32_t sizes[kMaxWaves]{};
        uint32_t n = 0U;
        for (uint32_t r = 0U; r < kReducers; ++r) {
            const uint32_t c = meta[r * 32U + owner];
            if (n + c > kMaxTokens * kSlots) {
                Trap();
                return 0U;
            }
            for (uint32_t off = 0U; off < c; off += kScanChunkRows) {
                const uint32_t chunk = c - off < kScanChunkRows ? c - off : kScanChunkRows;
                const __ubuf__ uint32_t* src = compact + r * kScanCompactStride;
                if (c > kScanCompactStride) {
                    ReadGm(tile, base_ + ScanDataOffset(bank_, owner, r) + uint64_t(off) * sizeof(uint32_t),
                           ((chunk + 7U) & ~7U) * sizeof(uint32_t));
                    src = reinterpret_cast<__ubuf__ const uint32_t*>(tile.GetPhyAddr());
                }
                for (uint32_t i = 0; i < chunk; ++i) {
                    const uint32_t packed = src[i];
                    scratch[n++] = packed;
                    ++sizes[(packed >> 9U) & 7U];
                }
            }
        }
        uint32_t pos[kMaxWaves];
        uint32_t total = rowCount;
        for (uint32_t w = 0; w < kMaxWaves; ++w) {
            pos[w] = total;
            head[2U * w + phase] = uint16_t(total);
            count[2U * w + phase] = uint16_t(sizes[w]);
            total += sizes[w];
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t packed = scratch[i];
            out[pos[(packed >> 9U) & 7U]++] = packed;
        }
        Fence<HardEvent::S_V>(EVENT_ID5);
        return total;
    }
    __aicore__ inline uint32_t WaveOffsets(LocalTensor<uint32_t> sizes, uint32_t phase, uint16_t* head, uint16_t* count,
                                           uint32_t total)
    {
        for (uint32_t w = 0U; w < waves_; ++w) {
            const uint32_t n = sizes.GetValue(w);
            head[2U * w + phase] = uint16_t(total);
            count[2U * w + phase] = uint16_t(n);
            total += n;
        }
        return total;
    }
    __aicore__ inline uint32_t CollectOwnerBuckets(uint32_t owner, uint32_t phase, uint16_t* head, uint16_t* count,
                                                   uint32_t rowCount)
    {
        auto compact = ub_[kRouteTileUb].ReinterpretCast<uint32_t>();
        auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        DataCopy(compact, Gm<uint32_t>(base_ + ScanCompactOffset(bank_, owner, 0U), true),
                 kReducers * kScanCompactStride);
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<BucketOwner>(dim3(32), reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ uint32_t*>(compact.GetPhyAddr()), out + rowCount,
                                 reinterpret_cast<__ubuf__ uint32_t*>(sizes.GetPhyAddr()), owner);
        Fence<HardEvent::V_S>(EVENT_ID6);
        if (sizes.GetValue(0U) == 0xFFFFFFFFU) return CollectSkewedOwner(owner, phase, head, count, rowCount);
        return WaveOffsets(sizes, phase, head, count, rowCount);
    }
    template <bool Roce>
    __aicore__ inline void ScanPeer(GM_ADDR routes, uint32_t peer)
    {
        constexpr uint32_t input = 128U * 1024U;
        static_assert(kLocalRows == 8U * kSliceRows);
        static_assert(input + 12U * kLocalRows <= kUbBytes - 512U);
        auto triples = ub_[input].ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(routes));
        DataCopyPad(triples, gm, {1U, expertRows_ * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        if constexpr (!Roce) {
            static_assert(kSkewUb + 2U * kMaxMatched <= input && kLocalRows < 65536U);
            // Independent of the input read, no GM clear or remote notification.
            auto slots = ub_[kSkewUb].ReinterpretCast<uint16_t>();
            Duplicate(slots, uint16_t(0), kMaxMatched);
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        auto* src = reinterpret_cast<__ubuf__ const uint32_t*>(triples.GetPhyAddr());
        auto* output = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* sizes = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kSizesUb].GetPhyAddr());
        if constexpr (!Roce) {
            asc_vf_call<IndexPeerSlots>(dim3(256), src, reinterpret_cast<__ubuf__ uint16_t*>(ub_[kSkewUb].GetPhyAddr()),
                                        output, sizes, peer, expertRows_);
        } else {
            constexpr uint32_t temp = kMatchedUb + 2U * kWaveTokens * sizeof(uint32_t);
            static_assert(temp + 8U * kLocalRows <= input && kScanChunkRows >= 40U);
            asc_vf_call<SelectOrderedRows>(dim3(256), src, reinterpret_cast<__ubuf__ uint32_t*>(ub_[temp].GetPhyAddr()),
                                           output, sizes, peer, expertRows_, core_ & 1U);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID6);
    }
    // Oversized directories cannot index local rows directly. Core 9 copies
    // members and even DIRECT waves, core 42 copies odd DIRECT waves.
    template <bool Direct>
    __aicore__ inline void CopyLocalWave(GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end, uint32_t w)
    {
        constexpr uint32_t slots = 2U, chunkRows = 4U;
        static_assert(kPayloadUb + slots * chunkRows * kRowBytes <= kRouteTileUb);
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        uint32_t ping = 0U;
        bool inFlight[slots]{};
        while (cur < end) {
            if (inFlight[ping]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
            uint32_t expRows[chunkRows];
            uint64_t dsts[chunkRows];
            uint32_t chunk = 0U;
            while (cur < end && chunk < chunkRows) {
                const uint32_t packed = mp[cur];
                expRows[chunk] = packed >> 12U;
                const uint32_t tok = (packed >> 3U) & 511U;
                const uint32_t k = packed & 7U;
                dsts[chunk] = base_ + (Direct ? DirectOffset(bank_, tok, k) : RelayOffset(bank_, tok, k));
                ++chunk;
                ++cur;
            }
            const uint32_t ubBase = kPayloadUb + ping * chunkRows * kRowBytes;
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            Fence<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(Gm<uint16_t>(dsts[c], true), buf, Row::elements);
            }
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
            inFlight[ping] = true;
            ping = (ping + 1U) & (slots - 1U);
        }
        for (uint32_t p = 0; p < slots; ++p) {
            if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        // Run initialized this core's immutable epoch line. Reuse it after
        // the payload fence, including for an empty wave.
        const uint64_t done = Direct ? WaveDirectOffset(bank_, rank_, w) : WaveRelayOffset(bank_, rank_, w);
        DataCopy(Gm<uint64_t>(base_ + done), ub_[kMarkerUb].ReinterpretCast<uint64_t>(), kLine / sizeof(uint64_t));
    }

    __aicore__ inline void CopyLocalRows(GM_ADDR expertAddr)
    {
        WaitScanDoneAndReadCounts();
        uint16_t head[2U * kMaxWaves], count[2U * kMaxWaves];
        auto expert = Gm<uint16_t>(reinterpret_cast<uint64_t>(expertAddr), false);
        const uint32_t parity = core_ == 42U;
        uint32_t relayRows = 0U;
        if (!parity) {
            relayRows = CollectOwnerBuckets(rank_ ^ 8U, 0U, head, count, 0U);
            for (uint32_t w = 0; w < waves_; ++w) {
                const uint32_t b = 2U * w;
                CopyLocalWave<false>(expert, head[b], head[b] + count[b], w);
            }
        }
        CollectOwnerBuckets(rank_, 1U, head, count, relayRows);
        for (uint32_t w = parity; w < waves_; w += 2U) {
            const uint32_t b = 2U * w + 1U;
            CopyLocalWave<true>(expert, head[b], head[b] + count[b], w);
        }
    }
    __aicore__ inline void SendRoceWaves(GM_ADDR expertAddr, uint32_t sender)
    {
        const uint32_t peer = PeerForSender(sender);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);
        auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        const uint32_t total = sizes.GetValue(0), both = sizes.GetValue(1);
        if (total > kStageRingRows || !OffloadFirst(peer, both & 65535U)) return;
        const uint32_t owned = sizes.GetValue(2), offset = sizes.GetValue(3);
        const bool second = OffloadSecond(peer, both >> 16U);
        const uint32_t n3 = owned & 65535U, n6 = second ? owned >> 16U : 0U;
        const uint32_t qp = SliceQp(peer);
        GlobalTensor<uint16_t> expert;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        PostDirect<false, true>(expert, peer, qp, sender, offset & 65535U, n3);
        if (second) PostDirect<true, true>(expert, peer, qp, sender, kWaveTokens + (offset >> 16U), n6);
        DrainRoce(peer, qp);
    }

    template <bool Second>
    __aicore__ inline void SendRoceRows(GM_ADDR expertAddr, uint32_t sender)
    {
        const uint32_t peer = PeerForSender(sender);
        const uint32_t totals = WaitClosCounts(peer);
        const uint32_t relay = totals >> 16U;
        if (relay + (totals & 65535U) > kStageRingRows) return;
        uint16_t head[2U * kMaxWaves], count[2U * kMaxWaves];
        CollectOwnerBuckets(peer, 1U, head, count, relay);
        if (!OffloadFirst(peer, count[2U * kFirstNic + 1U])) return;
        const uint32_t wave = Second ? kSecondNic : kFirstNic;
        const uint32_t b = 2U * wave + 1U;
        if constexpr (Second) {
            if (!OffloadSecond(peer, count[b])) return;
        }
        GlobalTensor<uint16_t> expert;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        const uint32_t qp = DirectQp<Second>(peer);
        PostDirect<Second, false>(expert, peer, qp, sender, head[b], count[b]);
        DrainRoce(peer, qp);
    }
    // Refill raw rows after encoding. Only packet reuse depends on the MTE3 write.
    static constexpr uint32_t kReadSlots = 6U;
    static constexpr uint32_t kRawInputUb = kSkewUb + kCodecSlots * WaveCodec::scratch;
    static constexpr uint32_t kDirectMapUb = kRawInputUb + kReadSlots * kRowBytes;
    static_assert(kDirectMapUb + kNicMapBytes + kLine + kWaveTokens * kLine <= kFinalInputsEnd);
    static constexpr uint64_t kJoined = kExpertStageOffset + 2ULL * kExpertStageBankBytes;
    static constexpr uint32_t kJoinedRows = 7U * kWaveTokens;
    // A fixed plane pitch separates generations even across hidden changes.
    static constexpr uint64_t kJoinedPlaneBytes =
        uint64_t(kMaxWaves) * kJoinedRows * Layout::RowLayout<Layout::maxTile>::packedBytes;
    // Dense RoCE sources are only used by senders 3..6. Place the region
    // after both banks' packed subtotal read windows. wireBytes is shape
    // dependent, so all bounds remain compile-time shape-specific.
    static constexpr uint32_t kDenseSenders = 4U;
    static constexpr uint32_t kDenseSendWaves = 2U;
    static constexpr uint64_t kDenseCoreBytes =
        uint64_t(kDenseSendWaves) * kWaveTokens * WaveCodec::wireBytes;
    static constexpr uint64_t kSubtotalReadSpan =
        3ULL * kStageBankBytes + uint64_t(kMaxWaves - 1U) * kWaveTokens * kRowBytes +
        uint64_t(kWaveTokens) * WaveCodec::wireBytes;
    static constexpr uint64_t kDenseBase = kJoined + 4ULL * kJoinedPlaneBytes + kSubtotalReadSpan;
    static constexpr uint64_t kDenseBytes = 2ULL * kDenseSenders * 2ULL * kDenseCoreBytes;
    static_assert(kDenseBase >= kJoined + 4ULL * kJoinedPlaneBytes + kSubtotalReadSpan);
    static_assert(kDenseBase + kDenseBytes <= kControlOffset);
    __aicore__ static constexpr uint64_t DenseOffset(uint32_t bank, uint32_t sender, uint32_t wave,
                                                       bool high, uint32_t row)
    {
        const uint32_t wi = wave == kSecondNic ? 1U : 0U;
        const uint32_t denseSender = sender - 3U;
        const uint64_t slot = ((uint64_t(bank) * kDenseSenders + denseSender) * 2U + wi) * 2U +
                              uint32_t(high);
        return kDenseBase + slot * kWaveTokens * WaveCodec::wireBytes +
               uint64_t(row) * WaveCodec::wireBytes;
    }
    static constexpr uint64_t kShortDelta = kJoined + 4ULL * kJoinedPlaneBytes - kStageOffset;
    static_assert(kReturnOffset + 2ULL * kReturnBankBytes + kShortDelta <= kControlOffset);
    // Raw and compressed subtotals each stay dense within their wave.
    __aicore__ static constexpr uint64_t SubtotalOffset(uint32_t tok, bool packed)
    {
        const uint32_t stride = packed ? WaveCodec::wireBytes : Row::payload;
        const uint32_t lane = tok % kWaveTokens;
        return uint64_t(tok - lane) * kRowBytes + (packed ? kShortDelta : 0ULL) + uint64_t(lane) * stride;
    }
    static_assert(kMapStride == 7U && kNicMapBytes == 96U && kJoinedRows < 512U);
    __aicore__ static constexpr uint64_t JoinedOffset(uint32_t plane, uint32_t w, uint32_t row)
    {
        return kJoined + plane * kJoinedPlaneBytes + uint64_t(w * kJoinedRows + row) * WaveCodec::wireBytes;
    }
    // Private producer/owner lines in the gap after the four format planes.
    static constexpr uint64_t kFmDone = kControlOffset + 416U * 1024U;
    static_assert(kNicControl + 2U * 2U * kNicWriters * kNicControlBytes <= kFmDone);
    // Each native bucket has a fixed source slot in the SQ owner's bank after both RoCE spans.
    // A bucket with more than 64 rows always reads raw expert GM.
    static_assert((2U + 2U * kMaxWaves) * kWaveTokens <= kStageRingRows);
    __aicore__ static constexpr uint32_t JoinedStageRow(bool relay, uint32_t w)
    {
        return (2U + (relay ? kMaxWaves : 0U) + w) * kWaveTokens;
    }
    static constexpr uint32_t kBuckets = 7U * kMaxWaves;
    static_assert(kFmDone + 2U * kBuckets * kLine <= kScanDataOffset);
    __aicore__ inline uint32_t ProducerIndex(uint32_t owner, uint32_t w) const
    {
        return bank_ * kBuckets + owner * kMaxWaves + w;
    }
    __aicore__ inline uint64_t ProducerDone(uint32_t owner, uint32_t w) const
    {
        return base_ + kFmDone + uint64_t(ProducerIndex(owner, w)) * kLine;
    }
    // Relay waves use their own per-wave producer tickets.
    static constexpr uint64_t kFmDoneRelay = kControlOffset + 424U * 1024U;
    static_assert(kFmDone + 2U * kBuckets * kLine <= kFmDoneRelay);
    static_assert(kFmDoneRelay + 2U * kBuckets * kLine <= kControlOffset + 480U * 1024U);
    __aicore__ inline uint64_t ProducerDoneRelay(uint32_t owner, uint32_t w) const
    {
        return base_ + kFmDoneRelay + uint64_t(ProducerIndex(owner, w)) * kLine;
    }

    __aicore__ inline void EncodeRows(__ubuf__ const uint32_t* rows, uint32_t n, uint64_t src,
                                      __ubuf__ uint16_t* status)
    {
        GlobalTensor<uint16_t> expert;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertBase_));
        for (uint32_t i = 0; i < kReadSlots && i < n; ++i) {
            auto raw = ub_[kRawInputUb + i * kRowBytes];
            ReadExpert(raw.ReinterpretCast<uint16_t>(), expert, rows[i] >> 12U);
            SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(i));
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t inputSlot = i % kReadSlots;
            const uint32_t packetSlot = i % kCodecSlots;
            const auto inputEvent = static_cast<event_t>(inputSlot);
            const auto packetEvent = static_cast<event_t>(packetSlot);
            auto raw = ub_[kRawInputUb + inputSlot * kRowBytes];
            auto packet = ub_[kSkewUb + packetSlot * WaveCodec::scratch];
            auto gm = Gm<uint8_t>(src + uint64_t(i) * WaveCodec::wireBytes, false);
            WaitFlag<HardEvent::MTE2_V>(inputEvent);
            if (i >= kCodecSlots) WaitFlag<HardEvent::MTE3_V>(packetEvent);
            WaveCodec::Encode<true>(reinterpret_cast<__ubuf__ uint8_t*>(raw.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ uint32_t*>(status) + 8U * i);
            const uint32_t next = i + kReadSlots;
            if (next < n) {
                Fence<HardEvent::V_MTE2>(inputEvent);
                ReadExpert(raw.ReinterpretCast<uint16_t>(), expert, rows[next] >> 12U);
                SetFlag<HardEvent::MTE2_V>(inputEvent);
            }
            Fence<HardEvent::V_MTE3>(packetEvent);
            DataCopy(gm, packet, WaveCodec::wireBytes);
            if (i + kCodecSlots < n) SetFlag<HardEvent::MTE3_V>(packetEvent);
        }
    }

    __aicore__ inline void PrepareDirect()
    {
        const uint32_t owner = HelperSender(core_);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);
        auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        auto* rows = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        uint32_t todo = (1U << waves_) - 1U;
        const uint32_t peer = PeerForSender(owner);
        // Match the sender even if an oversized NIC bucket stays on URMA.
        const bool first = OffloadFirst(peer, sizes.GetValue(kFirstNic) >> 16U);
        const bool second = first && OffloadSecond(peer, sizes.GetValue(kSecondNic) >> 16U);
        todo &= ~((uint32_t(first) << kFirstNic) | (uint32_t(second) << kSecondNic));
        static_assert(kFinalInputsEnd + kMaxWaves * kLine <= kUbBytes - 512U);
        static constexpr uint32_t kRelayTicketUb = kFinalInputsEnd + kMaxWaves * kLine;
        static_assert(kRelayTicketUb + kMaxWaves * kLine <= kUbBytes);
        auto* status = reinterpret_cast<__ubuf__ uint16_t*>(ub_[kDirectMapUb + kNicMapBytes + kLine].GetPhyAddr());
        for (uint32_t w = 0U; w < waves_; ++w) {
            if (!PackRelay(w)) continue;
            const uint32_t rn = sizes.GetValue(w) & 65535U;
            if (!rn || rn > kWaveTokens) continue;
            const uint64_t rsrc = base_ + ExpertStageOffset(bank_, owner, JoinedStageRow(true, w));
            EncodeRows(rows + (2U * w) * kMaxWaveWrites, rn, rsrc, status);
            auto rticket = ub_[kRelayTicketUb + w * kLine].ReinterpretCast<uint64_t>();
            PipeBarrier<PIPE_V>();
            asc_vf_call<PackFmStatus>(dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(rticket.GetPhyAddr()), status,
                                      rn, epoch_);
            Fence<HardEvent::V_MTE3>(EVENT_ID6);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(ProducerDoneRelay(owner, w), true), rticket, 4U);
        }
        while (todo) {
            const uint32_t w = __builtin_ctz(todo);
            todo &= todo - 1U;
            const uint32_t n = sizes.GetValue(w) >> 16U;
            if (!n || n > kWaveTokens) continue;
            const uint64_t src = base_ + ExpertStageOffset(bank_, owner, JoinedStageRow(false, w));
            EncodeRows(rows + (2U * w + 1U) * kMaxWaveWrites, n, src, status);
            // A separate line per wave keeps the previous ticket immutable
            // while its MTE3 copy overlaps the next encode.
            auto ticket = ub_[kFinalInputsEnd + w * kLine].ReinterpretCast<uint64_t>();
            PipeBarrier<PIPE_V>();
            asc_vf_call<PackFmStatus>(dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(ticket.GetPhyAddr()), status, n,
                                      epoch_);
            Fence<HardEvent::V_MTE3>(EVENT_ID6);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(ProducerDone(owner, w), true), ticket, 4U);
        }
    }

    template <bool Relay>
    __aicore__ inline void SendJoined(WaveQueue& queue, __ubuf__ const uint32_t* rows, uint32_t n, uint32_t w)
    {
        const uint32_t plane = bank_ + (Relay ? 2U : 0U);
        const uint32_t writer = core_ < 3U ? core_ + 4U : rank_ & 3U;
        const uint64_t src = base_ + ExpertStageOffset(bank_, core_, JoinedStageRow(Relay, w));
        const uint64_t dst = Relay ? RelayOffset(bank_, 0U, 0U) : DirectOffset(bank_, 0U, 0U);
        const uint64_t ready = Relay ? WaveRelayOffset(bank_, rank_, w) : WaveDirectOffset(bank_, rank_, w);
        auto map = ub_[kDirectMapUb].ReinterpretCast<uint64_t>();
        auto* words = reinterpret_cast<__ubuf__ uint32_t*>(map.GetPhyAddr()) + 8U;
        auto* status = reinterpret_cast<__ubuf__ uint16_t*>(ub_[kDirectMapUb + kNicMapBytes + kLine].GetPhyAddr());
        // Both relay and DIRECT waves are supplied asynchronously by helpers.
        auto ticket = ub_[kDirectMapUb + kNicMapBytes].ReinterpretCast<uint64_t>();
        const uint64_t done = Relay ? ProducerDoneRelay(core_, w) : ProducerDone(core_, w);
        do {
            ReadGm(ticket, done, kLine);
        } while (ticket.GetValue(0U) != epoch_);
        const uint64_t mask = ticket.GetValue(1U);
        Duplicate(map.ReinterpretCast<uint32_t>()[8U], 0U, 16U);
        PipeBarrier<PIPE_V>();
        asc_vf_call<MarkJoinedRows<true>>(dim3(32), rows, status, words, n, epoch_, mask);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        const uint64_t remote =
            NicMapOffset(plane, w, core_ < 3U ? core_ : rank_) + (core_ < 3U ? 4U * kNicMapBytes : 0U);
        DataCopy(Gm<uint64_t>(PeerUrmaBase(PeerForSender(core_)) + remote, true), map, kNicMapBytes / 8U);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID5);
        Fence<HardEvent::V_S>(EVENT_ID5);
        queue.Experts<true>(rows, n, expertBase_, dst, base_ + EpochOffset(core_), ready, map.GetValue(1U) ? src : 0ULL,
                            JoinedOffset(plane, w, writer * kWaveTokens), mask);
    }

    __aicore__ inline void SubmitMemberOrder(WaveQueue& queue, __ubuf__ const uint32_t* rows, const uint16_t* head,
                                             const uint16_t* count, uint32_t skip, bool pack)
    {
        const uint64_t epoch = base_ + EpochOffset(core_);
        // Empty and oversized buckets publish the normal SO epoch only.
        // FoldJoined ignores any format map left by an earlier generation.
        uint32_t stage = 2U * kWaveTokens;
        constexpr uint32_t firstRelay = kRelayFirst == 0U ? 0U : 1U;
        for (uint32_t w = firstRelay; w < waves_; ++w) {
            const uint32_t b = 2U * w;
            const uint32_t n = count[b];
            const bool staged = pack && PackRelay(w) && stage + n <= kStageRingRows;
            if (staged) stage += n;
            if (staged && n && n <= kWaveTokens) {
                SendJoined<true>(queue, rows + head[b], n, w);
            } else {
                queue.Experts(rows + head[b], n, expertBase_, RelayOffset(bank_, 0U, 0U), epoch,
                              WaveRelayOffset(bank_, rank_, w));
            }
        }
        for (uint32_t w = 0; w < waves_; ++w) {
            if ((skip >> w) & 1U) continue;
            const uint32_t b = 2U * w + 1U;
            const uint32_t n = count[b];
            const bool staged = pack && stage + n <= kStageRingRows;
            if (staged && n && n <= kWaveTokens) {
                SendJoined<false>(queue, rows + head[b], n, w);
            } else {
                if (staged) stage += n;
                queue.Experts(rows + head[b], n, expertBase_, DirectOffset(bank_, 0U, 0U), epoch,
                              WaveDirectOffset(bank_, rank_, w));
            }
        }
    }
    __aicore__ inline void SendExpertRows()
    {
        const uint32_t myPeer = PeerForSender(core_);
        const uint32_t qp = SenderQp(core_, myPeer);
        uint16_t head[2U * kMaxWaves], count[2U * kMaxWaves];
        uint32_t relayTotal, directTotal;
        if (useLocalIndex_) {
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
            uint32_t totals = 0U;
#pragma unroll
            for (uint32_t w = 0; w < kMaxWaves; ++w) {
                const uint32_t pair = sizes.GetValue(w);
                totals += pair;
                head[2U * w] = uint16_t(2U * w * kWaveTokens * kSlots);
                head[2U * w + 1U] = uint16_t((2U * w + 1U) * kWaveTokens * kSlots);
                count[2U * w] = uint16_t(pair);
                count[2U * w + 1U] = uint16_t(pair >> 16U);
            }
            relayTotal = totals & 65535U;
            directTotal = totals >> 16U;
        } else {
            directTotal = WaitClosCounts(myPeer) & 65535U;
            relayTotal = CollectOwnerBuckets(myPeer ^ 8U, 0U, head, count, 0U);
        }
        const uint32_t total = relayTotal + directTotal;
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        WaveQueue queue(base_, myPeer, qp, ub_[kBatchUb]);
        if constexpr (kRelayFirst != 0U) {
            // R0 can go out before the directory scan for DIRECT rows.
            queue.Experts(mp + head[0], count[0], expertBase_, RelayOffset(bank_, 0U, 0U), base_ + EpochOffset(core_),
                          WaveRelayOffset(bank_, rank_, 0U));
        }
        if (!useLocalIndex_) CollectOwnerBuckets(myPeer, 1U, head, count, relayTotal);
        const bool fits = total <= kStageRingRows;
        const bool moved = fits && OffloadFirst(myPeer, count[2U * kFirstNic + 1U]);
        const bool second = moved && OffloadSecond(myPeer, count[2U * kSecondNic + 1U]);
        const uint32_t skip = (uint32_t(moved) << kFirstNic) | (uint32_t(second) << kSecondNic);
        SubmitMemberOrder(queue, mp, head, count, skip, WaveCodec::compress && useLocalIndex_ && fits);
        queue.Quiet();
    }
    uint64_t rawWeights_;
    // Core 7 sends the route exchange before it takes over subtotal returns.
    static constexpr uint32_t kRouteIds = kMaxTokens * 16U;
    static constexpr uint32_t kRouteWords = kRouteIds + kMaxTokens * kSlots;
    static constexpr uint32_t kRouteUb = 32U << 10U;
    static constexpr uint64_t kRouteBase = kControlOffset + (1536ULL << 10U);
    static constexpr uint64_t kRouteStride = 64U << 10U;
    static constexpr uint64_t kRouteReady = kControlOffset + kSubtotalReadyCtrl + 2U * kMaxWaves * kLine;
    static_assert(kRouteBase + 2U * kRouteStride <= kScanDataOffset && kRouteWords * 4U <= kRouteStride);
    static_assert(kRouteReady + 2U * kLine <= kControlOffset + kPartialDoneCtrl);
    static_assert(kRouteUb + (kRouteIds + kRouteWords) * 4U <= kUbBytes - 512U);
    static_assert(kAccumulatorUb + 2048U <= kPayloadUb);
    __aicore__ inline uint64_t RouteOffset() const
    {
        return kRouteBase + bank_ * kRouteStride;
    }
    __aicore__ inline void PublishRoutes(GM_ADDR ids, LocalTensor<uint64_t> marker)
    {
        const uint64_t dst = PeerUrmaBase(rank_ ^ 8U);
        if (ownBs_) {
            auto wire = ub_[kRouteUb].ReinterpretCast<uint32_t>();
            const uint32_t head = ownBs_ * 16U;
            DataCopy(wire, Gm<uint32_t>(reinterpret_cast<uint64_t>(ids)), head);
            DataCopy(wire[head], Gm<uint32_t>(rawWeights_), ownBs_ * kSlots);
            Fence<HardEvent::MTE2_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint32_t>(dst + RouteOffset(), true), wire, head + ownBs_ * kSlots);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
        WriteMarker(marker, dst + kRouteReady + bank_ * kLine, epoch_);
    }
    __aicore__ inline void WaitRoutes(LocalTensor<uint64_t> marker)
    {
        do {
            ReadGm(marker, base_ + kRouteReady + bank_ * kLine, kLine);
        } while (marker.GetValue(0U) < epoch_);
    }
    __aicore__ inline void ReadRouteSlices(uint32_t r, GM_ADDR ids, LocalTensor<uint64_t> marker)
    {
        // Each side reserves sixteen records. Only read the live prefix.
        const uint16_t ownCount = RouteRows(ownBs_, r);
        const uint16_t peerCount = RouteRows(peerBs_, r);
        auto tmp = ub_[kAccumulatorUb].ReinterpretCast<uint32_t>();
        auto local = ub_[kLocalRoutesUb].ReinterpretCast<uint32_t>();
        auto peer = ub_[kPeerRoutesUb].ReinterpretCast<uint32_t>();
        if (ownCount) {
            DataCopy(tmp, Gm<uint32_t>(reinterpret_cast<uint64_t>(ids) + r * 64U), DataCopyParams{ownCount, 2, 62, 0});
            DataCopy(local[8U], Gm<uint32_t>(rawWeights_ + r * kLine), DataCopyParams{ownCount, 1, 31, 1});
        }
        if (peerCount) {
            WaitRoutes(marker);
            const uint64_t src = base_ + RouteOffset();
            DataCopy(tmp[256U], Gm<uint32_t>(src + r * 64U, true), DataCopyParams{peerCount, 2, 62, 0});
            DataCopy(peer[8U], Gm<uint32_t>(src + peerBs_ * 64U + r * kLine, true),
                     DataCopyParams{peerCount, 1, 31, 1});
        }
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<DecodeOwnerSlots>(dim3(32), reinterpret_cast<__ubuf__ const uint32_t*>(tmp.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ uint32_t*>(local.GetPhyAddr()), rank_, ownCount,
                                      peerCount);
        Fence<HardEvent::V_S>(EVENT_ID6);
    }
    __aicore__ inline void SendSubtotals(GM_ADDR topkIds)
    {
        auto marker = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        PublishRoutes(topkIds, marker);
        WaveQueue queue(base_, rank_ ^ 8U, 4U, ub_[kReturnBatchUb]);
        WaitRoutes(marker);
        auto idsGm = Gm<int32_t>(base_ + RouteOffset(), true);
        auto ids = ub_[kSubtotalIdsUb].ReinterpretCast<int32_t>();
        auto* mask = reinterpret_cast<__ubuf__ uint64_t*>(ub_[kStatusUb].GetPhyAddr());
        for (uint32_t w = 0; w < waves_; ++w) {
            const uint32_t t0 = w * kWaveTokens;
            const uint32_t n = WaveRows(peerBs_, w);
            uint64_t active = 0;
            if (n) {
                DataCopy(ids, idsGm[t0 * 16U], n * 16U);
                Fence<HardEvent::MTE2_V>(EVENT_ID5);
                asc_vf_call<ActiveSubtotals>(dim3(32), reinterpret_cast<__ubuf__ const uint32_t*>(ids.GetPhyAddr()),
                                             mask, (rank_ >> 3U) * (EP16_EXPERTS / 2U), n);
                Fence<HardEvent::V_S>(EVENT_ID5);
                active = *mask;
            }
            const uint64_t ready = base_ + PartialWaveReadyOffset(bank_, w);
            do {
                ReadGm(marker, ready, kLine);
            } while (marker.GetValue(0U) < epoch_);
            queue.Returns(active, marker.GetValue(1U), base_ + StageOffset(bank_, t0), ReturnOffset(bank_, t0),
                          kShortDelta, ready, SubtotalReadyOffset(bank_, w));
        }
        queue.Quiet();
    }
    // The ordered URMA marker already contains epoch and raw-row bits. Give
    // each received wave its own line, separate from the outbound wave masks.
    static constexpr uint32_t kReturnMapUb = kPayloadUb + kMaxWaves * kLine;
    static_assert(kReturnMapUb + kMaxWaves * kLine <= kRouteTileUb);
    // The coordinator publishes a separate line per reducer.
    static constexpr uint32_t kFoldUb = kReturnMapUb + kMaxWaves * kLine;
    static constexpr uint32_t kFoldGroupBytes = kReducers * kLine;
    static constexpr uint32_t kSubtotalUb = kFoldUb + 2U * kMaxWaves * kFoldGroupBytes;
    static constexpr uint32_t kFoldReadUb = kSubtotalUb + kMaxWaves * kFoldGroupBytes;
    static_assert(kFoldReadUb + kMapStride * kNicMapBytes <= kRouteTileUb);
    static_assert(kReducers == 32U && kSlots == 8U);
    __aicore__ inline void PublishSubtotal(uint32_t w, uint64_t raw)
    {
        auto lines = ub_[kSubtotalUb + w * kFoldGroupBytes].ReinterpretCast<uint64_t>();
        asc_vf_call<ReplicateSubtotal>(dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(lines.GetPhyAddr()), epoch_, raw);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(base_ + WaveFinalReadyOffset(bank_, w, 0U) - kLine, true), lines,
                 DataCopyParams{kReducers, 1U, 0U, uint16_t(kReplicaStride / kLine - 1U)});
    }
    template <bool Relay = false>
    __aicore__ inline void PublishFormatWave(uint32_t w)
    {
        // RoCE and native Clos have disjoint writers per source slot.
        // On NIC waves the other Clos and FM producers still own their slots.
        const uint32_t index = w + (Relay ? kMaxWaves : 0U);
        // Disjoint input slices avoid an extra V -> MTE2 handshake on reuse.
        constexpr uint32_t bytes = kMapStride * kNicMapBytes;
        constexpr uint32_t keyUb = kFoldReadUb + 2U * kMaxWaves * bytes;
        static_assert(keyUb + kMaxWaveWrites * 2U <= kRouteTileUb);
        auto maps = ub_[kFoldReadUb + index * bytes].ReinterpretCast<uint64_t>();
        auto lines = ub_[kFoldUb + index * kFoldGroupBytes].ReinterpretCast<uint64_t>();
        const uint64_t src = base_ + NicMapOffset(bank_ + (Relay ? 2U : 0U), w, 0U);
        DataCopy(maps, Gm<uint64_t>(src, true), bytes / 8U);
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<FoldJoined>(dim3(256), reinterpret_cast<__ubuf__ uint16_t*>(ub_[keyUb].GetPhyAddr()),
                                reinterpret_cast<__ubuf__ uint64_t*>(lines.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ const uint64_t*>(maps.GetPhyAddr()), epoch_);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        const auto dst = Relay ? WaveRelayReadyOffset(bank_, w, 0U) : WaveFinalReadyOffset(bank_, w, 0U);
        DataCopy(Gm<uint64_t>(base_ + dst, true), lines,
                 DataCopyParams{kReducers, 1U, 0U, uint16_t(kReplicaStride / kLine - 1U)});
    }
    // URMA and unsplit fallback publish epoch. A split first half publishes
    // its complement so a stale line from either bank cannot release W3/W6.
    __aicore__ inline bool SliceReady(LocalTensor<uint64_t>& snapshot, uint32_t offset, uint32_t i)
    {
        const uint64_t first = snapshot.GetValue(offset + 4U * i);
        return first == epoch_ || (first == ~epoch_ && snapshot.GetValue(offset + 4U * (8U + (i & 3U))) == epoch_);
    }
    __aicore__ inline void RunCoordinator()
    {
        constexpr uint32_t words = kLine / sizeof(uint64_t);
        constexpr uint32_t direct = (17U + kReducers) * words;
        static_assert(kStatusUb + (29U + kReducers) * kLine <= kBatchUb);
        constexpr uint32_t partial = 17U * words;
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint32_t halfBase = rank_ & ~7U;
        uint32_t relayW = 0U, directW = 0U;
        FinalCursor directCursor;
        // The uncompressed prefix has no per-row map. Reuse one immutable epoch image.
        auto epochs = ub_[kBatchUb].ReinterpretCast<uint64_t>();
        asc_vf_call<ReplicateSubtotal>(dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(epochs.GetPhyAddr()), epoch_,
                                       0ULL);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        uint32_t subtotalWave = 0U, partialW = 0U;
        while (relayW < waves_ || directW < waves_ || subtotalWave < waves_ || partialW < waves_) {
            const uint32_t subtotal = (kReturnMapUb - kStatusUb) / sizeof(uint64_t) + subtotalWave * words;
            {
                // Read each live cursor once. A later arrival is picked up on
                // retry. No cursor advances before its own epoch is visible.
                Fence<HardEvent::S_MTE2>(EVENT_ID6);
                if (relayW < waves_)
                    DataCopy(st, Gm<uint64_t>(base_ + WaveRelayOffset(bank_, halfBase, relayW)), 8U * words);
                if (directW < waves_)
                    DataCopy(st[direct], Gm<uint64_t>(base_ + WaveDirectOffset(bank_, halfBase, directW)),
                             (NicWave(directW) ? 12U : 8U) * words);
                if (subtotalWave < waves_)
                    DataCopy(st[subtotal], Gm<uint64_t>(base_ + SubtotalReadyOffset(bank_, subtotalWave)), words);
                if (partialW < waves_)
                    DataCopy(st[partial], Gm<uint64_t>(base_ + PartialDoneOffset(bank_, 0U, partialW)),
                             kReducers * words);
                Fence<HardEvent::MTE2_S>(EVENT_ID6);
            }
            if (relayW < waves_) {
                bool ok = true;
                // A local row is immutable expert input, never a pending inbox copy.
                for (uint32_t j = uint32_t(useLocalIndex_); j < 8U; ++j) {
                    const uint32_t i = j ^ (rank_ & 7U);
                    if (st.GetValue(i * (kLine / sizeof(uint64_t))) < epoch_) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    if (PackRelay(relayW)) {
                        PublishFormatWave<true>(relayW);
                    } else {
                        DataCopy(Gm<uint64_t>(base_ + WaveRelayReadyOffset(bank_, relayW, 0U), true), epochs,
                                 DataCopyParams{kReducers, 1U, 0U, uint16_t(kReplicaStride / kLine - 1U)});
                    }
                    ++relayW;
                }
            }
            if (directW < waves_) {
                bool ok = true;
                // A local row is immutable expert input, never a pending inbox copy.
                for (uint32_t j = uint32_t(useLocalIndex_); j < 8U; ++j) {
                    const uint32_t i = j ^ (rank_ & 7U);
                    if (!SliceReady(st, direct, i)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    PublishFormatWave(directW);
                    directCursor.Done(directW);
                } else {
                    directCursor.Miss(directW, subtotalWave);
                }
            }
            if (subtotalWave < waves_) {
                if (st.GetValue(subtotal) >= epoch_) {
                    PublishSubtotal(subtotalWave, st.GetValue(subtotal + 1U));
                    ++subtotalWave;
                }
            }
            if (partialW < waves_) {
                bool ok = true;
                uint64_t exceptions = 0;
                for (uint32_t r = 0; r < kReducers; ++r) {
                    if (st.GetValue(partial + r * words) < epoch_) {
                        ok = false;
                        break;
                    }
                    exceptions |= st.GetValue(partial + r * words + 1U);
                }
                if (ok) {
                    // One distinct UB line per wave. The next iteration can
                    // start without draining this store.
                    auto line = ub_[kPayloadUb + partialW * kLine].ReinterpretCast<uint64_t>();
                    line.SetValue(0U, epoch_);
                    line.SetValue(1U, exceptions);
                    line.SetValue(2U, 0);
                    line.SetValue(3U, 0);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    DataCopy(Gm<uint64_t>(base_ + PartialWaveReadyOffset(bank_, partialW), true), line, 4U);
                    ++partialW;
                }
            }
        }
    }
    static constexpr uint32_t kSelfRowsUb = kPeerRoutesUb + kRouteSliceBytes;
    static constexpr uint32_t kPlaneRows = kSlots * (kMaxTokens / kReducers);
    static_assert(kSelfRowsUb + 2U * kPlaneRows * sizeof(uint16_t) <= kFinalInputsUb);
    static_assert(kFinalInputsUb + kLocalRows * 12U <= kUbBytes - 512U);
    __aicore__ inline void PrepareLocalRows(GM_ADDR routes, uint32_t lane)
    {
        auto input = ub_[kFinalInputsUb].ReinterpretCast<uint32_t>();
        auto index = ub_[kSelfRowsUb].ReinterpretCast<uint16_t>();
        GlobalTensor<uint32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(routes));
        DataCopyPad(input, gm, {1U, expertRows_ * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        Duplicate(index, uint16_t(0), 2U * kPlaneRows);
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<IndexLocalRows>(dim3(256), reinterpret_cast<__ubuf__ const uint32_t*>(input.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()), rank_, lane, expertRows_);
        Fence<HardEvent::V_S>(EVENT_ID6);
    }
    template <bool Partial>
    __aicore__ inline GlobalTensor<uint16_t> LocalOrInbox(uint64_t inbox, uint32_t tok, uint32_t k)
    {
        if (!Partial || PackRelay(tok / kWaveTokens)) {
            const uint32_t halfId = (tok >> 5U) & 1U;
            const uint32_t hi = ub_[kReducerMarkerUb].GetValue(8U + halfId);
            const uint32_t lo = ub_[kReducerMarkerUb].GetValue(16U + halfId * 8U + k);
            const uint32_t key = lo | (((hi >> k) & 1U) << 8U);
            if (key) {
                const auto addr = base_ + JoinedOffset(bank_ + (Partial ? 2U : 0U), tok / kWaveTokens, key - 1U);
                return Gm<uint16_t>(addr);
            }
        }
        if (!useLocalIndex_) return Gm<uint16_t>(inbox);
        auto index = ub_[kSelfRowsUb].ReinterpretCast<uint16_t>();
        const uint32_t pos = (Partial ? 0U : kPlaneRows) + (tok / kReducers) * kSlots + k;
        const uint32_t row = index.GetValue(pos);
        // Only the caller's read-only expert tensor can use the normal cache policy.
        if (row) return Gm<uint16_t>(expertBase_ + uint64_t(row - 1U) * Row::bytes, false);
        return Gm<uint16_t>(inbox);
    }
    template <bool partial = false>
    __aicore__ inline uint32_t IssueFinalInputs(uint32_t tok, uint32_t masks, uint32_t offset)
    {
        auto inputs = ub_[offset].ReinterpretCast<uint16_t>();
        const uint32_t directMask = masks & 255U;
        const bool needPartial = !partial && (masks >> 8U) != 0U;
        const uint32_t byte = 10U + ((tok >> 5U) & 1U);
        const uint32_t directPacked =
            partial && !PackRelay(tok / kWaveTokens) ? 0U : ub_[kReducerMarkerUb].GetValue(byte);
        for (uint32_t pending = directMask; pending; pending &= pending - 1U) {
            const uint32_t k = __builtin_ctz(pending);
            const uint64_t row = partial ? RelayOffset(bank_, tok, k) : DirectOffset(bank_, tok, k);
            auto src = LocalOrInbox<partial>(base_ + row, tok, k);
            constexpr uint32_t saved = WaveCodec::compress ? Row::elements - WaveCodec::wireBytes / 2U : 0U;
            const uint32_t count = Row::elements - ((directPacked >> k) & 1U) * saved;
            DataCopy(inputs[k * kHidden], src, count);
        }
        if constexpr (!partial) {
            const uint32_t bank = offset == kFinalInputsUb ? 0U : 1U;
            auto notice = ub_[kReducerMarkerUb - kLine].ReinterpretCast<uint64_t>();
            if (!bank) lateSubtotal_ = notice.GetValue(0U) < epoch_;
            packedInputs_[bank] = directPacked;
            if (needPartial && !lateSubtotal_) {
                const uint64_t raw = notice.GetValue(1U);
                if (bank)
                    LoadSubtotal<1U>(tok, raw);
                else
                    LoadSubtotal<0U>(tok, raw);
            }
        }
        return directPacked;
    }
    bool pendingFinal_ = false;
    static_assert(kSlots == 8U && kReducers == 32U);
    uint32_t packedInputs_[2] = {};
    __aicore__ static constexpr bool NicWave(uint32_t w)
    {
        return w == kFirstNic || w == kSecondNic;
    }
    template <bool First = false>
    __aicore__ inline void AddWirePair(__ubuf__ float* sum, __ubuf__ Reduction::Element* rows, uint32_t a, uint32_t b,
                                       float wa, float wb, uint32_t packed)
    {
        auto* x = reinterpret_cast<__ubuf__ uint8_t*>(rows + a * kHidden);
        auto* y = reinterpret_cast<__ubuf__ uint8_t*>(rows + b * kHidden);
        const bool pa = (packed >> a) & 1U;
        const bool pb = (packed >> b) & 1U;
        if (pa && pb)
            WaveCodec::DecodeAddPair<true, true, First>(x, y, sum, wa, wb);
        else if (pa)
            WaveCodec::DecodeAddPair<true, false, First>(x, y, sum, wa, wb);
        else if (pb)
            WaveCodec::DecodeAddPair<false, true, First>(x, y, sum, wa, wb);
        else
            Reduction::AddTwo<First>(sum, rows + a * kHidden, rows + b * kHidden, wa, wb);
    }
    template <bool First = false>
    __aicore__ inline void AddWireOne(__ubuf__ float* sum, __ubuf__ Reduction::Element* rows, uint32_t k, float weight,
                                      uint32_t packed)
    {
        if ((packed >> k) & 1U)
            WaveCodec::DecodeAddRow<First>(reinterpret_cast<__ubuf__ uint8_t*>(rows + k * kHidden), sum, weight);
        else
            Reduction::WeightedAdd<First>(sum, rows + k * kHidden, weight);
    }
    template <bool First>
    __aicore__ inline void AccumulateMember(__ubuf__ float* sum, __ubuf__ Reduction::Element* rows, uint32_t& mask,
                                            LocalTensor<float> weights, uint32_t packed)
    {
        const uint32_t a = __builtin_ctz(mask);
        mask &= mask - 1U;
        if (mask) {
            const uint32_t b = __builtin_ctz(mask);
            mask &= mask - 1U;
            AddWirePair<First>(sum, rows, a, b, weights.GetValue(a), weights.GetValue(b), packed);
        } else {
            AddWireOne<First>(sum, rows, a, weights.GetValue(a), packed);
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void AccumulateMemberBank(uint32_t offset, uint32_t mask, LocalTensor<float> weights,
                                                uint32_t packed)
    {
        auto* rows = reinterpret_cast<__ubuf__ Reduction::Element*>(ub_[offset].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(ub_[kAccumulatorUb].GetPhyAddr());
        // The caller skips empty masks. Start from FP32 +0 in registers.
        AccumulateMember<true>(sum, rows, mask, weights, packed);
        while (mask) AccumulateMember<false>(sum, rows, mask, weights, packed);
    }
    static_assert(kWaveTokens == 2U * kReducers);
    template <uint32_t Bank>
    __aicore__ inline uint64_t PostEncodedSubtotal(uint32_t tok)
    {
        constexpr auto event = Bank ? EVENT_ID6 : EVENT_ID5;
        auto raw = ub_[kFinalInputsUb + Bank * kFinalBankBytes];
        auto packet = raw[kRowBytes];
        WaitFlag<HardEvent::V_S>(event);
        const bool packed = WaveCodec::Fits(packet.ReinterpretCast<uint32_t>().GetValue(WaveCodec::body / 4U - 1U));
        const uint64_t dst = StageOffset(bank_, 0U) + SubtotalOffset(tok, packed);
        auto stage = Gm<uint8_t>(base_ + dst, false);
        WaitFlag<HardEvent::V_MTE3>(event);
        if (packed)
            DataCopy(stage, packet, WaveCodec::wireBytes);
        else
            DataCopy(stage, raw, Row::payload);
        return uint64_t(!packed) << (tok % kWaveTokens);
    }
    bool secondSubtotal_ = false;
    template <uint32_t Bank>
    __aicore__ inline void LoadSubtotal(uint32_t tok, uint64_t raw)
    {
        const bool packed = ((raw >> (tok % kWaveTokens)) & 1ULL) == 0U;
        packedInputs_[Bank] |= uint32_t(packed) << kSlots;
        auto dst = ub_[kFinalInputsUb + Bank * kFinalBankBytes + kSlots * kHidden * 2U].ReinterpretCast<uint16_t>();
        const uint64_t src = base_ + ReturnOffset(bank_, 0U) + SubtotalOffset(tok, packed);
        DataCopy(dst, Gm<uint16_t>(src), packed ? WaveCodec::wireBytes / sizeof(uint16_t) : Row::elements);
    }
    static_assert(kSubtotalOutputUb + kRowBytes <= kReducerMarkerUb - 2U * kLine);
    bool lateSubtotal_ = false;
    __aicore__ inline uint64_t SubtotalReplica(uint32_t w) const
    {
        return base_ + WaveFinalReadyOffset(bank_, w, core_ - 10U) - kLine;
    }
    __aicore__ inline void JoinSubtotals(uint32_t tok, bool first)
    {
        const uint32_t w = tok / kWaveTokens;
        if (!lateSubtotal_) return;
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        if (!first && !secondSubtotal_) return;
        auto notice = ub_[kReducerMarkerUb - 2U * kLine].ReinterpretCast<uint64_t>();
        while (notice.GetValue(0U) < epoch_) ReadGm(notice, SubtotalReplica(w), kLine);
        const uint64_t raw = notice.GetValue(1U);
        if (first) LoadSubtotal<0U>(tok, raw);
        if (secondSubtotal_) LoadSubtotal<1U>(tok + kReducers, raw);
        Fence<HardEvent::MTE2_V>(EVENT_ID4);
    }
    template <bool second, bool DirectOnly = false, bool Resume = false>
    __aicore__ inline void FinishFinal(uint32_t tok, uint32_t masks, uint32_t offset, LocalTensor<float> weights,
                                       GlobalTensor<uint16_t>& outputGm)
    {
        auto outEl = ub_[second ? kMemberInputsUb : kSubtotalOutputUb].ReinterpretCast<Reduction::Element>();
        auto* rows = reinterpret_cast<__ubuf__ Reduction::Element*>(ub_[offset].GetPhyAddr());
        static_assert(kMemberInputsUb + kHidden * sizeof(float) <= kSubtotalOutputUb);
        constexpr bool firstScratch = (DirectOnly || Resume) && !second;
        auto accum = ub_[firstScratch ? kMemberInputsUb : kAccumulatorUb].ReinterpretCast<float>();
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        uint32_t directMask = Resume ? 0U : masks & 255U;
        bool needPartial = !DirectOnly && (masks >> 8U) != 0U;
        constexpr uint32_t packedSubtotal = 1U << kSlots;
        uint32_t lastDirect = kSlots;
        if constexpr (!Resume) {
            if (directMask & (directMask - 1U)) {
                const uint32_t a = __builtin_ctz(directMask);
                directMask &= directMask - 1U;
                const uint32_t b = __builtin_ctz(directMask);
                directMask &= directMask - 1U;
                AddWirePair<true>(sum, rows, a, b, weights.GetValue(a), weights.GetValue(b), packedInputs_[second]);
            } else {
                Duplicate(accum, 0.0f, kHidden);
            }
            PipeBarrier<PIPE_V>();
        }
        while (directMask) {
            const uint32_t a = __builtin_ctz(directMask);
            directMask &= directMask - 1U;
            if (directMask) {
                const uint32_t b = __builtin_ctz(directMask);
                directMask &= directMask - 1U;
                AddWirePair(sum, rows, a, b, weights.GetValue(a), weights.GetValue(b), packedInputs_[second]);
            } else if ((second || !lateSubtotal_) && needPartial) {
                if (packedInputs_[second] & packedSubtotal) {
                    lastDirect = a;
                    break;
                }
                AddWirePair(sum, rows, a, kSlots, weights.GetValue(a), 1.0f, packedInputs_[second]);
                needPartial = false;
            } else {
                AddWireOne(sum, rows, a, weights.GetValue(a), packedInputs_[second]);
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (DirectOnly) return;
        if constexpr (!second) JoinSubtotals(tok, needPartial);
        const bool fuse = needPartial && (packedInputs_[second] & packedSubtotal);
        if (needPartial && !fuse) {
            AddWireOne(sum, rows, kSlots, 1.0f, packedInputs_[second]);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (Resume && second) {
            if (!needPartial || fuse) PipeBarrier<PIPE_V>();
        }
        if constexpr (!Resume && !second) {
            if (pendingFinal_) WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        if (fuse) {
            auto* ret = reinterpret_cast<__ubuf__ uint8_t*>(rows + kSlots * kHidden);
            auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(outEl.GetPhyAddr());
            if (lastDirect != kSlots) {
                auto* row = reinterpret_cast<__ubuf__ uint8_t*>(rows + lastDirect * kHidden);
                const float weight = weights.GetValue(lastDirect);
                if ((packedInputs_[second] >> lastDirect) & 1U)
                    WaveCodec::FinishPacked<true, true>(ret, sum, dst, row, weight);
                else
                    WaveCodec::FinishPacked<true, false>(ret, sum, dst, row, weight);
            } else {
                WaveCodec::FinishPacked<false, false>(ret, sum, dst, ret, 1.0f);
            }
        } else {
            Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
        }
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(outputGm[uint64_t(tok) * EP16_HIDDEN], outEl.ReinterpretCast<uint16_t>(), Row::elements);
    }
    __aicore__ inline void ProbeFollowing(uint32_t nextWave)
    {
        auto line = ub_[kReducerMarkerUb - kLine].ReinterpretCast<uint64_t>();
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        DataCopy(line, Gm<uint64_t>(SubtotalReplica(nextWave), true), 2U * kLine / sizeof(uint64_t));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
    }
    bool nextFinalReady_ = false;
    __aicore__ inline void ReduceReadyPair(uint32_t w, uint32_t r, uint32_t limit, LocalTensor<int32_t> records,
                                           GlobalTensor<uint16_t>& outputGm, bool lookAhead, uint32_t nextWave)
    {
        static_assert(kFinalBanks == 2U && kWaveTokens == 2U * kReducers);
        const uint32_t tok = w * kWaveTokens + r;
        if (tok >= limit) return;
        const uint32_t next = tok + kReducers;
        const bool paired = next < limit;
        auto record = records[(tok / kReducers) * kRecordWords];
        auto words = record.ReinterpretCast<uint32_t>();
        constexpr uint32_t weightStart = 8U;
        const uint32_t a = words.GetValue(0U);
        const uint32_t b = paired ? words.GetValue(kRecordWords) : 0U;
        if (!nextFinalReady_) {
            if (!lookAhead && !pendingFinal_) Fence<HardEvent::V_MTE2>(EVENT_ID6);
            IssueFinalInputs(tok, a, kFinalInputsUb);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
            if (pendingFinal_) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
            if (paired) IssueFinalInputs(next, b, kFinalInputsUb + kFinalBankBytes);
        }
        if (lookAhead) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
            ProbeFollowing(nextWave);
        }
        if (lateSubtotal_) {
            auto retry = ub_[kReducerMarkerUb - 2U * kLine].ReinterpretCast<uint64_t>();
            Fence<HardEvent::S_MTE2>(EVENT_ID3);
            DataCopy(retry, Gm<uint64_t>(SubtotalReplica(w), true), 4U);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        secondSubtotal_ = (b >> 8U) != 0U;
        // While the paired rank is still returning subtotals, make both
        // DIRECT sums. Preserve K order and round only after the join.
        if (paired && lateSubtotal_) {
            if (pendingFinal_) WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
            auto wa = record[weightStart].ReinterpretCast<float>();
            auto wb = record[kRecordWords + weightStart].ReinterpretCast<float>();
            FinishFinal<false, true>(tok, a, kFinalInputsUb, wa, outputGm);
            if (lookAhead)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            else
                Fence<HardEvent::MTE2_V>(EVENT_ID6);
            FinishFinal<true, true>(next, b, kFinalInputsUb + kFinalBankBytes, wb, outputGm);
            FinishFinal<false, false, true>(tok, a, kFinalInputsUb, wa, outputGm);
            if (lookAhead) Fence<HardEvent::V_MTE2>(EVENT_ID6);
            FinishFinal<true, false, true>(next, b, kFinalInputsUb + kFinalBankBytes, wb, outputGm);
        } else {
            FinishFinal<false>(tok, a, kFinalInputsUb, record[weightStart].ReinterpretCast<float>(), outputGm);
            if (lookAhead) Fence<HardEvent::V_MTE2>(EVENT_ID6);
            if (paired) {
                if (lookAhead)
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                else
                    Fence<HardEvent::MTE2_V>(EVENT_ID6);
                FinishFinal<true>(next, b, kFinalInputsUb + kFinalBankBytes,
                                  record[kRecordWords + weightStart].ReinterpretCast<float>(), outputGm);
            }
        }
        pendingFinal_ = lookAhead;
        if (lookAhead) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        nextFinalReady_ = false;
        if (lookAhead) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
            nextFinalReady_ = ub_[kReducerMarkerUb].ReinterpretCast<uint64_t>().GetValue(0U) >= epoch_;
            if (nextFinalReady_) {
                const uint32_t bits = records.ReinterpretCast<uint32_t>().GetValue(2U * nextWave * kRecordWords);
                IssueFinalInputs(r + nextWave * kWaveTokens, bits, kFinalInputsUb);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                const uint32_t bits1 =
                    records.ReinterpretCast<uint32_t>().GetValue((2U * nextWave + 1U) * kRecordWords);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                IssueFinalInputs(r + nextWave * kWaveTokens + kReducers, bits1, kFinalInputsUb + kFinalBankBytes);
            }
        }
        if (!lookAhead) Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }
    __aicore__ inline void RunReducer(GM_ADDR destAddr, GM_ADDR ids, GM_ADDR outputAddr)
    {
        const uint32_t r = core_ - 10U;
        auto m = ub_[kReducerMarkerUb].ReinterpretCast<uint64_t>();
        // All remote writers already scan privately. No other consumer needs the directory.
        if (useLocalIndex_)
            PrepareLocalRows(destAddr, r);
        else {
            // Partition large expert tables across all reducers.
            const uint32_t rows = expertRows_;
            const uint32_t beg = (r * rows) / kReducers;
            const uint32_t end = ((r + 1U) * rows) / kReducers;
            if (end - beg > kScanMaxPerReducer) {
                Trap();
                return;
            }
            auto metaBuf = ub_[kScanCountsUb].ReinterpretCast<uint64_t>();
            auto* cntPtr = reinterpret_cast<__ubuf__ uint16_t*>(metaBuf.GetPhyAddr());
            auto* meta64 = reinterpret_cast<__ubuf__ uint64_t*>(metaBuf.GetPhyAddr());
            for (uint32_t i = 0; i < 8U; ++i) meta64[i] = 0ULL;
            if (end > beg) {
                GlobalTensor<int32_t> destGm;
                destGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(destAddr));
                auto tile = ub_[0U].ReinterpretCast<int32_t>();
                if (end - beg <= kScanChunkRows) {
                    const uint32_t n = end - beg;
                    Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    DataCopyPad(tile, destGm[3U * beg], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                    Fence<HardEvent::MTE2_V>(EVENT_ID6);
                    asc_vf_call<PartitionRoutes>(dim3(32), reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ uint32_t*>(ub_[kPartitionUb].GetPhyAddr()),
                                                 cntPtr, beg, n);
                    Fence<HardEvent::V_S>(EVENT_ID6);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    if (cntPtr[kRanks] == 0U) {
                        // 16 slices, each [owner][reducer][32]. Consumers read
                        // only the live prefix, as for the rounded copies below.
                        constexpr uint16_t blocks = kScanCompactStride * sizeof(uint32_t) / 32U;
                        constexpr uint16_t srcGap = kScanChunkRows * sizeof(uint32_t) / 32U - blocks;
                        constexpr uint16_t dstGap = (kReducers - 1U) * blocks;
                        auto packed = ub_[kPartitionUb].ReinterpretCast<uint32_t>();
                        DataCopy(Gm<uint32_t>(base_ + ScanCompactOffset(bank_, 0U, r), true), packed,
                                 DataCopyParams{kRanks, blocks, srcGap, dstGap});
                    } else {
                        for (uint32_t o = 0U; o < kRanks; ++o) {
                            const uint32_t c = cntPtr[o];
                            if (c == 0U) continue;
                            const uint64_t dst =
                                c <= kScanCompactStride ? ScanCompactOffset(bank_, o, r) : ScanDataOffset(bank_, o, r);
                            auto slice = ub_[kPartitionUb + o * kScanChunkRows * 4U].ReinterpretCast<uint32_t>();
                            DataCopy(Gm<uint32_t>(base_ + dst, true), slice, (c + 7U) & ~7U);
                        }
                    }
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                } else {
                    // Retain the streaming path for slices of 257..2048 rows.
                    uint32_t flushed[kRanks]{};
                    uint32_t localCnt[kRanks]{};
                    auto* tp = reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr());
                    auto* outPtr = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kScanOutputUb].GetPhyAddr());
                    for (uint32_t off = beg; off < end; off += kScanChunkRows) {
                        const uint32_t n = (end - off < kScanChunkRows) ? (end - off) : kScanChunkRows;
                        Fence<HardEvent::S_MTE2>(EVENT_ID6);
                        DataCopyPad(tile, destGm[3U * off], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                        Fence<HardEvent::MTE2_S>(EVENT_ID6);
                        for (uint32_t i = 0; i < n; ++i) {
                            const uint32_t owner = uint32_t(tp[3U * i]);
                            const uint32_t tok = uint32_t(tp[3U * i + 1U]);
                            const uint32_t k = uint32_t(tp[3U * i + 2U]);
                            const uint32_t packed = ((off + i) << 12U) | (tok << 3U) | k;
                            if (localCnt[owner] == kScanCompactStride) {
                                Fence<HardEvent::S_MTE3>(EVENT_ID6);
                                auto slice =
                                    ub_[kScanOutputUb + owner * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                                DataCopy(Gm<uint32_t>(
                                             base_ + ScanDataOffset(bank_, owner, r) + uint64_t(flushed[owner]) * 4ULL,
                                             true),
                                         slice, kScanCompactStride);
                                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                                flushed[owner] += kScanCompactStride;
                                localCnt[owner] = 0U;
                            }
                            outPtr[owner * kScanCompactStride + localCnt[owner]++] = packed;
                        }
                    }
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    for (uint32_t o = 0; o < kRanks; ++o) {
                        const uint32_t lc = localCnt[o];
                        const uint32_t totalC = flushed[o] + lc;
                        cntPtr[o] = uint16_t(totalC);
                        if (lc == 0U) continue;
                        const uint32_t aligned = (lc + 7U) & ~7U;
                        auto slice = ub_[kScanOutputUb + o * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                        if (totalC <= kScanCompactStride) {
                            DataCopy(Gm<uint32_t>(base_ + ScanCompactOffset(bank_, o, r), true), slice, aligned);
                        } else {
                            DataCopy(
                                Gm<uint32_t>(base_ + ScanDataOffset(bank_, o, r) + uint64_t(flushed[o]) * 4ULL, true),
                                slice, aligned);
                        }
                    }
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                }
            }
            meta64[4U] = epoch_;
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(base_ + ScanMetaOffset(bank_, r), true), metaBuf, 8U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
        GlobalTensor<uint16_t> outputGm;
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(outputAddr));
        auto accum = ub_[kAccumulatorUb].ReinterpretCast<float>();
        auto localRoutes = ub_[kLocalRoutesUb].ReinterpretCast<int32_t>();
        auto peerRoutes = ub_[kPeerRoutesUb].ReinterpretCast<int32_t>();
        ReadRouteSlices(r, ids, m);
        uint32_t partialW = 0U, finalW = 0U;
        // All ranks participate in the return protocol. Only local tokens
        // produce output, including when the paired side has more waves.
        const uint32_t ownWaves = Layout::WaveCount(ownBs_);
        FinalCursor finalCursor;
        nextFinalReady_ = false;
        while (partialW < waves_ || finalW < ownWaves) {
            if (partialW < waves_) {
                ReadGm(m, base_ + WaveRelayReadyOffset(bank_, partialW, r), kLine);
                if (m.GetValue(0U) >= epoch_) {
                    const uint32_t lane = r;
                    uint64_t rawReturns = 0;
                    constexpr uint32_t stride = kFinalBankBytes;
                    static_assert(kRowBytes + WaveCodec::scratch <= stride);
                    const uint32_t t0 = partialW * kWaveTokens + lane;
                    auto records = peerRoutes[2U * partialW * kRecordWords].ReinterpretCast<uint32_t>();
                    const uint32_t mask0 = t0 < peerBs_ ? records.GetValue(0U) >> 8U : 0U;
                    const uint32_t mask1 = t0 + kReducers < peerBs_ ? records.GetValue(kRecordWords) >> 8U : 0U;
                    const uint32_t fmt0 = IssueFinalInputs<true>(t0, mask0, kFinalInputsUb);
                    if (mask0) SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                    const uint32_t fmt1 = IssueFinalInputs<true>(t0 + kReducers, mask1, kFinalInputsUb + stride);
                    if (mask1) SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                    static_assert(kFinalInputsUb + 2U * stride <= kFinalInputsEnd);
                    // Load both banks before starting VF work. Delay reading
                    // the encoded lengths until both encoders are in flight.
                    for (uint32_t sub = 0; sub < 2U; ++sub) {
                        const uint32_t mask = sub ? mask1 : mask0;
                        if (!mask) continue;
                        auto weights = peerRoutes[(2U * partialW + sub) * kRecordWords + 8U].ReinterpretCast<float>();
                        if (sub)
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                        else
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
                        AccumulateMemberBank(kFinalInputsUb + sub * stride, mask, weights, sub ? fmt1 : fmt0);
                        auto raw = ub_[kFinalInputsUb + sub * stride];
                        auto packet = raw[kRowBytes];
                        Cast(raw.ReinterpretCast<Reduction::Element>(), accum, RoundMode::CAST_RINT, kHidden);
                        PipeBarrier<PIPE_V>();
                        WaveCodec::Encode(reinterpret_cast<__ubuf__ uint8_t*>(raw.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()));
                        if (sub) {
                            SetFlag<HardEvent::V_S>(EVENT_ID6);
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
                        } else {
                            SetFlag<HardEvent::V_S>(EVENT_ID5);
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
                        }
                    }
                    if (mask0) rawReturns |= PostEncodedSubtotal<0U>(t0);
                    if (mask1) rawReturns |= PostEncodedSubtotal<1U>(t0 + kReducers);
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    m.SetValue(0U, epoch_);
                    m.SetValue(1U, rawReturns);
                    m.SetValue(2U, 0);
                    m.SetValue(3U, 0);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    DataCopy(Gm<uint64_t>(base_ + PartialDoneOffset(bank_, lane, partialW), true), m, 4U);
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    ++partialW;
                    continue;
                }
            }
            // Publish our contribution before waiting on the paired rank.
            if (finalW < partialW && finalW < ownWaves) {
                auto pair = ub_[kReducerMarkerUb - kLine].ReinterpretCast<uint64_t>();
                ReadGm(pair, SubtotalReplica(finalW), 2U * kLine);
                if (m.GetValue(0U) >= epoch_) {
                    do {
                        const uint32_t nextWave = finalCursor.Following(finalW);
                        const bool lookAhead = partialW == waves_ && FinalCursor::FullWave(finalW, ownBs_) &&
                                               FinalCursor::FullWave(nextWave, ownBs_);
                        ReduceReadyPair(finalW, r, ownBs_, localRoutes, outputGm, lookAhead, nextWave);
                        finalCursor.Done(finalW);
                    } while (nextFinalReady_);
                } else {
                    finalCursor.Miss(finalW, partialW < ownWaves ? partialW : ownWaves);
                }
            }
        }
    }
    const __gm__ UbxDispatch::CommArgs* args_ = nullptr;
    LocalTensor<uint8_t> ub_;
    uint64_t base_ = 0ULL;
    uint64_t epoch_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, bank_ = 0U, ownBs_ = 0U, peerBs_ = 0U, waves_ = 0U;
};
}  // namespace UbxCombine::Ep16::Urma
