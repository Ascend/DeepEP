// Copyright (c) 2026, Lu Lu
#pragma once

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
        fits = __popc(uint32_t(good)) + __popc(uint32_t(good >> 32U)) == n;
    } else {
        const auto lo = asc_ballot(lane < n && lengths[16U * lane] > WaveCodec::wireBytes - WaveCodec::body);
        const auto hi =
            asc_ballot(lane + 32U < n && lengths[16U * (lane + 32U)] > WaveCodec::wireBytes - WaveCodec::body);
        fits = !(lo | hi);
    }
    auto* meta = reinterpret_cast<__ubuf__ uint64_t*>(bits - 8U);
    if (lane < 4U) meta[lane] = lane == 0U ? epoch : uint64_t(lane == 1U && fits);
    if (fits) {
        for (uint32_t i = lane; i < n; i += 32U) {
            const uint32_t bit = rows[i] & 511U;
            asc_atomic_or(bits + (bit >> 5U), 1U << (bit & 31U));
        }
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
// short row in slot order. RoCE keeps the old inbox and only sets bit 15.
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
                                   uint64_t epoch, uint64_t ready, uint64_t packedSrc = 0, uint64_t packedDst = 0)
    {
        aclshmemx_submit_state_t batch{};
        if (HasMap && packedSrc) {
            for (uint32_t i = 0; i < n; i += kRowsPerPut) {
                const uint32_t len = n - i < kRowsPerPut ? n - i : kRowsPerPut;
                const uint64_t off = uint64_t(i) * WaveCodec::wireBytes;
                Append(batch, packedSrc + off, packedDst + off, len * WaveCodec::wireBytes);
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t key = rows[i];
                Append(batch, expert + uint64_t(key >> 12U) * kRowBytes, dst + uint64_t(key & 4095U) * kRowBytes,
                       kRowBytes);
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
            const uint32_t stride = plain ? kRowBytes : WaveCodec::wireBytes;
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
