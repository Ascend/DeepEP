// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

// One rV schedule for the registered first tile and all subsequent M blocks.
// Use separate weight credits for the up and down projections.

namespace MegaMoeImpl
{
using namespace AscendC;

namespace PackTailGmm
{
using BytePtr = __gm__ uint8_t*;
using Count = __gm__ int32_t*;
template <pipe_t P, pipe_t Q> __aicore__ inline void give(unsigned i)
{
    asc_sync_notify(P, Q, static_cast<event_t>(i));
}
template <pipe_t P, pipe_t Q> __aicore__ inline void take(unsigned i)
{
    asc_sync_wait(P, Q, static_cast<event_t>(i));
}
template <pipe_t P, pipe_t Q> __aicore__ inline void fence(unsigned i)
{
    give<P, Q>(i);
    take<P, Q>(i);
}
struct Part {
    unsigned row, limit, e;
};
struct Plan {
    unsigned lane, units, lanes, rows[20], expert[20], slot[20], packet;
    mutable unsigned live[20]{}, left[20]{};
    const PeermemInfo* links;
    BytePtr home, extendedX;
    unsigned seq;
    // Physical M tiles, never routing capacity. One counter line per (expert, M tile).
    __aicore__ inline unsigned weight(unsigned j, unsigned cols) const
    {
        return expert[j / cols] * cols + j % cols;
    }
    Count dispatch, up, quant, down;
    unsigned strideD, strideQ, strideR;
    BytePtr x, sx, w1, sw1, w2, sw2, act, q, qs, y;
    float clamp;
#ifdef DEEPEP_MEGAMOE_TIMER
    const PeermemInfo* m;
    __aicore__ inline void tick(unsigned r, unsigned k)
    {
        if (!packet)
            m->tick(r, k);
    }
    __aicore__ inline void log(unsigned r, unsigned k, unsigned v)
    {
        if (!packet)
            m->flow(r, k, v);
    }
#else
    __aicore__ inline void tick(unsigned, unsigned) {}
    __aicore__ inline void log(unsigned, unsigned, unsigned) {}
#endif
    __aicore__ inline unsigned active() const
    {
        return units;
    }
    __aicore__ inline unsigned smallCount(unsigned width) const
    {
        return (units * width + lanes - 1U - lane) / lanes;
    }
    __aicore__ inline unsigned ucount() const
    {
        return units < 20U ? smallCount(12U) : (lane < 6U ? 7U : 9U);
    }
    __aicore__ inline unsigned earlyD() const
    {
        return 25U;
    }
    __aicore__ inline unsigned dcount() const
    {
        if (units < 20U)
            return smallCount(16U);
        const unsigned tail = 320 - 6 * earlyD();
        return lane < 6 ? earlyD() : tail / 22 + (lane - 6 < tail % 22);
    }
    __aicore__ inline unsigned utile(unsigned j) const
    {
        if (units < 20U)
            return j * lanes + lane;
        // Preserve every N256 block and the original whole M dimension.
        constexpr unsigned allRounds = 0U;
        if (j < allRounds)
            return j * 28U + lane;
        const unsigned b = allRounds * 28U;
        const unsigned offset = j - allRounds;
        if (lane < 6U)
            return b + 6U * offset + lane;
        return b + (7U - allRounds) * 6U + 22U * offset + lane - 6U;
    }
    __aicore__ inline unsigned dtile(unsigned j) const
    {
        if (units < 20U)
            return j * lanes + lane;
        const unsigned head = 6U * earlyD(), suffix = head - 144U;
        unsigned t = lane < 6U ? 6U * j + lane : head + 22U * j + lane - 6U;
        if (t < 144U)
            return t;
        return t < head ? 320U - suffix + (t - 144U) : t - suffix;
    }
    __aicore__ inline unsigned height(unsigned e) const
    {
        if (!live[e] && !packet) {
            const unsigned both = PackTailDispatch::await(home, PackTailDispatch::sealOffset(e), seq);
            left[e] = both & 65535U;
            live[e] = left[e] + (both >> 16U);
            if (live[e] > PackTailDispatch::pitch)
                trap();
        }
        return live[e];
    }
    __aicore__ inline Part shard(unsigned cut) const
    {
        // Do not assign fractional quantization owners to empty row slices.
        if (units < 20U)
            return {0U, lane < active() ? 1U : 0U, lane};
        const unsigned lanes = lane < 6 ? 6 : 22, l = lane < 6 ? lane : lane - 6, ne = lane < 6 ? cut : 20 - cut,
                       base = lane < 6 ? 0 : cut;
        const unsigned a = l * ne, b = a + ne;
        return {0U, (b - 1U) / lanes - a / lanes + 1U, base + a / lanes};
    }
    __aicore__ inline unsigned owners(unsigned e) const
    {
        if (units < 20U)
            return 1U;
        if (e < 9U)
            return 2U;
        const unsigned n = 22, d = 11, k = e - 9;
        return ((k + 1) * n + d - 1) / d - k * n / d;
    }
    __aicore__ inline bool upReady(unsigned e) const
    {
        return AscendC::ReadGmByPassDCache(up + slot[e]) == 12;
    }
    template <bool U> __aicore__ inline void acquire(unsigned e)
    {
        if constexpr (U) {
            (void)height(e);
        } else
            WaitUntilGmFlagEquals(quant + slot[e], static_cast<int32_t>(owners(e)));
        asc_sync_data_barrier(DSB_DDR);
    }
#ifdef __DAV_C310_VEC__
    __aicore__ inline void publish(Count flag)
    {
        fence<PIPE_MTE3, PIPE_S>(6);
        asc_sync_data_barrier(DSB_DDR);
        AscendC::AtomicAdd(flag, int32_t(1));
    }
#endif
};

#ifdef __DAV_C310_CUBE__
template <bool U> struct Compute {
    static constexpr unsigned slots = U ? 5 : 3, A = U ? 2 : 4, K = U ? 4096 : 1536, N = U ? 3072 : 4096, C = N / 256;
    static constexpr unsigned AB = slots * 65536, FB = 512 * 1024 - 4096;
    static_assert(AB + A * 256 * 256 <= FB);
    Plan& p;
    unsigned slot, bank = 0, next = 0;
    __aicore__ inline unsigned tile(unsigned j) const
    {
        return U ? p.utile(j) : p.dtile(j);
    }
    __aicore__ inline void fetch(unsigned e, unsigned k)
    {
        take<PIPE_MTE1, PIPE_MTE2>(next);
        const unsigned n = p.height(e);
        if (!k && n)
            asc_set_gm2l1_nz_para(1, 1, (n + 15U) / 16U * 16U, 0);
        auto* x = (__gm__ int8_t*)(U ? (p.packet ? p.extendedX : p.x) : p.q) +
                  (p.rows[e] - (U && p.packet ? PackTailDispatch::firstRows : 0U)) * K + k * 256;
        auto* dst = (__cbuf__ int8_t*)(uintptr_t)(AB + next * 256U * 256U);
        if constexpr (U) {
            const unsigned l = p.left[e], right = n - l;
            if (l)
                asc_copy_gm2l1_nd2nz(dst, x, K, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, l, 256, 0, false);
            if (right)
                asc_copy_gm2l1_nd2nz(dst + l * 32U, x + (PackTailDispatch::pitch - right) * K, K,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, right, 256, 0, false);
        } else if (n)
            asc_copy_gm2l1_nd2nz(dst, x, K, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, n, 256, 0, false);
        give<PIPE_MTE2, PIPE_MTE1>(next);
        next = next + 1 == A ? 0 : next + 1;
    }
    __aicore__ inline void acquire(unsigned t)
    {
        const unsigned row = (U ? 1600U : 1840U) + t;
        p.tick(row, 0);
        p.acquire<U>(t / C);
        p.tick(row, 1);
    }
    __aicore__ inline void run()
    {
        asc_set_mmad_direction_n();
        asc_set_l0c_copy_nz_para(1, 0, 0);
        for (unsigned i = U ? 0U : 3U; i < slots; ++i)
            asc_sync_intra_arrive(PIPE_MTE1, 8 + i);
        for (unsigned i = 0; i < A; ++i)
            give<PIPE_MTE1, PIPE_MTE2>(i);
        for (unsigned i = 0; i < 2; ++i) {
            give<PIPE_M, PIPE_MTE1>(i);
            give<PIPE_FIX, PIPE_MTE2>(i);
        }
        const unsigned count = U ? p.ucount() : p.dcount(), first = tile(0);
        // Each projection, including its first tile, programs NZ in fetch().
        acquire(first);
        for (unsigned k = 0; k < A - 1; ++k)
            fetch(first / C, k);
        for (unsigned j = 0; j < count; ++j) {
            const unsigned t = tile(j), e = t / C, col = t % C, rows = p.height(e), mb = (rows + 15) / 16;
            unsigned rec = (U ? 1600U : 1840U) + t;
            p.log(rec, 6, p.lane);
            p.tick(rec, 2);
            auto* acc = (__cc__ int32_t*)0;
            const unsigned fix = j & 1U;
            auto* scale = (__cbuf__ void*)(uintptr_t)(FB + fix * 2048U);
            take<PIPE_FIX, PIPE_MTE2>(fix);
            auto* coeff = (U ? p.sw1 : p.sw2) + p.expert[e] * (N * K / 32U) + (K / 32U - 8U) * N + col * 2048U;
            asc_copy_gm2l1_align((__cbuf__ uint8_t*)scale, coeff, 1, 2048, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 2048, 2048);
            give<PIPE_MTE2, PIPE_FIX>(fix);
            bool deferred = false;
            for (unsigned i = 0; i < K / 256; ++i) {
                unsigned k = i + A - 1;
                if (k < K / 256)
                    fetch(e, k);
                else if (j + 1 < count) {
                    unsigned future = tile(j + 1);
                    if constexpr (U) {
                        static_assert(A == 2);
                        const unsigned fe = future / C;
                        // A local hint cannot consume an A slot. Commit the preload once only.
                        if (!p.live[fe] && uint32_t(AscendC::ReadGmByPassDCache(PackTailDispatch::word(
                                                        p.home, PackTailDispatch::sealOffset(fe))) >>
                                                    32) != p.seq)
                            deferred = true;
                        else {
                            acquire(future);
                            fetch(fe, 0);
                        }
                    } else {
                        if (k == K / 256)
                            acquire(future);
                        fetch(future / C, k - K / 256);
                    }
                }
                auto* a = (__cbuf__ int8_t*)(uintptr_t)(AB + bank * 256 * 256);
                auto* b = (__cbuf__ int8_t*)(uintptr_t)(slot * 65536);
                take<PIPE_MTE2, PIPE_MTE1>(bank);
                if (!rows) {
                    // Empty descriptor: retire the same credits but no matrix operations.
                    asc_sync_intra_wait(PIPE_MTE1, slot);
                    asc_sync_intra_arrive(PIPE_MTE1, 8 + slot);
                    give<PIPE_MTE1, PIPE_MTE2>(bank);
                    bank = bank + 1 == A ? 0 : bank + 1;
                    slot = slot + 1 == slots ? 0 : slot + 1;
                    continue;
                }
#pragma unroll
                for (unsigned h = 0; h < 2; h++) {
                    auto* l = (__ca__ int8_t*)(uintptr_t)(h * 32768U);
                    auto* r = (__cb__ int8_t*)(uintptr_t)(h * 32768U);
                    take<PIPE_M, PIPE_MTE1>(h);
                    asc_copy_l12l0a(l, a, 0, h * 4, mb, 4, mb, mb);
                    if (!h)
                        asc_sync_intra_wait(PIPE_MTE1, slot);
                    asc_copy_l12l0b(r, b, 0, h * 4, 16, 4, 16, 16);
                    if (h) {
                        asc_sync_intra_arrive(PIPE_MTE1, 8 + slot);
                        give<PIPE_MTE1, PIPE_MTE2>(bank);
                    }
                    give<PIPE_MTE1, PIPE_M>(h);
                    take<PIPE_MTE1, PIPE_M>(h);
                    bool last = i + 1 == K / 256 && h;
                    asc_mmad(acc, l, r, rows, 128, 256,
                             U ? asc_unit_flag_mode::DISABLE
                               : (last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP),
                             true, false, !i && !h);
                    give<PIPE_M, PIPE_MTE1>(h);
                }
                bank = bank + 1 == A ? 0 : bank + 1;
                slot = slot + 1 == slots ? 0 : slot + 1;
            }
            p.tick(rec, 3);
            take<PIPE_MTE2, PIPE_FIX>(fix);
            asc_copy_l12fb((__fbuf__ void*)0, scale, 1, 32, 0, 0);
            asc_set_l0c_copy_config(0, 0, false);
            asc_sync_pipe(PIPE_FIX);
            if constexpr (U)
                fence<PIPE_M, PIPE_FIX>(0);
            asc_sync_intra_wait(PIPE_FIX, 15);
            p.tick(rec, 4);
            if (!rows) {
                asc_sync_intra_arrive(PIPE_FIX, 5);
                if constexpr (U)
                    fence<PIPE_FIX, PIPE_M>(0);
            } else if constexpr (U) {
                asc_copy_l0c2ub((__ubuf__ bfloat16_t*)0, acc, 256, rows < 32U ? rows : 32U, 384, mb * 16, 0,
                                asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::DISABLE,
                                asc_quant_mode::VQS322BF16_PRE, asc_relu_pre_mode::NONE, false, true, false, false);
                asc_sync_intra_arrive(PIPE_FIX, 5);
                if (rows > 32U) {
                    asc_copy_l0c2ub((__ubuf__ bfloat16_t*)(32U * 768), acc + 32 * 16, 256, rows - 32, 384, mb * 16, 0,
                                    asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::DISABLE,
                                    asc_quant_mode::VQS322BF16_PRE, asc_relu_pre_mode::NONE, false, true, false, false);
                    asc_sync_intra_arrive(PIPE_FIX, 6);
                }
                fence<PIPE_FIX, PIPE_M>(0);
            } else {
                asc_copy_l0c2ub((__ubuf__ bfloat16_t*)0, acc, 256, rows, 384, mb * 16, 0,
                                asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE,
                                asc_quant_mode::VQS322BF16_PRE, asc_relu_pre_mode::NONE, false, true, false, false);
                asc_sync_intra_arrive(PIPE_FIX, 5);
            }
            give<PIPE_FIX, PIPE_MTE2>(fix);
            p.tick(rec, 5);
            if constexpr (U) {
                if (deferred) {
                    const unsigned future = tile(j + 1);
                    p.tick(rec, 7);
                    acquire(future);
                    fetch(future / C, 0);
                }
            }
        }
        for (unsigned i = 0; i < A; ++i)
            take<PIPE_MTE1, PIPE_MTE2>(i);
        for (unsigned i = 0; i < 2; ++i) {
            take<PIPE_M, PIPE_MTE1>(i);
            take<PIPE_FIX, PIPE_MTE2>(i);
        }
        asc_sync_pipe(PIPE_FIX);
        asc_set_mmad_direction_m();
    }
};
#endif

#ifdef __DAV_C310_VEC__
// FIX applies the same calibrated FP32 multiplier and BF16 cast as packTail.
// N256 is stored with 768 B row pitch, so the former int32 bank boundaries
// are released in 32-row stripes before decode.
__simd_vf__ inline void packRows(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, uint16_t count)
{
    auto mask = asc_create_mask_b8(PAT_ALL);
    for (uint16_t i = 0; i < count; ++i) {
        vector_uint8_t a, b;
        asc_loadalign(a, src + i * 768);
        asc_loadalign(b, src + i * 768 + 256);
        asc_storealign(dst + i * 512, a, mask);
        asc_storealign(dst + i * 512 + 256, b, mask);
    }
}
struct QuantWork {
    Part a;
    unsigned offered = 0, serial = 0;
    __aicore__ inline void encode(Plan& p, unsigned first, unsigned n, unsigned e, unsigned source)
    {
        // Reclaimed region [147,208) KiB after the last stripe of the previous FIX.
        const unsigned row = 8800U + p.lane * 128 + serial++;
        p.tick(row, 0);
        p.log(row, 2, e);
        p.log(row, 3, first);
        p.log(row, 4, n);
        p.log(row, 5, source);
        auto* src = (__ubuf__ uint8_t*)(147 * 1024);
        auto* dst = src + 32 * 1024;
        auto* sc = dst + 16 * 1024;
        fence<PIPE_MTE3, PIPE_MTE2>(7);
        fence<PIPE_V, PIPE_MTE2>(7);
        asc_copy_gm2ub_align(src, p.act + first * 3072, 1, n * 3072, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, n * 3072, n * 3072);
        fence<PIPE_MTE2, PIPE_V>(7);
        Liquid::Quant<0x4380>((__ubuf__ bfloat16_t*)src, (__ubuf__ uint16_t*)sc, (__ubuf__ uint16_t*)(sc + 1024),
                              (__ubuf__ int8_t*)dst, n * 1536U);
        fence<PIPE_V, PIPE_MTE3>(7);
        asc_copy_ub2gm_align(p.q + first * 1536, dst, n * 1536);
        asc_copy_ub2gm_align(p.qs + first * 48, sc, n * 48);
        p.tick(row, 1);
    }
    // Provision the same 6+22 owners as the variable BS path. Physical row
    // bases are fixed, but endpoints use only the expert's own released count.
    __aicore__ inline void segment(Plan& p, unsigned object, unsigned& lo, unsigned& hi, unsigned& e)
    {
        if (p.units < 20U) {
            e = p.lane;
            lo = p.rows[e];
            hi = lo + p.height(e);
            return;
        }
        // Two disjoint row intervals per expert, with identical per-row scales.
        if (p.lane < 6U) {
            if (object)
                trap();
            e = this->a.e;
            const unsigned h = p.height(e), half = p.lane & 1U;
            lo = p.rows[e] + h * half / 2U;
            hi = p.rows[e] + h * (half + 1U) / 2U;
            return;
        }
        bool head = p.lane < 6;
        unsigned n = head ? 6 : 22, l = head ? p.lane : p.lane - 6, range = head ? 9 : 11, base = head ? 0 : 9;
        unsigned x = l * range, y = x + range, local = x / n + object;
        e = base + local;
        unsigned a = x > local * n ? x - local * n : 0U, b = y > local * n + n ? n : y - local * n;
        unsigned h = p.height(e);
        lo = p.rows[e] + h * a / n;
        hi = p.rows[e] + h * b / n;
    }
    unsigned cur = 0, skip = 0;
    __aicore__ inline void offer(Plan& p, unsigned source)
    {
        if (cur >= a.limit || !p.upReady(a.e + cur))
            return;
        asc_sync_data_barrier(DSB_DDR);
        unsigned i, j, e;
        segment(p, cur, i, j, e);
        i += skip;
        unsigned n = j - i > 6 ? 6 : j - i;
        if (n)
            encode(p, i, n, e, source);
        offered += n;
        skip += n;
        if (i + n == j) {
            p.publish(p.quant + p.slot[e]);
            ++cur;
            skip = 0;
        }
    }
    __aicore__ inline void drain(Plan& p)
    {
        if (cur >= a.limit)
            return;
        bool later = cur + 1 < a.limit && !p.upReady(a.e + cur) && p.upReady(a.e + cur + 1);
        for (unsigned k = 0; k < a.limit - cur; ++k) {
            unsigned z = cur + (later ? 1U - k : k), e = a.e + z;
            unsigned event = p.units == 20U && p.lane < 6U && a.e >= 6U
                                 ? 12456U + p.lane
                                 : 12400U + p.lane * 2U + k + unsigned(p.units == 20U && p.lane < 6U && a.e >= 3U);
            p.tick(event, 0);
            p.log(event, 2, e);
            WaitUntilGmFlagEquals(p.up + p.slot[e], 12);
            asc_sync_data_barrier(DSB_DDR);
            p.tick(event, 1);
            unsigned i, j;
            segment(p, z, i, j, e);
            i += z == cur ? skip : 0;
            for (; i < j; i += 8)
                encode(p, i, j - i > 8 ? 8 : j - i, e, 0);
            p.publish(p.quant + p.slot[e]);
        }
    }
};
template <bool U> struct Produce {
    static constexpr unsigned slots = U ? 5U : 3U, halfK = U ? 32U : 12U, lead = slots * 2;
    Plan& p;
    QuantWork& q;
    unsigned slot, phase = 0;
    __aicore__ inline void open()
    {
        for (unsigned i = 0; i < 3; ++i) {
            give<PIPE_V, PIPE_MTE2>(i);
            give<PIPE_MTE3, PIPE_V>(i);
        }
        give<PIPE_V, PIPE_MTE2>(4);
        for (unsigned i = 0; i < 2; ++i)
            give<PIPE_MTE3, PIPE_V>(4 + i);
    }
    __aicore__ inline void close()
    {
        for (unsigned i = U ? 3 : 0; i < slots; ++i)
            asc_sync_intra_wait(PIPE_MTE3, 8 + i);
        for (unsigned i = 0; i < 3; ++i) {
            take<PIPE_V, PIPE_MTE2>(i);
            take<PIPE_MTE3, PIPE_V>(i);
        }
        take<PIPE_V, PIPE_MTE2>(4);
        for (unsigned i = 0; i < 2; ++i)
            take<PIPE_MTE3, PIPE_V>(4 + i);
        fence<PIPE_MTE3, PIPE_MTE2>(6);
    }
    __aicore__ inline void load(BytePtr w, unsigned i)
    {
        unsigned b = i % 3;
        take<PIPE_V, PIPE_MTE2>(b);
        asc_copy_gm2ub_align((__ubuf__ uint8_t*)(uintptr_t)(b * 17408U), w + i * 17408U, 1, 17408, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, 17408, 17408);
        give<PIPE_MTE2, PIPE_V>(b);
    }
    __aicore__ inline void emit(unsigned i)
    {
        unsigned b = i % 3, half = i & 1;
        auto* data = (__ubuf__ uint8_t*)(uintptr_t)(b * 17408U);
        auto* meta = (__ubuf__ uint16_t*)(data + 16384U);
        auto* dst = (__ubuf__ uint8_t*)(uintptr_t)(52224 + 32768 * b);
        take<PIPE_MTE2, PIPE_V>(b);
        take<PIPE_MTE3, PIPE_V>(b);
        asc_vf_call<Liquid::Packed::decode<256>>(data, meta, dst, uint16_t(8 * half));
        give<PIPE_V, PIPE_MTE2>(b);
        fence<PIPE_V, PIPE_MTE3>(b);
        if (!half)
            asc_sync_intra_wait(PIPE_MTE3, 8 + slot);
        asc_copy_ub2l1((__cbuf__ void*)(uintptr_t)(slot * 65536 + half * 32768), dst, 1, 1024, 0, 0);
        give<PIPE_MTE3, PIPE_V>(b);
        if (half) {
            asc_sync_intra_arrive(PIPE_MTE3, slot);
            slot = slot + 1 == slots ? 0 : slot + 1;
        }
    }
    __aicore__ inline void sendLead(BytePtr ptr, unsigned count)
    {
        for (unsigned i = 0; i < count; ++i) {
            load(ptr, i);
            if (i >= 2)
                emit(i - 2);
        }
        emit(count - 2);
        emit(count - 1);
    }
    __aicore__ inline unsigned tile(unsigned j) const
    {
        return U ? p.utile(j) : p.dtile(j);
    }
    __aicore__ inline unsigned label(unsigned t) const
    {
        return (U ? 0U : 240U) + t;
    }
    __aicore__ inline void beginAct(unsigned t)
    {
        p.tick(2200 + label(t), 0);
        asc_sync_intra_arrive(PIPE_MTE3, 15);
        take<PIPE_V, PIPE_MTE2>(4);
        if constexpr (U) {
            // The input scale is a FP32 in a 128-byte dispatch record.
            unsigned e = t / 12;
            p.acquire<true>(e);
            auto* buf = (__ubuf__ uint8_t*)(240U * 1024U);
            auto* src = p.sx + p.rows[e] * 128U;
            const unsigned n = p.height(e), l = p.left[e], right = n - l;
            if (l)
                asc_copy_gm2ub_align(buf, src, l, 32, 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 128, 32);
            if (right)
                asc_copy_gm2ub_align(buf + l * 32U, src + (PackTailDispatch::pitch - right) * 128U, right, 32, 0, 0,
                                     false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 128, 32);
            fence<PIPE_MTE2, PIPE_V>(4);
        }
        p.tick(2200 + label(t), 1);
    }
    __aicore__ inline void stripe(unsigned t, unsigned start)
    {
        unsigned e = t / (U ? 12 : 16), col = t % (U ? 12 : 16), height = p.height(e);
        if (!height && !start) {
            asc_sync_intra_wait(PIPE_V, 5);
            if constexpr (U)
                p.publish(p.up + p.slot[e]);
        }
        if (start >= height)
            return;
        unsigned n = height - start > 32 ? 32 : height - start;
        unsigned record = start == 224U ? 8050U + label(t) : 3100U + label(t) * 7U + start / 32U;
        p.tick(record, 0);
        if (!start)
            asc_sync_intra_wait(PIPE_V, 5);
        if (U && start == 32)
            asc_sync_intra_wait(PIPE_V, 6);
        auto* x = (__ubuf__ uint8_t*)(uintptr_t)(start * 768U);
        auto* y = (__ubuf__ uint8_t*)(uintptr_t)(208U * 1024 + phase * 16384U);
        take<PIPE_MTE3, PIPE_V>(4 + phase);
        p.tick(record, 1);
        if constexpr (U) {
            Activation::GatedActivationTileContext<bfloat16_t> c{};
            c.gate = (__ubuf__ bfloat16_t*)x;
            c.up = c.gate + 128;
            c.output = (__ubuf__ bfloat16_t*)y;
            c.topkWeights = (__ubuf__ float*)(240 * 1024) + start * 8;
            c.inputRowStrideElements = 384;
            c.outputRowStrideElements = 128;
            c.rowLoopCount = n;
            c.fullVectorLoopCount = 2;
            Activation::RunSwiGLU<bfloat16_t, false, false>(c, Activation::SwiGluParams{p.clamp});
        } else
            asc_vf_call<packRows>(x, y, uint16_t(n));
        fence<PIPE_V, PIPE_MTE3>(4 + phase);
        p.tick(record, 2);
        unsigned row = p.rows[e] + start;
        if constexpr (U)
            asc_copy_ub2gm_align(p.act + row * 3072 + col * 256, y, n, 256,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 3072, 256);
        else
            asc_copy_ub2gm_align((p.packet ? p.y + row * 8192U : HeadBase(*p.links, e) + 262144U + start * 8192U) +
                                     col * 512U,
                                 y, n, 512, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 8192, 512);
        give<PIPE_MTE3, PIPE_V>(4 + phase);
        phase ^= 1;
        if (start + n == height) {
            p.publish(U ? p.up + p.slot[e] : p.down + p.slot[e]);
            p.tick(2200 + label(t), 2);
        }
        p.tick(record, 3);
    }
    __aicore__ inline void window(BytePtr w, unsigned prev, bool consume)
    {
        if (consume) {
            beginAct(prev);
            stripe(prev, 0);
            stripe(prev, 32);
            stripe(prev, 64);
            fence<PIPE_V, PIPE_MTE2>(6);
        }
        load(w, 0);
        load(w, 1);
        // All three weight input buffers have the V -> MTE2 release.
        for (unsigned i = 0; i < halfK - lead; ++i) {
            if (i + 2 < halfK - lead)
                load(w, i + 2);
            // Before WBUF b2 writes up to 150528 B, V has consumed
            // through row 223 (172032 B). Release row 255 before Q.
            if (consume && i < 4U) {
                if (!i)
                    stripe(prev, 96U);
                stripe(prev, (i + 4U) * 32U);
            }
            if constexpr (U) {
                if (consume && (i == 4 || i == 10))
                    q.offer(p, i + 1);
            } else if (consume && i == 4U && p.units == 20U && p.lane < 6U) {
                // Stripe 6 consumed the last FIX rows at i=3. The three WBUF
                // slots end at 147 KiB. The next FIX has not received event 15.
                // Finish this Q before the first D3 input prefetch. The first
                // 48 D tiles use only Q0..2, already published after U.
                if (prev < 30U)
                    q.offer(p, 5U);
                else if (prev == 30U + p.lane) {
                    q.drain(p);
                    q.a = Part{0U, 1U, 6U + p.lane / 2U};
                    q.cur = q.skip = 0U;
                } else {
                    // A lane's D jobs 0..7 need Q0..2 and 8..15 need Q3..5.
                    // Q6 is fully published while supplying job 14. Q7 and
                    // Q8 may defer by zero or two more jobs per pair.
                    const unsigned deadline = (13U + 0U * (p.lane / 2U)) * 6U + p.lane;
                    if (prev < deadline)
                        q.offer(p, 5U);
                    else if (prev == deadline)
                        q.drain(p);
                }
            }
            emit(i);
        }
        if (consume)
            give<PIPE_V, PIPE_MTE2>(4);
    }
    __aicore__ inline void run()
    {
        open();
        unsigned count = U ? p.ucount() : p.dcount();
        for (unsigned j = 0; j < count; ++j) {
            unsigned t = tile(j), rec = 2800U + label(t);
            // Separate bank to avoid aliasing stripe records.
            rec = 7200U + label(t);
            BytePtr w = (U ? p.w1 : p.w2) + p.weight(t, U ? 12U : 16U) * (halfK * 17408U);
            p.log(rec, 4, p.lane);
            p.tick(rec, 0);
            if (U || j)
                sendLead(w, lead);
            p.tick(rec, 1);
            window(w + lead * 17408U, j ? tile(j - 1) : 0, j != 0);
            p.tick(rec, 2);
        }
        if constexpr (U) {
            p.tick(8000 + p.lane, 0);
            // All three slots are acquired on their normal credit before the D handoff.
            sendLead(p.w2 + p.weight(p.dtile(0), 16U) * (12 * 17408U), 6);
            p.tick(8000 + p.lane, 1);
        }
        unsigned t = tile(count - 1);
        beginAct(t);
        for (unsigned r = 0; r < 256; r += 32)
            stripe(t, r);
        give<PIPE_V, PIPE_MTE2>(4);
        fence<PIPE_V, PIPE_MTE2>(6);
        close();
    }
};
#endif

__aicore__ inline void run(Plan& p)
{
    unsigned b0 = (5 - p.ucount() * 16 % 5) % 5;
#ifdef __DAV_C310_VEC__
    QuantWork q{p.shard(9)};
    if (p.units == 20U && p.lane < 6U)
        q.a = Part{0U, 1U, p.lane / 2U};
    Produce<true> up{p, q, b0};
    up.run();
    // 12 is an MTE1->MTE3 weight credit on U, now fully retired.
    asc_sync_intra_arrive(PIPE_MTE3, 12);
    q.drain(p);
    fence<PIPE_MTE3, PIPE_MTE2>(6);
    p.log(8000 + p.lane, 2, q.offered);
    if (p.units == 20U && p.lane < 6U) {
        if (q.cur > 1U)
            trap();
        q.cur = q.skip = 0;
        q.a = Part{0U, 1U, 3U + p.lane / 2U};
    }
    Produce<false> down{p, q, 0};
    down.run();
    p.log(8000 + p.lane, 2, q.offered);
    asc_sync_pipe(PIPE_ALL);
#elif defined(__DAV_C310_CUBE__)
    Compute<true> up{p, b0};
    up.run();
    asc_sync_intra_wait(PIPE_S, 12);
    Compute<false> down{p, 0};
    down.run();
#endif
}
} // namespace PackTailGmm

} // namespace MegaMoeImpl
