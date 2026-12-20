// C310 nibble unpack sequence adapted from DeepGEMM-Ascend-public via DeepEP.
// Copyright (c) 2026 DeepSeek. MIT license, see LICENSE.
#pragma once

#include "cube_mx.hpp"

namespace NativeWave::LL {
namespace mx {

// Two E2M1 values per input byte, low nibble first. Duplicate each byte,
// align the selected sign bit, then place its three magnitude bits at [4:2].
// The E4M3 values are 1/64 of the originals. Packing compensates in B scales.
template<uint32_t Pitch>
__simd_vf__ inline void unpackPage(__ubuf__ int8_t* packed, __ubuf__ uint8_t* nzBytes)
{
    constexpr uint32_t lanes = sizeof(vector_int8_t);
    static_assert(lanes == 256U && Page % (8 * lanes) == 0);
    const auto all = asc_create_mask_b8(PAT_ALL);
    vector_int8_t lift, lower, keep;
    asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(lift), uint16_t{4});
    asc_duplicate_scalar(lower, int8_t{2});
    asc_duplicate_scalar(keep, static_cast<int8_t>(0x9c));
    for (uint32_t group = 0; group < Page / (8 * lanes); ++group) {
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            vector_int8_t x;
            asc_loadalign_upsample_postupdate(x, packed, lanes / 2);
            asc_shiftleft(x, x, lift, all);
            asc_shiftright(x, x, lower, all);
            asc_and(x, x, keep, all);
            asc_storealign_postupdate(nzBytes, reinterpret_cast<vector_uint8_t&>(x), Pitch, all);
        }
    }
}

// Read 256 compressed pairs at a time on small decode. Both nibbles
// follow the same signed right shift after interleaving the pair.
template<uint32_t Pitch>
__simd_vf__ inline void unpackPairs(__ubuf__ int8_t* packed, __ubuf__ uint8_t* nzBytes)
{
    constexpr uint32_t bytes = sizeof(vector_int8_t);
    static_assert(bytes == 256U && Page % (8U * bytes) == 0);
    const auto all = asc_create_mask_b8(PAT_ALL);
    vector_int8_t lift, lower, keep;
    asc_duplicate_scalar(lift, int8_t{4});
    asc_duplicate_scalar(lower, int8_t{2});
    asc_duplicate_scalar(keep, static_cast<int8_t>(0x9c));
    for (uint32_t group = 0; group < Page / (8U * bytes); ++group) {
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            vector_int8_t x, lo, left, right;
            asc_loadalign_postupdate(x, packed, bytes);
            asc_shiftleft(lo, x, lift, all);
            asc_intlv(reinterpret_cast<vector_uint8_t&>(left), reinterpret_cast<vector_uint8_t&>(right),
                      reinterpret_cast<vector_uint8_t&>(lo), reinterpret_cast<vector_uint8_t&>(x));
            asc_shiftright(left, left, lower, all);
            asc_shiftright(right, right, lower, all);
            asc_and(left, left, keep, all);
            asc_and(right, right, keep, all);
            asc_storealign_postupdate(nzBytes, reinterpret_cast<vector_uint8_t&>(left), Pitch, all);
            asc_storealign_postupdate(nzBytes, reinterpret_cast<vector_uint8_t&>(right), Pitch, all);
        }
    }
}

// AIV0 alone owns the full UB while producing B. Four compressed slots in
// the lower half feed two expanded slots in the upper half. For decode,
// interleave the two output pages by vector to steer them to different banks.
template<bool Striped, bool Pairs = false>
struct Feeder {
    uint32_t turn = 0, target = 0;

    __aicore__ inline void send(__gm__ uint8_t* src, asc_load_l2_cache_mode hint)
    {
        const uint32_t raw = turn & 3U;
        const uint32_t nzSlot = turn & 1U;
        const uintptr_t rawOffset = raw * Bank;
        const uintptr_t nzOffset = 2U * Page + nzSlot * (Striped ? 256U : Page);
        auto* input = reinterpret_cast<__ubuf__ uint8_t*>(rawOffset);
        auto* output = reinterpret_cast<__ubuf__ uint8_t*>(nzOffset);
        waitFlag<PIPE_V, PIPE_MTE2>(raw);
        asc_copy_gm2ub_align(input, src, 1, Bank, 0, 0, false, hint, Bank, Bank);
        fence<PIPE_MTE2, PIPE_V>(raw);
        waitFlag<PIPE_MTE3, PIPE_V>(nzSlot);
        if constexpr (Pairs) {
            unpackPairs<Striped ? 512U : 256U>(reinterpret_cast<__ubuf__ int8_t*>(input), output);
        } else {
            unpackPage<Striped ? 512U : 256U>(reinterpret_cast<__ubuf__ int8_t*>(input), output);
        }
        signal<PIPE_V, PIPE_MTE2>(raw);
        fence<PIPE_V, PIPE_MTE3>(nzSlot);
        take<PIPE_MTE3>(0, target);
        auto* dst = l1<uint8_t>(BBase + target * Page);
        if constexpr (Striped) {
            asc_copy_ub2l1(dst, output, Page / 256, 8, 8, 0);
        } else {
            asc_copy_ub2l1(dst, output, 8, Columns, 0, 0);
        }
        arrive<PIPE_MTE3>(0, target);
        signal<PIPE_MTE3, PIPE_V>(nzSlot);
        ++turn;
        target = target + 1 == Pages ? 0 : target + 1;
    }

    template<bool Trace>
    __aicore__ inline void run(const Flow& f, Clock<Trace>& clock)
    {
        asc_set_gm2ub_loop_size(1, 1);
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) signal<PIPE_V, PIPE_MTE2>(i);
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) signal<PIPE_MTE3, PIPE_V>(i);
        Schedule tasks{};
        Tile task{};
        while (tasks.next(f, task)) {
            if (task.shared) continue;
            const Projection b(f.a, task);
            auto hint = asc_load_l2_cache_mode::NOTALLOC_KEEP;
            if (f.a.bs > 128) {
                const uint32_t first = asc_load_dev(&f.panels()[task.block].first);
                const uint32_t total = asc_load_dev(f.prefix(task.expert) + 63);
                if (first + task.rows < total) hint = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                else if (first) hint = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            }
            clock.start(Expand, task.block, task.column);
            for (uint32_t k = 0; k < b.k; k += Slice) send(b.page(k, 2), hint);
            clock.stop(Expand);
        }
        // No routed tile means the cube never transferred the L1B pages.
        if (turn) {
#pragma unroll
            for (uint32_t i = 0; i < Pages; ++i) take<PIPE_MTE3>(0, i);
        }
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) waitFlag<PIPE_V, PIPE_MTE2>(i);
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) waitFlag<PIPE_MTE3, PIPE_V>(i);
        asc_sync_pipe(PIPE_ALL);
    }
};
}  // namespace mx

template<bool Trace>
__aicore__ inline void expand(const Flow& f, Clock<Trace>& clock)
{
    if constexpr (!Packed) {
        // run() already drained the routing VF before entering expand().
        if (f.a.bs <= 32U) {
            mx::Feeder<true, Local == 7> feeder{};
            feeder.run(f, clock);
        } else if (Local == 7 && f.a.bs <= 64U) {
            mx::Feeder<false, true> feeder{};
            feeder.run(f, clock);
        } else {
            mx::Feeder<false> feeder{};
            feeder.run(f, clock);
        }
    }
}
}  // namespace NativeWave::LL
