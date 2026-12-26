// C310 nibble unpack sequence adapted from DeepGEMM-Ascend-public via DeepEP.
// Copyright (c) 2026 DeepSeek. MIT license, see ../LICENSE.DeepSeek.
#pragma once

#include "mx_mmad.hpp"

namespace MegaMoePanel {
namespace mx {

// Match the packed ring to L1B. Two expanded pages share the remaining
// space in alternating 256-byte vectors, so the vector writer and the
// UB-to-L1 reader operate on different stripes of each bank group.
constexpr uint32_t StripeBytes = sizeof(vector_int8_t);
constexpr uint32_t StripeBlocks = StripeBytes / 32U;
constexpr uint32_t ExpandedBase = Pages * Bank;
static_assert(StripeBytes == 256U && Page % StripeBytes == 0);
static_assert(ExpandedBase + 2U * Page <= PanelUbBytes);

// The packed weight stream pairs consecutive NZ *vectors* at preparation
// time. A single contiguous read supplies both destinations. The high
// nibble already has the correct sign bit; the low nibble needs one shift.
// After signed scaling retain only the sign and three magnitude bits.
// As before, E8M0 contains the compensating +6 exponent adjustment.
__simd_vf__ inline void unpackPage(__ubuf__ int8_t* packed, __ubuf__ uint8_t* nzBytes)
{
    constexpr uint32_t lanes = StripeBytes;
    constexpr uint32_t unroll = 16U;
    static_assert(Bank % (unroll * lanes) == 0U);
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_int8_t lift, lower, bits;
    asc_duplicate_scalar(lift, int8_t{4});
    asc_duplicate_scalar(lower, int8_t{2});
    asc_duplicate_scalar(bits, static_cast<int8_t>(0x9c));
    for (uint32_t group = 0; group < Bank / (unroll * lanes); ++group) {
#pragma unroll
        for (uint32_t i = 0; i < unroll; ++i) {
            vector_int8_t high, low;
            asc_loadalign_postupdate(high, packed, lanes);
            asc_shiftleft(low, high, lift, mask);
            asc_shiftright(high, high, lower, mask);
            asc_shiftright(low, low, lower, mask);
            asc_and(high, high, bits, mask);
            asc_and(low, low, bits, mask);
            asc_storealign_postupdate(nzBytes, reinterpret_cast<vector_uint8_t&>(low), 2U * lanes, mask);
            asc_storealign_postupdate(nzBytes, reinterpret_cast<vector_uint8_t&>(high), 2U * lanes, mask);
        }
    }
}

// Each packed slot has its own load credit. The expanded slots use
// independent credits because their lifetime ends only after the L1 copy.
struct Feeder {
    uint32_t turn = 0, target = 0;

    __aicore__ inline void send(__gm__ uint8_t* src, asc_load_l2_cache_mode hint)
    {
        const uint32_t raw = target;
        const uint32_t nzSlot = turn & 1U;
        const uintptr_t rawOffset = raw * Bank;
        const uintptr_t nzOffset = ExpandedBase + nzSlot * StripeBytes;
        auto* input = reinterpret_cast<__ubuf__ uint8_t*>(rawOffset);
        auto* output = reinterpret_cast<__ubuf__ uint8_t*>(nzOffset);
        waitFlag<PIPE_V, PIPE_MTE2>(raw);
        asc_copy_gm2ub_align(input, src, 1, Bank, 0, 0, false, hint, Bank, Bank);
        fence<PIPE_MTE2, PIPE_V>(raw);
        waitFlag<PIPE_MTE3, PIPE_V>(nzSlot);
        unpackPage(reinterpret_cast<__ubuf__ int8_t*>(input), output);
        signal<PIPE_V, PIPE_MTE2>(raw);
        fence<PIPE_V, PIPE_MTE3>(nzSlot);
        take<PIPE_MTE3>(0, target);
        auto* dst = l1<uint8_t>(BBase + target * Page);
        asc_copy_ub2l1(dst, output, Page / StripeBytes, StripeBlocks, StripeBlocks, 0);
        arrive<PIPE_MTE3>(0, target);
        signal<PIPE_MTE3, PIPE_V>(nzSlot);
        ++turn;
        target = target + 1 == Pages ? 0 : target + 1;
    }

    template <bool Trace>
    __aicore__ inline uint32_t run(const Flow& f, Clock<Trace>& clock)
    {
        asc_set_gm2ub_loop_size(1, 1);
#pragma unroll
        for (uint32_t i = 0; i < Pages; ++i) signal<PIPE_V, PIPE_MTE2>(i);
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) signal<PIPE_MTE3, PIPE_V>(i);
        Schedule tasks{};
        Tile task{};
        while (tasks.next(f, task)) {
            if (task.shared) continue;
            const Projection b(f, task);
            auto hint = asc_load_l2_cache_mode::NOTALLOC_KEEP;
            if (!task.lastPanel)
                hint = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            else if (!task.firstPanel)
                hint = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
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
        for (uint32_t i = 0; i < Pages; ++i) waitFlag<PIPE_V, PIPE_MTE2>(i);
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) waitFlag<PIPE_MTE3, PIPE_V>(i);
        asc_sync_pipe(PIPE_ALL);
        return tasks.encoded;
    }
};
}  // namespace mx

template <bool Trace>
__aicore__ inline uint32_t expand(const Flow& f, Clock<Trace>& clock)
{
    if constexpr (!Packed) {
        // run() already drained the routing VF before entering expand().
        mx::Feeder feeder{};
        return feeder.run(f, clock);
    }
    return 0U;
}
}  // namespace MegaMoePanel
