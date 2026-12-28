// MX matrix pipeline. C310 FP4 expansion draws on the DeepEP LL
// implementation and DeepGEMM-Ascend-public, Copyright (c) 2026 DeepSeek (MIT).
#pragma once

#include "../common/mega_moe_panel_schedule.hpp"
#include "mx_mmad.hpp"
#include "weight_expand.hpp"

namespace MegaMoePanel {
namespace mx {

// Keep the L1, scale and L0 cursors live across both projections. An event
// belongs to a physical slot and is never reset at an expert boundary.
struct Engine {
    uint32_t page = 0, exponent = 0, bank = 0, serial = 0, upSerial = 0;
    bool routed = false;

    __aicore__ inline void begin()
    {
        asc_set_mmad_direction_n();
        asc_set_gm2l1_loop_size(1, 1);
#pragma unroll
        for (uint32_t i = 0; i < Pages + ScalePages; ++i) signal<PIPE_MTE1, PIPE_MTE2>(i);
        signal<PIPE_M, PIPE_MTE1>(0);
        signal<PIPE_M, PIPE_MTE1>(1);
    }

    __aicore__ inline void finish()
    {
        waitFlag<PIPE_M, PIPE_MTE1>(0);
        waitFlag<PIPE_M, PIPE_MTE1>(1);
#pragma unroll
        for (uint32_t i = 0; i < Pages + ScalePages; ++i) waitFlag<PIPE_MTE1, PIPE_MTE2>(i);
        // Drain even the credits that were never used on a short tail.
        take<PIPE_FIX>(Packed ? 0U : 1U, 0);
        take<PIPE_FIX>(1, 1);
        if constexpr (Packed) {
            take<PIPE_FIX>(0, 4);
            take<PIPE_FIX>(1, 5);
        }
        take<PIPE_FIX>(1, 2);
        take<PIPE_FIX>(1, 3);
        fence<PIPE_FIX, PIPE_S>(0);
    }

    template <bool Trace>
    __aicore__ inline void depend(const Flow& f, const Tile& t, Clock<Trace>& clock)
    {
        if (t.up && t.shared) return;
        const auto event = t.up ? WaitG1 : WaitG2;
        clock.start(event, t.block, t.column);
        if (t.up) {
            f.wait(Pulled, t.block, t.rows < Window::MatrixCores ? t.rows : Window::MatrixCores);
        } else {
            f.wait(t.shared ? SharedUp : Up, t.block, f.upCols());
            if (Packed && t.rows > 128) f.wait(t.shared ? SharedUpper : Upper, t.block, f.upCols());
        }
        clock.stop(event);
    }

    template <bool FourBit, bool Short, bool Compact = false, bool Trace>
    __aicore__ inline void issue(const Flow& f, const Tile& t, Clock<Trace>& clock)
    {
        using Op = Matrix<FourBit, Short, Compact>;
        // In a four-slice window the first and last consumers hit the same
        // page. Its last MTE1 credit therefore protects the next overwrite.
        static_assert(!Compact || (Short && Pages == 3 && Slice == 256));
        uint32_t inputPage = page;
        constexpr uint32_t pack = FourBit ? 2U : 1U;
        const Projection b(f, t);
        const bool supplied = !Packed && !t.shared;
        const auto event = t.shared ? (t.up ? SharedG1 : SharedG2) : (t.up ? G1 : G2);
        auto* x = f.input(t.shared, t.up, t.block);
        auto* sx = reinterpret_cast<__gm__ int16_t*>(f.scales(t.shared, t.up, t.block));
        auto* sb = b.scale + b.index * (b.k / 64) * Columns;
        const auto reuse = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        // Weight data and its scale follow the same expert lifetime.
        const auto hint = t.lastPanel ? asc_load_l2_cache_mode::NOTALLOC_KEEP : reuse;
        // G1 rotates its own slots. G2 and the issue watermark count all tasks.
        const uint32_t fixSequence = Packed && t.up ? upSerial++ : serial;
        // Two consecutive FP4 NZ strips share one 64 KiB L1 credit. G2
        // still ends in one K256 strip. FP8 uses the original page cadence.
        const bool streamPair = FourBit && (t.rows <= 64U || f.a.bs * f.routesN() > 2U * 256U * f.locals());
        const uint32_t window = streamPair ? 2U * Slice : Slice;
        static_assert(2U * Slice * Columns / 2U == Page && (64U * ScalePairs) % (2U * Slice) == 0);
        for (uint32_t k = 0; k < b.k; k += window) {
            const bool pair = streamPair && k + Slice < b.k;
            const uint32_t span = pair ? 2U * Slice : Slice;
            const bool newScales = k % (64U * ScalePairs) == 0;
            const uint32_t left = (b.k - k) / 64;
            const uint32_t pairs = left < ScalePairs ? left : ScalePairs;
            // The direct B read and all independent scale reads can overlap
            // input completion. A8 routed B instead comes from the sibling.
            if (!supplied) {
                waitFlag<PIPE_MTE1, PIPE_MTE2>(page);
                asc_copy_gm2l1_align(l1<uint8_t>(BBase + page * Page), b.page(k, pack), 1, span * Columns / pack, 0, 0,
                                     false, hint, Page, Page);
            }
            if (newScales) {
                waitFlag<PIPE_MTE1, PIPE_MTE2>(Pages + exponent);
                readExponents(BExp + exponent * ScalePage, sb + k / 64 * Columns, pairs, Columns, 0, hint);
            }
            if (!k) {
                depend(f, t, clock);
                clock.start(event, t.block, t.column);
            }
            const bool loadA = !Compact || (k & (4U * Slice - 1U)) == 0;
            if (supplied && loadA) waitFlag<PIPE_MTE1, PIPE_MTE2>(page);
            if (loadA) {
                inputPage = page;
                readInput<FourBit, Compact>(page, x + k / pack, b.k / pack, t.rows, Compact ? b.k - k : span);
            }
            // Routed A8 receives B on its sibling's channel. The other three
            // K steps already have their entire A and scale slices in L1.
            if (!supplied || loadA) signal<PIPE_MTE2, PIPE_MTE1>(page);
            if (newScales) {
                // G1 is [row, K/64], G2 is [K/64, 256] from the epilogue.
                auto* a = sx + k / 64 * (t.up ? 1U : Columns);
                readExponents(AExp + exponent * ScalePage, a, pairs, t.rows, t.up ? b.k / 32 : 0, reuse);
                signal<PIPE_MTE2, PIPE_MTE1>(Pages + exponent);
            }
            if (!supplied || loadA) waitFlag<PIPE_MTE2, PIPE_MTE1>(page);
#pragma unroll
            for (uint32_t step = 0; step < Slice; step += Op::K) {
                Op::multiply(f, t, fixSequence, page, exponent, bank, k + step, k + step + Op::K == b.k, inputPage);
                bank ^= 1U;
            }
            if constexpr (FourBit) {
                static_assert(Op::K == Slice);
                if (pair) {
                    Op::multiply(f, t, fixSequence, page, exponent, bank, k + Slice, k + span == b.k, page, true);
                    bank ^= 1U;
                }
            }
            if (supplied) arrive<PIPE_MTE1>(0, page);
            // Compact A with a sibling B provider acquires only the A
            // page, releasing its credit after the final L0A read. The last
            // group can also be a single slice (K2304).
            if (!supplied || !Compact || ((k + span) % (4U * Slice) == 0) || k + span == b.k)
                signal<PIPE_MTE1, PIPE_MTE2>(page);
            page = page + 1 == Pages ? 0 : page + 1;
            if ((k + span) % (64U * ScalePairs) == 0 || k + span == b.k) {
                signal<PIPE_MTE1, PIPE_MTE2>(Pages + exponent);
                exponent = (exponent + 1) % ScalePages;
            }
        }
        // This is an issue watermark. The actual payload is guarded by FIX.
        asc_store_dev(f.issued(), ++serial);
        clock.stop(event);
    }

    template <bool Trace>
    __aicore__ inline void run(const Flow& f, const Tile& t, Clock<Trace>& clock)
    {
        if constexpr (!Packed) {
            if (!t.shared && !routed) {
                // All shared G1 loads precede this release on MTE1. AIV0
                // starts with B page zero regardless of shared ownership.
                routed = true;
                page = 0;
#pragma unroll
                for (uint32_t i = 0; i < Pages; ++i) arrive<PIPE_MTE1>(0, i);
            } else if (t.shared && routed) {
                // Compact routed tiles return a local credit per A group,
                // while the feeder owns B credits per slice. Restart direct
                // loads on the last slice: its local credit follows every
                // routed MTE1 read, including those of the other B pages.
                page = page ? page - 1U : Pages - 1U;
                routed = false;
            }
        } else {
            if (!t.shared) {
                routed = true;
                if (t.rows <= 128)
                    issue<true, true>(f, t, clock);
                else
                    issue<true, false>(f, t, clock);
                return;
            }
            if (routed) {
                // FP8 loads A before consuming the two stripe credits. Its
                // first A slot may still be in use by a previous FP4 MMAD.
                // Order just the MTE1 reads, leaving MTE2 prefetch free.
                fence<PIPE_M, PIPE_MTE1>(2);
                routed = false;
            }
        }
        // With a three-page ring the first and last read of a compact
        // group must own the same credit. Other K tails use separate pages.
        const uint32_t remainder = (t.up ? f.width() : f.inner()) % (4U * Slice);
        if (t.rows <= 64U && remainder <= Slice)
            issue<false, true, true>(f, t, clock);
        else if (t.rows <= 128)
            issue<false, true>(f, t, clock);
        else
            issue<false, false>(f, t, clock);
    }
};

}  // namespace mx

template <bool Trace>
__aicore__ inline void compute(const Flow& f, Clock<Trace>& clock)
{
    mx::Engine engine{};
    Schedule tasks{};
    Tile task{};
    engine.begin();
    while (tasks.next(f, task)) engine.run(f, task, clock);
    engine.finish();
}

}  // namespace MegaMoePanel
