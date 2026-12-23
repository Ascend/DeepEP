// Schedule registered W4 panels. Keep the communication loop
// independent of the cube task iterator and pay for tracing only on request.
#pragma once
#include "common/mega_moe_constants.hpp"
#include "epilogue/quant/deepinfer_swiglu_quant.hpp"
#include "common/mega_moe_panel_schedule.hpp"
#include "cube/mx_pipeline.hpp"
#include "stage/mega_moe_panel_dispatch.hpp"
#include "stage/mega_moe_panel_combine.hpp"

namespace MegaMoePanel {

template<uint32_t Half, bool Trace>
__aicore__ inline void activate(const Flow& f, const Tile& tile, Clock<Trace>& clock, uint32_t sequence = 0)
{
    constexpr uint32_t lane = Packed && Half == 0 ? 0 : 1;
    constexpr uint32_t offset = Half * 128U;
    const mx::UpSlot slot{Half, sequence, !Packed && f.a.bs <= 64U && tile.rows <= 128U};
    const uint32_t base = slot.bank() * mx::Page;
    const uint32_t temp = 128 * 1024 + 1024 * slot.bank();
    auto* input = reinterpret_cast<__ubuf__ bfloat16_t*>(base);
    auto* data = reinterpret_cast<__ubuf__ uint8_t*>(base);
    auto* exponents = reinterpret_cast<__ubuf__ int16_t*>(temp);
    // A8 consumes both halves on AIV1 in V order. The last KiB before
    // the pull scratch holds one complete panel, independent of FIX.
    constexpr uint32_t routeBase = 131U << 10;
    static_assert(routeBase + 256U * sizeof(float) <= Puller::Data);
    const uint32_t weightOffset = Packed ? temp + 512U : routeBase + offset * sizeof(float);
    auto* weights = reinterpret_cast<__ubuf__ float*>(weightOffset);
    const auto rows = tile.rows - offset < 128U ? tile.rows - offset : 128U;
    clock.start(Activate, tile.block, tile.column);
    // For the lower A4 consumer, FIX proves routing-weight visibility
    // even when it can run ahead of the cube issue watermark.
    if constexpr (Packed && Half == 0) take<PIPE_V>(lane, slot.credit());
    if (!tile.shared && (Packed || Half == 0)) {
        // FIX credits cover the payload, not this independently prefetched
        // route-weight buffer. Wait for its previous vector consumer.
        fence<PIPE_V, PIPE_MTE2>(6U + Half);
        constexpr auto hint = Packed ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                                     : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        const uint32_t bytes = (Packed ? rows : tile.rows) * sizeof(float);
        constexpr uint32_t stride = Packed ? 512 : 1024;
        asc_copy_gm2ub_align(weights, f.weights(tile.block) + offset, 1, bytes, 0, 0, false, hint, stride, stride);
        signal<PIPE_MTE2, PIPE_V>(1);
    }
    if constexpr (!Packed || Half != 0) take<PIPE_V>(lane, slot.credit());
    if (tile.shared) {
        MegaMoeOptimizedImpl::DeepInferSwiGluQuant<false, false, false, true>(
            input, input + 128, data, exponents, nullptr, rows, 128, 256, 128, f.a.clamp);
    } else {
        if constexpr (Packed || Half == 0) waitFlag<PIPE_MTE2, PIPE_V>(1);
        MegaMoeOptimizedImpl::DeepInferSwiGluQuant<true, Packed, false, true>(
            input, input + 128, data, exponents, weights, rows, 128, 256, 128, f.a.clamp);
    }
    fence<PIPE_V, PIPE_MTE3>(1);
    const uint32_t bytes = Packed && !tile.shared ? 64 : 128;
    auto* dst = f.input(tile.shared, false, tile.block) + (offset * f.upCols() + tile.column) * bytes;
    auto* sf = reinterpret_cast<__gm__ int16_t*>(f.scales(tile.shared, false, tile.block)) +
               tile.column * 512 + offset;
    // G2 is read across all column owners, not just the preceding FIX owner.
    constexpr auto store = Packed ? static_cast<asc_store_l2_cache_mode>(12)
                                  : asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;
    asc_copy_ub2gm_align(dst, data, rows, bytes, store, f.upCols() * bytes, bytes);
    asc_copy_ub2gm_align(sf, exponents, 2, 2 * rows, store, 512, 256);
    arrive<PIPE_MTE3>(lane, slot.credit());
    clock.stop(Activate);
}

// Hand back each FIX slot on MTE3, then publish the dependency on the
// same queue behind its data and both planes of E8M0 scale factors.
__aicore__ inline void publishActivation(const Flow& f, const Tile& tile, bool upper)
{
    auto* value = reinterpret_cast<__ubuf__ uint32_t*>(130U << 10);
    const auto phase = tile.shared ? (upper ? SharedUpper : SharedUp) : (upper ? Upper : Up);
    asc_sync_pipe(PIPE_MTE3);
    asc_set_atomic_add_int32();
    asc_copy_ub2gm_align(f.line(phase, tile.block), value, 1, 32,
                         asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 32, 32);
    asc_set_atomic_none();
}

__aicore__ inline void initDelta(const Flow& f)
{
    auto* value = reinterpret_cast<__ubuf__ uint32_t*>(130U << 10);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) value[i] = i == 0;
    fence<PIPE_S, PIPE_MTE3>(0);
}

template<bool Trace>
__aicore__ inline void lower(const Flow& f, Clock<Trace>& clock)
{
    initDelta(f);
    arrive<PIPE_MTE3>(0, 0);
    arrive<PIPE_MTE3>(0, 4);
    uint32_t upSerial = 0;
    Schedule tasks{};
    Tile t{};
    if (Puller::striped(f)) {
        // The same two FIX credits cover shared and routed tiles. Do not
        // enqueue a vector wait for an input which this core must pull.
        // An issue watermark permits waiting; FIX still guards the data.
        Puller pull{};
        pull.init(f);
        uint32_t ordinal = 0;
        bool valid = false;
        while (!tasks.done || !pull.done) {
            if (!pull.done) pull.step(f, clock, true);
            if (tasks.done) continue;
            if (!valid) valid = tasks.tryNext(f, t);
            if (!valid) continue;
            if (t.up) {
                if (asc_load_dev(f.issued()) <= ordinal) continue;
                activate<0>(f, t, clock, upSerial++);
                publishActivation(f, t, false);
            }
            // The issue counter includes G2 even though its FIX is
            // acknowledged only by sub1. FIX bank rotation counts G1.
            ++ordinal;
            valid = false;
        }
        pull.finish(f);
        return;
    }
    while (tasks.next(f, t)) {
        if (!t.up) continue;
        activate<0>(f, t, clock, upSerial++);
        publishActivation(f, t, false);
    }
}

struct Consumer {
    Schedule tasks{};
    Tile t{};
    uint32_t retired = 0, upSerial = 0;
    bool valid = false;
    __aicore__ inline bool issued(const Flow& f)
    {
        if (!valid) valid = tasks.tryNext(f, t);
        return valid && asc_load_dev(f.issued()) != retired;
    }

    __aicore__ inline void acknowledgeDown(const Flow& f)
    {
        const auto id = 2U + (retired & 1U);
        take<PIPE_S>(1, id);
        arrive<PIPE_S>(1, id);
        f.mark(t.shared ? SharedDown : Down, t.block);
        ++retired;
        valid = false;
    }

    template<bool Trace>
    __aicore__ inline bool step(const Flow& f, Clock<Trace>& clock)
    {
        if (!issued(f)) return false;
        if (t.up) {
            // A8 uses the global issue sequence already maintained by Cube.
            if constexpr (!Packed) activate<0>(f, t, clock, retired);
            if (t.rows > 128) activate<1>(f, t, clock, upSerial);
            // Include lower-only M tails so the next two-half tile agrees with AIC.
            if constexpr (Packed) ++upSerial;
            if (!Packed || t.rows > 128) publishActivation(f, t, Packed);
            ++retired;
            valid = false;
        } else {
            // With a single shared panel this is the last tile on our
            // core. Leave its FIX credit for reduce() while still servicing
            // the remaining routed sends. No routed completion can follow.
            if (t.shared && f.a.bs <= 64U) return false;
            acknowledgeDown(f);
        }
        return true;
    }
};

template<bool Trace>
__aicore__ inline void service(const Flow& f, Clock<Trace>& clock)
{
    if constexpr (!Packed) arrive<PIPE_MTE3>(1, 0);
    arrive<PIPE_MTE3>(1, 1);
    if constexpr (Packed) arrive<PIPE_MTE3>(1, 5);
    arrive<PIPE_S>(1, 2);
    arrive<PIPE_S>(1, 3);
    initDelta(f);
    Puller pull{};
    Sender send{};
    Consumer consumer{};
    pull.init(f);
    send.init(f);
    // One shared panel requires at most one activation credit per core.
    // Feed the two initial routed panels before spending AIV1 cycles on
    // their return map or waiting for the shared FIX.
    if (f.a.bs <= 256) {
        while (pull.block < 2 && !pull.done) pull.step(f, clock);
        // A short source list can be drained before any down output
        // exists. Leave a credit for shared G1, then take a bounded burst
        // without polling FIX or SQ on each sparse panel. Fall back on
        // the first unavailable ticket or long per-owner interval.
        if (f.a.bs <= 64 && !pull.done) {
            if (f.sharedN() && (f.core & 15U) < f.upCols() / 2U) consumer.step(f, clock);
            for (uint32_t turn = 0; turn < 5 && !pull.done; ++turn) {
                if (!pull.step(f, clock) || pull.cursor != pull.limit) break;
            }
        }
    }
    while (!consumer.tasks.done || !pull.done || !send.done) {
        if (!pull.done) pull.step(f, clock);
        if (!consumer.tasks.done) consumer.step(f, clock);
        if (!send.done) send.step(f, clock);
        // Once the routed work is complete, the only remaining consumer
        // action is to acknowledge shared down FIX and mark SharedDown.
        // It uses scalar state exclusively, so reduction may own the UB.
        if (pull.done && send.done && consumer.valid && consumer.t.shared && !consumer.t.up) break;
    }
    pull.finish(f);
    asc_sync_pipe(PIPE_ALL);
    reduce(f, clock, 1, &consumer);
    // A tail owner can have no tokens or finish on an earlier shared M.
    while (!consumer.tasks.done) {
        if (consumer.issued(f)) consumer.acknowledgeDown(f);
    }
    send.finish(f);
}

// Every owner clears only its own stripe of the previous invocation.
// No live predicate reads that bank. All local work must retire before
// this stream can reuse it on the following invocation. Keeping the
// extent private avoids racing a late reader against a total() reset.
__aicore__ inline void retire(const Flow& f, uint32_t sub)
{
    const uint32_t id = f.core * 2U + sub;
    auto* generation = lifetime(f.a, id);
    const uint32_t extent = asc_load_dev(generation + 1);
    const uint32_t blocks = panelCount(asc_load_dev(f.total()));
    const Flow previous{f.a, f.core, f.epoch ^ 1U};
    asc_sync_pipe(PIPE_ALL);
    for (uint32_t i = id; i < 4 * extent + 12; i += 64U) {
        const uint32_t shift = i < 12 ? SharedSlots + i : i - 12;
        auto* p = previous.counter(shift);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) asc_store_dev(p + j * 32U, 0U);
    }
    if (id == 0) asc_store_dev(previous.total(), 0U);
    if (sub == 1) asc_store_dev(previous.issued(), 0U);
    asc_store_dev(generation + 1, blocks);
    asc_store_dev(generation, f.epoch);
    asc_sync_data_barrier(DSB_DDR);
}

template<bool Trace, bool SingleOwner>
__aicore__ inline void run(const Args& a)
{
    const uint32_t core = block_idx;
    if ASCEND_IS_AIC {
        const Flow f{a, core, asc_load_dev(lifetime(a, 2U * core)) + 1U};
        Clock<Trace> clock{a.timer, 3U * core};
        clock.start(Lifetime);
        compute(f, clock);
        arrive<PIPE_S>(0, 7);
        clock.stop(Lifetime);
    } else {
        const uint32_t sub = asc_get_sub_block_id();
        const uint32_t id = core * 2 + sub;
        const Flow f{a, core, asc_load_dev(lifetime(a, id)) + 1U};
        Clock<Trace> clock{a.timer, 3U * core + 1U + sub};
        clock.start(Lifetime);
        asc_set_gm2ub_loop_size(1, 1);
        asc_set_ub2gm_loop_size(1, 1);
        AscendC::SetCtrlSpr<60, 60>(0);
        if (sub == 0) {
            publish<SingleOwner>(f, clock);
            asc_sync_pipe(PIPE_ALL);
            if constexpr (Packed) lower(f, clock);
            else expand(f, clock);
            asc_sync_pipe(PIPE_ALL);
            reduce(f, clock, 0);
            take<PIPE_S>(0, 7);
        } else {
            service(f, clock);
        }
        retire(f, sub);
        clock.stop(Lifetime);
    }
}

}  // namespace MegaMoePanel
