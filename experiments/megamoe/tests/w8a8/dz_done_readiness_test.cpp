// Copyright (c) 2026, FlexBal contributors
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>

#include "kernels/mega_moe/common/mega_moe_w8a8_dw2_ready.hpp"

namespace {
using namespace MegaMoeTrainW8A8;
using Flags = std::array<int32_t, 72>;

bool ReachAll(ProducerReadyLines lines, const Flags& observed)
{
    for (uint32_t i = 0; i < lines.count; ++i) {
        if (!lines.Reached(observed[i])) return false;
    }
    return true;
}

bool Dw2Ready(uint32_t expert, bool aggregate, int64_t launchedBlocks, const Flags& dy, const Flags& dz)
{
    const auto dyLines = Dw2DyReadyLines(launchedBlocks);
    return ReachAll(dyLines, dy) && ReachAll(Dw2DzDoneLines(expert, aggregate, 2 * dyLines.count), dz);
}

bool ContinueBorrow(ProducerReadyLines lines, uint32_t workers, const Flags& dy, const Flags& dz, uint32_t& cursor)
{
    while (cursor < workers + lines.count) {
        const bool isDz = cursor >= workers;
        if (isDz ? !lines.Reached(dz[cursor - workers]) : dy[cursor] < 1) return false;
        ++cursor;
    }
    return true;
}

void CheckSplitReadiness()
{
    TrainParams a{};
    a.world = 32;
    a.tokens = 4096;
    a.hidden = 3584;
    a.topk = 8;
    a.experts = 16;
    a.shared.f = a.ffn = 1792;
    constexpr uint32_t workers = 32;
    constexpr uint32_t vectors = 2 * workers;
    const auto dyLines = Dw2DyReadyLines(workers);
    const auto target = [&](uint32_t e) { return Dw2CubeDzLines(a, e, vectors, true, true); };
    for (uint32_t e = 0; e < a.experts; ++e) {
        const auto lines = target(e);
        const bool split = DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY || e == 0;
        assert(lines.count == (split ? 1U : 0U));
        if (split) assert(lines.required == static_cast<int32_t>(vectors));
        // All dY stores can retire before the last Hp producer. Without
        // a Cube wait the dY flags themselves must stay unpublished.
        Flags dy{}, dz{};
        dz[0] = vectors - 1;
        if (lines.count) dy.fill(1);
        uint32_t cursor = 0;
        assert(!(ReachAll(dyLines, dy) && ReachAll(lines, dz)));
        assert(!ContinueBorrow(lines, workers, dy, dz, cursor));
        assert(cursor == (split ? workers : 0U));
        assert(!ContinueBorrow(lines, workers, dy, dz, cursor));
        ++dz[0];
        dy.fill(1);
        assert(ReachAll(dyLines, dy) && ReachAll(lines, dz));
        assert(ContinueBorrow(lines, workers, dy, dz, cursor));
        assert(cursor == workers + lines.count);
        // The opposite arrival order must still require all dY producers.
        for (uint32_t late = 0; late < workers; ++late) {
            cursor = 0;
            dy[late] = 0;
            assert(!ReachAll(dyLines, dy));
            assert(!ContinueBorrow(lines, workers, dy, dz, cursor) && cursor == late);
            dy[late] = 1;
            assert(ContinueBorrow(lines, workers, dy, dz, cursor));
        }
    }
    assert(!Dw2CubeDzLines(a, 1, vectors, false, true).count);
    assert(!Dw2CubeDzLines(a, 1, vectors, true, false).count);
    assert(Dw2CubeDzLines(a, 0, vectors, false, false).count == vectors);
    assert(!Dw2CubeDzLines(a, 1, 56, true, true).count);
    for (auto* field : {&a.tokens, &a.topk, &a.experts, &a.shared.f}) {
        ++*field;
        assert(target(1).count == uint32_t(DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY));
        --*field;
    }
    ++a.fp32WeightGrad;
    assert(target(1).count == uint32_t(DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY));
    --a.fp32WeightGrad;
}

void Check(uint32_t workers, bool fastPath, uint32_t stripes)
{
    const int64_t launchedBlocks = workers;
    const auto dyLines = Dw2DyReadyLines(launchedBlocks);
    assert(dyLines.count == workers && dyLines.required == 1);
    const auto vectors = 2 * workers;
    const auto aggregate = AggregatesDzDone(fastPath, stripes);
    const auto lines = DzDoneLines(aggregate, vectors);
    assert(lines.count == (aggregate ? 1U : vectors));
    assert(lines.required == (aggregate ? static_cast<int32_t>(vectors) : 1));

    Flags dy{}, dz{};
    dy.fill(1);
    // In the aggregated layout only line 0 is ever written. In the ordinary
    // layout a long-complete line 0 does not cover the absent final producer.
    const uint32_t finalDzLine = aggregate ? 0U : vectors - 1;
    for (uint32_t i = 0; i < lines.count; ++i) dz[i] = lines.required;
    dz[finalDzLine] = lines.required - 1;
    assert(!Dw2Ready(0, aggregate, launchedBlocks, dy, dz));
    uint32_t cursor = 0;
    assert(!ContinueBorrow(lines, workers, dy, dz, cursor));
    assert(cursor == workers + finalDzLine);
    // The poll must remain on the missing line across retries.
    assert(!ContinueBorrow(lines, workers, dy, dz, cursor));
    assert(cursor == workers + finalDzLine);
    assert(ReachAll(Dw2DzDoneLines(8, aggregate, vectors), dz));
    assert(Dw2Ready(8, aggregate, launchedBlocks, dy, dz));

    dz[finalDzLine] = lines.required;
    assert(Dw2Ready(0, aggregate, launchedBlocks, dy, dz));
    assert(ContinueBorrow(lines, workers, dy, dz, cursor));
    assert(cursor == workers + lines.count);

    dy[workers - 1] = 0;
    for (uint32_t expert : {0U, 1U, 8U, 31U, 63U}) {
        cursor = 0;
        assert(!Dw2Ready(expert, aggregate, launchedBlocks, dy, dz));
        assert(!ContinueBorrow(Dw2DzDoneLines(expert, aggregate, vectors), workers, dy, dz, cursor));
        assert(cursor == workers - 1);
    }
}

void CheckIndependentStripes()
{
    for (uint32_t rows : {1024U, 1025U, 4096U, 15621U, 32928U, 78080U}) {
        const Dw2StripeInputs inputs{rows};
        const int32_t depth = (rows + 127U) / 128U;
        for (const auto dy : {depth - 1, depth}) {
            int32_t hp = 0;
            for (uint32_t t = 0; t < rows; t += 128U) {
                assert(!inputs.HpReady(hp));
                hp += rows - t < 128U ? rows - t : 128U;
            }
            assert(inputs.HpReady(hp) && inputs.DyReady(dy) == (dy == depth));
            assert(!inputs.HpReady(hp - 1));
        }
    }
    static_assert(!CanDeferGradFence(false, 15, 15, 13, 13));
    static_assert(!CanDeferGradFence(true, 13, 15, 13, 13));
    static_assert(!CanDeferGradFence(true, 15, 15, 12, 13));
    static_assert(CanDeferGradFence(true, 15, 15, 13, 13));
}

void CheckStripeOwnership()
{
    // Reverse lane order, including short final runs and stripes crossing
    // a run boundary. No publication may acknowledge another lane's store.
    for (uint32_t depth = 8; depth <= 610; ++depth) {
        const DyStripePlan plan(depth * 128U - (depth % 128U));
        assert(plan.depth == depth);
        std::array<uint32_t, 14> published{};
        std::array<bool, 14 * 610> written{};
        for (uint32_t i = 32; i > 0; --i) {
            uint32_t pending = 0;
            for (uint32_t t = (i - 1) * plan.run; t < depth * 14; t = plan.Next(t, 32)) {
                assert(!written[t]);
                written[t] = true;
                ++pending;
                const uint32_t count = plan.PublishCount(t);
                if (!count) continue;
                assert(count == pending);
                pending = 0;
                const uint32_t band = t / depth;
                published[band] += count;
                assert(published[band] <= depth);
                if (published[band] == depth)
                    for (uint32_t k = 0; k < depth; ++k) assert(written[band * depth + k]);
            }
            assert(!pending);
        }
        for (auto total : published) assert(total == depth);
    }
    for (uint32_t first = 0; first < 32; ++first) {
        const uint32_t count = (98 - first + 31) / 32;
        for (uint32_t mask = 0; mask < (1U << count); ++mask) {
            std::array<uint32_t, 4> writes{};
            for (uint32_t i = 0; i < count; ++i) writes[i] = (mask >> i) & 1U;
            uint32_t done = mask, next = 0;
            while (done) {
                if (!(done & 1U)) ++writes[next];
                ++next;
                done >>= 1;
            }
            for (; next < count; ++next) ++writes[next];
            for (uint32_t i = 0; i < count; ++i) assert(writes[i] == 1);
        }
    }
}

}  // namespace

int main()
{
    static_assert(WaitDzAtCube(0) && !WaitDzAtCube(1) && !WaitDzAtCube(8));
    CheckSplitReadiness();
    CheckIndependentStripes();
    CheckStripeOwnership();
    for (uint32_t workers : {1U, 28U, 32U, 36U}) {
        // None/unaligned F, F1536, Pangu F1792 and F2560. The flag layout
        // uses the local worker count and never assumes a group size or rank.
        for (uint32_t stripes : {0U, 6U, 7U, 10U}) {
            Check(workers, false, stripes);
            Check(workers, true, stripes);
        }
    }
    std::cout << "Aggregated and per-lane dZ readiness passed for blocking and borrowed dW2\n";
}
