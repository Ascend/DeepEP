// Copyright (c) 2026, FlexBal contributors
// Exercise the production Cube poller with delayed, out-of-order producers.
#include <array>
#include <cassert>
#include <cstdint>

#include "kernels/mega_moe/common/mega_moe_w8a8_cube_schedule.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_dw1_ready.hpp"

namespace {
using namespace MegaMoeTrainW8A8;
namespace Catlass {
struct GemmCoord {
    uint32_t i, j, k;
    uint32_t m() const { return i; }
    uint32_t n() const { return j; }
};
}
// Bijective test swizzle. A job's ordinal is deliberately not its column.
Catlass::GemmCoord WeightBlockCoord(Catlass::GemmCoord, uint32_t job)
{
    const auto p = (job * 37U + 17U) % 196U;
    return {p / 14U, p % 14U, 0};
}
struct FusedTrain {
    struct { uint32_t experts = 16, hidden = 3584, ffn = 1792; } a;
    struct { bool SharedHome(uint32_t e) const { return e == 3; } } gradientTiles_;
    static constexpr uint32_t WGRAD_READY = 6;
    ReadyDw1State readyDw1_;
    int32_t aggregate[16]{}, panels[16][14]{}, dz[16][7]{};
    uint32_t rows[16]{}, dw1BlockedX_ = 0, dw1BlockedDz_ = 0;
    uint32_t BackwardExpert(uint32_t visit) const { return (visit + 8U) % 16U; }
    uint32_t GetBlockNum() const { return 32U; }
    uint32_t Dw2Jobs() const { return 98U; }
    uint32_t DzStripes() const { return 7U; }
    uint32_t Rows(uint32_t e) const { return rows[e]; }
    uintptr_t FlagAddress(uint32_t section, uint32_t e, uint32_t worker)
    {
        assert(section == WGRAD_READY && worker == 0U);
        return reinterpret_cast<uintptr_t>(&aggregate[e]);
    }
    int32_t* XStripeLine(uint32_t e, uint32_t n)
    {
        assert((readyDw1_.xStriped & (1U << e)) && n < 14U);
        return &panels[e][n];
    }
    int32_t* DzStripeReady(uint32_t e, uint32_t m)
    {
        assert(m < 7U);
        return &dz[e][m];
    }
    int32_t ReadGmByPassDCache(int32_t* p) { return *p; }
    bool FindReadyDw1(bool);
};
#define __aicore__
#define __gm__
#include "dw1_poll_device.hpp"
#undef __gm__
#undef __aicore__

void Check(uint32_t rows, uint32_t slot, bool striped)
{
    std::array<uint32_t, 196> writes{};
    for (uint32_t first = 0; first < 32; ++first) {
        FusedTrain k{};
        auto& q = k.readyDw1_;
        q.first[slot] = first;
        q.exhausted = LowBits(16) ^ (1U << slot);
        q.xStriped = striped ? 1U << slot : 0U;
        k.rows[slot] = rows;
        const int depth = (rows + 127U) / 128U;
        const auto c = WeightBlockCoord({}, first);
        // Full K, including the last scale and zero pad, must be visible.
        k.panels[slot][c.n()] = depth - 1;
        k.dz[slot][c.m() % 7] = rows;
        k.aggregate[slot] = 31;
        assert(!k.FindReadyDw1(false));
        k.panels[slot][c.n()] = depth;
        k.dz[slot][c.m() % 7] = rows - 1;
        assert(!k.FindReadyDw1(false));
        k.dz[slot][c.m() % 7] = rows;
        assert(k.FindReadyDw1(true) == (striped && (slot >= 8 || slot == 3)));
        // The speculative selection above was cancelled. Nothing retired.
        assert(!q.retired[slot]);
        assert(k.FindReadyDw1(false) == striped);
        if (striped) {
            assert(q.job == first && q.expert == slot && !q.xReady);
            ++writes[q.job];
            q.Retire();
        }
        for (uint32_t n = 0; n < 14; ++n) {
            k.panels[slot][13 - n] = depth;
            k.dz[slot][(n * 3) % 7] = rows;
            if (n % 3 || !k.FindReadyDw1(false)) continue;
            const auto coord = WeightBlockCoord({}, q.job);
            assert(striped && k.panels[slot][coord.n()] == depth && k.dz[slot][coord.m() % 7] == int(rows));
            assert(q.job % 32 == first && q.expert == slot);
            ++writes[q.job];
            q.Retire();
        }
        k.aggregate[slot] = 32;
        if (k.FindReadyDw1(false)) {
            assert(q.xReady & (1U << slot));
            ++writes[q.job];
            q.Retire();
        }
        // Final drain only writes holes. All producers have completed.
        for (uint32_t job = first; job < 196; job += 32)
            if (!(q.retired[slot] & (1U << (job / 32)))) ++writes[job];
    }
    for (auto n : writes) assert(n == 1);
}
}  // namespace

int main()
{
    for (auto rows : {1U, 63U, 64U, 65U, 127U, 128U, 129U, 255U, 256U, 257U,
                      2047U, 2048U, 2049U, 3515U, 7548U, 11418U, 32768U}) {
        for (auto e : {3U, 6U, 8U, 9U}) {
            Check(rows, e, false);
            if (rows >= 2048U) Check(rows, e, true);
        }
    }
}
