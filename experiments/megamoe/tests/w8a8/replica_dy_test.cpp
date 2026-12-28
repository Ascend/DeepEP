// Copyright (c) 2026, FlexBal contributors
// Replay the production visit loop and row publications with synchronous
// transfers. Each AIV1 has its own two event credits and W2 slot bitmap.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#include "kernels/mega_moe/common/mega_moe_flexbal_training.hpp"
#include "kernels/mega_moe/stage/mega_moe_staged_wave_backward.hpp"

#define __aicore__
#define __gm__
#define DEEPEP_MEGAMOE_UDMA 1
namespace {
using U = uint32_t;
struct Params {
    U world, experts, ffn, rank = 0, maps = 0, mapStride = 1, ranksPerNode = 8, dispatchQpPlan = 0;
    U udmaStages = 1;
    bool balanceMap = true, flexbalFastPath = true;
};
namespace MegaMoeTransport {
constexpr U BackwardDispatch = 1;
bool UseW8A8UdmaSchedule(U) { return true; }
U W8A8GetSourceWorker(const Params&, U worker, U, U) { return worker; }
}
namespace AscendC {
void AtomicAdd(int32_t* ptr, int32_t count) { *ptr += count; }
}
namespace MegaMoeTrainTimer { constexpr U AIV_BW_DISPATCH = 1; }
struct MegaMoeTrainTimerPassiveScope { MegaMoeTrainTimerPassiveScope(...) {} };
struct Timer { void SetWave(int) {} };
constexpr U DISPATCH_ROW_READY = 1, DISPATCH_EXPERT_DONE = 2, EVENT_ID0 = 0, EVENT_ID1 = 1;
enum class HardEvent { MTE3_MTE2 };

struct FusedTrain {
    Params a;
    bool interleaved = false, compatible = true;
    Timer* timer_ = nullptr;
    U firstBackwardExpert_ = 0, lane = 0, plans = 0, pulls = 0, credits = 0, prefix = 0;
    std::vector<U> rows, pulled, covered;
    std::vector<std::vector<int32_t>> ready;
    template <HardEvent> void SyncFunc() { assert(!credits); }
    template <HardEvent> void SetFlag(U i) { assert(!(credits & (1U << i))); credits |= 1U << i; }
    template <HardEvent> void WaitFlag(U i) { assert(credits & (1U << i)); credits ^= 1U << i; }
    U GetBlockNum() const { return 32; }
    U VCore() const { return lane * 2 + 1; }
    bool UsesFlexTrainingProfile() const { return MegaMoeFlexTrain::kOnly || compatible; }
    bool UsesReplicaSchedule() const { return true; }
    bool DispatchBf16() const { return false; }
    U SaveMode() const { return 1; }
    bool HasSavedGateUp(U) const { return true; }
    U BackwardExpert(U v) const { return (v + firstBackwardExpert_) % a.experts; }
    U Rows(U e) const { return rows.at(e); }
    U Begin(U e) const { U n = 0; for (U i = 0; i < e; ++i) n += Rows(i); return n; }
    U Total() const { return Begin(a.experts); }
    U SourceRow(U e, U peer) const { return Rows(e) * peer / a.world; }
    U BackwardUdmaQueue() const { return lane; }
    U I32(U ptr, uint64_t i) const {
        if (!ptr) return 0;
        if (i < 32) return (i + 7) % 32;
        const U n = i - 32;
        return n + n / 3;  // One extra weight on every third lane.
    }
    void PrepareWavePlans() { assert(++plans == 1); }
    void ReplayBeforeDispatch() { assert(false); }
    void PublishFlag(...) { assert(false); }
    template <bool Interleaved = false, class Fn> void ForEachExpertPeerRange(U, U, U, Fn) { assert(false); }
    int32_t* FlagAddress(U section, U e, U tile) {
        assert(section == DISPATCH_ROW_READY);
        return &ready.at(e).at(tile);
    }
    void pullWeights(U matrix, U first, U limit) {
        assert(matrix == 1 && !credits);
        assert(!pulls || (plans == 1 && prefix == (Rows(a.experts / 2) + 255) / 256));
        ++pulls;
        for (U e = std::max(first, a.experts / 2); e < std::min(limit, a.experts); ++e)
            if (Rows(e)) assert(++pulled[e] == 1);
    }
    MegaMoeImpl::StagedBackwardWavePlan<256> LoadWavePlan(U e, U m, U preceding) {
        assert(plans == 1 && prefix == preceding);
        if (e >= a.experts / 2) assert(pulled[e] == 1);
        if (interleaved && e == a.experts / 2) assert(!prefix && !pulled[e + 1] && pulls == 1);
        prefix += (m + 255) / 256;
        return {m, a.ffn, GetBlockNum(), m / 3, preceding};
    }
    void DispatchDy(U e, U first, U count, U&, bool) {
        assert(credits == 3 && count && first + count <= Rows(e));
        for (U i = 0; i < count; ++i) assert(++covered.at(Begin(e) + first + i) == 1);
    }
    U DispatchTiles(U, U, U);
    void Check(bool expectedPair) {
        const bool splitReplicaWeights = true, sender = true;
        const U w2Workers = 0;
        interleaved = UsesFlexTrainingProfile() && expectedPair;
        covered.resize(Total());
        for (auto m : rows) ready.emplace_back((m + 255) / 256);
        for (lane = 0; lane < GetBlockNum(); ++lane) {
            pulled.assign(a.experts, 0);
            plans = pulls = prefix = 0;
#include "dispatch_passes.inc"
            assert(!credits && plans == 1 && pulls == (interleaved ? 2U : 1U));
            for (U e = a.experts / 2; e < a.experts; ++e) assert(pulled[e] == U(Rows(e) != 0));
        }
        for (auto n : covered) assert(n == 1);
        for (U e = 0; e < a.experts; ++e)
            for (U row = 0; row < Rows(e); row += 256)
                assert(U(ready[e][row / 256]) == std::min(256U, Rows(e) - row));
    }
};
#include "dispatch_tiles.inc"

void Run(U world, U ffn, std::vector<U> guests, bool pair)
{
    const U home = 256 / world;
    for (U weighted : {0U, 1U}) {
        FusedTrain op{{world, 2 * home, ffn}};
        op.a.dispatchQpPlan = weighted;
        op.rows.resize(2 * home);
        for (U e = 0; e < home; ++e) op.rows[e] = e % 3 ? 257U : 0U;
        std::copy(guests.begin(), guests.end(), op.rows.begin() + home);
        op.firstBackwardExpert_ = op.Total() > op.Begin(home) ? home : 0;
        op.Check(pair);
        if (!MegaMoeFlexTrain::kOnly && pair) {
            FusedTrain fallback{op.a};
            fallback.compatible = false;
            fallback.rows = op.rows;
            fallback.firstBackwardExpert_ = home;
            fallback.Check(false);
        }
    }
}
}  // namespace

int main()
{
    for (U ffn : {1792U, 2560U}) {
        for (U world : {16U, 32U, 64U, 128U}) {
            Run(world, ffn, {}, false);
            Run(world, ffn, {11418}, false);
            Run(world, ffn, {1, 1}, true);
            Run(world, ffn, {0, 512}, false);
            Run(world, ffn, {11418, 3515}, true);
            if (world < 128U) {
                Run(world, ffn, {1, 0, 1}, false);
                Run(world, ffn, {8192, 1024, 1}, false);
            }
        }
        Run(32, ffn, {9489, 164}, true);
        Run(32, ffn, {22867, 2142}, true);
    }
}
