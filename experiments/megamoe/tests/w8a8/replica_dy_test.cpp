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
#include "kernels/mega_moe/common/mega_moe_transport.hpp"
#include "kernels/mega_moe/common/mega_moe_udma_qp.hpp"
#include "kernels/mega_moe/common/mega_moe_replay_peer_range.hpp"
namespace {
using U = uint32_t;
struct Params {
    U world, experts, ffn, rank = 0, maps = 0, mapStride = 1, ranksPerNode = 8, dispatchQpPlan = 0;
    U udmaStages = MegaMoeTransport::kW8A8Default | MegaMoeTransport::kW8A8UdmaTuning |
                   MegaMoeTransport::kW8A8UdmaSchedule;
    U saveMode = 1;
    bool balanceMap = true, flexbalFastPath = true;
};
namespace AscendC {
void AtomicAdd(int32_t* ptr, int32_t count) { *ptr += count; }
}
namespace MegaMoeTrainTimer { constexpr U AIV_BW_DISPATCH = 1; }
struct MegaMoeTrainTimerPassiveScope { MegaMoeTrainTimerPassiveScope(...) {} };
struct Timer { void SetWave(int) {} };
constexpr U DISPATCH_ROW_READY = 1, DISPATCH_EXPERT_DONE = 2, EVENT_ID0 = 0, EVENT_ID1 = 1;
enum class HardEvent { MTE3_MTE2 };
enum class MemDsbT { ALL };
template<MemDsbT> void DataSyncBarrier() {}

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
    bool UsesWaveBackwardParams(const Params&) const { return true; }
    U BackwardExpert(U v) const { return (v + firstBackwardExpert_) % a.experts; }
    U Rows(U e) const { return rows.at(e); }
    U Begin(U e) const { U n = 0; for (U i = 0; i < e; ++i) n += Rows(i); return n; }
    U Total() const { return Begin(a.experts); }
    U SourceRow(U e, U peer) const { return Rows(e) * peer / a.world; }
    U I32(U ptr, uint64_t i) const {
        assert(ptr == a.maps && i < Total());
        if (ptr == 3) return static_cast<U>(i / 32U);  // One full self stripe per worker.
        return ptr == 2 ? a.ranksPerNode : ptr;  // Self, local peer or next node.
    }
    void PrepareWavePlans() { assert(++plans == 1); }
    void ReplayBeforeDispatch() { assert(false); }
    void PublishFlag(...) { assert(false); }
    U BackwardUdmaQueue() const {
        return MegaMoeImpl::W8A8UdmaQueueForOwner(lane, a.rank, a.world, a.ranksPerNode, GetBlockNum());
    }
    template <bool Dy = false, class Visit> void ForEachExpertPeerRange(U, U, U, const Visit&) const;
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
    void DispatchDy(U e, U first, U count, U&, bool remote) {
        const U lanes = MegaMoeTransport::SparseQpLanes(a.udmaStages);
        const U peer = I32(a.maps, Begin(e) + first);
        assert(remote == MegaMoeUdmaPlan::UseUdmaForPeer(a.rank, peer, a.world, a.ranksPerNode, lanes));
        if (lanes && remote) {
            const auto mask = MegaMoeUdmaPlan::TokenPeerMask(a.rank, peer, a.world, a.ranksPerNode, GetBlockNum(), lanes);
            assert(mask & (1ULL << BackwardUdmaQueue()));
        }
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
    for (U remote : {0U, 1U, 2U}) {
        FusedTrain op{{world, 2 * home, ffn}};
        op.a.maps = remote;
        op.rows.resize(2 * home);
        for (U e = 0; e < home; ++e) op.rows[e] = e % 3 ? 257U : 0U;
        std::copy(guests.begin(), guests.end(), op.rows.begin() + home);
        op.firstBackwardExpert_ = op.Total() > op.Begin(home) ? home : 0;
        op.Check(pair);
        FusedTrain sparse{op.a};
        sparse.a.udmaStages = MegaMoeTransport::WithSparseQpLanes(op.a.udmaStages, 4U);
        sparse.rows = op.rows;
        sparse.firstBackwardExpert_ = op.firstBackwardExpert_;
        sparse.Check(pair);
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
    // Synthetic 64-node map: one span per node plus self takes nonzero
    // quartets past the 64-entry collection buffer. Verify both flushes.
    FusedTrain many{{512U, 2U, 2048U}};
    many.a.maps = 3U;
    many.a.udmaStages = MegaMoeTransport::WithSparseQpLanes(many.a.udmaStages, 4U);
    many.rows = {many.a.world * 32U, 0U};
    many.Check(false);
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
