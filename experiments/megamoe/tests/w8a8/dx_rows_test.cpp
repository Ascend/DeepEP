// Exercise the production dX sender with host counters and one nonempty
// expert. A repeated or prematurely sent half is an error.
#include <cassert>
#include <cstdint>
#include <vector>

#define DEEPEP_MEGAMOE_UDMA 1
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "flexbal_train_policy.hpp"
#include "kernels/mega_moe/common/mega_moe_udma_qp.hpp"
#include "kernels/mega_moe/common/mega_moe_flexbal_training.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_saved_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_vector_pipeline.hpp"

#define __aicore__
#define __gm__
namespace MegaMoeTrainW8A8 {
constexpr uint32_t PIPE_ALL = 0, DISPATCH_ROW_READY = 1, DZ_DONE = 2;
enum class MemDsbT { ALL };
template <MemDsbT> void DataSyncBarrier() {}
template <uint32_t> void PipeBarrier() {}
int32_t ReadGmByPassDCache(int32_t* p) { return *p; }
namespace MegaMoeTrainTimer { constexpr int AIV_BW_DP_SEND = 0; }
struct MegaMoeTrainTimerPassiveScope { MegaMoeTrainTimerPassiveScope(...) { assert(false); } };

struct FusedTrain {
    TrainParams a{};
    uint32_t worker = 0, hotExpert_ = UINT32_MAX, dxSentHalf_ = 0;
    FlexDxWindow flexDx_;
    uint32_t rows = 0, early = 0, paired = 0;
    int32_t ready[8][3]{};
    std::vector<uint8_t> sent;
    void* timer_ = nullptr;
    uint32_t VCore() const { return 2 * worker + 1; }
    uint32_t GetBlockNum() const { return kFlexWorkers; }
    uint32_t VCores() const { return 2 * GetBlockNum(); }
    uint32_t BackwardExpert(uint32_t visit) const { return visit; }
    uint32_t Rows(uint32_t e) const { return e == 1 ? rows : 0; }
    int32_t* FlagAddress(uint32_t section, uint32_t e, uint32_t tile) {
        assert(section == DISPATCH_ROW_READY && e == 1 && tile < 8);
        return ready[tile];
    }
    void RetireDxPut() { assert(false); }
    void ComputeDp(...) { assert(false); }
    bool SendNextDxTile(...) { assert(false); return false; }
    bool readyGrad_ = false;
    bool HasRoutedFlexReplay() const { return false; }
    bool PeerwiseSourceReady() const;
    bool UsesReplayRowReady(uint32_t) const;
    bool SendFlexDxGroup(uint32_t, uint32_t, uint32_t&, bool);
    void SendDxRows(uint32_t e, uint32_t first, uint32_t count, uint32_t col, uint32_t width, bool) {
        assert(e == 1 && count && first + count <= rows);
        const auto sparse = MegaMoeTransport::SparseQpLanes(a.udmaStages);
        if (sparse) {
            // All lanes see the full group. Alternate remote and local peer runs.
            assert(first % 256U == 0 && count == (rows - first < 256U ? rows - first : 256U));
            assert(col == 0 && width == a.hidden);
            const auto peer = a.rank ^ ((first / 256U) % 2U ? 1U : 9U);
            uint32_t lane = worker, lanes = GetBlockNum();
            if (MegaMoeUdmaPlan::UseUdmaForPeer(a.rank, peer, a.world, 8, sparse)) {
                const auto qp = MegaMoeImpl::W8A8UdmaQueueForOwner(worker, a.rank, a.world, 8, lanes);
                if (!MegaMoeUdmaPlan::TokenPeerLane(a.rank, peer, qp, a.world, 8, lanes, sparse, lane)) return;
                lanes = sparse;
            }
            const auto sub = MegaMoeImpl::GetBalancedTokenRange(count, lane, lanes);
            if (!sub.count) return;
            first += sub.start;
            count = sub.count;
        } else if (UsesDxTeams() && first / 256U < rows / 256U) {
            const uint32_t lanes = UsesDxTeam16() ? 16U : 8U;
            assert(count == 256U / lanes && first % count == 0U && col == 0U && width == a.hidden);
            assert(worker / lanes == first / 256U % (kFlexWorkers / lanes) && worker % lanes == first % 256U / count);
        } else {
            assert(count <= 8U);
        }
        assert(col % kDxHalfColumns == 0 && width % kDxHalfColumns == 0 && width && col + width <= a.hidden);
        if (width == 2 * kDxHalfColumns) ++paired;
        if (UsesUdmaDxHalves() && ready[first / 256][col ? 1 : 2] < int32_t(kDxHalfTiles)) ++early;
        for (uint32_t i = first; i < first + count; ++i) {
            for (uint32_t j = col; j < col + width; j += kDxHalfColumns) {
                const uint32_t half = j / kDxHalfColumns;
                if (UsesUdmaDxHalves()) assert(ready[i / 256][1 + half] == int32_t(kDxHalfTiles));
                else assert(ready[i / 256][1] == int32_t(a.hidden / 256));
                assert(!(sent[i] & (1U << half)));
                sent[i] |= 1U << half;
            }
        }
    }
#include "dx_methods.hpp"
};
#include "dx_rows_device.hpp"
}  // namespace MegaMoeTrainW8A8

void CheckRows(uint32_t world, bool fp32, bool external = false, bool sparse = false)
{
    using namespace MegaMoeTrainW8A8;
    using namespace deepep::megamoe::flexbal;
    for (const bool wide : {false, true}) {
        // With kFlexDx enabled in kBackwardPipeline, wide H=7168 retains whole-row dX.
        const bool split = false;
        for (uint32_t rank : {0U, 1U, 2U, world - 1U}) {
            if (rank >= world) continue;
            for (uint32_t rows : {0U, 1U, 255U, 256U, 257U, 1025U, 1945U}) {
                FusedTrain op;
                auto& a = op.a;
                a.world = world; a.rank = rank; a.experts = 512 / world; a.tokens = 4096; a.topk = 8;
                a.hidden = wide ? 7168 : 3584; a.ffn = a.shared.f = wide ? 2560 : 1792;
                a.saveMode = fp32 ? kSaveBf16 : kSaveMxFp8; a.mapStride = 8;
                a.topkWeightType = a.fp32WeightGrad = a.shared.fp32WeightGrad = fp32;
                a.limit = fp32 ? 10.f : 0.f;
                a.balanceMap = a.homeWeights[0] = a.shared.mxDy.data = a.replaySourceX = 1;
                a.flexbalFastPath = 1;
                a.shared.m = a.tokens;
                a.shared.quantizeBackwardTokens = !external;
                if (external) {
                    a.shared.mxDy.scale = 1;
                    a.shared.mxXToken = a.shared.mxDyToken = a.shared.mxDy;
                }
                a.udmaStages = kW8A8Default | kW8A8UdmaTuning | kW8A8UdmaSchedule | kBackwardPipeline;
                if (sparse) {
                    a.udmaStages = WithSparseQpLanes(a.udmaStages, 4);
                    a.ffn = a.shared.f = 3072;  // Exceed the dP page budget to select FP32 owner GET.
                }
                a.backwardTransportFlags = EligibleBackwardFlags(a, DefaultBackwardFlags(a));
                assert(FitsTrainingShape(a.world, a.experts, a.tokens, a.topk, a.hidden, a.ffn));
                assert(op.UsesUdmaDxHalves() == split && op.UsesDxPutWindows() == !split);
                const bool pair = !split && ((a.backwardTransportFlags & kOwnerDwGet) != 0U);
                const bool burst = !split && !pair;
                if (burst && external && fp32) {
                    assert(a.backwardTransportFlags == 2732815U);
                    assert((a.backwardTransportFlags & kOwnerGetMask) == kOwnerAllPeerGet);
                }
                assert(op.UsesFlexTrainingProfile() && op.SaveMode() == a.saveMode);
                assert(op.UsesDxTeam16() == pair && op.UsesDxTeamBurst() == burst);
                assert(op.UsesDxTeams() == (pair || burst));
                assert(op.DxWindowPeers() == (split ? 1U : 4U));
                if (burst && !fp32) {
                    const uint32_t flags = a.backwardTransportFlags;
                    a.backwardTransportFlags = flags | kDxWide;
                    assert(!op.UsesDxTeamBurst() && !op.UsesDxTeams() && op.DxWindowPeers() == 8U);
                    a.backwardTransportFlags = flags | kDx32;
                    assert(!op.UsesDxTeamBurst() && op.UsesDxTeams() && op.DxWindowPeers() == 4U);
                    a.backwardTransportFlags = flags;
                    if (!MegaMoeFlexTrain::kOnly) {
                        a.fp32WeightGrad = 1U;
                        assert(op.UsesDxTeamBurst() && op.UsesDxTeams());
                        a.backwardTransportFlags = flags | kOwnerDwGet;
                        assert(op.UsesDxTeam16() && op.UsesDxTeams());
                        a.fp32WeightGrad = 0U;
                        a.backwardTransportFlags = flags;
                        a.saveMode = kSaveNone;
                        assert(op.UsesDxTeamBurst() && op.UsesDxTeams());
                        a.replaySourceX = 0;
                        assert(!op.UsesDxTeamBurst() && !op.UsesDxTeams());
                        a.replaySourceX = 1;
                        a.saveMode = kSaveMxFp8;
                    }
                }
                // A partial replay counter band cannot serve arbitrarily large experts.
                op.readyGrad_ = true;
                for (uint32_t size : {2047U, 2048U, 32768U, 32769U}) {
                    op.rows = size;
                    assert(op.UsesXStripes(1U, size) == (size >= 2048U && size <= 32768U));
                }
                a.tokenXProvided = 1U;
                op.rows = 4096U;
                assert(!op.UsesXStripes(1U, op.rows));
                a.tokenXProvided = 0U;
                op.rows = rows;
                op.sent.resize(rows);
                for (op.worker = 0; op.worker < kFlexWorkers; ++op.worker) {
                    uint32_t visit = 0, sequence = 0;
                    op.flexDx_ = {};
                    // Leave alternating halves and complete groups pending.
                    const auto columns = split ? kDxHalfTiles : a.hidden / 256U;
                    for (uint32_t i = 0; i < 8; ++i) {
                        op.ready[i][1] = columns - (i % 3 == 1);
                        op.ready[i][2] = split ? kDxHalfTiles - (i % 3 == 0) : 0;
                    }
                    while (op.SendNextDx(visit, sequence, false)) {}
                    for (auto& tile : op.ready) {
                        tile[1] = columns;
                        tile[2] = split ? kDxHalfTiles : 0;
                    }
                    while (op.SendNextDx(visit, sequence, true)) {}
                    assert(visit == a.experts && !sequence && !op.dxSentHalf_ && !op.flexDx_.sent);
                    assert(op.flexDx_.fullBefore == (pair || burst ? rows / 256U : 0U));
                }
                for (auto mask : op.sent) assert(mask == (wide ? 3 : 1));
                // At least one lane owns the first staggered tile. Probe
                // lower-first, upper-first, and already complete cases.
                if (split && rows > rank * 256 && rank < 3)
                    assert(rank == 2 ? op.paired : op.early);
            }
        }
    }
}

int main()
{
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    for (uint32_t world : {2U, 4U}) {
        CheckRows(world, false);
        CheckRows(world, true);
    }
#endif
    CheckRows(32, true, true);  // External 200B replay keeps the W1.T MTE schedule.
    CheckRows(32, true, false, true);
    for (uint32_t world : {8U, 16U, 32U, 64U, 128U}) {
        CheckRows(world, false);
        CheckRows(world, true);
    }
}
