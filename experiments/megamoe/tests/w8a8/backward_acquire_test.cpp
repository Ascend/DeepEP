// Execute extracted device code and check ordering of explicit DSB ALL calls.
// This models the software contract only, not the NPU memory system.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "csrc/runtime/megamoe_udma_plan.hpp"
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_transport.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_cube_schedule.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_dz_ready.hpp"

#define __aicore__
#define __gm__
using namespace MegaMoeTrainW8A8;
enum { DISPATCH_ROW_READY, D_WGRAD_READY, DZ_DONE, PIPE_ALL, kDxHalfTiles = 14, kDxHalfColumns = 3584 };
enum class MemDsbT { ALL };
int32_t flags[3][3][3];
unsigned reads, fences, acquired, misses, failures;
int32_t ReadGmByPassDCache(int32_t* p)
{
    ++reads;
    assert(reads < 64);
    if (misses) {
        --misses;
        return 0;
    }
    return *p;
}
template <MemDsbT> void DataSyncBarrier() { ++fences; acquired = reads; }
template <unsigned> void PipeBarrier() {}
void check(const char* path, unsigned expected)
{
    if (fences != expected || (expected && acquired != reads)) {
        std::fprintf(stderr, "%s: %u reads, acquired through %u, %u DSBs (expected %u)\n",
                     path, reads, acquired, fences, expected);
        ++failures;
    }
    reads = fences = acquired = misses = 0;
}

namespace MegaMoeFlexTrain { constexpr bool kOnly = false; }
namespace MegaMoeTrainTimer { enum { AIC_BW_DW2_WAIT, AIV_BW_DP_SEND }; }
struct MegaMoeTrainTimerPassiveScope { MegaMoeTrainTimerPassiveScope(...) {} };
namespace MegaMoeBalance { struct GradientPoll { void Start(...) {} void Stop() {} }; }
struct DpDuringDxDrain { uint32_t nextRow, rows, lastExpert, readyProducers; };
struct FusedTrain {
    struct { uint32_t experts = 1, hidden = 3584, rank = 0, udmaStages = 0; } a;
    uint32_t dxSentHalf_ = 0, earlyDxJobs_ = 0, stripedDw2Done_ = 0, lateGradFence_ = 0;
    uint32_t hotExpert_ = UINT32_MAX, dw2DonorVisit_ = 0, dw2Job_ = 0;
    bool readyGrad_ = true, rotateCubeJobs_ = false, priorityDw1_ = false;
    struct { void FinishExpert(uint32_t) {} } flexDx_;
    struct { bool Contains(uint32_t) { return false; } } splitDy_;
    struct EarlyDxCursor { uint32_t next; } earlyDx_;
    struct BorrowedFix {};
    void* timer_ = nullptr;
    uint32_t rows = 257;
    uint32_t Rows(uint32_t) { return rows; }
    uint32_t VCore() { return 1; }
    uint32_t VCores() { return 64; }
    uint32_t GetBlockNum() { return 32; }
    uint32_t BackwardExpert(uint32_t v) { return v; }
    uint32_t BackwardVisit(uint32_t e) { return e; }
    uint32_t GetSystemCycle() { static uint32_t cycle; return cycle += 64; }
    int32_t* FlagAddress(uint32_t section, uint32_t e, uint32_t row) {
        assert(!e && row < 3);
        return flags[section][row];
    }
    bool FlexPipeline(int stage) { return readyGrad_ && stage == MegaMoeTransport::kFlexGrad; }
    bool UsesDxTeams() { return false; }
    bool UsesUdmaDxHalves() { return a.hidden == 2 * kDxHalfColumns; }
    bool SendFlexDxGroup(...) { assert(false); return false; }
    void SendDxRows(...) { check(UsesUdmaDxHalves() ? "dX half" : "dX row", 1); }
    void ComputeDp(uint32_t, uint32_t, uint32_t*, uint32_t, uint32_t, int32_t* dxReady, int32_t columns) {
        // The dX poll after the successful dZ read is unrelated to dP.
        if (fences != 1 || acquired != reads - 1) {
            std::fprintf(stderr, "native dP: missing acquire of the final dZ count\n");
            ++failures;
        }
        reads = fences = acquired = 0;
        *dxReady = columns;
    }
    void PrepareDExpert(uint32_t, bool ready) { assert(ready); check("early dY", 1); }
    bool EarlyDy() {
        bool preparedD = false;
        const uint32_t e = 0, m = Rows(e);
#include "early_dy.inc"
        return preparedD;
    }
    bool UsesEarlyGuestDx(...) { return false; }
    uint32_t FirstDxDw2Job(...) { return 0; }
    bool UsesDyStripes(...) { return false; }
    uint32_t OwnedTileMask(...) { return 0; }
    uint32_t Dw2Jobs() { return 98; }
    uint32_t DxColumns() { return 14; }
    bool UsesFlexTrainingProfile() { return readyGrad_; }
    bool DispatchBf16() { return false; }
    bool TryStripedDw2(...) { return false; }
    bool CanDeferGradFence(...) { return false; }
    void RetireBorrowedFix(BorrowedFix&) {}
    bool TryRunEarlyGuestDx(...) { return false; }
    bool CanRunReadyDw1Tile() { return false; }
    void RunReadyDw1Tile(...) { assert(false); }
    bool TryRunLocalDw1(...) { return false; }
    ProducerReadyLines Dw2DzInputs(uint32_t) { return DzDoneLines(true, VCores()); }
    bool SendNextDxRowGroup(uint32_t&, uint32_t&, bool, DpDuringDxDrain*);
    bool WaitDw2InputsWithDw1(uint32_t);
};
#include "SendNextDxRowGroup.inc"
#include "WaitDw2InputsWithDw1.inc"

int main()
{
    FusedTrain op;
    auto& row = flags[DISPATCH_ROW_READY];
    row[0][0] = 256;
    assert(!op.EarlyDy());
    check("dY missing tail", 0);
    row[1][0] = 1;
    assert(op.EarlyDy());
    uint32_t visit = 0, seq = 0;
    assert(!op.SendNextDxRowGroup(visit, seq, false, nullptr));
    check("dX miss", 0);
    row[0][1] = 14;
    misses = 3;
    assert(op.SendNextDxRowGroup(visit, seq, true, nullptr));
    op.a.hidden = 7168;
    seq = 0;
    assert(op.SendNextDxRowGroup(visit, seq, false, nullptr) && !seq);
    row[0][2] = 14;
    assert(op.SendNextDxRowGroup(visit, seq, false, nullptr) && seq == 1);
    flags[D_WGRAD_READY][0][0] = 32;
    flags[DZ_DONE][0][0] = 64;
    DpDuringDxDrain dp{0, 4096, 0, 0};
    op.readyGrad_ = false;
    op.a.hidden = 3584;
    op.rows = dp.rows;
    seq = 0;
    row[0][1] = 0;
    assert(op.SendNextDxRowGroup(visit, seq, true, &dp) && dp.readyProducers == 64);
    op.rows = 257;
    op.readyGrad_ = true;
    assert(op.WaitDw2InputsWithDw1(0));
    check("dW2 aggregate hit", 2);
    misses = 3;
    assert(op.WaitDw2InputsWithDw1(0));
    check("dW2 delayed", 2);
    op.hotExpert_ = 0;
    op.rows = 1024;
    op.a.experts = 2;
    assert(op.WaitDw2InputsWithDw1(0));
    check("hot dZ", 1);
    return failures ? 1 : 0;
}
