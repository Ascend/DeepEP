// Host execution of the real forward Combine loop and routed input probes.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#include "kernels/mega_moe/common/mega_moe_forward_burst.hpp"

using namespace MegaMoeTransport;
using MegaMoeImpl::ForwardBurst8;
constexpr uint32_t kMode = 31U | kFlexDirectRows | kFlexProduce | kFlexCombine | kFlexBurst8;

#define __aicore__
#define __gm__
#define __ubuf__
constexpr int PIPE_S = 1, EVENT_ID7 = 7;
struct aclshmemx_submit_state_t { uint32_t pending_count = 0; };
struct aclshmemx_defer_t {
    aclshmemx_submit_state_t& state;
    explicit aclshmemx_defer_t(aclshmemx_submit_state_t& s) : state(s) {}
};
struct aclshmemx_submit_t : aclshmemx_defer_t { using aclshmemx_defer_t::aclshmemx_defer_t; };

static uint32_t sends, outstanding, quiets, capacity;
static uint8_t* base;
constexpr int kPeer = 17;
constexpr uint32_t kQp = 13;
template<class T, int Pipe>
void aclshmemx_udma_qp_put_nbi(T* dst, T* src, uint8_t* scratch, uint32_t bytes, int peer, uint32_t qp)
{
    static_assert(Pipe == PIPE_S);
    assert(peer == kPeer && qp == kQp && !scratch && !outstanding);
    std::memcpy(dst, src, bytes);
    ++sends;
}
template<class T, class Action>
void aclshmemx_udma_qp_put_nbi(T* dst, T* src, uint8_t* scratch, uint32_t bytes, int peer,
                               uint32_t qp, int event, Action action)
{
    assert(peer == kPeer && qp == kQp && event == EVENT_ID7 && scratch == base);
    auto& count = action.state.pending_count;
    assert(count == outstanding && count < capacity);
    std::memset(scratch + count * 64, 0x71, 64);
    std::memcpy(dst, src, bytes);
    ++count;
    ++outstanding;
    if constexpr (std::is_same_v<Action, aclshmemx_submit_t>) {
        assert(count > 1);
        count = outstanding = 0;
        ++sends;
    } else {
        static_assert(std::is_same_v<Action, aclshmemx_defer_t>);
        assert(count < capacity);
    }
}
void aclshmemx_udma_qp_quiet(int peer, uint32_t qp)
{
    assert(peer == kPeer && qp == kQp && !outstanding);
    ++quiets;
}
#include "kernels/mega_moe_urma/mega_moe_combine.hpp"

template<bool Wait>
static void run(const std::vector<uint32_t>& targets, uint32_t batch)
{
    constexpr uint32_t bytes = 32;
    std::vector<uint8_t> src(targets.size() * bytes);
    std::vector<uint8_t> dst((2 * targets.size() + 3) * bytes, 0xcd), expected = dst;
    uint32_t spans = 0;
    for (uint32_t i = 0; i < targets.size(); ++i) {
        if (!i || targets[i] != targets[i - 1] + 1) ++spans;
        for (uint32_t b = 0; b < bytes; ++b) expected[targets[i] * bytes + b] = src[i * bytes + b] = uint8_t(i + b);
    }
    alignas(64) std::array<uint8_t, 640> ub{};
    base = ub.data() + 64;
    sends = outstanding = quiets = 0;
    capacity = batch;
    MegaMoeUrma::PutForwardRows<Wait>(dst.data(), src.data(), targets.size(), bytes, kPeer, kQp,
        batch > 1 ? base : nullptr, [&](uint32_t i) { return targets.at(i); }, batch == 8);
    assert(dst == expected && !outstanding && sends == (spans + batch - 1) / batch && quiets == Wait);
    for (uint32_t n = 0; n < ub.size(); ++n) {
        if (n < 64 || n >= 64 + batch * 64 || batch == 1) assert(!ub[n]);
    }
}

constexpr uint32_t INT_CACHELINE = 16, L1_TILE_M_256 = 256, ACTIVATION_N_HALF = 2;
namespace Ops::Base { uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; } }
constexpr uint32_t Min(uint32_t a, uint32_t b) { return std::min(a, b); }
#include "gmm2_target.inc"
static int reads;
namespace AscendC { int32_t ReadGmByPassDCache(int32_t* p) { ++reads; return *p; } }
using AscendC::ReadGmByPassDCache;
struct Carry { uint32_t count = 1; };
struct Addr {
    uint32_t forwardPipeline;
    Carry* fixCarry;
    int32_t *dispatchToGmm1Flag, *activationToGmm2Flag;
};
template<bool Interleaved>
struct Problem {
    static constexpr bool IS_WAVE_FLAG_GRAINED = true, SOURCE_GMM1_INTERLEAVED = Interleaved;
    static constexpr uint32_t GMM1_TILE_N = 256;
    uint32_t m, tileM = 256, activationTileM = 128, k = 1792, blockNum = 32, scaleK = 56;
};
template<bool IsShared = false, class Config>
bool probe1(const Addr& gmmAddrInfo, const Config& config, uint32_t mLoc)
{
    uint32_t prefetchedGroup = UINT32_MAX;
#include "probe1.inc"
    assert(prefetchedGroup == (ready ? mLoc / config.tileM : UINT32_MAX));
    return ready;
}
template<bool IsShared = false, class Config>
bool probe2(const Addr& gmmAddrInfo, const Config& config, uint32_t mLoc, uint32_t loopIdx = 3)
{
    constexpr uint32_t startLoopIdx = 3;
    uint32_t prefetchedGroup = UINT32_MAX;
#include "probe2.inc"
    assert(prefetchedGroup == (ready ? mLoc / L1_TILE_M_256 : UINT32_MAX));
    return ready;
}

// Only tensor views and the two MMAD entry points are mocked. The device
// lookahead must invalidate a previous hit before checking guest visibility.
using Coord = std::array<uint32_t, 3>;
constexpr unsigned M_VALUE = 0, N_VALUE = 1, K_VALUE = 2;
template<unsigned I> uint32_t Get(const Coord& c) { return c[I]; }
namespace Te {
int MakeCoord(uint32_t, uint32_t) { return 0; }
int MakeShape(uint32_t, uint32_t) { return 0; }
}
struct WorkSet {
    struct Scheduler {
        Coord next;
        Coord GetBlockCoord(uint32_t i) const { assert(i == 32); return next; }
        Coord GetBlockShape(Coord) const { return {128, 256, 1792}; }
    } scheduler;
    struct Tensor { int Slice(int, int) const { return 0; } } gmA, gmScaleA, gmB, gmScaleB;
};
struct BlockMmad {
    using BlockShape = std::array<uint32_t, 4>;
    unsigned tiles = 0, weights = 0;
    void PrefetchTile(int, int, int, int, BlockShape) { ++tiles; }
    void PrefetchWeight(int, int, BlockShape) { ++weights; }
};

// Reusing an input probe may skip the Dispatch poll, never FIX retirement.
template<bool IsShared, class Config>
void WaitForGmm1InputReady(const Addr&, const Config&, uint32_t) { ++reads; }
template<class Config>
static void inputWait(const Addr& gmmAddrInfo, const Config& config, uint32_t prefetchedGroup)
{
    constexpr bool IsShared = false;
    for (bool eagerPublish : {false, true}) for (uint32_t mLoc : {0U, 256U}) {
        uint32_t lastWaveWaited = UINT32_MAX, batchSlot = 0, retired = 0;
        auto retirePendingFix = [&] { assert(eagerPublish && !reads); ++retired; };
        auto retireBatchSlot = [&](uint32_t s) { assert(!eagerPublish && s == 1 && !reads); ++retired; };
        reads = 0;
#include "gmm1_wait.inc"
        assert(retired == 1 && lastWaveWaited == mLoc / config.tileM);
        assert(reads == int(prefetchedGroup != lastWaveWaited));
    }
}

template<bool IsShared, class Config>
static void lookahead(const Addr& gmmAddrInfo, const Config& config)
{
    constexpr uint32_t noGroup = UINT32_MAX, loopIdx = 0, mLoc = 0;
    for (uint32_t tileNum : {32U, 33U}) for (uint32_t visibleStripes : {1U, 2U})
    for (uint32_t group : {0U, 1U}) for (int delta : {-1, 0, 1}) {
        WorkSet workSet{};
        workSet.scheduler.next = {group * 256, 256, 0};
        const bool visible = tileNum > config.blockNum && visibleStripes >= 2;
        const bool ready = visible && (IsShared || !group || delta == 0);
        const uint32_t waveIdx = mLoc / config.tileM;
        gmmAddrInfo.dispatchToGmm1Flag[group * INT_CACHELINE] = int(group ? config.m - 256U : 256U) + delta;
        {
            uint32_t prefetchedGroup = 1U;
            BlockMmad blockMmad;
            reads = 0;
#define DEEPEP_MEGAMOE_W8A8_TRAINING
#include "gmm1_next.inc"
#undef DEEPEP_MEGAMOE_W8A8_TRAINING
            assert(reads == int(visible && !IsShared && group));
            assert(nextInputReady == ready && prefetchedGroup == (ready && !IsShared ? group : noGroup));
            assert(blockMmad.tiles == ready && blockMmad.weights == (visible && !ready));
            if (!IsShared) inputWait(gmmAddrInfo, config, prefetchedGroup);
        }
        {
            // Non-training code uses the probe for FIX batching only.
            uint32_t prefetchedGroup = 1U;
            reads = 0;
#include "gmm1_next.inc"
            assert(nextInputReady == ready && prefetchedGroup == noGroup);
            assert(reads == int(visible && !IsShared && group));
        }
        BlockMmad blockMmad;
        uint32_t prefetchedGroup = 1U;
        gmmAddrInfo.activationToGmm2Flag[group * INT_CACHELINE] = Gmm2InputTarget(config, group) + delta;
        reads = 0;
#include "gmm2_next.inc"
        assert(reads == int(visible && !IsShared && group));
        assert(prefetchedGroup == (ready && !IsShared ? group : noGroup));
        assert(blockMmad.tiles == ready && blockMmad.weights == (visible && !ready));
    }
}
template<bool Interleaved>
static void probes()
{
    Carry carry;
    int32_t dispatch[6 * INT_CACHELINE]{}, activation[6 * INT_CACHELINE]{};
    Addr a{kMode, &carry, dispatch, activation};
    for (uint32_t tail : {1U, 127U, 128U, 129U, 255U, 256U})
        lookahead<false>(a, Problem<Interleaved>{256 + tail});
    lookahead<true>(a, Problem<Interleaved>{256 + 128});
    for (uint32_t g = 0; g < 6; ++g) {
        const auto m = g * 256, idx = g * INT_CACHELINE;
        for (uint32_t rows = 1; rows <= 256; ++rows) {
            Problem<Interleaved> p{m + rows};
            for (int delta : {-1, 0, 1}) {
                dispatch[idx] = int(rows) + delta;
                activation[idx] = (Interleaved ? 14 : 7) * (rows <= 128 ? 1 : 2) + delta;
                reads = 0;
                assert(probe1(a, p, m) == (delta == 0));
                assert(probe2(a, p, m) == (delta == 0));
                assert(reads == 2);
            }
            reads = 0;
            assert(!probe1<true>(a, p, m) && !probe2<true>(a, p, m));
            assert(!probe2(a, p, m, 35) && !probe1(a, p, m + 1));
            carry.count = 0;
            assert(!probe1(a, p, m) && !probe2(a, p, m));
            carry.count = 1;
            a.forwardPipeline ^= kFlexBurst8;
            assert(!probe1(a, p, m) && !probe2(a, p, m));
            a.forwardPipeline ^= kFlexBurst8;
            assert(!reads);
        }
    }
}

struct SharedCursor {
    int32_t* line;
    int work, publishAt, issued = 0;
    bool RunTile()
    {
        if (issued == work) return false;
        if (++issued == publishAt) *line = 5;
        return true;
    }
};
struct GMMAddrInfo { int32_t* gmm1TileStatus; SharedCursor* sharedActivation; int timer = 0; };
namespace AscendTimer { constexpr int AIV_SWIGLU_WAIT = 0; }
struct AscendTimerWaitScope { AscendTimerWaitScope(int, int) {} };
static int polls;
void WaitUntilGmFlagEquals(int32_t* addr, int32_t target)
{
    assert(target == 5);
    ++polls;
    *addr = target;
}
namespace training {
#define DEEPEP_MEGAMOE_W8A8_TRAINING
#include "gmm1_status.inc"
#undef DEEPEP_MEGAMOE_W8A8_TRAINING
}
namespace inference {
#include "gmm1_status.inc"
}
static void sharedPolling()
{
    for (bool train : {false, true}) for (bool shared : {false, true})
    for (int work = 0; work <= 4; ++work) for (int release = 0; release <= 5; ++release) {
        int32_t status[3 * INT_CACHELINE]{};
        auto* line = status + 2 * INT_CACHELINE;
        *line = release ? 4 : 5;
        SharedCursor cursor{line, work, release};
        GMMAddrInfo info{status, shared ? &cursor : nullptr};
        reads = polls = 0;
        if (train) training::WaitGmm1TileStatus(info, 4, 2);
        else inference::WaitGmm1TileStatus(info, 4, 2);
        assert(*line == 5 && cursor.issued == (shared ? std::min(work, release) : 0));
        assert(reads == (shared ? cursor.issued + 1 : 0));
        assert(polls == int(!train || !shared || release > work));
    }
}

int main()
{
    static_assert(ForwardBurst8::Enabled(kMode));
    for (uint32_t i = 1; i; i <<= 1) if (i & kMode) assert(!ForwardBurst8::Enabled(kMode ^ i));
    for (auto diag : {kDiagInputs, kDiagActivation, kDiagPublish}) assert(!ForwardBurst8::Enabled(kMode | diag));
    for (uint32_t end = 0; end <= 67000; ++end) {
        const auto addr = ForwardBurst8::Scratch(end, 1024, 65536);
        if (addr) assert(addr % 64 == 0 && addr + 512 <= std::min(end, 65536U) && addr + 1024 >= end);
        else assert(end < 1024 || end > 65536 + 512);
    }
    assert(!ForwardBurst8::Scratch(2048, 511, 65536));
    assert(!ForwardBurst8::Scratch(2048, 1024, 1535));
    assert(ForwardBurst8::Rows(kMode, 1, 300, 0, 256) == 256);
    assert(!ForwardBurst8::Rows(kMode, 1, 300, 256, 128));
    for (auto k : {3584U, 1792U}) {
        assert(ForwardBurst8::FixedK(true, 3584, k, 256, 256, k) == k);
        assert(!ForwardBurst8::FixedK(false, 3584, k, 256, 256, k));
        assert(!ForwardBurst8::FixedK(true, 3584, k, 255, 256, k));
        assert(!ForwardBurst8::FixedK(true, 3584, k, 256, 255, k));
        assert(!ForwardBurst8::FixedK(true, 3584, k, 256, 256, k - 1));
        assert(!ForwardBurst8::FixedK(true, 7168, k, 256, 256, k));
    }
    probes<true>();
    probes<false>();
    sharedPolling();
    // Every contiguous/noncontiguous boundary pattern through the first
    // eight-WQE rollover, plus multiple full bursts and a partial suffix.
    for (uint32_t rows = 1; rows <= 48; ++rows) {
        const uint32_t masks = 1U << std::min(rows - 1, 9U);
        for (uint32_t mask = 0; mask < masks; ++mask) {
            std::vector<uint32_t> targets{1};
            for (uint32_t j = 1; j < rows; ++j) targets.push_back(targets.back() + 1 + ((mask >> ((j - 1) % 9)) & 1U));
            for (auto batch : {1U, 4U, 8U}) { run<true>(targets, batch); run<false>(targets, batch); }
        }
    }
}
