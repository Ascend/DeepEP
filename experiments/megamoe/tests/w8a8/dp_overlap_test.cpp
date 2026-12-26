// Copyright (c) 2026, FlexBal contributors
// Execute the real dP producer and scatter. Use exact row IDs in place of
// vector arithmetic to detect a stale bank, stale map, or duplicated send.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#include "kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_flexbal_training.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_saved_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_vector_pipeline.hpp"
#define __aicore__
#define __gm__
using namespace MegaMoeTrainW8A8;
using bfloat16_t = uint16_t;
uint32_t F = 1792;
constexpr uint32_t PIPE_V = 0, EVENT_ID2 = 2, EVENT_ID3 = 3, EVENT_ID4 = 4;
constexpr uint64_t loBase = 0x10000000, hiBase = 0x30000000, mapBase = 0x50000000, result = 0x60000000;
constexpr uint32_t rankBytes = 1024 * 1024;
namespace Catlass::Arch::Ascend950 { constexpr uint32_t UB_SIZE = 248 * 1024; }
enum class HardEvent { S_MTE2, S_MTE3, S_V, MTE2_V, MTE3_MTE2, V_MTE2, V_S, MTE2_S, MTE3_S };
enum class TPosition { VECIN, VECCALC, VECOUT };
enum class RoundMode { CAST_RINT };
enum class MemDsbT { ALL };
template<MemDsbT> void DataSyncBarrier() {}
template<int> void PipeBarrier() {}
int32_t ReadGmByPassDCache(const int32_t* p) { return *p; }
void WriteGmByPassDCache(int32_t* p, int32_t v) { assert(!*p); *p = v; }

uint8_t ub[Catlass::Arch::Ascend950::UB_SIZE];
using Batch = std::pair<uint32_t, uint32_t>;
struct Recorder {
    bool ticket[9][8]{};
    uint32_t width = 8, polls = 0, casts = 0, pollLimit = 0;
    uint32_t pendingBank = 0, mapBank = 0, vectorEvents = 0, world = 32;
    uint32_t sendShift = DpUb::sendShift;
    std::vector<uint32_t> writes;
    std::vector<Batch> reductions, sends;
    void drained() const {
        for (auto& flags : ticket) for (bool flag : flags) assert(!flag);
    }
} logDp;

template<HardEvent E> void SetFlag(uint32_t id)
{
    auto& ticket = logDp.ticket[int(E)][id];
    assert(!ticket);
    ticket = true;
    if constexpr (E == HardEvent::V_S) {
        assert(id == EVENT_ID4);
        ++logDp.vectorEvents;
    }
}
template<HardEvent E> void WaitFlag(uint32_t id)
{
    auto& ticket = logDp.ticket[int(E)][id];
    assert(ticket);
    ticket = false;
}
template<HardEvent E> void SyncFunc() {}

template<class T> struct LocalTensor {
    TPosition pos;
    uint32_t base, count;
    T GetValue(uint32_t i) const {
        T v;
        assert(i < count && base + (i + 1) * sizeof(T) <= sizeof(ub));
        std::memcpy(&v, ub + base + i * sizeof(T), sizeof(T));
        return v;
    }
    void SetValue(uint32_t i, T v) {
        assert(i < count && base + (i + 1) * sizeof(T) <= sizeof(ub));
        std::memcpy(ub + base + i * sizeof(T), &v, sizeof(T));
    }
    LocalTensor operator[](uint32_t i) const { return {pos, base + i * uint32_t(sizeof(T)), count - i}; }
    template<class U> LocalTensor<U> ReinterpretCast() const {
        return {pos, base, uint32_t(count * sizeof(T) / sizeof(U))};
    }
};
namespace AscendC {
enum class CacheMode { CACHE_MODE_DISABLE };
namespace Pattern { enum class Reduce { AR }; }
template<class T, Pattern::Reduce, bool>
void ReduceSum(LocalTensor<T> dst, LocalTensor<T> src, LocalTensor<uint8_t>, uint32_t* shape, bool)
{
    assert(shape[1] == F && shape[0] <= 8);
    if (logDp.world == 16) {
        assert(logDp.ticket[int(HardEvent::MTE2_S)][EVENT_ID4]);
        assert(src.base == (logDp.casts % 2 ? DpUb::alternate : DpUb::products));
    }
    logDp.pendingBank = dst.base;
    for (uint32_t i = 0; i < shape[0]; ++i) {
        assert(src.GetValue(i * F) == src.GetValue(i * F + 128));
        dst.SetValue(i, src.GetValue(i * F));
    }
}
}
void Cast(LocalTensor<uint16_t> out, LocalTensor<float> in, RoundMode, uint32_t n)
{
    logDp.pendingBank = out.base;
    ++logDp.casts;
    for (uint32_t i = 0; i < n; ++i) out.SetValue(i, uint16_t(in.GetValue(i)));
}
template<class T> struct GlobalTensor {
    uint64_t base;
    void SetGlobalBuffer(T* ptr) { base = reinterpret_cast<uint64_t>(ptr); }
    void SetL2CacheHint(AscendC::CacheMode) {}
    GlobalTensor operator[](uint64_t i) const { return {base + i * sizeof(T)}; }
};
struct DataCopyExtParams { uint32_t blocks, bytes, skip, gap, reserved; };
template<class T> struct DataCopyPadExtParams { bool fill; uint32_t l, r, v; };
uint32_t PeerFor(uint32_t row) { return (row / 5) % logDp.world; }
void DataCopyPad(LocalTensor<int32_t> dst, GlobalTensor<int32_t> src, DataCopyExtParams p,
                 DataCopyPadExtParams<int32_t>)
{
    const auto stride = logDp.width;
    const uint32_t first = (src.base - mapBase) / (stride * 4);
    logDp.mapBank = dst.base;
    for (uint32_t i = 0; i < p.bytes / (stride * 4); ++i) {
        const uint32_t row = first + i;
        dst.SetValue(i * stride, PeerFor(row));
        const uint32_t topk = logDp.world < 64U ? 8U : 6U;
        dst.SetValue(i * stride + 1, row / topk);
        dst.SetValue(i * stride + 2, row % topk);
    }
}
void DataCopyPad(LocalTensor<float> dst, GlobalTensor<float> src, DataCopyExtParams p, DataCopyPadExtParams<float>)
{
    assert(p.blocks % (F / 256U) == 0 && p.bytes == 512);
    const uint32_t first = (src.base - (src.base >= hiBase ? hiBase : loBase)) / (F * 2);
    for (uint32_t i = 0; i < p.blocks / (F / 256U); ++i) dst.SetValue(i * F, float(first + i + 1));
}
template<class T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams p)
{
    const uint32_t row = ((dst.base - result) % rankBytes) / sizeof(T);
    assert(p.blocks == 1 && p.bytes == sizeof(T) && (dst.base - result) / rankBytes == PeerFor(row));
    assert(src.GetValue(0) == T(row + 1));
    const uint32_t bank = (src.base - DpUb::padded - logDp.sendShift) / DpUb::slot;
    assert(bank < 2 && !logDp.ticket[int(HardEvent::MTE3_S)][2 + bank]);
    // A live V_S credit is for the next batch. The issued row must come
    // from the opposite map/output bank, never from a live vector result.
    if (logDp.ticket[int(HardEvent::V_S)][EVENT_ID4]) {
        const auto output = sizeof(T) == sizeof(float) ? DpUb::sums : DpUb::compact;
        assert(logDp.pendingBank != output + DpUb::sendShift + bank * DpUb::stageBytes);
        assert(logDp.mapBank != DpUb::maps + DpUb::sendShift + bank * DpUb::stageBytes);
    }
    logDp.writes.push_back(row);
}
namespace MegaMoeBalance {
struct GradientPoll {
    void Start(void*, int, int, uint32_t row, uint32_t take, int kind) {
        (kind == 0x4404 ? logDp.reductions : logDp.sends).emplace_back(row, take);
    }
    void Stop() {}
};
}
namespace MegaMoeTrainTimer { constexpr int AIV_BW_DP_SEND = 0; }
namespace MegaMoeImpl {
template<class... T> LocalTensor<float> ReduceTopkGradGroupedRow(T...) { assert(false); return {}; }
}
template<class... T> void ReduceGroupedDpBatch(T...) { assert(false); }
template<class... T> void ReduceDpSingleGroupBatch(T...) { assert(false); }
struct BwdSwi {
    struct Arguments {
        uint64_t gatePlaneGmAddr, upPlaneGmAddr, gateScaleGmAddr, upScaleGmAddr, gateHighGmAddr, upLowGmAddr, upHighGmAddr;
        float swigluLimit;
        uint32_t savedGateUpMode;
    };
    void Init(Arguments) {}
    void UpdateNextProblem(std::array<uint32_t, 4>) {}
    void SetDpInput(uint64_t) {}
    template<class... T> void LoadDpProducts(T...) { assert(false); }
};

struct FusedTrain {
    TrainParams a{};
    uint32_t SaveMode() const { return a.saveMode; }
    bool readyGrad_ = true;
    void* timer_ = this;
    uint32_t total;
    struct { uint64_t dp = 0; } peer;
    uint64_t Addr(uint64_t addr) const { return addr; }
    uint8_t* Peer(uint32_t rank, int) const { return reinterpret_cast<uint8_t*>(result + rank * rankBytes); }
    uint32_t Total() const { return total; }
    uint32_t VCores() const { return 64; }
    bool UsesFlexVectorPath() const { return a.balanceMap && a.flexbalFastPath; }
    bool UsesReplicaSchedule() const { return true; }
    bool FlexPipeline(uint32_t) const { return true; }
    bool SendNextDxRowGroup(uint32_t& visit, uint32_t&, bool wait) {
        assert(!wait);
        logDp.drained();
        ++logDp.polls;
        if (logDp.polls >= logDp.pollLimit) visit = a.experts;
        std::memset(ub, 0xa5, sizeof(ub));
        return false;
    }
    FlexDpPages flexDpPages_;
    // Force the production full-width plan also on tiny synthetic tails.
    MegaMoeBF16Impl::TopkGradReductionPlan flexDpPlan_{F, 1};
    struct OwnerDpPair { int32_t* mine; int32_t* other; OwnerDpTail tail; };
    void LoadFlexDpMaps(uint32_t, uint32_t, uint32_t);
    void SendFlexDpRows(uint32_t, LocalTensor<float>, uint32_t, uint32_t, bool = false);
    void ComputeFlexDp(uint32_t, uint32_t, uint32_t*, uint32_t*, uint32_t, OwnerDpPair*);
};
#include "dp_overlap_device.hpp"

void Check(uint32_t rows, uint32_t width, bool enabled, bool fp32, bool donate, uint32_t polls, bool wholePage,
           bool owner = true, bool ready = true, uint32_t world = 32, bool recompute = false)
{
    FusedTrain train{};
    auto& a = train.a;
    train.total = rows;
    train.readyGrad_ = ready;
    a.world = world; a.experts = (world < 64U ? 512 : 768) / world;
    a.topk = world < 64U ? 8 : 6; a.ffn = F; a.hidden = world < 64U ? 3584 : 7168; a.mapStride = width;
    a.saveMode = world == 32 && !fp32 ? kSaveMxFp8 : kSaveBf16;
    a.balanceMap = a.flexbalFastPath = 1;
    a.topkWeightType = fp32;
    a.limit = fp32 ? 10.f : 0.f;
    a.backwardTransportFlags = enabled ? kDpOverlap : 0;
    a.db = loBase; a.hp = hiBase; a.maps = mapBase;
    if (recompute) {
        a.saveMode = kSaveNone;
        a.hp = a.db;
        a.gate = hiBase;
        a.flexbalFastPath = 0;
    }
    assert(CacheDpProducts(a) && DpHighPlane(a) == hiBase);
    const auto home = rows > 8192 ? rows - 3300 : rows;
    if (world != 16) train.flexDpPages_.Resume(home, rows, rows > 8192 && !wholePage ? 4U : 1U);
    else train.flexDpPlan_ = {};  // Use the real plan with no early pages.
    std::vector<uint32_t> hits(rows);
    for (uint32_t worker = 0; worker < 32; ++worker) {
        int32_t mine = 0, other = donate;
        FusedTrain::OwnerDpPair pair{&mine, &other, {}};
        for (uint32_t pass = 0; pass < 2; ++pass) {
            logDp = {};
            if (recompute) logDp.sendShift = 0;  // No overlap on the recompute path.
            logDp.width = width;
            logDp.world = world;
            logDp.pollLimit = polls;
            uint32_t visit = polls ? 0 : a.experts, seq = 0;
            const auto page = wholePage ? 0U : UINT32_MAX;
            const bool sender = owner && !wholePage;
            train.ComputeFlexDp(worker, 32, sender ? &visit : nullptr, &seq, page, sender ? &pair : nullptr);
            logDp.drained();
            for (auto row : logDp.writes) assert(++hits.at(row) == 1);
            const auto batches = (logDp.writes.size() + 7) / 8;
            assert(logDp.casts == (fp32 ? 0 : batches));
            assert(logDp.vectorEvents == (enabled && sender && ready ? batches : 0));
            assert(logDp.polls == (!sender || !batches ? 0 : std::min<uint32_t>(polls, (batches - 1) / 4)));
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            assert(logDp.reductions.size() == batches && logDp.sends == logDp.reductions);
#endif
            if (pass || !mine) break;
            pair.tail = {};
            pair.tail.assistFirst = mine - OwnerDpTail::bias;
        }
    }
    for (uint32_t row = 0; row < rows; ++row) {
        const bool active = wholePage ? row < 1024 : train.flexDpPages_.TailRow(row) == row;
        assert(hits[row] == unsigned(active));
    }
}
int main()
{
    for (auto world : {8U, 16U, 64U, 128U}) {
        F = world < 64U ? 1792U : 2304U;
        Check(32768, 8, false, false, false, 0, false, false, false, world);
        if (world != 16U) {
            if (!MegaMoeFlexTrain::kOnly)
                Check(32761, 8, false, false, false, 0, false, false, false, world, true);
            for (bool fp32 : {false, true})
                Check(32761, 8, true, fp32, true, 3, false, true, true, world);
            Check(32771, 8, false, true, false, 3, false, true, false, world);
        }
    }
    F = 1792U;
    for (auto width : {3U, 8U}) for (bool enabled : {false, true}) {
        for (bool fp32 : {false, true}) Check(32768, width, enabled, fp32, false, 0, true);
        Check(32768, width, enabled, false, false, 3, false, false);
        Check(32768, width, enabled, false, true, 3, false, true, false);
        for (bool fp32 : {false, true}) for (bool donate : {false, true})
            for (auto polls : {0U, 1U, 32U})
                for (auto rows : {0U, 1U, 7U, 256U, 1025U, 4096U, 32761U, 32768U, 32771U})
                    Check(rows, width, enabled, fp32, donate, polls, false);
    }
}
