// Copyright (c) 2026, FlexBal contributors
// Execute the actual dY and X schedules with host event and DMA recorders. The stub
// quantizer models the issue/retire protocol, not Ascend arithmetic or latency.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <type_traits>
#include <vector>
#include "kernels/mega_moe/common/mega_moe_w8a8_dw2_ready.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_early_dx.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_saved_layout.hpp"

namespace {
using namespace MegaMoeTrainW8A8;
using L = DyPipeUbLayout;
static_assert(L::decoded == 36 * 1024 && L::transpose == 100 * 1024);
static_assert(L::halfScale + 2 * L::kGroups <= L::transpose);
static_assert(L::gateData == 164 * 1024 && L::gateData + L::kElements <= L::upData);
static_assert(L::upData + L::kElements <= L::gateScale && L::gateScale + L::kRows * 32 <= L::upScale);
static_assert(L::upScale + L::kRows * 32 == 244 * 1024);
uint32_t H = 3584;
constexpr uint32_t PIPE_V = 0, EVENT_ID2 = 2, EVENT_ID3 = 3, EVENT_ID4 = 4, EVENT_ID5 = 5, EVENT_ID6 = 6;
constexpr uint64_t qBase = 0x10000000, sBase = 0x50000000;
enum class HardEvent { MTE3_V, MTE3_S, MTE3_MTE2, V_MTE2, MTE2_V, MTE2_S };
enum class MemDsbT { ALL };
template<MemDsbT> void DataSyncBarrier() {}
struct Load { uint64_t base; uint32_t rows, columns, pitch; };
struct Lane {
    int flags[6][8]{};
    uint32_t marks = 0, released = 0, reads = 0;
    uint32_t ready = 0, published = 0, depth = 0, rows = 0, packed = 0;
    std::vector<Load> loads;
    std::vector<uint32_t> stripes;
    bool paired = false, replay = false, expectPinned = true;
    uint32_t group = UINT32_MAX, first = 0, worker = 0;
    uint32_t panel = 128, before = 0, blocks = 0;
    uint32_t fills = 0, xRun = 0;
    // Independent oracle for all DMA requests including one-panel lookahead.
    uint32_t Token(uint32_t ordinal) const
    {
        if (!xRun) return (worker + ordinal * 32U) / (H / panel) * 128U;
        const auto t = (worker + ordinal / xRun * 32U) * xRun + ordinal % xRun;
        return t % depth * 128U;
    }
} lane;
std::vector<int> writes;
int32_t counters[32];
template<HardEvent E> void SetFlag(uint32_t id)
{
    auto& ticket = lane.flags[int(E)][id];
    assert(!ticket);
    ticket = 1 + int(lane.stripes.size());
}
template<HardEvent E> void WaitFlag(uint32_t id)
{
    auto& ticket = lane.flags[int(E)][id];
    assert(ticket);
    if constexpr (E == HardEvent::MTE3_S) lane.ready = ticket - 1;
    ticket = 0;
}
template<HardEvent E> void SyncFunc()
{
    if constexpr (E == HardEvent::MTE3_S) lane.ready = lane.stripes.size();
    if constexpr (E == HardEvent::MTE2_S) lane.reads = lane.loads.size();
}
namespace AscendC {
enum class CacheMode { CACHE_MODE_DISABLE };
void AtomicAdd(int32_t* line, int32_t n)
{
    if (lane.marks) {
        assert(n == 1 && line == counters + lane.released && lane.released < lane.marks);
        const uint32_t panels = (++lane.released * HotDyReads::rowsPerMark / 128U) * (H / 256U);
        assert(lane.reads == 2U * (panels / 32U));
        ++*line;
        assert(*line <= 32);
        return;
    }
    assert(n > 0 && lane.published + n <= lane.ready);
    for (int i = 0; i < n; ++i) assert(line == counters + lane.stripes.at(lane.published++));
    *line += n;
    assert(uint32_t(*line) <= lane.depth);
}
}
namespace Catlass::Arch::Ascend950 { constexpr uint32_t UB_SIZE = 248 * 1024; }
using bfloat16_t = uint16_t;
enum class TPosition { VECIN, VECCALC };
template<class T> struct LocalTensor {
    TPosition pos;
    uint32_t base, size;
    template<class U> LocalTensor<U> ReinterpretCast() { return {pos, base, size}; }
    void* GetPhyAddr() const { return reinterpret_cast<void*>(uintptr_t(base)); }
};
template<class T> struct GlobalTensor {
    uint64_t base;
    void SetGlobalBuffer(T* addr) { base = reinterpret_cast<uint64_t>(addr); }
    void SetL2CacheHint(AscendC::CacheMode) {}
};
struct DataCopyExtParams { uint32_t rows, columns, skip, gap, reserved; };
template<class T> struct DataCopyPadExtParams { bool fill; int l, r, val; };
void DataCopyPad(LocalTensor<int8_t>, GlobalTensor<int8_t> src, DataCopyExtParams p, DataCopyPadExtParams<int8_t>)
{
    if (lane.replay) {
        const uint32_t token = lane.Token(lane.loads.size() / 2);
        assert(lane.group == token / 256);  // Includes a prefetch into the alternate UB slot.
    }
    lane.loads.push_back({src.base, p.rows, p.columns, p.columns + p.skip});
}
void Duplicate(LocalTensor<uint8_t>, uint8_t val, uint32_t) { assert(val == (lane.fills++ % 2 ? 127 : 0)); }
template<int> void PipeBarrier() {}
struct TransDataTo5HDParams { bool a, b; uint32_t c, d, e; };
template<class T> void TransDataTo5HD(uint64_t* dst, uint64_t* src, TransDataTo5HDParams p)
{
    if (!lane.replay || lane.panel != 256U) return;
    const uint32_t token = lane.Token(lane.stripes.size());
    const uint32_t depth = std::min(128U, (lane.rows + 63U) / 64U * 64U - token);
    assert(!p.a && !p.b && p.c == 16U && p.d == depth && p.e == 1U);
    for (uint32_t i = 0; i < 16; ++i) {
        assert(src[i] == L::decoded + (lane.blocks * 16U + i) * lane.panel * sizeof(T));
        assert(dst[i] == L::transpose + (i * depth + lane.blocks * 16U) * sizeof(T));
        assert(src[i] + p.c * 32U <= L::transpose);
        assert(dst[i] + ((p.c - 1U) * depth + 1U) * 32U <= L::gateData);
    }
    ++lane.blocks;
}
struct MegaMoeTrainTimerPassiveScope { template<class... Args> MegaMoeTrainTimerPassiveScope(Args...) {} };
namespace MegaMoeTrainTimer { constexpr int AIV_BW_DISPATCH = 0; }
namespace MegaMoeTrainW8A8Vec {
template<class... Args> void DecodeMxFp8Rows(Args...) {}
template<class Layout, bool> struct TrainMxQuantWithLayout {
    void QuantizeTile(LocalTensor<bfloat16_t> src, uint64_t output, uint64_t scaleOut, uint32_t columns, uint32_t depth,
                      uint32_t stride, uint64_t offset, bool)
    {
        const uint32_t feature = offset / stride, token = offset % stride;
        const uint32_t valid = std::min(depth, lane.rows - token);
        assert(depth == std::min(128U, (lane.rows + 63U) / 64U * 64U - token));
        assert(columns == Layout::kRows || columns == 128);
        const auto& q = lane.loads.at(2 * lane.stripes.size());
        const auto& s = lane.loads.at(2 * lane.stripes.size() + 1);
        assert(q.pitch == (lane.packed ? lane.packed : H) && s.pitch == (lane.packed ? lane.packed : H / 32));
        const auto row = lane.first + token;
        const auto scale = lane.replay && lane.packed ? qBase + H : sBase;
        assert(q.base == qBase + row * q.pitch + feature && s.base == scale + row * s.pitch + feature / 32);
        assert(valid == q.rows && valid == s.rows && columns == q.columns && columns == 32 * s.columns);
        if (lane.replay) {
            assert(columns == lane.panel);
            assert(output == uint64_t(lane.before) * H && scaleOut == uint64_t(lane.before / 32U) * H);
            assert(token + depth <= stride);
            if (columns == 256U) assert(lane.blocks == depth / 16U);
            lane.blocks = 0;
        }
        if constexpr (std::is_same_v<Layout, L>) assert(src.base == L::transpose);
        for (uint32_t f = feature; f < feature + columns; f += 128)
            assert(++writes.at(f / 128 * lane.depth + token / 128) == 1);
        lane.stripes.push_back(feature / 256);
    }
    void QuantizeTileSlot(uint32_t slot, LocalTensor<bfloat16_t> src, uint64_t q, uint64_t s, uint32_t columns,
                          uint32_t depth, uint32_t stride, uint64_t offset, bool cache, bool pinned = false)
    {
        assert(lane.paired && pinned == lane.expectPinned && slot == lane.stripes.size() % 2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4 + slot);
        QuantizeTile(src, q, s, columns, depth, stride, offset, cache);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4 + slot);
    }
};
}
struct FusedTrain {
    TrainParams a{};
    bool readyGrad_ = true;
    void* timer_ = nullptr;
    MegaMoeTrainW8A8Vec::TrainMxQuantWithLayout<SavedGateUpQuantUbLayout, true> quant;
    std::array<uint32_t, 16> counts;
    uint32_t Rows(uint32_t e) const { return counts[e]; }
    uint32_t Begin(uint32_t) const { return lane.first; }
    uint32_t PadBegin(uint32_t) const { return lane.before; }
    uint32_t TokenPitch(uint32_t e) const { return (Rows(e) + 127) / 128 * 128; }
    uint64_t DqData(uint32_t) const { return qBase; }
    uint64_t DqScale(uint32_t) const { return sBase; }
    bool UsesDyStripes(uint32_t e, uint32_t rows) const { return rows >= 1024 && e != 3; }
    uint32_t HotDyMarks(uint32_t e, uint32_t rows) const
    {
        return readyGrad_ && e == 3 ? HotDyReads::Marks(rows, H, a.dyRowBytes) : 0U;
    }
    bool UsesXStripes(uint32_t, uint32_t rows) const
    {
        return rows >= 2048U;
    }
    int32_t* DyStripeLine(uint32_t, uint32_t stripe) { assert(!lane.replay); return counters + stripe; }
    int32_t* XStripeLine(uint32_t, uint32_t stripe) { assert(lane.xRun); return counters + stripe; }
    void WaitReplayRows(uint32_t e, uint32_t group, uint32_t count)
    {
        assert(lane.replay && e == 6 && (lane.xRun ? group != lane.group : (lane.group == UINT32_MAX || group > lane.group)));
        assert(group * 256 < lane.rows && count == std::min(256U, lane.rows - group * 256));
        lane.group = group;
    }
    uint64_t Addr(uint64_t value) { return value; }
    template<uint32_t M, uint32_t N, bool Pipe = false>
    void RequantizeTokenTiles(uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, bool);
    void RequantizeToken(uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, bool,
                         uint32_t = 0U, uint32_t = UINT32_MAX);
};
#define __aicore__
#define __gm__
#include "kernels/mega_moe/stage/mega_moe_w8a8_requantize_backward.hpp"
#undef __gm__
#undef __aicore__

void Check(const std::array<uint32_t, 16>& counts, uint32_t packed, bool enabled, bool ready)
{
    FusedTrain train{};
    train.counts = counts;
    train.a.experts = counts.size();
    train.a.flexbalFastPath = 1;
    train.a.dyRowBytes = packed;
    train.a.backwardTransportFlags = enabled ? kDyPipe : 0;
    train.readyGrad_ = ready;
    DyPipeRotation rotation;
    for (uint32_t e = 0; e < counts.size(); ++e) {
        const uint32_t rows = counts[e], depth = (rows + 127) / 128;
        const bool stripes = train.UsesDyStripes(e, rows);
        const auto marks = train.HotDyMarks(e, rows);
        const uint32_t run = stripes ? DyStripePlan(rows).run : 1;
        const uint32_t tasks = depth * (H / 256U);
        const bool regular = stripes && rows % 128 == 0 && depth % run == 0 && (tasks / run) % 32;
        const bool paired = ready && tasks >= 32 && (enabled || regular);
        writes.assign(depth * (H / 128U), 0);
        std::fill(counters, counters + H / 256U, 0);
        uint32_t fills = 0;
        for (uint32_t worker = 0; worker < 32; ++worker) {
            lane = Lane{};
            lane.depth = depth;
            lane.rows = rows;
            lane.packed = packed;
            lane.paired = paired;
            lane.marks = marks;
            train.RequantizeToken(0, 0, 0, 0, H, worker, 32, e, true, false);
            assert(lane.released == marks);
            for (const auto& events : lane.flags) for (auto event : events) assert(!event);
            assert(lane.published == (stripes ? lane.stripes.size() : 0));
            assert(lane.loads.size() == 2 * lane.stripes.size());
            if (paired) {
                const uint32_t phase = enabled ? rotation.Lane(worker) : (worker + 32U - (e * (tasks / run)) % 32U) % 32U;
                uint32_t expected = 0;
                for (uint32_t j = phase * run; j < depth * (H / 256U); j += run * 32)
                    expected += std::min(run, depth * (H / 256U) - j);
                assert(lane.stripes.size() == expected);
            }
            fills += lane.fills;
        }
        for (int n : writes) assert(n == 1);
        for (uint32_t c = 0; c < H / 256U; ++c) assert(counters[c] == (stripes ? int(depth) : c < marks ? 32 : 0));
        assert(fills == (rows % 64 ? (depth * (H / 256U) >= 32 ? H / 128U : H / 64U) : 0));
        rotation.Advance(rows, stripes, H / 256U);
    }
}
void CheckTailX(uint32_t packed, uint32_t rows, bool ready, uint32_t world = 32,
                uint32_t skip = 0, uint32_t limit = UINT32_MAX)
{
    FusedTrain train{};
    train.a.experts = 16;
    train.a.hidden = H;
    train.a.world = world;
    train.a.ffn = H == 3584U ? 1792U : 2560U;
    train.a.tokens = 4096;
    train.a.flexbalFastPath = 1;
    train.a.replayRowBytes = packed;
    train.readyGrad_ = ready;
    train.a.backwardTransportFlags = kTailX | kDyPipe;
    train.counts[6] = rows;
    const uint32_t depth = (rows + 127) / 128;
    const bool wide = ready && !skip && limit == UINT32_MAX &&
        H % 256U == 0U && depth * (H / 256U) >= kFlexWorkers;
    const uint32_t panel = wide ? 256U : 128U;
    const uint32_t tasks = std::min(limit, depth * (H / panel));
    const bool striped = wide && rows >= 2048U;
    std::fill(counters, counters + H / 256U, 0);
    writes.assign(depth * (H / 128U), 0);
    for (uint32_t worker = 0; worker < 32; ++worker) {
        lane = Lane{};
        lane.first = 22270;
        lane.depth = depth;
        lane.rows = rows;
        lane.packed = packed;
        lane.replay = lane.paired = true;
        lane.expectPinned = ready;
        lane.panel = panel;
        lane.before = 22336U;
        lane.xRun = striped ? (depth >= 32U ? 4U : 2U) : 0U;
        const uint32_t phase = wide ? (lane.before / 128U) * (H / 256U) % 32U : 0U;
        lane.worker = (worker + 32U - phase) % 32U + skip * 32U;
        train.RequantizeToken(qBase, packed ? qBase + H : sBase, 0, 0, H, worker, 32, 6, false, true, skip, limit);
        const auto run = striped ? lane.xRun : 1U;
        uint32_t expected = 0;
        for (uint32_t j = lane.worker * run; j < tasks; j += 32U * run)
            expected += std::min(run, tasks - j);
        assert(lane.stripes.size() == expected);
        assert(lane.loads.size() == 2 * expected && lane.published == (striped ? expected : 0U));
        for (const auto& events : lane.flags) for (int event : events) assert(!event);
    }
    for (uint32_t c = 0; c < H / 256U; ++c) assert(counters[c] == (striped ? int(depth) : 0));
    for (uint32_t i = 0; i < writes.size(); ++i) {
        const auto task = i % depth * (H / panel) + i / depth * 128U / panel;
        assert(writes[i] == int(task >= skip * 32U && task < tasks));
    }
}
} // namespace

int main()
{
    for (auto hidden : {3584U, 7168U, 8192U}) {
        H = hidden;
        for (auto packed : {0U, H + H / 32U, (H + H / 32U + 127U) & ~127U}) {
            for (auto rows : {0U, 1U, 63U, 64U, 65U, 127U, 128U, 129U, 255U, 256U, 257U, 319U, 320U, 321U,
                              383U, 384U, 385U, 2047U, 2048U, 2049U, 3515U, 3968U, 3969U, 11418U,
                              4096U, 4097U, 6488U, 7548U, 32768U})
                for (bool ready : {false, true}) CheckTailX(packed, rows, ready);
            CheckTailX(packed, 4097, true, 16);
            if (H == 7168U) {
                for (uint32_t m : {2047U, 2048U, 3969U, 4097U, 8193U, 11713U, 32768U}) {
                    CheckTailX(packed, m, true, 64);
                    CheckTailX(packed, m, true, 64, 1, 177);
                }
            }
            CheckTailX(packed, 4097, true, 32, 1, 177);
            CheckTailX(packed, 4097, true, 32, 0, 99);
            for (bool enabled : {false, true}) for (bool ready : {false, true}) {
                Check({513, 83, 1756, 24433}, packed, enabled, ready);
                Check({0, 1, 63, 2049, 64, 127, 128, 256, 257, 999, 1024, 1921, 2048, 3969, 4097, 15621}, packed,
                      enabled, ready);
                Check({4096, 4096, 4096, 4096, 2048, 2048, 1024, 1024, 3840, 3968, 4224, 4608, 8192, 0, 0, 0},
                      packed, enabled, ready);
                Check({2615, 1478, 3242, 6213, 6655, 2151, 1929, 6056, 2429}, packed, enabled, ready);
            }
        }
    }
    std::cout << "dY rotation, tail X replay waits, packed planes, tails and publication order passed\n";
}
