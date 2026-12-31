// Copyright (c) 2026, Lu Lu

// Run the device transpose and issue order on the host. Keep stores live
// until their MTE3->V credit is consumed. The mock compares BF16 bit patterns
// per MX group and the GM addresses, not device FP8 arithmetic or latency.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "kernels/mega_moe/common/mega_moe_w8a8_saved_layout.hpp"

namespace {
using namespace MegaMoeTrainW8A8;
using L = HpPipeUbLayout;
using Dz = SavedGateUpQuantUbLayout;
static_assert(L::transpose == 192 * 1024 && L::gateData == 224 * 1024);
static_assert(L::upData == 160 * 1024 && L::upScale == 176 * 1024);
static_assert(L::totalBytes == 247 * 1024);
namespace Catlass::Arch::Ascend950 { constexpr uint32_t UB_SIZE = 248 * 1024; }
using bfloat16_t = uint16_t;
using GM_ADDR = uint64_t;
constexpr uint32_t PIPE_V = 0, EVENT_ID4 = 4, EVENT_ID5 = 5;
constexpr GM_ADDR dataBase = 0x10100000, scaleBase = 0x20200000;
enum class TPosition { VECIN, VECCALC };
enum class HardEvent { MTE3_V, MTE3_MTE2 };
alignas(32) std::array<uint16_t, Catlass::Arch::Ascend950::UB_SIZE / 2> memory;
auto* const ub = reinterpret_cast<unsigned char*>(memory.data());
struct Store {
    bool pending;
    uint32_t data, scale;
    std::array<unsigned char, L::kElements> dataImage;
    std::array<unsigned char, L::kRows * 32> scaleImage;
};
struct Recorder {
    bool credits[2]{};
    Store stores[2]{};
    uint32_t pitch, row, col, issued, transposes, barriers, syncs;
} rec;

template<HardEvent E> void SetFlag(uint32_t ev)
{
    static_assert(E == HardEvent::MTE3_V);
    assert((ev == 4 || ev == 5) && !rec.credits[ev - 4]);
    rec.credits[ev - 4] = true;
}
template<HardEvent E> void WaitFlag(uint32_t ev)
{
    static_assert(E == HardEvent::MTE3_V);
    assert((ev == 4 || ev == 5) && rec.credits[ev - 4]);
    rec.credits[ev - 4] = false;
    auto& s = rec.stores[ev - 4];
    if (!s.pending) return;
    assert(!std::memcmp(ub + s.data, s.dataImage.data(), s.dataImage.size()));
    assert(!std::memcmp(ub + s.scale, s.scaleImage.data(), s.scaleImage.size()));
    s.pending = false;
}
template<int P> void PipeBarrier() { static_assert(P == PIPE_V); ++rec.barriers; }
template<HardEvent E> void SyncFunc()
{
    static_assert(E == HardEvent::MTE3_MTE2);
    assert(rec.issued == 2 && rec.stores[0].pending && rec.stores[1].pending);
    ++rec.syncs;
}
template<class T> struct LocalTensor {
    TPosition pos;
    uint32_t base, size;
    template<class U> LocalTensor<U> ReinterpretCast() { return {pos, base, size}; }
    void* GetPhyAddr() const { return ub + base; }
};
struct TransDataTo5HDParams { bool a, b; uint32_t reps, dstStep, srcStep; };
template<class T> void TransDataTo5HD(uint64_t* dst, uint64_t* src, TransDataTo5HDParams p)
{
    static_assert(std::is_same_v<T, uint16_t>);
    assert(!p.a && !p.b && p.reps == 8 && p.srcStep == 1 && p.dstStep == 128);
    assert(rec.barriers == rec.issued * 2 + 1);
    ++rec.transposes;
    for (uint32_t rep = 0; rep < p.reps; ++rep)
        for (uint32_t i = 0; i < 16; ++i)
            for (uint32_t j = 0; j < 16; ++j) {
                auto* in = reinterpret_cast<T*>(src[i]) + rep * p.srcStep * 16 + j;
                auto* out = reinterpret_cast<T*>(dst[j]) + rep * p.dstStep * 16 + i;
                assert(in >= memory.data() + Dz::gateData / 2 && in < memory.data() + L::transpose / 2);
                assert(out >= memory.data() + L::transpose / 2 && out < memory.data() + L::gateData / 2);
                *out = *in;
            }
}
uint16_t input(uint32_t token, uint32_t feature)
{
    return uint16_t((token * 256 + feature) * 40503U + 0x7fc0U);
}
namespace MegaMoeTrainW8A8Vec {
template<class Layout, bool Paired> struct TrainMxQuantWithLayout {
    static_assert(std::is_same_v<Layout, L> && !Paired);
    void QuantizeTileSlot(uint32_t slot, LocalTensor<bfloat16_t> src, GM_ADDR data, GM_ADDR scale,
                          uint16_t rows, uint16_t cols, uint32_t pitch, uint64_t offset, bool cached, bool pinned)
    {
        assert(slot == rec.issued && slot < 2 && cached && pinned);
        assert(rec.barriers == 2 * (slot + 1) && rec.transposes == 8 * (slot + 1));
        assert(rows == 128 && cols == 128 && src.size == L::kElements && src.base == L::transpose);
        assert(data == dataBase && scale == scaleBase && pitch == rec.pitch);
        WaitFlag<HardEvent::MTE3_V>(4 + slot);
        auto& s = rec.stores[slot];
        s.data = slot ? L::upData : L::gateData;
        s.scale = slot ? L::upScale : L::gateScale;
        const auto* tile = static_cast<const uint16_t*>(src.GetPhyAddr());
        for (uint32_t f = 0; f < rows; ++f)
            for (uint32_t t = 0; t < 128; t += 32) {
                // The reference stored each 64-token half separately.
                const uint32_t feature = slot * 128 + f;
                const uint64_t oldBase = uint64_t(rec.col + feature) * pitch + rec.row + (t / 64) * 64;
                assert(offset + f * pitch + t == oldBase + t % 64);
                assert(offset / 32 + f * (pitch / 32) + t / 32 == oldBase / 32 + (t % 64) / 32);
                for (uint32_t i = 0; i < 32; ++i)
                    assert(tile[f * 128 + t + i] == input(t + i, feature));
            }
        std::memset(ub + L::compactScale, 0x5a, L::totalBytes - L::compactScale);
        std::memset(ub + s.data, 0xa0 + slot, s.dataImage.size());
        std::memset(ub + s.scale, 0xb0 + slot, s.scaleImage.size());
        std::memcpy(s.dataImage.data(), ub + s.data, s.dataImage.size());
        std::memcpy(s.scaleImage.data(), ub + s.scale, s.scaleImage.size());
        s.pending = true;
        ++rec.issued;
        SetFlag<HardEvent::MTE3_V>(4 + slot);
    }
};
}  // namespace MegaMoeTrainW8A8Vec

#define __aicore__
#include "kernels/mega_moe/stage/mega_moe_w8a8_hp_pipe.hpp"
#undef __aicore__

void run(uint32_t pitch, uint32_t row, uint32_t col)
{
    rec = {};
    rec.pitch = pitch;
    rec.row = row;
    rec.col = col;
    memory.fill(0xbeef);
    for (uint32_t t = 0; t < 128; ++t)
        for (uint32_t f = 0; f < 256; ++f)
            memory[Dz::gateData / 2 + t * 256 + f] = input(t, f);
    QuantizeFullHp({TPosition::VECIN, Dz::gateData, 128 * 256}, dataBase, scaleBase, pitch, row, col);
    assert(rec.syncs == 1 && rec.issued == 2 && rec.barriers == 5);
    // Delay each Hp store until the last legal moment in the feature dZ
    // quantizer, overwriting the full destination and all shared scratch.
    for (uint32_t slot = 0; slot < 2; ++slot) {
        assert(rec.stores[slot].pending);
        WaitFlag<HardEvent::MTE3_V>(4 + slot);
        std::memset(ub + (slot ? Dz::upData : Dz::gateData), 0xcc, Dz::kElements);
        std::memset(ub + (slot ? Dz::upScale : Dz::gateScale), 0xdd, Dz::kRows * 32);
        std::memset(ub + Dz::compactScale, 0xee, Dz::kGroups * 2);
        std::memset(ub + Dz::maxExp, 0xff, Dz::totalBytes - Dz::maxExp);
        SetFlag<HardEvent::MTE3_V>(4 + slot);
    }
    WaitFlag<HardEvent::MTE3_V>(4);
    WaitFlag<HardEvent::MTE3_V>(5);
    assert(!rec.credits[0] && !rec.credits[1]);
    for (uint32_t i = 0; i < Dz::gateData / 2; ++i) assert(memory[i] == 0xbeef);
    for (uint32_t i = L::totalBytes / 2; i < memory.size(); ++i) assert(memory[i] == 0xbeef);
}
}  // namespace

int main()
{
    for (bool ready : {false, true})
        for (bool enabled : {false, true})
            for (uint32_t rows = 0; rows <= 129; ++rows)
                for (uint32_t cols : {64U, 128U, 240U, 256U, 272U})
                    for (uint32_t stride : {128U, 256U, 272U})
                        assert(CanPipeHp(ready, enabled, rows, cols, stride) ==
                               (ready && enabled && rows == 128U && cols == 256U && stride == cols));
    for (uint32_t pitch : {128U, 192U, 320U, 1088U, 4352U})
        for (uint32_t row : {0U, pitch - 128U})
            for (uint32_t col = 0; col < 1792; col += 256)
                run(pitch, row, col);
}
