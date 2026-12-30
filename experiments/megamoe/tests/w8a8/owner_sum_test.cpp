// Run the actual GradientTiles SUM and drain code with host memory operations.
// Some loads complete at the acquire event to check the prefetch schedule.
// Device timing and arbitrary hardware reordering are outside this model.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#define __NPU_DEVICE__ 1
#define __host_aicore__
#define __aicore__
#define __gm__
#define __ubuf__
#define __simd_vf__
#define __VEC_SCOPE__
using GM_ADDR = uint8_t*;
struct MegaMoeTrainTimerDevice {};
namespace MegaMoeTrainTimer { enum DynamicTimingType { AIV_BW_OWNER_DW1_SUM, AIV_BW_OWNER_DW2_SUM,
    AIV_BW_OWNER_DW1_WAIT, AIV_BW_OWNER_DW2_WAIT }; }
uint32_t timedTiles = 0;
struct MegaMoeTrainTimerTileScope {
    template<class... A> MegaMoeTrainTimerTileScope(A...) { ++timedTiles; }
};

namespace AscendC {
using bfloat16_t = uint16_t;
constexpr int EVENT_ID0 = 0, EVENT_ID1 = 1, PIPE_V = 2;
enum class MemDsbT { ALL };
enum class HardEvent { FIX_S, V_MTE2, MTE2_V, V_MTE3, MTE3_V, MTE3_MTE2, MTE3_S, MTE2_S, S_MTE2 };
enum class TPosition { VECCALC, VECIN };
enum class CacheMode { CACHE_MODE_NORMAL, CACHE_MODE_DISABLE };
enum class RoundMode { CAST_NONE, CAST_RINT, UNKNOWN };
bool live[int(HardEvent::S_MTE2) + 1][2]{};
std::vector<HardEvent> events;
// In the final drain fixture a packed remote DMA becomes visible only
// on MTE2_V. A store can overlap one future DMA, never the end of a run.
bool deferLoad = false;
uint16_t* pendingDst = nullptr;
const uint16_t *pendingSrc = nullptr, *blockedSrc = nullptr;
uint64_t* delayedFlag = nullptr;
int32_t* arriving = nullptr;
uint32_t overlaps = 0;
constexpr uint64_t epochValue = 12345;
template<HardEvent e> void SetFlag(int id) { assert(!live[int(e)][id]); live[int(e)][id] = true; }
template<HardEvent e> void WaitFlag(int id) {
    assert(live[int(e)][id]); live[int(e)][id] = false; events.push_back(e);
    if (e == HardEvent::MTE2_V && pendingDst) {
        std::memcpy(pendingDst, pendingSrc, 65536);
        pendingDst = nullptr;
    }
    if (e == HardEvent::MTE3_S) {
        assert(!pendingDst);
        if (delayedFlag) {
            *delayedFlag = epochValue;
            delayedFlag = nullptr;
            blockedSrc = nullptr;
        }
    }
}
template<HardEvent e> void SyncFunc() { SetFlag<e>(0); WaitFlag<e>(0); }
template<MemDsbT> void DataSyncBarrier() {}
template<int> void PipeBarrier() {}
template<class T> T ReadGmByPassDCache(T* p) {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}
template<class T, class U> void WriteGmByPassDCache(T* p, U v) {
    const T value = static_cast<T>(v);
    std::memcpy(p, &value, sizeof(value));
}
uint64_t GetSystemCycle() { static uint64_t n; return n++; }

alignas(64) uint8_t ub[224*1024];
template<class T> struct LocalTensor {
    T* p;
    uint32_t n;
    LocalTensor(TPosition, uint32_t off, uint32_t len) : p(reinterpret_cast<T*>(ub+off)), n(len) {
        assert(off % 32 == 0 && off + len*sizeof(T) <= sizeof(ub));
    }
    T* GetPhyAddr() const { return p; }
    T GetValue(uint32_t i) const {
        assert(i < n && !events.empty() && events.back() == HardEvent::MTE2_S);
        T value;
        std::memcpy(&value, p + i, sizeof(value));
        return value;
    }
    LocalTensor operator[](uint32_t i) const {
        assert(i < n);
        auto out = *this; out.p += i; out.n -= i;
        return out;
    }
};
template<class T> struct GlobalTensor {
    T* p;
    void SetGlobalBuffer(T* ptr) { p = ptr; }
    void SetL2CacheHint(CacheMode) {}
    T GetValue(int i) { return p[i]; }
};
struct DataCopyExtParams { uint32_t count, len, srcGap, dstGap, pad; };
template<class T> struct DataCopyPadExtParams { bool enable; int a,b,c; };
std::vector<uint32_t> loads, stores;
template<class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams cp,
                                   DataCopyPadExtParams<T>) {
    // GM -> UB pads each row to the next 32-byte block, even with padding disabled.
    const uint32_t stride = (cp.len + 31U) & ~31U;
    assert(cp.dstGap == 0 && cp.count * stride <= dst.n * sizeof(T));
    loads.push_back(cp.count);
    for (uint32_t i = 0; i < cp.count; ++i)
        std::memcpy(dst.p + i*stride/sizeof(T), src.p + i*(cp.len+cp.srcGap)/sizeof(T), cp.len);
}
template<class T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams cp) {
    assert(cp.srcGap == 0 && cp.count * cp.len <= src.n * sizeof(T));
    if (pendingDst) ++overlaps;
    if (arriving) {
        assert(pendingDst && !*arriving);
        *arriving = 1;  // The helper requests work while another remote DMA is queued.
        arriving = nullptr;
    }
    stores.push_back(cp.count);
    for (uint32_t i = 0; i < cp.count; ++i)
        std::memcpy(dst.p + i*(cp.len+cp.dstGap)/sizeof(T), src.p + i*cp.len/sizeof(T), cp.len);
}
uint32_t packedLoads = 0;
void DataCopy(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src, uint32_t n) {
    assert(n <= dst.n && (n == 32 * 256 || n == 64 * 256 || n == 128 * 256));
    loads.push_back(n / 256); ++packedLoads;
    if (deferLoad) {
        assert(!pendingDst && n == 128 * 256 && src.p != blockedSrc);
        pendingDst = dst.p;
        pendingSrc = src.p;
        return;
    }
    std::memcpy(dst.p, src.p, n * sizeof(bfloat16_t));
}
void DataCopy(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
    assert(n == 64 * 256 && n <= dst.n);
    std::memcpy(dst.p, src.p, n * sizeof(float));
}
void Duplicate(LocalTensor<float> dst, float f, uint32_t n) {
    assert(n <= dst.n); std::fill_n(dst.p, n, f);
}
float expand(uint16_t v) {
    uint32_t x = uint32_t(v) << 16;
    float f; std::memcpy(&f, &x, sizeof(f)); return f;
}
uint16_t roundBf16(float f) {
    uint32_t x; std::memcpy(&x, &f, sizeof(f));
    return uint16_t((x + 0x7fffU + ((x >> 16) & 1U)) >> 16);
}
void Cast(LocalTensor<float> dst, LocalTensor<uint16_t> src, RoundMode mode, uint32_t n) {
    assert(mode == RoundMode::CAST_NONE && n <= dst.n && n <= src.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = expand(src.p[i]);
}
void Cast(LocalTensor<uint16_t> dst, LocalTensor<float> src, RoundMode mode, uint32_t n) {
    assert(mode == RoundMode::CAST_RINT && n <= dst.n && n <= src.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = roundBf16(src.p[i]);
}
void Add(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) {
    assert(n <= dst.n && n <= a.n && n <= b.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = a.p[i] + b.p[i];
}

// Execute the indexed one- and two-guest vector paths with 64 CPU lanes.
namespace Reg {
enum class RegLayout { ZERO };
enum class SatMode { UNKNOWN, NO_SAT };
enum class MaskMergeMode { ZEROING };
enum class MaskPattern { ALL };
enum class LoadDist { DIST_UNPACK_B16 };
enum class StoreDist { DIST_PACK_B32 };
struct CastTrait { RegLayout layout; SatMode sat; MaskMergeMode merge; RoundMode mode; };
template<class T> struct RegTensor { T v[64]; };
template<class T, MaskPattern> bool CreateMask() { return true; }
template<class T, LoadDist> void DataCopy(RegTensor<T>& dst, const T* src) {
    std::copy_n(src, 64, dst.v);
}
template<class T, StoreDist> void DataCopy(T* dst, const RegTensor<T>& src, bool) {
    std::copy_n(src.v, 64, dst);
}
template<class D, class S, const CastTrait& trait>
void Cast(RegTensor<D>& dst, const RegTensor<S>& src, bool) {
    for (int i = 0; i < 64; ++i) {
        if constexpr (trait.mode == RoundMode::CAST_RINT) dst.v[i] = roundBf16(src.v[i]);
        else dst.v[i] = expand(src.v[i]);
    }
}
void Duplicate(RegTensor<float>& dst, float v, bool) { std::fill_n(dst.v, 64, v); }
uint32_t registerAdds = 0;
void Add(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, bool) {
    ++registerAdds;
    for (int i = 0; i < 64; ++i) dst.v[i] = a.v[i] + b.v[i];
}
} // namespace Reg
} // namespace AscendC

// A GET uses a symmetric address and becomes readable only after quiet.
#define DEEPEP_MEGAMOE_UDMA 1
#define __DAV_C310_VEC__ 1
constexpr int PIPE_S = 0;
struct Qps { unsigned qp_num = 33; } qps;
Qps* aclshmemi_udma_qp_info_fetch() { return &qps; }
GM_ADDR symmetricBase, peerBases[16]{}, queuedDst[16]{}, queuedSrc[16]{};
int worker = 0;
int expectedQp = -1;
constexpr size_t tileBytes = 128 * 256 * sizeof(float);
template<class T, int> void aclshmemx_udma_qp_get_nbi(T* dst, T* src, void*, size_t n, int peer, int qp) {
    const int wantQp = expectedQp >= 0 ? expectedQp : 32 + worker;
    assert(peer > 0 && peer < 16 && peerBases[peer] && !queuedDst[peer] && qp == wantQp && n == tileBytes);
    queuedDst[peer] = dst;
    queuedSrc[peer] = peerBases[peer] + (src - symmetricBase);
}
void aclshmemx_udma_qp_quiet(int peer, int qp) {
    const int wantQp = expectedQp >= 0 ? expectedQp : 32 + worker;
    assert(peer > 0 && peer < 16 && queuedDst[peer] && qp == wantQp);
    std::memcpy(queuedDst[peer], queuedSrc[peer], tileBytes);
    queuedDst[peer] = nullptr;
}

#include "kernels/mega_moe/common/mega_moe_gradient_tiles.hpp"
#include "kernels/mega_moe/common/mega_moe_weight_swizzle.hpp"

void checkHomeSnapshot(bool fp32)
{
    using namespace AscendC;
    using namespace MegaMoeBalance;
    constexpr WindowLayout layout(32, 3584, 1792, 8, 8);
    static_assert(layout.activeOffset == layout.epochOffset + 64);
    alignas(64) uint8_t control[layout.tileReadyOffset + 64], other[sizeof(control)]{};
    alignas(64) int32_t map[32 * 16 + 1];
    GM_ADDR windows[32]{};
    int32_t offsets[16]{};
    GlobalTensor<int32_t> ends;
    ends.SetGlobalBuffer(offsets);
    for (uint32_t rank = 0; rank < 32; ++rank) {
        std::fill_n(windows, 32, static_cast<GM_ADDR>(other));
        windows[rank] = control;
        auto init = [&](GradientTiles& t, uint32_t shift = 0, uint32_t h = 3584, uint32_t f = 1792) {
            return t.Init(reinterpret_cast<GM_ADDR>(map + shift), 0, 8, windows, rank, 32, 16,
                          h, f, true, fp32, false, false, true);
        };
        std::memset(control, 0xa5, sizeof(control));
        for (uint64_t epoch = 1; epoch <= 2; ++epoch) {
            const int32_t first = rank * 8;
            std::fill_n(map, 32 * 16 + 1, -1);
            map[0] = first + 1;  // Ignore home slots.
            map[8] = first - 1;
            map[9] = first + 8;
            if (epoch == 1) {
                map[11] = first;
                map[7 * 16 + 8] = map[17 * 16 + 13] = first + 4;
                map[31 * 16 + 15] = first + 7;
            }
            const uint32_t expected = epoch == 1 ? 0x91U : 0U;
            GradientTiles writer{}, fallback{}, wide{};
            assert(!init(fallback, 1) && init(wide, 0, 7168, 2560));
            assert(!fallback.bf16RegisterSum && fallback.sharedHomes.bits[0] == expected);
            windows[rank] = control + 8;
            GradientTiles misaligned{};
            assert(!init(misaligned) && misaligned.sharedHomes.bits[0] == expected);
            windows[rank] = control;
            const bool snapshot = init(writer);
            assert(snapshot);
            assert(!writer.sharedHomes.Any());
            GradientTiles readers[95]{};
            for (auto& reader : readers) assert(init(reader));
            writer.Begin(ends, true, 4096, epoch);
            uint8_t before[sizeof(control)];
            std::memcpy(before, control, sizeof(control));
            std::memset(ub, 0xa5, sizeof(ub));
            loads.clear(); events.clear();
            writer.PublishHomeMask();
            assert(loads == std::vector<uint32_t>{32} && events == std::vector<HardEvent>{HardEvent::MTE2_S});
            assert(ub[16383] == 0xa5 && ub[17408] == 0xa5);
            for (uint32_t i = 0; i < sizeof(control); ++i)
                if (i < layout.epochOffset + 8 || i >= layout.epochOffset + (epoch == 1 ? 24 : 16)) assert(control[i] == before[i]);
            // Once the mixed-core fence joins all lanes, no one needs UB.
            std::memset(ub, 0, sizeof(ub));
            writer.LoadHomeMask();
            assert(writer.bf16RegisterSum == !fp32);
            assert(writer.Epoch() == epoch && writer.sharedHomes.bits[0] == expected);
            for (auto& reader : readers) {
                reader.LoadHomeMask();
                assert(reader.Epoch() == epoch && reader.sharedHomes.bits[0] == expected);
            }
        }
    }
    // Compare the exact ordered contributor sequence, including empty
    // slots, partial words, the last fitting record and the full-scan fallback.
    {
        std::fill_n(windows, 32, static_cast<GM_ADDR>(other));
        windows[0] = control;
        for (uint32_t count : {0U, 1U, 3U, 4U, 5U, 22U, 24U, 25U, 256U}) {
            std::fill_n(map, 512, -1);
            for (uint32_t i = 0; i < count; ++i)
                map[(i / 8) * 16 + 8 + i % 8] = (i * 3U) % 8U;
            GradientTiles fast{}, slow{};
            auto initIndex = [&](GradientTiles& t, bool snapshot) {
                assert(t.Init(reinterpret_cast<GM_ADDR>(map), 0, 8, windows, 0, 32, 16,
                              3584, 1792, true, fp32, false, false, snapshot) == snapshot);
            };
            initIndex(fast, true);
            initIndex(slow, false);
            fast.PublishHomeMask();
            fast.LoadHomeMask();
            assert(fast.indexedGuests == count);
            assert(fast.bf16RegisterSum == !fp32 && !slow.bf16RegisterSum);
            for (uint32_t variant = 0; variant < 2; ++variant) {
                for (uint32_t j = 0; j < 16; ++j) {
                    fast.Active(0)[j] = (j + variant) % 2;
                    fast.Active(1)[j] = (j + variant) % 3;
                }
                GradientTiles::Contributors a{}, b{};
                fast.Collect(a);
                slow.Collect(b);
                assert(a.localRows.bits[0] == b.localRows.bits[0]);
                for (uint32_t e = 0; e <= 8; ++e) assert(a.offsets[e] == b.offsets[e]);
                for (uint32_t j = 0; j < a.offsets[8]; ++j) assert(a.ids.Get(j) == b.ids.Get(j));
            }
        }
        std::fill_n(reinterpret_cast<uint32_t*>(other + layout.activeOffset), 16, 0U);
    }
    for (auto byte : other) assert(byte == 0);
    loads.clear(); events.clear();
}

void checkSnapshot(uint32_t world, uint32_t home, uint32_t copies, bool enabled = true)
{
    using namespace AscendC;
    using namespace MegaMoeBalance;
    assert(FitsBalanceSlots(world, home, copies));
    const uint32_t rank = world / 2, slots = home + copies;
    const WindowLayout layout(world, 7168, 2304, home, copies);
    const size_t stride = layout.tileReadyOffset + 64;
    std::vector<uint8_t> pool(world * stride + 64);
    auto* start = pool.data() + ((64U - (uintptr_t(pool.data()) & 63U)) & 63U);
    GM_ADDR windows[kMaxWorld]{};
    for (uint32_t p = 0; p < world; ++p) windows[p] = start + p * stride;
    alignas(64) int32_t map[kMaxWorld * (kMaxHomeExperts + kMaxReplicaSlots)];
    assert(world * slots <= sizeof(map) / sizeof(map[0]));
    const int32_t first = rank * home;
    for (uint32_t count : {0U, 1U, 4U, 17U, 24U, 25U}) {
        if (count > world * copies) continue;
        std::fill_n(map, world * slots, -1);
        for (uint32_t p = 0; p < world; ++p) map[p * slots] = first; // Decoy in a home slot.
        HomeMask expected{};
        for (uint32_t i = 0; i < count; ++i) {
            // Span all batches. The last guest can encode home 31 and physical slot 2047.
            const uint32_t j = count == 1 ? world * copies - 1 : i * (world * copies - 1) / (count - 1);
            const uint32_t e = home - 1 - (3 * i) % home;
            map[(j / copies) * slots + home + j % copies] = first + e;
            expected.Set(e);
        }
        auto init = [&](GradientTiles& t, bool allow, bool fp32) {
            return t.Init(reinterpret_cast<GM_ADDR>(map), 0, home, windows, rank, world, slots,
                          7168, 2304, true, fp32, false, false, allow);
        };
        GradientTiles fast{}, slow{}, bf16{};
        assert(!init(slow, false, true) && init(bf16, true, false) == enabled);
        assert(init(fast, true, true) == enabled);
        if (enabled) {
            // Poison unused UB lanes with a *valid* home to detect accidental padding reads.
            std::memset(ub, 0xa5, sizeof(ub));
            for (uint32_t i = 0; i < 256; ++i) std::memcpy(ub + 16384 + i * 4, &first, 4);
            loads.clear(); events.clear();
            fast.PublishHomeMask();
            const uint32_t batch = 256 / ((copies + 7U) & ~7U);
            const uint32_t batches = (world + batch - 1) / batch;
            assert(loads.size() == batches && events.size() == 2 * batches - 1);
            for (uint32_t b = 0; b < batches; ++b) {
                assert(loads[b] == std::min(batch, world - b * batch));
                assert(events[2 * b] == HardEvent::MTE2_S);
                if (b) assert(events[2 * b - 1] == HardEvent::S_MTE2);
            }
            assert(ub[16383] == 0xa5 && ub[17408] == 0xa5);
            fast.LoadHomeMask();
            assert(fast.indexedGuests == count);
            bf16.PublishHomeMask();
            bf16.LoadHomeMask();
            assert(bf16.indexedGuests == count);
        }
        assert(!fast.bf16RegisterSum && bf16.bf16RegisterSum == enabled);
        for (uint32_t e = 0; e < home; ++e) {
            assert(slow.sharedHomes.Has(e) == expected.Has(e));
            assert(fast.sharedHomes.Has(e) == expected.Has(e));
            assert(bf16.sharedHomes.Has(e) == expected.Has(e));
        }
        if (!enabled) continue;
        // Read activation after publication and compare the exact peer order against full scan.
        for (uint32_t variant = 0; variant < 2; ++variant) {
            for (uint32_t p = 0; p < world; ++p)
                for (uint32_t s = 0; s < slots; ++s)
                    fast.Active(p)[s] = variant ? (p + s) % 3 : 1U;
            GradientTiles::Contributors a{}, b{}, c{};
            fast.Collect(a);
            slow.Collect(b);
            bf16.Collect(c);
            for (auto* result : {&a, &c}) {
                assert(result->localRows.bits[0] == b.localRows.bits[0]);
                for (uint32_t e = 0; e <= home; ++e) assert(result->offsets[e] == b.offsets[e]);
                for (uint32_t j = 0; j < result->offsets[home]; ++j) assert(result->ids.Get(j) == b.ids.Get(j));
            }
        }
    }
    loads.clear(); events.clear();
}

void checkSettings()
{
    using namespace MegaMoeBalance;
    int32_t map[32 * 16]{};
    GM_ADDR windows[32];
    std::fill_n(windows, 32, reinterpret_cast<GM_ADDR>(map));
    for (bool fp32 : {false, true}) for (bool transpose : {false, true})
    for (bool packed : {false, true}) for (uint32_t h : {3520U, 3584U}) for (uint32_t f : {1728U, 1792U}) {
        GradientTiles tiles{};
        tiles.Init(windows[0], 0, 8, windows, 0, 32, 16, h, f, true, fp32, transpose, packed);
        assert(tiles.packedPartials == ((packed || fp32) && h == 3584U && f == 1792U));
        const WindowLayout layout = WindowLayout::W8A8(32, h, f, 8, 8);
        assert(tiles.partialOffset[0] == layout.grad1Offset && tiles.partialOffset[1] == layout.grad2Offset);
        const uint64_t plane = uint64_t(h) * f * tiles.ElementBytes();
        assert(layout.grad1Offset + 8 * 2 * plane <= layout.grad2Offset);
        assert(layout.grad2Offset + 8 * plane <= layout.totalBytes);
    }
}

// Simulate the producer's FIX in logical swizzle order. A rectangular
// projection catches a stale pitch even if H == 2F for the production shape.
void checkFp32OutputLayout(bool transposed)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    constexpr uint32_t world = 4, home = 2, slots = 4, h = 512, f = 768;
    constexpr uint32_t plane = h * f;
    const WindowLayout layout(world, h, f, home, slots - home);
    std::vector<uint64_t> ctrl(layout.controlBytes / 8), a(layout.totalBytes / 8), b(a.size());
    GM_ADDR windows[] = {reinterpret_cast<GM_ADDR>(ctrl.data()), reinterpret_cast<GM_ADDR>(a.data()),
                         reinterpret_cast<GM_ADDR>(b.data()), reinterpret_cast<GM_ADDR>(ctrl.data())};
    int32_t map[world * slots];
    std::fill_n(map, world * slots, -1);
    map[slots + 2] = map[2 * slots + 3] = 1;
    GradientTiles tiles{};
    tiles.Init(reinterpret_cast<GM_ADDR>(map), 0, home, windows, 0, world, slots, h, f, true, true, transposed);
    assert(tiles.packedPartials);
    ctrl[layout.epochOffset / 8] = epochValue;
    tiles.Active(0)[1] = tiles.Active(1)[2] = tiles.Active(2)[3] = 1;
    // (2^24 - 2^24) + odd. Summing the second guest first changes the answer.
    std::vector<float> w1(home * 2 * plane, 16777216.f), w2(home * plane, 16777216.f);
    for (unsigned m : {0U, 1U}) {
        const uint32_t rows = m ? h : 2 * f, cols = m ? f : h;
        const uint32_t pitch = transposed ? rows : cols;
        assert(tiles.OutputCols(m) == pitch);
        auto* first = reinterpret_cast<float*>(tiles.Partial(1, 2, m));
        auto* second = reinterpret_cast<float*>(tiles.Partial(2, 3, m));
        std::fill_n(first, rows * cols, -16777216.f);
        for (uint32_t j = 0; j < rows * cols / 65536U; ++j) {
            const auto coord = MegaMoeTrainW8A8::SwizzleWeightTile(j, rows / 256, cols / 256);
            const uint32_t r = (transposed ? coord.n : coord.m) * 256;
            const uint32_t c = (transposed ? coord.m : coord.n) * 256;
            const uint32_t base = r * pitch + c * 256;
            for (uint32_t i = 0; i < 256; ++i) for (uint32_t k = 0; k < 256; ++k) {
                const uint32_t x = coord.m * 256 + (transposed ? k : i);
                const uint32_t y = coord.n * 256 + (transposed ? i : k);
                second[base + i * 256 + k] = float(2 * (x * cols + y) + 1);
            }
            PublishGradientTilePair(tiles.Flags(0, 1, m), epochValue, r, c, pitch);
            WriteGradientTilePairFlags(tiles.Flags(1, 2, m), epochValue, r, c, pitch);
            WriteGradientTilePairFlags(tiles.Flags(2, 3, m), epochValue, r, c, pitch);
        }
    }
    for (uint32_t lane = 0; lane < 32; ++lane) {
        GradientTiles::OwnerDrain drain{};
        tiles.StartDrain(drain, lane, 32, reinterpret_cast<GM_ADDR>(w1.data()),
                         reinterpret_cast<GM_ADDR>(w2.data()), true);
        tiles.DrainReady(drain, 32, false, nullptr);
        assert(!drain.pending);
    }
    for (unsigned m : {0U, 1U}) {
        const auto& w = m ? w2 : w1;
        const uint32_t rows = m ? h : 2 * f, cols = m ? f : h;
        for (uint32_t i = 0; i < rows * cols; ++i) {
            const auto dst = transposed ? (i % cols) * rows + i / cols : i;
            assert(w[i] == 16777216.f && w[rows * cols + dst] == float(2 * i + 1));
        }
    }
}

// Emulate full 256x256 FIX writes in scheduler order, then read every 128-row
// ready half in strips. Each worker may borrow individual jobs before its
// persistent range. The destination is determined by coordinates alone.
void checkPackedReads(uint32_t rows, uint32_t cols)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    const uint32_t ms = rows / 256, ns = cols / 256;
    std::vector<uint16_t> plane(rows * cols);
    auto sample = [](uint32_t r, uint32_t c) { return uint16_t((r * 40503U) ^ (c * 317U)); };
    std::vector<uint8_t> hits(ms * ns);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        for (uint32_t job = lane; job < ms * ns; job += 32) {
            const auto c = MegaMoeTrainW8A8::SwizzleWeightTile(job, ms, ns);
            const uint32_t block = c.m * ns + c.n;
            assert(c.m < ms && c.n < ns);
            ++hits[block];
            assert(hits[block] == 1);
            for (uint32_t r = 0; r < 256; ++r) for (uint32_t i = 0; i < 256; ++i)
                plane[(block * 256 + r) * 256 + i] = sample(c.m * 256 + r, c.n * 256 + i);
        }
    }
    for (auto n : hits) assert(n == 1U);
    GradientTiles tiles{};
    tiles.packedPartials = true;
    auto* src = reinterpret_cast<GM_ADDR>(plane.data());
    for (uint32_t r = 0; r < rows; r += 128) for (uint32_t c = 0; c < cols; c += 256) {
        assert(GradientTileIndex(r, c, cols) == uint64_t(r / 128) * ns + c / 256);
        for (uint32_t strip : {32U, 64U, 128U}) for (uint32_t d = 0; d < 128; d += strip) {
            LocalTensor<uint16_t> dst(TPosition::VECCALC, 0, strip * 256);
            if (strip == 32) tiles.CopyBf16Partial<32>(dst, src, r + d, c, cols);
            if (strip == 64) tiles.CopyBf16Partial<64>(dst, src, r + d, c, cols);
            if (strip == 128) tiles.CopyBf16Partial<128>(dst, src, r + d, c, cols);
            for (uint32_t i = 0; i < strip; ++i) for (uint32_t j = 0; j < 256; ++j)
                assert(dst.p[i * 256 + j] == sample(r + d + i, c + j));
        }
    }
}

void checkPackedDrain(uint32_t matrix)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    GradientTiles tiles{};
    tiles.home = 8; tiles.slots = 16; tiles.world = 32;
    tiles.hidden = 3584; tiles.ffn = 1792;
    tiles.tileCount[0] = 392; tiles.tileCount[1] = 196;
    tiles.singleRemoteBf16 = tiles.packedPartials = tiles.prefetchRemote = true;
    const uint32_t cols = matrix ? tiles.ffn : tiles.hidden, nc = cols / 256;
    const uint32_t end = tiles.tileCount[matrix];
    const uint32_t words = 16 * 588 * kEpochLineWords;
    std::vector<uint64_t> localFlags(words, epochValue), remote(words + 3584 * cols / 4, epochValue);
    tiles.regions[0] = reinterpret_cast<GM_ADDR>(localFlags.data());
    tiles.regions[1] = reinterpret_cast<GM_ADDR>(remote.data());
    tiles.partialOffset[matrix] = words * sizeof(uint64_t);
    auto* src = reinterpret_cast<uint16_t*>(tiles.Partial(1, 8, matrix));
    std::vector<uint16_t> out(3584 * cols);
    const auto offset = [=](uint32_t row, uint32_t col) {
        return ((row / 256 * nc + col / 256) * 256 + row % 256) * 256 + col % 256;
    };
    for (uint32_t i = 0; i < out.size(); ++i)
        src[i] = i % 17 ? roundBf16((float(i % 313) - 156.0f) / 31.0f) : 0x8000;
    const auto initial = [](uint32_t i) {
        return uint16_t(i % 29 ? roundBf16((float(i % 241) - 120.0f) / 17.0f) : 0x8000U);
    };
    enum Mode { Full, Holes, LateRemote, LateLocal, Handoff, MidRun, Helper, Legacy, Early, NoFold, MidNoFold };
    deferLoad = true;
    for (auto mode : {Full, Holes, LateRemote, LateLocal, Handoff, MidRun, Helper, Legacy, Early, NoFold, MidNoFold}) {
        for (bool local : {false, true}) for (uint32_t w = 0; w < (mode == Full ? 32U : 1U); ++w) {
            if (mode == LateLocal && !local) continue;
            const uint32_t first = OwnerQueueStart(w, matrix ? 0U : 196U);
            const uint32_t completed = mode == Holes ? 0x12U : 0U;
            GradientTiles::OwnerDrain d{};
            d.count = d.pending = 1; d.epoch = epochValue;
            d.assisting = mode == Helper;
            d.table.ids.Set(0, 16 + 8); d.table.offsets[1] = 1;
            auto& q = d.queues[0];
            q = {0, matrix, cols, first, end, completed, local, reinterpret_cast<GM_ADDR>(out.data())};
            tiles.ownerPrefetch = mode != Legacy;
            if (mode == LateRemote || mode == LateLocal) {
                const uint32_t delayed = first + (mode == LateLocal ? 64U : 0U);
                delayedFlag = (mode == LateLocal ? tiles.Flags(0, 0, matrix) : tiles.Flags(1, 8, matrix))
                              + delayed * kEpochLineWords;
                *delayedFlag = epochValue - 1U;
                blockedSrc = src + offset(delayed / nc * 128, delayed % nc * 256);
            }
            const auto verify = [&](bool check) {
                uint32_t liveTiles = 0;
                for (uint32_t t = first, bit = 1U; t < end; t += 32, bit <<= 1U) {
                    const bool skip = (completed & bit) || (mode == Early && t != first);
                    if (!skip) ++liveTiles;
                    for (uint32_t y = 0; y < 128; ++y) for (uint32_t x = 0; x < 256; ++x) {
                        const uint32_t r = t / nc * 128 + y, c = t % nc * 256 + x;
                        const uint32_t i = r * cols + c;
                        if (!check) out[i] = initial(i);
                        else {
                            const float base = local ? expand(initial(i)) : 0.0f;
                            const auto expected = skip ? initial(i) : roundBf16(base + expand(src[offset(r, c)]));
                            assert(out[i] == expected);
                        }
                    }
                }
                return liveTiles;
            };
            const auto expected = verify(false);
            timedTiles = packedLoads = overlaps = 0;
            events.clear(); stores.clear(); loads.clear();
            const bool midRun = mode == MidRun || mode == MidNoFold;
            const bool dualFold = mode != NoFold && mode != MidNoFold;
            const bool ask = midRun || mode == Handoff || mode == NoFold;
            int32_t request = !midRun, reply = 0, split = 0;
            if (midRun) arriving = &request;
            GradientTiles::AdaptiveHandoff handoff{&request, &reply, &split, 1U, true, true, dualFold};
            const bool early = mode == Early;
            const bool used = tiles.DrainReady(d, 32, !early, nullptr, ask ? &handoff : nullptr,
                                               early ? 1U : 0U);
            assert(used == early && d.pending == uint32_t(early));
            assert(!arriving);
            if (midRun && matrix) {
                assert(reply == OwnerComplete && d.takeFold == dualFold);  // dW2 fits in the first run.
            } else if (ask && dualFold && (matrix || midRun)) {
                // The original owner retains all short dW2 / remaining dW1 tiles;
                // its partner performs only the fallback fold.
                assert(reply == OwnerBusy && !d.takeFold && split == 0 && q.limit == end);
            } else if (ask) {
                assert(reply == AssistSum && uint32_t(split) == q.limit && q.limit < end);
                if (midRun) assert(uint32_t(split) >= first + 8 * 32);
                q.head = q.limit; q.limit = end;
                d.assisting = true; d.pending = 1;
                tiles.DrainReady(d, 32, true, nullptr);
                assert(!d.pending);
            }
            verify(true);
            assert(!pendingDst && !blockedSrc && !delayedFlag);
            assert(timedTiles == expected && stores.size() == expected && packedLoads == expected);
            for (auto& pair : live) assert(!pair[0] && !pair[1]);
            const uint32_t retires = std::count(events.begin(), events.end(), HardEvent::MTE3_S);
            assert(retires + overlaps == expected);
            if (mode == Full) assert(retires == (expected + 7U) / 8U);
            if (mode == Helper || mode == Legacy || mode == Early) assert(!overlaps);
            else assert(overlaps > 0);
        }
    }
    deferLoad = false;
}

void checkOwnerGet(uint32_t matrix)
{
    using namespace MegaMoeBalance;
    GradientTiles tiles{};
    tiles.home = 8; tiles.slots = 16; tiles.world = 32;
    tiles.sharedHomes.Set(0);
    tiles.hidden = tiles.ffn = 1792;
    tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
    const uint32_t cols = tiles.hidden, rows = matrix ? tiles.hidden : 2 * tiles.ffn;
    std::vector<float> scratch(8 * tileBytes / sizeof(float)), packed(rows * cols), output(rows * cols);
    symmetricBase = tiles.regions[0] = reinterpret_cast<GM_ADDR>(output.data());
    peerBases[1] = tiles.regions[1] = reinterpret_cast<GM_ADDR>(packed.data());
    auto* buf = reinterpret_cast<GM_ADDR>(scratch.data());
    tiles.BindUdma(buf, 1, 32, 8);  // No spare QP for worker 1.
    assert(!tiles.udmaScratch);
    tiles.BindUdma(buf, 0, 32, 8);
    assert(tiles.udmaScratch == buf);
    GradientTiles::Contributors table{};
    table.ids.Set(0, 16 + 8);
    table.offsets[1] = 1;
    for (uint32_t i = 0; i < packed.size(); ++i) packed[i] = float(i % 997);
    for (bool local : {true, false}) {
        std::fill(output.begin(), output.end(), 0.5f);
        auto expected = output;
        // A strided run spans both 128-row halves and reuses the first bank.
        GradientTiles::OwnerQueue q{0, matrix, cols, 3, 96, 0, local, symmetricBase};
        tiles.SumUdmaRun(table, q, q.head, 32, 3, nullptr);
        for (uint32_t i = 0; i < output.size(); ++i) {
            const uint32_t r = i / cols, c = i % cols;
            if (GradientTileIndex(r, c, cols) % 32 != q.head || GradientTileIndex(r, c, cols) >= q.limit) continue;
            const auto offset = ((r / 256 * (cols / 256) + c / 256) * 256 + r % 256) * 256 + c % 256;
            expected[i] = (local ? 0.5f : 0.f) + packed[offset];
        }
        assert(!queuedDst[1] && output == expected);
    }
}

void checkSparseOwnerGet()
{
    using MegaMoeBalance::GradientTiles;
    constexpr uint32_t workers = 32, lanes = 24, nodeRanks = 8;
    const auto saved = qps.qp_num;
    qps.qp_num = workers + lanes;
    std::vector<uint8_t> scratch(lanes * 8 * tileBytes);
    for (uint32_t world : {8U, 16U, 32U, 64U, 128U}) {
        for (uint32_t rank = 0; rank < world; ++rank) {
            GradientTiles tiles{};
            tiles.rank = rank;
            tiles.world = world;
            tiles.ownerNodeRanks = nodeRanks;
            tiles.sharedHomes.Set(0);
            tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
            for (uint32_t peer = 0; peer < world; ++peer) {
                uint64_t selected = 0;
                uint32_t count = 0;
                for (uint32_t lane = 0; lane < lanes; ++lane) {
                    tiles.BindUdma(scratch.data(), lane, workers, lanes, 4);
                    assert(tiles.udmaQp == workers + lane);
                    if (tiles.CanPullOwner(peer)) {
                        selected |= 1ULL << tiles.udmaQp;
                        ++count;
                    }
                    tiles.BindUdma(scratch.data(), lane, workers, lanes);
                    const bool local = world > nodeRanks && peer / nodeRanks == rank / nodeRanks;
                    assert(tiles.CanPullOwner(peer) == (peer != rank && (!local || lane < 8)));
                }
                assert(count == (peer == rank ? 0U : MegaMoeUdmaPlan::SparseWeightLanes(4U)));
                assert(selected == MegaMoeUdmaPlan::WeightPeerMask(rank, peer, world, nodeRanks,
                                                                    workers, qps.qp_num, 4));
            }
        }
    }
    qps.qp_num = saved;
}

// Dense mode, two or three sources on different nodes. Only the first eight workers may pull
// the local peer. Both the two-GET and mixed MTE/GET cases must sum in
// contributor order and leave the next half of the output untouched.
void checkEarlyOwnerGet()
{
    using namespace MegaMoeBalance;
    constexpr size_t words = tileBytes / sizeof(float);
    constexpr size_t prefix = 1024;
    std::vector<float> scratch(9 * 8 * words);
    for (int lane : {0, 8}) for (bool third : {false, true}) {
        worker = lane;
        qps.qp_num = 41;
        GradientTiles tiles{};
        tiles.home = 8; tiles.slots = 16; tiles.world = 16; tiles.ownerNodeRanks = 8;
        tiles.sharedHomes.Set(0);
        tiles.hidden = tiles.ffn = 256;
        tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
        tiles.tileCount[1] = 2;
        tiles.partialOffset[1] = prefix * sizeof(float);
        std::vector<float> base(prefix + 2 * words), nearPeer(base.size(), -16777216.f);
        std::vector<float> farPeer(base.size(), 1.f), output(2 * words, 16777216.f);
        std::vector<float> lastPeer(base.size(), 2.f);
        peerBases[10] = tiles.regions[10] = reinterpret_cast<GM_ADDR>(lastPeer.data());
        symmetricBase = tiles.regions[0] = reinterpret_cast<GM_ADDR>(base.data());
        peerBases[1] = tiles.regions[1] = reinterpret_cast<GM_ADDR>(nearPeer.data());
        peerBases[9] = tiles.regions[9] = reinterpret_cast<GM_ADDR>(farPeer.data());
        tiles.BindUdma(reinterpret_cast<GM_ADDR>(scratch.data()), lane, 32, 24);
        GradientTiles::OwnerDrain d{};
        d.count = d.pending = 1;
        d.epoch = AscendC::epochValue;
        d.table.offsets[1] = third ? 3 : 2;
        if (third) {
            d.table.ids.Set(2, 10 * 16 + 8);
            tiles.Flags(10, 8, 1)[0] = d.epoch;
        }
        d.table.ids.Set(0, 1 * 16 + 8);
        d.table.ids.Set(1, 9 * 16 + 8);
        d.queues[0] = {0, 1, 256, 0, 1, 0, true, reinterpret_cast<GM_ADDR>(output.data())};
        tiles.Flags(0, 0, 1)[0] = tiles.Flags(1, 8, 1)[0] = d.epoch;
        assert(!tiles.DrainReady<true>(d, 32, false, nullptr, nullptr, 1));
        assert(!d.issuedMask && !queuedDst[1] && !queuedDst[9]);
        tiles.Flags(9, 8, 1)[0] = d.epoch;
        assert(tiles.DrainReady<true>(d, 32, false, nullptr, nullptr, 1));
        assert(d.issuedMask == ((lane ? 2U : 3U) | (third ? 4U : 0U)) && d.pending == 1);
        assert((queuedDst[1] != nullptr) == (lane == 0) && queuedDst[9] && (queuedDst[10] != nullptr) == third);
        for (float v : output) assert(v == 16777216.f);
        tiles.DrainReady(d, 32, true, nullptr);
        assert(!d.pending && !d.issuedMask && !queuedDst[1] && !queuedDst[9] && !queuedDst[10]);
        for (size_t i = 0; i < output.size(); ++i) assert(output[i] == (i < words ? (third ? 3.f : 1.f) : 16777216.f));
    }
    qps.qp_num = 33;
    worker = 0;
}

#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
// Drive the actual queue and tile code with every home replicated. Alternate
// local activity and withhold the final FIX to exercise a hole in the last word.
template<class T>
void checkWideOwners(uint32_t world)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    constexpr bool fp32 = std::is_same_v<T, float>;
    const auto store = [](float x) -> T {
        if constexpr (std::is_same_v<T, float>) return x;
        return roundBf16(x);
    };
    const auto partial = [](uint32_t e) { return float(e + 1) + (std::is_same_v<T, float> ? 1.f / 512.f : 0.f); };
    const uint32_t home = 256 / world, slots = 2 * home, n = 256, plane = n * n;
    const WindowLayout layout(world, n, n, home, home);
    assert(!layout.listStride && FitsBalanceSlots(world, home, home));
    std::vector<uint64_t> ctrl(layout.controlBytes / 8), remote(layout.totalBytes / 8);
    GM_ADDR windows[] = {reinterpret_cast<GM_ADDR>(ctrl.data()), reinterpret_cast<GM_ADDR>(remote.data()),
                         reinterpret_cast<GM_ADDR>(ctrl.data()), reinterpret_cast<GM_ADDR>(ctrl.data())};
    std::vector<int32_t> map(world * slots, -1);
    for (uint32_t e = 0; e < home; ++e) map[slots + home + e] = e;
    GradientTiles tiles{};
    tiles.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows, 0, world, slots,
               n, n, true, fp32, false);
    tiles.singleRemoteBf16 = !fp32;
    ctrl[layout.epochOffset / 8] = epochValue;
    for (uint32_t e = 0; e < home; ++e) {
        assert(tiles.SharedHome(e));
        tiles.Active(0)[e] = e % 2;
        tiles.Active(1)[home + e] = 1;
        for (uint32_t m = 0; m < 2; ++m) {
            for (uint32_t i = 0; i < tiles.tileCount[m]; ++i) {
                tiles.Flags(0, e, m)[i * kEpochLineWords] = epochValue;
                tiles.Flags(1, home + e, m)[i * kEpochLineWords] = epochValue;
            }
            auto* src = reinterpret_cast<T*>(tiles.Partial(1, home + e, m));
            std::fill_n(src, plane * (2 - m), store(partial(e)));
        }
    }
    std::vector<T> w1(home * 2 * plane, store(-2)), w2(home * plane, store(-2));
    auto* dw1 = reinterpret_cast<GM_ADDR>(w1.data());
    auto* dw2 = reinterpret_cast<GM_ADDR>(w2.data());
    auto* last = tiles.Flags(1, slots - 1, 0);
    *last = 0;
    for (uint32_t worker = 0; worker < 32; ++worker) {
        GradientTiles::OwnerDrain drain{};
        tiles.StartDrain(drain, worker, 32, dw1, dw2, true);
        assert(drain.table.offsets[home] == home);
        for (uint32_t first = 0; first < home; first += kMaxHomeExperts) {
            if (first) tiles.QueueHomes(drain, worker, 32, dw1, dw2, true, GradientTiles::DrainPart::All, first);
            assert(drain.count <= 2 * kMaxHomeExperts);
            if (!worker && first + kMaxHomeExperts == home) {
                tiles.DrainReady(drain, 32, false, nullptr);
                assert(drain.pending == 1);
                *last = epochValue;
            }
            tiles.DrainReady(drain, 32, true, nullptr);
            assert(!drain.pending);
        }
    }
    for (uint32_t e = 0; e < home; ++e) {
        const auto expected = store(partial(e) - (e % 2 ? 2 : 0));
        for (uint32_t i = 0; i < 2 * plane; ++i) assert(w1[e * 2 * plane + i] == expected);
        for (uint32_t i = 0; i < plane; ++i) assert(w2[e * plane + i] == expected);
    }
}
#endif

int main()
{
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    for (auto world : {2U, 4U}) {
        checkWideOwners<uint16_t>(world);
        checkWideOwners<float>(world);
    }
#endif
    using namespace MegaMoeBalance;
    using namespace AscendC;
    checkHomeSnapshot(false);
    checkHomeSnapshot(true);
    checkSnapshot(4, 6, 3);
    checkSnapshot(8, 32, 32);
    checkSnapshot(16, 16, 16);
    checkSnapshot(32, 7, 9);
    checkSnapshot(32, 8, 8);
    checkSnapshot(32, 32, 32);
    checkSnapshot(64, 6, 6);
    checkSnapshot(64, 7, 17); // 24 padded lanes, 10 peers per batch, short final batch.
    checkSnapshot(128, 3, 3);
    checkSnapshot(128, 1, 15);
    checkSnapshot(128, 8, 9, false);
    checkSnapshot(32, 8, 0, false);
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    checkSnapshot(4, 64, 64, false);
    checkSnapshot(2, 128, 128, false);
#endif
    checkSettings();
    checkFp32OutputLayout(false);
    checkFp32OutputLayout(true);
    checkOwnerGet(0);
    checkOwnerGet(1);
    checkSparseOwnerGet();
    checkEarlyOwnerGet();
    {
        // Verify BindAssistUdma (core-local token QP + disjoint scratch),
        // OwnerAssistCut(..., donateAllUnstarted=true), and SumUdmaMultiRun
        // with 3 contributors in exact contributor order.
        assert(OwnerAssistCut(0, 128, 0, 32, false) == 64);
        assert(OwnerAssistCut(0, 128, 0, 32, true) == 32);
        assert(OwnerAssistCut(0, 128, 0x5U, 32, true) == 96);
        constexpr uint32_t words = tileBytes / sizeof(float);
        constexpr uint32_t lanes = 56;
        std::vector<float> scratch(lanes * 8 * words);
        GradientTiles tiles{};
        tiles.home = 8; tiles.slots = 16; tiles.world = 32; tiles.ownerNodeRanks = 0;
        tiles.sharedHomes.Set(0);
        tiles.hidden = tiles.ffn = 256;
        tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
        tiles.tileCount[1] = 2;
        qps.qp_num = 56;
        expectedQp = 11;
        tiles.BindAssistUdma(reinterpret_cast<GM_ADDR>(scratch.data()), 7, 32, 24, 11, 0);
        assert(tiles.udmaQp == 11 &&
               tiles.udmaScratch == reinterpret_cast<GM_ADDR>(scratch.data()) + uint64_t(24 + 7) * 8 * tileBytes);
        std::vector<float> p1(2 * words, 16777216.f), p2(2 * words, -16777216.f), p3(2 * words, 1.f);
        std::vector<float> output(2 * words, 2.f);
        symmetricBase = tiles.regions[0] = reinterpret_cast<GM_ADDR>(output.data());
        peerBases[1] = tiles.regions[1] = reinterpret_cast<GM_ADDR>(p1.data());
        peerBases[2] = tiles.regions[2] = reinterpret_cast<GM_ADDR>(p2.data());
        peerBases[3] = tiles.regions[3] = reinterpret_cast<GM_ADDR>(p3.data());
        GradientTiles::Contributors table{};
        table.ids.Set(0, 1 * 16 + 8);
        table.ids.Set(1, 2 * 16 + 8);
        table.ids.Set(2, 3 * 16 + 8);
        table.offsets[1] = 3;
        GradientTiles::OwnerQueue q{0, 1, 256, 0, 2, 0, true, symmetricBase};
        tiles.SumUdmaMultiRun(table, q, 0, 1, 2, 0x7U, nullptr);
        assert(!queuedDst[1] && !queuedDst[2] && !queuedDst[3]);
        // Exact order: ((2.0 + 16777216.0) + (-16777216.0)) + 1.0 = 3.0 (vs 1.0 if reordered)
        for (float v : output) assert(v == 3.0f);
        expectedQp = -1;
        qps.qp_num = 33;
        // Verify 56-way weighted owner bijection over [0, T) for diverse tile counts.
        for (uint64_t T : {0ULL, 1ULL, 7ULL, 55ULL, 56ULL, 57ULL, 192ULL, 384ULL, 588ULL, 672ULL, 1344ULL}) {
            std::vector<uint32_t> seen(T, 0);
            uint64_t total = 0;
            for (uint32_t w = 0; w < 32U; ++w) {
                const uint64_t cnt = WeightedOwnerCount(w, T, 32U, 24U);
                total += cnt;
                for (uint64_t p = 0; p < cnt; ++p) {
                    const uint64_t t = WeightedOwnerTile(w, p, 32U, 24U);
                    assert(t < T);
                    ++seen[t];
                }
            }
            assert(total == T);
            for (uint32_t s : seen) assert(s == 1U);
        }
    }
    checkPackedReads(3584, 3584);
    checkPackedReads(3584, 1792);
    checkPackedDrain(0);
    checkPackedDrain(1);
    for (uint32_t matrix : {0U, 1U}) {
        const uint32_t cols = matrix ? 1792U : 3584U;
        const uint32_t row = 128, col = cols - 256, size = (row + 129)*cols;
        std::vector<uint16_t> src(size), second(size), local(size);
        for (uint32_t i = 0; i < size; ++i) {
            src[i] = i%17 ? roundBf16((float(i%251)-125.0f)/19.0f) : 0x8000;
            second[i] = roundBf16((float(i%239)-119.0f)/127.0f);
            local[i] = roundBf16((float(i%347)-173.0f)/31.0f);
        }
        GradientTiles tiles{};
        tiles.slots = 16; tiles.home = 8;
        std::vector<uint16_t> packedSrc(size), packedSecond(size);
        for (uint32_t r = 0; r < 256; ++r) for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t off = ((c / 256) * 256 + r) * 256 + c % 256;
            packedSrc[off] = src[r * cols + c];
            packedSecond[off] = second[r * cols + c];
        }
        GradientTiles::Contributors contributors{};
        contributors.ids.Set(2, 6*16+8);
        contributors.ids.Set(3, 22*16+8);
        contributors.offsets[5] = 2;
        for (bool localActive : {false, true}) for (uint32_t copies = 0; copies <= 2; ++copies) {
            contributors.offsets[6] = 2 + copies;
            auto expected = local;
            for (uint32_t r = row; r < row+128; ++r) for (uint32_t c = col; c < col+256; ++c) {
                const auto i = r*cols+c;
                float v = localActive ? expand(local[i]) : 0.0f;
                if (copies) v += expand(src[i]);
                if (copies > 1) v += expand(second[i]);
                expected[i] = roundBf16(v);
            }
            for (uint32_t mode : {0U, 1U, 2U})
            for (bool packed : {false, true}) for (bool prefetch : {false, true}) for (bool enabled : {false, true}) {
                std::memset(ub, 0xa5, sizeof(ub));
                loads.clear(); stores.clear(); events.clear();
                packedLoads = 0;
                tiles.packedPartials = packed;
                tiles.regions[6] = reinterpret_cast<GM_ADDR>(packed ? packedSrc.data() : src.data());
                tiles.regions[22] = reinterpret_cast<GM_ADDR>(packed ? packedSecond.data() : second.data());
                // Uncached, cached with the old strip code, cached with register SUM.
                tiles.indexedGuests = mode ? copies : UINT32_MAX;
                tiles.bf16RegisterSum = mode == 2U;
                Reg::registerAdds = 0;
                tiles.singleRemoteBf16 = enabled;
                tiles.prefetchRemote = prefetch;
                auto output = local;
                tiles.SumTile(contributors, 5, localActive, matrix,
                              reinterpret_cast<GM_ADDR>(output.data()), row, col, cols);
                assert(output == expected);
                for (auto& pair : live) assert(!pair[0] && !pair[1]);
                const bool whole = enabled && prefetch && (copies == 1 || (mode == 2 && copies == 2));
                assert(Reg::registerAdds == (mode == 2 && whole ? copies * 512U : 0U));
                const uint32_t rows = whole ? 128 : prefetch ? 64 : 32;
                assert(stores == std::vector<uint32_t>(128/rows, rows));
                assert(loads == std::vector<uint32_t>((copies+localActive)*128/rows, rows));
                assert(packedLoads == (packed ? copies * 128 / rows : 0U));
                if (whole) {
                    using E = HardEvent;
                    const std::vector<E> order{E::V_MTE2, E::MTE2_V, E::V_MTE3,
                                               E::MTE3_V, E::MTE3_MTE2, E::MTE3_S};
                    assert(events == order);
                }
            }
        }
    }
}
