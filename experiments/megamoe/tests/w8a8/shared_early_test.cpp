// Copyright (c) 2026, Lu Lu

// Run the actual packed-reduction and final-handshake branch on the host.
// Model per-worker GM windows, typed hard-event credits and BF16 conversions.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#include "shared_early_ub.hpp"
#include "kernels/mega_moe/common/mega_moe_flexbal_training.hpp"

#define __gm__
#define __ubuf__
#define __aicore__
#define __simd_vf__
using bfloat16_t = uint16_t;
constexpr uint32_t g_coreType = 1, AIC = 0, EVENT_ID0 = 0, EVENT_ID1 = 1, PIPE_ALL = 0;
constexpr uint32_t INT_CACHELINE = 16, Groups = 64;
constexpr uint32_t Capacity = TEST_UB_SIZE < 224U * 1024U ? TEST_UB_SIZE : 224U * 1024U;
constexpr uint32_t CeilDiv(uint32_t n, uint32_t d) { return (n + d - 1) / d; }
static uint32_t H, K, width, rows, columns, prefixLimit;
namespace Catlass::Arch { struct Ascend950 { static constexpr uint32_t UB_SIZE = TEST_UB_SIZE; }; }
namespace AscendC { enum class CacheMode { CACHE_MODE_DISABLE }; }
namespace MegaMoeSharedBF16 { constexpr int toBF = 1, toFloat = 2; }

static bfloat16_t bf(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
static float fp(bfloat16_t b)
{
    uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
namespace Reg {
static const bfloat16_t* lastLoad;
static uint32_t pairedLoads;
enum class LoadDist { DIST_UNPACK_B16 };
enum class StoreDist { DIST_PACK_B32 };
enum class MaskPattern { ALL };
template<class T> using RegTensor = std::array<T, 64>;
template<class, MaskPattern> constexpr int CreateMask() { return 64; }
template<class T, LoadDist>
void DataCopy(RegTensor<T>& dst, const T* src)
{
    if (lastLoad && src == lastLoad + 64) ++pairedLoads;
    lastLoad = src;
    std::copy_n(src, 64, dst.data());
}
template<class T, StoreDist>
void DataCopy(T* dst, const RegTensor<T>& src, int n)
{
    lastLoad = nullptr;
    std::copy_n(src.data(), n, dst);
}
template<class T, class U, int Mode>
void Cast(RegTensor<T>& dst, const RegTensor<U>& src, int n)
{
    for (int i = 0; i < n; ++i) {
        if constexpr (Mode == MegaMoeSharedBF16::toBF) dst[i] = bf(src[i]);
        else dst[i] = fp(src[i]);
    }
}
void Add(RegTensor<float>& out, const RegTensor<float>& a, const RegTensor<float>& b, int n)
{
    for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
}
}  // namespace Reg

enum class TPosition { VECIN, VECOUT };
enum class HardEvent { V_MTE2, MTE2_V, MTE3_V, V_MTE3, MTE3_S };
enum class MemDsbT { ALL };
static bool credits[5][2];
// Counts are in columns per route. GM tensors store just this worker's slice.
static uint32_t reads, sharedReads, stores, barriers, first, highWater;
static int32_t counters[Groups * INT_CACHELINE];
struct GroupState {
    uint32_t offset, prefix;
    bool probe, probed, waited;
};
static GroupState groups[Groups];
static bool explicitRange;
static uint32_t groupAt(uint32_t offset) { return (first + offset / H) / 256U; }
static bool writePending;
template<HardEvent Kind> void SetFlag(unsigned int slot)
{
    assert(slot < 2 && !credits[int(Kind)][slot]);
    credits[int(Kind)][slot] = true;
}
template<HardEvent Kind> void WaitFlag(unsigned int slot)
{
    assert(slot < 2 && credits[int(Kind)][slot]);
    credits[int(Kind)][slot] = false;
    if constexpr (Kind == HardEvent::MTE3_S) {
        assert(writePending);
        writePending = false;
    }
}
template<int> void PipeBarrier() {}
template<MemDsbT> void DataSyncBarrier() { ++barriers; }
int32_t ReadGmByPassDCache(int32_t* flag)
{
    const uint32_t group = groupAt(stores);
    GroupState& state = groups[group];
    assert(flag == counters + group * INT_CACHELINE && state.probe && !state.probed);
    assert(stores == state.offset && !state.waited);
    state.probed = true;
    return *flag;
}
void WaitUntilGmFlagAtLeast(int32_t* flag, int target)
{
    const uint32_t group = groupAt(stores);
    GroupState& state = groups[group];
    assert(flag == counters + group * INT_CACHELINE && target == int(columns));
    if (!state.waited) {
        assert(stores == state.offset && state.probed == state.probe);
        if (!explicitRange) assert(reads == state.offset + state.prefix * H);
        state.waited = true;
    }
    *flag = target;
}
static std::vector<bfloat16_t> route, shared, output, reference;
static std::array<bfloat16_t, TEST_UB_SIZE / 2> ub;
template<class T> struct GlobalTensor {
    T* ptr = nullptr;
    uint64_t offset = 0;
    void SetL2CacheHint(AscendC::CacheMode) {}
    void SetGlobalBuffer(T* p) { ptr = p; }
    GlobalTensor operator[](uint64_t index) const { return {ptr, offset + index}; }
};
template<class T> struct LocalTensor {
    TPosition pos;
    uint32_t addr, count;
    LocalTensor(TPosition p, uint32_t a, uint32_t n) : pos(p), addr(a), count(n)
    {
        assert(!(a % 32U) && a + n * sizeof(T) <= Capacity);
        highWater = std::max(highWater, a + n * uint32_t(sizeof(T)));
    }
    LocalTensor operator[](uint32_t i) const
    {
        assert(i < count);
        return {pos, addr + i * uint32_t(sizeof(T)), count - i};
    }
    T* GetPhyAddr() const { return ub.data() + addr / sizeof(T); }
};
struct DataCopyExtParams { uint32_t count, bytes, stride, dstStride, reserved; };
template<class T> struct DataCopyPadExtParams { bool pad; uint32_t a, b, c; };
static uint32_t chunkLength(uint32_t offset)
{
    return std::min(width, H - offset % H);
}
template<class T> void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n)
{
    assert(!writePending && n <= dst.count && dst.pos == TPosition::VECIN);
    if (src.ptr == route.data()) {
        // Only the early fold can use a flat K-row load.
        const auto& group = groups[groupAt(reads)];
        assert(group.prefix && !group.waited && barriers);
        assert(src.offset == uint64_t(first) * K * H + reads * K && n == K * H);
        assert(reads < rows * H);
        std::copy_n(src.ptr + reads * K, n, dst.GetPhyAddr());
        reads += H;
    } else {
        const uint32_t group = groupAt(sharedReads);
        const auto& state = groups[group];
        assert(src.ptr == shared.data() && state.waited && counters[group * INT_CACHELINE] == int(columns));
        assert(src.offset == uint64_t(first) * H + sharedReads && sharedReads + n <= rows * H);
        assert(n == (sharedReads == state.offset && state.prefix ? state.prefix * H : chunkLength(sharedReads)));
        std::copy_n(src.ptr + sharedReads, n, dst.GetPhyAddr());
        sharedReads += n;
    }
}
template<class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams p,
                                   DataCopyPadExtParams<T> pad)
{
    assert(!writePending && src.ptr == route.data() && dst.pos == TPosition::VECIN);
    const uint32_t n = chunkLength(reads);
    assert(p.count == K && p.bytes == n * 2 && p.stride == (H - n) * 2 && !p.dstStride && !pad.pad);
    assert(K * n <= dst.count && reads + n <= rows * H);
    const uint32_t at = reads / H * K * H + reads % H;
    assert(src.offset == uint64_t(first) * K * H + at);
    for (uint32_t k = 0; k < K; ++k)
        std::copy_n(src.ptr + at + k * H, n, dst.GetPhyAddr() + k * n);
    reads += n;
}
template<class T> void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n)
{
    const auto& state = groups[groupAt(stores)];
    assert(dst.ptr == output.data() && dst.offset == uint64_t(first) * H + stores);
    assert(state.waited && n <= src.count && src.pos == TPosition::VECOUT && !writePending);
    if (stores == state.offset && state.prefix) {
        assert(n == state.prefix * H);
        writePending = true;
    } else assert(n == chunkLength(stores));
    assert(stores + n <= rows * H && stores + n <= sharedReads);
    std::copy_n(src.GetPhyAddr(), n, dst.ptr + stores);
    stores += n;
}
struct Job { uint32_t jobIndex, totalJobs; };
struct TokenUnpermuteConfig { Job job; uint32_t sharedDownRows; int32_t* sharedDownReady; bfloat16_t* sharedOutput; };
struct MoeStageCommonConfig { uint32_t tokenNum, topK, tokenHiddenDim, worldSize, gmm1OutputDim; };
struct Params { struct { bfloat16_t* combineSendPtr; } peermemInfo; bfloat16_t* y2GmAddr; };
struct Range { uint32_t start, count; };
Range TilingByJobContext(uint32_t n, uint32_t worker, uint32_t workers, uint32_t align)
{
    assert(align == 1 && worker < workers);
    const uint32_t length = CeilDiv(n, workers), start = worker * length;
    return start >= n ? Range{} : Range{start, std::min(length, n - start)};
}
#include "shared_early_device.hpp"

static void inputs()
{
    route.resize(rows * K * H);
    shared.resize(rows * H);
    reference.resize(rows * H);
    output.assign(rows * H, 0x7fc1);
    uint32_t seed = 427;
    auto input = [&]() {
        seed = seed * 1664525U + 1013904223U;
        return bfloat16_t(((seed >> 16) & 0x807fU) | ((115 + seed % 24) << 7));
    };
    for (auto& v : route) v = input();
    for (auto& v : shared) v = input();
    // Exercise both halves and the last pair. Seeding with +0 loses -0,
    // while summing routes 0 and 2 before route 1 changes cancellation.
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c : {0U, 64U, H - 128U, H - 64U}) {
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t at = (r * K + k) * H + c;
                route[at] = bf(-0.f);
                route[at + 1] = bf(k == 0 ? 0x1p26f : k == 1 ? 1.f : k == 2 ? -0x1p26f : 0.f);
            }
            shared[r * H + c] = bf(-0.f);
            shared[r * H + c + 1] = bf(0.f);
        }
    }
    unsigned rounded = 0;
    for (uint32_t i = 0; i < rows * H; ++i) {
        uint32_t at = i / H * K * H + i % H;
        float sum = fp(route[at]);
        for (uint32_t k = 1; k < K; ++k) sum += fp(route[at + k * H]);
        reference[i] = bf(fp(bf(sum)) + fp(shared[i]));
        rounded += reference[i] != bf(sum + fp(shared[i]));
    }
    assert(!rows || rounded);
}

static void trial(uint32_t tokens, uint32_t worker, uint32_t workers, int32_t missing, bool enable,
                  uint32_t begin = 0, uint32_t count = 0, uint32_t world = 32U)
{
    explicitRange = count != 0;
    const auto range = explicitRange ? Range{begin, count} : TilingByJobContext(tokens, worker, workers, 1U);
    first = range.start;
    rows = range.count;
    assert(first + rows <= tokens && tokens <= Groups * 256U);
    inputs();
    std::fill(ub.begin(), ub.end(), 0x7fc1);
    std::fill_n(counters, Groups * INT_CACHELINE, -1);
    reads = sharedReads = stores = barriers = highWater = 0;
    Reg::pairedLoads = 0;
    uint32_t expectedBarriers = 0, suffix = rows;
    for (uint32_t t = first; t < first + rows;) {
        const uint32_t g = t / 256U;
        const uint32_t end = std::min((g + 1U) * 256U, first + rows);
        const bool probe = enable && !explicitRange && prefixLimit && end - t >= prefixLimit && columns >= 4;
        const uint32_t prefix = probe && missing >= 4 ? prefixLimit : 0U;
        suffix -= prefix;
        groups[g] = {(t - first) * H, prefix, probe, false, false};
        counters[g * INT_CACHELINE] = std::max(0, int(columns) - missing);
        expectedBarriers += 1 + (prefix != 0);
        t = end;
    }
    TokenUnpermuteConfig config{{worker, workers}, 256, counters, shared.data()};
    MoeStageCommonConfig common{tokens, K, H, world, H == 3584 ? 3584U : 5120U};
    Params params{{route.data()}, output.data()};
    if (explicitRange)
        MegaMoeImpl::UnpermuteW8A8Packed(config, common, params, begin, count);
    else
        MegaMoeImpl::UnpermuteFinalPacked(config, common, params, worker, enable);
    assert(reads == rows * H && sharedReads == reads && stores == reads && output == reference && !writePending);
    uint32_t pairedPairsPerRow = 0;
    for (uint32_t col = 0; col < H; col += width) {
        const uint32_t w = std::min(width, H - col);
        if (w % 128U == 0U) pairedPairsPerRow += w / 128U;
    }
    const uint32_t earlyPairsPerRow = H % 128U == 0U ? H / 128U : 0U;
    assert(Reg::pairedLoads == (rows - suffix) * earlyPairsPerRow * K + suffix * pairedPairsPerRow * (K + 1U));
    assert(explicitRange || barriers == expectedBarriers);
    assert(highWater <= Capacity);
    for (auto& event : credits) for (bool bit : event) assert(!bit);
}

static void shape(uint32_t hidden, uint32_t topK)
{
    H = hidden;
    K = topK;
    columns = CeilDiv(H, 256U);
    const uint32_t maxWidth = Capacity / (4U * (K + 2)) / 256U * 256U;
    const uint32_t chunks = CeilDiv(H, maxWidth);
    width = CeilDiv(H, chunks * 256U) * 256U;
    const uint32_t available = Capacity / (2 * H);
    prefixLimit = chunks > 1 ? 0U : std::min({16U, 2 * K, available - 2 * K}) / 4 * 4;
    if (H == 7168 && K == 6) assert(prefixLimit == (Capacity == 229376 ? 4 : 0));
    if (H == 3584 && K == 8) assert(prefixLimit == (Capacity == 229376 ? 16 : 8));
    trial(4096, 63, 64, 4, true);
    trial(4096, 17, 64, 3, true);
    trial(4096, 0, 64, 4, false);
    trial(545, 2, 6, 4, true);    // [182,273), crossing token 256
    trial(259, 8, 9, 4, true);    // [232,259), last group has only three rows
    trial(9, 7, 64, 4, true);
    trial(9, 63, 64, 4, true);    // empty worker
    if (prefixLimit) trial(prefixLimit, 0, 1, 4, true); // no ordinary suffix
    trial(516, 1, 64, 4, false, 512, 4);
    trial(260, 2, 64, 4, false, 254, 6);
}

int main()
{
    shape(7168, 6);
    shape(6144, 8);
    shape(3584, 6);
    shape(7168, 8);
    shape(7424, 8);  // uneven last segment
    shape(4096, 7);
    shape(768, 8);   // fewer than four Shared Down columns
    shape(3584, 8);
    trial(4096, 0, 64, 0, true, 0, 0, 16);
    for (uint32_t worker = 0; worker < 64; ++worker)
        trial(4096, worker, 64, int(worker % 15U), true);
}
