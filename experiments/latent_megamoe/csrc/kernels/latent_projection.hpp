#pragma once

#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/copy_l0c_to_gm.hpp"
#include "tla/tensor.hpp"

#include "common/shared_input_mx.hpp"
#include "latent_schedule.hpp"
#include "catlass/gemm/block/block_mmad_mx_tla.hpp"

namespace Latent {
using namespace AscendC;
using Arch = Catlass::Arch::Ascend950;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using F8 = fp8_e4m3fn_t;
using SF = fp8_e8m0_t;
using LayoutSA = decltype(tla::MakeMxScaleLayout<SF, Row, false>(uint32_t{}, uint32_t{}));
using LayoutSB = decltype(tla::MakeMxScaleLayout<SF, Col, true>(uint32_t{}, uint32_t{}));
using Copy =
    Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, F8, Row, F8, Col, SF, LayoutSA, SF, LayoutSB, bfloat16_t, Row, void>;
using Policy = Catlass::Gemm::MmadMx<Arch, false, 8, 2, false, 3, 3, 2, 2>;

static constexpr Reg::CastTrait kExpand = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                           RoundMode::UNKNOWN};
static constexpr Reg::CastTrait kRound = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_RINT};

// Ascend 950 does not allow dual-destination FIX with FP32 -> BF16.
// Send one NZ-aligned range to each AIV, retiring L0C on the final copy.
__aicore__ inline uint32_t FirstRows(uint32_t rows)
{
    return rows <= 16U ? rows : ((rows / 2U + 15U) / 16U) * 16U;
}

template <bool SingleAiv>
struct TileCopy : Copy {
    template <class Dst>
    struct CopyL0CToDst {
        template <class Src>
        __aicore__ inline void operator()(const Dst& dst, const Src& src, uint8_t unitFlag = 0)
        {
            const uint32_t rows = tla::get<0>(dst.originShape());
            const uint32_t cols = tla::get<1>(dst.originShape());
            const uint32_t first = SingleAiv ? rows : FirstRows(rows);
            using Store =
                Catlass::Gemm::Tile::CopyL0CToUBTla<Arch, Src, Dst, Catlass::Gemm::Tile::CopyL0CToUBMode::NO_SPLIT,
                                                    Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>;
            Store store;
            auto upper =
                tla::MakeTensor(dst.data(), tla::MakeLayout<bfloat16_t, Row>(first, cols), Catlass::Arch::PositionUB{});
            store(upper, src, false, unitFlag);
            if (first != rows) {
                auto lower = tla::MakeTensor(dst.data(), tla::MakeLayout<bfloat16_t, Row>(rows - first, cols),
                                             Catlass::Arch::PositionUB{});
                auto tail = tla::MakeTensor(src.data()[first * Catlass::C0_NUM_PER_FRACTAL], src.layout(),
                                            Catlass::Arch::PositionL0C{});
                store(lower, tail, true, unitFlag);
            }
        }
    };
};

__aicore__ inline void Fence()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}

// Both routed implementations defer a first-read dependency to the MMAD
// adapter. Further tiles in the same group retain their normal fast path.
template <class Submit, class Wait>
__aicore__ inline void IssueRouted(bool pending, Submit submit, Wait wait)
{
    if (pending)
        submit(wait);
    else
        submit(Catlass::EmptyClass{});
}

constexpr uint32_t kMaxStripedWidth = 3584;

__aicore__ inline bool CanStripe(const ProjectionArgs* p, uint32_t topK)
{
#if defined(__DAV_C310__)
    return p && p->mx.experts && p->norm && p->latent && p->latent <= kMaxStripedWidth && p->latent % 128 == 0 &&
           topK > 0 && topK <= 16;
#else
    return false;
#endif
}

// Consume only published BF16 rows. Quantize once per 32 channels; both
// projections read E4M3 operands and independent E8M0 scale matrices.
__aicore__ inline void QuantInput(const ProjectionArgs& p, GM_ADDR rows, uint32_t width)
{
    if (!p.input) return;
    if constexpr (g_coreType == AIV) {
        const auto overflow = GetCtrlSpr<60, 60>();
        SetCtrlSpr<60, 60>(0);
        MegaMoeImpl::QuantSharedRows<0, 4>(rows, (GM_ADDR)p.quant, (GM_ADDR)p.quantScale, p.rows, width);
        PipeBarrier<PIPE_ALL>();
        SetCtrlSpr<60, 60>(overflow);
    }
    Fence();
}

// Keep the BF16 rounding boundary of the unfused Combine. The entire D row is
// resident in UB, including when the gather/reduction itself was chunked.
__aicore__ inline void Normalize(LocalTensor<bfloat16_t> row, LocalTensor<bfloat16_t> gamma, uint32_t width, float eps)
{
    auto a = (__ubuf__ bfloat16_t*)row.GetPhyAddr();
    auto b = (__ubuf__ bfloat16_t*)gamma.GetPhyAddr();
    const uint16_t count = width / 64;
    const float invWidth = 1.0f / width;
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        using namespace AscendC::Reg;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> scale, u, v, sum, reduced, one;
        RegTensor<bfloat16_t> raw;
        Reg::Duplicate(sum, 0.0f);
        for (uint16_t i = 0; i < count; ++i) {
            Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, a + i * 64);
            Reg::Cast<float, bfloat16_t, kExpand>(u, raw, mask);
            Reg::Mul(u, u, u, mask);
            Reg::Add(sum, sum, u, mask);
        }
        Reg::ReduceSum(reduced, sum, mask);
        Reg::Duplicate(scale, reduced, mask);
        Reg::Muls(scale, scale, invWidth, mask);
        Reg::Adds(scale, scale, eps, mask);
        // One ULP in the reciprocal square root can flip the next MXFP8 bin.
        // With r = 1/sqrt(v), recover 1-v*r*r using the residual of v*r,
        // then update r by r*(1-v*r*r)/2 before rounding the row to BF16.
        RegTensor<float> variance, neg, product, residual, correction;
        Reg::Muls(variance, scale, 1.0f, mask);
        Reg::Sqrt(scale, scale, mask);
        Reg::Duplicate(one, 1.0f);
        Reg::Div(scale, one, scale, mask);
        Reg::Muls(neg, scale, -1.0f, mask);
        Reg::Mul(product, variance, scale, mask);
        Reg::Muls(residual, product, 1.0f, mask);
        Reg::Mula(residual, neg, variance, mask);
        Reg::Duplicate(correction, 1.0f);
        Reg::Mula(correction, neg, product, mask);
        Reg::Mula(correction, residual, scale, mask);
        Reg::Muls(correction, correction, 0.5f, mask);
        Reg::Mula(scale, correction, scale, mask);
        for (uint16_t i = 0; i < count; ++i) {
            Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, a + i * 64);
            Reg::Cast<float, bfloat16_t, kExpand>(u, raw, mask);
            Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, b + i * 64);
            Reg::Cast<float, bfloat16_t, kExpand>(v, raw, mask);
            Reg::Mul(u, u, scale, mask);
            Reg::Mul(u, u, v, mask);
            Reg::Cast<bfloat16_t, float, kRound>(raw, u, mask);
            Reg::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(a + i * 64, raw, mask);
        }
    }
}

__aicore__ inline void LoadGamma(LocalTensor<bfloat16_t> gamma, const ProjectionArgs& p)
{
    GlobalTensor<bfloat16_t> norm;
    norm.SetGlobalBuffer((__gm__ bfloat16_t*)p.norm);
    DataCopy(gamma, norm, p.latent);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
}

// The converted FP32 input slot is dead after reduction. Borrow it for Gamma
// without growing the unpermute UB allocation.
__aicore__ inline void NormalizeResult(LocalTensor<bfloat16_t> row, LocalTensor<float> converted,
                                       const ProjectionArgs& p)
{
    auto gamma = converted.ReinterpretCast<bfloat16_t>();
    // Unpermute holds a V_MTE2 credit for each input slot (IDs 0..5).
    // Acquire the credit of the borrowed slot, then return it after the VF.
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    LoadGamma(gamma, p);
    Normalize(row, gamma, p.latent, p.eps);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

struct Dispatch {
    GM_ADDR records;
    GM_ADDR weights;
    uint32_t stride;
    uint32_t scales;
    uint32_t probs;
    uint32_t topK;
};

// Reuse each B tile for 256 rows. Keep N at 128 for the existing MX scale packing.
constexpr uint32_t kTileM = 256;
constexpr uint32_t kTileN = 128;
constexpr uint32_t kHalfRows = kTileM / 2;
constexpr uint32_t kHalfElements = kHalfRows * kTileN;
constexpr uint32_t kTileBytes = kHalfElements * sizeof(bfloat16_t);
constexpr uint32_t kStages = 2;
constexpr uint32_t kAux = kStages * kTileBytes;
static_assert(kAux + kStages * kTileBytes <= Arch::UB_SIZE);

// Each MTE3 source row starts at a 32-byte UB boundary. A 128/64-channel
// tile contributes only four/two E8M0 bytes to each dispatch record.
template <typename Word>
__aicore__ inline void ExpandScaleRows(LocalTensor<uint8_t> src, LocalTensor<uint8_t> dst, uint16_t rows)
{
    auto in = (__ubuf__ Word*)src.GetPhyAddr();
    auto out = (__ubuf__ Word*)dst.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::RegTensor<Word> value;
        uint32_t lanes = 32 / sizeof(Word);
        auto mask = Reg::UpdateMask<Word>(lanes);
        for (uint16_t i = 0; i < rows; ++i) {
            if constexpr (sizeof(Word) == 4) {
                Reg::DataCopy<Word, Reg::LoadDist::DIST_BRC_B32>(value, in + i);
            } else {
                Reg::DataCopy<Word, Reg::LoadDist::DIST_BRC_B16>(value, in + i);
            }
            Reg::DataCopy(out + i * (32 / sizeof(Word)), value, mask);
        }
    }
}

template <bool MxFp4, bool SingleAiv>
__aicore__ inline void QuantTile(LocalTensor<bfloat16_t> tile, const Dispatch& d, uint32_t row, uint32_t col,
                                 uint16_t rows, uint32_t cols, uint32_t slot)
{
    // With AIV1 reserved for routing, AIV0 holds two full FIX tiles.
    // 2 * (64 KiB BF16 + 58 KiB quantization scratch) = 244 KiB.
    constexpr uint32_t maxRows = SingleAiv ? kTileM : kHalfRows;
    constexpr uint32_t elementsPerSlot = maxRows * kTileN;
    constexpr uint32_t scaleCount = elementsPerSlot / 32;
    constexpr uint32_t scaleBytes = 2 * scaleCount;
    constexpr uint32_t workElements = 2 * scaleCount;
    constexpr uint32_t rowBytes = maxRows * 32;
    constexpr uint32_t workOffset = elementsPerSlot + scaleBytes;
    constexpr uint32_t paddedOffset = workOffset + 2 * workElements * sizeof(uint16_t);
    constexpr uint32_t scratchBytes = paddedOffset + 2 * rowBytes;
    constexpr uint32_t aux = kStages * elementsPerSlot * sizeof(bfloat16_t);
    static_assert(aux + kStages * scratchBytes <= Arch::UB_SIZE);
    static_assert(!MxFp4 || SingleAiv || aux + kStages * scratchBytes <= 128 * 1024);
    uint32_t base = aux + slot * scratchBytes;
    LocalTensor<uint8_t> data(TPosition::VECCALC, base, elementsPerSlot);
    LocalTensor<uint8_t> sf(TPosition::VECCALC, base + elementsPerSlot, scaleBytes);
    LocalTensor<uint16_t> work(TPosition::VECCALC, base + workOffset, 2 * workElements);
    LocalTensor<uint8_t> padded(TPosition::VECCALC, base + paddedOffset, rowBytes);
    LocalTensor<uint8_t> probs(TPosition::VECCALC, base + paddedOffset + rowBytes, rowBytes);
    GlobalTensor<uint8_t> records;
    records.SetGlobalBuffer(d.records);
    const uint64_t offset = static_cast<uint64_t>(row) * d.stride;
    const uint32_t elements = rows * cols;
    if (col == 0 && d.topK) {
        GlobalTensor<uint8_t> weights;
        weights.SetGlobalBuffer(d.weights);
        DataCopyPad(probs, weights[row * d.topK * 4U], {rows, d.topK * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
    }
    auto src = (__ubuf__ bfloat16_t*)tile.GetPhyAddr();
    auto exponents = (__ubuf__ uint16_t*)work.GetPhyAddr();
    auto scales = (__ubuf__ uint16_t*)sf.GetPhyAddr();
    auto inv = (__ubuf__ uint16_t*)work[workElements].GetPhyAddr();
    auto dst = (__ubuf__ int8_t*)data.GetPhyAddr();
    if constexpr (MxFp4) {
        Quant::ComputeMaxExp(src, exponents, elements);
        Quant::ComputeScale<fp4x2_e2m1_t>(exponents, scales, inv, elements / 32);
        Quant::ComputeFp4Data<bfloat16_t, fp4x2_e2m1_t, RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(src, inv, dst,
                                                                                                     elements);
    } else {
        MegaMoeImpl::Mxfp8::ComputeFp8Token<bfloat16_t, fp8_e4m3fn_t>(src, exponents, scales, inv, dst, elements,
                                                                      elements / 32);
    }
    PipeBarrier<PIPE_V>();
    if (cols == kTileN) {
        ExpandScaleRows<uint32_t>(sf, padded, rows);
    } else {
        ExpandScaleRows<uint16_t>(sf, padded, rows);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    constexpr uint32_t packing = MxFp4 ? 2U : 1U;
    const uint32_t bytes = cols / packing;
    DataCopyPad(records[offset + col / packing], data, {rows, bytes, 0U, d.stride - bytes, 0U});
    const uint32_t n = cols / 32;
    DataCopyPad(records[offset + d.scales + col / 32], padded, {rows, n, 0U, d.stride - n, 0U});
    if (col == 0 && d.topK) {
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyPad(records[offset + d.probs], probs, {rows, d.topK * 4U, 0U, d.stride - d.topK * 4U, 0U});
    }
}

__aicore__ inline void AddTile(LocalTensor<bfloat16_t> tile, const ProjectionArgs& p, uint32_t row, uint32_t col,
                               uint16_t rows, uint32_t cols, uint32_t slot)
{
    GlobalTensor<bfloat16_t> shared, output;
    shared.SetGlobalBuffer((__gm__ bfloat16_t*)p.shared);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)p.output);
    LocalTensor<bfloat16_t> aux(TPosition::VECCALC, kAux + slot * kTileBytes, kHalfElements);
    // In striped mode the reduction has finished with the packed input slots.
    // Borrow one until the vector read retires, before the next Advance().
    static_assert(kAux + 2 * kStages * kTileBytes <= Arch::UB_SIZE);
    LocalTensor<bfloat16_t> other(TPosition::VECCALC, kAux + (kStages + slot) * kTileBytes, kHalfElements);
    const uint64_t offset = static_cast<uint64_t>(row) * p.hidden + col;
    const uint32_t gap = (p.hidden - cols) * 2U;
    DataCopyPad(aux, shared[offset], {rows, cols * 2U, gap, 0U, 0U}, {false, 0U, 0U, 0U});
    const bool two = p.mx.second != 0;
    if (two) {
        GlobalTensor<bfloat16_t> second;
        second.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.mx.second));
        DataCopyPad(other, second[offset], {rows, cols * 2U, gap, 0U, 0U}, {false, 0U, 0U, 0U});
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto a = (__ubuf__ bfloat16_t*)tile.GetPhyAddr();
    auto b = (__ubuf__ bfloat16_t*)aux.GetPhyAddr();
    auto c = (__ubuf__ bfloat16_t*)other.GetPhyAddr();
    uint16_t count = rows * cols / 64;
    __VEC_SCOPE__
    {
        using namespace AscendC::Reg;
        auto mask = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> u, v;
        RegTensor<bfloat16_t> raw;
        for (uint16_t i = 0; i < count; ++i) {
            Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, a + i * 64);
            Reg::Cast<float, bfloat16_t, kExpand>(u, raw, mask);
            Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, b + i * 64);
            Reg::Cast<float, bfloat16_t, kExpand>(v, raw, mask);
            if (two) {
                RegTensor<float> w;
                Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, c + i * 64);
                Reg::Cast<float, bfloat16_t, kExpand>(w, raw, mask);
                Reg::Add(v, v, w, mask);
                // Match parts.sum(dtype=float32).to(bfloat16) before adding routed.
                Reg::Cast<bfloat16_t, float, kRound>(raw, v, mask);
                Reg::Cast<float, bfloat16_t, kExpand>(v, raw, mask);
            }
            Reg::Add(u, u, v, mask);
            Reg::Cast<bfloat16_t, float, kRound>(raw, u, mask);
            Reg::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(a + i * 64, raw, mask);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(output[offset], tile, {rows, cols * 2U, 0U, gap, 0U});
}

// Only participating AIVs exchange FIX credits. In the two-lane case
// even an empty second half returns its credit for the next iteration.
template <bool Downward, bool MxFp4 = false, bool SingleAiv = false, class NextRows = void>
__aicore__ inline void ProjectTiles(const ProjectionArgs& p, GM_ADDR output, const Dispatch& dispatch,
                                    NextRows* next = nullptr, uint32_t firstCore = 0)
{
    using TileL1 = tla::Shape<tla::Int<kTileM>, tla::Int<kTileN>, tla::Int<256>>;
    using TileL0 = tla::Shape<tla::Int<kTileM>, tla::Int<kTileN>, tla::Int<128>>;
    constexpr uint16_t freeFlag = 6, readyFlag = 8, second = 16;
    const uint32_t m = p.rows;
    const uint32_t n = Downward ? p.latent : p.hidden;
    const uint32_t k = Downward ? p.hidden : p.latent;
    const uint32_t core = GetBlockIdx() / GetTaskRation();
    Catlass::Gemm::Block::GemmIdentityBlockSwizzle<4, 0> tiles({m, n, k}, Catlass::MakeCoord(kTileM, kTileN));
    if constexpr (g_coreType == AIV) {
        for (uint32_t i = 0; i < kStages; ++i) CrossCoreSetFlag<4, PIPE_MTE3>(freeFlag + i);
    }
    Catlass::Arch::Resource<Arch> resource;
    // Alternate accumulators so the next MMAD can start while FIX drains both halves.
    using Mmad =
        Catlass::Gemm::Block::BlockMmadTla<Policy, TileL1, TileL0, F8, F8, bfloat16_t, void, TileCopy<SingleAiv>>;
    Mmad mm(resource);
    GlobalTensor<F8> a, b;
    GlobalTensor<SF> sa, sb;
    const uint32_t scaleK = k / 32;
    a.SetGlobalBuffer((__gm__ F8*)p.quant);
    b.SetGlobalBuffer((__gm__ F8*)(Downward ? p.down : p.up));
    sa.SetGlobalBuffer((__gm__ SF*)p.quantScale);
    sb.SetGlobalBuffer((__gm__ SF*)(Downward ? p.downScale : p.upScale));
    auto ta = tla::MakeTensor(a, tla::MakeLayout<F8, Row>(m, k), Catlass::Arch::PositionGM{});
    auto tb = tla::MakeTensor(b, tla::MakeLayout<F8, Col>(k, n), Catlass::Arch::PositionGM{});
    auto tsa = tla::MakeTensor(sa, tla::MakeMxScaleLayout<SF, Row, false>(m, scaleK), Catlass::Arch::PositionGM{});
    auto tsb = tla::MakeTensor(sb, tla::MakeMxScaleLayout<SF, Col, true>(scaleK, n), Catlass::Arch::PositionGM{});
    uint32_t sequence = 0;
    const uint32_t first = (core + GetBlockNum() - firstCore) % GetBlockNum();
    for (uint32_t t = first; t < tiles.GetCoreLoops(); t += GetBlockNum()) {
        auto pos = tiles.GetBlockCoord(t);
        auto size = tiles.GetActualBlockShape(pos);
        uint32_t i = pos.m() * kTileM, j = pos.n() * kTileN;
        uint32_t slot = sequence++ % kStages;
        auto tile =
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(slot * (SingleAiv ? 2 * kTileBytes : kTileBytes));
        if constexpr (g_coreType == AIC) {
            auto at = tla::GetTile(ta, tla::MakeCoord(i, 0U), tla::MakeShape(size.m(), k));
            auto bt = tla::GetTile(tb, tla::MakeCoord(0U, j), tla::MakeShape(k, size.n()));
            auto ct = tla::MakeTensor(tile, tla::MakeLayout<bfloat16_t, Row>(size.m(), size.n()),
                                      Catlass::Arch::PositionUB{});
            CrossCoreWaitFlag<4, PIPE_FIX>(freeFlag + slot);
            if constexpr (!SingleAiv) CrossCoreWaitFlag<4, PIPE_FIX>(freeFlag + second + slot);
            auto sat = tla::GetTile(tsa, tla::MakeCoord(i, 0U), tla::MakeShape(size.m(), scaleK));
            auto sbt = tla::GetTile(tsb, tla::MakeCoord(0U, j), tla::MakeShape(scaleK, size.n()));
            mm(at, bt, ct, Catlass::GemmCoord{size.m(), size.n(), k}, sat, sbt);
            CrossCoreSetFlag<4, PIPE_FIX>(readyFlag + slot);
            if constexpr (!SingleAiv) CrossCoreSetFlag<4, PIPE_FIX>(readyFlag + second + slot);
        } else {
            uint32_t halfM = SingleAiv ? size.m() : FirstRows(size.m());
            uint32_t start = GetSubBlockIdx() * halfM;
            uint16_t rows = start == 0 ? halfM : size.m() - start;
            if constexpr (!Std::IsSame<NextRows, void>::value) next->Advance();
            CrossCoreWaitFlag<4, PIPE_MTE2>(readyFlag + slot);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (rows != 0) {
                if (output != nullptr) {
                    // FIX readiness reaches V via MTE2. Direct stores also need that
                    // dependency on MTE3 before they can read the UB tile.
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    GlobalTensor<bfloat16_t> dst;
                    dst.SetGlobalBuffer((__gm__ bfloat16_t*)output);
                    DataCopyPad(dst[(i + start) * n + j], tile, {rows, size.n() * 2U, 0U, (n - size.n()) * 2U, 0U});
                } else if constexpr (Downward) {
                    QuantTile<MxFp4, SingleAiv>(tile, dispatch, i + start, j, rows, size.n(), slot);
                } else {
                    if constexpr (!Std::IsSame<NextRows, void>::value) {
                        AddTile(tile, p, i + start, j, rows, size.n(), 0);
                        // Return both shared inputs before reduction can reuse the UB.
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
                    } else {
                        AddTile(tile, p, i + start, j, rows, size.n(), slot);
                    }
                }
            }
            CrossCoreSetFlag<4, PIPE_MTE3>(freeFlag + slot);
        }
    }
    if constexpr (g_coreType == AIC) {
        for (uint32_t i = 0; i < kStages; ++i) {
            CrossCoreWaitFlag<4, PIPE_FIX>(freeFlag + i);
            if constexpr (!SingleAiv) CrossCoreWaitFlag<4, PIPE_FIX>(freeFlag + second + i);
        }
    }
}

// Work on disjoint GM rows and reserve UB above the FP4 epilogue slots.
// Feed the next stripe in AIV-sized bursts before waiting on the current FIX.
struct NextInput {
    const ProjectionArgs& p;
    uint32_t start, end, burst;

    __aicore__ inline void Advance(uint32_t count)
    {
        count = Min(count, end - start);
        if (!count) return;
        const uint64_t offset = static_cast<uint64_t>(start) * p.hidden;
        static_assert(128 * 1024 + 3 * 4 * 8192 + 4096 + 1024 <= Arch::UB_SIZE);
        MegaMoeImpl::QuantSharedRows<128 * 1024, 4>((GM_ADDR)p.input + 2 * offset, (GM_ADDR)p.quant + offset,
                                                    (GM_ADDR)p.quantScale + offset / 32, count, p.hidden);
        start += count;
    }

    __aicore__ inline void Advance()
    {
        Advance(burst);
    }
};

__aicore__ inline uint32_t ProjectionTiles(uint32_t m, uint32_t n)
{
    return Ops::Base::CeilDiv(m, kTileM) * Ops::Base::CeilDiv(n, kTileN);
}

template <bool MxFp4>
__aicore__ inline void DownPrefill(const ProjectionArgs& p, Dispatch d)
{
    uint32_t cursor = 0;
    for (uint32_t start = 0; start < p.rows; start += kPrefillRows) {
        ProjectionArgs stripe = p;
        stripe.rows = Min(kPrefillRows, p.rows - start);
        const uint64_t offset = static_cast<uint64_t>(start) * p.hidden;
        stripe.quant += offset;
        stripe.quantScale += offset / 32;
        const uint32_t end = start + stripe.rows;
        const uint32_t tiles = ProjectionTiles(stripe.rows, p.latent);
        const uint32_t perCore = Max(1U, tiles / static_cast<uint32_t>(GetBlockNum()));
        const uint32_t lanes = 2U * GetBlockNum();
        NextInput next{p, end, Min(end + kPrefillRows, p.rows),
                       lanes * Ops::Base::CeilDiv(kPrefillRows, lanes * perCore)};
        ProjectTiles<true, MxFp4, false>(stripe, nullptr, d, &next, cursor);
        if constexpr (g_coreType == AIV) next.Advance(next.end - next.start);
        cursor = (cursor + tiles) % GetBlockNum();
        d.records += static_cast<uint64_t>(stripe.rows) * d.stride;
        if (end < p.rows) Fence();
    }
}

template <bool MxFp4 = false, bool SingleAiv = false, typename Params, typename Config>
__aicore__ inline void DownQuant(const ProjectionArgs& p, Params& params, const Config& config, bool prefetch)
{
    if (!p.input) return;
    params.projection = &p;
    Dispatch d{params.peermemInfo.quantTokenScalePtr,
               params.probsGmAddr,
               config.quantTokenScaleAlignBytes,
               config.quantTokenAlignBytes,
               config.quantTokenAlignBytes + config.quantScaleAlignBytes,
               prefetch ? static_cast<uint32_t>(params.tilingData->topK) : 0U};
    // Quantization now runs before Process() sets saturation mode for MX casts.
    constexpr int64_t overflow = MegaMoeImpl::OVERFLOW_MODE_CTRL;
    const int64_t saved = GetCtrlSpr<overflow, overflow>();
    SetCtrlSpr<overflow, overflow>(0);
    if constexpr (SingleAiv) {
        // AIV1 owns route metadata for the entire batch. Only AIV0 exchanges
        // FIX credits with the cube, including the final partial M tile.
        if (g_coreType == AIC || GetSubBlockIdx() == 0U) {
            ProjectTiles<true, MxFp4, true>(p, nullptr, d);
        }
    } else if (p.mx.experts && p.rows > kPrefillRows) {
        DownPrefill<MxFp4>(p, d);
    } else {
        ProjectTiles<true, MxFp4>(p, nullptr, d);
    }
    if constexpr (SingleAiv) {
        // The caller joins both lanes before consuming any remote tokens.
        PipeBarrier<PIPE_ALL>();
    } else {
        Fence();
    }
    SetCtrlSpr<overflow, overflow>(saved);
}

// Only the count array grows when using half the route workers. Reuse the
// idle quantizer temporary on AIV1. Each backend owns its send-mask layout.
template <bool MxFp4, typename Params, typename Config, typename Sender>
__aicore__ inline void PrepareRoutedInput(const ProjectionArgs& p, Params& params, const Config& config, bool prefetch,
                                          bool overlap, Sender send)
{
    // Publish all input rows before splitting the lanes. AIV0 uses both
    // full-size FIX slots and cannot also host the next-stripe quantizer.
    // On the dual-AIV path DownPrefill still prepares subsequent stripes.
    auto input = p;
    input.rows = InitialQuantRows(p.rows, p.mx.experts != 0, overlap);
    QuantInput(input, (GM_ADDR)p.input, p.hidden);
    if (!overlap) {
        DownQuant<MxFp4>(p, params, config, prefetch);
        return;
    }
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            send();
            PipeBarrier<PIPE_ALL>();
        }
    }
    DownQuant<MxFp4, true>(p, params, config, prefetch);
}

__aicore__ inline void Down(const ProjectionArgs& p, GM_ADDR latent)
{
    if (!p.input) return;
    QuantInput(p, (GM_ADDR)p.input, p.hidden);
    ProjectTiles<true>(p, latent, Dispatch{});
    Fence();
}

__aicore__ inline void Finish(const ProjectionArgs& p, GM_ADDR combined)
{
    if (!p.input) return;
    Fence();
    QuantInput(p, combined, p.latent);
    ProjectTiles<false>(p, p.shared ? nullptr : (GM_ADDR)p.output, Dispatch{});
}
// The two MTE backends have distinct Job types and peer windows. Both use
// one logical job per AIV pair and advance both physical epoch counters.
// The subgroup handshake joins all producers before any peer reads tokens.
template <class Job, class Handshake>
__aicore__ inline void EarlyDispatchHandshake(uint32_t block, uint32_t blocks, Handshake sync)
{
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            const Job routeJob{block, blocks};
            sync(routeJob, GetBlockIdx() - GetSubBlockIdx());
        }
    }
}
}  // namespace Latent
