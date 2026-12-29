#pragma once

#include "latent_projection.hpp"
#include <c_api/asc_simd.h>

// Kimi K3.2 Flash sigmoid routing. The experts consume the ordinary DeepEP
// INT32 / FP32 route buffers, so dispatch and reduction share one slot order.
namespace Latent::Router {
using namespace AscendC;
constexpr uint32_t H = 4352, E = 576, K = 16;

__aicore__ inline void Gate(const ProjectionArgs& p)
{
    using L1 = tla::Shape<tla::Int<256>, tla::Int<128>, tla::Int<128>>;
    using L0 = tla::Shape<tla::Int<256>, tla::Int<128>, tla::Int<64>>;
    using Policy = Catlass::Gemm::MmadPingpong<Arch, true, false, 1, false, 2, 2, 2, 2>;
    using Tile = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, Row, bfloat16_t, Col, float, Row, void>;
    using Gemm = Catlass::Gemm::Block::BlockMmadTla<Policy, L1, L0, bfloat16_t, bfloat16_t, float, void, Tile>;
    GlobalTensor<bfloat16_t> x, w;
    GlobalTensor<float> out;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.input));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.routerGate));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.quant));
    auto a = tla::MakeTensor(x, tla::MakeLayout<bfloat16_t, Row>(p.rows, H), Catlass::Arch::PositionGM{});
    auto b = tla::MakeTensor(w, tla::MakeLayout<bfloat16_t, Col>(H, E), Catlass::Arch::PositionGM{});
    auto c = tla::MakeTensor(out, tla::MakeLayout<float, Row>(p.rows, E), Catlass::Arch::PositionGM{});
    Catlass::Arch::Resource<Arch> resource;
    Gemm mm(resource);
    const uint32_t tm = p.rows <= 1280U ? ((p.rows + 79U) / 80U) * 16U : 256U;
    const uint32_t tn = p.rows <= 1280U ? 96U : 128U;
    const uint32_t cols = (E + tn - 1) / tn;
    const uint32_t count = (p.rows + tm - 1) / tm * cols;
    for (uint32_t t = GetBlockIdx(); t < count; t += GetBlockNum()) {
        const uint32_t m = t / cols * tm, n = t % cols * tn;
        const uint32_t rows = p.rows - m < tm ? p.rows - m : tm;
        const uint32_t width = E - n < tn ? E - n : tn;
        auto lhs = tla::GetTile(a, tla::MakeCoord(m, 0U), tla::MakeShape(rows, H));
        auto rhs = tla::GetTile(b, tla::MakeCoord(0U, n), tla::MakeShape(H, width));
        auto dst = tla::GetTile(c, tla::MakeCoord(m, n), tla::MakeShape(rows, width));
        mm(lhs, rhs, dst, Catlass::GemmCoord{rows, width, H});
    }
    SetFlag<HardEvent::FIX_S>(0);
    WaitFlag<HardEvent::FIX_S>(0);
}

// Nine SIMD registers cover all experts. Use the correction bias only for
// ranking. Equal scores select the lowest remaining logical expert ID.
__simd_vf__ inline void Select16(__ubuf__ float* logits, __ubuf__ float* bias, __ubuf__ float* scores,
                               __ubuf__ int32_t* ids)
{
    auto all = asc_create_mask_b32(PAT_ALL);
    vector_float zero, one, floor, rank[9];
    asc_duplicate_scalar(zero, 0.0f, all);
    asc_duplicate_scalar(one, 1.0f, all);
    asc_duplicate_scalar(floor, -3.402823466e38f, all);
    vector_int32_t lane, none;
    asc_arange(lane, 0);
    asc_duplicate_scalar(none, 576, all);
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        vector_float z, correction, prob;
        asc_loadalign(z, logits + j * 64);
        asc_loadalign(correction, bias + j * 64);
        asc_exp_sub(prob, zero, z, all);
        asc_add_scalar(prob, prob, 1.0f, all);
        asc_div(prob, one, prob, all);
        asc_storealign(scores + j * 64, prob, all);
        asc_add(rank[j], prob, correction, all);
    }
    for (int k = 0; k < 16; ++k) {
        // Pair independent maxima before the lane reduction (depth four).
        vector_float pair[4], lo, hi, peak;
#pragma unroll
        for (int j = 0; j < 4; ++j) asc_max(pair[j], rank[2 * j], rank[2 * j + 1], all);
        asc_max(lo, pair[0], pair[1], all);
        asc_max(hi, pair[2], pair[3], all);
        asc_max(peak, lo, hi, all);
        asc_max(peak, peak, rank[8], all);
        asc_reduce_max(peak, peak, all);
        asc_duplicate(peak, peak, all);
        vector_int32_t winner = none;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            vector_bool match;
            vector_int32_t id;
            asc_eq(match, rank[j], peak, all);
            asc_add_scalar(id, lane, j * 64, all);
            asc_select(id, id, none, match);
            asc_min(winner, winner, id, all);
        }
        asc_reduce_min(winner, winner, all);
        asc_duplicate(winner, winner, all);
        asc_storealign_1st(ids, winner, k);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            vector_int32_t id;
            vector_bool hit;
            asc_add_scalar(id, lane, j * 64, all);
            asc_eq(hit, id, winner, all);
            asc_select(rank[j], floor, rank[j], hit);
        }
    }
}

// Each worker owns contiguous rows. Issue the next VF before collecting
// this row's uncorrected scores. Input and output have separate credits.
__aicore__ inline void RouteRange(const ProjectionArgs& p, GM_ADDR ids, GM_ADDR weights,
                                  uint32_t first, uint32_t limit)
{
    if (first >= limit) return;
    GlobalTensor<float> correction, logits, probs;
    GlobalTensor<int32_t> dst;
    correction.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.routerBias));
    logits.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.quant));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids));
    probs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights));
    constexpr uint32_t slotBytes = 2 * E * sizeof(float) + 3 * 256;
    static_assert(E * sizeof(float) + 2 * slotBytes <= Arch::UB_SIZE);
    LocalTensor<float> bias(TPosition::VECCALC, 0, E);
    DataCopy(bias, correction, E);
    auto issue = [&](uint32_t i, uint32_t slot) __aicore__ {
        const auto event = static_cast<TEventID>(slot);
        const uint32_t base = E * sizeof(float) + slot * slotBytes;
        LocalTensor<float> row(TPosition::VECCALC, base, E);
        LocalTensor<float> scores(TPosition::VECCALC, base + E * 4, E);
        LocalTensor<int32_t> chosen(TPosition::VECCALC, base + E * 8, K);
        if (i >= first + 2U) WaitFlag<HardEvent::S_MTE2>(event);
        DataCopy(row, logits[i * E], E);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        Select16(reinterpret_cast<__ubuf__ float*>(row.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ float*>(scores.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ int32_t*>(chosen.GetPhyAddr()));
        SetFlag<HardEvent::V_S>(event);
    };
    issue(first, 0);
    for (uint32_t i = first; i < limit; ++i) {
        const uint32_t slot = (i - first) & 1U;
        if (i + 1U < limit) issue(i + 1U, slot ^ 1U);
        const auto event = static_cast<TEventID>(slot);
        const uint32_t base = E * sizeof(float) + slot * slotBytes;
        LocalTensor<float> scores(TPosition::VECCALC, base + E * 4, E);
        LocalTensor<int32_t> chosen(TPosition::VECCALC, base + E * 8, K);
        LocalTensor<int32_t> physical(TPosition::VECCALC, base + E * 8 + 256, K);
        LocalTensor<float> normalized(TPosition::VECCALC, base + E * 8 + 512, K);
        WaitFlag<HardEvent::V_S>(event);
        float raw[K], sum = 0.0f;
        uint32_t selected[K];
#pragma unroll
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t e = static_cast<uint32_t>(chosen.GetValue(j));
            selected[j] = e;
            raw[j] = scores.GetValue(e < E ? e : 0U);
            sum += raw[j];
        }
        if (i + 2U < limit) SetFlag<HardEvent::S_MTE2>(event);
        const float inv = 1.0f / (sum > 1.0e-20f ? sum : 1.0e-20f);
        if (i >= first + 2U) WaitFlag<HardEvent::MTE3_S>(event);
#pragma unroll
        for (uint32_t j = 0; j < K; ++j) {
            physical.SetValue(j, selected[j]);
            normalized.SetValue(j, raw[j] * inv);
        }
        SetFlag<HardEvent::S_MTE3>(event);
        WaitFlag<HardEvent::S_MTE3>(event);
        DataCopy(dst[i * K], physical, K);
        DataCopy(probs[i * K], normalized, K);
        SetFlag<HardEvent::MTE3_S>(event);
    }
    WaitFlag<HardEvent::MTE3_S>(0);
    if (limit - first > 1U) WaitFlag<HardEvent::MTE3_S>(1);
}

__aicore__ inline void Route(const ProjectionArgs& p, GM_ADDR ids, GM_ADDR weights)
{
    const uint32_t lane = GetBlockIdx(), lanes = GetBlockNum() * 2U;
    RouteRange(p, ids, weights, p.rows * lane / lanes, p.rows * (lane + 1U) / lanes);
}

__aicore__ inline void Run(const ProjectionArgs& p, GM_ADDR ids, GM_ADDR weights)
{
    if (!p.routerGate) return;
    // Use the projection scratch for logits until all route rows have been published.
    static_assert(E * sizeof(float) <= H);
    if constexpr (g_coreType == AIC) Gate(p);
    Fence();
    if constexpr (g_coreType == AIV) Route(p, ids, weights);
    Fence();
}
}  // namespace Latent::Router
