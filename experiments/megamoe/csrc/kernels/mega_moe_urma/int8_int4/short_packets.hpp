#pragma once

// Short EP16 G64: distribute INT8 inputs, IDs and weights, perform both
// projections, reduce in local expert order, send one weighted INT8 packet
// per source token and destination rank, then fold peers in rank order.
//
// This path is selected only when the routed-slot count fits the standalone
// short-packet capacity. It avoids setting up the large-batch map/GET
// protocol for a small number of token rows.
#include <type_traits>
#include "liquid.hpp"
#include "liquid_gmm.hpp"
#include "exchange.hpp"

namespace liquid256 {
// 按 G64 短包约定将输入转换为 INT8 及逐 token 比例。
extern "C" void liquid_short_input_quant(void* stream, bfloat16_t* x, float* smooth, int8_t* q, float* s, int rows,
                                         int width LIQUID_TRACE_HOST_PARAM)
{
    LiquidQuantRow<Input, 3840, true><<<blocks, nullptr, stream>>>(x, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                   smooth, q, s, rows, nullptr LIQUID_TRACE_ARG);
}

#ifdef __DAV_C310_VEC__
// Keep SIMT indices, counters and hit lists within the first 8 KiB of UB.
// Valid expert IDs (0..383) and the mask (-1) fit in a signed halfword.
template <int bs>
using MapId = std::conditional_t<(bs > 10), int16_t, int32_t>;

// 将短批专家编号压缩到 16 位，让索引及统计表一同放入 SIMT 可用的 UB。
__simd_vf__ inline void PackMapIds(__ubuf__ int32_t* src, __ubuf__ int16_t* dst, uint16_t vectors)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<int32_t, MaskPattern::ALL>();
    for (uint16_t v = 0; v < vectors; ++v) {
        RegTensor<int32_t> words;
        LoadAlign(words, src + 64 * v);
        StoreAlign<int16_t, StoreDist::DIST_PACK_B32>(dst + 64 * v, reinterpret_cast<RegTensor<int16_t>&>(words), mask);
    }
}

// 按路由槽位分摊建表工作，防止大量 token 命中同一专家时集中到少数核。
template <int bs>
__simt_callee__ inline void SlotMap(__ubuf__ MapId<bs>* ids, __gm__ uint8_t* inbox, __gm__ int64_t* ends,
                                    __gm__ int32_t* map, __gm__ int32_t* experts, __gm__ int32_t* stats,
                                    __gm__ int8_t* q, __gm__ float* scales, int rank, int physical)
{
    constexpr int w = 3840, slots = bs * 8, total = 16 * slots, stride = bs * w + slots * 8 + ((bs + 7) / 8) * 32;
    const int tid = Simt::GetThreadIdx<0>(), lane = tid % 32, block = physical;
    const int e0 = rank * 24;
    for (int item = block * 8 + tid / 32; item < total + 24; item += blocks * 8) {
        const bool slot = item < total;
        const int key = slot ? ids[item] : e0 + item - total;
        if (key < e0 || key >= e0 + 24) continue;
        int n = 0, same = 0;
        for (int j = lane; j < total; j += 32) {
            const int id = ids[j];
            n += (id >= e0 && id < key) || (id == key && (!slot || j < item));
            same += id == key;
        }
        const int row = Simt::WarpReduceAddSync(n);
        if (!slot) {
            const int count = Simt::WarpReduceAddSync(same);
            if (!lane) {
                ends[key - e0] = row;
                if (stats) stats[key - e0] = static_cast<uint32_t>(stats[key - e0]) + count;
            }
            continue;
        }
        int token = (item % slots) / 8;
        auto* packet = inbox + (item / slots) * stride;
        // Eight bits record all slots of this source token that reach this rank.
        uint32_t peers = 0;
        if constexpr (bs > 1) {
            const int id = ids[(item & ~7) + (lane & 7)];
            peers = Simt::WarpBallotSync(lane < 8 && id >= e0 && id < e0 + 24);
        }
        if (!lane) {
            map[row] = item | (peers << 12) | ((key - e0) << 20);
            map[total + item] = row;
            if constexpr (bs > 1)
                map[2 * total + row] = reinterpret_cast<__gm__ int32_t*>(packet + bs * w + slots * 4)[item % slots];
            experts[row] = key - e0;
            scales[row] = *reinterpret_cast<__gm__ float*>(packet + bs * w + slots * 8 + 4 * token);
        }
        auto* src = reinterpret_cast<__gm__ uint4*>(packet + token * w);
        auto* dst = reinterpret_cast<__gm__ uint4*>(q + row * w);
        for (int i = lane; i < w / 16; i += 32) dst[i] = src[i];
    }
}

// 为本卡每个专家并行收集命中槽位，构造连续的投影输入和回传映射。
template <int bs>
__simt_callee__ inline void ExpertMap(__ubuf__ MapId<bs>* ids, __gm__ uint8_t* inbox, __gm__ int64_t* ends,
                                      __gm__ int32_t* map, __gm__ int32_t* experts, __gm__ int32_t* stats,
                                      __gm__ int8_t* q, __gm__ float* scales, int rank, int physical)
{
    constexpr int w = 3840, slots = bs * 8, total = 16 * slots, stride = bs * w + slots * 8 + ((bs + 7) / 8) * 32;
    constexpr int chunks = (total + 255) / 256;
    const int tid = Simt::GetThreadIdx<0>(), lane = tid % 32, warp = tid / 32, block = physical;
    const int e = block % 24, key = rank * 24 + e;
    auto* partial = reinterpret_cast<__ubuf__ int32_t*>(ids + total);
    auto* hits = reinterpret_cast<__ubuf__ uint16_t*>(partial + 16);
    // ExpertMap runs only for ranks with at most slots * 5 / 4 hits.
    static_assert(total * sizeof(MapId<bs>) + 64 + slots * 5 / 4 * sizeof(uint16_t) <= 8192);
    uint32_t masks[chunks];
    int lower = 0, count = 0;
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        const int i = (warp * chunks + j) * 32 + lane, id = i < total ? ids[i] : -1;
        lower += id >= rank * 24 && id < key;
        masks[j] = Simt::WarpBallotSync(id == key);
        count += Simt::Popc(masks[j]);
    }
    const int less = Simt::WarpReduceAddSync(lower);
    if (!lane) {
        partial[warp] = less;
        partial[8 + warp] = count;
    }
    Simt::ThreadBarrier();
    const int base = Simt::WarpReduceAddSync(lane < 8 ? partial[lane] : 0);
    const int sum = Simt::WarpReduceAddSync(lane < 8 ? partial[8 + lane] : 0);
    int before = Simt::WarpReduceAddSync(lane < warp ? partial[8 + lane] : 0);
    if (!tid && block < 24) {
        ends[e] = base + sum;

        if (stats) stats[e] = static_cast<uint32_t>(stats[e]) + sum;
    }
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        uint32_t mask = masks[j];
        if (mask & (1U << lane)) hits[before + Simt::Popc(mask & ((1U << lane) - 1))] = (warp * chunks + j) * 32 + lane;
        before += Simt::Popc(mask);
    }
    Simt::ThreadBarrier();
    for (int h = warp + 8 * (block / 24); h < sum; h += 16) {
        const int item = hits[h], token = (item % slots) / 8;
        auto* packet = inbox + (item / slots) * stride;
        // Eight bits record all slots of this source token that reach this rank.
        uint32_t peers = 0;
        if constexpr (bs > 1) {
            const int id = ids[(item & ~7) + (lane & 7)];
            peers = Simt::WarpBallotSync(lane < 8 && id >= rank * 24 && id < (rank + 1) * 24);
        }
        if (!lane) {
            map[base + h] = item | (peers << 12) | (e << 20);
            map[total + item] = base + h;
            if constexpr (bs > 1)
                map[2 * total + base + h] =
                    reinterpret_cast<__gm__ int32_t*>(packet + bs * w + slots * 4)[item % slots];
            experts[base + h] = e;
            scales[base + h] = *reinterpret_cast<__gm__ float*>(packet + bs * w + slots * 8 + 4 * token);
        }
        auto* a = reinterpret_cast<__gm__ uint4*>(packet + token * w);
        auto* out = reinterpret_cast<__gm__ uint4*>(q + (base + h) * w);
        for (int i = lane; i < w / 16; i += 32) out[i] = a[i];
    }
}

// 统计本卡短包命中量，在按专家建表和按槽位建表之间选择。
template <int bs>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void TokenMap(__ubuf__ MapId<bs>* ids, __gm__ uint8_t* inbox,
                                                                  __gm__ int64_t* ends, __gm__ int32_t* map,
                                                                  __gm__ int32_t* experts, __gm__ int32_t* stats,
                                                                  __gm__ int8_t* q, __gm__ float* scales, int rank,
                                                                  int physical)
{
    const int block = physical, tid = Simt::GetThreadIdx<0>(), lane = tid % 32, warp = tid / 32;
    // A pair of blocks per expert balances ordinary loads. On a hot rank,
    // distribute individual slots over all lanes instead of serializing the hotspot.
    bool dense = false;
    if constexpr (bs > 1) {
        int local = 0;
#pragma unroll
        for (int i = tid; i < 16 * bs * 8; i += threads) local += (ids[i] >= rank * 24 && ids[i] < (rank + 1) * 24);
        int partial = Simt::WarpReduceAddSync(local);
        auto* count = reinterpret_cast<__ubuf__ int32_t*>(ids + 16 * bs * 8);
        if (!lane) count[warp] = partial;
        Simt::ThreadBarrier();
        int rows = Simt::WarpReduceAddSync(lane < 8 ? count[lane] : 0);
        dense = rows <= bs * 8 * 5 / 4;
        Simt::ThreadBarrier();
    }
    if (dense) {
        if (block < 48) ExpertMap<bs>(ids, inbox, ends, map, experts, stats, q, scales, rank, physical);
    } else
        SlotMap<bs>(ids, inbox, ends, map, experts, stats, q, scales, rank, physical);
}
#endif

#ifdef __DAV_C310_VEC__
// 直接向对称区写入轮次并等待对端确认，防止跨轮读取旧包。
__aicore__ inline void DirectEpoch(__gm__ uint8_t* base, int rank, int peer)
{
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * signalStride);
    uint64_t seq = ReadGmBypassDCache(epoch) + 1;
    auto* remote = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    WriteGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(remote + rank * signalStride), seq);
    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride, seq);
    WriteGmBypassDCache(epoch, seq);
}
#endif
// 把短批激活、专家编号、路由权重和比例打成一包，使接收卡能自行选出本地行。
template <int bs, typename Id>
__aicore__ inline void StageToken(__gm__ uint8_t* base, __gm__ Id* route, __gm__ int8_t* x, __gm__ float* scale,
                                  __gm__ int64_t* ends, __gm__ int32_t* map, __gm__ int32_t* expert,
                                  __gm__ int32_t* stats, __gm__ int8_t* q, __gm__ float* scales, Wire w, int block,
                                  __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ float* weights LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    InitSocState();
    constexpr int width = 3840, slots = bs * 8, dataSize = bs * width, idSize = 4 * slots,
                  stride = dataSize + 2 * idSize + ((bs + 7) / 8) * 32;
    {
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 191, static_cast<int64_t>(261224));  // source packet protocol
#endif
        if (block < 16) {
            LocalTensor<int8_t> payload(TPosition::VECCALC, 0, stride);
            GlobalTensor<int8_t> data;
            data.SetGlobalBuffer(x);
            GlobalTensor<Id> ids;
            ids.SetGlobalBuffer(route);
            GlobalTensor<float> sf;
            sf.SetGlobalBuffer(scale);
            DataCopy(payload, data, dataSize);
            GlobalTensor<float> probs;
            probs.SetGlobalBuffer(weights);
            DataCopy(payload[dataSize + idSize].ReinterpretCast<float>(), probs, slots);
            DataCopyPad(payload[dataSize + 2 * idSize].ReinterpretCast<float>(), sf, {1U, bs * 4U, 0U, 0U, 0U},
                        {false, 0U, 0U, 0.0f});
            auto header = payload[dataSize].ReinterpretCast<int32_t>();
            if constexpr (sizeof(Id) == 4) {
                DataCopy(header, ids, slots);
            } else {
                LocalTensor<Id> tmp(TPosition::VECCALC, stride, slots);
                DataCopy(tmp, ids, slots);
                SetFlag<HardEvent::MTE2_S>(1);
                WaitFlag<HardEvent::MTE2_S>(1);
                for (int j = 0; j < slots; ++j) {
                    Id id = tmp.GetValue(j);
                    header.SetValue(j, id >= 0 && id < 384 ? static_cast<int>(id) : -1);
                }
                SetFlag<HardEvent::S_MTE3>(1);
                WaitFlag<HardEvent::S_MTE3>(1);
            }
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            auto* peer = block == w.rank ? base : reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, block));
            GlobalTensor<int8_t> remote;
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peer + w.Inbox() + w.rank * stride));
            remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(remote, payload, {1U, dataSize + 2 * idSize + bs * 4U, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
            if (block != w.rank) {
                LocalTensor<uint64_t> sig(TPosition::VECCALC, stride + slots * 8, 4);
                if constexpr (bs > 1)
                    DirectEpoch(base, w.rank, block);
                else
                    PeerHandshake(base, w.rank, block, sig);
            }
        } else {
            // Only the 40 non-senders do speculative work. Neither the route table
            // nor its SIMT scratch uses L1. A miss leaves these five slots unused
            // until regular FC1 prefetch overwrites them.
            const uint32_t lane = block / 2, half = block % 2;
            auto* tmp = reinterpret_cast<__ubuf__ uint8_t*>(0);
            auto* out = reinterpret_cast<__ubuf__ uint8_t*>(32768);
            for (uint32_t j = 0; j < 5; ++j) {
                const uint32_t t = lane * 15 + j;
                asc_copy_gm2ub_align(tmp, w1 + (2 * t + half) * gmm::packedBytes, 1, gmm::packedBytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
                asc_copy_gm2ub_align(tmp + gmm::packedBytes, p1 + (2 * t + half) * 1024, 1, 1024, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
                SetFlag<HardEvent::MTE2_V>(2);
                WaitFlag<HardEvent::MTE2_V>(2);
                gmm::ExpandG64(tmp, out);
                SetFlag<HardEvent::V_MTE3>(2);
                WaitFlag<HardEvent::V_MTE3>(2);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(j * gmm::tileBytes + half * gmm::halfBytes), out,
                                  0, 1, gmm::halfBytes / 32, 0, 0);
                SetFlag<HardEvent::MTE3_MTE2>(2);
                WaitFlag<HardEvent::MTE3_MTE2>(2);
            }
        }
    }
    SyncAll<true>();
    LIQUID_TRACE_SCOPE(TraceStage::Map, block);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 2, static_cast<int64_t>(1));  // gather happens during row compaction
#endif
    if (bs > 1 || block < 19) {
        constexpr int total = 16 * slots;
        LocalTensor<int32_t> table(TPosition::VECCALC, bs > 10 ? 8192 : 0, total);
        GlobalTensor<int32_t> ids;
        ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base + w.Inbox() + dataSize));
        DataCopyPad(table, ids, {16U, idSize, stride - idSize, 0U, 0U}, {false, 0U, 0U, 0});
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        auto* compact = reinterpret_cast<__ubuf__ MapId<bs>*>(0);
        if constexpr (bs > 10) {
            PackMapIds(reinterpret_cast<__ubuf__ int32_t*>(table.GetPhyAddr()), compact, total / 64);
            PipeBarrier<PIPE_V>();
        }
        Simt::VF_CALL<TokenMap<bs>>(Simt::Dim3{threads}, compact, base + w.Inbox(), ends, map, expert, stats, q, scales,
                                    w.rank, block);
    }
#endif
}

#ifdef __DAV_C310_VEC__
// Match the two explicit FP32 products, BF16 projection rounding and
// separately rounded TopK weighting of the W4A8 G64 reference.
// 还原 FC2 点积并按 BF16 舍入，再应用路由权重生成本卡贡献。
template <bool first>
__simd_vf__ inline void WeightedFC2(__ubuf__ int32_t* dots, __ubuf__ float* coeff, __ubuf__ float* values, float scale,
                                    float weight)
{
    using namespace AscendC::Reg;
    auto m = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t v = 0; v < 3840 / 64; ++v) {
        RegTensor<int32_t> d;
        RegTensor<float> x, ch, sum;
        LoadAlign(d, dots + 64 * v);
        LoadAlign(ch, coeff + 64 * v);
        Cast<float, int32_t, row_quant::toFloat>(x, d, m);
        Mul(x, x, ch, m);
        Muls(x, x, scale, m);
        row_quant::RoundBF16(x, m);
        Muls(x, x, weight, m);
        if constexpr (!first) {
            LoadAlign(sum, values + 64 * v);
            Add(x, sum, x, m);
        }
        StoreAlign(values + 64 * v, x, m);
    }
}

using namespace AscendC::Reg;
// 用加权结果的峰值计算比例，把 INT8 行和比例写入同一回传包。
__simd_callee__ inline void StorePeerCodes(__ubuf__ float* values, __ubuf__ int8_t* packet, RegTensor<float>& peak,
                                           MaskReg& m)
{
    RegTensor<float> sf, divisor, one;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    ReduceMax(peak, peak, m);
    Duplicate(peak, peak, m);
    // The NPU scalar division by 127 uses this rounded FP32 reciprocal.
    Muls(sf, peak, 1.0f / 127.0f, m);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(reinterpret_cast<__ubuf__ float*>(packet + 3840), sf, m);
    Maxs(divisor, sf, 1.0e-30f, m);
    Duplicate(one, 1.0f);
    RegTensor<float> reciprocal, minus;
    Div(reciprocal, one, divisor, m);
    Muls(minus, divisor, -1.0f, m);
#pragma unroll 4
    for (uint16_t v = 0; v < 3840 / 64; ++v) {
        RegTensor<float> x, ratio;
        RegTensor<int32_t> code;
        LoadAlign(x, values + 64 * v);
        Mul(ratio, x, reciprocal, m);
        MulAddDst(x, ratio, minus, m);
        MulAddDst(ratio, x, reciprocal, m);
        Cast<int32_t, float, row_quant::toInteger>(code, ratio, m);
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(packet + 64 * v, reinterpret_cast<RegTensor<int8_t>&>(code), m);
    }
}
// 对本卡多个专家合并后的贡献做一次行量化，生成目标 token 的回传包。
__simd_vf__ inline void EncodePeer(__ubuf__ float* values, __ubuf__ int8_t* packet)
{
    using namespace AscendC::Reg;
    auto m = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> peak;
    Duplicate(peak, 0.0f);
    for (uint16_t v = 0; v < 3840 / 64; ++v) {
        RegTensor<float> x;
        LoadAlign(x, values + 64 * v);
        Abs(x, x, m);
        Max(peak, peak, x, m);
    }
    StorePeerCodes(values, packet, peak, m);
}

// 对仅命中一个本地专家的 token 直接加权并编码，省去多专家归并。
__simd_vf__ inline void SinglePeer(__ubuf__ int32_t* dots, __ubuf__ float* ch, __ubuf__ float* values,
                                   __ubuf__ int8_t* packet, float scale, float weight)
{
    using namespace AscendC::Reg;
    auto m = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> peak;
    Duplicate(peak, 0.0f);
#pragma unroll 4
    for (uint16_t j = 0; j < 60; ++j) {
        RegTensor<int32_t> d;
        RegTensor<float> x, c, mag;
        LoadAlign(d, dots + 64 * j);
        LoadAlign(c, ch + 64 * j);
        Cast<float, int32_t, row_quant::toFloat>(x, d, m);
        Mul(x, x, c, m);
        Muls(x, x, scale, m);
        row_quant::RoundBF16(x, m);
        Muls(x, x, weight, m);
        StoreAlign(values + 64 * j, x, m);
        Abs(mag, x, m);
        Max(peak, peak, mag, m);
    }
    StorePeerCodes(values, packet, peak, m);
}

// kind=0: pool all return packets; kind=1: early singleton packets owned by
// this expert; kind=2: the deferred multi-expert packets after the local join.
// 按源卡组织回传，允许单命中行先发送，多命中行等本卡各专家结果齐备后发送。
template <int bs, int kind = 0>
__aicore__ inline void SendPeerRows(__gm__ uint8_t* base, Wire w, __gm__ int32_t* map, __gm__ int32_t* dots,
                                    __gm__ float* coeffs, __gm__ float* scales, int rows, int lane, int start = 0,
                                    int lanes = 56, int owner = 0)
{
    constexpr int width = 3840, slots = bs * 8, nt = 16 * slots;
    constexpr int stride = bs * width + slots * 8 + ((bs + 7) / 8) * 32;
    LocalTensor<int32_t> d(TPosition::VECCALC, 0, width);
    LocalTensor<float> c(TPosition::VECCALC, 16384, width);
    LocalTensor<float> val(TPosition::VECCALC, 32768, width);
    LocalTensor<int8_t> packet(TPosition::VECCALC, 49152, width + 32);
    auto* dp = reinterpret_cast<__ubuf__ int32_t*>(d.GetPhyAddr());
    auto* cp = reinterpret_cast<__ubuf__ float*>(c.GetPhyAddr());
    auto* vp = reinterpret_cast<__ubuf__ float*>(val.GetPhyAddr());
    auto* pp = reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr());
    int prev = -1;
    for (int row = start + lane; row < rows; row += lanes) {
        int desc = ReadGmBypassDCache(map + row);
        int item = desc & 4095, tok = item / 8, src = tok / bs, slot = item % 8;
        unsigned int mask = (static_cast<unsigned int>(desc) >> 12) & 255U;
        if constexpr (kind == 1) {
            if (!mask || (mask & (mask - 1))) continue;
        }
        if constexpr (kind == 2) {
            if (!(mask & (mask - 1))) continue;
        }
        if constexpr (bs > 1)
            if (mask & ((1U << slot) - 1U)) continue;
        auto* ids = reinterpret_cast<__gm__ int32_t*>(base + w.Inbox() + src * stride + bs * width) + (tok % bs) * 8;
        auto* weights = reinterpret_cast<__gm__ float*>(ids + slots);
        if (bs > 1 && !(mask & (mask - 1))) {
            const int e = desc >> 20;
            GlobalTensor<int32_t> gd;
            gd.SetGlobalBuffer(dots + row * width);
            DataCopy(d, gd, width);
            if (prev != e) {
                GlobalTensor<float> gc;
                gc.SetGlobalBuffer(coeffs + e * width);
                DataCopy(c, gc, width);
                prev = e;
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            SinglePeer(dp, cp, vp, pp, scales[row], __builtin_bit_cast(float, map[2 * nt + row]));
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        } else {
            int hit[8], order[8], count = 0, leader = -1;
            for (int j = 0; j < 8; ++j) {
                if constexpr (bs > 1)
                    if (!(mask & (1U << j))) continue;
                int id = ReadGmBypassDCache(ids + j) - w.rank * 24;
                if (id < 0 || id >= 24) continue;
                if (leader < 0) leader = j;
                int k = count++;
                for (; k > 0 && hit[k - 1] > id; --k) {
                    hit[k] = hit[k - 1];
                    order[k] = order[k - 1];
                }
                hit[k] = id;
                order[k] = j;
            }
            if (leader != slot) continue;
            for (int k = 0; k < count; ++k) {
                const int srcRow = count == 1 ? row : ReadGmBypassDCache(map + nt + tok * 8 + order[k]);
                GlobalTensor<int32_t> gd;
                gd.SetGlobalBuffer(dots + srcRow * width);
                GlobalTensor<float> gc;
                gc.SetGlobalBuffer(coeffs + hit[k] * width);
                DataCopy(d, gd, width);
                if (prev != hit[k]) {
                    DataCopy(c, gc, width);
                    prev = hit[k];
                }
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                const uint32_t su = ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(scales + srcRow));
                const float s = __builtin_bit_cast(float, su);
                const uint32_t pu = ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(weights + order[k]));
                const float p = __builtin_bit_cast(float, pu);
                if (k == 0)
                    WeightedFC2<true>(dp, cp, vp, s, p);
                else
                    WeightedFC2<false>(dp, cp, vp, s, p);
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
            }
            EncodePeer(vp, pp);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        auto* remote = src == w.rank ? base : reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, src));
        GlobalTensor<int8_t> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(remote + w.Return()) + (item % slots) * (width + 32));
        out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(out, packet, {1U, width + 4U, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }
}

// Packets have already been weighted and quantized once per destination rank.
// 在源卡按固定卡序反量化并累加各目标卡的加权结果。
__simd_vf__ inline void FoldPeers(__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* dst, int count, int width)
{
    using namespace AscendC::Reg;
    auto m = CreateMask<float, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ float*>(codes + 8 * width);
    RegTensor<uint32_t> exponent;
    Duplicate(exponent, 0x4b000080U);
    for (uint16_t v = 0; v < width / 64; ++v) {
        RegTensor<float> sum;
        Duplicate(sum, 0.0f);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s >= count) continue;
            RegTensor<float> scale;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, meta + 8 * s);
            RegTensor<int8_t> q;
            RegTensor<uint32_t> u;
            RegTensor<float> x;
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(q, codes + s * width + 64 * v);
            Xor(u, reinterpret_cast<RegTensor<uint32_t>&>(q), exponent, m);
            Adds(x, reinterpret_cast<RegTensor<float>&>(u), -8388736.0f, m);
            Mul(x, x, scale, m);
            Add(sum, sum, x, m);
        }
        RegTensor<bfloat16_t> bf;
        Cast<bfloat16_t, float, row_quant::toBf16>(bf, sum, m);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + 64 * v, bf, m);
    }
}
#endif

// 按 token 和通道分配短包规约任务，将各卡的贡献合成为最终输出。
template <typename Id>
__aicore__ inline void CombinePackets(__gm__ uint8_t* base, __gm__ Id* ids, __gm__ bfloat16_t* y, Wire w,
                                      int block LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    const int bs = w.slots / 8;
    const int notify = block < 15 ? MegaMoeUrma::PeerForOwner(w.rank, block) : -1;
    if (notify >= 0) {
        LIQUID_TRACE_SCOPE(TraceStage::Return, block);
        LocalTensor<uint64_t> sig(TPosition::VECCALC, 0, 4);
        LIQUID_TRACE_MARK(2);
        LIQUID_TRACE_MARK(3);
        LIQUID_TRACE_MARK(4);
        if (bs > 1)
            DirectEpoch(base, w.rank, notify);
        else
            PeerHandshake(base, w.rank, notify, sig);
    }
    SyncAll<true>();
    LIQUID_TRACE_SCOPE(TraceStage::Combine, block);
    // Cover every token with the 56 AIVs, including the last partial group.
    const int shards = bs == 1 ? 8 : (bs <= blocks / 5 ? 5 : blocks / bs);
    const int token = block / shards, shard = block % shards;

    if (token < bs) {
        const int vectors = w.width / 64, col = shard * vectors / shards * 64;
        const int n = (shard + 1) * vectors / shards * 64 - col;
        LocalTensor<int8_t> row(TPosition::VECCALC, 0, 8 * n + metaBytes);
        auto meta = row[8 * n].ReinterpretCast<float>();
        LocalTensor<bfloat16_t> out(TPosition::VECCALC, 8 * n + metaBytes, n);
        auto* inbox = base + w.Return();
        int peers[8], slots[8], count = 0;
        for (int s = 0; s < 8; ++s) {
            Id id = ids[8 * token + s];
            if (id < 0 || id >= 384) continue;
            int peer = id / 24, j = 0;
            while (j < count && peers[j] < peer) ++j;
            if (j < count && peers[j] == peer) continue;
            for (int k = count; k > j; --k) {
                peers[k] = peers[k - 1];
                slots[k] = slots[k - 1];
            }
            peers[j] = peer;
            slots[j] = s;
            ++count;
        }
        for (int s = 0; s < count; ++s) {
            auto* packet = inbox + (8 * token + slots[s]) * (w.width + 32);
            GlobalTensor<int8_t> codes;
            GlobalTensor<float> ratio;
            codes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packet + col));
            ratio.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(packet + w.width));
            codes.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            ratio.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(row[s * n], codes, n);
            DataCopyPad(meta[s * 8], ratio, {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0.0f});
        }
        SetFlag<HardEvent::MTE2_V>(1);
        WaitFlag<HardEvent::MTE2_V>(1);
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(row.GetPhyAddr());
        auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
        FoldPeers(q, dst, count, n);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        GlobalTensor<bfloat16_t> gy;
        gy.SetGlobalBuffer(y + token * w.width + col);
        DataCopy(gy, out, n);
    }

#endif
}

}  // namespace liquid256

namespace liquid256::gmm {
#ifdef __DAV_C310_VEC__
// 将本核负责的 FC1 结果转换为门控激活和 FC2 所需的量化行。
__aicore__ inline void OwnerActivation(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* sx,
                                       __gm__ float* smooth, __gm__ int8_t* q, __gm__ float* sf, int e, int begin,
                                       int end)
{
    constexpr int I = 1280, H = 3840, chunk = 6;
    LocalTensor<int32_t> dx(TPosition::VECCALC, 0, chunk * 2 * I);
    LocalTensor<float> co(TPosition::VECCALC, 65536, 2 * I);
    LocalTensor<float> sm(TPosition::VECCALC, 77824, I);
    LocalTensor<float> temp(TPosition::VECCALC, 86016, I);
    LocalTensor<int8_t> out(TPosition::VECCALC, 94208, chunk * I);
    LocalTensor<float> ratios(TPosition::VECCALC, 106496, chunk * 8);
    GlobalTensor<int32_t> d;
    d.SetGlobalBuffer(dot);
    GlobalTensor<float> cs, ss, fs;
    cs.SetGlobalBuffer(channels + e * 2 * I);
    ss.SetGlobalBuffer(smooth);
    fs.SetGlobalBuffer(sf);
    GlobalTensor<int8_t> qo;
    qo.SetGlobalBuffer(q);
    DataCopy(co, cs, 2 * I);
    DataCopy(sm, ss, I);
    for (int row = begin; row < end; row += chunk) {
        const uint16_t count = end - row < chunk ? end - row : chunk;
        DataCopy(dx, d[row * H], DataCopyParams{count, 2 * I * 4 / 32, (H - 2 * I) * 4 / 32, 0});
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        for (int j = 0; j < count; ++j) {
            row_quant::ProjectRow<Activation, true>(
                reinterpret_cast<__ubuf__ int32_t*>(dx.GetPhyAddr()) + j * 2 * I,
                reinterpret_cast<__ubuf__ float*>(co.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(sm.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(temp.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()) + j * I,
                reinterpret_cast<__ubuf__ float*>(ratios.GetPhyAddr()) + j * 8, sx[row + j], I / 64);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(qo[row * I], out, count * I);
        DataCopyPad(fs[row], ratios, {count, 4U, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
}
#endif

// 在短批逐专家路径中协调两层投影、激活处理和回传任务。
template <int bs, int banks>
__aicore__ inline void OwnerBody(__gm__ int8_t* x, __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ int64_t* ends,
                                 __gm__ int32_t* dot, __gm__ float* c1, __gm__ float* sx, __gm__ int32_t* experts,
                                 __gm__ float* smooth, __gm__ int8_t* qa, __gm__ float* sa, __gm__ uint8_t* w2,
                                 __gm__ uint8_t* p2, __gm__ uint8_t* base, Wire w, __gm__ int32_t* map,
                                 __gm__ float* c2 LIQUID_TRACE_PARAM)
{
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    const int e = get_block_idx();
    if (e >= 24) return;
    const int begin = e ? ends[e - 1] : 0, end = ends[e];
    if (end == begin) return;
    Projection up{x, w1, p1, 2560, 3840, 3840, 0}, dn{qa, w2, p2, 3840, 1280, 3840, 0};
    uint32_t seq = 0;
    OpenRing<banks, false>();
    {
#ifdef __DAV_C310_CUBE__
        LIQUID_TRACE_SCOPE(TraceStage::Gmm1, e);
#else
        LIQUID_TRACE_SCOPE(TraceStage::Gmm1, 28 + e * 2 + get_subblockid());
#endif
        for (int row = begin; row < end; row += 256)
            for (int c = 0; c < 10; ++c)
                IssueColumn<banks, false>(up, ends, dot, e, c, row, end - row > 256 ? 256 : end - row, seq, 0, true);
#ifdef __DAV_C310_VEC__
        FinishWeights<banks, false>(0, seq);
#endif
    }
    CloseRing<banks, false>();
#ifdef __DAV_C310_CUBE__
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, 14));
#else
    if (get_subblockid() == 1) {
        LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, e);
        asc_sync_intra_wait(PIPE_MTE2, 14);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
        OwnerActivation(dot, c1, sx, smooth, qa, sa, e, begin, end);
        asc_sync_intra_arrive(PIPE_MTE3, 14);
    }
#endif
    seq = 0;
    OpenRing<banks, false>();
#ifdef __DAV_C310_CUBE__
    asc_sync_intra_wait(PIPE_MTE2, PeerFlag(1, 14));
    LIQUID_TRACE_SCOPE(TraceStage::Gmm2, e);
#else
    LIQUID_TRACE_SCOPE(TraceStage::Gmm2, 28 + e * 2 + get_subblockid());
#endif
    for (int row = begin; row < end; row += 256)
        for (int c = 0; c < 15; ++c)
            IssueColumn<banks, false>(dn, ends, dot, e, c, row, end - row > 256 ? 256 : end - row, seq, 0, true);
#ifdef __DAV_C310_VEC__
    FinishWeights<banks, false>(0, seq);
#endif
    CloseRing<banks, false>();
#ifdef __DAV_C310_CUBE__
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, 14));
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, 14));
#else
    asc_sync_intra_wait(PIPE_MTE2, 14);
    SetFlag<HardEvent::MTE2_S>(6);
    WaitFlag<HardEvent::MTE2_S>(6);
    SendPeerRows<bs, 1>(base, w, map, dot, c2, sa, end, get_subblockid(), begin, 2, e);
    SetFlag<HardEvent::MTE3_S>(6);
    WaitFlag<HardEvent::MTE3_S>(6);
#endif

#endif
}

// 组织短批分发、接收端建表、专家计算和卡内加权归并，返回后按卡序规约。
template <int bs, typename Id>
__schedmode__(1) __global__ __aicore__
    void LiquidRouteShortPeerFold(__gm__ int8_t* rx, __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ int64_t* ends,
                                  __gm__ int32_t* dot, __gm__ float* c1, __gm__ float* sx, __gm__ int32_t* experts,
                                  __gm__ float* smooth, __gm__ int8_t* qa, __gm__ float* sa, __gm__ int32_t* completion,
                                  __gm__ uint8_t* base, __gm__ int8_t* input, __gm__ float* inputScale,
                                  __gm__ int32_t* stats, __gm__ int32_t* map, __gm__ uint8_t* w2, __gm__ uint8_t* p2,
                                  __gm__ float* c2, __gm__ Id* ids, __gm__ float* weights, __gm__ bfloat16_t* out,
                                  Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    asc_init();
#ifdef __DAV_C310_VEC__
    StageToken<bs>(base, ids, input, inputScale, ends, map, experts, stats, rx, sx, w,
                   get_block_idx() * 2 + get_subblockid(), w1, p1, weights LIQUID_TRACE_ARG);
#endif
#ifdef __DAV_C310_CUBE__
    if constexpr (bs > 1) {
        // The activation slice of L1 is unused until the vector ranks have
        // exchanged IDs. Fetch a bounded FC1 prefix within this timed kernel.
        auto* scratch = reinterpret_cast<__cbuf__ uint8_t*>(5 * tileBytes);
        for (int j = get_block_idx() >= 8 ? 5 : 0; j < 15; j += 5) {
            const int tileId = get_block_idx() * 15 + j;
            asc_copy_gm2l1_align(scratch, w1 + tileId * 32768, 1, 5 * 32768, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
            asc_copy_gm2l1_align(scratch, p1 + tileId * 2048, 1, 5 * 2048, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
        }
        SetFlag<HardEvent::MTE2_S>(7);
        WaitFlag<HardEvent::MTE2_S>(7);
    }
#endif
    AscendC::SyncAll<false>();
    // Use the current launch's completed local histogram. All local lanes
    // choose the same projection/return protocol even when peer ranks differ.
    bool owned = false;
    if constexpr (bs >= 10) {
        int begin = 0, active = 0, peak = 0;
#pragma unroll 4
        for (int e = 0; e < 24; ++e) {
            int end = static_cast<int>(ends[e]), n = end - begin;
            active += (n != 0);
            peak = n > peak ? n : peak;
            begin = end;
        }
        // Two local AIVs handle at most four rows each on the expert path.
        // Use all 28 Cubes and all 56 AIVs when too few experts are occupied,
        // or when one owns more than twice a full-occupancy mean.
        owned = active >= 22 && peak <= 8 && peak * 24 <= 2 * begin;
    }
    if (owned) {
        OwnerBody<bs, 5>(rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa, w2, p2, base, w, map,
                         c2 LIQUID_TRACE_ARG);
        AscendC::SyncAll<false>();
    } else {
        ShortBody<3840, 1280, (bs > 1 ? 5 : 3), true>(rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa,
                                                      completion, w2, p2, c2, rx, sx, map, 24 LIQUID_TRACE_ARG);
    }
#ifdef __DAV_C310_VEC__
    const int physical = 2 * get_block_idx() + get_subblockid();
    if (owned)
        SendPeerRows<bs, 2>(base, w, map, dot, c2, sa, ends[23], physical);
    else
        SendPeerRows<bs, 0>(base, w, map, dot, c2, sa, ends[23], physical);
    // All local return writes must precede the peer-ready handshake.
    SetFlag<HardEvent::MTE3_S>(1);
    WaitFlag<HardEvent::MTE3_S>(1);
    SyncAll<true>();
    CombinePackets(base, ids, out, w, physical LIQUID_TRACE_ARG);
#endif
#endif
}
// 根据实际短批大小选择设备模板，确保只处理有效 token。
extern "C" void liquid_short_forward(void* stream, int8_t* rx, uint8_t* w1, uint8_t* p1, int64_t* ends, int32_t* dot,
                                     float* c1, float* sx, int32_t* experts, float* smooth, int8_t* qa, float* sa,
                                     int32_t* completion, uint8_t* base, int8_t* input, float* inputScale,
                                     int32_t* stats, int32_t* map, uint8_t* w2, uint8_t* p2, float* c2, void* ids,
                                     float* weights, bfloat16_t* out, int rank, int slots, int capacity,
                                     int bytes LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, 3840, 24, capacity};
#define SHORT_LAUNCH(B, T)                                                                                           \
    LiquidRouteShortPeerFold<B, T><<<28, nullptr, stream>>>(                                                         \
        rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa, completion, base, input, inputScale, stats, map, w2, \
        p2, c2, reinterpret_cast<T*>(ids), weights, out, w LIQUID_TRACE_ARG)
    // Each specialization retains its real batch size: padded tokens are
    // neither communicated nor counted. The public plan validates the bounds.
#define SHORT_BS(B)                   \
    case (B) * 8:                     \
        if (bytes == 8) {             \
            SHORT_LAUNCH(B, int64_t); \
        } else {                      \
            SHORT_LAUNCH(B, int32_t); \
        }                             \
        break
    switch (slots) {
        SHORT_BS(1);
        SHORT_BS(2);
        SHORT_BS(3);
        SHORT_BS(4);
        SHORT_BS(5);
        SHORT_BS(6);
        SHORT_BS(7);
        SHORT_BS(8);
        SHORT_BS(9);
        SHORT_BS(10);
        SHORT_BS(11);
        SHORT_BS(12);
        SHORT_BS(13);
        SHORT_BS(14);
        SHORT_BS(15);
        SHORT_BS(16);
    }
#undef SHORT_BS
#undef SHORT_LAUNCH
}

}  // namespace liquid256::gmm
