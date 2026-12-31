// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <simt_api/device_functions.h>
#include <simt_api/device_sync_functions.h>
#include "layout.hpp"

namespace MegaMoeLiquid {
using namespace AscendC;
constexpr uint32_t threads = 256;

#ifdef __DAV_C310_VEC__
__simt_callee__ inline uint32_t FloatBits(float value) {
    union { float f; uint32_t u; } bits;
    bits.f = value;
    return bits.u;
}
__simt_callee__ inline float BitsFloat(uint32_t value) {
    union { float f; uint32_t u; } bits;
    bits.u = value;
    return bits.f;
}
__simt_callee__ inline uint32_t Fp4(float value) {
    const float v = Simt::Abs(value);
    // E2M1 midpoints; ties choose the even low-three-bit code.
    uint32_t code = (v > 0.25f) + (v >= 0.75f) + (v > 1.25f) + (v >= 1.75f) +
                    (v > 2.5f) + (v >= 3.5f) + (v > 5.0f);
    return code | (code ? ((FloatBits(value) >> 28) & 8) : 0);
}

// INT8 input uses one FP32 scale per token. Match golden's BF16 front-end
// and FWHT normalization before extracting MXFP4 exponents.
template <typename Index, uint32_t Rotate, uint32_t InputThreads = threads>
__simt_vf__ __aicore__ LAUNCH_BOUND(InputThreads) inline void Input(
    __gm__ const int8_t* x, __gm__ const float* xScale, __gm__ const Index* ids, __gm__ uint8_t* wire,
    uint64_t inputOffset, uint64_t routeOffset, uint32_t bs, uint32_t h, uint32_t topk,
    uint32_t worker, uint32_t workers) {
    const uint32_t tid = Simt::GetThreadIdx<0>(), lane = tid % 32;
    constexpr uint32_t parts = Rotate / 32;
    constexpr float factor = Rotate == 256 ? 0.0625f : Rotate == 128 ? 0.08837890625f :
                             Rotate == 64 ? 0.125f : 0.1767578125f;
    for (uint32_t block = worker * (InputThreads / 32) + tid / 32;
         block < bs * h / Rotate; block += workers * (InputThreads / 32)) {
        const uint32_t row = block / (h / Rotate), column = block % (h / Rotate) * Rotate;
        float v[parts];
#pragma unroll
        for (uint32_t p = 0; p < parts; ++p)
            v[p] = float(Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(
                float(x[block * Rotate + p * 32 + lane]) * xScale[row]));
#pragma unroll
        for (uint32_t distance = 1; distance < 32; distance *= 2) {
#pragma unroll
            for (uint32_t p = 0; p < parts; ++p) {
                float peer = Simt::WarpShflXorSync(v[p], distance);
                v[p] = (lane & distance) ? peer - v[p] : v[p] + peer;
            }
        }
#pragma unroll
        for (uint32_t distance = 1; distance < parts; distance *= 2) {
#pragma unroll
            for (uint32_t p = 0; p < parts; ++p) {
                if ((p & distance) == 0) {
                    float a = v[p], b = v[p + distance];
                    v[p] = a + b; v[p + distance] = a - b;
                }
            }
        }
        auto* q = wire + inputOffset + uint64_t(row) * (h / 2 + h / 32);
        auto* sf = q + h / 2;
#pragma unroll
        for (uint32_t p = 0; p < parts; ++p) {
            v[p] = float(Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(v[p] * factor));
            float maximum = Simt::WarpReduceMaxSync(Simt::Abs(v[p]));
            uint32_t exponent = (FloatBits(maximum) >> 23) & 255;
            uint32_t scale = exponent > 2 ? exponent - 2 : 0;
            float inverse = scale == 254 ? BitsFloat(0x00400000) : BitsFloat((254 - scale) << 23);
            uint32_t code = Fp4(v[p] * inverse);
            uint32_t next = Simt::WarpShflDownSync(code, 1);
            if ((lane & 1) == 0) q[(column + p * 32 + lane) / 2] = code | (next << 4);
            if (lane == 0) sf[column / 32 + p] = scale;
        }
    }
    auto* outIds = reinterpret_cast<__gm__ int32_t*>(wire + routeOffset);
    for (uint32_t j = worker * InputThreads + tid; j < bs * topk; j += workers * InputThreads)
        outIds[j] = static_cast<int32_t>(ids[j]);
    Simt::ThreadFence();
}

// Split each expert's stable source-major scan across up to sixteen warps.
// The separate prefix pass preserves row order without contended atomics.
template <bool Map>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Routes(
    __gm__ const int32_t* ids, __gm__ int32_t* partialCounts, __gm__ const int32_t* partialStarts,
    __gm__ int32_t* identities, __gm__ int32_t* expertIds,
    uint32_t bs, uint32_t capacity, uint32_t k, uint32_t experts, uint32_t rank, uint32_t world,
    uint32_t chunks, uint32_t worker, uint32_t workers) {
    const uint32_t tid = Simt::GetThreadIdx<0>(), lane = tid % 32;
    const uint32_t span = ((world * bs * k + 31) / 32 + chunks - 1) / chunks * 32;
    for (uint32_t job = worker * 8 + tid / 32; job < experts * chunks; job += workers * 8) {
        const uint32_t e = job / chunks, first = (job % chunks) * span;
        uint32_t count = 0;
        for (uint32_t base = first; base < first + span && base < world * bs * k; base += 32) {
            const uint32_t j = base + lane;
            bool match = j < world * bs * k && ids[j] == int32_t(rank * experts + e);
            uint32_t mask = Simt::WarpBallotSync(match);
            if constexpr (Map) {
                if (match) {
                    const uint32_t row = partialStarts[job] + count + Simt::Popc(mask & ((1U << lane) - 1));
                    identities[row] = (j / (bs * k)) * capacity * k + j % (bs * k);
                    expertIds[row] = e;
                }
            }
            count += Simt::Popc(mask);
        }
        if constexpr (!Map) {
            if (lane == 0) partialCounts[job] = count;
        }
    }
    Simt::ThreadFence();
}

// The compact list preserves input order. A warp still owns one expert and
// one chunk, but never scans another rank's routes. Each key contains the
// local expert (low six bits) and the original offset within the chunk.
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void MapLocal(
    __gm__ const uint32_t* packed,__gm__ const int32_t* partialStarts,__gm__ int32_t* identities,
    __gm__ int32_t* expertIds,uint32_t bs,uint32_t capacity,uint32_t k,uint32_t experts,uint32_t world,
    uint32_t chunks,uint32_t worker,uint32_t workers
#ifdef DEEPEP_LIQUID_LOCAL_A2
    ,__gm__ int32_t* inverse=nullptr
#endif
    ){
    const uint32_t tid=Simt::GetThreadIdx<0>(),lane=tid%32;
    const uint32_t slots=bs*k,span=((world*slots+31)/32+chunks-1)/chunks*32;
    for(uint32_t job=worker*8+tid/32;job<experts*chunks;job+=workers*8){
        uint32_t e=job/chunks,ch=job%chunks,seen=0;auto* header=packed+ch*4112;
        uint32_t valid=header[0],first=partialStarts[job];
        for(uint32_t off=0;off<valid;off+=32){
            const uint32_t at=off+lane,key=at<valid?header[16+at]:63U;
            const bool hit=(key&63U)==e;uint32_t mask=Simt::WarpBallotSync(hit);
            if(hit){
                uint32_t j=ch*span+(key>>6),row=first+seen+Simt::Popc(mask&((1U<<lane)-1));
#ifdef DEEPEP_LIQUID_LOCAL_A2
                const uint32_t physical=(j/slots)*capacity*k+j%slots;
                identities[row]=physical;expertIds[row]=e;if(inverse)inverse[physical]=row;
#else
                identities[row]=(j/slots)*capacity*k+j%slots;expertIds[row]=e;
#endif
            }
            seen+=Simt::Popc(mask);
        }
    }
    Simt::ThreadFence();
}

__simt_callee__ inline uint32_t WarpSum(uint32_t value) {
#pragma unroll
    for (uint32_t distance = 1; distance < 32; distance *= 2)
        value += Simt::WarpShflXorSync(value, distance);
    return value;
}

// One BS1 histogram covers all 128 source slots. Its stable compact list and
// bins stay in this AIV's UB until the complete local directory is written.
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Finish128(__ubuf__ uint16_t* bins,
    __ubuf__ uint32_t* keys,__gm__ int32_t* counts,__gm__ int32_t* starts,__gm__ int32_t* identities,
    __gm__ int32_t* expertIds,__gm__ int32_t* stats,uint32_t experts,uint32_t capacity,__gm__ int32_t* inverse){
    const uint32_t tid=Simt::GetThreadIdx<0>(),lane=tid%32;
    const uint32_t valid=*reinterpret_cast<__ubuf__ uint32_t*>(bins+128);
    for(uint32_t e=tid/32;e<experts;e+=threads/32){
        uint32_t n=lane<e ? bins[lane] : 0;
        if(lane+32<e) n+=bins[lane+32];
        const uint32_t base=WarpSum(n), count=bins[e];
        if(!lane){ counts[e]=count;starts[e]=base;if(e+1==experts)starts[e+1]=base+count;if(stats)stats[e]+=count; }
        uint32_t seen=0;
        for(uint32_t off=0;off<valid;off+=32){
            const uint32_t key=off+lane<valid ? keys[off+lane] : 63U;
            const bool hit=(key&63U)==e; const uint32_t mask=Simt::WarpBallotSync(hit);
            if(hit){ const uint32_t j=key>>6,row=base+seen+Simt::Popc(mask&((1U<<lane)-1));
                const uint32_t id=(j/8)*capacity*8+j%8;
                identities[row]=id;expertIds[row]=e;
                if(inverse)inverse[id]=row;
            }
            seen+=Simt::Popc(mask);
        }
    }
    Simt::ThreadFence();
}

// For S2 BS1 there are exactly four warp ballots per expert. Keep them
// through prefix reduction so emitting stable IDs does not scan GM twice.
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Route128Ballots(__gm__ const int32_t* ids,
    __gm__ int32_t* counts,__gm__ int32_t* starts,__gm__ int32_t* identities,__gm__ int32_t* expertIds,
    __gm__ int32_t* stats,uint32_t rank,uint32_t capacity,uint32_t worker){
    const uint32_t t=Simt::GetThreadIdx<0>(),lane=t%32,e=worker*8+t/32;
    uint32_t before=0,hit[4];
#pragma unroll
    for(uint32_t part=0;part<4;++part){
        const uint32_t local=uint32_t(ids[part*32+lane])-rank*40;
        before+=local<e;
        hit[part]=Simt::WarpBallotSync(local==e);
    }
    const uint32_t first=WarpSum(before),bit=1U<<lane;
    uint32_t count=0;
#pragma unroll
    for(uint32_t part=0;part<4;++part){
        if(hit[part]&bit){
            const uint32_t slot=part*32+lane,row=first+count+Simt::Popc(hit[part]&(bit-1));
            identities[row]=(slot/8)*capacity*8+slot%8;expertIds[row]=e;
        }
        count+=Simt::Popc(hit[part]);
    }
    if(!lane){counts[e]=count;starts[e]=first;if(e==39)starts[40]=first+count;if(stats)stats[e]+=count;}
    Simt::ThreadFence();
}

template<bool Histogram>
__simt_callee__ inline uint32_t PartialCount(__gm__ const int32_t* counts,uint32_t e,uint32_t chunk,
    uint32_t experts,uint32_t chunks){
    if constexpr(Histogram) return reinterpret_cast<__gm__ const uint16_t*>(counts)[chunk*((experts+15)/16*16)+e];
    else return counts[e*chunks+chunk];
}
template<bool Histogram>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RoutePrefixes(
    __gm__ const int32_t* partialCounts, __gm__ int32_t* partialStarts,
    __gm__ int32_t* counts, __gm__ int32_t* starts, __gm__ int32_t* stats,
    uint32_t experts, uint32_t chunks, uint32_t worker, uint32_t workers) {
    const uint32_t tid = Simt::GetThreadIdx<0>(), lane = tid % 32;
    for (uint32_t e = worker * 8 + tid / 32; e < experts; e += workers * 8) {
        uint32_t previous = 0;
        for (uint32_t j = lane; j < e * chunks; j += 32)
            previous += PartialCount<Histogram>(partialCounts,j/chunks,j%chunks,experts,chunks);
        previous = WarpSum(previous);
        uint32_t count = WarpSum(lane < chunks ? PartialCount<Histogram>(partialCounts,e,lane,experts,chunks) : 0U);
        if (lane < chunks) {
            uint32_t offset = previous;
            for (uint32_t j = 0; j < lane; ++j) offset += PartialCount<Histogram>(partialCounts,e,j,experts,chunks);
            partialStarts[e * chunks + lane] = offset;
        }
        if (lane == 0) {
            counts[e] = count;
            starts[e] = previous;
            if (e + 1 == experts) starts[e + 1] = previous + count;
            if (stats != nullptr) stats[e] += count;
        }
    }
    Simt::ThreadFence();
}

__simt_callee__ inline float RowScale(float maximum) {
    float approx = maximum / 127.0f;
    return Simt::Fma(Simt::Fma(-approx, 127.0f, maximum), 1.0f / 127.0f, approx);
}
__simt_callee__ inline int8_t RowCode(float value, float scale) {
    float reciprocal = 1.0f / scale, ratio = value * reciprocal;
    float remainder = Simt::Fma(-ratio, scale, value);
    return static_cast<int8_t>(Simt::Max(-127.0f, Simt::Min(127.0f,
        Simt::Rint(Simt::Fma(remainder, reciprocal, ratio)))));
}
template <bool Activation>
__simt_callee__ inline float Value(__gm__ const bfloat16_t* y1, __gm__ const int32_t* dot,
    __gm__ const float* smooth, __gm__ const float* channels, float scale, uint32_t row, uint32_t col,
    uint32_t expert, uint32_t width, uint32_t paddedH) {
    float value;
    if constexpr (Activation) {
        float gate = float(y1[uint64_t(row) * width * 2 + col]);
        float up = float(y1[uint64_t(row) * width * 2 + width + col]);
        float z = -gate;
        value = gate * (1.0f / (1.0f + Simt::Exp(z))) * up;
    } else {
        value = (float(dot[uint64_t(row) * paddedH + col]) * channels[uint64_t(expert) * paddedH + col]) * scale;
    }
    value = float(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(value));
    return Activation ? value * smooth[col] : value;
}
template <bool Activation, bool CacheValues = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Quant(
    __gm__ const bfloat16_t* y1, __gm__ int32_t* dot, __gm__ const float* smooth,
    __gm__ const float* channels, __gm__ const float* inScales, __gm__ const int32_t* experts,
    __gm__ int8_t* codes, __gm__ float* scales, uint32_t rows, uint32_t width, uint32_t stride, uint32_t paddedH,
    uint32_t worker, uint32_t workers) {
    const uint32_t tid = Simt::GetThreadIdx<0>(), lane = tid % 32;
    for (uint32_t row = worker * 8 + tid / 32; row < rows; row += workers * 8) {
        uint32_t expert = experts[row];
        float inputScale = Activation ? 1.0f : inScales[row];
        float maximum = 0.0f;
        auto* values = reinterpret_cast<__gm__ float*>(dot) + uint64_t(row) * paddedH;
        for (uint32_t col = lane; col < width; col += 32) {
            float value = Value<Activation>(y1, dot, smooth, channels, inputScale,
                                            row, col, expert, width, paddedH);
            // Return quantization consumes dot only once, then keeps its FP32
            // value in the same workspace for encoding. No later stage reads dot.
            if constexpr (CacheValues) values[col] = value;
            maximum = Simt::Max(maximum, Simt::Abs(value));
        }
        float peak = Simt::WarpReduceMaxSync(maximum);
        float scale = RowScale(peak);
        if constexpr (CacheValues) Simt::ThreadFence();
        if (lane == 0) scales[row] = scale;
        for (uint32_t col = lane; col < stride; col += 32) {
            float value = 0;
            if (col < width) {
                if constexpr (CacheValues) value = values[col];
                else value = Value<Activation>(y1, dot, smooth, channels, inputScale,
                                                row, col, expert, width, paddedH);
            }
            if constexpr (Activation) {
                float inverse = scale > 1e-32f ? 127.0f / Simt::Max(peak, 1e-32f) : 0.0f;
                codes[uint64_t(row) * stride + col] = col < width ? static_cast<int8_t>(
                    Simt::Rint(Simt::Max(-127.0f,Simt::Min(127.0f,value * inverse)))) : 0;
            } else codes[uint64_t(row) * stride + col] = col < width ? RowCode(value, Simt::Max(scale,1e-30f)) : 0;
        }
    }
    Simt::ThreadFence();
}

// Keep each warp's activation values in registers across max and encode.
// The same Value/RowScale/RowCode preserve the original FP32/BF16 sequence.
template<uint32_t Width>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void QuantWarpCached(
    __gm__ const bfloat16_t* y1, __gm__ int32_t* dot, __gm__ const float* smooth,
    __gm__ const float* channels, __gm__ const float* inScales, __gm__ const int32_t* experts,
    __gm__ int8_t* codes, __gm__ float* scales, uint32_t rows, uint32_t width, uint32_t stride,
    uint32_t paddedH, uint32_t worker, uint32_t workers) {
    const uint32_t tid=Simt::GetThreadIdx<0>(),lane=tid%32;
    constexpr uint32_t Parts=Width/32;
    for(uint32_t row=worker*8+tid/32;row<rows;row+=workers*8) {
        const uint32_t expert=experts[row];
        float values[Parts], maximum=1e-12f;
#pragma unroll
        for(uint32_t part=0;part<Parts;++part) {
            const uint32_t col=part*32+lane;
            values[part]=Value<true>(y1,dot,smooth,channels,1.0f,row,col,expert,Width,paddedH);
            maximum=Simt::Max(maximum,Simt::Abs(values[part]));
        }
        const float scale=RowScale(Simt::WarpReduceMaxSync(maximum));
        if(lane==0) scales[row]=scale;
#pragma unroll
        for(uint32_t part=0;part<Parts;++part)
            codes[uint64_t(row)*stride+part*32+lane]=RowCode(values[part],scale);
        for(uint32_t col=Width+lane;col<stride;col+=32)codes[uint64_t(row)*stride+col]=0;
    }
    Simt::ThreadFence();
}

template <typename Index>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Reduce(
    __gm__ const uint8_t* wire, __gm__ const Index* ids, __gm__ const float* probs,
    __gm__ bfloat16_t* y, uint32_t bs, uint32_t h, uint32_t k, uint64_t stride, uint32_t experts,
    uint32_t worker, uint32_t workers) {
    const uint32_t tid = worker * threads + Simt::GetThreadIdx<0>();
    for (uint32_t j = tid; j < bs * h; j += workers * threads) {
        uint32_t row = j / h, col = j % h;
        float sum = 0;
        for (uint32_t slot = 0; slot < k; ++slot) {
            if (ids[row * k + slot] < 0 || ids[row * k + slot] >= experts) continue;
            auto* data = wire + uint64_t(row * k + slot) * stride;
            float scale = *reinterpret_cast<__gm__ const float*>(data + h);
            float v = float(reinterpret_cast<__gm__ const int8_t*>(data)[col]) * scale;
            sum += v * probs[row * k + slot];
        }
        y[j] = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(sum);
    }
    Simt::ThreadFence();
}
#endif
}  // namespace MegaMoeLiquid
