#pragma once

#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include "liquid_trace.hpp"

// 共享行量化、LiquidQuant权重解码、激活尾声和确定性规约基元。
// liquid_gmm.hpp在融合的静态流水线内重用这些布局和舍入规则。
//
namespace liquid256 {
using namespace AscendC;

constexpr int groupK = DEEPEP_LIQUID_GROUP_K;
static_assert(groupK == 64 || groupK == 256);
constexpr int groupsPerTile = 256 / groupK;
constexpr int threads = 256;
constexpr int blocks = 56;
constexpr int firstReadExpert = 6;
constexpr int firstRowsPerSource = 84;
// 调度路由的下半部分是返回地址，包括其源排名。
constexpr int routeBits = 16;
constexpr int routeMask = (1 << routeBits) - 1;

// 一个线程展开两个 K 值。每个乘积加上偏移量都适合一个
// 根据 checkpoint 约束，每个乘积加偏移都落在一个字节内，因此低字节不会向高字节进位。
// 拆开一个字节中的两个 INT4 值，用分组步长和偏移恢复相邻的两个 INT8 权重。
__simt_callee__ inline void DecodePair(__gm__ const uint8_t* packed, __gm__ const uint8_t* params,
                                       __gm__ uint16_t* matrix, int j, int groups)
{
    const int tile = j / 32768;
    constexpr int rowBytes = groupK == 64 ? 32 : 16;
    const int row = (j / rowBytes) % 256;
    const int group = j / (256 * (groupK / 2));
    const int meta = (group * 256 + row) * 2;
    const uint32_t byte = packed[j];
    const uint32_t codes = (byte & 15) | ((byte & 240) << 4);
    const uint32_t value = (codes * params[meta] + 257u * params[meta + 1]) ^ 0x8080u;
    const int outRow = tile / groups * 256 + row;
    auto* dst = matrix + (outRow * groups + tile % groups) * 128;
    if constexpr (groupK == 64) {
        auto* plane = reinterpret_cast<__gm__ uint8_t*>(dst) + (group % 4) * 64 + j % 32;
        plane[0] = static_cast<uint8_t>(value);
        plane[32] = static_cast<uint8_t>(value >> 8);
    } else {
        dst[(j / 4096) % 8 * 16 + j % 16] = value;
    }
}

// 按分组参数展开指定专家的压缩权重，稀疏模式跳过没有输入行的专家。
template <bool sparse>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Decode(__gm__ const uint8_t* packed,
                                                                __gm__ const uint8_t* params, __gm__ uint16_t* matrix,
                                                                __gm__ const int64_t* ends, int pairs, int groups,
                                                                int experts)
{
    const int tid = Simt::GetBlockIdx() * threads + Simt::GetThreadIdx<0>();
    // 组列表在每次图重放时都可能发生变化。空组不占用矩阵行，
    // 因此其权重跨度可以跳过，而无需压缩 ID。
    const int spans = sparse ? experts : 1;
    const int span = pairs / spans;
    for (int e = 0; e < spans; ++e) {
        if constexpr (sparse) {
            if (ends[e] == (e == 0 ? 0 : ends[e - 1])) continue;
        }
        for (int j = e * span + tid; j < (e + 1) * span; j += blocks * threads) {
            DecodePair(packed, params, matrix, j, groups);
        }
    }
}

enum Stage { Input, Activation, Return };

// 依据量化阶段读取平滑输入、SwiGLU 激活或 FC2 投影值，统一各路径的舍入位置。
template <int stage>
__simt_callee__ inline float ReadValue(__gm__ const bfloat16_t* input, __gm__ const int32_t* dot,
                                       __gm__ const float* channels, __gm__ const float* smooth, int row, int col,
                                       int width, int expert, float rowScale)
{
    if constexpr (stage == Input) {
        float x = static_cast<float>(input[row * width + col]);
        return smooth == nullptr ? x : x * smooth[col];
    } else if constexpr (stage == Activation) {
        const int gate = col / 128 * 256 + col % 128;
        const int src = row * width * 2 + gate;
        const int scale = expert * width * 2 + gate;
        const float g = static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(
            static_cast<float>(dot[src]) * rowScale * channels[scale]));
        const float u = static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(
            static_cast<float>(dot[src + 128]) * rowScale * channels[scale + 128]));
        const float z = Simt::Exp(-Simt::Abs(g));
        const float sigmoid = (g >= 0.0f ? 1.0f : z) / (1.0f + z);
        const auto act = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(g * sigmoid * u);
        return static_cast<float>(act) * smooth[col];
    } else {
        const float value = static_cast<float>(dot[row * width + col]) * rowScale * channels[expert * width + col];
        return static_cast<float>(Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(value));
    }
}

// 用行绝对最大值计算 INT8 反量化比例，并补偿除以 127 的舍入误差。
__simt_callee__ inline float RowScale(float maximum)
{
    const float approx = maximum / 127.0f;
    return Simt::Fma(Simt::Fma(-approx, 127.0f, maximum), 1.0f / 127.0f, approx);
}

// 将浮点值映射到 INT8，修正接近半整数时倒数乘法带来的舍入偏差。
__simt_callee__ inline int8_t RowCode(float value, float scale, float reciprocal)
{
    // 在RNE之前进行正确的倒数舍入，包括精确的半码关系。
    const float ratio = value * reciprocal;
    const float remainder = Simt::Fma(-ratio, scale, value);
    const float code = Simt::Rint(Simt::Fma(remainder, reciprocal, ratio));
    return static_cast<int8_t>(Simt::Max(-127.0f, Simt::Min(127.0f, code)));
}

// 按行归约绝对最大值，生成 INT8 编码及对应的 FP32 比例。
template <int stage>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Quant(
    __gm__ const bfloat16_t* input, __gm__ const int32_t* dot, __gm__ const float* channels,
    __gm__ const float* rowScales, __gm__ const int32_t* expertIds, __gm__ const int64_t* ends,
    __gm__ const float* smooth, __gm__ int8_t* codes, __gm__ float* scales, int count, int width)
{
    constexpr int warps = threads / 32;
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int rows = stage == Input ? count : static_cast<int>(ends[count - 1]);
    for (int row = Simt::GetBlockIdx() * warps + tid / 32; row < rows; row += blocks * warps) {
        const int expert = stage == Input ? 0 : expertIds[row];
        const float rowScale = stage == Input ? 1.0f : rowScales[row];
        float maximum = 1.0e-12f;
        for (int col = lane; col < width; col += 32) {
            const float value = ReadValue<stage>(input, dot, channels, smooth, row, col, width, expert, rowScale);
            maximum = Simt::Max(maximum, Simt::Abs(value));
        }
        const float scale = RowScale(Simt::WarpReduceMaxSync(maximum));
        const float reciprocal = 1.0f / scale;
        if (lane == 0) scales[row] = scale;
        for (int col = lane; col < width; col += 32) {
            const float value = ReadValue<stage>(input, dot, channels, smooth, row, col, width, expert, rowScale);
            codes[row * width + col] = RowCode(value, scale, reciprocal);
        }
    }
}

#ifdef DEEPEP_LIQUID_STATIC
// 八个 Warp 共同量化一行。将四舍五入的激活值保留在寄存器中
// 直到知道每个令牌的最大值。每个 Warp 都运行两个屏障。
// 让多个 warp 协作量化同一行，在寄存器中保留中间值以复用峰值归约结果。
template <int stage, int width, bool g64Dispatch = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void QuantRow(
    __gm__ const bfloat16_t* input, __gm__ const int32_t* dot, __gm__ const float* channels,
    __gm__ const float* rowScales, __gm__ const int32_t* expertIds, __gm__ const int64_t* ends,
    __gm__ const float* smooth, __gm__ int8_t* codes, __gm__ float* scales, int count, __ubuf__ float* partial,
    __gm__ const int32_t* destinations)
{
    static_assert(width % threads == 0);
    constexpr int columns = width / threads;
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int rows = stage == Input ? count : static_cast<int>(ends[count - 1]);
    for (int row = Simt::GetBlockIdx(); row < rows; row += blocks) {
        const int expert = stage == Input ? 0 : expertIds[row];
        const float rowScale = stage == Input ? 1.0f : rowScales[row];
        const int target = destinations == nullptr ? row : destinations[row];
        float values[columns];
        float maximum = g64Dispatch ? 0.0f : 1.0e-12f;
#pragma unroll
        for (int i = 0; i < columns; ++i) {
            values[i] = ReadValue<stage>(input, dot, channels, smooth, row, i * threads + tid, width, expert, rowScale);
            maximum = Simt::Max(maximum, Simt::Abs(values[i]));
        }
        maximum = Simt::WarpReduceMaxSync(maximum);
        if (lane == 0) partial[tid / 32] = maximum;
        Simt::ThreadBarrier();
        maximum = Simt::WarpReduceMaxSync(partial[lane % (threads / 32)]);
        Simt::ThreadBarrier();
        const float scale = RowScale(maximum);
        float reciprocal;
        if constexpr (g64Dispatch) {
            const float p = Simt::Max(maximum, 1.0e-32f);
            const float estimate = 127.0f / p;
            reciprocal = scale > 1.0e-32f ? Simt::Fma(Simt::Fma(-estimate, p, 127.0f), 1.0f / p, estimate) : 0.0f;
        } else
            reciprocal = 1.0f / scale;
        if (tid == 0) scales[target] = scale;
#pragma unroll
        for (int i = 0; i < columns; ++i) {
            if constexpr (g64Dispatch)
                codes[target * width + i * threads + tid] = static_cast<int8_t>(Simt::Rint(values[i] * reciprocal));
            else
                codes[target * width + i * threads + tid] = RowCode(values[i], scale, reciprocal);
        }
    }
}

// 与主机存根的 BF16 指针类型匹配，以便 Bisheng 解析设备符号。
// QuantRow 仍然接受只读输入。
// 将行任务分给各向量核，调用对应阶段和宽度的量化程序。
template <int stage, int width, bool g64Dispatch = false>
__global__ __aicore__ void LiquidQuantRow(__gm__ bfloat16_t* input, __gm__ const int32_t* dot,
                                          __gm__ const float* channels, __gm__ const float* rowScales,
                                          __gm__ const int32_t* expertIds, __gm__ const int64_t* ends,
                                          __gm__ const float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
                                          int count, __gm__ const int32_t* destinations LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(stage == Input ? TraceStage::InputQuant
                                      : (stage == Activation ? TraceStage::ActivationQuant : TraceStage::ReturnQuant),
                       GetBlockIdx());
    auto* partial = reinterpret_cast<__ubuf__ float*>(0);
    Simt::VF_CALL<QuantRow<stage, width, g64Dispatch>>(Simt::Dim3{threads}, input, dot, channels, rowScales, expertIds,
                                                       ends, smooth, codes, scales, count, partial, destinations);
#endif
}

// 按矩阵宽度选择静态量化内核，输出每行的编码和比例。
extern "C" void liquid_static_quant(void* stream, bfloat16_t* x, float* smooth, int8_t* q, float* s, int rows,
                                    int width LIQUID_TRACE_HOST_PARAM)
{
    if (width == 3840) {
        LiquidQuantRow<Input, 3840><<<blocks, nullptr, stream>>>(x, nullptr, nullptr, nullptr, nullptr, nullptr, smooth,
                                                                 q, s, rows, nullptr LIQUID_TRACE_ARG);
    } else {
        LiquidQuantRow<Input, 4096><<<blocks, nullptr, stream>>>(x, nullptr, nullptr, nullptr, nullptr, nullptr, smooth,
                                                                 q, s, rows, nullptr LIQUID_TRACE_ARG);
    }
}

namespace row_quant {
#ifdef __DAV_C310_VEC__
using namespace AscendC::Reg;
constexpr CastTrait toFloat = {RegLayout::UNKNOWN, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait toBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait fromBf16 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait toInteger = {RegLayout::UNKNOWN, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// 将寄存器中的 FP32 值舍入到 BF16 精度，供后续计算复现投影的舍入边界。
__simd_callee__ inline void RoundBF16(RegTensor<float>& v, MaskReg& mask)
{
    RegTensor<bfloat16_t> rounded;
    Cast<bfloat16_t, float, toBf16>(rounded, v, mask);
    Cast<float, bfloat16_t, fromBf16>(v, rounded, mask);
}

// 把 INT32 点积与行比例、通道比例相乘，再将结果舍入到 BF16 精度。
template <bool official = false>
__simd_callee__ inline void Project(RegTensor<float>& result, __ubuf__ int32_t* dots, __ubuf__ float* channels,
                                    float scale, MaskReg& mask)
{
    RegTensor<int32_t> dot;
    RegTensor<float> channel;
    LoadAlign(dot, dots);
    LoadAlign(channel, channels);
    Cast<float, int32_t, toFloat>(result, dot, mask);
    if constexpr (official) {
        Mul(result, result, channel, mask);
        Muls(result, result, scale, mask);
    } else {
        Muls(result, result, scale, mask);
        Mul(result, result, channel, mask);
    }
    RoundBF16(result, mask);
}

// 保留每行的补偿比例计算。仅返回
// 投影确保将BF16四舍五入的输入送入编码步骤。
// 将一行向量按峰值编码为 INT8，同步保存解码所需的比例。
template <bool bf16 = false, bool projection = false>
__simd_callee__ inline void Encode(__ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                   RegTensor<float>& maximum, MaskReg& mask, uint16_t vectors)
{
    RegTensor<float> divisor, inverse127, scale, negative, reciprocal, one;
    Duplicate(divisor, 127.0f);
    Duplicate(inverse127, 1.0f / 127.0f);
    Duplicate(one, 1.0f);
    ReduceMax(maximum, maximum, mask);
    Duplicate(maximum, maximum, mask);
    RegTensor<float> middle;
    if constexpr (bf16) Muls(middle, maximum, 0.5f, mask);
    Div(scale, maximum, divisor, mask);
    Muls(negative, scale, -1.0f, mask);
    MulAddDst(maximum, negative, divisor, mask);
    MulAddDst(scale, maximum, inverse127, mask);
    Div(reciprocal, one, scale, mask);
    Muls(negative, scale, -1.0f, mask);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scales, scale, mask);
    if constexpr (bf16) {
        // 对于 8 位有效数字 m 和 f，出现平局需要 254*f = odd*m*2^k。
        // 除非 m == 254，否则奇数因子必须为 127，即 |x|
        // = max/2。使用与标量参考相同的两个 FMA 来解决该情况。
        // 1e-12 下限没有接近舍入边界的 BF16 输入。
        RegTensor<float> tie, high, low, adjusted;
        Mul(tie, middle, reciprocal, mask);
        MulAddDst(middle, tie, negative, mask);
        MulAddDst(tie, middle, reciprocal, mask);
        MaskReg down, exactScale;
        Compares<float, CMPMODE::LT>(down, tie, 63.5f, mask);
        RegTensor<uint32_t> mantissa, fraction;
        Duplicate(mantissa, 0x7fffffU);
        And(fraction, reinterpret_cast<RegTensor<uint32_t>&>(scale), mantissa, mask);
        Compares<uint32_t, CMPMODE::EQ>(exactScale, fraction, 0U, mask);
        // 恢复 2 的幂的精确倒数（多个平局）。
        // 非有限最大值已经产生 NaN 补偿标度，
        // 以下原始边界仍适用于该标度。
        RegTensor<float> error = one;
        MulAddDst(error, reciprocal, negative, mask);
        MulAddDst(reciprocal, error, reciprocal, mask);
        Muls(high, reciprocal, 1.0f + 0x1p-21f, mask);
        Muls(low, reciprocal, 1.0f - 0x1p-21f, mask);
        Select(adjusted, low, high, down);
        Select(reciprocal, reciprocal, adjusted, exactScale);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
#pragma unroll 2
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<float> v, ratio;
        RegTensor<int32_t> code;
        LoadAlign(v, values + i * 64);
        Mul(ratio, v, reciprocal, mask);
        if constexpr (!bf16) {
            MulAddDst(v, ratio, negative, mask);
            MulAddDst(ratio, v, reciprocal, mask);
        }
        // 投影峰值是根据正在编码的相同 FP32 值计算的，下限为
        // 1e-12。对于有限行，|v / scale| <= 127，
        // 最多进行 FP32 四舍五入和上述 2^-21 的平局修正。
        // 两者都远低于到下一个整数的半单位差值。
        if constexpr (!projection) {
            Maxs(ratio, ratio, -127.0f, mask);
            Mins(ratio, ratio, 127.0f, mask);
        }
        Cast<int32_t, float, toInteger>(code, ratio, mask);
        // 每个舍入的 int32 通道在偏移量零处具有所需的带符号字节。
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(codes + i * 64, reinterpret_cast<RegTensor<int8_t>&>(code), mask);
    }
}

// Golden Dispatch 对 x * (127 / peak) 进行量化，而不是对 x / (peak / 127) 进行量化。
// 对于正好是半整数的 INT8 代码，四舍五入的 FP32 逆运算很重要。
// 使用与 golden 一致的乘法顺序量化分发输入，减少临界值的编码差异。
__simd_callee__ inline void EncodeDispatch(__ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                           RegTensor<float>& peak, MaskReg& m, uint16_t vectors)
{
    RegTensor<float> den, sf, inv, c, rem, neg, recip, zero, one;
    ReduceMax(peak, peak, m);
    Duplicate(peak, peak, m);
    Duplicate(c, 127.0f);
    Duplicate(zero, 0.0f);
    Duplicate(one, 1.0f);
    Div(sf, peak, c, m);
    Muls(neg, sf, -1.0f, m);
    rem = peak;
    MulAddDst(rem, neg, c, m);
    RegTensor<float> r127;
    Duplicate(r127, 1.0f / 127.0f);
    MulAddDst(sf, rem, r127, m);
    Maxs(den, peak, 1e-32f, m);
    Div(inv, c, den, m);
    Div(recip, one, den, m);
    Muls(neg, inv, -1.0f, m);
    rem = c;
    MulAddDst(rem, neg, den, m);
    MulAddDst(inv, rem, recip, m);
    MaskReg valid;
    Compares<float, CMPMODE::GT>(valid, sf, 1e-32f, m);
    Select(inv, inv, zero, valid);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scales, sf, m);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t j = 0; j < vectors; ++j) {
        RegTensor<float> x;
        RegTensor<int32_t> q;
        LoadAlign(x, values + j * 64);
        Mul(x, x, inv, m);
        Cast<int32_t, float, toInteger>(q, x, m);
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(codes + j * 64, reinterpret_cast<RegTensor<int8_t>&>(q), m);
    }
}
// 将单行点积还原为投影值，按所在层完成门控激活或回传编码。
template <int stage, bool official = false>
__simd_vf__ inline void ProjectRow(__ubuf__ int32_t* dots, __ubuf__ float* channels, __ubuf__ float* smooth,
                                   __ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                   float rowScale, uint16_t vectors)
{
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum, one;
    Duplicate(maximum, official ? 0.0f : 1.0e-12f);
    Duplicate(one, 1.0f);
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<float> v, magnitude;
        if constexpr (stage == Activation) {
            // W1 存储 [gate128, up128] 对。一个向量包含 64 个 FP32 通道。
            const uint32_t gate = (i / 2) * 256 + (i % 2) * 64;
            RegTensor<float> up, z, denom, numerator, sigmoid, multiplier;
            MaskReg positive;
            Project<official>(v, dots + gate, channels + gate, rowScale, mask);
            Project<official>(up, dots + gate + 128, channels + gate + 128, rowScale, mask);
            LoadAlign(multiplier, smooth + i * 64);
            Compares<float, CMPMODE::GE>(positive, v, 0.0f, mask);
            Abs(z, v, mask);
            Muls(z, z, -1.0f, mask);
            Exp(z, z, mask);
            Adds(denom, z, 1.0f, mask);
            Select(numerator, one, z, positive);
            Div(sigmoid, numerator, denom, mask);
            Mul(v, v, sigmoid, mask);
            Mul(v, v, up, mask);
            RoundBF16(v, mask);
            Mul(v, v, multiplier, mask);
        } else {
            Project<official>(v, dots + i * 64, channels + i * 64, rowScale, mask);
        }
        StoreAlign(values + i * 64, v, mask);
        Abs(magnitude, v, mask);
        Max(maximum, maximum, magnitude, mask);
    }
    if constexpr (official)
        EncodeDispatch(values, codes, scales, maximum, mask, vectors);
    else
        Encode<stage == Return, true>(values, codes, scales, maximum, mask, vectors);
}
#endif

// 将指定行的 INT32 点积搬入 UB，供向量核做投影后处理。
__aicore__ inline void LoadDots(TQue<QuePosition::VECIN, 4>& inputs, const GlobalTensor<int32_t>& gDot, int row,
                                int inputWidth, int rowStride)
{
    auto data = inputs.AllocTensor<int32_t>();
    DataCopy(data, gDot[row * rowStride], inputWidth);
    inputs.EnQue(data);
}

#ifdef __DAV_C310_VEC__
// 每个存储体都保留自己的通道向量。输入 DMA 可以重复使用点积
// 一旦矢量管道完成，即使输出 DMA 处于忙碌状态，也会将数据写入存储。
// “提前”是指后面的MTE2生产者已经拥有下一个切片。
// 四组环将输入寿命与输出写入寿命分开，因此
// 慢速返回存储不会强制所有点行加载在其后等待。
// 轮换 UB 缓冲区，让 FC2 点积搬入、逐行量化和按回传地址写出相互重叠。
template <bool ahead = false, bool oneExpert = false>
__aicore__ inline void ReturnRowsPipelined(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                           __gm__ int32_t* expertIds, __gm__ int8_t* codes, __gm__ float* scales,
                                           __gm__ int32_t* destinations, int begin, int end, int width,
                                           int worker = GetBlockIdx(), int workers = GetBlockNum(),
                                           int expertIndex = -1 LIQUID_SAMPLE_PARAM)
{
    const int first = begin + (end - begin) * worker / workers;
    const int limit = begin + (end - begin) * (worker + 1) / workers;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) {
        asc_store_dev(sample + 2, static_cast<int64_t>(limit - first));
    }
#endif
    if (first == limit) {
        if constexpr (ahead) WaitFlag<HardEvent::MTE2_S>(7);
        return;
    }
    constexpr int banks = 4;
    constexpr int vectorBytes = 4096 * sizeof(int32_t);
    constexpr int bankBytes = 2 * vectorBytes + 4096 + 32;
    static_assert(banks * bankBytes + vectorBytes <= 248 * 1024);
    auto* scratch = reinterpret_cast<__ubuf__ float*>(banks * bankBytes);
    GlobalTensor<int32_t> gDot;
    GlobalTensor<float> gChannels, gScales;
    GlobalTensor<int8_t> gCodes;
    gDot.SetGlobalBuffer(dot);
    gChannels.SetGlobalBuffer(channels);
    gCodes.SetGlobalBuffer(codes);
    gScales.SetGlobalBuffer(scales);
    int cached[banks] = {-1, -1, -1, -1};
    const int active = limit - first < banks ? limit - first : banks;
    for (int bank = 0; bank < active; ++bank) {
        SetFlag<HardEvent::MTE3_V>(bank);
        SetFlag<HardEvent::V_MTE2>(bank);
    }
    // 允许环的 DMA 请求在阻塞标量工作之前排在 FIX 后面。
    // 预充环形缓冲区，然后在重新填充同一组之前消耗每一行。
    for (int row = first; row < limit + banks; ++row) {
        const int bank = (row - first) % banks;
        LocalTensor<int32_t> dots(TPosition::VECCALC, bank * bankBytes, width);
        // 单个同行/专家切片中的所有行都使用相同的缩放向量。使用第一个存储区加载它，
        // 并保持不变，直到所有存储区都清空。
        const int scaleBank = oneExpert ? 0 : bank;
        LocalTensor<float> factors(TPosition::VECCALC, scaleBank * bankBytes + vectorBytes, width);
        if (row >= first + banks) {
            const int source = row - banks;
            if constexpr (ahead) {
                if (source == first) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
                    SampleFix(sample);
#else
                    WaitFlag<HardEvent::MTE2_S>(7);
#endif
                }
            }
            const int target = destinations[source] & routeMask;
            LocalTensor<int8_t> out(TPosition::VECCALC, bank * bankBytes + 2 * vectorBytes, width + 32);
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            auto* record = sample ? sample + 4 + (source - first) : nullptr;
            const bool probe = record && source == first &&
                               (oneExpert ? (workers > 1 ? worker == 0 : get_block_idx() == 15) : worker == 28);
            if (probe) Tick(sample + (oneExpert ? returnWords : tailWords) - 1);
#endif
            WaitFlag<HardEvent::MTE2_V>(bank);
            WaitFlag<HardEvent::MTE3_V>(bank);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            if (probe) FinishVector();
            const int64_t issuedAt = record ? asc_get_system_cycle() : 0;
#endif
            ProjectRow<Return>(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()), nullptr, scratch, q,
                               reinterpret_cast<__ubuf__ float*>(q + width), rowScales[source], width / 64);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            if (probe) FinishVector();
            if (record) RecordIssue(record, issuedAt);
#endif
            SetFlag<HardEvent::V_MTE2>(bank);
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            DataCopy(gCodes[target * width], out, width);
            DataCopyPad(gScales[target], out[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        if (row < limit) {
            const int expert = oneExpert ? expertIndex : expertIds[row];
            WaitFlag<HardEvent::V_MTE2>(bank);
            DataCopy(dots, gDot[row * width], width);
            if (cached[scaleBank] != expert) {
                DataCopy(factors, gChannels[expert * width], width);
                cached[scaleBank] = expert;
            }
            SetFlag<HardEvent::MTE2_V>(bank);
        }
    }
    for (int bank = 0; bank < active; ++bank) {
        WaitFlag<HardEvent::V_MTE2>(bank);
        WaitFlag<HardEvent::MTE3_V>(bank);
    }
}

// 每位专家在流式路径上至少分布在 12 条车道上。
// 在与此相同的 MTE2 管道上预取下一个通道向量
// 专家的点行。其后继版本的第一个 MTE2_V 涵盖两者。
// 处理当前核负责的专家行段，恢复 gate 和 up 后执行 SwiGLU 并量化成 FC2 输入。
__aicore__ inline void ActivateStripe(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                      __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales, int begin,
                                      int end, int worker, int workers, int expert, int flag,
                                      bool prefetchNext LIQUID_SAMPLE_PARAM)
{
    constexpr int rowsPerLoad = 5;
    constexpr int width = 1280;
    constexpr int stride = 3840;
    constexpr int inputBytes = 2 * width * sizeof(int32_t);
    constexpr int maximum = streamMaxRows / 12;
    constexpr int coeff = maximum * inputBytes;
    constexpr int channelStride = 64 * 1024;
    constexpr int scratch = coeff + inputBytes;
    constexpr int multiplier = scratch + width * sizeof(float);
    const int first = begin + (end - begin) * worker / workers;
    const int rows = begin + (end - begin) * (worker + 1) / workers - first;
    GlobalTensor<int32_t> src;
    GlobalTensor<float> coeffs, factors, ratio;
    GlobalTensor<int8_t> dst;
    src.SetGlobalBuffer(dot);
    coeffs.SetGlobalBuffer(channels);
    factors.SetGlobalBuffer(smooth);
    ratio.SetGlobalBuffer(scales);
    dst.SetGlobalBuffer(codes);
    LocalTensor<float> channel(TPosition::VECCALC, coeff + (expert % 2) * channelStride, 2 * width);
    LocalTensor<float> smoothRow(TPosition::VECCALC, multiplier, width);
    if (expert == 0) {
        DataCopy(channel, coeffs[0], 2 * width);
        DataCopy(smoothRow, factors, width);
    }

    constexpr int packed = multiplier + width * sizeof(float);
    constexpr int meta = packed + maximum * width;
    static_assert(meta + maximum * 32 <= coeff + channelStride);
    static_assert(coeff + channelStride + inputBytes <= 248 * 1024);
    LocalTensor<int32_t> dots(TPosition::VECCALC, 0, maximum * width * 2);
    LocalTensor<int8_t> out(TPosition::VECCALC, packed, maximum * width);
    LocalTensor<float> ratios(TPosition::VECCALC, meta, maximum * 8);
    if (flag >= 0) asc_sync_intra_wait(PIPE_MTE2, flag);
    SetFlag<HardEvent::MTE2_S>(7);
    const int chunks = (rows + rowsPerLoad - 1) / rowsPerLoad;
    for (int b = 0; b < chunks; ++b) {
        const int row = b * rowsPerLoad;
        const int count = rows - row < rowsPerLoad ? rows - row : rowsPerLoad;
        DataCopy(dots[row * 2 * width], src[(first + row) * stride],
                 DataCopyParams{static_cast<uint16_t>(count), inputBytes / 32,
                                (stride - 2 * width) * sizeof(int32_t) / 32, 0});
        SetFlag<HardEvent::MTE2_V>(b);
    }
    if (prefetchNext) {
        LocalTensor<float> later(TPosition::VECCALC, coeff + ((expert + 1) % 2) * channelStride, 2 * width);
        DataCopy(later, coeffs[(expert + 1) * 2 * width], 2 * width);
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) {
        asc_store_dev(sample + 2, static_cast<int64_t>(rows));
        SampleFix(sample);
    } else
#endif
    {
        WaitFlag<HardEvent::MTE2_S>(7);
    }
    for (int b = 0; b < chunks; ++b) {
        const int row = b * rowsPerLoad;
        const int count = rows - row < rowsPerLoad ? rows - row : rowsPerLoad;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (sample && !b && !worker) Tick(sample + activationWords - 1);
#endif
        WaitFlag<HardEvent::MTE2_V>(b);
        for (int i = row; i < row + count; ++i) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            const bool probe = sample && !i && !worker;
            if (probe) FinishVector();
            const int64_t issuedAt = sample ? asc_get_system_cycle() : 0;
#endif
            ProjectRow<Activation>(
                reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()) + i * 2 * width,
                reinterpret_cast<__ubuf__ float*>(channel.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(smoothRow.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(scratch),
                reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()) + i * width,
                reinterpret_cast<__ubuf__ float*>(ratios.GetPhyAddr()) + i * 8, rowScales[first + i], width / 64);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            if (probe) FinishVector();
            if (sample) RecordIssue(sample + 4 + i, issuedAt);
#endif
        }
        SetFlag<HardEvent::V_MTE3>(b);
        WaitFlag<HardEvent::V_MTE3>(b);
        DataCopy(dst[(first + row) * width], out[row * width], width * count);
        DataCopyPad(ratio[first + row], ratios[row * 8], {static_cast<uint16_t>(count), 4U, 0U, 0U, 0U});
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) Tick(sample + 3);
#endif
    SetFlag<HardEvent::MTE3_MTE2>(6);
    WaitFlag<HardEvent::MTE3_MTE2>(6);
}

// 将专家-主行拆分为连续条带，以重复使用通道乘数。
// 按专家连续行分配投影后处理任务，在相邻行之间复用通道比例。
template <int stage, bool ahead = false, bool official = false>
__aicore__ inline void ProjectRows(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                   __gm__ int32_t* expertIds, __gm__ float* smooth, __gm__ int8_t* codes,
                                   __gm__ float* scales, __gm__ int32_t* destinations, int begin, int end, int width,
                                   int worker = GetBlockIdx(), int workers = GetBlockNum(),
                                   int dotStride = 0 LIQUID_SAMPLE_PARAM)
{
    const int rows = end - begin;
    const int first = begin + rows * worker / workers;
    const int limit = begin + rows * (worker + 1) / workers;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) {
        asc_store_dev(sample + 2, static_cast<int64_t>(limit - first));
    }
#endif
    if (first == limit) {
        if constexpr (ahead) WaitFlag<HardEvent::MTE2_S>(7);
        return;
    }
    const int inputWidth = stage == Activation ? width * 2 : width;
    const int rowStride = dotStride ? dotStride : inputWidth;
    TPipe pipe;
    TQue<QuePosition::VECIN, 4> inputs;
    TQue<QuePosition::VECIN, 1> coefficients;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 4, inputWidth * sizeof(int32_t));
    pipe.InitBuffer(coefficients, 1, inputWidth * sizeof(float));
    pipe.InitBuffer(outputs, 2, width + 32);
    pipe.InitBuffer(scratch, (stage == Activation ? 2 : 1) * width * 4);
    auto values = scratch.Get<float>();
    GlobalTensor<int32_t> gDot;
    GlobalTensor<float> gChannels, gScales, gSmooth;
    GlobalTensor<int8_t> gCodes;
    gDot.SetGlobalBuffer(dot);
    gChannels.SetGlobalBuffer(channels);
    gCodes.SetGlobalBuffer(codes);
    gScales.SetGlobalBuffer(scales);
    if constexpr (stage == Activation) {
        gSmooth.SetGlobalBuffer(smooth);
        DataCopy(values[width], gSmooth, width);
    }
    LoadDots(inputs, gDot, first, inputWidth, rowStride);
    if (first + 1 < limit) LoadDots(inputs, gDot, first + 1, inputWidth, rowStride);
    if (first + 2 < limit) LoadDots(inputs, gDot, first + 2, inputWidth, rowStride);
    if constexpr (ahead) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        SampleFix(sample);
#else
        WaitFlag<HardEvent::MTE2_S>(7);
#endif
    }
    LocalTensor<float> channel;
    int previous = -1;
    for (int row = first; row < limit; ++row) {
        const int expert = expertIds[row];
        if (expert != previous) {
            if (row != first) coefficients.FreeTensor(channel);
            auto next = coefficients.AllocTensor<float>();
            DataCopy(next, gChannels[expert * inputWidth], inputWidth);
            coefficients.EnQue(next);
            channel = coefficients.DeQue<float>();
            previous = expert;
        }
        if (row + 3 < limit) LoadDots(inputs, gDot, row + 3, inputWidth, rowStride);
        const float rowScale = rowScales[row];
        const int target = destinations == nullptr ? row : destinations[row];
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        auto* record = sample ? sample + 4 + (row - first) : nullptr;
        const bool probe = record && row == first && worker == 0;
        if (probe) Tick(sample + activationWords - 1);
#endif
        auto data = inputs.DeQue<int32_t>();
        auto out = outputs.AllocTensor<int8_t>();
        auto* dots = reinterpret_cast<__ubuf__ int32_t*>(data.GetPhyAddr());
        auto* temp = reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr());
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (probe) FinishVector();
        const int64_t issuedAt = record ? asc_get_system_cycle() : 0;
#endif
        ProjectRow<stage, official>(dots, reinterpret_cast<__ubuf__ float*>(channel.GetPhyAddr()), temp + width, temp,
                                    q, reinterpret_cast<__ubuf__ float*>(q + width), rowScale, width / 64);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (probe) FinishVector();
        if (record) RecordIssue(record, issuedAt);
#endif
        inputs.FreeTensor(data);
        outputs.EnQue(out);
        auto ready = outputs.DeQue<int8_t>();
        DataCopy(gCodes[target * width], ready, width);
        DataCopyPad(gScales[target], ready[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
        outputs.FreeTensor(ready);
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) Tick(sample + 3);
#endif
    coefficients.FreeTensor(channel);
}
#endif

// 对分组矩阵乘的输出执行向量后处理，生成下一层或回传所需的量化行。
template <int stage>
__global__ __aicore__ void LiquidProjection(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                            __gm__ int32_t* expertIds, __gm__ int64_t* ends, __gm__ float* smooth,
                                            __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* destinations,
                                            int count, int width LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(stage == Activation ? TraceStage::ActivationQuant : TraceStage::ReturnQuant, GetBlockIdx());
    ProjectRows<stage>(dot, channels, rowScales, expertIds, smooth, codes, scales, destinations, 0, ends[count - 1],
                       width);
#endif
}
}  // namespace row_quant

// 根据层次和宽度提交静态投影后处理内核。
extern "C" void liquid_static_epilogue(void* stream, int32_t* dot, float* channels, float* rowScales,
                                       int32_t* expertIds, int64_t* ends, float* smooth, int8_t* q, float* s,
                                       int32_t* destinations, int local, int width,
                                       int largeBatch LIQUID_TRACE_HOST_PARAM)
{
    if (largeBatch && smooth != nullptr) {
        row_quant::LiquidProjection<Activation><<<blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, smooth, q, s, destinations, local, width LIQUID_TRACE_ARG);
    } else if (width == 1280) {
        LiquidQuantRow<Activation, 1280><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, smooth, q, s, local, nullptr LIQUID_TRACE_ARG);
    } else if (width == 1536) {
        LiquidQuantRow<Activation, 1536><<<blocks, nullptr, stream>>>(
            nullptr, dot, channels, rowScales, expertIds, ends, smooth, q, s, local, nullptr LIQUID_TRACE_ARG);
    } else if (largeBatch) {
        row_quant::LiquidProjection<Return><<<blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, nullptr, q, s, destinations, local, width LIQUID_TRACE_ARG);
    } else if (width == 3840) {
        LiquidQuantRow<Return, 3840><<<blocks, nullptr, stream>>>(nullptr, dot, channels, rowScales, expertIds, ends,
                                                                  nullptr, q, s, local, destinations LIQUID_TRACE_ARG);
    } else {
        LiquidQuantRow<Return, 4096><<<blocks, nullptr, stream>>>(nullptr, dot, channels, rowScales, expertIds, ends,
                                                                  nullptr, q, s, local, destinations LIQUID_TRACE_ARG);
    }
}
#endif

// 按输出通道分工，按原始 TopK 顺序累加反量化后的专家贡献。
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void Reduce(__gm__ const int8_t* codes, __gm__ const float* scales,
                                                                __gm__ const float* weights, __gm__ bfloat16_t* output,
                                                                int rows, int width)
{
    // 跨列条带化小批量，同时保留 TopK 求和顺序。
    for (int index = Simt::GetBlockIdx() * threads + Simt::GetThreadIdx<0>(); index < rows * width;
         index += blocks * threads) {
        const int row = index / width;
        const int col = index % width;
        float sum = 0.0f;
        for (int slot = row * 8; slot < (row + 1) * 8; ++slot) {
            const float value = static_cast<float>(codes[slot * width + col]) * scales[slot];
            const auto received = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(value);
            volatile float weighted = static_cast<float>(received) * weights[slot];
            sum += weighted;
        }
        output[index] = Simt::Cast<bfloat16_t, float, RoundMode::CAST_RINT>(sum);
    }
}

// 分配权重解码工作，根据是否有专家边界选择完整或稀疏展开。
extern "C" __global__ __aicore__ void DecodeKernel(__gm__ const uint8_t* packed, __gm__ const uint8_t* params,
                                                   __gm__ uint16_t* matrix, __gm__ const int64_t* ends, int pairs,
                                                   int groups, int experts)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    if (ends != nullptr) {
        Simt::VF_CALL<Decode<true>>(Simt::Dim3{threads}, packed, params, matrix, ends, pairs, groups, experts);
    } else {
        Simt::VF_CALL<Decode<false>>(Simt::Dim3{threads}, packed, params, matrix, ends, pairs, groups, experts);
    }
#endif
}

// 为输入行启动 SIMT 量化，写出量化值和逐行比例。
extern "C" __global__ __aicore__ void QuantKernel(__gm__ const bfloat16_t* x, __gm__ const float* smooth,
                                                  __gm__ int8_t* q, __gm__ float* s, int rows, int width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    __gm__ const int32_t* unusedInt = nullptr;
    __gm__ const int64_t* unusedLong = nullptr;
    __gm__ const float* unusedFloat = nullptr;
    Simt::VF_CALL<Quant<Input>>(Simt::Dim3{threads}, x, unusedInt, unusedFloat, unusedFloat, unusedInt, unusedLong,
                                smooth, q, s, rows, width);
#endif
}

// 根据投影阶段选择 SIMT 后处理逻辑，将点积转换为下游量化输入。
extern "C" __global__ __aicore__ void LiquidEpilogue(__gm__ const int32_t* dot, __gm__ const float* channels,
                                                     __gm__ const float* rowScales, __gm__ const int32_t* expertIds,
                                                     __gm__ const int64_t* ends, __gm__ const float* smooth,
                                                     __gm__ int8_t* q, __gm__ float* s, int local, int width,
                                                     int activation)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    __gm__ const bfloat16_t* unused = nullptr;
    if (activation) {
        Simt::VF_CALL<Quant<Activation>>(Simt::Dim3{threads}, unused, dot, channels, rowScales, expertIds, ends, smooth,
                                         q, s, local, width);
    } else {
        Simt::VF_CALL<Quant<Return>>(Simt::Dim3{threads}, unused, dot, channels, rowScales, expertIds, ends, smooth, q,
                                     s, local, width);
    }
#endif
}

// 在多个向量核上并行归并 TopK 结果，写出最终 BF16 激活。
extern "C" __global__ __aicore__ void ReduceKernel(__gm__ const int8_t* q, __gm__ const float* s,
                                                   __gm__ const float* weights, __gm__ bfloat16_t* y, int rows,
                                                   int width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    Simt::VF_CALL<Reduce>(Simt::Dim3{threads}, q, s, weights, y, rows, width);
#endif
}
}  // namespace liquid256

// 提交 INT4 权重解码任务，可按有效专家边界跳过空组。
extern "C" void liquid_decode(void* stream, uint8_t* packed, uint8_t* params, uint16_t* matrix, int64_t* ends,
                              int pairs, int groups, int experts)
{
    liquid256::DecodeKernel<<<liquid256::blocks, nullptr, stream>>>(packed, params, matrix, ends, pairs, groups,
                                                                    experts);
}

// 将输入量化任务提交到调用者的流，按需应用平滑系数。
extern "C" void liquid_quant(void* stream, bfloat16_t* x, float* smooth, int8_t* q, float* s, int rows, int width)
{
    liquid256::QuantKernel<<<liquid256::blocks, nullptr, stream>>>(x, smooth, q, s, rows, width);
}

// 提交按路由权重归并各槽位输出的任务。
extern "C" void liquid_reduce(void* stream, int8_t* q, float* s, float* weights, bfloat16_t* y, int rows, int width)
{
    liquid256::ReduceKernel<<<liquid256::blocks, nullptr, stream>>>(q, s, weights, y, rows, width);
}

// 为独立 GMM 提交点积反量化和下一阶段编码任务。
extern "C" void liquid_epilogue(void* stream, int32_t* dot, float* channels, float* rowScales, int32_t* expertIds,
                                int64_t* ends, float* smooth, int8_t* q, float* s, int local, int width, int activation)
{
    liquid256::LiquidEpilogue<<<liquid256::blocks, nullptr, stream>>>(dot, channels, rowScales, expertIds, ends, smooth,
                                                                      q, s, local, width, activation);
}
