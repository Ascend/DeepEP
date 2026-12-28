#pragma once

#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include "liquid_trace.hpp"

// 量化就是把一行浮点数压成一组小整数，并记下一个比例。把整数乘回这个比例，就能近似还原原来的数值。
// 矩阵乘的每个结果都是把两组数一一相乘再相加得到的，下文称为点积。
// 这里负责压缩输入和两层计算的输出，矩阵核只需要处理整数。
// 独立算子和融合算子共用这些步骤，保证两种执行方式在相同的位置舍入。
namespace liquid256 {
using namespace AscendC;

constexpr int groupK = DEEPEP_LIQUID_GROUP_K;
static_assert(groupK == 64 || groupK == 256);
constexpr int groupsPerTile = 256 / groupK;
constexpr int threads = 256;
constexpr int blocks = 56;
constexpr int firstReadExpert = 6;
constexpr int firstRowsPerSource = 84;
// 路由记录的低 16 位保存结果要回到哪张卡、哪一行。
constexpr int routeBits = 16;
constexpr int routeMask = (1 << routeBits) - 1;
#ifdef DEEPEP_EP16_FIXPIPE
constexpr bool fixUp = true;
#else
constexpr bool fixUp = false;
#endif
constexpr bool fixDown = fixUp;
#ifdef DEEPEP_EP16_JOINT
constexpr bool earlyWeight = true;
#else
constexpr bool earlyWeight = false;
#endif
constexpr int fieldsPerRow = earlyWeight ? 2 : 1;
constexpr int maxRoutes = 1 << routeBits;

enum Stage { Activation, Return };

// 用这一行绝对值最大的数除以 127，得到还原时要乘的比例，并修正除法带来的微小误差。
__simt_callee__ inline float RowScale(float maximum)
{
    const float approx = maximum / 127.0f;
    // 算出除以 127 后损失的余量，再把这部分补回行缩放系数。
    return Simt::Fma(Simt::Fma(-approx, 127.0f, maximum), 1.0f / 127.0f, approx);
}

// 把浮点数压成 8 位整数。结果接近两个整数的中点时，再检查一次该取哪一个。
__simt_callee__ inline int8_t RowCode(float value, float scale, float reciprocal)
{
    // 乘倒数可能引入很小的误差，恰好落在两个整数中点时尤其容易差 1。
    const float ratio = value * reciprocal;
    // 用原值减去按比例还原的值，找出用乘法代替除法引入的误差。
    const float remainder = Simt::Fma(-ratio, scale, value);
    // 在取最近整数之前补回误差，避免临近两个整数中点时选错一边。
    const float code = Simt::Rint(Simt::Fma(remainder, reciprocal, ratio));
    // 把结果限制在负 127 到正 127 之间，保证正负两边能表示的范围相同。
    return static_cast<int8_t>(Simt::Max(-127.0f, Simt::Min(127.0f, code)));
}

// 每行由八组线程共同处理。先保留每个通道的值，等八组找出整行峰值，再用相同的比例量化。
template <int width, bool g64Dispatch = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void QuantRow(
    __gm__ const bfloat16_t* input, __gm__ const float* smooth, __gm__ int8_t* codes, __gm__ float* scales,
    int rows, __ubuf__ float* partial)
{
    static_assert(width % threads == 0);
    constexpr int columns = width / threads;
    // 按线程编号分到一行中的不同通道，一起找出这一行的最大幅度。
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    // 按核编号分摊输入行，处理完一行后跳到本核的下一行。
    for (int row = Simt::GetBlockIdx(); row < rows; row += blocks) {
        float values[columns];
        float maximum = g64Dispatch ? 0.0f : 1.0e-12f;
#pragma unroll
        for (int i = 0; i < columns; ++i) {
            const int col = i * threads + tid;
            const float x = static_cast<float>(input[row * width + col]);
            values[i] = smooth == nullptr ? x : x * smooth[col];
            // 每处理一个通道就比较绝对值，保留目前遇到的最大幅度。
            maximum = Simt::Max(maximum, Simt::Abs(values[i]));
        }
        // 先在每组 32 个线程内部找峰值，减少跨组交换的数据量。
        maximum = Simt::WarpReduceMaxSync(maximum);
        if (lane == 0) partial[tid / 32] = maximum;
        // 等各组把自己的峰值写好，才能比较出整行最大值。
        Simt::ThreadBarrier();
        // 再比较各组峰值，让处理同一行的线程使用相同的比例。
        maximum = Simt::WarpReduceMaxSync(partial[lane % (threads / 32)]);
        // 等所有人读完这行峰值，再允许下一行覆盖临时区。
        Simt::ThreadBarrier();
        // 把整行峰值换算成整数每增加 1 所代表的实际数值。
        const float scale = RowScale(maximum);
        float reciprocal;
        if constexpr (g64Dispatch) {
            // 给除数设置极小的正下限，避免输入整行都是零时除以零。
            const float p = Simt::Max(maximum, 1.0e-32f);
            const float estimate = 127.0f / p;
            // 修正用峰值计算的放大倍数，让临近中点的值和参考实现舍入到同一侧。
            reciprocal = scale > 1.0e-32f ? Simt::Fma(Simt::Fma(-estimate, p, 127.0f), 1.0f / p, estimate) : 0.0f;
        } else
            reciprocal = 1.0f / scale;
        if (tid == 0) scales[row] = scale;
#pragma unroll
        for (int i = 0; i < columns; ++i) {
            if constexpr (g64Dispatch)
                // 先乘放大倍数再取最近整数，和分发输入的量化顺序一致。
                codes[row * width + i * threads + tid] = static_cast<int8_t>(Simt::Rint(values[i] * reciprocal));
            else
                // 使用补偿后的行比例取整，减少临界值相差一个整数的问题。
                codes[row * width + i * threads + tid] = RowCode(values[i], scale, reciprocal);
        }
    }
}

// 把一行浮点输入压成一行整数，保留对应的比例供接收端恢复数值。
template <int width, bool g64Dispatch = false>
__global__ __aicore__ void LiquidQuantRow(__gm__ bfloat16_t* input, __gm__ const float* smooth,
                                          __gm__ int8_t* codes, __gm__ float* scales, int rows LIQUID_TRACE_PARAM)
{
    // 这一步只需向量计算，矩阵核留给矩阵乘。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 记录压缩输入的耗时，便于判断小批量的启动开销。
    LIQUID_TRACE_SCOPE(TraceStage::InputQuant, GetBlockIdx());
    auto* partial = reinterpret_cast<__ubuf__ float*>(0);
    // 每个核独立计算这一行的最大绝对值，再用同一比例压缩各列。
    Simt::VF_CALL<QuantRow<width, g64Dispatch>>(Simt::Dim3{threads}, input, smooth, codes, scales, rows, partial);
#endif
}

// 按矩阵宽度选择静态量化内核，输出每行的编码和比例。
extern "C" void liquid_static_quant(void* stream, bfloat16_t* x, float* smooth, int8_t* q, float* s, int rows,
                                    int width LIQUID_TRACE_HOST_PARAM)
{
    if (width == 3840) {
        // 根据模型的输入宽度启动逐行量化，每条输入只生成一个缩放系数。
        LiquidQuantRow<3840><<<blocks, nullptr, stream>>>(x, smooth, q, s, rows LIQUID_TRACE_ARG);
    } else {
        // 根据模型的输入宽度启动逐行量化，每条输入只生成一个缩放系数。
        LiquidQuantRow<4096><<<blocks, nullptr, stream>>>(x, smooth, q, s, rows LIQUID_TRACE_ARG);
    }
}

namespace row_quant {
#ifdef __DAV_C310_VEC__
using namespace AscendC::Reg;
constexpr CastTrait toFloat = {RegLayout::UNKNOWN, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait toBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait fromBf16 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait toInteger = {RegLayout::UNKNOWN, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// 先把结果舍入到模型使用的 BF16 精度，让后面的计算拿到和分开执行时相同的数值。
__simd_callee__ inline void RoundBF16(RegTensor<float>& v, MaskReg& mask)
{
    RegTensor<bfloat16_t> rounded;
    // 将当前浮点值舍入到 BF16，复现模型在两步之间保留的精度。
    Cast<bfloat16_t, float, toBf16>(rounded, v, mask);
    // 再转回高精度浮点数，后面的运算使用刚才已经舍入过的值。
    Cast<float, bfloat16_t, fromBf16>(v, rounded, mask);
}

// 把矩阵乘算出的整数分别乘上每行和每列的比例，还原成浮点数，再按模型要求保留到 BF16 精度。
template <bool official = false, bool fixed = false>
__simd_callee__ inline void Project(RegTensor<float>& result, __ubuf__ int32_t* dots, __ubuf__ float* channels,
                                    float scale, MaskReg& mask)
{
    if constexpr (fixed) {
        // 矩阵核已乘过通道系数，这里只需把 FP16 展成 FP32 再乘当前行系数。
        RegTensor<half> column;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(column, reinterpret_cast<__ubuf__ half*>(dots));
        Cast<float, half, fromBf16>(result, column, mask);
        Muls(result, result, scale, mask);
        RoundBF16(result, mask);
        return;
    }
    RegTensor<int32_t> dot;
    RegTensor<float> channel;
    // 一次取回这组输出通道的整数点积。
    LoadAlign(dot, dots);
    // 读取各输出通道各自的权重缩放系数。
    LoadAlign(channel, channels);
    // 先把整数点积转成浮点数，接下来才能乘上小数比例。
    Cast<float, int32_t, toFloat>(result, dot, mask);
    if constexpr (official) {
        // 用每个输出通道自己的系数还原权重的数值范围。
        Mul(result, result, channel, mask);
        // 用当前输入行的系数恢复激活的数值范围。
        Muls(result, result, scale, mask);
    } else {
        // 用当前输入行的系数恢复激活的数值范围。
        Muls(result, result, scale, mask);
        // 用每个输出通道自己的系数还原权重的数值范围。
        Mul(result, result, channel, mask);
    }
    // 把还原后的投影结果舍入到 BF16，后续处理从这个精度开始。
    RoundBF16(result, mask);
}

// 整行共用一个比例。第二层输出在编码前已经按 BF16 舍入，可以借此简化中点附近的纠偏。
template <bool bf16 = false, bool projection = false>
__simd_callee__ inline void Encode(__ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                   RegTensor<float>& maximum, MaskReg& mask, uint16_t vectors)
{
    RegTensor<float> divisor, inverse127, scale, negative, reciprocal, one;
    // 选用 127 作为最大正整数，让正负输入能使用对称的范围。
    Duplicate(divisor, 127.0f);
    // 准备 127 的倒数，用于把除法丢失的余量补回比例。
    Duplicate(inverse127, 1.0f / 127.0f);
    // 准备常数 1，稍后用它求缩放比例的倒数。
    Duplicate(one, 1.0f);
    // 找到整行所有通道中最大的绝对值。
    ReduceMax(maximum, maximum, mask);
    // 让每个通道使用同一行峰值，防止缩放比例各不相同。
    Duplicate(maximum, maximum, mask);
    RegTensor<float> middle;
    // 取峰值的一半，检查它在量化后恰好落在两个整数中间时该向哪边舍入。
    if constexpr (bf16) Muls(middle, maximum, 0.5f, mask);
    // 用行峰值除以 127，得到一个整数单位对应的实际大小。
    Div(scale, maximum, divisor, mask);
    // 先把比例取负，下一步乘加就能直接求余量。
    Muls(negative, scale, -1.0f, mask);
    // 计算峰值减去估计比例乘 127 后剩下的误差。
    MulAddDst(maximum, negative, divisor, mask);
    // 把这部分误差折算回比例，提高临近取整边界时的准确性。
    MulAddDst(scale, maximum, inverse127, mask);
    // 只求一次倒数，整行数据都可改用乘法完成缩放。
    Div(reciprocal, one, scale, mask);
    // 保存修正后比例的相反数，后面用它检测量化误差。
    Muls(negative, scale, -1.0f, mask);
    // 一整行共用一个比例，只需写出一份，供后面还原数值。
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scales, scale, mask);
    if constexpr (bf16) {
        // BF16 只有 8 位有效数字。对通常的峰值，最需要检查的是幅度恰好为峰值一半的输入。
        // 它会落在 63 和 64 的中间，因此这里沿用逐个计算时的两次误差修正。
        RegTensor<float> tie, high, low, adjusted;
        // 先看半个峰值乘上倒数后离 63.5 有多远。
        Mul(tie, middle, reciprocal, mask);
        // 计算按当前比例还原后与真实半峰值的差。
        MulAddDst(middle, tie, negative, mask);
        // 把余量补回去，确定接近 63.5 时应向哪一侧取整。
        MulAddDst(tie, middle, reciprocal, mask);
        MaskReg down, exactScale;
        // 找出略低于 63.5 的结果，后面只对这些位置向下微调。
        Compares<float, CMPMODE::LT>(down, tie, 63.5f, mask);
        RegTensor<uint32_t> mantissa, fraction;
        // 准备只保留浮点数小数部分的位掩码。
        Duplicate(mantissa, 0x7fffffU);
        // 取出比例的小数部分，判断它是否恰好是 2 的整数次幂。
        And(fraction, reinterpret_cast<RegTensor<uint32_t>&>(scale), mantissa, mask);
        // 标出可以精确取倒数的比例，这些值无需向上或向下微调。
        Compares<uint32_t, CMPMODE::EQ>(exactScale, fraction, 0U, mask);
        // 比例恰好是 2 的整数次幂时，倒数也能精确表示，多个值都可能正好位于取整中点。
        RegTensor<float> error = one;
        // 求出比例乘倒数后与 1 的偏差。
        MulAddDst(error, reciprocal, negative, mask);
        // 用偏差修正倒数，减少随后每个通道的乘法误差。
        MulAddDst(reciprocal, error, reciprocal, mask);
        // 把倒数略微调大，供应当向上舍入的临界值使用。
        Muls(high, reciprocal, 1.0f + 0x1p-21f, mask);
        // 再保留一个略小的倒数，供应当向下舍入的临界值使用。
        Muls(low, reciprocal, 1.0f - 0x1p-21f, mask);
        // 根据刚才计算的舍入方向，选择偏小或偏大的候选值。
        Select(adjusted, low, high, down);
        // 能精确表示的倒数直接沿用，其余位置才用微调后的值。
        Select(reciprocal, reciprocal, adjusted, exactScale);
    }
    // 等前面保存的浮点结果都能读到，再用整行比例进行第二遍编码。
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
#pragma unroll 2
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<float> v, ratio;
        RegTensor<int32_t> code;
        // 取回刚才为了统计峰值而暂存的这一组浮点结果。
        LoadAlign(v, values + i * 64);
        // 用整行共用的放大倍数把浮点值映射到整数范围。
        Mul(ratio, v, reciprocal, mask);
        if constexpr (!bf16) {
            // 计算近似值还原后与原始值之间的差。
            MulAddDst(v, ratio, negative, mask);
            // 把差值补到取整前的结果上，避免小误差改变整数编码。
            MulAddDst(ratio, v, reciprocal, mask);
        }
        // 计算峰值和量化用的是同一批数，所以正常的投影结果最大只到 127。
        // 前面的误差修正远小于半个整数单位，舍入时不会跳到 128。
        if constexpr (!projection) {
            // 将低于负 127 的值限制在负 127。
            Maxs(ratio, ratio, -127.0f, mask);
            // 将高于正 127 的值限制在正 127，写成字节时不会溢出。
            Mins(ratio, ratio, 127.0f, mask);
        }
        // 按约定舍入到最近的整数，得到每个通道的编码。
        Cast<int32_t, float, toInteger>(code, ratio, mask);
        // 每个整数只保留一个字节，紧密排列后交给后续计算或传输。
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(codes + i * 64, reinterpret_cast<RegTensor<int8_t>&>(code), mask);
    }
}

// 分发时先算 127 除以峰值，再乘输入。先算比例再做除法会让接近中点的数出现不同的舍入结果。
__simd_callee__ inline void EncodeDispatch(__ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                           RegTensor<float>& peak, MaskReg& m, uint16_t vectors)
{
    RegTensor<float> den, sf, inv, c, rem, neg, recip, zero, one;
    // 找到整行所有通道中最大的绝对值。
    ReduceMax(peak, peak, m);
    // 让每个通道使用同一行峰值，防止缩放比例各不相同。
    Duplicate(peak, peak, m);
    // 选用 127 作为最大正整数，让正负输入能使用对称的范围。
    Duplicate(c, 127.0f);
    // 准备零值，整行接近零时直接用零作为放大倍数。
    Duplicate(zero, 0.0f);
    // 准备常数 1，稍后用它求缩放比例的倒数。
    Duplicate(one, 1.0f);
    // 用行峰值除以 127，得到一个整数单位对应的实际大小。
    Div(sf, peak, c, m);
    // 先把比例取负，下一步乘加就能直接求余量。
    Muls(neg, sf, -1.0f, m);
    rem = peak;
    // 计算峰值减去估计比例乘 127 后剩下的误差。
    MulAddDst(rem, neg, c, m);
    RegTensor<float> r127;
    // 准备 127 的倒数，用于把除法丢失的余量补回比例。
    Duplicate(r127, 1.0f / 127.0f);
    // 把这部分误差折算回比例，提高临近取整边界时的准确性。
    MulAddDst(sf, rem, r127, m);
    // 给峰值设一个很小的下限，避免全零行造成除零。
    Maxs(den, peak, 1e-32f, m);
    // 直接用 127 除以行峰值，按参考实现的顺序计算量化倍数。
    Div(inv, c, den, m);
    // 保存峰值倒数，后面用它把除法余量换算成修正值。
    Div(recip, one, den, m);
    // 取量化倍数的相反数，方便用一次乘加计算误差。
    Muls(neg, inv, -1.0f, m);
    rem = c;
    // 算出估计的放大倍数乘回峰值后还差多少才到 127。
    MulAddDst(rem, neg, den, m);
    // 用刚才的余量修正放大倍数，让临界值取整与参考实现一致。
    MulAddDst(inv, rem, recip, m);
    MaskReg valid;
    // 检查这行的幅值是否大到足以正常缩放。
    Compares<float, CMPMODE::GT>(valid, sf, 1e-32f, m);
    // 整行接近零时使用零倍数，避免把微小误差放大。
    Select(inv, inv, zero, valid);
    // 一整行共用一个比例，只需写出一份，供后面还原数值。
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scales, sf, m);
    // 等前面保存的浮点结果都能读到，再用整行比例进行第二遍编码。
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t j = 0; j < vectors; ++j) {
        RegTensor<float> x;
        RegTensor<int32_t> q;
        // 取回刚才为了统计峰值而暂存的这一组浮点结果。
        LoadAlign(x, values + j * 64);
        // 用整行共用的放大倍数把浮点值映射到整数范围。
        Mul(x, x, inv, m);
        // 按约定舍入到最近的整数，得到每个通道的编码。
        Cast<int32_t, float, toInteger>(q, x, m);
        // 每个整数只保留一个字节，紧密排列后交给后续计算或传输。
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(codes + j * 64, reinterpret_cast<RegTensor<int8_t>&>(q), m);
    }
}
// 将单行点积还原为投影值，按所在层完成门控激活或回传编码。
template <int stage, bool official = false>
__simd_vf__ inline void ProjectRow(__ubuf__ int32_t* dots, __ubuf__ float* channels, __ubuf__ float* smooth,
                                   __ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scales,
                                   float rowScale, uint16_t vectors)
{
    // 让本次计算覆盖一组浮点通道里的所有值。
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum, one;
    // 为寻找峰值设置起点，普通路径给全零行留一个很小的正下限。
    constexpr bool fixed = stage == Activation ? fixUp : fixDown;
    constexpr int divisor = fixed ? 2 : 1;
    Duplicate(maximum, official ? 0.0f : 1.0e-12f);
    // 准备常数 1，用于计算门控函数的分子。
    Duplicate(one, 1.0f);
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<float> v, magnitude;
        if constexpr (stage == Activation) {
            // 第一层每 128 个门控值后面紧跟配对的 128 个候选值，每轮从两组各取 64 个数。
            const uint32_t gate = (i / 2) * 256 + (i % 2) * 64;
            RegTensor<float> up, z, denom, numerator, sigmoid, multiplier;
            MaskReg positive;
            // 还原第一层的门控值，它决定另一路输出能保留多少。
            Project<official, fixed>(v, dots + (gate) / divisor, channels + gate, rowScale, mask);
            // 读取与门控值配对的另一组输出，作为待筛选的内容。
            Project<official, fixed>(up, dots + (gate + 128) / divisor, channels + gate + 128, rowScale, mask);
            // 取出每个通道在送入第二层前需要乘的调整系数。
            LoadAlign(multiplier, smooth + i * 64);
            // 记下门控值的正负，稍后选择数值更稳定的计算方式。
            Compares<float, CMPMODE::GE>(positive, v, 0.0f, mask);
            // 先取门控值的绝对值，正负输入可以共用一次指数计算。
            Abs(z, v, mask);
            // 把指数的输入限制在零以下，避免指数结果过大。
            Muls(z, z, -1.0f, mask);
            // 计算门控曲线需要的指数项。
            Exp(z, z, mask);
            // 给指数项加 1，得到门控比例的分母。
            Adds(denom, z, 1.0f, mask);
            // 正数用 1 做分子，负数用刚才算出的指数项。
            Select(numerator, one, z, positive);
            // 算出介于 0 和 1 之间的门控比例。
            Div(sigmoid, numerator, denom, mask);
            // 将门控值乘以比例，得到平滑后的门控输出。
            Mul(v, v, sigmoid, mask);
            // 用门控输出逐通道筛选另一组值，完成两路输出的合并。
            Mul(v, v, up, mask);
            // 在应用下一层系数前按 BF16 精度舍入，保持和模型相同的运算顺序。
            RoundBF16(v, mask);
            // 调整各通道的幅度，减小转成整数时少数大值对整行精度的影响。
            Mul(v, v, multiplier, mask);
        } else {
            // 第二层只需把整数点积还原成浮点输出，不再做门控。
            Project<official, fixed>(v, dots + (i * 64) / divisor, channels + i * 64, rowScale, mask);
        }
        // 暂存处理好的通道值，待整行比例确定后直接复用。
        StoreAlign(values + i * 64, v, mask);
        // 比较幅度时忽略正负号，使负的大值同样能决定行比例。
        Abs(magnitude, v, mask);
        // 更新本轮看到的最大幅度，后面用于整行量化。
        Max(maximum, maximum, magnitude, mask);
    }
    if constexpr (official)
        // 按输入分发使用的计算顺序生成第二层整数激活。
        EncodeDispatch(values, codes, scales, maximum, mask, vectors);
    else
        // 压缩这行投影结果，并保存接收端还原它所需的比例。
        Encode<stage == Return, true>(values, codes, scales, maximum, mask, vectors);
}
#endif

// 把矩阵乘算出的一行整数读进核内临时空间，接下来要把它们还原成浮点数。
__aicore__ inline void LoadDots(TQue<QuePosition::VECIN, 4>& inputs, const GlobalTensor<int32_t>& gDot, int row,
                                int inputWidth, int rowStride)
{
    // 给下一行点积分配核内位置，读入时保留当前行。
    auto data = inputs.AllocTensor<int32_t>();
    // 将本行用到的整数点积搬到片上，跳过两行间的空余列。
    DataCopy(data, gDot[row * rowStride], inputWidth);
    // 把已经提交读取的这行交给后续计算，保持原来的行顺序。
    inputs.EnQue(data);
}

#ifdef __DAV_C310_VEC__
// 用四块片上空间交替处理行。读下一行点积、压缩当前行、写上一行结果可以同时进行。
// 点积用完就能读下一行，即使上一行结果尚未写完，也无需让读入一起停下。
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
        // 记下本次实际处理多少行，方便对照每一行的计算时间。
        asc_store_dev(sample + 2, static_cast<int64_t>(limit - first));
    }
#endif
    if (first == limit) {
        // 即使本核没有分到行，也要接收之前已经发出的结果就绪通知。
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
    // 指定矩阵乘写出整数点积的位置，后面按行读这些结果。
    gDot.SetGlobalBuffer(dot);
    // 指向各专家的通道系数，切换专家时从这里取出对应数值。
    gChannels.SetGlobalBuffer(channels);
    // 指定量化后的整数行应该存放在哪里。
    gCodes.SetGlobalBuffer(codes);
    // 指定每行的缩放系数写到哪里，后续按同一行号读取。
    gScales.SetGlobalBuffer(scales);
    int cached[banks] = {-1, -1, -1, -1};
    const int active = limit - first < banks ? limit - first : banks;
    for (int bank = 0; bank < active; ++bank) {
        // 先将输出区标为空闲，第一行量化结果可以直接写入。
        SetFlag<HardEvent::MTE3_V>(bank);
        // 输入区也可以使用，允许立即搬入第一行点积。
        SetFlag<HardEvent::V_MTE2>(bank);
    }
    // 先把几行的读取排好，再一边处理已经到达的行，一边把空出来的位置补满。
    for (int row = first; row < limit + banks; ++row) {
        const int bank = (row - first) % banks;
        // 在当前轮换位置暂存一行点积，其他位置可以同时读写。
        LocalTensor<int32_t> dots(TPosition::VECCALC, bank * bankBytes, width);
        // 同一专家连续几行共用通道比例，等最后一行用完再覆盖。
        const int scaleBank = oneExpert ? 0 : bank;
        // 同一专家的多行可以共用一份系数，预先找好它在片上的位置。
        LocalTensor<float> factors(TPosition::VECCALC, scaleBank * bankBytes + vectorBytes, width);
        if (row >= first + banks) {
            const int source = row - banks;
            if constexpr (ahead) {
                if (source == first) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
                    // 单独量出等待矩阵结果可读的时间，避免将等待算成向量计算。
                    SampleFix(sample);
#else
                    // 确认矩阵结果已经可读，再按行读取配套的缩放系数。
                    WaitFlag<HardEvent::MTE2_S>(7);
#endif
                }
            }
            const int target = destinations[source] & routeMask;
            // 第二层输出按行缩放时一并乘路由权重，省去归约时逐元素的乘法。
            const float ratio = earlyWeight ? rowScales[source] * rowScales[maxRoutes + source] : rowScales[source];
            // 一行整数和它的比例放在一起，写回时再分别存放。
            LocalTensor<int8_t> out(TPosition::VECCALC, bank * bankBytes + 2 * vectorBytes, width + 32);
            // 找到本次量化结果的起点，随后按通道连续写入。
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            auto* record = sample ? sample + 4 + (source - first) : nullptr;
            // 只让负责采样的核写时间记录，避免多个核写到同一位置。
            const bool probe = record && source == first &&
                               (oneExpert ? (workers > 1 ? worker == 0 : get_block_idx() == 15) : worker == 28);
            // 记录本批准备完毕的时刻，便于区分等待和实际计算。
            if (probe) Tick(sample + (oneExpert ? returnWords : tailWords) - 1);
#endif
            // 等本行点积和对应的通道系数都读到片上。
            WaitFlag<HardEvent::MTE2_V>(bank);
            // 确认上一轮的整数结果已写出，当前行才可以使用同一位置。
            WaitFlag<HardEvent::MTE3_V>(bank);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            // 采样开始前先等之前的向量计算结束，避免把前一行的耗时算进来。
            if (probe) FinishVector();
            // 记录向量计算开始提交的时刻，稍后与结束时刻配对。
            const int64_t issuedAt = record ? asc_get_system_cycle() : 0;
#endif
            // 还原第二层这一行的点积，找整行峰值并压缩成待回传的整数。
            ProjectRow<Return>(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()), nullptr, scratch, q,
                               reinterpret_cast<__ubuf__ float*>(q + width), ratio, width / 64);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            // 采样时等本次向量运算真正结束，再记录结束时间。
            if (probe) FinishVector();
            // 将本行向量运算的起止时间放在一起，减少写日志对计算的影响。
            if (record) RecordIssue(record, issuedAt);
#endif
            // 本轮计算已经用完点积，下一行可以提前搬入。
            SetFlag<HardEvent::V_MTE2>(bank);
            // 通知写出单元，量化后的整数和比例都已经准备好。
            SetFlag<HardEvent::V_MTE3>(bank);
            // 等本行整数结果和缩放系数都算完，再开始写回。
            WaitFlag<HardEvent::V_MTE3>(bank);
            // 把本行的整数结果放到目标卡能按顺序读取的位置。
            DataCopy(gCodes[target * width], out, width);
            // 把缩放系数放到相同行号，方便对方逐行还原。
            DataCopyPad(gScales[target], out[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            // 这一行已经写出，下一次计算可以重用结果空间。
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        if (row < limit) {
            const int expert = oneExpert ? expertIndex : expertIds[row];
            // 等上一行点积已经用完，再往原位置读入后面的行。
            WaitFlag<HardEvent::V_MTE2>(bank);
            // 在计算其他行时读入下一行点积，让搬运和量化同时进行。
            DataCopy(dots, gDot[row * width], fixDown ? width / 2 : width);
            if (!fixDown && cached[scaleBank] != expert) {
                // 读取该专家各输出通道的比例，同一专家的相邻行可以复用。
                DataCopy(factors, gChannels[expert * width], width);
                cached[scaleBank] = expert;
            }
            // 让量化计算等到本轮的点积和相应系数都已读入。
            SetFlag<HardEvent::MTE2_V>(bank);
        }
    }
    for (int bank = 0; bank < active; ++bank) {
        // 确认最后一行点积已经用完，输入空间可以交还。
        WaitFlag<HardEvent::V_MTE2>(bank);
        // 等最后一行压缩结果写出，防止退出时覆盖尚未送走的数据。
        WaitFlag<HardEvent::MTE3_V>(bank);
    }
}

// 把同一专家的输入分给多个核，逐行计算门控并压成第二层需要的整数。
// 下一位专家的通道比例可以和当前几行一起提前读取。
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
    // 指定矩阵乘写出整数点积的位置，后面按行读这些结果。
    src.SetGlobalBuffer(dot);
    // 指向各专家的通道系数，切换专家时从这里取出对应数值。
    coeffs.SetGlobalBuffer(channels);
    // 指向量化前各通道共用的调整系数。
    factors.SetGlobalBuffer(smooth);
    // 指定每行的缩放系数写到哪里，后续按同一行号读取。
    ratio.SetGlobalBuffer(scales);
    // 指定量化后的整数行应该存放在哪里。
    dst.SetGlobalBuffer(codes);
    // 相邻专家轮换使用两块空间，当前专家的系数可以留到最后一行。
    LocalTensor<float> channel(TPosition::VECCALC, coeff + (expert % 2) * channelStride, 2 * width);
    // 给中间激活的通道调整系数留出独立空间。
    LocalTensor<float> smoothRow(TPosition::VECCALC, multiplier, width);
    if (expert == 0) {
        // 读入门控和候选值两组通道比例，本专家所有输入行共用。
        if constexpr (!fixUp) DataCopy(channel, coeffs[0], 2 * width);
        // 读取进入第二层前需要乘的通道调整系数。
        DataCopy(smoothRow, factors, width);
    }

    constexpr int packed = multiplier + width * sizeof(float);
    constexpr int meta = packed + maximum * width;
    static_assert(meta + maximum * 32 <= coeff + channelStride);
    static_assert(coeff + channelStride + inputBytes <= 248 * 1024);
    // 把同一专家多行门控值和候选值一起暂存在核内。
    LocalTensor<int32_t> dots(TPosition::VECCALC, 0, maximum * width * 2);
    // 给压缩后的中间激活留出空间，稍后交给第二层。
    LocalTensor<int8_t> out(TPosition::VECCALC, packed, maximum * width);
    // 每行留一份缩放系数，供第二层把整数点积恢复成实际数值。
    LocalTensor<float> ratios(TPosition::VECCALC, meta, maximum * 8);
    // 等矩阵核写完本专家的第一层结果，再读取它的两组输出。
    if (flag >= 0) asc_sync_intra_wait(PIPE_MTE2, flag);
    // 让读取行比例的指令也能看到矩阵结果就绪的消息。
    SetFlag<HardEvent::MTE2_S>(7);
    const int chunks = (rows + rowsPerLoad - 1) / rowsPerLoad;
    for (int b = 0; b < chunks; ++b) {
        const int row = b * rowsPerLoad;
        const int count = rows - row < rowsPerLoad ? rows - row : rowsPerLoad;
        // 一次读入相邻多行中门控和候选值所占的列，跳过行尾的空位。
        constexpr int dotWords = fixUp ? width : 2 * width;
        DataCopy(dots[row * dotWords], src[(first + row) * stride],
                 DataCopyParams{static_cast<uint16_t>(count), dotWords * sizeof(int32_t) / 32,
                                (stride - dotWords) * sizeof(int32_t) / 32, 0});
        // 让量化计算等到本轮的点积和相应系数都已读入。
        SetFlag<HardEvent::MTE2_V>(b);
    }
    if (!fixUp && prefetchNext) {
        // 选另一块空间放下一个专家的系数，避免覆盖当前正在用的那份。
        LocalTensor<float> later(TPosition::VECCALC, coeff + ((expert + 1) % 2) * channelStride, 2 * width);
        // 趁当前专家还在计算，提前取下一专家的通道比例。
        DataCopy(later, coeffs[(expert + 1) * 2 * width], 2 * width);
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (sample) {
        // 记下本次实际处理多少行，方便对照每一行的计算时间。
        asc_store_dev(sample + 2, static_cast<int64_t>(rows));
        // 单独量出等待矩阵结果可读的时间，避免将等待算成向量计算。
        SampleFix(sample);
    } else
#endif
    {
        // 确认矩阵结果已经可读，再按行读取配套的缩放系数。
        WaitFlag<HardEvent::MTE2_S>(7);
    }
    for (int b = 0; b < chunks; ++b) {
        const int row = b * rowsPerLoad;
        const int count = rows - row < rowsPerLoad ? rows - row : rowsPerLoad;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        // 记录本批准备完毕的时刻，便于区分等待和实际计算。
        if (sample && !b && !worker) Tick(sample + activationWords - 1);
#endif
        // 等本批输入行都到齐再开始逐行做门控。
        WaitFlag<HardEvent::MTE2_V>(b);
        for (int i = row; i < row + count; ++i) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            const bool probe = sample && !i && !worker;
            // 采样开始前先等之前的向量计算结束，避免把前一行的耗时算进来。
            if (probe) FinishVector();
            // 记录向量计算开始提交的时刻，稍后与结束时刻配对。
            const int64_t issuedAt = sample ? asc_get_system_cycle() : 0;
#endif
            // 用第一层的门控筛选另一组输出，再压成第二层要用的整数行。
            ProjectRow<Activation>(
                reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()) + i * (fixUp ? width : 2 * width),
                reinterpret_cast<__ubuf__ float*>(channel.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(smoothRow.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(scratch),
                reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()) + i * width,
                reinterpret_cast<__ubuf__ float*>(ratios.GetPhyAddr()) + i * 8, rowScales[first + i], width / 64);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            // 采样时等本次向量运算真正结束，再记录结束时间。
            if (probe) FinishVector();
            // 将本行向量运算的起止时间放在一起，减少写日志对计算的影响。
            if (sample) RecordIssue(sample + 4 + i, issuedAt);
#endif
        }
        // 通知写出单元，量化后的整数和比例都已经准备好。
        SetFlag<HardEvent::V_MTE3>(b);
        // 等这些行的激活和缩放系数都算好，再一起写出。
        WaitFlag<HardEvent::V_MTE3>(b);
        // 把这一批整数激活连续写到第二层输入区。
        DataCopy(dst[(first + row) * width], out[row * width], width * count);
        // 按相同行号写出每行的比例，跳过临时区里的对齐空隙。
        DataCopyPad(ratio[first + row], ratios[row * 8], {static_cast<uint16_t>(count), 4U, 0U, 0U, 0U});
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // 记录本批向量处理和结果写出的进度，便于分析尾部时间。
    if (sample) Tick(sample + 3);
#endif
    // 在最后一批写入之后放置标记，方便复用暂存区前确认。
    SetFlag<HardEvent::MTE3_MTE2>(6);
    // 确认这一批的结果已写完，下一批才可复用片上空间。
    WaitFlag<HardEvent::MTE3_MTE2>(6);
}

// 一次处理同一专家连续几行，换专家时才更新通道系数。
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
        // 记下本次实际处理多少行，方便对照每一行的计算时间。
        asc_store_dev(sample + 2, static_cast<int64_t>(limit - first));
    }
#endif
    if (first == limit) {
        // 即使本核没有分到行，也要接收之前已经发出的结果就绪通知。
        if constexpr (ahead) WaitFlag<HardEvent::MTE2_S>(7);
        return;
    }
    const int inputWidth = stage == Activation ? width * 2 : width;
    constexpr bool fixed = stage == Activation ? fixUp : fixDown;
    const int dotWords = fixed ? inputWidth / 2 : inputWidth;
    const int rowStride = dotStride ? dotStride : inputWidth;
    TPipe pipe;
    TQue<QuePosition::VECIN, 4> inputs;
    TQue<QuePosition::VECIN, 1> coefficients;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    // 同时容纳四行点积，计算当前行时提前搬入后续行。
    pipe.InitBuffer(inputs, 4, inputWidth * sizeof(int32_t));
    // 相邻行属于同一专家时，只保留并复用一份通道系数。
    pipe.InitBuffer(coefficients, 1, inputWidth * sizeof(float));
    // 两块空间交替保存量化行，上一行写出时可以继续算下一行。
    pipe.InitBuffer(outputs, 2, width + 32);
    // 做门控时额外留出一行保存通道系数，回传时只需中间值。
    pipe.InitBuffer(scratch, (stage == Activation ? 2 : 1) * width * 4);
    // 取出片上工作区，用来暂存中间结果和通道系数。
    auto values = scratch.Get<float>();
    GlobalTensor<int32_t> gDot;
    GlobalTensor<float> gChannels, gScales, gSmooth;
    GlobalTensor<int8_t> gCodes;
    // 指定矩阵乘写出整数点积的位置，后面按行读这些结果。
    gDot.SetGlobalBuffer(dot);
    // 指向各专家的通道系数，切换专家时从这里取出对应数值。
    gChannels.SetGlobalBuffer(channels);
    // 指定量化后的整数行应该存放在哪里。
    gCodes.SetGlobalBuffer(codes);
    // 指定每行的缩放系数写到哪里，后续按同一行号读取。
    gScales.SetGlobalBuffer(scales);
    if constexpr (stage == Activation) {
        // 指向量化前各通道共用的调整系数。
        gSmooth.SetGlobalBuffer(smooth);
        // 为这一批的所有输入行一次读入共用的平滑系数。
        DataCopy(values[width], gSmooth, width);
    }
    // 先读入第一行点积，让后面的计算有数据可用。
    LoadDots(inputs, gDot, first, dotWords, rowStride);
    // 如果还有第二行就提前读入，第一行计算时无需再等它。
    if (first + 1 < limit) LoadDots(inputs, gDot, first + 1, dotWords, rowStride);
    // 有第三行时也先排入读取队列，保持三行轮换。
    if (first + 2 < limit) LoadDots(inputs, gDot, first + 2, dotWords, rowStride);
    if constexpr (ahead) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        // 单独量出等待矩阵结果可读的时间，避免将等待算成向量计算。
        SampleFix(sample);
#else
        // 确认矩阵结果已经可读，再按行读取配套的缩放系数。
        WaitFlag<HardEvent::MTE2_S>(7);
#endif
    }
    LocalTensor<float> channel;
    int previous = -1;
    for (int row = first; row < limit; ++row) {
        const int expert = expertIds[row];
        if (!fixed && expert != previous) {
            // 用完当前专家的通道系数后再释放，避免重复读取。
            if (row != first) coefficients.FreeTensor(channel);
            // 为新专家的系数分配片上位置。
            auto next = coefficients.AllocTensor<float>();
            // 专家发生变化时才读入新系数，同一专家的后续行可以复用。
            DataCopy(next, gChannels[expert * inputWidth], inputWidth);
            // 将新读入的系数交给下一行计算使用。
            coefficients.EnQue(next);
            // 等当前专家的系数可读，再与点积配对。
            channel = coefficients.DeQue<float>();
            previous = expert;
        }
        // 处理当前行的同时，提前读入往后数第三行的矩阵乘结果。
        if (row + 3 < limit) LoadDots(inputs, gDot, row + 3, dotWords, rowStride);
        const float rowScale = rowScales[row];
        const int target = destinations == nullptr ? row : destinations[row];
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        auto* record = sample ? sample + 4 + (row - first) : nullptr;
        const bool probe = record && row == first && worker == 0;
        // 记录本批准备完毕的时刻，便于区分等待和实际计算。
        if (probe) Tick(sample + activationWords - 1);
#endif
        // 按先后顺序取出下一行已搬好的点积。
        auto data = inputs.DeQue<int32_t>();
        // 为当前行申请输出位置，避免覆盖上一行正在写出的结果。
        auto out = outputs.AllocTensor<int8_t>();
        // 找到当前行的点积在核内的位置。
        auto* dots = reinterpret_cast<__ubuf__ int32_t*>(data.GetPhyAddr());
        // 找到保留浮点中间结果的空间，先在这里统计整行的峰值。
        auto* temp = reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr());
        // 取得整数结果的写入起点，末尾另外留出一份比例的位置。
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        // 采样开始前先等之前的向量计算结束，避免把前一行的耗时算进来。
        if (probe) FinishVector();
        // 记录向量计算开始提交的时刻，稍后与结束时刻配对。
        const int64_t issuedAt = record ? asc_get_system_cycle() : 0;
#endif
        // 根据所在层，把本行处理成第二层的输入或准备发回的专家结果。
        auto* coefficient = fixed ? temp : reinterpret_cast<__ubuf__ float*>(channel.GetPhyAddr());
        ProjectRow<stage, official>(dots, coefficient, temp + width, temp,
                                    q, reinterpret_cast<__ubuf__ float*>(q + width), rowScale, width / 64);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        // 采样时等本次向量运算真正结束，再记录结束时间。
        if (probe) FinishVector();
        // 将本行向量运算的起止时间放在一起，减少写日志对计算的影响。
        if (record) RecordIssue(record, issuedAt);
#endif
        // 点积已用完，释放输入位置以便提前读取后面的行。
        inputs.FreeTensor(data);
        // 把生成的整数行及比例交给写出单元。
        outputs.EnQue(out);
        // 取出已经算好的那行结果，准备按目标地址写回。
        auto ready = outputs.DeQue<int8_t>();
        // 把本行的整数结果放到目标卡能按顺序读取的位置。
        DataCopy(gCodes[target * width], ready, width);
        // 把缩放系数放到相同行号，方便对方逐行还原。
        DataCopyPad(gScales[target], ready[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
        // 行数据和比例都写出后再交还输出位置。
        outputs.FreeTensor(ready);
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // 记录本批向量处理和结果写出的进度，便于分析尾部时间。
    if (sample) Tick(sample + 3);
#endif
    // 用完当前专家的通道系数后再释放，避免重复读取。
    if constexpr (!fixed) coefficients.FreeTensor(channel);
}
#endif

// 对分组矩阵乘的输出执行向量后处理，生成下一层或回传所需的量化行。
template <int stage>
__global__ __aicore__ void LiquidProjection(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                            __gm__ int32_t* expertIds, __gm__ int64_t* ends, __gm__ float* smooth,
                                            __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* destinations,
                                            int count, int width LIQUID_TRACE_PARAM)
{
    // 这一步只需向量计算，矩阵核留给矩阵乘。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 分开记录第一层激活和第二层回传量化，便于找出耗时较长的环节。
    LIQUID_TRACE_SCOPE(stage == Activation ? TraceStage::ActivationQuant : TraceStage::ReturnQuant, GetBlockIdx());
    // 按各专家实际的行数分工，只处理已经计算出的行。
    ProjectRows<stage>(dot, channels, rowScales, expertIds, smooth, codes, scales, destinations, 0, ends[count - 1],
                       width);
#endif
}
}  // namespace row_quant

// 第一层需要用平滑系数调整中间结果，第二层直接把结果压缩到回传位置。
extern "C" void liquid_static_epilogue(void* stream, int32_t* dot, float* channels, float* rowScales,
                                       int32_t* expertIds, int64_t* ends, float* smooth, int8_t* q, float* s,
                                       int32_t* destinations, int local, int width LIQUID_TRACE_HOST_PARAM)
{
    if (smooth != nullptr) {
        // 按当前输入宽度启动门控和逐行量化，准备第二层的输入。
        row_quant::LiquidProjection<Activation><<<blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, smooth, q, s, destinations, local, width LIQUID_TRACE_ARG);
    } else {
        // 按当前输出宽度启动第二层结果的还原和压缩，便于跨卡回传。
        row_quant::LiquidProjection<Return><<<blocks, nullptr, stream>>>(
            dot, channels, rowScales, expertIds, ends, nullptr, q, s, destinations, local, width LIQUID_TRACE_ARG);
    }
}
}  // namespace liquid256
