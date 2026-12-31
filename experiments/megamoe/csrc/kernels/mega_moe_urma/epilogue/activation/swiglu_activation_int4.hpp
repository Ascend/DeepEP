#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_int4_compute_contract.hpp"

namespace MegaMoeInt4::row_quant {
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
template <bool official>
__simd_callee__ inline void Project(RegTensor<float>& result, __ubuf__ int32_t* dots, __ubuf__ float* channels,
                                    float scale, MaskReg& mask)
{
    if constexpr (useFixpipe) {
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
    // 按 INT32 地址索引时，两个 FP16 点积只占一个位置。
    constexpr int divisor = useFixpipe ? 2 : 1;
    // 为寻找峰值设置起点，普通路径给全零行留一个很小的正下限。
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
            Project<official>(v, dots + gate / divisor, channels + gate, rowScale, mask);
            // 读取与门控值配对的另一组输出，作为待筛选的内容。
            Project<official>(up, dots + (gate + 128) / divisor, channels + gate + 128, rowScale, mask);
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
            Project<official>(v, dots + (i * 64) / divisor, channels + i * 64, rowScale, mask);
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
}  // namespace MegaMoeInt4::row_quant
