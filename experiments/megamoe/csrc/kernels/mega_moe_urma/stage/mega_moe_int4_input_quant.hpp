#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_int4_compute_contract.hpp"

namespace MegaMoeInt4 {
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
__aicore__ inline void LiquidQuantRow(__gm__ bfloat16_t* input, __gm__ const float* smooth,
                                          __gm__ int8_t* codes, __gm__ float* scales, int rows LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    // 记录压缩输入的耗时，便于判断小批量的启动开销。
    LIQUID_TRACE_SCOPE(TraceStage::InputQuant, GetBlockIdx());
    auto* partial = reinterpret_cast<__ubuf__ float*>(0);
    // 每个核独立计算这一行的最大绝对值，再用同一比例压缩各列。
    Simt::VF_CALL<QuantRow<width, g64Dispatch>>(Simt::Dim3{threads}, input, smooth, codes, scales, rows, partial);
#endif
}
}  // namespace MegaMoeInt4
