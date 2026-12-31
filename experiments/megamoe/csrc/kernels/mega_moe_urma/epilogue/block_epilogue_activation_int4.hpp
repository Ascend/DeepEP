#pragma once

#include "kernels/mega_moe_urma/epilogue/activation/swiglu_activation_int4.hpp"

namespace MegaMoeInt4::row_quant {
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
                                           int expertIndex = -1, __gm__ int64_t* sample = nullptr)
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
            const float ratio = jointMode ? rowScales[source] * rowScales[maxRoutes + source] : rowScales[source];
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
            DataCopy(dots, gDot[row * width], useFixpipe ? width / 2 : width);
            if (!useFixpipe && cached[scaleBank] != expert) {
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
                                      bool prefetchNext, __gm__ int64_t* sample = nullptr)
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
        if constexpr (!useFixpipe) DataCopy(channel, coeffs[0], 2 * width);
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
        constexpr int dotWords = useFixpipe ? width : 2 * width;
        DataCopy(dots[row * dotWords], src[(first + row) * stride],
                 DataCopyParams{static_cast<uint16_t>(count), dotWords * sizeof(int32_t) / 32,
                                (stride - dotWords) * sizeof(int32_t) / 32, 0});
        // 让量化计算等到本轮的点积和相应系数都已读入。
        SetFlag<HardEvent::MTE2_V>(b);
    }
    if (!useFixpipe && prefetchNext) {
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
                reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()) + i * (useFixpipe ? width : 2 * width),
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
                                   int dotStride = 0, __gm__ int64_t* sample = nullptr)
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
    const int dotWords = useFixpipe ? inputWidth / 2 : inputWidth;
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
        if (!useFixpipe && expert != previous) {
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
        auto* coefficient = useFixpipe ? temp : reinterpret_cast<__ubuf__ float*>(channel.GetPhyAddr());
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
    if constexpr (!useFixpipe) coefficients.FreeTensor(channel);
}
#endif

// 对分组矩阵乘的输出执行向量后处理，生成下一层或回传所需的量化行。
template <int stage>
__aicore__ inline void LiquidProjection(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                            __gm__ int32_t* expertIds, __gm__ int64_t* ends, __gm__ float* smooth,
                                            __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* destinations,
                                            int count, int width LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    // 分开记录第一层激活和第二层回传量化，便于找出耗时较长的环节。
    LIQUID_TRACE_SCOPE(stage == Activation ? TraceStage::ActivationQuant : TraceStage::ReturnQuant, GetBlockIdx());
    // 按各专家实际的行数分工，只处理已经计算出的行。
    ProjectRows<stage>(dot, channels, rowScales, expertIds, smooth, codes, scales, destinations, 0, ends[count - 1],
                       width);
#endif
}
}  // namespace MegaMoeInt4::row_quant
