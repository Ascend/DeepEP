#pragma once

#include "kernels/mega_moe_urma/stage/mega_moe_int4_short_combine.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/mega_moe_int4_grouped_matmul.hpp"
#include "kernels/mega_moe_urma/epilogue/block_epilogue_activation_int4.hpp"

namespace MegaMoeInt4::gmm {
// 小批量的输入已经按专家排好。两个向量核分摊权重展开，其中一个算中间激活时，另一个可以先读第二层权重。
template <uint32_t width, uint32_t hidden, uint32_t banks, bool packets = false>
__aicore__ inline void ShortBody(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
                                 __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                 __gm__ int32_t* expertIds, __gm__ float* smooth, __gm__ int8_t* codes,
                                 __gm__ float* scales, __gm__ int32_t* completion, __gm__ uint8_t* down,
                                 __gm__ uint8_t* downParams, __gm__ float* downChannels, __gm__ int8_t* txQ,
                                 __gm__ float* txS, __gm__ int32_t* index, int experts LIQUID_TRACE_PARAM)
{
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    // 初始化本核的计算和搬运状态，准备在同一任务里配合执行两层计算。
    asc_init();
    const uint32_t worker = get_block_idx();
    const int rows = ends[experts - 1];
    const Boundary last{experts, rows};
    Projection up{x, packed, params, 2 * hidden, width, width, worker};
    Projection reduce{codes, down, downParams, width, hidden, width, worker};
    up.shortPrime = packets;
    up.smallRank = reduce.smallRank = packets && banks == 5;
    uint32_t sequence = 0;
#ifdef __DAV_C310_VEC__
    // 只让一个核清零计数器，随后用它统计有多少核已经写好中间结果。
    if (worker == 0 && get_subblockid() == 1) AscendC::WriteGmBypassDCache(completion, 0);
#endif
    // 给第一层的输入和权重预留可轮流使用的片上空间，第一批可以直接写入。
    OpenRing<banks, false>();
    // 按每个专家实际收到的行数计算第一层，得到门控和待筛选的两组数。
    RunGmm<banks, Pass::Standalone>(up, ends, dot, experts, {0, 0}, last, 0, sequence LIQUID_TRACE_ARG, expertIds);
    // 等第一层读完最后几块权重，再把暂存空间让给激活计算。
    CloseRing<banks, false>();
    // 等各核写完同一行的不同列，随后才能用完整的一行做量化。
    AscendC::SyncAll<false>();
#ifdef __DAV_C310_VEC__
    // 把第一层结果交给第二个向量核做门控，另一个核可以先准备下一层权重。
    if (get_subblockid() == 1) {
        // 记录第一层结果经过门控并压成第二层输入所花的时间。
        LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, worker);
#ifdef DEEPEP_LIQUID_TRACE
        // 记下小批量路径只处理一个整体，便于和分批计算对照。
        asc_store_dev(timer.record + 2, static_cast<int64_t>(1));
#endif
        // 用门控值筛选第一层输出，再逐行压成第二层要用的整数输入。
        row_quant::ProjectRows<Activation, false, packets>(dot, channels, rowScales, expertIds, smooth, codes, scales,
                                                           nullptr, 0, rows, hidden, worker, get_block_num(), width);
        // 将完成标记放在最后一次写入之后，方便发送前核对数据是否齐全。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        // 确认中间结果已经写完，第二层才能从这些位置读取。
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        // 每个核写完自己的激活后把完成数加一，供第二层检查是否已经收齐。
        AscendC::AtomicAdd(completion, 1);
    }
#endif
    sequence = 0;
    // 为第二层权重准备可交替读写的空间，可以先读权重再等激活。
    OpenRing<banks, false>();
#ifdef __DAV_C310_CUBE__
#ifdef DEEPEP_LIQUID_TRACE
    auto* wait = trace + (static_cast<int>(TraceStage::Gmm2) * TraceSpan::lanes + worker) * TraceSpan::words;
    // 标记开始等各核交付中间结果的时刻。
    asc_store_dev(wait + 189, asc_get_system_cycle());
#endif
    // 等全部参与核写好中间激活，第二层要用到它们合起来的一整行。
    while (AscendC::ReadGmBypassDCache(completion) < get_block_num()) {
    }
    // 所有中间行就绪后，通知第二层可以开始搬入。
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    // 收到激活已经算好的信号后，才开始读取第二层输入。
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
#endif
    // 用刚生成的中间激活和第二层权重计算每个专家的输出。
    RunGmm<banks, Pass::Standalone>(reduce, ends, dot, experts, {0, 0}, last, 0, sequence LIQUID_TRACE_ARG, expertIds);
    // 等第二层的最后一次写回结束，才能复用权重暂存区。
    CloseRing<banks, false>();
    // 等各核补齐第二层的所有列，随后按整行计算量化比例。
    AscendC::SyncAll<false>();
#ifdef __DAV_C310_VEC__
    // 确定当前向量核负责哪几行，两核分担回传时的量化工作。
    const int lane = 2 * worker + get_subblockid();
    // 记录第二层结果从点积转换为回传整数行的时间。
    LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, lane);
    if constexpr (!packets) {
        // 把每行专家结果压成整数，并按来源卡放好，方便发回原卡。
        row_quant::ProjectRows<Return>(dot, downChannels, scales, expertIds, nullptr, txQ, txS, index, 0, rows, width,
                                       lane, 2 * get_block_num());
    }
#endif
#endif
}
// 按短批次的形状启动混合核，让矩阵计算与向量后处理共用一条流水。
template <uint32_t width, uint32_t hidden, uint32_t banks>
__aicore__ inline void LiquidShortMix(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
                        __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
                        __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* completion,
                        __gm__ uint8_t* down, __gm__ uint8_t* downParams, __gm__ float* downChannels,
                        __gm__ int8_t* txQ, __gm__ float* txS, __gm__ int32_t* index, int experts LIQUID_TRACE_PARAM)
{
    // 在一个任务中串起小批量的两次矩阵乘和中间激活，减少分开启动的开销。
    ShortBody<width, hidden, banks>(x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales,
                                    completion, down, downParams, downChannels, txQ, txS, index,
                                    experts LIQUID_TRACE_ARG);
}

#ifdef __DAV_C310_VEC__
// 先用第一层的一半结果决定另一半保留多少，再压成第二层能直接用的整数。
__aicore__ inline void OwnerActivation(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* sx,
                                       __gm__ float* smooth, __gm__ int8_t* q, __gm__ float* sf, int e, int begin,
                                       int end)
{
    constexpr int I = MegaMoeUrma::kInt4Case3.intermediate, H = case3Width, chunk = 6;
    // 临时保存第一层的两组输出，后面按行配对做门控计算。
    LocalTensor<int32_t> dx(TPosition::VECCALC, 0, chunk * 2 * I);
    // 把门控和候选值对应的比例放在一起。
    LocalTensor<float> co(TPosition::VECCALC, 65536, 2 * I);
    // 单独保存这一层共用的通道调整系数，避免每行都读一遍。
    LocalTensor<float> sm(TPosition::VECCALC, 77824, I);
    // 暂存一行门控后的结果，先找整行峰值再统一量化。
    LocalTensor<float> temp(TPosition::VECCALC, 86016, I);
    // 为门控后准备交给第二层的整数行留出位置。
    LocalTensor<int8_t> out(TPosition::VECCALC, 94208, chunk * I);
    // 每行的缩放系数分别对齐存放，便于随后连续写出。
    LocalTensor<float> ratios(TPosition::VECCALC, 106496, chunk * 8);
    GlobalTensor<int32_t> d;
    // 指向第一层算出的整数点积，按本核负责的行读取。
    d.SetGlobalBuffer(dot);
    GlobalTensor<float> cs, ss, fs;
    // 按专家编号定位两组通道的缩放系数。
    cs.SetGlobalBuffer(channels + e * 2 * I);
    // 取这一层的通道调整系数，供多行共用。
    ss.SetGlobalBuffer(smooth);
    // 指定第二层从哪里读取每行的量化比例和整数输入。
    fs.SetGlobalBuffer(sf);
    GlobalTensor<int8_t> qo;
    // 指定第二层从哪里读取每行的量化比例和整数输入。
    qo.SetGlobalBuffer(q);
    // 一次取回门控和候选值两组系数，同一专家的多行可以共用。
    DataCopy(co, cs, 2 * I);
    // 取回第二层输入量化前需要的通道调整系数。
    DataCopy(sm, ss, I);
    for (int row = begin; row < end; row += chunk) {
        const uint16_t count = end - row < chunk ? end - row : chunk;
        // 只读取每行有用的两组第一层结果，跳过行尾空余位置。
        DataCopy(dx, d[row * H], DataCopyParams{count, 2 * I * 4 / 32, (H - 2 * I) * 4 / 32, 0});
        // 把输入已经读齐的消息交给负责计算的向量单元。
        SetFlag<HardEvent::MTE2_V>(0);
        // 等这一批的点积和各通道系数都到齐再做门控。
        WaitFlag<HardEvent::MTE2_V>(0);
        for (int j = 0; j < count; ++j) {
            // 用门控决定另一组输出保留多少，然后量化成第二层要用的整数行。
            row_quant::ProjectRow<Activation, true>(
                reinterpret_cast<__ubuf__ int32_t*>(dx.GetPhyAddr()) + j * 2 * I,
                reinterpret_cast<__ubuf__ float*>(co.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(sm.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(temp.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()) + j * I,
                reinterpret_cast<__ubuf__ float*>(ratios.GetPhyAddr()) + j * 8, sx[row + j], I / 64);
        }
        // 算出这一批结果后通知搬运单元，可以开始写出。
        SetFlag<HardEvent::V_MTE3>(0);
        // 等这一批的门控及量化全部完成再写回。
        WaitFlag<HardEvent::V_MTE3>(0);
        // 把连续几行整数激活交给第二层。
        DataCopy(qo[row * I], out, count * I);
        // 按同一行号交付每行的缩放系数。
        DataCopyPad(fs[row], ratios, {count, 4U, 0U, 0U, 0U});
        // 标出这一批数据已经送完，下一批可以复用原来的空间。
        SetFlag<HardEvent::MTE3_MTE2>(0);
        // 等这批输入已经写完，才能重用空间处理下一批。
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
    // 用矩阵核编号分配专家，确定本核需要执行哪两层计算。
    const int e = get_block_idx();
    if (e >= case3Local) return;
    const int begin = e ? ends[e - 1] : 0, end = ends[e];
    if (end == begin) return;
    Projection up{x, w1, p1, 2 * MegaMoeUrma::kInt4Case3.intermediate, case3Width, case3Width, 0}, dn{qa, w2, p2, case3Width, MegaMoeUrma::kInt4Case3.intermediate, case3Width, 0};
    uint32_t seq = 0;
    // 允许两组核轮流填充空闲的片上位置，让读取和矩阵乘同时进行。
    OpenRing<banks, false>();
    {
#ifdef __DAV_C310_CUBE__
        // 分别记录矩阵核计算第一层和向量核准备权重的时间。
        LIQUID_TRACE_SCOPE(TraceStage::Gmm1, e);
#else
        // 分别记录矩阵核计算第一层和向量核准备权重的时间。
        LIQUID_TRACE_SCOPE(TraceStage::Gmm1, 28 + e * 2 + get_subblockid());
#endif
        for (int row = begin; row < end; row += 256)
            for (int c = 0; c < 10; ++c)
                // 用本专家的输入和第一层权重计算本核分到的输出列。
                IssueColumn<banks, false>(up, ends, dot, e, c, row, end - row > 256 ? 256 : end - row, seq, 0, true);
#ifdef __DAV_C310_VEC__
        // 把最后几块提前读到的权重也送去计算，避免遗漏末尾的列。
        FinishWeights<banks, false>(0, seq);
#endif
    }
    // 等矩阵核用完这一层的最后一块数据，再收回临时空间。
    CloseRing<banks, false>();
#ifdef __DAV_C310_CUBE__
    // 通知负责门控的向量核，第一层结果已经写好。
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, 14));
#else
    // 由配对向量核中的一个负责两层之间的门控，避免同一行算两次。
    if (get_subblockid() == 1) {
        // 单独记录两层之间的门控和量化时间。
        LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, e);
        // 等配对的矩阵核交付本专家的第一层结果。
        asc_sync_intra_wait(PIPE_MTE2, 14);
        // 把读取完成的时间点标出来，避免后面使用尚未搬完的数据。
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(7);
        // 确认点积已经可读，再取出这一行的比例。
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
        // 由本专家对应的向量核做门控和量化，生成第二层的输入。
        OwnerActivation(dot, c1, sx, smooth, qa, sa, e, begin, end);
        // 告诉配对的矩阵核，第二层输入已经可以读取。
        asc_sync_intra_arrive(PIPE_MTE3, 14);
    }
#endif
    seq = 0;
    // 允许两组核轮流填充空闲的片上位置，让读取和矩阵乘同时进行。
    OpenRing<banks, false>();
#ifdef __DAV_C310_CUBE__
    // 等本专家的中间结果准备好，第二层就能开始。
    asc_sync_intra_wait(PIPE_MTE2, PeerFlag(1, 14));
    // 分别记录矩阵核计算第二层和向量核准备权重的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Gmm2, e);
#else
    // 分别记录矩阵核计算第二层和向量核准备权重的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Gmm2, 28 + e * 2 + get_subblockid());
#endif
    for (int row = begin; row < end; row += 256)
        for (int c = 0; c < 15; ++c)
            // 计算本专家第二层中分给这个核的列。
            IssueColumn<banks, false>(dn, ends, dot, e, c, row, end - row > 256 ? 256 : end - row, seq, 0, true);
#ifdef __DAV_C310_VEC__
    // 把最后几块提前读到的权重也送去计算，避免遗漏末尾的列。
    FinishWeights<banks, false>(0, seq);
#endif
    // 等矩阵核用完这一层的最后一块数据，再收回临时空间。
    CloseRing<banks, false>();
#ifdef __DAV_C310_CUBE__
    // 通知第一个向量核可以开始为本专家准备回传。
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, 14));
    // 通知配对的另一个向量核分担其余回传行。
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, 14));
#else
    // 等矩阵核把第二层结果写好，才开始读取。
    asc_sync_intra_wait(PIPE_MTE2, 14);
    // 把读取完成的时间点标出来，避免后面使用尚未搬完的数据。
    SetFlag<HardEvent::MTE2_S>(6);
    // 确保读取行信息的指令也排在第二层写回之后。
    WaitFlag<HardEvent::MTE2_S>(6);
    // 只有本专家命中的行可以先发，其他行留到所有相关专家都算完后再合并。
    SendPeerRows<bs, 1>(base, w, map, dot, c2, sa, end, get_subblockid(), begin, 2, e);
    // 在最后一次发送之后放置完成标记，稍后再向对方确认。
    SetFlag<HardEvent::MTE3_S>(6);
    // 确认已发出的这些行写完，再复用临时空间。
    WaitFlag<HardEvent::MTE3_S>(6);
#endif

#endif
}

// 组织短批分发、接收端建表、专家计算和卡内加权归并，返回后按卡序规约。
template <int bs>
__aicore__ inline void LiquidRouteShortPeerFold(__gm__ int8_t* rx, __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ int64_t* ends,
                                  __gm__ int32_t* dot, __gm__ float* c1, __gm__ float* sx, __gm__ int32_t* experts,
                                  __gm__ float* smooth, __gm__ int8_t* qa, __gm__ float* sa, __gm__ int32_t* completion,
                                  __gm__ uint8_t* base, __gm__ int8_t* input, __gm__ float* inputScale,
                                  __gm__ int32_t* stats, __gm__ int32_t* map, __gm__ uint8_t* w2, __gm__ uint8_t* p2,
                                  __gm__ float* c2, __gm__ int32_t* ids, __gm__ float* weights, __gm__ bfloat16_t* out,
                                  Wire w LIQUID_TRACE_PARAM)
{
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    // 初始化本核的搬运和计算状态，为同时分发和预读权重做准备。
    asc_init();
#ifdef __DAV_C310_VEC__
    // 向各卡发送输入与路由信息，再从收到的报文中筛出本卡要算的行。
    StageToken<bs>(base, ids, input, inputScale, ends, map, experts, stats, rx, sx, w,
                   get_block_idx() * 2 + get_subblockid(), w1, p1, weights LIQUID_TRACE_ARG);
#endif
#ifdef __DAV_C310_CUBE__
    if constexpr (bs > 1) {
        // 各卡交换专家编号时，一级缓存里给激活留的位置还空着，可以先用来读一小部分第一层权重。
        auto* scratch = reinterpret_cast<__cbuf__ uint8_t*>(5 * tileBytes);
        // 根据核编号确定先读哪个专家的第一层权重。
        for (int j = get_block_idx() >= 8 ? 5 : 0; j < 15; j += 5) {
            // 按核编号找到这一轮要提前读入的五块权重。
            const int tileId = get_block_idx() * 15 + j;
            // 等待路由信息时先把第一层最可能用到的几块权重读到一级缓存。
            asc_copy_gm2l1_align(scratch, w1 + tileId * 32768, 1, 5 * 32768, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
            // 把同一批权重的分组参数一并提前读入。
            asc_copy_gm2l1_align(scratch, p1 + tileId * 2048, 1, 5 * 2048, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
        }
        // 把读取完成的时间点标出来，避免后面使用尚未搬完的数据。
        SetFlag<HardEvent::MTE2_S>(7);
        // 确认预读结束，后续计算才能复用这一片一级缓存。
        WaitFlag<HardEvent::MTE2_S>(7);
    }
#endif
    // 等本地行号表和预读都准备好，让所有核依据同一份负载分工。
    AscendC::SyncAll<false>();
    // 每张卡按自己本轮的命中情况选择分工，卡内所有核都要采用同一种方式。
    bool owned = false;
    if constexpr (bs >= ownerBatch) {
        int begin = 0, active = 0, peak = 0;
#pragma unroll 4
        for (int e = 0; e < case3Local; ++e) {
            int end = static_cast<int>(ends[e]), n = end - begin;
            active += (n != 0);
            peak = n > peak ? n : peak;
            begin = end;
        }
        // 每个专家的两个向量核各处理最多四行。只有少数专家有输入，或某个专家行数超过满载均值两倍时，
        // 改用全部 28 个矩阵核和 56 个向量核分摊工作。
        owned = active >= 22 && peak <= 8 && peak * case3Local <= 2 * begin;
    }
    if (owned) {
        // 专家负载合适时，给各专家分配固定的核，连续做完两层和可提前发送的行。
        OwnerBody<bs, 5>(rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa, w2, p2, base, w, map,
                         c2 LIQUID_TRACE_ARG);
        // 等各专家写完自己的结果，多个专家命中同一输入时才能一起求和。
        AscendC::SyncAll<false>();
    } else {
        // 如果输入集中在少数专家，就把两层矩阵乘分给全部计算核，让空闲核也能帮忙。
        ShortBody<case3Width, MegaMoeUrma::kInt4Case3.intermediate, (bs > 1 ? 5 : 3), true>(rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa,
                                                      completion, w2, p2, c2, rx, sx, map, case3Local LIQUID_TRACE_ARG);
    }
#ifdef __DAV_C310_VEC__
    // 把矩阵核编号和配对的向量核编号合成唯一编号，均分回传工作。
    const int physical = 2 * get_block_idx() + get_subblockid();
    if (owned)
        // 只为还没发送的多专家命中行做本卡加权和，再一次发回。
        SendPeerRows<bs, 2>(base, w, map, dot, c2, sa, ends[23], physical);
    else
        // 统一处理所有输入的回传，每条输入向它的来源卡只发一份结果。
        SendPeerRows<bs, 0>(base, w, map, dot, c2, sa, ends[23], physical);
    // 等本卡写完全部结果，再通知其他卡读取。
    // 在最后一次发送之后放置完成标记，稍后再向对方确认。
    SetFlag<HardEvent::MTE3_S>(1);
    // 确认本核负责的所有回传都已经写出。
    WaitFlag<HardEvent::MTE3_S>(1);
    // 等其他核也写完回传数据，再向各卡通知结果已经到齐。
    SyncAll<true>();
    // 从各卡取回本卡输入的加权结果，按固定顺序相加并写出。
    CombinePackets(base, ids, out, w, physical LIQUID_TRACE_ARG);
#endif
#endif
}
}  // namespace MegaMoeInt4::gmm
