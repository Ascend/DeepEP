#pragma once

#include "kernels/mega_moe_urma/stage/mega_moe_int4_prefetch.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/mega_moe_int4_grouped_matmul.hpp"
#include "kernels/mega_moe_urma/epilogue/block_epilogue_activation_int4.hpp"

namespace liquid256::gmm {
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
    // 用当前核的编号查找分给它的专家、输入行或通信目标。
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
// 最后两个专家由 28 个已经用完权重的核和 12 个负责激活的核共同准备回传。
constexpr int tailReady = 14;
constexpr int peerOwners = 16;
static_assert(tailLanes <= 28);
// 在不同核组上处理最后两个专家的回传量化，等待两组都写完再允许合并发送。
__aicore__ inline void QuantizeTail(__gm__ int64_t* ends, __gm__ int32_t* dot, __gm__ float* channels,
                                    __gm__ float* scales, __gm__ int32_t* expertIds, __gm__ int8_t* txQ,
                                    __gm__ float* txS, __gm__ int32_t* index, int width LIQUID_TRACE_PARAM)
{
    constexpr int last = streamExperts - 1;
    // 用当前核的编号查找分给它的专家、输入行或通信目标。
    const int block = get_block_idx();
    // 判断本核之前负责门控还是权重，按这个分工决定接下来帮哪个专家收尾。
    const bool activationLane = get_subblockid() == 1;
    // 给刚完成权重处理的核重新编号，和负责激活的核分担最后两个专家。
    const int lane = activationLane ? get_block_num() + block - peerOwners : TailOrder(block);
    const int expert = lane < tailLanes ? last - 1 : last;
#ifdef DEEPEP_LIQUID_TRACE
    // 同一对向量核把各自的处理时间写在不同位置，防止覆盖。
    auto* markers = trace +
                    (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + block) * TraceSpan::words +
                    (activationLane ? 104 : 100);
    // 记录等最后两个专家的第二层结果写完用了多久。
    asc_store_dev(markers, asc_get_system_cycle());
#endif
    // 等本核分到的那个专家算完第二层，就开始处理它的回传结果。
    WaitProjection(activationLane ? downFlag + last % streamLead : tailFlag);
#ifdef DEEPEP_LIQUID_TRACE
    // 记录等最后两个专家的第二层结果写完用了多久。
    asc_store_dev(markers + 1, asc_get_system_cycle());
#endif
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // 激活核没有分到专家 22 的回传行，可以复用它留出的记录位置。
    // 确定这一专家的记录位置，便于单独分析它的处理时间。
    auto* detail = Detail(trace, block) + returnOffset + (last - activationLane) * returnWords;
#endif
    // 分摊最后两个专家的行，边读第二层结果边压成整数并放到回传位置。
    row_quant::ReturnRowsPipelined<false, true>(dot, channels, scales, expertIds, txQ, txS, index, ends[expert - 1],
                                                ends[expert], width, lane < tailLanes ? lane : lane - tailLanes,
                                                lane < tailLanes ? tailLanes : blocks - peerOwners - tailLanes,
                                                expert LIQUID_SAMPLE_ARG(detail));
#ifdef DEEPEP_LIQUID_TRACE
    // 记下本核量化完成的时间，后面还要等其他核。
    asc_store_dev(markers + 2, asc_get_system_cycle());
#endif
    // 本核分到的最后几行写完，通知负责发送的核。
    asc_sync_inter_arrive(PIPE_MTE3, tailReady);
    // 等两组核都完成最后的量化，最后两个专家可以一起发送。
    asc_sync_inter_wait(PIPE_S, tailReady);
#ifdef DEEPEP_LIQUID_TRACE
    // 标记最后两个专家的结果都已经可以发送的时间。
    asc_store_dev(markers + 3, asc_get_system_cycle());
#endif
}

// 逐个专家穿插执行读取、门控和回传。发完专家 21 后，等最后两组核把专家 22 和 23 准备好，再合并发送。
__aicore__ inline void StreamEpilogue(ReturnPeer& sender, Wire w, __gm__ uint8_t* base, __gm__ int8_t* x,
                                      __gm__ int64_t* ends, __gm__ int32_t* dot, __gm__ float* channels,
                                      __gm__ float* rowScales, __gm__ int32_t* expertIds, __gm__ float* smooth,
                                      __gm__ int8_t* codes, __gm__ float* scales, __gm__ int8_t* txQ, __gm__ float* txS,
                                      __gm__ int32_t* index, __gm__ float* downChannels LIQUID_TRACE_PARAM)
{
    // 用当前核的编号查找分给它的专家、输入行或通信目标。
    const int worker = get_block_idx();
    const int peer = worker < 15 ? sender.peer : w.rank;
    auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(base + 4096);
#ifdef DEEPEP_LIQUID_TRACE
    // 单独记录第一层结果变成第二层输入的时间。
    TraceSpan act(trace, TraceStage::ActivationQuant, worker);
    // 另记第二层结果压缩并送回原卡的时间。
    TraceSpan ret(trace, TraceStage::ReturnQuant, blocks + worker);
    // 记录有多少个核一起压缩最后几行。
    asc_store_dev(ret.record + 108, static_cast<int64_t>(tailLanes));
    // 记录分配尾部任务时从哪一个核开始编号。
    asc_store_dev(ret.record + 109, static_cast<int64_t>(tailStart));
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // 记下每核打点记录占多长，方便读取各核的数据。
    asc_store_dev(ret.record + 110, static_cast<int64_t>(detailStride));
#endif
    // 记录本轮逐个处理的专家数量。
    asc_store_dev(act.record + 2, static_cast<int64_t>(streamExperts));
    // 用这个标记区分逐专家处理和分批处理。
    asc_store_dev(act.record + 191, static_cast<int64_t>(12));
#endif
    // 第一组已经开始读取。在第 2 和第 6 步确认前两组完成，后面的组才能复用对应队列。
    // 只有一条队列时，先确认上一组读完再提交下一组。
    // 负责发送的核提前报到，最后的会合只需等仍在处理行的核。
    if (worker < peerOwners) asc_sync_inter_arrive(PIPE_MTE3, tailReady);
    int nextRead = 1;
    int nextSubmit = 2;
    constexpr int postAt[readGroups] = {-1, -1, 1, 4, 8};
    constexpr int releaseAt[readGroups] = {-1, 2, 6, 11, 14};
    static_assert(releaseAt[1] < postAt[3] && releaseAt[2] < postAt[4]);
    for (int step = 0; step < streamExperts + streamLead; ++step) {
        if (w.splitReads && worker < 15 && nextSubmit < readGroups && step == postAt[nextSubmit]) {
            // 在当前专家计算期间就开始取下一组输入，用计算时间覆盖传输。
            PrefetchGroup(base, w, peer, x, nextSubmit, worker, true LIQUID_TRACE_ARG);
            ++nextSubmit;
        }
        if (nextRead < readGroups && step == releaseAt[nextRead]) {
            // 确认这组输入全部到达，再通知要用它的矩阵计算核。
            ReleaseReadGroup(peer, worker, nextRead, w.splitReads LIQUID_TRACE_ARG);
            ++nextRead;
            if (!w.splitReads && worker < 15 && nextRead < readGroups)
                // 只有一条队列时，等上一组读完再发起下一组，避免连后面的数据也一起等。
                PrefetchGroup(base, w, peer, x, nextRead, worker, true LIQUID_TRACE_ARG);
        }
        const int upcoming = step + 3;
        if (worker < peerOwners && upcoming >= streamLead && upcoming < streamExperts)
            // 本核没有分到这一轮的激活行，提前报到后就能专心处理回传。
            asc_sync_inter_arrive(PIPE_MTE3, rowFlag + upcoming % rowDepth);
        if (step >= streamLead && worker < peerOwners) {
            const int e = step - streamLead;
            if (e == streamExperts - 2) continue;
            const bool final = e == streamExperts - 1;
            const int mark = 3 + 4 * e;
#ifdef DEEPEP_LIQUID_TRACE
            // 记录这位专家的第二层结果从开始等待到可读的时间。
            ret.mark(mark);
#endif
            // 只等当前专家的第二层输出写完，其他专家可以继续算。
            if (!final) WaitProjection(downFlag + e % streamLead);
#ifdef DEEPEP_LIQUID_TRACE
            // 记录这位专家的第二层结果从开始等待到可读的时间。
            ret.mark(mark + 1);
#endif
            // 连续几行攒在一起发送，减少请求数量。在通知对方可以使用之前，先把攒下的数据全部发出。
            const bool flush = e % 4 == 0 || e + 1 == notifyEnd || e >= streamExperts - 3;
            if (final) {
                // 发送最后一包前，先等负责最后两个专家的核补齐数据。
                asc_sync_inter_wait(PIPE_S, tailReady);
            } else {
                const int slot = e < launchExperts ? (peer == w.rank ? 0 : peer + (peer < w.rank)) : peer;
                const int pos = 16 * e + slot;
                // 上一个来源的结束行，就是当前来源待处理区间的第一行。
                const int begin = pos ? ReadGmBypassDCache(rowEnds + pos - 1) : 0;
                // 当前来源的结束行决定本次量化要处理多少行。
                const int end = ReadGmBypassDCache(rowEnds + pos);
                // 把当前专家中属于这张来源卡的行压成整数，放好后等待一起发送。
                row_quant::ReturnRowsPipelined<false, true>(
                    dot, downChannels, scales, expertIds, txQ, txS, index, begin, end, w.width, 0, 1,
                    e LIQUID_SAMPLE_ARG(Detail(trace, worker) + returnOffset + e * returnWords));
            }
            if (flush) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
                // 在确认本轮结果写完之前先记时，便于单独量出最后的等待。
                if (!final) Tick(Detail(trace, worker) + returnOffset + e * returnWords + 3);
#endif
                // 将完成标记放在最后一次写入之后，方便发送前核对数据是否齐全。
                SetFlag<HardEvent::MTE3_S>(6);
                // 等整数行和缩放系数都写好，再让通信设备去读。
                WaitFlag<HardEvent::MTE3_S>(6);
            }
#ifdef DEEPEP_LIQUID_TRACE
            // 记录该专家的整数回传数据准备完毕的时间。
            ret.mark(mark + 2);
#endif
            if (worker < 15 && flush) {
                // 计算截至当前专家已经可以连续发送的行数。
                const int limit = ReadGmBypassDCache(sender.prefix + sender.begin + e) - sender.first;
                const bool notify = e + 1 == notifyEnd || final;
                // 把相邻专家已经准备好的行一次发回，减少零散发送。
                sender.Post(base, w, txQ, limit);
                if (notify) {
                    // 补发这些行的缩放系数，让对方知道可以先加前几项还是已经全部收齐。
                    sender.PublishScales(base, w, txS, limit, final ? returnSignal : prefixReady,
                                         ReadGmBypassDCache(LocalEpoch(base, peer)));
                }
#ifdef DEEPEP_LIQUID_TRACE
                // 记下本核把这一批结果交给通信设备的时刻。
                ret.mark(mark + 3);
#endif
            }
        }
        if (step < streamExperts) {
            const int mark = 3 + step * 3;
#ifdef DEEPEP_LIQUID_TRACE
            // 分别标出等待第一层、开始算激活和交付第二层输入的时刻。
            if (step < streamLead || worker >= 16) act.mark(mark);
#endif
            // 15 个核负责远端回传，另一个负责本地行。当前专家算完就能处理它的结果。
            const int firstWorker = step < streamLead ? 0 : 16;
            if (worker >= firstWorker) {
#ifdef DEEPEP_LIQUID_TRACE
                // 分别标出等待第一层、开始算激活和交付第二层输入的时刻。
                act.mark(mark + 1);
#endif
                const int begin = step ? ends[step - 1] : 0;
                // 把当前专家的第一层结果做门控和量化，让第二层可以提前启动。
                row_quant::ActivateStripe(
                    dot, channels, rowScales, smooth, codes, scales, begin, ends[step], worker - firstWorker,
                    // 按负责激活的核数平分当前专家的输入行。
                    get_block_num() - firstWorker, step, upFlag + step % streamLead,
                    step + 1 < streamExperts && (step + 1 < streamLead || worker >= peerOwners) LIQUID_SAMPLE_ARG(
                                                    Detail(trace, worker) + activationOffset + step * activationWords));
            }
            const int flag = rowFlag + step % rowDepth;
            // 本核完成负责的中间行后报到，其他核仍能并行计算。
            if (worker >= firstWorker) asc_sync_inter_arrive(PIPE_MTE3, flag);
            // 等同一专家的中间激活全部写好，再让第二层读取。
            asc_sync_inter_wait(PIPE_MTE3, flag);
            // 只通知分到了这个专家第二层输出列的核，其他核继续处理自己的任务。
            if (DownColumn(step, worker) >= 0) asc_sync_intra_arrive(PIPE_MTE3, activationFlag + step % streamLead);
#ifdef DEEPEP_LIQUID_TRACE
            // 记下交付第二层输入的时间。
            if (worker >= firstWorker) act.mark(mark + 2);
#endif
        }
    }
    if (worker >= peerOwners)
        // 用已经空闲的核帮助压缩最后两个专家的结果，让回传更早开始。
        QuantizeTail(ends, dot, downChannels, scales, expertIds, txQ, txS, index, w.width LIQUID_TRACE_ARG);
}
#endif

// 这里把收输入、两层矩阵乘和回传放在同一个任务里。
// 矩阵核负责做乘法。配对的第一个向量核准备权重，第二个向量核整理输入、算门控并把结果送回来源卡。
template <uint32_t banks>
__aicore__ inline void LiquidGmmActivation(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
                             __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                             __gm__ int32_t* expertIds, __gm__ float* smooth, __gm__ int8_t* codes,
                             __gm__ float* scales, __gm__ uint8_t* base, __gm__ int32_t* prefix,
                             __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ int8_t* txQ, __gm__ float* txS,
                             __gm__ int32_t* index, __gm__ uint8_t* down, __gm__ uint8_t* downParams,
                             __gm__ float* downChannels, __gm__ int32_t* stats, Wire w LIQUID_TRACE_PARAM)
{
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    // 初始化本核的计算和搬运状态，准备在同一任务里配合执行两层计算。
    asc_init();
    const int experts = w.local;
    const int n = w.local == 24 ? 2560 : 3072;
    const int k = w.width;
    // 用当前核的编号查找分给它的专家、输入行或通信目标。
    const int worker = get_block_idx();
    // 取出参与本次任务的核数，按它分摊专家和行。
    const int workers = get_block_num();
    // 前一步已经送出专家行数和首批行。等待其他卡时，一组核先读前五个权重块，另一组核建表取数。
    // 矩阵核只要拿到自己需要的第一块输入和权重，就可以开始计算。
    const bool fusedDispatch = w.merged;
    constexpr int prefixDone = 14;
#ifdef __DAV_C310_VEC__
    // 每组的第一个向量核负责权重，另一个负责接收输入和处理结果。
    const bool projectionLane = get_subblockid() == 0;
    if (fusedDispatch && projectionLane) {
        // 本核负责准备权重，先登记它不承担收表工作，其他核汇总时就不会等它。
        asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
        // 首批输入由另一组核整理，本核先交回该轮的同步名额。
        asc_sync_inter_arrive(PIPE_MTE3, headFlag);
        // 本核提前完成建表环节的报到，随后可以连续预取权重。
        asc_sync_inter_arrive(PIPE_MTE3, mapDone);
    }
#else
    constexpr bool projectionLane = true;
#endif
    // 如果第一批只覆盖专家 0，剩下的行必须分批处理。存在没有输入的专家时也要走分批路径。
    constexpr int upColumns = 2560 / tile;
    static_assert(launchExperts * upColumns >= 28);
    const int localColumn = (worker + rotation) % 28;
    int localExpert = localColumn / upColumns;
    const int localBase = w.rank * experts;
    const int localFirst = fusedDispatch && localBase ? prefix[localBase - 1] : 0;
    const int localStripe = fusedDispatch ? prefix[localBase + launchExperts - 1] - localFirst : 0;
    const bool localWork = localStripe > minHeadRows && localStripe > w.slots / headLoadDivisor;
    const bool prime = fusedDispatch && !localWork;
    // 专家 0 的本地输入太少时，先算本地行最多的另一个专家。把所选专家记下来，后面避免重复计算。
    int extraExpert = -1;
    if (localWork && experts == 24 && prefix[localBase] - localFirst <= 4) {
        int prior = prefix[localBase + launchExperts - 1];
        constexpr int minLocalRows = 96;
        int best = minLocalRows - 1;
        for (int e = launchExperts; e < experts; ++e) {
            const int boundary = prefix[localBase + e];
            const int rows = boundary - prior;
            if (rows > best) {
                extraExpert = e;
                best = rows;
            }
            prior = boundary;
        }
        if (extraExpert >= 0 && !localExpert) localExpert = extraExpert;
    }
    int localHead = 0;
    int localRows = 0;
    if (projectionLane) {
        // 先给本卡已有的行准备权重和输入缓冲，利用等待远端数据的时间。
        OpenRing<banks, true>();
        if (localWork) {
            const int count = prefix[localBase] - localFirst;
            if (extraExpert < 0) localHead = count < firstRowsPerSource ? count : firstRowsPerSource;
            // 头两个专家各分到十个列块，专家 2 剩下的两列留给后续第一层计算。
            const int id = localBase + localExpert;
            const int start = localExpert ? prefix[id - 1] : localFirst;
            const int rows = prefix[id] - start;
            const int cap = localExpert ? static_cast<int>(tile) : firstRowsPerSource;
            localRows = rows < cap ? rows : cap;
            if (localRows) {
                const int column = localColumn % upColumns;
                Projection local{reinterpret_cast<__gm__ int8_t*>(localQ) + start * k,
                                 packed,
                                 params,
                                 static_cast<uint32_t>(n),
                                 static_cast<uint32_t>(k),
                                 static_cast<uint32_t>(k),
                                 static_cast<uint32_t>(column)};
                if constexpr (useFixpipe) local.channelParams = channels;
                uint32_t pos = 0;
#ifdef DEEPEP_LIQUID_TRACE
                auto* mark =
                    trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker) * TraceSpan::words;
#ifdef __DAV_C310_CUBE__
                // 记下先处理的是哪个本地专家。
                asc_store_dev(mark + 31, static_cast<int64_t>(localExpert));
                mark += 12;
                auto* sample = mark + 1;
#else
                mark += 16;
                __gm__ int64_t* sample = nullptr;
#endif
                // 记录本地数据提前计算的起止时刻，便于核对与通信重叠了多久。
                asc_store_dev(mark, asc_get_system_cycle());
                // 记录本地提前计算了多少行，便于对照远端输入的到达时间。
                asc_store_dev(mark + 3, static_cast<int64_t>(localRows));
#endif
                // 先用本卡数据算第一层的一部分列，让矩阵计算核在其他卡发数据时也有工作。
                IssueColumn<banks, true, true>(local, ends, dot, localExpert, column, 0, localRows, pos, 0,
                                               true LIQUID_SAMPLE_ARG(sample));
#ifdef __DAV_C310_VEC__
                // 把已读到片上但尚未展开的最后几块权重交给矩阵计算核。
                FinishWeights<banks, true>(0, pos * 2);
#endif
                // 本地先算的部分已结束，收回临时空间，供正式分批计算使用。
                CloseRing<banks, true>();
#ifdef DEEPEP_LIQUID_TRACE
                // 记录本地数据提前计算的起止时刻，便于核对与通信重叠了多久。
                asc_store_dev(mark + 2, asc_get_system_cycle());
#endif
                // 给第一层的输入和权重预留可轮流使用的片上空间，第一批可以直接写入。
                OpenRing<banks, true>();
            }
        }
    }
    if (fusedDispatch) {
#ifdef __DAV_C310_VEC__
        // 按向量核编号确定当前核负责的工作，防止同一张卡的输入被重复读取。
        const int vector = 2 * worker + get_subblockid();
        // 由第二个向量核读取其他卡的行数，另一个核可以同时准备权重。
        if (get_subblockid() == 1) {
            // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
            AscendC::InitSocState();
            if (worker < 15) {
                // 从 16 张卡中跳过本卡，为负责通信的核分配一张远端卡。
                const int peer = MegaMoeUrma::PeerForOwner(w.rank, worker);
#ifdef DEEPEP_LIQUID_TRACE
                auto* markers =
                    trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + vector) * TraceSpan::words;
                // 记录等对方专家行数表的起止时间。
                asc_store_dev(markers + 8, asc_get_system_cycle());
#endif
                // 等这张卡发来每个专家的行数，拿到就能开始安排位置。
                WaitSource(base, peer, prefixSignal);
#ifdef DEEPEP_LIQUID_TRACE
                // 记录等对方专家行数表的起止时间。
                asc_store_dev(markers + 9, asc_get_system_cycle());
#endif
            }
            // 把刚才核对的进度交给负责发布消息的单元，确保它按顺序通知其他核。
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(6);
            // 先让收表确认生效，再报告本卡负责的这张表已到齐。
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(6);
            // 本核已经拿到负责的来源卡的表，通知负责建表的核。
            asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
            // 同一张卡后续的发送和读取仍由同一个核负责，已经发过的部分直接跳过。
            if (worker < 15) {
#ifdef DEEPEP_LIQUID_TRACE
                auto* submit =
                    trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + vector) * TraceSpan::words;
                // 记录检查首批范围和补发缺少行的耗时。
                asc_store_dev(submit + 10, asc_get_system_cycle());
#endif
                // 从 16 张卡中跳过本卡，为负责通信的核分配一张远端卡。
                const int peer = MegaMoeUrma::PeerForOwner(w.rank, worker);
                const int peerBase = peer * w.local;
                // 算出这一张卡在发送数据中的第一行。
                const int peerBegin = peerBase ? ReadGmBypassDCache(prefix + peerBase - 1) : 0;
                // 取出首批专家的结束行，后面若要补发就从这里开始。
                const int start = ReadGmBypassDCache(prefix + peerBase + launchExperts - 1);
                const int stripe = start - peerBegin;
                // 算出第一个专家收到多少行，判断它是否占了首包的大部分。
                const int e0 = ReadGmBypassDCache(prefix + peerBase) - peerBegin;
                // 再单独算第二个专家的行数，判断是否需要提前缩短首包。
                const int e1 = ReadGmBypassDCache(prefix + peerBase + 1) - peerBegin - e0;
                // 判断最早的一批是否已经拆开发送，避免把同一段发两次。
                if (!TrimFirstPacket(stripe, e0, e1, stripe - e0 - e1, w.slots)) {
                    // 按本次实际的行数算出接收卡从哪个专家开始自己取数据。
                    const int readBegin = ReadBegin(stripe, e0, w.slots);
                    // 找到最后一个需要主动发送的专家的结束行。
                    const int stop = ReadGmBypassDCache(prefix + peerBase + readBegin - 1);
                    // 取出这张卡本轮使用的编号，让对方能识别本次通知。
                    const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, peer));
                    // 在对方接收区跳过首批已经发过的行，确定补发位置。
                    const int target = w.Inbox() + (w.rank * w.slots + start - peerBegin) * w.width;
                    // 补发首批之后仍由本卡负责的几行，并告知对方这一段可以使用。
                    PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(
                        base, w, peer, middleSignal, sequence, target,
                        reinterpret_cast<__gm__ uint8_t*>(localQ) + start * w.width, (stop - start) * w.width);
                }
#ifdef DEEPEP_LIQUID_TRACE
                // 记录检查首批范围和补发缺少行的耗时。
                asc_store_dev(submit + 11, asc_get_system_cycle());
#endif
            }
#ifdef DEEPEP_LIQUID_TRACE
            auto* mapMarks = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + vector) * TraceSpan::words;
            // 标记开始等其他卡的行数表，建表时间从收齐以后单独计算。
            asc_store_dev(mapMarks + 22, asc_get_system_cycle());
#endif
            // 等 15 张远端卡的专家行数到齐，才能把它们拼成本卡完整的行号表。
            asc_sync_inter_wait(PIPE_S, prefixDone);
            // 找到 16 张来源卡发来的整数输入的起点。
            auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
            // 跳过所有整数输入，找到各行配套的缩放系数。
            auto* scale = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
            auto* summaries = reinterpret_cast<__gm__ int32_t*>(scale) + 8 - w.rank * w.local;
            // 记录接收端根据各卡行数建立本地专家表的时间。
            LIQUID_TRACE_SCOPE(TraceStage::Map, vector);
            // 根据来源和专家计算每行要放的位置，同时记住算完后应发回哪张卡。
            Simt::VF_CALL<BuildMap<false, 28>>(Simt::Dim3{threads}, summaries, prefix, ends, index, expertIds, stats,
                                               w.rank, w.slots, w.local, q, scale + 32, localQ, localS,
                                               reinterpret_cast<__gm__ uint32_t*>(x), rowScales, w.width, w.merged,
                                               worker, extraExpert);
            // 让本核在算完行号后发出通知，保证下一步能等到这张表写好。
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(5);
            // 等本核算出的行号全部写出，其他核才能凭这些行号取数据。
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(5);
            // 告诉其他核，本核负责的那部分行号已经填好。
            asc_sync_inter_arrive(PIPE_MTE3, mapDone);
            // 标记本核在建表期间负责的工作已经结束。
            LIQUID_TRACE_MARK(23);
            // 等整张行号表拼好，再开始按表收集首批输入。
            asc_sync_inter_wait(PIPE_S, mapDone);
        } else {
            // 在接收端建表期间，单独记录另一组核提前搬运权重的时间。
            LIQUID_TRACE_SCOPE(TraceStage::Map, vector);
            constexpr uint32_t ahead = inputBanks<banks, true> - 1;
            const uint32_t column = localColumn;
            const uint32_t first = column * (3840 / tile);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            // 给本核预取权重单独留出打点位置，便于区分搬运和计算。
            auto* detail = Detail(trace, worker);
#endif
            const uint32_t reads = prime ? primedHalves + ahead : 0;
            for (uint32_t i = 0; i < reads; ++i) {
                // 趁其他核在建表，提前读入第一层最先会用的压缩权重和对应参数。
                LoadWeight<banks, true>(packed, params, first + i / 2, i, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                if (i >= ahead) {
                    // 把已经读到的权重展开成矩阵乘所需的整数，下一块可以同时搬入。
                    Produce<banks, true>(i - ahead LIQUID_SAMPLE_ARG(detail + i - ahead)
                                                 LIQUID_SAMPLE_ARG(column % 10 == 0 && i == ahead));
                }
            }
#ifdef DEEPEP_LIQUID_TRACE
            // 记录提前送到矩阵核的半块数量，便于判断后续是否成功复用。
            asc_store_dev(timer.record + 6, static_cast<int64_t>(prime ? primedHalves : 0));
#endif
            // 标记本核在建表期间负责的工作已经结束。
            LIQUID_TRACE_MARK(23);
            // 权重核只等与自己配对的矩阵核确认建表结束，随后按同一方案供给权重。
            asc_sync_intra_wait(PIPE_S, mapDone);
            // 收回先前收表用的通知位置，供后续步骤复用。
            asc_sync_inter_wait(PIPE_MTE3, prefixDone);
            // 收回先前建表用的通知位置，防止下一轮把旧通知当成新消息。
            asc_sync_inter_wait(PIPE_MTE3, mapDone);
        }
        // 让已经建好表的向量核先通知矩阵核，再继续整理输入行。
        if (get_subblockid() == 1) {
            // 让配对的矩阵核知道，已经可以用专家行号确定输出位置。
            asc_sync_intra_arrive(PIPE_S, mapDone);
            // 记录把各卡输入按专家顺序集中摆放的时间。
            LIQUID_TRACE_SCOPE(TraceStage::Gather, worker);
            // 找到 16 张来源卡发来的整数输入的起点。
            auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
            // 跳过所有整数输入，找到各行配套的缩放系数。
            auto* s = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
            // 把已到的首批行按专家排好，让第一层先算这一小段。
            GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales, prefix, index, w, 0,
                       HeadRows(ends, experts), worker, workers, base, headSignal, 0 LIQUID_TRACE_ARG);
            // 首批行放好后立即通知计算核开工，让剩余输入继续传输。
            PublishInput(headFlag);
        }
#else
        // 专家 1 和 2 的本地结果在写回前已经等过行号表，这里只补齐尚未等待的情况。
        // 等行号表可用，再决定本地先算的结果写到哪几行。
        if (!localRows || !localExpert) asc_sync_intra_wait(PIPE_S, PeerFlag(1, mapDone));
        // 建表通知用完后，第二层收尾时就能再次使用编号 15。
        // 告诉负责权重的核，矩阵核已读到最新的专家分布，可以选择同样的计算顺序。
        asc_sync_intra_arrive(PIPE_S, PeerFlag(0, mapDone));
#endif
    }
    Boundary cuts[parts + 1] = {};
    // 按每个专家实际收到的行数划分计算批次，尽量让切点落在完整的矩阵块之间。
    for (int wave = 0; wave < parts; ++wave) cuts[wave + 1] = WaveEnd(ends, experts, wave);
    // 看各个专家的行数能否一次处理完，据此决定逐专家算还是分成几批算。
    const bool stream = ExpertStream(ends, experts, w.merged);
    // 检查最后一批能否再分出一段先回传，减少尾部等待。
    const int tailFrontier = !stream ? TailFrontier(ends, experts, cuts[parts - 1].row, w.merged) : 0;
#ifdef __DAV_C310_CUBE__
    // 若这次没有用上提前读好的内容，仍要依次交还五个暂存位置，以便后面的权重正常写入。
    if (prime && !stream) {
        for (uint32_t slot = 0; slot < primedHalves / 2; ++slot) {
            // 预取的列没有用上，也要等前半块权重写入结束。
            asc_sync_intra_wait(PIPE_MTE1, PeerFlag(0, slot));
            // 等同一块的后半部分也写完，避免提前覆盖它。
            asc_sync_intra_wait(PIPE_MTE1, PeerFlag(0, 2 * stages + slot));
            // 把不再使用的权重位置交还给负责读权重的核。
            asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        }
    }
#endif
#ifdef __DAV_C310_VEC__
    // 如果预先取的权重用不上，负责取数的核也要收回这些位置。
    if (prime && !stream && get_subblockid() == 0) {
        for (uint32_t i = 0; i < primedReads; ++i) {
            const uint32_t bank = (primedHalves + i) % inputBanks<banks, true>;
            // 等之前发起的预读真正结束，才可以用这块空间读新的权重。
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bank);
            // 本次计算已用完输入，允许下一次读取覆盖原来的位置。
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
        }
    }
    // 在量化第二波的剩余行之前，先发送第一批完整的专家。
    // 空专家仍然推进相同的事件。
    constexpr int earlyEnd = 12;
    constexpr int packetFlag = sendFlag + parts;  // 额外使用一个 AIV 核间事件。
    const bool split = w.merged && cuts[1].row == ends[7] && cuts[2].row == ends[13];
    const int splitRow = split ? static_cast<int>(ends[earlyEnd - 1]) : cuts[1].row;
    // 如果剩下许多小专家，准备权重的核仍很忙。只有第二层剩余工作较少时才让它帮忙回传。
    const int tailExperts = experts - cuts[sharedWave + 1].expert;
    const int returnRows = cuts[sharedWave + 1].row - cuts[sharedWave].row;
    // 如果最后一批已经提前发出一部分，就不再让准备权重的核接手第三批。
    const bool shareReturn = experts == 24 && !tailFrontier && returnRows >= 640 && tailExperts <= experts / 3;
    // 由第二个向量核继续取输入、算中间激活并安排结果回传。
    if (get_subblockid() == 1) {
        // 发送按专家划分，计算按实际行数划分。同一个专家可能跨两批，只有下一批越过已到达的行才需要等。
        const int headRows = ends[experts] & ~singleExpertStreamDisabled;
        // 查出中间一段发送到哪一行，方便判断本批是否需要等下一段。
        const int middleRows = ends[MiddleExperts(experts) - 1];
        // 查出第二段到哪一行，用它判断是否还缺尾部数据。
        const int secondRows = ends[SecondExperts(experts) - 1];
        // 从接收区起点定位各卡的输入和配套比例。
        auto* inbox = base + w.Inbox();
        auto* q = reinterpret_cast<__gm__ uint32_t*>(inbox);
        auto* s = reinterpret_cast<__gm__ float*>(inbox + 16 * w.slots * w.width);
        // 查出首批可以立即交给第一层的行数。
        int begin = HeadRows(ends, experts);
        if (!fusedDispatch) {
            // 记录把各卡输入按专家顺序集中摆放的时间。
            LIQUID_TRACE_SCOPE(TraceStage::Gather, worker);
            // 把首批已经到齐的输入按专家集中到一起。
            GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales, prefix, index, w, 0,
                       begin, worker, workers, base, headSignal, 0 LIQUID_TRACE_ARG);
            // 让第一层先使用首批输入，后面的行随后再补。
            PublishInput(headFlag);
        }
        // 从 16 张卡中跳过本卡，为负责通信的核分配一张远端卡。
        const int owner = worker < 15 ? MegaMoeUrma::PeerForOwner(w.rank, worker) : w.rank;
        // 先使用发送卡推过来的行，剩下的数据等后续计算需要时再主动读取。
        // 确认这张卡的剩余数据是否要由本核主动拉取。
        const bool queueReads = w.merged && DirectPull(w.rank, owner, w.slots, w.local);
        const bool demandReads = queueReads && !stream;
        const int pushedRows = queueReads ? ends[hotPush - 1] : 0;
        // 首批可能已经包含专家 2。第一次需要主动读取时再核对来源卡是否就绪。
        const int frontier = begin > pushedRows ? begin : pushedRows;
        const int totalRows = ends[experts - 1];
        // 首批够算一轮时，也要给后面的计算提前准备一轮输入。
        const bool lateHeavy = pushedRows * 100 >= totalRows * 25 && ends[readCuts[3] - 1] * 100 < totalRows * 60;
        const bool earlyHot = ends[0] * 4 >= totalRows;
        const bool exact = demandReads && !lateHeavy && !earlyHot;
#ifdef DEEPEP_LIQUID_TRACE
        // 第 82-89 个字包含 GET 提交。四波读
        // 取还需要其实际行间隔以及对每个完成目标的等待。
        auto* readMarks =
            trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words;
        if (queueReads) {
            // 记录本轮是按行、按组还是直接使用已推送的数据。
            asc_store_dev(readMarks + 90, static_cast<int64_t>(exact ? 2 : demandReads ? 1 : 0));
            // 清空上轮首次读取位置，防止本轮无需读取时沿用旧记录。
            asc_store_dev(readMarks + 92, static_cast<int64_t>(0));
            if (demandReads) {
                // 记录第一步提前读取了几组输入。
                asc_store_dev(readMarks + 93, static_cast<int64_t>(earlyHot ? 2 : 1));
                // 记录计划开始安排后续输入读取的时刻。
                asc_store_dev(readMarks + 91, asc_get_system_cycle());
            }
        }
#endif
        int submittedGroup = 0;
        int settledGroup = 0;
        // 根据本波结束行确定必须完成的最末 GET 组，已由推送覆盖的前缀无需拉取。
        auto requiredFor = [&](int row) __aicore__ {
            int required = row > frontier ? 1 : 0;
            while (required + 1 < readGroups && row > ends[readCuts[required + 1] - 1]) ++required;
            return required;
        };
        // 从上次提交的位置补发缺少的 GET 组，首次提交前确认远端源数据已就绪。
        auto submitUntil = [&](int required) __aicore__ {
            // 第一次向远端读取前，先确认对方已经把输入写好。
            if (required > submittedGroup && !submittedGroup) WaitSource(base, owner, headSignal);
            for (; submittedGroup < required;)
                // 从上一组结束的位置接着发起读取，直到补齐本轮需要的组。
                PrefetchGroup(base, w, owner, x, ++submittedGroup, worker, false LIQUID_TRACE_ARG);
        };
        // 同一张卡的补发和后续读取由同一个核按顺序提交。
        if (demandReads && !exact) {
            // 如果第一个专家工作量大，就利用它计算的时间多取一组。
            submitUntil(earlyHot ? 2 : 1);
        } else if (queueReads && stream) {
#ifdef DEEPEP_LIQUID_TRACE
            // 记录第一组读取的准备时间，检查首批消息是否拖慢取数。
            asc_store_dev(readMarks + 24, asc_get_system_cycle());
#endif
            // 开始取下一组之前，先核对远端输入和比例属于本轮。
            WaitSource(base, owner, headSignal);
            // 提前发起第一组远端读取，让它和首批专家计算同时进行。
            PrefetchGroup(base, w, owner, x, 1, worker, true LIQUID_TRACE_ARG);
        }
        if (stream) {
#ifdef DEEPEP_LIQUID_TRACE
            auto* marks = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words;
            // 记录第一组读取的准备时间，检查首批消息是否拖慢取数。
            asc_store_dev(marks + 4, asc_get_system_cycle());
#endif
            // 把第三段取数的时间和队列提交的时间分开存，避免相互覆盖。
            // 把已推送的剩余行放到各自专家的位置，和主动读回的行拼在一起。
            GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales, prefix, index, w, begin,
                       ends[pushedExperts - 1], worker, workers, base, middleSignal, 3 LIQUID_TRACE_ARG);
            // 通知计算核首批之后的那段输入已经排好。
            PublishInput(gatherFlag);
#ifdef DEEPEP_LIQUID_TRACE
            // 记下首批后续输入已交给第一层的时间。
            asc_store_dev(marks + 5, asc_get_system_cycle());
            // 记录本地行复制开始时间，便于对照远端读取的进度。
            asc_store_dev(marks + 2, asc_get_system_cycle());
#endif
            // 远端读取还在进行时，顺手补齐本卡自己的后续输入。
            CopyLocalTail(base, w, prefix, localQ, x, worker);
#ifdef DEEPEP_LIQUID_TRACE
            // 记录本地行复制结束时间。
            asc_store_dev(marks + 3, asc_get_system_cycle());
#endif
        }
        // 专家 0 有很多行时，先读两组，交付第一批后再取其余输入。确认队列时会一起等已经提交的请求。
        for (int cut = 0; !stream && cut < 3; ++cut) {
            const int end = cut == 2 ? cuts[parts].row : cuts[cut + 1].row;
            // 找到本批最后一行所在的读取组，前面已推送的行无需重复取。
            const int required = demandReads && !exact ? requiredFor(end) : 0;
            // 只把当前缺少的读取请求补齐，让后面的请求留到合适的时机再提交。
            if (demandReads && !exact) submitUntil(required);
            const int from = begin > frontier ? begin : frontier;
            const bool needsRead = exact && end > from;
#ifdef DEEPEP_LIQUID_TRACE
            auto* cutMarks = readMarks + 96 + 4 * cut;
            const bool checkCq = needsRead || required > settledGroup;
            if (demandReads) {
                const int64_t range =
                    needsRead ? (static_cast<int64_t>(from) << 32) | end : (checkCq ? submittedGroup : required);
                // 记录这次真正需要的起止行，便于核对读取量。
                asc_store_dev(cutMarks, range);
            }
#endif
            if (needsRead) {
                if (from == frontier) {
#ifdef DEEPEP_LIQUID_TRACE
                    // 记录本批从发起远端读取到整理本地行的进度。
                    asc_store_dev(readMarks + 91, asc_get_system_cycle());
#endif
                    // 确认发送卡已经发布本轮输入，避免拉到上一轮的数据。
                    WaitSource(base, owner, headSignal);
                }
                // 根据本批起止行精确取数，避免为了算其中几行而提前读完整个专家。
                PrefetchRows(base, w, owner, x, ends, from, end, cut + 1, worker LIQUID_TRACE_ARG);
            }
            int signal = tailSignal;
            if (end <= headRows)
                signal = headSignal;
            else if (w.merged && end <= ends[0])
                signal = expertZeroReady;
            else if (end <= middleRows)
                signal = middleSignal;
            else if (end <= secondRows)
                signal = secondSignal;
#ifdef DEEPEP_LIQUID_TRACE
            auto* record =
                trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words;
            // 重置这一段的等待计数，后续只记录实际发生的等待。
            asc_store_dev(record + 8 + (cut + 1) * 46, static_cast<int64_t>(0));
            // 记录本批从发起远端读取到整理本地行的进度。
            asc_store_dev(record + 2 + 2 * cut, asc_get_system_cycle());
#endif
            if (begin < end) {
                // 合并已经到达的相邻行，并跳过由远端直接写到计算位置的输入。
                GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales, prefix, index, w,
                           begin, end, worker, workers, base, signal, cut + 1 LIQUID_TRACE_ARG);
                begin = end;
            }
#ifdef DEEPEP_LIQUID_TRACE
            // 记录本批从发起远端读取到整理本地行的进度。
            if (checkCq) asc_store_dev(cutMarks + 1, asc_get_system_cycle());
#endif
            if (needsRead || required > settledGroup) {
                // 等本卡向该来源发起的读取结束，保证对应行已经写到计算区。
                MegaMoeUrma::Quiet(owner);
                settledGroup = submittedGroup;
                // 把刚才核对的进度交给负责发布消息的单元，确保它按顺序通知其他核。
                SetFlag<HardEvent::S_MTE3>(0);
                // 将输入就绪通知排在读取确认之后。
                WaitFlag<HardEvent::S_MTE3>(0);
            }
#ifdef DEEPEP_LIQUID_TRACE
            // 标记等待远端数据结束和通知计算核的时刻。
            if (checkCq) asc_store_dev(cutMarks + 2, asc_get_system_cycle());
#endif
            // 本批所需行已经到齐，立即通知第一层使用。
            PublishInput(gatherFlag + cut);
#ifdef DEEPEP_LIQUID_TRACE
            // 标记等待远端数据结束和通知计算核的时刻。
            if (demandReads) asc_store_dev(cutMarks + 3, asc_get_system_cycle());
#endif
            if (demandReads && !exact && cut < 2) {
                const int next = cut == 0 ? cuts[2].row : cuts[parts].row;
                // 当前批已交给计算核，趁它在算就提前取下一批。
                submitUntil(earlyHot ? readGroups - 1 : requiredFor(next));
            }
#ifdef DEEPEP_LIQUID_TRACE
            // 记下开始为下一批取数据的时刻。
            asc_store_dev(record + 3 + 2 * cut, asc_get_system_cycle());
#endif
        }
        ReturnPeer sender;
        if (worker < 15) {
            // Return 前也要处理空链路，之后才能释放对端资源。
#ifdef DEEPEP_LIQUID_TRACE
            auto* dispatch =
                trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + worker) * TraceSpan::words;
            // 单独记录最后确认没有剩余数据的等待时间。
            asc_store_dev(dispatch + 6, asc_get_system_cycle());
#endif
            // 即使本卡从这个来源没收到行，也要确认该轮约定的最后一条通知。
            WaitSource(base, owner, RequiredSignal(w, owner, tailSignal));
#ifdef DEEPEP_LIQUID_TRACE
            // 单独记录最后确认没有剩余数据的等待时间。
            asc_store_dev(dispatch + 8, asc_get_system_cycle());
#endif
            // 保留发送区直到最后确认对方读完。逐专家计算时按组确认输入，避免等待所有专家。
            // 利用矩阵核计算的时间确认较早发出的输入已经送达。
            if (!w.merged) DrainDispatch(w, worker LIQUID_TRACE_ARG);
            // 按核编号选定回传目标，并从该卡对应的第一个结果开始计数。
            sender.Init(base, w, worker);
        }
        if (stream) {
            // 逐个专家穿插进行输入读取、激活计算和结果回传，让三项工作互相重叠。
            StreamEpilogue(sender, w, base, x, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, txQ,
                           txS, index, downChannels LIQUID_TRACE_ARG);
            return;
        }
        // 先做完第三批第一层的门控，再发第一批结果，这样矩阵核可以继续算第二层。
        for (int wave = 0; wave <= parts; ++wave) {
            if (wave < parts) {
                // 记录第一层结果经过门控并压成第二层输入所花的时间。
                LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, worker);
                // 标记本批等待第一层写回的起止时刻。
                LIQUID_TRACE_MARK(3 + 3 * wave);
                // 等本批第一层结果写完，随后才能用同一行的两组值算出中间激活。
                WaitProjection<true>(upFlag + wave);
                // 标记本批等待第一层写回的起止时刻。
                LIQUID_TRACE_MARK(4 + 3 * wave);
                int beginRow = cuts[wave].row;
                int endRow = cuts[wave + 1].row;
                int lane = worker, lanes = workers;
                // 15 个刚发过第一批结果的核少分几行激活计算，补偿之前用在发送上的时间。
                if (wave == 3 && w.merged) {
                    const int boundary = beginRow + (endRow - beginRow) * 43 / 100;
                    if (worker < 15) {
                        endRow = boundary;
                        lanes = 15;
                    } else {
                        beginRow = boundary;
                        lane -= 15;
                        lanes -= 15;
                    }
                }
                if (w.merged && endRow <= ends[0] && endRow > beginRow) {
                    // 这段行都属于专家 0，可以共用同一份通道系数。
                    // 确认这一批点积已经可读，再用专家 0 共用的通道系数处理。
                    WaitFlag<HardEvent::MTE2_S>(7);
                    const int chunk = lanes * (streamMaxRows / 12);
                    for (int first = beginRow; first < endRow; first += chunk) {
                        const int stop = first + chunk < endRow ? first + chunk : endRow;
                        // 这一段只含一个专家，连续处理它的多行并复用同一组系数。
                        row_quant::ActivateStripe(dot, channels, rowScales, smooth, codes, scales, first, stop, lane,
                                                  lanes, 0, -1, false);
                    }
                } else {
                    // 本批跨越多个专家，每换一个专家就使用它自己的系数生成第二层输入。
                    row_quant::ProjectRows<Activation, true>(dot, channels, rowScales, expertIds, smooth, codes, scales,
                                                             nullptr, beginRow, endRow, n / 2, lane, lanes, k);
                }
                // 本批中间激活写好后通知第二层开始读取。
                PublishInput(activationFlag + wave);
                // 记下本批中间结果可以交给第二层的时间。
                LIQUID_TRACE_MARK(5 + 3 * wave);
#ifdef DEEPEP_LIQUID_TRACE
                // 记下当前批次的分段总数，方便按段展开计算时间。
                asc_store_dev(timer.record + 2, static_cast<int64_t>(parts));
#endif
            }
            if (wave < 2) continue;
            const int previous = wave - 2;
            // 第一层先推进两批，随后一边算新的行，一边把较早的第二层结果量化并发出。
            // 记录第二层结果从点积转换为回传整数行的时间。
            LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, blocks + worker);
            // 标记开始等第二层结果和实际能读到结果的时刻。
            LIQUID_TRACE_MARK(3 + 3 * previous);
            // 确认较早一批的第二层已经写完，准备把这一批的结果发回。
            WaitProjection<true>(downFlag + previous);
            // 标记开始等第二层结果和实际能读到结果的时刻。
            LIQUID_TRACE_MARK(4 + 3 * previous);
#ifdef DEEPEP_LIQUID_TRACE
            if (previous == 1) {
                // 清空上一轮的提前发送时间，本轮有提前发送时再写入。
                asc_store_dev(timer.record + 21, static_cast<int64_t>(0));
                // 清掉另一段的发送时间，只有本轮确实提前发出时才重新记录。
                asc_store_dev(timer.record + 23, static_cast<int64_t>(0));
            }
#endif
            if (split && previous == 1) {
                // 先把第二批中已经算完的前几个专家压缩好，无需等这一批所有行。
                row_quant::ReturnRowsPipelined<true>(dot, downChannels, scales, expertIds, txQ, txS, index, cuts[1].row,
                                                     splitRow, k, worker, workers);
                // 记录提前发送的小段从本核算完到各核全部算完的时间。
                LIQUID_TRACE_MARK(21);
                // 报告本核负责的第一小段已写完。
                asc_sync_inter_arrive(PIPE_MTE3, packetFlag);
                // 等这小段的所有行都写好，发送核就能提前发出。
                asc_sync_inter_wait(PIPE_S, packetFlag);
                // 记录提前发送的小段从本核算完到各核全部算完的时间。
                LIQUID_TRACE_MARK(22);
                if (worker < 15) {
                    // 算出这张卡在前 12 个专家中占多少行，先发已经完成的部分。
                    const int limit = ReadGmBypassDCache(sender.prefix + sender.begin + earlyEnd - 1) - sender.first;
                    // 先发到第 12 个专家为止，发送期间继续处理这一批余下的行。
                    sender.Post(base, w, txQ, limit);
                    // 记录提前回传请求已提交的时间。
                    LIQUID_TRACE_MARK(23);
                }
            }
            const int end = cuts[previous + 1].row;
            const int producers = shareReturn && previous == sharedWave ? 2 * workers : workers;
            if (split && previous == 1) {
                // 接着处理拆分点之后的行，避免前面已发送的结果再次量化。
                row_quant::ReturnRowsPipelined(dot, downChannels, scales, expertIds, txQ, txS, index, splitRow, end, k,
                                               worker, producers);
            } else {
                // 把当前已完成的行分给本轮参与的核，并行生成回传数据。
                row_quant::ReturnRowsPipelined<true>(dot, downChannels, scales, expertIds, txQ, txS, index,
                                                     previous == 1 ? splitRow : cuts[previous].row, end, k, worker,
                                                     producers);
            }
            // 标记本核完成本批回传量化的时刻。
            LIQUID_TRACE_MARK(5 + 3 * previous);
            // 报告本核已经写好这一批的整数行和缩放系数。
            asc_sync_inter_arrive(PIPE_MTE3, sendFlag + previous);
            // 等本批各核写完，再从连续的回传空间取数发送。
            asc_sync_inter_wait(PIPE_S, sendFlag + previous);
            if (worker < 15) {
                // 从本批最后一行反推出该卡能收到多少连续的结果，防止发出未完成的行。
                const int limit = ReturnPrefix(sender.prefix, expertIds, index, sender.first, sender.begin, sender.peer,
                                               w.slots, end, w.merged, extraExpert);
                // 标记本批开始回传和发完进度通知的时刻。
                LIQUID_TRACE_MARK(12 + 2 * previous);
                const bool advance = w.merged && previous == 2 && end >= ends[notifyEnd - 1];
                // 仅发送从上次停下的位置到本批末尾之间新增的行。
                sender.Post(base, w, txQ, limit);
                if (w.merged && (previous == parts - 2 || (previous >= 0 && limit - sender.scalesSent >= 1)))
                    // 随缩放系数报告累计可用行数，让接收卡能先加已经到齐的部分。
                    sender.PostProgress(base, w, txS, limit);
                // 前几组专家已全部回传，通知对方可以开始按顺序求和。
                if (advance) PublishEpoch(base, w.rank, sender.peer, prefixReady);
                // 标记本批开始回传和发完进度通知的时刻。
                LIQUID_TRACE_MARK(13 + 2 * previous);
            }
        }
        if (tailFrontier) {
#ifdef DEEPEP_LIQUID_TRACE
            auto* last = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker) *
                                     TraceSpan::words;
            // 记录最后一批里先算好的部分等了多久。
            asc_store_dev(last + 24, asc_get_system_cycle());
#endif
            // 只等最后一批中先算好的那部分，剩下的列还可以继续算。
            WaitProjection<true>(downFlag + parts - 1);
#ifdef DEEPEP_LIQUID_TRACE
            // 记录最后一批里先算好的部分等了多久。
            asc_store_dev(last + 25, asc_get_system_cycle());
#endif
            // 把提前完成的尾部行压成整数，缩短最后一批集中回传的时间。
            row_quant::ReturnRowsPipelined<true>(dot, downChannels, scales, expertIds, txQ, txS, index,
                                                 cuts[parts - 1].row, tailFrontier, k, worker, workers);
#ifdef DEEPEP_LIQUID_TRACE
            // 记录尾部提前回传的这部分已经量化完成。
            asc_store_dev(last + 26, asc_get_system_cycle());
#endif
            // 报告本核负责的尾部行已经可以读。
            asc_sync_inter_arrive(PIPE_MTE3, sendFlag + parts - 1);
            // 等这部分行都写完，准备发出最后一批的第一段。
            asc_sync_inter_wait(PIPE_S, sendFlag + parts - 1);
            if (worker < 15) {
                // 确定这张卡在提前完成的尾部行中占多少行。
                const int limit = ReturnPrefix(sender.prefix, expertIds, index, sender.first, sender.begin, sender.peer,
                                               w.slots, tailFrontier, w.merged, extraExpert);
#ifdef DEEPEP_LIQUID_TRACE
                // 记录尾部第一段发送及进度通知的提交时间。
                asc_store_dev(last + 27, asc_get_system_cycle());
#endif
                // 把先算好的尾部行立即发回，让对方可以边收边加。
                sender.Post(base, w, txQ, limit);
                // 告诉接收卡目前能读到哪一行，后续行会另行通知。
                sender.PostProgress(base, w, txS, limit);
#ifdef DEEPEP_LIQUID_TRACE
                // 记录尾部第一段发送及进度通知的提交时间。
                asc_store_dev(last + 28, asc_get_system_cycle());
#endif
            }
        }
        return;
    }
    // 只把需要协助回传的批次留到权重准备结束后再做。其他批次提前报到，避免让等待拖慢权重读取。
    // 这组核不参与尾部的第一段量化，先报到后继续供给权重。
    if (tailFrontier) asc_sync_inter_arrive(PIPE_MTE3, sendFlag + parts - 1);
    // 第二批拆分时提前报到，避免负责发送的核等一个没有分配到行的核。
    if (!stream && split) asc_sync_inter_arrive(PIPE_MTE3, packetFlag);
    const int emptyEnd = stream ? gatherFlag + readGroups : sendFlag + (shareReturn ? sharedWave : parts - 1);
    for (int flag = fusedDispatch ? headFlag + 1 : headFlag; flag < emptyEnd; ++flag)
        // 本轮没有分到回传行的核也要报到，确保其他核能按时结束等待。
        asc_sync_inter_arrive(PIPE_MTE3, flag);
#endif
    // 第一层比第二层领先两批，给中间激活留出时间。准备权重的核按矩阵核相同的顺序供数。
    Projection up{x,
                  packed,
                  params,
                  static_cast<uint32_t>(n),
                  static_cast<uint32_t>(k),
                  static_cast<uint32_t>(k),
                  static_cast<uint32_t>(worker)};
    Projection reduce{codes,
                      down,
                      downParams,
                      static_cast<uint32_t>(k),
                      static_cast<uint32_t>(n / 2),
                      static_cast<uint32_t>(k),
                      static_cast<uint32_t>(worker)};
    if constexpr (useFixpipe) {
        up.channelParams = channels;
        reduce.channelParams = downChannels;
    }
    uint32_t sequence = 0;
    if (stream) {
        // 按专家交错计算两层，前一个专家可以算第二层时就穿插执行。
        StreamGmm<banks>(up, reduce, ends, dot, sequence LIQUID_TRACE_ARG);
#ifdef __DAV_C310_VEC__
        // 处理掉已经搬入的最后几块权重，确保矩阵核能完成末尾的列。
        FinishWeights<banks, true>(0, sequence * 2 LIQUID_SAMPLE_ARG(Detail(trace, worker)));
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        // 记录等待片上权重空间释放的起点。
        Tick(Detail(trace, worker) + sequence * 2);
#endif
#endif
        // 等矩阵核用完权重后收回片上空间，接下来用它准备回传。
        CloseRing<banks, true>();
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_CUBE__)
        auto* record = trace + (static_cast<int>(TraceStage::Gmm1) * TraceSpan::lanes + worker) * TraceSpan::words;
        // 标出本核结束权重准备的时间，后面可以转去协助回传。
        asc_store_dev(record + 176, asc_get_system_cycle());
#endif
#ifdef __DAV_C310_VEC__
        // 在重复使用UB之前，请先读完最后的权重组。
        // 确保最后一块权重被取走，再把同一片空间让给结果量化。
        PipeBarrier<PIPE_ALL>();
        // 权重准备结束后，利用空出来的核帮忙压缩最后两个专家的结果。
        QuantizeTail(ends, dot, downChannels, scales, expertIds, txQ, txS, index, w.width LIQUID_TRACE_ARG);
        // 逐一收回前面各批次用过的通知，避免下轮误用本轮的信号。
        for (int flag = headFlag; flag < emptyEnd; ++flag) asc_sync_inter_wait(PIPE_MTE3, flag);
        // 等各个专家的中间行全部完成交接，放回可复用的通知位置。
        for (int i = 0; i < rowDepth; ++i) asc_sync_inter_wait(PIPE_MTE3, rowFlag + i);
#endif
        return;
    }
    // 矩阵核和准备权重的核必须选择相同的分工。每个专家都只占一个行块且切点恰好落在专家边界时，
    // 第二层可以按连续列分配，否则各核轮流领取任务。
    bool linear = w.merged && !localWork && cuts[1].expert == 8 && cuts[2].expert == 14 && cuts[3].expert == 19 &&
                  cuts[1].row == ends[7] && cuts[2].row == ends[13] && cuts[3].row == ends[18];
    if (linear) {
        int previous = 0;
#pragma unroll 4
        for (int e = 0; e < 24; ++e) {
            const int next = ends[e];
            linear &= static_cast<uint32_t>(next - previous - 1) < tile;
            previous = next;
        }
    }
#if defined(DEEPEP_LIQUID_TRACE) && defined(__DAV_C310_CUBE__)
    auto* schedule = trace + (static_cast<int>(TraceStage::Gmm2) * TraceSpan::lanes + worker) * TraceSpan::words;
    // 记录每个核是连续分列、轮流分列还是复用了本地预计算。
    asc_store_dev(schedule + 189, static_cast<int64_t>(linear ? 1 : localWork ? 15 : 0));
#endif
    if (localWork) {
        // 后一列的负责核向后挪 15 位。15 和 28 互质，轮一遍后每个核恰好都能分到任务。
        reduce.task = (worker * 15 + 14) % 28;
    }
    constexpr int lead = 2;
    for (int wave = 0; wave < parts + lead; ++wave) {
        if (wave < parts) {
            // 只跳过本卡提前算完的部分，激活和第二层仍按原来的行范围处理。
            Boundary first = cuts[wave];
            if (first.row < localHead) first.row = localHead;
            // 计算当前批第一层的门控和候选值，已经提前计算的本地部分直接复用。
            RunGmm<banks, Pass::Up>(up, ends, dot, experts, first, cuts[wave + 1], wave, sequence LIQUID_TRACE_ARG,
                                    nullptr, linear, localWork ? prefix + localBase : nullptr, 0, extraExpert);
        }
        if (wave >= lead) {
            const int ready = wave - lead;
            // 穿插计算已经拿到中间激活的较早批次，给回传留出和后续计算重叠的时间。
            RunGmm<banks, Pass::Down>(reduce, ends, dot, experts, cuts[ready], cuts[ready + 1], ready,
                                      sequence LIQUID_TRACE_ARG, nullptr, linear, nullptr,
                                      ready == parts - 1 ? tailFrontier : 0);
        }
    }
#ifdef __DAV_C310_VEC__
    // 把最后几个提前读入的权重块展开并送给矩阵核。
    FinishWeights<banks, true>(0, sequence * 2);
#endif
    // 等所有核用完片上数据，再把这部分空间让给回传量化。
    CloseRing<banks, true>();
#ifdef __DAV_C310_VEC__
#ifdef DEEPEP_LIQUID_TRACE
    // 同一对向量核分开记时，协助回传的那组核使用第 18 到 20 项。
    auto* helper = trace +
                   (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker) * TraceSpan::words +
                   18;
    // 标出本核结束权重准备的时间，后面可以转去协助回传。
    asc_store_dev(helper, shareReturn ? asc_get_system_cycle() : static_cast<int64_t>(0));
#endif
    // 逐一收回前面各批次用过的通知，避免下轮误用本轮的信号。
    for (int flag = headFlag; flag < emptyEnd; ++flag) asc_sync_inter_wait(PIPE_MTE3, flag);
    // 如果之前拆开了第二批，收回为提前发送单独用过的通知。
    if (split) asc_sync_inter_wait(PIPE_MTE3, packetFlag);
    // 等分配给本核协助处理的那批第二层结果写完。
    WaitProjection(downFlag + sharedWave);
    if (shareReturn) {
        // 权重送完后标记这块空间可以交给回传量化使用。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        // 确保最后的权重搬运结束，再用同一片空间存放回传数据。
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
#ifdef DEEPEP_LIQUID_TRACE
        // 记录原先负责权重的核帮忙量化回传行用了多久。
        asc_store_dev(helper + 1, asc_get_system_cycle());
#endif
        // 帮另一组核分担部分行的压缩工作，减少第二层结束后的集中处理时间。
        row_quant::ReturnRowsPipelined(dot, downChannels, scales, expertIds, txQ, txS, index, cuts[sharedWave].row,
                                       cuts[sharedWave + 1].row, k, worker + workers, 2 * workers);
#ifdef DEEPEP_LIQUID_TRACE
        // 记录原先负责权重的核帮忙量化回传行用了多久。
        asc_store_dev(helper + 2, asc_get_system_cycle());
#endif
        // 本核负责的行已写完，通知负责回传的核。
        asc_sync_inter_arrive(PIPE_MTE3, sendFlag + sharedWave);
        // 确认两组核都完成分配的行，再结束这次协作。
        asc_sync_inter_wait(PIPE_MTE3, sendFlag + sharedWave);
    }
    // 等最后一段提前发送的行都交付完，再回收它的通知。
    if (tailFrontier) asc_sync_inter_wait(PIPE_MTE3, sendFlag + parts - 1);
#endif
#endif
}
}  // namespace liquid256::gmm
