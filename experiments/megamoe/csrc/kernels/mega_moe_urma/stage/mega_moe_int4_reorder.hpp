#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_int4_transport.hpp"

namespace MegaMoeInt4 {
// 把一行分给多个线程复制。最多分四段，输入宽度为 3840 时最后一段只复制有效列。
__simt_callee__ inline void CopyToken(__gm__ const uint32_t* src, __gm__ uint32_t* dst, int words)
{
    // 用线程编号把一整行拆成多份，每个线程只搬自己的列。
    const int lane = Simt::GetThreadIdx<0>();
    uint32_t value[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = i * threads + lane;
        if (col < words) value[i] = src[col];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = i * threads + lane;
        if (col < words) dst[col] = value[i];
    }
}

// 发送时按来源卡摆放，计算时按专家摆放。为每个有效输入算出两种位置的对应关系。
// 这样第一层能连续读取同一专家的数据，第二层算完也能沿原路发回。
template <bool gather, int writers = blocks>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void BuildMap(
    __gm__ int32_t* summaries, __gm__ int32_t* selfEnds, __gm__ int64_t* groupEnds, __gm__ int32_t* index,
    __gm__ int32_t* expertId, __gm__ int32_t* stats, int rank, int slots, int local, __gm__ uint32_t* wireQ,
    __gm__ float* wireS, __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ uint32_t* dstQ, __gm__ float* dstS,
    int width, int merged, int writer, int extraExpert)
{
    // 组内的每个线程负责一部分来源，随后把各来源的行数加起来。
    const int lane = Simt::GetThreadIdx<0>() % 32;
    const int experts = local * 16;
    const int base = rank * local;
    const int stride = merged ? fieldsPerRow * slots + 32 : experts;
    // 按线程组分配专家和来源卡的组合，让各组可以一起建表。
    for (int pair = writer * 8 + Simt::GetThreadIdx<0>() / 32; pair < local * 16; pair += writers * 8) {
        // 把同一个热门专家的 16 个来源分给多个核，避免某一个核独自搬完全部行。
        const int e = gather ? pair % local : pair / 16;
        // 先摆放本地已有的输入，允许矩阵核在其他卡数据还没到时提前算一部分。
        const int slot = gather ? pair / local : pair % 16;
        const bool localFirst = merged && (e < launchExperts || e == extraExpert);
        const int src = localFirst ? (slot == 0 ? rank : slot - (slot <= rank)) : slot;
        const int laneSlot = localFirst ? (lane == rank ? 0 : lane + (lane < rank)) : lane;
        int part = 0;
        if (lane < 16) {
            auto* ends = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
            const int before = base ? ends[base - 1] : 0;
            const int stop = base + e + (laneSlot < slot);
            part = stop ? ends[stop - 1] - before : 0;
        }
        // 把各卡贡献的行数相加，找出当前专家在本卡输入表中的结束行。
        const int row = Simt::WarpReduceAddSync(part);
        // 负责第一个位置的线程同时汇总首批行数，供其他核决定何时开算。
        // 只有分批传输才需要多记一个边界，告诉第一层最早能用多少行。
        if (slots > StandaloneSlots(local) && slot == 0 && e == local / gmm::headDivisor) {
            const bool wasTrimmed = part > slots / gmm::headLoadDivisor && (merged ? part > minHeadRows : lane != rank);
            int e0 = 0, e1 = 0;
            if (lane < 16) {
                auto* source = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
                e0 = source[base] - (base ? source[base - 1] : 0);
                if (merged) e1 = source[base + 1] - source[base];
            }
            const int limit = slots / gmm::headLoadDivisor;
            const bool trimmed = wasTrimmed && (!merged || e0 > firstRowsPerSource || e0 > limit || e1 > limit ||
                                                part - e0 - e1 > limit);
            // 只要有一张卡缩短了首包，就按较短的范围安排起步计算。
            const int anyTrimmed = Simt::WarpReduceAddSync(static_cast<int>(trimmed));
            // 检查哪些卡提前计算了本地输入，后续排任务时要避开已算部分。
            const bool shorter = lane < 16 && lane != rank && ReadBegin(part, e0, slots) <= skewPush;
            // 汇总各卡的判断，让同一组线程按相同规则处理提前算好的本地行。
            const auto hasLocalPrologue = Simt::WarpReduceAddSync(static_cast<int>(merged && (wasTrimmed || shorter)));
            const int firstExpert = e0 < firstRowsPerSource ? e0 : firstRowsPerSource;
            // 首批被缩短时，只统计各卡已发出的专家 0 的行。
            const int ready = anyTrimmed ? Simt::WarpReduceAddSync(firstExpert) : row;
            if (lane == 0) {
                const int head = hasLocalPrologue ? ready | gmm::singleExpertStreamDisabled : ready;
                // 如果一批只算到某个专家的中间，回传时也要沿用本卡优先的行顺序。
                groupEnds[local] = (static_cast<int64_t>(extraExpert + 1) << 32) | head;
            }
        }
        auto* ends = src == rank ? selfEnds : summaries + (src - (merged && src > rank)) * stride;
        const int first = base + e ? ends[base + e - 1] : 0;
        const int count = ends[base + e] - first;
        const int sendBase = base ? ends[base - 1] : 0;
        // 融合发送时，远端行数表和行比例放在一起。即使某卡没有输入，也要保留它对应的位置。
        if (merged && lane == 0) {
            auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(wireQ) - 16 * experts;
            // 前三个专家先放本地行，算回传位置时也必须采用同样的排列。
            rowEnds[16 * e + (e == extraExpert ? src : slot)] = row + count;
        }
        if (slot == 15) {
            if (lane == 0) groupEnds[e] = row + count;
            // 同一组线程已经得到各卡的行数，可以直接求出这个专家对应的行区间。
            if (stats != nullptr) {
                int received = 0;
                if (lane < 16) {
                    auto* source = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
                    received = source[base + e] - (base + e ? source[base + e - 1] : 0);
                }
                // 把各张卡给这个专家的行数加起来，给矩阵乘划定输入范围。
                const int total = Simt::WarpReduceAddSync(received);
                if (lane == 0) stats[e] = static_cast<uint32_t>(stats[e]) + total;
            }
        }
        int headRow = row;
        int tailRow = row;
        // 判断专家 0 是否要把先到的行放在一起，让第一层尽快开算。
        const bool splitHead = e == 0 && slots > StandaloneSlots(local);
        if (splitHead) {
            // 先把各卡最早送到的几行放在一起，每张卡内部的行序保持一致。
            int n = 0;
            if (lane < 16) {
                auto* source = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
                n = source[base] - (base ? source[base - 1] : 0);
            }
            const int head = n < firstRowsPerSource ? n : firstRowsPerSource;
            // 数出排在当前来源之前的首批行，决定本卡这段行从哪里写起。
            headRow = Simt::WarpReduceAddSync(laneSlot < slot ? head : 0);
            const int ownHead = count < firstRowsPerSource ? count : firstRowsPerSource;
            // 算出后续行的存放位置，防止它们插进第一批正在计算的行之间。
            tailRow = row + Simt::WarpReduceAddSync(head) - headRow - ownHead;
        }
        const int stripe = merged ? ends[base + launchExperts - 1] - sendBase : 0;
        const int e0 = merged ? ends[base] - sendBase : 0;
        // 标记需要接收卡主动读取的行，后面整理输入时跳过这些位置。
        const bool pull = merged && rank != src && e >= ReadBegin(stripe, e0, slots);
        for (int i = lane; i < count; i += 32) {
            const int target = (i < firstRowsPerSource ? headRow : tailRow) + i;
            int route = src * slots + first - sendBase + i;
            // 用第 16 到 29 位记下同一来源有多少行连续，第 30 位标记这些行是否由接收端主动读取。
            // 分批计算时记录每个来源的行边界，后续读数据就能按表定位。
            if (!gather && slots > StandaloneSlots(local)) {
                const bool split = splitHead && i < firstRowsPerSource && count > firstRowsPerSource;
                const int remaining = (split ? firstRowsPerSource : count) - i;
                route |= remaining << routeBits;
            }
            if (pull) {
                route |= pullBit;
            }
            if (merged) {
                const int field = (src - (src > rank)) * stride + fieldsPerRow * (first - sendBase + i);
                const int own = fieldsPerRow * (first + i) + 32 * (rank + 1);
                dstS[target] = src == rank ? localS[own] : wireS[field];
                // 中间激活的行比例和路由权重各用一段，与 FC2 输出行一一对应。
                if constexpr (jointMode)
                    dstS[2 * maxRoutes + target] = src == rank ? localS[own + 1] : wireS[field + 1];
            }
            index[target] = route;
            expertId[target] = e;
        }
        if constexpr (gather) {
            // 既然已经知道读写位置，就直接把这几行送到计算区，省去再查一次表。
            const int from = src == rank ? first : src * slots + first - sendBase;
            auto* scale = src == rank ? localS : wireS;
            for (int i = lane; i < count; i += 32) dstS[row + i] = scale[from + i];
            const int vectors = width / 16;
            auto* input = reinterpret_cast<__gm__ uint4*>(src == rank ? localQ : wireQ) + from * vectors;
            auto* output = reinterpret_cast<__gm__ uint4*>(dstQ) + row * vectors;
            for (int i = 0; i < count; ++i) {
                uint4 values[8];
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int col = v * 32 + lane;
                    if (col < vectors) values[v] = input[i * vectors + col];
                }
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int col = v * 32 + lane;
                    if (col < vectors) output[i * vectors + col] = values[v];
                }
            }
        }
    }
}

// 单独建表时从这里启动。大批量融合执行时，建表工作由负责两层计算的任务一并完成。
__aicore__ inline void LiquidMap(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ int64_t* groups,
                                                __gm__ int32_t* index, __gm__ int32_t* expert, __gm__ int32_t* stats,
                                                __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ uint32_t* dstQ,
                                                __gm__ float* dstS, Wire w LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    // 记录接收端根据各卡行数建立本地专家表的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Map, get_block_idx());
    auto* summaries = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    // 找到 16 张来源卡发来的整数输入的起点。
    auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
    // 跳过所有整数输入，找到各行配套的缩放系数。
    auto* scale = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
    if (w.merged) {
        // 列 [7,31] 包含前一个端点和 24 个本地端点。
        summaries = reinterpret_cast<__gm__ int32_t*>(scale) + 8 - w.rank * w.local;
        scale += 32;
    }
    if (dstQ && !w.merged) {
#ifdef DEEPEP_LIQUID_TRACE
        // 标出这次在建表时已经顺便搬完了输入。
        asc_store_dev(timer.record + 2, static_cast<int64_t>(1));
#endif
        // 小批量时边算目标位置边把输入放好，省去一次单独的搬运。
        Simt::VF_CALL<BuildMap<true>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats, w.rank,
                                      w.slots, w.local, q, scale, localQ, localS, dstQ, dstS, w.width, w.merged,
                                      get_block_idx(), -1);
    } else {
        // 先记下每行的来源和回传地址，后续按第一层需要的顺序再搬数据。
        Simt::VF_CALL<BuildMap<false>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats, w.rank,
                                       w.slots, w.local, q, scale, localQ, localS, dstQ, dstS, w.width, w.merged,
                                       get_block_idx(), -1);
    }
#endif
}

#ifdef __DAV_C310_VEC__
// 每次在八行内查找同一来源的连续数据，合并搬运请求，遇到下一张卡就另起一段。
__aicore__ inline void GatherRuns(__gm__ uint32_t* wireQ, __gm__ float* wireS, __gm__ uint32_t* localQ,
                                  __gm__ float* localS, __gm__ uint32_t* dstQ, __gm__ float* dstS, __gm__ int32_t* ends,
                                  __gm__ int32_t* index, Wire w, int firstRow, int rows, int worker, int workers,
                                  __gm__ uint8_t* base, int signal, int segment LIQUID_TRACE_PARAM)
{
#ifdef DEEPEP_LIQUID_TRACE
    // 打点区第 8 到 191 项分段记录各次取数和等待，便于还原每张卡的等待位置。
    auto* waits = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words + 8 +
                  segment * 46;
    int acquired = 0;
#endif
    constexpr int rowsPerStripe = 8;
    constexpr int banks = 4;
    constexpr int bankBytes = rowsPerStripe * (4096 + sizeof(float));
    static_assert(banks * bankBytes <= 248 * 1024);
    InitSocState();
    // 把常用的行号先搬到核内，再用剩余空间轮换存放几组连续行。
    constexpr int planBytes = 248 * 1024 - banks * bankBytes;
    const int entries = rows - firstRow;
    const bool cachedPlan = entries > 0 && entries <= planBytes / sizeof(int32_t);
    // 留一块空间存本核经常查的行号表，减少对显存的重复访问。
    LocalTensor<int32_t> plan(TPosition::VECCALC, banks * bankBytes, planBytes / sizeof(int32_t));
    if (cachedPlan) {
        GlobalTensor<int32_t> indices;
        // 指向建表时记录的行号，后面通过它查找每行来自哪张卡。
        indices.SetGlobalBuffer(index);
        // 把本次要处理的行号表一次搬到片上，查相邻行时不用重复访问显存。
        DataCopyPad(plan, indices[firstRow], {1U, static_cast<uint32_t>(entries * sizeof(int32_t)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0});
        // 行号表搬完就发出标记，便于后面查询每行的来源。
        SetFlag<HardEvent::MTE2_S>(1);
    }
    uint32_t ready = 1U << w.rank;
    const int localBegin = w.rank * w.slots;
    const int first = w.rank ? ends[w.rank * w.local - 1] : 0;
    GlobalTensor<uint32_t> codesOut;
    GlobalTensor<float> scalesOut;
    // 指向按专家排列的第一层输入区。
    codesOut.SetGlobalBuffer(dstQ);
    // 指定配套的行比例存放位置，行号与激活一一对应。
    scalesOut.SetGlobalBuffer(dstS);
    // 把所有临时位置标记为空，允许第一批行直接搬入。
    for (int bank = 0; bank < banks; ++bank) SetFlag<HardEvent::MTE3_MTE2>(bank);
    // 等行号表读完，才能判断哪些行来自同一张卡。
    if (cachedPlan) WaitFlag<HardEvent::MTE2_S>(1);
    int bank = 0;
    // 每段行固定交给同一个核。第一遍只搬已经到齐的数据，最后一遍再等还没到的来源。
    // 这样一张慢卡不会挡住其他卡的输入。
    uint32_t active = 0xffffU;
    while (active) {
        uint32_t pending = 0;
        const bool finalPass = (active & (active - 1)) == 0;
        for (int start = firstRow + worker * rowsPerStripe; start < rows; start += workers * rowsPerStripe) {
            const int stop = start + rowsPerStripe < rows ? start + rowsPerStripe : rows;
            for (int row = start; row < stop;) {
                // 先查片上保存的地址表，表太大时才按行访问显存。
                const int route = cachedPlan ? plan.GetValue(row - firstRow) : index[row];
                const int mapped = route & routeMask;
                const int peer = mapped / w.slots;
                const bool local = peer == w.rank;
                const int run = (route & ~pullBit) >> routeBits;
                const bool pull = route & pullBit;
                const int count = run < stop - row ? run : stop - row;
                const uint32_t bit = 1U << peer;
                if (pull || !(active & bit) || (pending & bit)) {
                    row += count;
                    continue;
                }
                if (!(ready & bit)) {
                    // 根据这张卡实际发出的范围，确定读这一段需要等哪个通知。
                    int required = RequiredSignal(w, peer, signal);
                    if (signal == expertZeroReady) {
                        // 如果专家 0 的行太多，发送方会分两次发。读取后半段前需要额外确认一次。
                        static_assert(firstRowsPerSource >= maxSlots / gmm::headLoadDivisor);
                        // 找到当前来源卡发来的行边界表，它决定每个专家的数据从哪里取。
                        auto* table = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8;
                        // 先扣除排在本卡之前的专家占用的行数，得到本卡范围的起点。
                        const int before = w.rank ? ReadGmBypassDCache(table - 1) : 0;
                        // 计算专家 0 的总行数，判断当前行是否超出首批已经发到的范围。
                        const int rowsE0 = ReadGmBypassDCache(table) - before;
                        required = rowsE0 > firstRowsPerSource ? expertZeroReady : headSignal;
                    }
                    // 先看对方的数据到没到，若还没到就先处理其他已经到齐的行。
                    if (!finalPass && !SourceReady(base, peer, required)) {
                        pending |= bit;
                        row += count;
                        continue;
                    }
#ifdef DEEPEP_LIQUID_TRACE
                    auto* entry = waits + 1 + 3 * acquired++;
                    // 记下本次在等哪张卡，方便从图中找到延迟来源。
                    asc_store_dev(entry, static_cast<int64_t>(peer));
                    // 分别记下等这张卡之前和之后的时刻，区分搬运与等待。
                    asc_store_dev(entry + 1, asc_get_system_cycle());
#endif
                    if (finalPass) {
                        // 已经没有其他能先搬的行，再等当前来源把需要的数据发完。
                        WaitSource(base, peer, required);
                    } else {
                        // 把已经核对过的就绪状态传给读取单元，防止它提前取数据。
                        SetFlag<HardEvent::S_MTE2>(0);
                        // 收到对方通知之后再发起本地读取，防止取到上一轮的数据。
                        WaitFlag<HardEvent::S_MTE2>(0);
                    }
#ifdef DEEPEP_LIQUID_TRACE
                    // 分别记下等这张卡之前和之后的时刻，区分搬运与等待。
                    asc_store_dev(entry + 2, asc_get_system_cycle());
#endif
                    ready |= 1U << peer;
                }
                const int from = local ? first + mapped - localBegin : mapped;
                GlobalTensor<uint32_t> codesIn;
                GlobalTensor<float> scalesIn;
                // 本卡的行从本地打包区取，其他卡的行从收件区取。
                codesIn.SetGlobalBuffer(local ? localQ : wireQ);
                // 按同样的来源选择每行的缩放系数。
                scalesIn.SetGlobalBuffer(local ? localS : wireS);
                const int words = w.width / 4;
                // 在当前轮换位置留出能放下多行整数输入的空间。
                LocalTensor<uint32_t> codes(TPosition::VECCALC, bank * bankBytes, rowsPerStripe * words);
                // 将这些行的比例紧挨着整数输入摆放，后面可以成组搬运。
                LocalTensor<float> scales(TPosition::VECCALC, bank * bankBytes + rowsPerStripe * w.width,
                                          rowsPerStripe);
                const DataCopyExtParams scaleCopy{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
                // 等这块临时空间里的上一批数据写完，再把它让给新的行。
                WaitFlag<HardEvent::MTE3_MTE2>(bank);
                // 将同一来源、地址连续的多行一起读入，减少零散的读取请求。
                DataCopy(codes, codesIn[from * words], count * words);
                // 如果比例没有跟着路由表一起送到，就从接收区补读这些行的比例。
                if (!w.merged) DataCopyPad(scales, scalesIn[from], scaleCopy, {false, 0U, 0U, 0.0f});
                // 在输入搬完的位置加上标记，让写出单元知道从何时起可以复制。
                SetFlag<HardEvent::MTE2_MTE3>(bank);
                // 等这一批行全部读入片上，再按矩阵乘所需顺序写出。
                WaitFlag<HardEvent::MTE2_MTE3>(bank);
                // 把连续的输入行写到本地专家的计算位置。
                DataCopy(codesOut[row * words], codes, count * words);
                // 按完全相同的行号摆放缩放系数，让点积结果能正确还原。
                if (!w.merged) DataCopyPad(scalesOut[row], scales, scaleCopy);
                // 标记本次写出已经结束，下一次读取可以重用这块临时空间。
                SetFlag<HardEvent::MTE3_MTE2>(bank);
                bank = (bank + 1) % banks;
                row += count;
            }
        }
        active = pending;
    }
    // 等各块临时空间最后一次写出完成，后续计算才能复用它们。
    for (int i = 0; i < banks; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
#ifdef DEEPEP_LIQUID_TRACE
    // 记录本核实际确认过哪些来源，用于解释等待分布。
    asc_store_dev(waits, static_cast<int64_t>(acquired));
#endif
}
#endif

// 只处理本卡收到的有效行。来自本卡的输入在打包区，其他卡的输入在接收区。
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void MoveRows(__gm__ uint32_t* wireQ, __gm__ float* wireS,
                                                                  __gm__ uint32_t* srcQ, __gm__ float* srcS,
                                                                  __gm__ uint32_t* dstQ, __gm__ float* dstS,
                                                                  __gm__ int32_t* ends, __gm__ int64_t* groups,
                                                                  __gm__ int32_t* index, int rank, int slots, int local,
                                                                  int width)
{
    // 按核分行、按线程分列，保证每个位置都有人搬且只搬一次。
    const int tid = Simt::GetThreadIdx<0>();
    const int begin = rank ? ends[rank * local - 1] : 0;
    const int rows = static_cast<int>(groups[local - 1]);
    // 每个核按固定的行间隔领取任务，所有核合起来正好搬完整段。
    for (int row = Simt::GetBlockIdx(); row < rows; row += blocks) {
        const int mapped = index[row];
        const bool remote = mapped / slots != rank;
        const int from = remote ? mapped : begin + mapped % slots;
        auto* q = remote ? wireQ : srcQ;
        auto* s = remote ? wireS : srcS;
        if (tid == 0) dstS[row] = s[from];
        // 把一整行从来源位置复制到表中指定的位置，每个线程只负责其中一部分。
        CopyToken(q + from * width, dstQ + row * width, width);
    }
}

// 当建表和矩阵乘都没有顺带收集输入时，单独按专家整理输入。
__aicore__ inline void LiquidMove(__gm__ uint8_t* base, __gm__ uint32_t* srcQ, __gm__ float* srcS,
                                                 __gm__ uint32_t* dstQ, __gm__ float* dstS, __gm__ int32_t* ends,
                                                 __gm__ int64_t* groups, __gm__ int32_t* index, Wire w LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    // 记录把各卡输入按专家顺序集中摆放的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Gather, get_block_idx());
    // 接收区先存 16 张卡的整数数据，后面紧跟每行对应的比例。
    auto* data = base + w.Inbox();
    auto* q = reinterpret_cast<__gm__ uint32_t*>(data);
    auto* s = reinterpret_cast<__gm__ float*>(data + 16 * w.slots * w.width);
    // 按专家顺序收集输入，让同一个专家能连续读到自己的全部行。
    Simt::VF_CALL<MoveRows>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends, groups, index, w.rank,
                            w.slots, w.local, w.width / 4);
#endif
}
}  // namespace MegaMoeInt4
