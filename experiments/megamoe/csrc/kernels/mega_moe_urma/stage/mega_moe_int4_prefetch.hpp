#pragma once

#include "kernels/mega_moe_urma/stage/mega_moe_int4_return.hpp"

namespace liquid256::gmm {
#ifdef __DAV_C310_VEC__
// 一行输入可能由多个向量核共同写出，等需要的行都写好后再通知矩阵核读取。
__aicore__ inline void PublishInput(int flag)
{
    // 各核在自己的输入行写完后报到，其他核可能还在补同一批的行。
    asc_sync_inter_arrive(PIPE_MTE3, flag);
    // 等所有负责输入的核写完，再允许矩阵乘读取整段数据。
    asc_sync_inter_wait(PIPE_MTE3, flag);
    // 通知与本核配对的矩阵计算核，这段输入已经可以使用。
    asc_sync_intra_arrive(PIPE_MTE3, flag);
}

// 后处理既要读取每行的比例，又要读取这一行的点积，两者都要等矩阵核写完。
template <bool ahead = false>
__aicore__ inline void WaitProjection(int flag)
{
    // 先等矩阵计算核写完这一批结果，避免后处理读到旧的点积。
    asc_sync_intra_wait(PIPE_MTE2, flag);
    // 将矩阵计算完成的消息传给负责读取行系数的单元。
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(7);
    // 如果没有提前搬下一批，也要让读取缩放系数的指令等到同一份结果就绪。
    if constexpr (!ahead) AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
}

// 同一张卡上的输入直接复制到后续专家的计算位置，搬运时其他卡的读取请求可以继续传输。
__aicore__ inline void CopyLocalTail(__gm__ uint8_t* base, Wire w, __gm__ int32_t* prefix, __gm__ uint32_t* localQ,
                                     __gm__ int8_t* x, int worker)
{
    const int e = pushedExperts + worker;
    if (e >= streamExperts) return;
    const int id = w.rank * w.local + e;
    const int first = prefix[id - 1];
    const int count = prefix[id] - first;
    auto* ends = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    // 从本卡这一段的结束位置减去行数，得到第一层写入起点。
    const int row = ReadGmBypassDCache(ends + 16 * e + w.rank) - count;
    GlobalTensor<uint32_t> source, target;
    // 从本地打包区直接读取本卡行，免去一次跨卡请求。
    source.SetGlobalBuffer(localQ);
    // 把本卡行写到第一层约定的专家位置，远端行随后会补到它旁边。
    target.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x));
    constexpr int rows = 16;
    const int words = w.width / 4;
    // 给本地搬运留出一块中转空间，和远端传输各自进行。
    LocalTensor<uint32_t> packet(TPosition::VECCALC, 0, rows * words);
    for (int i = 0; i < count; i += rows) {
        const int n = count - i < rows ? count - i : rows;
        // 把本卡自己的输入读到片上，其他卡的输入此时仍在传输。
        DataCopy(packet, source[(first + i) * words], n * words);
        // 在输入搬完的位置加上标记，让写出单元知道从何时起可以复制。
        SetFlag<HardEvent::MTE2_MTE3>(0);
        // 等连续几行读完再写到新位置，防止一行只复制了一部分。
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        // 把本卡贡献放入专家输入表，为远端数据留出对应的行。
        DataCopy(target[(row + i) * words], packet, n * words);
        // 标记本次写出已经结束，下一次读取可以重用这块临时空间。
        SetFlag<HardEvent::MTE3_MTE2>(0);
        // 等本次复制结束，再把下一批行读进同一块空间。
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
}

// 前三个专家会先算本卡的输入，所以建表时把本卡的行放在最前面。
// 把来源卡的编号换成它在表里的位置。原先排在本卡前面的卡要往后挪一位。
__aicore__ inline int PeerRowSlot(int expert, int rank, int peer)
{
    return expert < launchExperts ? peer + (peer < rank) : peer;
}

// 相邻两组读取尽量分到两条队列。确认这一组完成时，就不必连下一组一起等。
__aicore__ inline uint32_t ReadQp(int group, bool split)
{
    return split ? 1 + ((group - 1) & 1) : MegaMoeUrma::kCommunicationQp;
}

// 每个专家在各张卡上的行范围已经算好。负责这张卡的核按表取数，随后由同一个核确认读取结束。
__aicore__ inline void PrefetchGroup(__gm__ uint8_t* base, Wire w, int peer, __gm__ int8_t* x, int group, int worker,
                                     bool stream LIQUID_TRACE_PARAM)
{
    // 选出负责这组读取的通信队列，尽量让相邻两组可以各自推进。
    const uint32_t qp = ReadQp(group, stream && w.splitReads);
    // 找到当前来源卡发来的行边界表，它决定每个专家的数据从哪里取。
    auto* table = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8;
    auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    // 根据来源卡编号定位待读取的那份连续输入。
    auto* input = base + w.Inbox() + peer * w.slots * w.width;
    auto* output = reinterpret_cast<__gm__ uint8_t*>(x);
    int begin = readCuts[group];
    if (group == 1) {
        // 先扣除排在本卡之前的专家占用的行数，得到本卡范围的起点。
        const int offset = w.rank ? ReadGmBypassDCache(table - 1) : 0;
        // 用对方发来的行数判断它已经推送到哪个专家，避免再读一次。
        begin = ReadBegin(ReadGmBypassDCache(table + launchExperts - 1) - offset, ReadGmBypassDCache(table) - offset,
                          w.slots);
    }
    const int end = readCuts[group + 1];
#ifdef DEEPEP_LIQUID_TRACE
    if (group == 1) {
        auto* owner =
            trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words;
        // 记下首次主动读取从哪个专家开始，便于检查首批分工。
        asc_store_dev(owner + 92, static_cast<int64_t>(begin));
    }
    // 输入集中在少数卡时，等数据的记录可能占满原来的位置。把发起读取的时刻另记在建表区域。
    auto* marks = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words +
                  80 + 2 * group;
    // 记录发起这一组远端读取前后的时间，便于和真正等数据的时间分开。
    asc_store_dev(marks, asc_get_system_cycle());
#endif
    // 用前一个专家的结束位置作起点，避免重复读取前面的行。
    int first = ReadGmBypassDCache(table + begin - 1);
    // 取本组最后一个专家的结束位置，后面的行留给下一组。
    const int limit = ReadGmBypassDCache(table + end - 1);
    for (int e = begin; first < limit && e < end; ++e) {
        // 读取当前专家的结束行，和起点相同就表示这个来源没有给它输入。
        const int next = ReadGmBypassDCache(table + e);
        if (next == first) continue;
        const int count = next - first;
        // 找到该专家中这张来源卡的行段，确定远端输入写到哪里。
        const int slot = PeerRowSlot(e, w.rank, peer);
        // 从本卡的专家行表算出起始位置，让远端读取直接落到计算需要的行。
        const int row = ReadGmBypassDCache(rowEnds + 16 * e + slot) - count;
        auto* dst = output + row * w.width;
        auto* src = input + first * w.width;
        // 直接请通信设备把对方的连续输入读到第一层计算位置，当前核继续安排后面的专家。
        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_RO>(dst, src, nullptr, count * w.width,
                                                                                peer, qp, 0U);
        first = next;
    }
#ifdef DEEPEP_LIQUID_TRACE
    // 标出本组所有读取请求都已发出的时刻，后面再确认数据何时到齐。
    asc_store_dev(marks + 1, asc_get_system_cycle());
#endif
}

// 只取下一批第一层需要的行。用来源卡和本地的两组行边界就能找到它们，无需再扫描全部专家编号。
__aicore__ inline void PrefetchRows(__gm__ uint8_t* base, Wire w, int peer, __gm__ int8_t* x, __gm__ int64_t* ends,
                                    int begin, int end, int slot, int worker LIQUID_TRACE_PARAM)
{
    constexpr int qp = MegaMoeUrma::kCommunicationQp;
    // 找到当前来源卡发来的行边界表，它决定每个专家的数据从哪里取。
    auto* table = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8;
    auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    // 根据来源卡编号定位待读取的那份连续输入。
    auto* input = base + w.Inbox() + peer * w.slots * w.width;
    auto* output = reinterpret_cast<__gm__ uint8_t*>(x);
    // 先扣除排在本卡之前的专家占用的行数，得到本卡范围的起点。
    const int offset = w.rank ? ReadGmBypassDCache(table - 1) : 0;
    // 从对方已发出的最后一行之后开始读，避免重复传输。
    int expert =
        ReadBegin(ReadGmBypassDCache(table + launchExperts - 1) - offset, ReadGmBypassDCache(table) - offset, w.slots);
    while (expert + 1 < w.local && ends[expert] <= begin) ++expert;
    // 用前一个专家的结束位置作起点，避免重复读取前面的行。
    int first = ReadGmBypassDCache(table + expert - 1);
#ifdef DEEPEP_LIQUID_TRACE
    auto* marks = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words +
                  80 + 2 * slot;
    // 记录按行取数据的开始和结束提交时刻，方便与按组读取比较。
    asc_store_dev(marks, asc_get_system_cycle());
#endif
    for (; expert < w.local; ++expert) {
        // 读取当前专家的结束行，和起点相同就表示这个来源没有给它输入。
        const int next = ReadGmBypassDCache(table + expert);
        const int count = next - first;
        if (count) {
            // 查出这个专家分给当前来源卡的行段，再和本批要算的行取交集。
            const int source = PeerRowSlot(expert, w.rank, peer);
            // 取出这一来源在当前专家的结束行，限制本次读取的长度。
            const int tail = ReadGmBypassDCache(rowEnds + 16 * expert + source);
            const int start = tail - count;
            const int lower = start > begin ? start : begin;
            const int upper = tail < end ? tail : end;
            if (lower < upper) {
                auto* dst = output + lower * w.width;
                auto* src = input + (first + lower - start) * w.width;
                // 只读本批第一层确实要用的那几行，让剩余输入稍后再传。
                aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_RO>(
                    dst, src, nullptr, (upper - lower) * w.width, peer, qp, 0U);
            }
        }
        if (end <= ends[expert]) break;
        first = next;
    }
#ifdef DEEPEP_LIQUID_TRACE
    // 记录按行取数据的开始和结束提交时刻，方便与按组读取比较。
    asc_store_dev(marks + 1, asc_get_system_cycle());
#endif
}

// 等这一组输入从所有来源卡读齐，再通知矩阵核开算。只确认分给这组的队列。
__aicore__ inline void ReleaseReadGroup(int peer, int worker, int group, bool split LIQUID_TRACE_PARAM)
{
#ifdef DEEPEP_LIQUID_TRACE
    auto* marks =
        trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words + 60 + 2 * group;
    // 记录等待读取结束和通知矩阵核的时间，判断传输是否赶上计算。
    asc_store_dev(marks, asc_get_system_cycle());
#endif
    if (worker < 15) {
        // 确认本组在所选队列上的读取都已完成，矩阵计算核才可以使用这些行。
        aclshmemx_udma_qp_quiet(peer, ReadQp(group, split));
        // 把刚才核对的进度交给负责发布消息的单元，确保它按顺序通知其他核。
        SetFlag<HardEvent::S_MTE3>(0);
        // 使后面的就绪通知排在远端读取确认之后。
        WaitFlag<HardEvent::S_MTE3>(0);
    }
    const int fence = gatherFlag + group;
    // 让每个负责取数据的核分别报告这一组已读完。
    asc_sync_inter_arrive(PIPE_MTE3, fence);
    // 等所有来源的行都填好，避免矩阵乘看到缺行的输入。
    asc_sync_inter_wait(PIPE_MTE3, fence);
    // 通知配对的计算核可以开始这一组第一层计算。
    asc_sync_intra_arrive(PIPE_MTE3, fence % 4);
#ifdef DEEPEP_LIQUID_TRACE
    // 记录等待读取结束和通知矩阵核的时间，判断传输是否赶上计算。
    asc_store_dev(marks + 1, asc_get_system_cycle());
#endif
}
#endif
}  // namespace liquid256::gmm
