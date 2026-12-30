#pragma once

#include "kernels/mega_moe_urma/mega_moe_int4_tiling.hpp"

#include "kernels/mega_moe_urma/common/mega_moe_int4_compute_contract.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"

namespace liquid256 {
// 一行输入代表模型正在处理的一个词元。模型为每行选出几个负责计算的小网络，称为专家。
// 每个专家在一张卡上。下文的本卡指运行这段代码的卡，来源卡指最初拿到这行输入的卡。
// 分发时把输入送到专家所在的卡。回传时把算出的结果送回来源卡。
// 每张卡先把本卡输入按专家排好，再把它们送到负责这些专家的卡。
// 大批量时，发送卡先送一小段让第一层开算，接收卡随后按需取回其余行。
// 计算完成后，结果按原路发回。来源卡按选中专家的顺序加权求和，得到每条输入的输出。
// 根据本地专家数和权重分组大小，确定一次处理多少条路由以内适合使用短批流程。
__aicore__ constexpr inline int StandaloneSlots(int local)
{
    return MegaMoeUrma::Int4StandaloneRows(local, groupK) * 8;
}

// 每条输入会选中八个专家。发送卡只把目标卡负责的那些专家的累计行数发给它。
// 前三个专家的输入优先交付。第一层计算这些行时，接收卡可以同时读取后面专家的数据。
constexpr int launchExperts = 3;
// 即使前三个专家的命中比例偏高，数据很少时也不值得拆成更小的包。
constexpr int minHeadRows = 32;
constexpr int pushedExperts = firstReadExpert;
constexpr int skewPush = launchExperts;
constexpr int hotPush = 2;
constexpr int pullBit = 1 << 30;
constexpr int readGroups = 5;
// 第 0 组由发送卡补发。之后几组由接收卡主动读取，两种方式都用相同的通知告诉第一层可以开算。
constexpr int readCuts[readGroups + 1] = {launchExperts, pushedExperts, 11, 16, 21, 24};

// 按这条链路上第一个专家和前三个专家的实际行数，决定从哪个专家开始改由接收卡读取。
// 发送卡和接收卡要用同一个分界，否则有的行会重复传输或被漏掉。
__aicore__ constexpr inline int ReadBegin(int stripe, int e0, int slots)
{
    const int expected = slots / (16 * gmm::headDivisor);
    // 如果专家 0 自己就能撑起首批计算，后续专家的数据可以等第一层开算后再取。
    if (e0 > slots / gmm::headLoadDivisor && e0 > minHeadRows) return hotPush;
    const bool skewed = e0 * 6 < expected || e0 * 3 > expected * 2 || stripe > expected * 2;
    return skewed ? skewPush : pushedExperts;
}

struct Wire {
    int rank;
    int slots;
    int width;
    int local;
    int capacitySlots;
    // 本卡的输入可以直接使用，余下 15 张卡各送一份专家行数表和缩放系数，能放进原有的 16 段空间。
    int merged = 0;
    bool splitReads = false;
    // 跳过接收卡自身，定位指定源卡的专家前缀和量化比例在收件区中的字节偏移。
    __aicore__ inline int MetaOffset(int source, int receiver) const
    {
        const int stripe = source - (source > receiver);
        // 跳过 16 份整数输入，找到这张卡保存专家行数和缩放系数的起点。
        return Inbox() + 16 * slots * width + stripe * (fieldsPerRow * slots + 32) * sizeof(int32_t);
    }

    // 计算 16 张卡的专家总数，作为全局路由表的行跨度。
    __aicore__ inline int Experts() const
    {
        return 16 * local;
    }
    // 越过同步区和全局专家计数表，定位 Dispatch 收件区。
    __aicore__ inline int Inbox() const
    {
        // 先给每张卡的所有专家各留一个计数位置，紧接着存放输入。
        return 4096 + 16 * Experts() * 4;
    }
    // 回传区按最大批量固定起点。即使一张卡先开始下一批，也不会覆盖另一张卡还在求和的结果。
    __aicore__ inline int Return() const
    {
        // 按最大批量预留接收区，这样切换批量时也不会覆盖上一批没用完的回传结果。
        return Inbox() + 16 * capacitySlots * (width + 4 * fieldsPerRow);
    }
};

#ifdef __DAV_C310_VEC__
// 每个核负责与一张卡双向确认进度。前 2 KiB 存对方的轮次，后 2 KiB 存本卡的轮次。
// 再次运行同一张图时轮次继续递增，防止把旧的完成消息当成当前批的数据。
__aicore__ inline void PeerHandshake(__gm__ uint8_t* base, int rank, int peer, AscendC::LocalTensor<uint64_t> signal)
{
    constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
    static_assert(2 * 16 * stride <= 4096);
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * stride);
    // 从显存读出上一次的轮次再加一，防止重复使用旧的完成标记。
    const uint64_t sequence = AscendC::ReadGmBypassDCache(epoch) + 1;
    // 把新轮次记在本卡，后面用这个数核对对方的通知。
    AscendC::WriteGmBypassDCache(epoch, sequence);
    // 把本卡完成的轮次写给对方，让对方可以继续处理这一批。
    MegaMoeUrma::PublishDone(base, rank * stride, peer, sequence, signal, 0);
    // 等对方的轮次追上本卡，防止把上一批的完成消息当成新消息。
    MegaMoeUrma::WaitStartAtLeast(base + peer * stride, sequence);
}

// 各卡确认上一轮已经发完结果后，就能重新用这块空间存输入。还在求和的卡只读取另一块存结果的空间。
// 短包用开头 32 字节交换轮次，大批量时用六个通知位置分别表示各段进度。
constexpr int signalStride = MegaMoeUrma::kSignalSlotBytes;
constexpr int rowsReady = 48;
constexpr uint32_t rowsProgressBits = 16;
constexpr uint64_t rowsProgressMask = (1ULL << rowsProgressBits) - 1;
static_assert(rowsReady >= MegaMoeUrma::kSignalCopyBytes);
constexpr int headSignal = 64;
constexpr int tailSignal = 72;
constexpr int returnSignal = 80;
constexpr int prefixReady = 112;
constexpr int expertZeroReady = 120;
static_assert(expertZeroReady + sizeof(uint64_t) <= signalStride);
constexpr int notifyEnd = 19;
constexpr int prefixSlots = 3;
static_assert(prefixReady + sizeof(uint64_t) <= signalStride);
constexpr int middleSignal = 88;
constexpr int prefixSignal = 96;
constexpr int secondSignal = 104;
static_assert(headSignal >= MegaMoeUrma::kSignalCopyBytes && secondSignal + sizeof(uint64_t) <= signalStride);

// 定位本卡为该对端保存的轮次计数，供发通知和验收对端数据时共用。
__aicore__ inline __gm__ uint64_t* LocalEpoch(__gm__ uint8_t* base, int peer)
{
    return reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * signalStride + headSignal);
}

// 在发送数据的同一条队列上，等前面提交的内容写完再发布轮次。最后一次确认发送完成前必须保留原数据。
__aicore__ inline void PublishEpoch(__gm__ uint8_t* base, int rank, int peer, int offset)
{
    // 把轮次排在同一队列的数据之后发出，对方看到它时才可以读前面的数据。
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
        base + rank * signalStride + offset, reinterpret_cast<__gm__ uint8_t*>(LocalEpoch(base, peer)), nullptr,
        sizeof(uint64_t), peer, MegaMoeUrma::kCommunicationQp, 0U);
}

// 让对方收到就绪通知时也能读到这段数据。空区间也要发通知，否则对方会一直等。
template <const aclshmemx_udma_op_config_t& config>
__aicore__ inline void PutWithEpoch(__gm__ uint8_t* base, Wire w, int peer, int signal, uint64_t sequence, int dst,
                                    __gm__ uint8_t* src, int bytes)
{
    if (bytes == 0) {
        // 这张卡没有要发的行，也要发出完成消息，否则对方会一直等。
        PublishEpoch(base, w.rank, peer, signal);
        return;
    }
    auto* flag = reinterpret_cast<__gm__ uint64_t*>(base + w.rank * signalStride + signal);
    // 把数据和本轮的就绪通知一起提交，对方据此判断这段数据何时可以读。
    aclshmemx_udma_qp_put_signal_nbi<uint8_t, PIPE_S, config>(base + dst, src, bytes, flag, sequence, peer,
                                                              MegaMoeUrma::kCommunicationQp, nullptr, 0U);
}

// 每卡有 24 个专家、整批至少有 480 个专家选择时，接收卡可以主动从其他卡读取后续输入。
// 输入很少或两边在同一张卡上时，直接用原来的搬运方式，省去排队发起读取的时间。
__aicore__ inline bool DirectPull(int rank, int peer, int slots, int local)
{
    return local == 24 && slots >= 15 * 32 && rank != peer;
}

// 只等对方实际发来的那部分。剩下的行由本卡自己去读，对方不会为它们发通知。
__aicore__ inline int RequiredSignal(Wire w, int peer, int signal)
{
    // 先判断剩余行由谁搬。只有接收卡主动读数据时，才需要调整等待的通知。
    if (!w.merged || !DirectPull(w.rank, peer, w.slots, w.local)) return signal;
    return signal == headSignal ? headSignal : middleSignal;
}

// 检查是否有一个专家占了首批的大部分。行数很多时把第一个专家拆开，先发一小段让对方开算。
__aicore__ inline bool TrimFirstPacket(int stripe, int e0, int e1, int e2, int slots)
{
    const int limit = slots / gmm::headLoadDivisor;
    return stripe > minHeadRows && stripe > limit &&
           (e0 > firstRowsPerSource || e0 > limit || e1 > limit || e2 > limit);
}

// 逐项检查所需数据是否已到达。缺一项就先试别的卡，全部到齐后还需通知搬运单元。
__aicore__ inline bool SourceReady(__gm__ uint8_t* base, int peer, int signal)
{
    // 从本卡取出这次交换应该看到的轮次，旧轮次的消息不能作为就绪依据。
    const auto epoch = ReadGmBypassDCache(LocalEpoch(base, peer));
    auto* incoming = base + peer * signalStride;
    const bool priorHead = signal == middleSignal || signal == secondSignal;
    // 依次检查目标段及它依赖的前几段是否都已到齐，缺一段就先处理别的卡。
    return ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(incoming + signal)) >= epoch &&
           (!priorHead || ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(incoming + headSignal)) >= epoch) &&
           (signal != secondSignal ||
            ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(incoming + middleSignal)) >= epoch);
}

// 等到真正要读某张卡的数据时再等它。首批通知还包含行比例，中间两段可能乱序到达。
// 如果需要从头开始的一段连续输入，也必须确认中间各段都到了。最终通知覆盖全部数据。
__aicore__ inline void WaitSource(__gm__ uint8_t* base, int peer, int offset)
{
    // 从本卡取出这次交换应该看到的轮次，旧轮次的消息不能作为就绪依据。
    const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, peer));
    auto* incoming = base + peer * signalStride;
    if (offset == middleSignal || offset == secondSignal) {
        // 首批通知还代表缩放系数已到齐，后续行也要用到这些数。
        MegaMoeUrma::WaitStartAtLeast(incoming + headSignal, sequence);
    }
    // 第二段可能先到，读取从头开始的连续区间前还要确认中间没有缺口。
    if (offset == secondSignal) MegaMoeUrma::WaitStartAtLeast(incoming + middleSignal, sequence);
    // 只等本次要读的那段行，给后续数据传输留出和计算重叠的时间。
    MegaMoeUrma::WaitStartAtLeast(incoming + offset, sequence);
    // 把已经核对过的就绪状态传给读取单元，防止它提前取数据。
    SetFlag<HardEvent::S_MTE2>(0);
    // 确认收到通知后，才允许搬运单元读取对应的输入行。
    WaitFlag<HardEvent::S_MTE2>(0);
}

// 在计算第二层时确认先前的分发已结束。整理输入只需等接收完成，发出的数据可以稍后再确认。
__aicore__ inline void DrainDispatch(Wire w, int owner LIQUID_TRACE_PARAM)
{
#ifdef DEEPEP_LIQUID_TRACE
    auto* record = trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + owner) * TraceSpan::words;
    // 记录开始和结束确认发送队列的时刻，用来量出尾部等待时间。
    asc_store_dev(record + 17, asc_get_system_cycle());
#endif
    // 等本核向这张卡提交的发送请求全部完成，之后原来的存储空间才能改写。
    MegaMoeUrma::Quiet(MegaMoeUrma::PeerForOwner(w.rank, owner));
#ifdef DEEPEP_LIQUID_TRACE
    // 记录开始和结束确认发送队列的时刻，用来量出尾部等待时间。
    asc_store_dev(record + 18, asc_get_system_cycle());
#endif
}
#endif
}  // namespace liquid256
