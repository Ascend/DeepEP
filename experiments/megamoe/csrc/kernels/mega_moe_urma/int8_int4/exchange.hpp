#pragma once

#include <kernel_operator.h>
#include <simt_api/device_functions.h>
#include "liquid_trace.hpp"
#if defined(__NPU_DEVICE__)
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#else
#include <dlfcn.h>
#include "host/init/shmem_host_init.h"
#endif

// 一行输入代表模型正在处理的一个词元。模型为每行选出几个负责计算的小网络，称为专家。
// 每个专家在一张卡上。下文的本卡指运行这段代码的卡，来源卡指最初拿到这行输入的卡。
// 分发时把输入送到专家所在的卡。回传时把算出的结果送回来源卡。
// 每张卡先把本卡输入按专家排好，再把它们送到负责这些专家的卡。
// 大批量时，发送卡先送一小段让第一层开算，接收卡随后按需取回其余行。
// 计算完成后，结果按原路发回。来源卡按选中专家的顺序加权求和，得到每条输入的输出。
namespace liquid256 {
constexpr int shortSlots = 16 * 8;

// 根据本地专家数和权重分组大小，确定一次处理多少条路由以内适合使用短批流程。
__host__ __aicore__ constexpr inline int StandaloneSlots(int local)
{
    if (local != 24) return 80 * 8;
    return (groupK == 64 ? 16 : 24) * 8;
}

// 向 Python 调度器返回设备侧使用的槽位阈值，避免两端分别判断批量大小。
extern "C" int liquid_standalone_slots(int local)
{
    // 让主机按设备上相同的规则判断这批输入能否走短批流程。
    return StandaloneSlots(local);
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

#ifdef DEEPEP_LIQUID_STATIC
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
#endif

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
        return Inbox() + 16 * slots * width + stripe * (slots + 32) * sizeof(int32_t);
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
        return Inbox() + 16 * capacitySlots * (width + 4);
    }
};

// 让各卡在复用对称窗口前交换就绪状态。
extern "C" __global__ __aicore__ void LiquidBarrier(__gm__ uint8_t* base, int rank)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
    AscendC::InitSocState();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    // 留出 32 字节，专门存放卡间会合时交换的消息。
    pipe.InitBuffer(storage, 32);
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + 2048);
    // 从显存读出上一次的轮次再加一，防止重复使用旧的完成标记。
    const auto sequence = AscendC::ReadGmByPassDCache(epoch) + 1ULL;
    // 把新轮次记在本卡，后面用这个数核对对方的通知。
    AscendC::WriteGmByPassDCache(epoch, static_cast<uint64_t>(sequence));
    // 等 16 张卡都进入这一轮，再允许它们复用同一片收发空间。
    MegaMoeUrma::RankBarrier(base, 0, rank, sequence, storage.Get<uint64_t>(), 0);
#endif
}

#if defined(DEEPEP_LIQUID_STATIC) && defined(__DAV_C310_VEC__)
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

// 专家行数一旦统计完就能先发给接收卡，此时其他核还可以继续打包实际输入。
__aicore__ inline uint64_t PostPrefix(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ uint8_t* scales, Wire w,
                                      int peer, int first, int rows)
{
    // 找到专门为这张卡保存的计数位置，让各卡的进度互不干扰。
    auto* epoch = LocalEpoch(base, peer);
    // 从显存读出上一次的轮次再加一，防止重复使用旧的完成标记。
    const uint64_t sequence = ReadGmBypassDCache(epoch) + 1;
    // 把新轮次记在本卡，后面用这个数核对对方的通知。
    WriteGmBypassDCache(epoch, sequence);
    // 先让各核写出的专家行边界生效，再把这些边界发给对方。
    asc_sync_data_barrier(DSB_DDR);
    if (w.merged) {
        // 把对方负责的专家边界和行缩放系数一起发过去，让对方先排好接收位置。
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, prefixSignal, sequence, w.MetaOffset(w.rank, peer),
                                                  scales + (first + peer * 32) * 4, (32 + rows) * 4);
    } else {
        const int begin = peer * w.local;
        const int start = begin ? (begin - 1) / 8 * 8 : 0;
        // 先发出对方负责的专家边界和前一个边界，对方可以用相邻两项相减得到每个专家的行数。
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(
            base, w, peer, prefixSignal, sequence, 4096 + (w.rank * w.Experts() + start) * 4,
            reinterpret_cast<__gm__ uint8_t*>(ends + start), (begin + w.local - start) * 4);
    }
    return sequence;
}

// 每张卡要收到的输入和比例分几次传。首批一到就先通知对方，后面的行可以继续传。
// 两边按相同规则计算分界，这样接收卡知道从哪一行开始自己读。
__aicore__ inline void PostDispatch(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ uint8_t* codes,
                                    __gm__ uint8_t* scales, Wire w, int peer, bool packing LIQUID_TRACE_PARAM)
{
    // 按目标卡记录本次分发的起止时间，方便比较各条链路。
    LIQUID_TRACE_SCOPE(TraceStage::Dispatch, peer - (peer > w.rank));
#ifdef DEEPEP_LIQUID_TRACE
    // 记录哪个核在发数据，便于在图中定位最慢的发送核。
    asc_store_dev(timer.record + 31, static_cast<int64_t>(get_block_idx() + 1));
    // 记录本次是否边打包边发送，便于区分两种运行方式。
    asc_store_dev(timer.record + 32, static_cast<int64_t>(w.merged));
#endif
    // 记下开始整理本次收发数据的时刻。
    LIQUID_TRACE_MARK(2);
    const int begin = peer * w.local;
    // 用前一个专家的结束行，算出这张卡的数据从哪里开始。
    const int first = begin ? ReadGmBypassDCache(ends + begin - 1) : 0;
    // 用最后一个专家的结束行减去起点，得到本次要发送的行数。
    const int rows = ReadGmBypassDCache(ends + begin + w.local - 1) - first;
    // 分别标记提交专家行边界之前和之后的时刻。
    LIQUID_TRACE_MARK(9);
    // 先告诉对方每个专家有多少行，让它在输入还在打包时就能安排位置。
    const uint64_t sequence = PostPrefix(base, ends, scales, w, peer, first, rows);
    // 分别标记提交专家行边界之前和之后的时刻。
    LIQUID_TRACE_MARK(10);
    // 确定是本卡继续发后续输入，还是让对方按计算进度自行读取。
    const bool pull = w.merged && DirectPull(w.rank, peer, w.slots, w.local);
    static_assert(launchExperts == 24 / gmm::headDivisor);
    const int prefixExperts = pull ? launchExperts : w.local / gmm::headDivisor;
    // 取前几个专家合计的行数，判断首批输入会不会太多。
    const int stripe = ReadGmBypassDCache(ends + begin + prefixExperts - 1) - first;
    int head = stripe;
    // 算出第一个专家收到多少行，判断它是否占了首包的大部分。
    const int e0 = ReadGmBypassDCache(ends + begin) - first;
    // 再单独算第二个专家的行数，判断是否需要提前缩短首包。
    const int e1 = pull ? ReadGmBypassDCache(ends + begin + 1) - first - e0 : 0;
    // 检查首批输入是否过多，决定要不要先发专家 0 的一部分让第一层起跑。
    const bool hot =
        pull ? TrimFirstPacket(stripe, e0, e1, stripe - e0 - e1, w.slots) : stripe > w.slots / gmm::headLoadDivisor;
    if (hot) head = e0 < firstRowsPerSource ? e0 : firstRowsPerSource;
    // 在接收卡上找到专门留给本卡的区域，避免不同来源互相覆盖。
    const int target = w.Inbox() + w.rank * w.slots * w.width;
    // 等负责打包的核写完输入，再让通信设备从这些地址取数据。
    if (packing) asc_sync_inter_wait(PIPE_S, 1);
    if (!w.merged) {
        // 把每行对应的缩放系数发到对方，方便它把整数结果换回实际数值。
        MegaMoeUrma::Put(base, w.Inbox() + (16 * w.width + 4 * w.rank) * w.slots, scales + first * 4, rows * 4, peer);
    }
    // 标记开始发送首批激活的时刻。
    LIQUID_TRACE_MARK(11);
    // 先发最早要算的几行，让对方拿到这些行就能开始第一层计算。
    MegaMoeUrma::Put(base, target, codes + first * w.width, head * w.width, peer);
    // 记录首批输入提交完毕的时刻，后面还需通知对方。
    LIQUID_TRACE_MARK(12);
    // 告诉对方，首批输入和这些行的缩放系数都可以读了。
    PublishEpoch(base, w.rank, peer, headSignal);
    // 标记首批就绪通知发出的时刻。
    LIQUID_TRACE_MARK(13);
    if (pull && hot) {
        if (e0 > head) {
            // 单独发送专家 0 剩余的行，让对方可以先处理这个专家。
            PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, expertZeroReady, sequence, target + head * w.width,
                                                      codes + (first + head) * w.width, (e0 - head) * w.width);
        }
        // 根据实际行数确定从哪个专家开始改由接收卡主动读取。
        const int readBegin = ReadBegin(stripe, e0, w.slots);
        // 找到发送和主动读取的分界，两张卡以同一行作为交接位置。
        const int stop = ReadGmBypassDCache(ends + begin + readBegin - 1) - first;
        if (e0 > head || e0 > w.slots / gmm::headLoadDivisor) {
            // 把后续专家排在专家 0 的剩余数据之后发送，保证对方按顺序收到通知。
            PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, middleSignal, sequence, target + e0 * w.width,
                                                      codes + (first + e0) * w.width, (stop - e0) * w.width);
        } else {
            // 专家 0 已经发完，直接发送余下的首批专家并单独通知对方。
            PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(base, w, peer, middleSignal, sequence, target + e0 * w.width,
                                                      codes + (first + e0) * w.width, (stop - e0) * w.width);
        }
    } else if (!pull) {
        // 找出中间这段发送到哪个专家为止，随后用它的结束行确定发送量。
        const int middleEnd = gmm::MiddleExperts(w.local);
        // 找出中间这一段的最后一行，便于连在首段后面传输。
        const int middle = ReadGmBypassDCache(ends + begin + middleEnd - 1) - first;
        // 发送首批之后的下一段输入，对方拿到通知就能单独使用这段行。
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(base, w, peer, middleSignal, sequence, target + head * w.width,
                                                  codes + (first + head) * w.width, (middle - head) * w.width);
        // 记录这一段输入发出的时间，便于判断下一批计算还要等多久。
        LIQUID_TRACE_MARK(20);
        // 读取下一组最后一个专家的结束位置，减去起点得到累计可发送的行数。
        const int second = ReadGmBypassDCache(ends + begin + gmm::SecondExperts(w.local) - 1) - first;
        // 单独发送第二段输入，方便接收卡在最后几行到达前继续计算。
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(base, w, peer, secondSignal, sequence, target + middle * w.width,
                                                  codes + (first + middle) * w.width, (second - middle) * w.width);
        // 记录这一段输入发出的时间，便于判断下一批计算还要等多久。
        LIQUID_TRACE_MARK(30);
        // 把末段排在前面的数据之后发出，对方收到这个通知就能使用全部行。
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, tailSignal, sequence, target + second * w.width,
                                                  codes + (first + second) * w.width, (rows - second) * w.width);
    }
    // 记录这一段输入发出的时间，便于判断下一批计算还要等多久。
    LIQUID_TRACE_MARK(14);
#ifdef DEEPEP_LIQUID_TRACE
    if (pull) {
        // 清掉上一轮的额外时间记录，防止未执行的步骤出现在本轮图中。
        asc_store_dev(timer.record + 20, static_cast<int64_t>(0));
        // 清掉第二段的时间标记，避免沿用上次记录。
        asc_store_dev(timer.record + 30, static_cast<int64_t>(0));
    }
    // 记录由接收卡开始主动读取的首个专家，方便核对两端分工。
    asc_store_dev(timer.record + 33, static_cast<int64_t>(pull ? ReadBegin(stripe, e0, w.slots) : 0));
#endif
    // 分别记录等待对方行数表前后的时刻。
    LIQUID_TRACE_MARK(3);
    // 融合路径在准备首批权重时等待这些行数，单独建表的路径则要在这里等。
    // 单独建表时先等对方的专家行数到齐，融合路径会在后面的计算任务里等。
    if (!packing) MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + prefixSignal, sequence);
    // 分别记录等待对方行数表前后的时刻。
    LIQUID_TRACE_MARK(4);
#ifdef DEEPEP_LIQUID_TRACE
    // 在图中标记本次按来源卡分别搬运输入。
    asc_store_dev(timer.record + 29, static_cast<int64_t>(1));  // 按源卡执行 Gather
    // 记录这一轮最先发出了多少行。
    asc_store_dev(timer.record + 15, static_cast<int64_t>(head));
    // 记录还有多少行需要稍后再发或由对方主动读取。
    asc_store_dev(timer.record + 16, static_cast<int64_t>(rows - head));
#endif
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

// 在片上为小包的不同字段分开留空间，避免写一个字段时覆盖旁边的比例。
constexpr int shortPacketRows = 8;
constexpr int prefixBytes = (40 + 8) * sizeof(int32_t);
constexpr int packetBytes = prefixBytes + shortPacketRows * (4096 + sizeof(float));

// 将单个报文字段从源地址复制到目标地址，供小包传输逐字段组装。
__aicore__ inline void CopyPacketField(__gm__ uint8_t* remote, __gm__ uint8_t* source,
                                       AscendC::LocalTensor<uint8_t> scratch, uint32_t bytes, int event)
{
    GlobalTensor<uint8_t> input, output;
    // 指定要复制的字段从本卡的哪个位置开始读。
    input.SetGlobalBuffer(source);
    // 指定同一个字段在目标卡写入哪个位置。
    output.SetGlobalBuffer(remote);
    // 这段报文只传一次，避免它挤掉后续还要用的缓存内容。
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const DataCopyExtParams copy{1U, bytes, 0U, 0U, 0U};
    // 把字段按实际字节数读到片上，避免顺带读入邻近字段。
    DataCopyPad(scratch, input, copy, {false, 0U, 0U, 0U});
    // 在输入搬完的位置加上标记，让写出单元知道从何时起可以复制。
    SetFlag<HardEvent::MTE2_MTE3>(event);
    // 等本段读完再写出，防止同一块空间同时被读写。
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    // 只写本字段的有效字节，保留相邻卡已经写好的内容。
    DataCopyPad(output, scratch, copy);
}
#endif

// 按对端发送已打包的量化行及比例，根据分发或回传方向选择接收区和通知方式。
extern "C" __global__ __aicore__ void LiquidSend(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ uint8_t* codes,
                                                 __gm__ uint8_t* scales, Wire w, int returning LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
    AscendC::InitSocState();
    // 从 16 张卡中跳过本卡，为负责通信的核分配一张远端卡。
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, get_block_idx());
#ifdef DEEPEP_LIQUID_STATIC
    // 根据这批的路由数量选择一次发送还是先发一部分。
    if (!returning && w.slots > StandaloneSlots(w.local)) {
        // 先发布专家行数和第一层最早能用的输入，其余数据分段交付。
        PostDispatch(base, ends, codes, scales, w, peer, false LIQUID_TRACE_ARG);
        return;
    }
#endif
    // 根据发送方向把耗时记在输入分发或结果回传这一段。
    LIQUID_TRACE_SCOPE(returning ? TraceStage::Return : TraceStage::Dispatch, get_block_idx());
#ifdef DEEPEP_LIQUID_STATIC
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    // 给完成通知和待发数据各留一段空间，组包时就不会互相覆盖。
    pipe.InitBuffer(storage, MegaMoeUrma::kSignalCopyBytes + packetBytes);
    // 从片上临时区取一小块空间，专门用来交换本轮的完成消息。
    auto signal = storage.Get<uint64_t>();
    // 本轮回传前，双方都已用完输入区。下一轮要先交换新输入，才可以覆盖这次的回传结果。
    // 记下开始整理本次收发数据的时刻。
    LIQUID_TRACE_MARK(2);
#endif
    if (returning) {
        // 根据每卡的专家总数，定位这张来源卡发来的整行计数表。
        ends = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
    }
    const int dest = returning ? w.rank : peer;
    const int begin = dest * w.local;
    // 用前一个专家的结束行，算出这张卡的数据从哪里开始。
    const int first = begin ? AscendC::ReadGmByPassDCache(ends + begin - 1) : 0;
    // 用最后一个专家的结束行减去起点，得到本次要发送的行数。
    const int count = AscendC::ReadGmByPassDCache(ends + begin + w.local - 1) - first;
    // 分发时送到输入区，回传时写到结果区，防止两批数据互相覆盖。
    const int offset = returning ? w.Return() : w.Inbox();
    const int capacity = returning ? w.slots : 16 * w.slots;
    const int src = returning ? peer * w.slots : first;
    const int dst = returning ? first : w.rank * w.slots;
#ifdef DEEPEP_LIQUID_STATIC
    if (count <= shortPacketRows) {
#ifdef DEEPEP_LIQUID_TRACE
        // 记录本次走小包直传，方便从图中看出实际使用的传输方式。
        asc_store_dev(timer.record + 19, static_cast<int64_t>(1));
#endif
        // 找到对方卡上与本卡收发区相对应的地址，接下来直接往那里写。
        auto* remote = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
        // 把临时报文放在通知区之后，复制数据时保留原有通知。
        auto packet = storage.Get<uint8_t>()[MegaMoeUrma::kSignalCopyBytes];
        if (!returning) {
            const int start = begin ? (begin - 1) / 8 * 8 : 0;
            // 先复制专家行边界，接收卡用相邻两个边界相减得到每个专家的行数。
            CopyPacketField(remote + 4096 + (w.rank * w.Experts() + start) * 4,
                            reinterpret_cast<__gm__ uint8_t*>(ends + start), packet, (begin + w.local - start) * 4, 0);
        }
        if (count) {
            // 把发往这张卡的整数激活写入它预留的输入位置。
            CopyPacketField(remote + offset + dst * w.width, codes + src * w.width, packet[prefixBytes],
                            count * w.width, 1);
            // 按相同的行顺序写入缩放系数，让每个数都能对应回原来的输入。
            CopyPacketField(remote + offset + capacity * w.width + dst * 4, scales + src * 4,
                            packet[prefixBytes + shortPacketRows * 4096], count * 4, 2);
        }
        // 记录请求已经提交的时刻，接下来单独统计等待发送完成的时间。
        LIQUID_TRACE_MARK(3);
        // 将完成标记放在最后一次写入之后，方便发送前核对数据是否齐全。
        SetFlag<HardEvent::MTE3_S>(0);
        // 等这次写入完成后再通知对方，避免对方先看到通知却读到旧值。
        WaitFlag<HardEvent::MTE3_S>(0);
        // 记录发送完成的时刻，用它和提交时间相减得到等待时长。
        LIQUID_TRACE_MARK(4);
        // 双方互相确认当前轮次，小包数据写完后才能复用发送空间。
        PeerHandshake(base, w.rank, peer, signal);
        return;
    }
#endif
    if (!returning) {
#ifdef DEEPEP_LIQUID_STATIC
        // 只取目标卡负责的专家边界和前一个边界，起始地址向前对齐到 32 字节。
        const int start = begin ? (begin - 1) / 8 * 8 : 0;
        // 只发送对方负责的专家区间和它前面的边界，减少传输量。
        MegaMoeUrma::Put(base, 4096 + (w.rank * w.Experts() + start) * 4,
                         reinterpret_cast<__gm__ uint8_t*>(ends + start), (begin + w.local - start) * 4, peer);
#else
        // 发送完整的专家行边界表，供分步执行的接收端计算每段的起止位置。
        MegaMoeUrma::Put(base, 4096 + w.rank * w.Experts() * 4, reinterpret_cast<__gm__ uint8_t*>(ends),
                         w.Experts() * 4, peer);
#endif
    }
    for (int i = 0; i < count; i += 128) {
        const int n = count - i < 128 ? count - i : 128;
        // 把本段的整数数据写到目标卡上为这些行预留的位置。
        MegaMoeUrma::Put(base, offset + (dst + i) * w.width, codes + (src + i) * w.width, n * w.width, peer);
        // 把这一段的行缩放系数写到同一批行号对应的位置。
        MegaMoeUrma::Put(base, offset + capacity * w.width + (dst + i) * 4, scales + (src + i) * 4, n * 4, peer);
    }
    // 记录请求已经提交的时刻，接下来单独统计等待发送完成的时间。
    LIQUID_TRACE_MARK(3);
    // 等已发出的数据写完再交换完成消息，防止对方提前读取。
    if (!returning || count) MegaMoeUrma::Quiet(peer);
    // 记录发送完成的时刻，用它和提交时间相减得到等待时长。
    LIQUID_TRACE_MARK(4);
#ifdef DEEPEP_LIQUID_STATIC
    // 即使本轮两个方向都没有数据，也要让双方确认同一轮已经结束。
    PeerHandshake(base, w.rank, peer, signal);
#endif
#endif
}
}  // namespace liquid256

// 让各张卡互相确认上一轮都用完了这块空间，再用它传下一轮数据。
extern "C" void liquid_barrier(void* stream, uint8_t* base, int rank)
{
    // 在调用方指定的执行流上启动各卡会合任务，协调下一次空间复用。
    liquid256::LiquidBarrier<<<1, nullptr, stream>>>(base, rank);
}

// 在当前流提交独立通信内核，按方向传入分发或回传的量化数据。
extern "C" void liquid_send(void* stream, uint8_t* base, int32_t* ends, uint8_t* codes, uint8_t* scales, int rank,
                            int slots, int width, int local, int capacitySlots, int returning LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    // 启动 15 个发送任务，每个任务负责本卡以外的一张卡。
    liquid256::LiquidSend<<<15, nullptr, stream>>>(base, ends, codes, scales, w, returning LIQUID_TRACE_ARG);
}

namespace liquid256 {
#ifdef DEEPEP_LIQUID_STATIC
// 小批量时用一组线程共同扫描路由表，确定每行摆放的位置和每个专家的结束行。
template <typename Index, bool saveRows = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteSmall(__gm__ const Index* ids, __gm__ int32_t* inverse,
                                                                    __gm__ int32_t* ends, int experts, int slots,
                                                                    __ubuf__ int32_t* targets)
{
    // 数清本组内每个线程负责的编号，分头统计同一批路由。
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    constexpr int warps = threads / 32;
    // 按核和线程组分摊任务，每个输入位置或专家边界只算一次。
    for (int item = Simt::GetBlockIdx() * warps + tid / 32; item < slots + experts; item += blocks * warps) {
        const bool slot = item < slots;
        const Index id = slot ? ids[item] : item - slots;
        // 把被屏蔽的编号放在最后一个有效专家之后，以免占用正常输入的位置。
        const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
        const int limit = slot ? item : slots;
        int count = 0;
        for (int j = lane; j < slots; j += 32) {
            const Index other = ids[j];
            // 把被屏蔽的编号放在最后一个有效专家之后，以免占用正常输入的位置。
            const int dest = other >= 0 && other < experts ? static_cast<int>(other) : experts;
            count += dest < key || (dest == key && j < limit);
        }
        // 汇总各线程数出的排在前面的行数，得到当前行的位置或专家的结束位置。
        const int prefix = Simt::WarpReduceAddSync(count);
        if (lane == 0) {
            if (slot) {
                inverse[item] = prefix;
                if constexpr (saveRows) targets[tid / 32] = key < experts ? prefix : slots;
            } else {
                ends[key] = prefix;
            }
        }
    }
}

// 每个核处理一小段连续的路由。用一个整数的低 16 位存总数，高 16 位存前面几段的数量。
// 即使所有输入都被屏蔽，最多也只有 4096 个位置，两种计数都放得下。
constexpr int routeStripe = 80;
constexpr int maxSlots = 512 * 8;
static_assert(maxSlots < (pullBit >> routeBits));
constexpr int maxExperts = 640;
constexpr int stripeUnit = 1 << 16;
constexpr int countMask = stripeUnit - 1;
static_assert(blocks * routeStripe >= maxSlots && maxSlots % threads == 0);
static_assert(maxSlots < stripeUnit / 2);
static_assert(16 * maxSlots <= (1U << routeBits));

// 前 4 KiB 用来求累计行数。目标行号写完以前，原始编号和每组计数需要分开放。
constexpr int countsOffset = 4096;
constexpr int stripeIdsOffset = countsOffset + 2 * maxExperts * sizeof(uint16_t);
constexpr int routeIdsOffset = 8192;
constexpr int mapOffset = 3072;
static_assert((maxExperts + 1 + routeStripe + maxExperts / 32) * sizeof(int32_t) <= mapOffset);
static_assert(stripeIdsOffset + routeStripe * sizeof(uint32_t) <= routeIdsOffset);

#ifdef __DAV_C310_VEC__
// 每 128 个专家分成一组。先用高位选组再用低位计数，避免被屏蔽的编号误算进有效专家。
__simd_callee__ inline void CountBank(Reg::RegTensor<uint16_t>& counts, Reg::RegTensor<uint32_t>& bank,
                                      Reg::RegTensor<uint32_t>& keys, uint32_t index, Reg::MaskReg& words)
{
    using namespace AscendC::Reg;
    MaskReg selected;
    // 筛出属于当前这组专家的编号，避免不同组中相同的低位编号混在一起。
    Compares<uint32_t, CMPMODE::EQ>(selected, bank, index, words);
    // 统计每个专家编号出现了几次，每次出现就代表该专家多了一行输入。
    Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::FREQUENCY>(
        counts, reinterpret_cast<RegTensor<uint8_t>&>(keys), selected);
}

// 在当前分片起点前后分别统计每个专家的行数，最后一次读取只处理有效编号。
__simd_vf__ inline void MergedRouteCounts(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* counts, uint32_t first,
                                          uint32_t slots)
{
    using namespace AscendC::Reg;
    // 每组包含 128 个专家，确保这 128 个计数位置都会参与统计。
    auto bins = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> bank0, bank1, bank2;
    // 清零专家 0 到 127的行数，避免沿用上一次的计数。
    Duplicate(bank0, uint16_t(0), bins);
    // 清零专家 128 到 255的行数，避免沿用上一次的计数。
    Duplicate(bank1, uint16_t(0), bins);
    // 清零专家 256 到 383的行数，避免沿用上一次的计数。
    Duplicate(bank2, uint16_t(0), bins);
    RegTensor<uint32_t> low;
    // 保留编号低七位，用来找它在每组 128 个专家里的位置。
    Duplicate(low, 127U);
    for (uint32_t start = 0; start < first; start += 64) {
        uint32_t remaining = first - start;
        // 最后一轮可能不足一整组，只允许剩余的有效编号参加统计。
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        // 一次读入一组专家编号，后面按编号同时给多个专家计数。
        LoadAlign(values, ids + start);
        // 用编号高位判断它属于哪一组专家，屏蔽值也会被排除。
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        // 取出组内编号，以它作为该专家的计数位置。
        And(keys, values, low, words);
        // 分别统计专家 0 到 127在这些编号里各出现了几次。
        CountBank(bank0, bank, keys, 0, words);
        // 分别统计专家 128 到 255在这些编号里各出现了几次。
        CountBank(bank1, bank, keys, 1, words);
        // 分别统计专家 256 到 383在这些编号里各出现了几次。
        CountBank(bank2, bank, keys, 2, words);
    }
    // 保存专家 0 到 127在当前分片之前的命中数，决定本片从哪一行接着写。
    StoreAlign(counts + maxExperts, bank0, bins);
    // 保存专家 128 到 255在当前分片之前的命中数，决定本片从哪一行接着写。
    StoreAlign(counts + maxExperts + 128, bank1, bins);
    // 保存专家 256 到 383在当前分片之前的命中数，决定本片从哪一行接着写。
    StoreAlign(counts + maxExperts + 256, bank2, bins);
    for (uint32_t start = first; start < slots; start += 64) {
        uint32_t remaining = slots - start;
        // 最后一轮可能不足一整组，只允许剩余的有效编号参加统计。
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        // 一次读入一组专家编号，后面按编号同时给多个专家计数。
        LoadAlign(values, ids + start);
        // 用编号高位判断它属于哪一组专家，屏蔽值也会被排除。
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        // 取出组内编号，以它作为该专家的计数位置。
        And(keys, values, low, words);
        // 分别统计专家 0 到 127在这些编号里各出现了几次。
        CountBank(bank0, bank, keys, 0, words);
        // 分别统计专家 128 到 255在这些编号里各出现了几次。
        CountBank(bank1, bank, keys, 1, words);
        // 分别统计专家 256 到 383在这些编号里各出现了几次。
        CountBank(bank2, bank, keys, 2, words);
    }
    // 保存专家 0 到 127在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts, bank0, bins);
    // 保存专家 128 到 255在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 128, bank1, bins);
    // 保存专家 256 到 383在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 256, bank2, bins);
}

// 统计分片内每个专家的命中次数，为大批量路由的前缀扫描准备输入。
__simd_vf__ inline void RouteCounts(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* counts, uint32_t experts, uint32_t slots,
                                    uint32_t first)
{
    using namespace AscendC::Reg;
    // 每组包含 128 个专家，确保这 128 个计数位置都会参与统计。
    auto bins = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> bank0, bank1, bank2, bank3, bank4;
    // 清零专家 0 到 127的行数，避免沿用上一次的计数。
    Duplicate(bank0, uint16_t(0), bins);
    // 清零专家 128 到 255的行数，避免沿用上一次的计数。
    Duplicate(bank1, uint16_t(0), bins);
    // 清零专家 256 到 383的行数，避免沿用上一次的计数。
    Duplicate(bank2, uint16_t(0), bins);
    // 清零专家 384 到 511的行数，避免沿用上一次的计数。
    Duplicate(bank3, uint16_t(0), bins);
    // 清零专家 512 到 639的行数，避免沿用上一次的计数。
    Duplicate(bank4, uint16_t(0), bins);
    RegTensor<uint32_t> low;
    // 保留编号低七位，用来找它在每组 128 个专家里的位置。
    Duplicate(low, 127U);
    for (uint32_t start = 0; start < slots; start += 64) {
        uint32_t remaining = slots - start;
        // 最后一轮可能不足一整组，只允许剩余的有效编号参加统计。
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        // 一次读入一组专家编号，后面按编号同时给多个专家计数。
        LoadAlign(values, ids + start);
        // 用编号高位判断它属于哪一组专家，屏蔽值也会被排除。
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        // 取出组内编号，以它作为该专家的计数位置。
        And(keys, values, low, words);
        // 分别统计专家 0 到 127在这些编号里各出现了几次。
        CountBank(bank0, bank, keys, 0, words);
        // 分别统计专家 128 到 255在这些编号里各出现了几次。
        CountBank(bank1, bank, keys, 1, words);
        // 分别统计专家 256 到 383在这些编号里各出现了几次。
        CountBank(bank2, bank, keys, 2, words);
        if (experts == 640) {
            // 分别统计专家 384 到 511在这些编号里各出现了几次。
            CountBank(bank3, bank, keys, 3, words);
            // 分别统计专家 512 到 639在这些编号里各出现了几次。
            CountBank(bank4, bank, keys, 4, words);
        }
        // 在条带的第一个向量之前截取计数快照。
        if (start + 64 == first) {
            // 保存专家 0 到 127在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts, bank0, bins);
            // 保存专家 128 到 255在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts + 128, bank1, bins);
            // 保存专家 256 到 383在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts + 256, bank2, bins);
            // 保存专家 384 到 511在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts + 384, bank3, bins);
            // 保存专家 512 到 639在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts + 512, bank4, bins);
        }
    }
    // 保存专家 0 到 127在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts, bank0, bins);
    // 保存专家 128 到 255在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 128, bank1, bins);
    // 保存专家 256 到 383在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 256, bank2, bins);
    // 保存专家 384 到 511在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 384, bank3, bins);
    // 保存专家 512 到 639在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 512, bank4, bins);
}
#endif

// 把各组统计的行数依次加起来，算出每个专家的起止位置，再把每行的编号和比例放到对应位置。
__simt_vf__ __aicore__ LAUNCH_BOUND(384) inline void ScanMergedStripe(__gm__ int32_t* inverse, __gm__ int32_t* ends,
                                                                      __ubuf__ int32_t* starts,
                                                                      __ubuf__ uint16_t* counts, __gm__ int32_t* scales,
                                                                      __ubuf__ const int32_t* rowScales, int stripe,
                                                                      int slots)
{
    // 数清本组内每个线程负责的编号，分头统计同一批路由。
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    // 用核编号确定本核从哪个路由位置开始，避免多核重复处理。
    const int block = Simt::GetBlockIdx();
    const int first = block * stripe;
    // 临时行号、12 组小计和当前片的编号要放入前 8 KiB，避开各核保存目标位置的区域。
    static_assert((384 + 12 + 12 + routeStripe) * sizeof(int32_t) <= mapOffset);
    auto* bins = starts + 384;
    auto* valid = bins + 12;
    auto* keys = valid + 12;
    if (tid < stripe) {
        // 本片末尾超出真实输入的部分按无效位置处理。
        const int id = first + tid < slots ? reinterpret_cast<__ubuf__ const int32_t*>(stripeIdsOffset)[tid] : -1;
        keys[tid] = static_cast<unsigned>(id) < 384 ? id : 384;
    }
    const int n = counts[tid];
    const int prior = block ? counts[maxExperts + tid] : 0;
    // 统计当前这组专家在本片之前收到的有效行，后面要据此排除被屏蔽的位置。
    const int validCount = Simt::WarpReduceAddSync(prior);
    int prefix = n;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        // 向前取相邻线程的部分和，逐步算出排在本组之前的行数。
        const int prev = Simt::WarpShflUpSync(prefix, delta);
        if (lane >= delta) prefix += prev;
    }
    starts[tid] = prefix - n + prior;
    if (lane == 31) {
        bins[warp] = prefix;
        valid[warp] = validCount;
    }
    // 等各组写好自己的总数，再合并成覆盖全部专家的行边界。
    Simt::ThreadBarrier();
    int before = lane < 12 ? bins[lane] : 0;
    // 汇总各组在本片之前的有效行数，用它算出已有多少个位置被屏蔽。
    const int validBefore = Simt::WarpReduceAddSync(lane < 12 ? valid[lane] : 0);
#pragma unroll
    for (int delta = 1; delta < 12; delta *= 2) {
        // 向前取相邻线程的部分和，逐步算出排在本组之前的行数。
        const int prev = Simt::WarpShflUpSync(before, delta);
        if (lane >= delta) before += prev;
    }
    if (block == warp) {
        // 取前面几组专家的累计行数，转换成本组在整批中的起点。
        const int earlier = Simt::WarpShflSync(before, warp ? warp - 1 : 0);
        const int end = (warp ? earlier : 0) + prefix;
        ends[tid] = end;
        // 先扣除本片之前命中的行数，才能让不同线程组算出同一个报文起点。
        const int peer = tid / 24;
        const int base = peer * 24;
        const int chunk = base / 32;
        // 取前面几组专家的累计行数，转换成本组在整批中的起点。
        const int left = Simt::WarpShflSync(before, chunk ? chunk - 1 : 0);
        const int origin = (chunk ? left : 0) + starts[base] - (block ? counts[maxExperts + base] : 0);
        auto* header = scales + origin + 32 * peer;
        const int column = tid - base;
        if (column < 8) header[column] = column == 7 ? origin : 0;
        header[column + 8] = end;
    }
    if (tid >= stripe * 4) return;
    // 同一专家收到多行时按原输入顺序摆放，被屏蔽的位置统一排在最后。
    const int i = tid / 4;
    const int key = keys[i];
    const int sublane = tid % 4;
    int ordinal = 0;
#pragma unroll
    for (int j = 0; j < routeStripe; j += 4) {
        ordinal += (j + sublane < i) && (keys[j + sublane] == key);
    }
    // 汇合四个线程找到的相同编号，算出当前输入在同一专家中的次序。
    ordinal += Simt::WarpShflDownSync(ordinal, 2);
    // 再合并相邻线程的计数，得到当前行在同一专家中的排位。
    ordinal += Simt::WarpShflDownSync(ordinal, 1);
    const int bin = key / 32;
    // 取前面几组专家的累计行数，转换成本组在整批中的起点。
    const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
    const int start = (bin ? earlier : 0) + (key == 384 ? first - validBefore : starts[key]);
    if (!sublane && first + i < slots) {
        const int row = start + ordinal;
        inverse[first + i] = row;
        starts[mapOffset / sizeof(int32_t) + i] = key == 384 ? slots : row;
        if (key < 384) scales[row + 32 * (key / 24 + 1)] = rowScales[(i / 8) * 8];
    }
}

// 合并各组统计的行数，记下每条输入选中的每个专家在排序后对应哪一行。
template <typename Index, int stripe = routeStripe, bool saveRows = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteLarge(__gm__ const Index* ids, __gm__ int32_t* inverse,
                                                                    __gm__ int32_t* ends, __ubuf__ int32_t* histogram,
                                                                    int experts, int slots, __ubuf__ uint16_t* counts)
{
    // 数清本组内每个线程负责的编号，分头统计同一批路由。
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    // 用核编号确定本核从哪个路由位置开始，避免多核重复处理。
    const int first = Simt::GetBlockIdx() * stripe;
    auto* keys = histogram + maxExperts + 1;
    if (counts) {
        const int aligned = first / 64 * 64;
        int earlierValid = 0;
        for (int e = tid; e < experts; e += threads) {
            const int earlier = aligned && first < slots ? counts[maxExperts + e] : 0;
            histogram[e] = counts[e] + earlier * stripeUnit;
            earlierValid += earlier;
        }
        if (!tid) histogram[experts] = first < slots ? aligned * stripeUnit : 0;
        // 等其他线程把计数表准备好，再开始往表里累加。
        Simt::ThreadBarrier();
        // 合计本组线程找到的有效行数，扣除它们后就知道有多少空位要放到末尾。
        const int validInWarp = Simt::WarpReduceAddSync(earlierValid);
        // 从本片之前的位置数里扣掉有效行，剩下的就是被屏蔽的数量。
        if (!lane && validInWarp) Simt::AtomicAdd(histogram + experts, -validInWarp * stripeUnit);
        const int j = aligned + tid;
        if (j < slots && j < first + stripe) {
            const Index id = ids[j];
            // 把被屏蔽的编号放在最后一个有效专家之后，以免占用正常输入的位置。
            const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
            if (j < first)
                // 补上分片起点前未满一整组的命中，避免两片把结果写到同一行。
                Simt::AtomicAdd(histogram + key, stripeUnit);
            else
                keys[j - first] = key;
        }
    } else {
        for (int e = tid; e <= experts; e += threads) histogram[e] = 0;
        // 等其他线程把计数表准备好，再开始往表里累加。
        Simt::ThreadBarrier();
        // 先把用到的编号都读进来，再逐个更新共享计数，减少边读边等待的时间。
        Index batch[maxSlots / threads];
#pragma unroll
        for (int i = 0; i < maxSlots / threads; ++i) {
            const int j = tid + i * threads;
            if (j < slots) batch[i] = ids[j];
        }
#pragma unroll
        for (int i = 0; i < maxSlots / threads; ++i) {
            const int j = tid + i * threads;
            if (j >= slots) continue;
            const Index id = batch[i];
            // 把被屏蔽的编号放在最后一个有效专家之后，以免占用正常输入的位置。
            const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
            // 把同一专家的命中数安全地加在一起，同时统计排在本片之前的行。
            Simt::AtomicAdd(histogram + key, j < first ? stripeUnit + 1 : 1);
            if (j >= first && j < first + stripe) keys[j - first] = key;
        }
    }
    // 等所有线程都数完，再把每个专家的行数换算成结束位置。
    Simt::ThreadBarrier();
    // 对每组 32 个专家分别求累计行数，保留高 16 位记录的前面分片的数量。
    constexpr int warps = threads / 32;
    auto* bins = keys + stripe;
    const int binCount = experts / 32;
    for (int bin = warp; bin < binCount; bin += warps) {
        const int e = bin * 32 + lane;
        const int value = histogram[e];
        int prefix = value & countMask;
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            // 向前取相邻线程的部分和，逐步算出排在本组之前的行数。
            const int prev = Simt::WarpShflUpSync(prefix, delta);
            if (lane >= delta) prefix += prev;
        }
        histogram[e] = (value & ~countMask) | prefix;
        if (lane == 31) bins[bin] = prefix;
    }
    // 等各组写好自己的总数，再合并成覆盖全部专家的行边界。
    Simt::ThreadBarrier();
    int before = lane < binCount ? bins[lane] : 0;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        // 向前取相邻线程的部分和，逐步算出排在本组之前的行数。
        const int prev = Simt::WarpShflUpSync(before, delta);
        if (lane >= delta) before += prev;
    }
    // 分摊各组结束行的写入工作，每个专家只由一个线程写入。
    for (int bin = Simt::GetBlockIdx() * warps + warp; bin < binCount; bin += blocks * warps) {
        const int e = bin * 32 + lane;
        // 取前面几组专家的累计行数，转换成本组在整批中的起点。
        const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
        ends[e] = (bin ? earlier : 0) + (histogram[e] & countMask);
    }
    for (int i = warp; i < stripe && first + i < slots; i += warps) {
        const int key = keys[i];
        const int bin = key / 32;
        // 取前面几组专家的累计行数，转换成本组在整批中的起点。
        const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
        const int start = (bin ? earlier : 0) + (key % 32 ? histogram[key - 1] & countMask : 0);
        int count = 0;
        for (int j = lane; j < i; j += 32) count += keys[j] == key;
        // 把同一专家在本片中更早出现的次数加到起始行上，重复命中时仍按原顺序排列。
        const int row = start + Simt::WarpReduceAddSync(count) + histogram[key] / stripeUnit;
        if (lane == 0) {
            inverse[first + i] = row;
            if constexpr (saveRows) histogram[mapOffset / sizeof(int32_t) + i] = key < experts ? row : slots;
        }
    }
}

// 按路由规模选择计数和扫描路径，写出各专家结束位置及反向索引。
template <typename Index>
__global__ __aicore__ void LiquidRoute(__gm__ Index* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends, int experts,
                                       int slots LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 记录本核整理专家编号和计算目标行所用的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Route, get_block_idx());
    if (slots <= shortSlots) {
        __ubuf__ int32_t* unused = nullptr;
        // 输入较少，直接数出每个位置前面应该排几行，同时算出专家的结束行。
        Simt::VF_CALL<RouteSmall<Index>>(Simt::Dim3{threads}, ids, inverse, ends, experts, slots, unused);
    } else {
        auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
        __ubuf__ uint16_t* counts = nullptr;
        if constexpr (sizeof(Index) == 4) {
            if (slots >= 2048) {
                // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
                InitSocState();
                // 在片上留出整批专家编号的位置，统计时可以反复使用。
                LocalTensor<uint32_t> data(TPosition::VECCALC, routeIdsOffset, maxSlots);
                GlobalTensor<uint32_t> source;
                // 指定模型提供的专家编号从哪里读，后面用它确定每条输入的去向。
                source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
                // 一次取回本卡这批的全部专家编号，后面可在片上反复统计。
                DataCopy(data, source, slots);
                // 编号到齐就通知向量核开始统计，不必等后面的输入行。
                SetFlag<HardEvent::MTE2_V>(0);
                // 等专家编号全部读入，防止统计时混入上一批的编号。
                WaitFlag<HardEvent::MTE2_V>(0);
                counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
                // 先按专家数出总行数和本片之前的行数，减少后面逐个比较的工作。
                RouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, experts, slots,
                            get_block_idx() * routeStripe / 64 * 64);
                // 确保所有计数都已经写好，后续线程才可以用它们计算目标位置。
                PipeBarrier<PIPE_V>();
            }
        }
        // 合并各段的计数，得到每条路由的目标行和每个专家的结束行。
        Simt::VF_CALL<RouteLarge<Index>>(Simt::Dim3{threads}, ids, inverse, ends, histogram, experts, slots, counts);
    }
#endif
}

// 为当前批次提交路由建表内核，供后续按专家打包。
extern "C" void liquid_route(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends, int experts, int slots,
                             int bytes LIQUID_TRACE_HOST_PARAM)
{
    if (bytes == 8) {
        // 输入的专家编号占 8 字节，用相同宽度读取，避免把一个编号拆成两个。
        LiquidRoute<int64_t><<<blocks, nullptr, stream>>>(reinterpret_cast<int64_t*>(ids), inverse, ends, experts,
                                                          slots LIQUID_TRACE_ARG);
    } else {
        // 按每个编号 4 字节读取，为后续打包计算每行该写到哪里。
        LiquidRoute<int32_t><<<blocks, nullptr, stream>>>(ids, inverse, ends, experts, slots LIQUID_TRACE_ARG);
    }
}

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

// 沿用发送和回传共用的行号表，同时排列每条输入的整数值和比例。
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void PackDispatch(
    __gm__ const uint32_t* q, __gm__ const float* scale, __gm__ const int32_t* inverse, __gm__ const int32_t* ends,
    __gm__ uint32_t* packed, __gm__ float* packedScale, int experts, int slots, int words)
{
    // 确定本核负责哪条输入，再由各线程分摊它的列。
    const int block = Simt::GetBlockIdx();
    // 线程编号决定它在这一行里负责搬哪几列。
    const int tid = Simt::GetThreadIdx<0>();
    const int valid = ends[experts - 1];
    if (slots <= shortSlots) {
        for (int tile = block; tile < slots * 4; tile += blocks) {
            const int row = inverse[tile / 4];
            if (row >= valid) continue;
            const int col = tile % 4 * threads + tid;
            const int token = tile / 32;
            if (col < words) packed[row * words + col] = q[token * words + col];
            if (col == 0) packedScale[row] = scale[token];
        }
        return;
    }
    for (int slot = block; slot < slots; slot += blocks) {
        const int row = inverse[slot];
        if (row >= valid) continue;
        const int token = slot / 8;
        // 把原始输入的整行复制到该专家对应的位置，同一行命中多个专家时各写一份。
        CopyToken(q + token * words, packed + row * words, words);
        if (tid == 0) packedScale[row] = scale[token];
    }
}

// 将已量化输入整理成按对端和专家连续存放的发送区。
extern "C" __global__ __aicore__ void LiquidPackDispatch(__gm__ uint32_t* q, __gm__ float* scale,
                                                         __gm__ int32_t* inverse, __gm__ int32_t* ends,
                                                         __gm__ uint32_t* packed, __gm__ float* packedScale,
                                                         int experts, int slots, int width LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 记录这一核按专家打包输入的时间，方便与前面建表的时间分开看。
    LIQUID_TRACE_SCOPE(TraceStage::Pack, get_block_idx());
    // 让线程按建好的行号表搬运输入，缩放系数和这一行写到同一位置。
    Simt::VF_CALL<PackDispatch>(Simt::Dim3{threads}, q, scale, inverse, ends, packed, packedScale, experts, slots,
                                width / 4);
#endif
}

// 在当前流提交独立打包步骤，复用已生成的路由映射。
extern "C" void liquid_pack_dispatch(void* stream, uint32_t* q, float* scale, int32_t* inverse, int32_t* ends,
                                     uint32_t* packed, float* packedScale, int experts, int slots,
                                     int width LIQUID_TRACE_HOST_PARAM)
{
    // 在当前执行流上启动独立打包任务，复用上一步算好的路由表。
    LiquidPackDispatch<<<blocks, nullptr, stream>>>(q, scale, inverse, ends, packed, packedScale, experts, slots,
                                                    width LIQUID_TRACE_ARG);
}

namespace row_quant {
#ifdef __DAV_C310_VEC__
// 先按列调整一行浮点输入，再找出绝对值最大的数，用它确定这一行的压缩比例。
__simd_vf__ inline void SmoothRow(__ubuf__ bfloat16_t* x, __ubuf__ float* smooth, __ubuf__ float* values,
                                  __ubuf__ int8_t* codes, uint16_t vectors)
{
    // 同一组浮点通道都需要参加计算，先把它们全部选中。
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum;
    // 给峰值设一个很小的正下限，整行都是零时也能计算缩放比例。
    Duplicate(maximum, 1.0e-12f);
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<bfloat16_t> input;
        RegTensor<float> value, multiplier, magnitude;
        // 读取这一组通道的浮点输入，给随后提高计算精度留出位置。
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(input, x + i * 64);
        // 读取相同通道的调整系数，保证输入值与系数一一对应。
        LoadAlign(multiplier, smooth + i * 64);
        // 先提高计算精度，减少随后缩放时产生的舍入误差。
        Cast<float, bfloat16_t, fromBf16>(value, input, mask);
        // 调整各通道的幅度，防止少数特别大的值挤占整行的量化范围。
        Mul(value, value, multiplier, mask);
        // 保存调整后的值，等找出整行峰值再统一压缩。
        StoreAlign(values + i * 64, value, mask);
        // 只比较幅度，让负的大值也能参与最大值计算。
        Abs(magnitude, value, mask);
        // 保留每组通道中最大的幅度，后续用它确定整行比例。
        Max(maximum, maximum, magnitude, mask);
    }
    // 根据这一行的最大绝对值压缩成 8 位整数，把还原数值需要的比例放在行尾。
    Encode(values, codes, reinterpret_cast<__ubuf__ float*>(codes + vectors * 64), maximum, mask, vectors);
}
#endif

// 每个核一次处理若干条完整输入。先算出它们分别要交给哪些专家，再按行号直接写入。
// 整数输入沿用已有比例，浮点输入先调整幅度再量化。发送卡可以先把行号表发给对方。
template <typename Input>
__schedmode__(1) __global__ __aicore__
    void LiquidRoutePack(__gm__ int32_t* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ Input* x,
                         __gm__ float* smooth, __gm__ int8_t* packed, __gm__ float* packedScale, int experts, int slots,
                         int width, __gm__ uint8_t* base, int rank LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
    InitSocState();
    // 确定本核负责的输入范围和发送目标。
    const int block = get_block_idx();
    // 至少有 15 个核参与，足够给 15 张远端卡发送数据，也覆盖负责写表头的 12 个核。
    const bool shortRoute = slots <= blocks * 8;
    const int longStripe = slots <= blocks * 64 ? 64 : routeStripe;
    const int stripe = shortRoute ? 8 : (slots <= blocks * 32 ? 32 : longStripe);
    const int first = block * stripe;
    static_assert(mapOffset + routeStripe * sizeof(int32_t) <= countsOffset);
    static_assert(routeStripe % 8 == 0);
    constexpr int maxWidth = 4096;
    constexpr int inputBytes = maxWidth * sizeof(bfloat16_t);
    constexpr int outputBytes = maxWidth + 32;
    constexpr int inputOffset = routeIdsOffset + maxSlots * sizeof(uint32_t);
    constexpr int smoothOffset = inputOffset + 2 * inputBytes;
    constexpr int valueOffset = smoothOffset + maxWidth * sizeof(float);
    constexpr int outputOffset = valueOffset + maxWidth * sizeof(float);
    static_assert(outputOffset + 2 * outputBytes <= 248 * 1024);
    // 给每个路由位置留一个目标行号，后面按这些行号写入专家输入。
    LocalTensor<int32_t> targets(TPosition::VECCALC, mapOffset, routeStripe);
    // 在片上留出整批专家编号的位置，统计时可以反复使用。
    LocalTensor<uint32_t> data(TPosition::VECCALC, routeIdsOffset, maxSlots);
    // 为本批共用的通道调整系数预留片上空间。
    LocalTensor<float> factors(TPosition::VECCALC, smoothOffset, width);
    GlobalTensor<uint32_t> source;
    GlobalTensor<Input> input;
    GlobalTensor<float> multipliers, scales;
    GlobalTensor<int8_t> codes;
    // 指定模型提供的专家编号从哪里读，后面用它确定每条输入的去向。
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
    // 指向本卡输入，后面按原始行号取数据。
    input.SetGlobalBuffer(x);
    // 取输入所需的系数，浮点输入按通道调整，整数输入直接复用行比例。
    multipliers.SetGlobalBuffer(smooth);
    // 指定按专家重排后的整数激活写到哪里。
    codes.SetGlobalBuffer(packed);
    // 指定对应行的缩放系数写到哪里。
    scales.SetGlobalBuffer(packedScale);
    const int stop = first + stripe < slots ? first + stripe : slots;
    const int tokens = first < stop ? (stop - first) / 8 : 0;
    constexpr bool prequantized = sizeof(Input) == 1;
    // 计算行号的线程也负责保存比例，这些线程访问的临时数据要放在片上前 8 KiB。
    constexpr int scaleOffset = 3584;
    static_assert(mapOffset + routeStripe * sizeof(int32_t) <= scaleOffset);
    static_assert(scaleOffset + routeStripe * sizeof(int32_t) <= countsOffset);
    static_assert(scaleOffset + routeStripe * sizeof(float) <= 248 * 1024);
    if constexpr (prequantized) {
        // 这部分输入能一次放进核内，命中多个专家的行也只需从显存读取一次。
        if (tokens) {
            // 为本核负责的整数输入预留本地空间，一行命中多个专家也只读一次。
            LocalTensor<int8_t> rows(TPosition::VECCALC, inputOffset, tokens * width);
            // 给每行的比例留出对齐的位置，之后可按行号查找。
            LocalTensor<float> rowScales(TPosition::VECCALC, scaleOffset, routeStripe);
            // 只取本核负责的输入行的缩放系数，同一行发给多个专家时可以复用。
            DataCopyPad(rowScales, multipliers[first / 8], {static_cast<uint16_t>(tokens), 4U, 0U, 0U, 0U},
                        {false, 0U, 0U, 0.0f});
            if (base) {
                // 统计行数只需要专家编号，所以读到编号就可以开算，同时继续搬入实际输入。
                // 单独留一份本片编号，统计全批时也能直接定位本片的专家。
                LocalTensor<uint32_t> inputKeys(TPosition::VECCALC, stripeIdsOffset, routeStripe);
                // 先取本片的专家编号，方便稍后逐个查出这些输入行的目标位置。
                DataCopy(inputKeys, source[first], tokens * 8);
                // 再取整个批次的编号，统计每个专家总共需要多少行空间。
                DataCopy(data, source, slots);
                // 编号到齐就通知向量核开始统计，不必等后面的输入行。
                SetFlag<HardEvent::MTE2_V>(0);
            }
            // 读入本片的整数激活，搬运期间可以同时计算各专家的行数。
            DataCopy(rows, input[first / 8 * width], tokens * width);
            // 在输入搬完的位置加上标记，让写出单元知道从何时起可以复制。
            SetFlag<HardEvent::MTE2_MTE3>(0);
        }
    }
    {
        // 记录本核整理专家编号和计算目标行所用的时间。
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
#ifdef DEEPEP_LIQUID_TRACE
        // 记录本核实际分到的输入行数，方便查找空闲核。
        asc_store_dev(timer.record + 2, static_cast<int64_t>(tokens));
        // 记录每核最多处理几个路由位置，便于还原任务分工。
        asc_store_dev(timer.record + 3, static_cast<int64_t>(stripe));
#endif
        if (shortRoute) {
            // 每个核用八组线程计算一条输入的八个目标位置，其余核同时统计专家边界。
            static_assert(threads / 32 == 8);
            if constexpr (!prequantized) {
                if (tokens) {
                    // 选中本次读入浮点行的空间，它与正在写出的结果分开。
                    LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset, width);
                    // 取回所有输入行共用的通道系数，用来调整量化前各通道的数值范围。
                    DataCopy(factors, multipliers, width);
                    // 提前读入这条输入的浮点数据，让搬运和路由计算同时进行。
                    DataCopy(row, input[block * width], width);
                    // 浮点行读完就发出通知，计算时只等待对应的那一行。
                    SetFlag<HardEvent::MTE2_V>(1);
                }
            }
            // 八组线程算出这条输入对应的八个目标行，留在核内供打包时查找。
            Simt::VF_CALL<RouteSmall<int32_t, true>>(Simt::Dim3{threads}, ids, inverse, ends, experts, slots,
                                                     reinterpret_cast<__ubuf__ int32_t*>(targets.GetPhyAddr()));
            // 把目标行号算完的消息交给按行打包的代码。
            SetFlag<HardEvent::V_S>(0);
            // 等目标行号算好，写入时才能把每个输入送到正确的专家。
            WaitFlag<HardEvent::V_S>(0);
        } else if (tokens) {
            if (!base || !prequantized) {
                // 取回全批专家编号，用来确定当前分片在每个专家的起始位置。
                DataCopy(data, source, slots);
                // 编号到齐就通知向量核开始统计，不必等后面的输入行。
                SetFlag<HardEvent::MTE2_V>(0);
            }
            if constexpr (!prequantized) {
                // 一次取回全批共用的通道系数，后续多行都使用这一份。
                DataCopy(factors, multipliers, width);
                for (int i = 0; i < 2 && i < tokens; ++i) {
                    // 选中本次读入浮点行的空间，它与正在写出的结果分开。
                    LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset + i * inputBytes, width);
                    // 提前把头两行浮点输入分别读到两个缓冲区，后面可以交替处理。
                    DataCopy(row, input[(first / 8 + i) * width], width);
                    // 浮点行读完就发出通知，计算时只等待对应的那一行。
                    SetFlag<HardEvent::MTE2_V>(i + 1);
                }
            }
            // 等编号读完再做统计，此时激活数据仍可继续搬入。
            WaitFlag<HardEvent::MTE2_V>(0);
            auto* counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
            if (base) {
                // 对 384 个专家计数，同时保留本片之前的命中数，供发送时直接生成表头。
                MergedRouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, first, slots);
            } else {
                // 按当前模型的专家数统计各专家命中的行数，供后续扫描使用。
                RouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, experts, slots,
                            first / 64 * 64);
            }
            // 确保所有计数都已经写好，后续线程才可以用它们计算目标位置。
            PipeBarrier<PIPE_V>();
            auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
            if (base) {
                // 从专家计数算出目标行，同时填好发往各卡的行边界和缩放系数。
                Simt::VF_CALL<ScanMergedStripe>(Simt::Dim3{384}, inverse, ends, histogram, counts,
                                                reinterpret_cast<__gm__ int32_t*>(packedScale),
                                                reinterpret_cast<__ubuf__ const int32_t*>(scaleOffset), stripe, slots);
            } else if (stripe == 32) {
                // 本核负责 32 个路由位置，给每个位置算出按专家排列后的行号。
                Simt::VF_CALL<RouteLarge<int32_t, 32, true>>(Simt::Dim3{threads}, ids, inverse, ends, histogram,
                                                             experts, slots, counts);
            } else if (stripe == 64) {
                // 本核负责 64 个路由位置，用前面分片的计数确定这些行接在哪里。
                Simt::VF_CALL<RouteLarge<int32_t, 64, true>>(Simt::Dim3{threads}, ids, inverse, ends, histogram,
                                                             experts, slots, counts);
            } else {
                // 大批量时每核最多处理 80 个位置，末片只给实际存在的输入分配行号。
                Simt::VF_CALL<RouteLarge<int32_t, routeStripe, true>>(Simt::Dim3{threads}, ids, inverse, ends,
                                                                      histogram, experts, slots, counts);
            }
            // 把目标行号算完的消息交给按行打包的代码。
            SetFlag<HardEvent::V_S>(0);
            // 等本片的目标行号全部写好，再逐行读取这些位置。
            WaitFlag<HardEvent::V_S>(0);
        }
    }
    // 没分到输入行的核也可能负责发送或通知其他核，仍需完成相应的交接。
    if (!tokens && !base) {
        // 空分片也留下时间记录，图中可以区分空闲和漏记。
        LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
        return;
    }
    if constexpr (prequantized) {
        // 告诉负责发送的核，本核已经写好自己那部分专家行边界。
        if (base) asc_sync_inter_arrive(PIPE_V, 0);
        {
            // 记录这一核按专家打包输入的时间，方便与前面建表的时间分开看。
            LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
            // 重新找到前面已经取到核内的输入行。
            LocalTensor<int8_t> rows(TPosition::VECCALC, inputOffset, tokens * width);
            // 找到这些行对应的量化比例，避免从显存重新读取。
            LocalTensor<float> rowScales(TPosition::VECCALC, scaleOffset, routeStripe);
            // 等输入行读到片上，再把同一行复制给它命中的各个专家。
            if (tokens) WaitFlag<HardEvent::MTE2_MTE3>(0);
            for (int i = 0; i < tokens; ++i) {
#pragma unroll
                for (int slot = 0; slot < 8; ++slot) {
                    // 查出这条输入在当前专家对应的行号，被屏蔽的位置无需写入。
                    const int target = targets.GetValue(i * 8 + slot);
                    if (target >= slots) continue;
                    // 按路由查出的目标行写入整数激活，避免为每个专家重复读取原始输入。
                    DataCopy(codes[target * width], rows[i * width], width);
                    // 单独打包时，把这行的缩放系数写到和激活相同的行号。
                    if (!base) DataCopyPad(scales[target], rowScales[i * 8], {1U, 4U, 0U, 0U, 0U});
                }
            }
        }
        if (base) {
            // 报告本核负责的激活已写完，发送核可据此判断何时能取数据。
            asc_sync_inter_arrive(PIPE_MTE3, 1);
            // 先等各核的专家行数到齐，表头准备好就能先发。
            asc_sync_inter_wait(PIPE_S, 0);
            const int owner = (block + 1) % blocks;
            if (owner < 15) {
                const Wire wire{rank, slots, width, experts / 16, slots, 1};
                // 从 16 张卡中跳过本卡，为负责通信的核分配一张远端卡。
                const int peer = MegaMoeUrma::PeerForOwner(rank, owner);
                // 把表头和首批输入发到本核负责的卡，让接收卡提前安排第一层计算。
                PostDispatch(base, ends, reinterpret_cast<__gm__ uint8_t*>(packed),
                             reinterpret_cast<__gm__ uint8_t*>(packedScale), wire, peer, true LIQUID_TRACE_ARG);
            } else {
                // 本核虽然不发数据，也要等大家用完这次打包的临时区才能退出。
                asc_sync_inter_wait(PIPE_S, 1);
            }
        }
    } else {
        // 记录这一核按专家打包输入的时间，方便与前面建表的时间分开看。
        LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
        // 开始时两块输出空间都是空的，允许前两行直接写入。
        for (int bank = 0; bank < 2; ++bank) SetFlag<HardEvent::MTE3_V>(bank);
        for (int i = 0; i < tokens; ++i) {
            const int bank = i % 2;
            // 选中本次读入浮点行的空间，它与正在写出的结果分开。
            LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset + bank * inputBytes, width);
            // 在整数行末尾另留一小段空间，存放还原这行所需的比例。
            LocalTensor<int8_t> out(TPosition::VECCALC, outputOffset + bank * outputBytes, width + 32);
            // 等轮到的浮点输入行搬完，再使用它计算缩放系数。
            WaitFlag<HardEvent::MTE2_V>(bank + 1);
            // 等上一次量化结果写出，避免新结果覆盖正在发送的旧行。
            WaitFlag<HardEvent::MTE3_V>(bank);
            // 先按通道调整一行浮点激活，再用整行的峰值把它压成 8 位整数。
            SmoothRow(reinterpret_cast<__ubuf__ bfloat16_t*>(row.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ float*>(valueOffset),
                      reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()), width / 64);
            if (i + 2 < tokens) {
                // 本次计算已用完输入，允许下一次读取覆盖原来的位置。
                SetFlag<HardEvent::V_MTE2>(bank);
                // 确认当前浮点行已经用完，才能把下一行读到相同位置。
                WaitFlag<HardEvent::V_MTE2>(bank);
                // 当前行处理完就取后面第二行，另一块缓冲区正在处理相邻行。
                DataCopy(row, input[(first / 8 + i + 2) * width], width);
                // 浮点行读完就发出通知，计算时只等待对应的那一行。
                SetFlag<HardEvent::MTE2_V>(bank + 1);
            }
            // 通知写出单元，本行结果已经计算完毕。
            SetFlag<HardEvent::V_MTE3>(bank);
            // 等量化结果和行缩放系数都已生成再往外写。
            WaitFlag<HardEvent::V_MTE3>(bank);
            for (int slot = 0; slot < 8; ++slot) {
                // 查出这条输入在当前专家对应的行号，被屏蔽的位置无需写入。
                const int target = targets.GetValue(i * 8 + slot);
                if (target >= slots) continue;
                // 按路由表中的行号写入刚量化好的激活，多个专家共享同一份量化结果。
                DataCopy(codes[target * width], out, width);
                // 把还原这一行需要的比例写到对应的专家行。
                DataCopyPad(scales[target], out[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            }
            // 通知下一轮计算，上一行结果占用的空间已经释放。
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        // 两块缓冲区的最后一次写入都结束后，才能结束本次打包。
        for (int bank = 0; bank < 2; ++bank) WaitFlag<HardEvent::MTE3_V>(bank);
    }
#endif
}

// 浮点输入走这个入口，一次完成按通道调整、逐行量化、建表和打包。
extern "C" void liquid_route_pack(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends, bfloat16_t* x,
                                  float* smooth, int8_t* packed, float* packedScale, int experts, int slots,
                                  int width LIQUID_TRACE_HOST_PARAM)
{
    // 输入是浮点数，把按通道调整、逐行量化和按专家打包放在同一次任务中。
    LiquidRoutePack<bfloat16_t><<<blocks, nullptr, stream>>>(ids, inverse, ends, x, smooth, packed, packedScale,
                                                             experts, slots, width, nullptr, 0 LIQUID_TRACE_ARG);
}

// 已经量化的输入走这个入口，沿用每行的比例。指定共享区时，打包过程中还会发送首批数据。
extern "C" void liquid_route_pack_int8(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends, int8_t* x,
                                       float* scales, int8_t* packed, float* packedScale, int experts, int slots,
                                       int width, uint8_t* base, int rank LIQUID_TRACE_HOST_PARAM)
{
    // 输入已经量化，直接按专家打包。传入跨卡共享区时还会发出首批数据。
    LiquidRoutePack<int8_t><<<blocks, nullptr, stream>>>(ids, inverse, ends, x, scales, packed, packedScale, experts,
                                                         slots, width, base, rank LIQUID_TRACE_ARG);
}

// 每行只做一次量化，再把同一份结果和比例分给所有命中的专家。
extern "C" __global__ __aicore__ void LiquidSmoothDispatch(__gm__ bfloat16_t* x, __gm__ float* smooth,
                                                           __gm__ int32_t* inverse, __gm__ int32_t* ends,
                                                           __gm__ int8_t* packed, __gm__ float* packedScale,
                                                           int experts, int slots, int width LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 记录这一核按专家打包输入的时间，方便与前面建表的时间分开看。
    LIQUID_TRACE_SCOPE(TraceStage::Pack, GetBlockIdx());
    // 由核编号决定从哪一行开始量化。
    const int first = GetBlockIdx();
    // 用参与核数作为行间距，保证每一条输入只量化一次。
    const int stride = GetBlockNum();
    const int tokens = slots / 8;
    const int valid = ends[experts - 1];
    if (first >= tokens || valid == 0) return;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    // 交替读入两行输入，一行计算时可以搬入下一行。
    pipe.InitBuffer(inputs, 2, width * sizeof(bfloat16_t));
    // 一块空间留给当前量化行，另一块可以同时向外写出上一行。
    pipe.InitBuffer(outputs, 2, width + 32);
    // 一半保存当前行的中间值，另一半保存多行共用的通道系数。
    pipe.InitBuffer(scratch, 2 * width * sizeof(float));
    GlobalTensor<bfloat16_t> gX;
    GlobalTensor<float> gSmooth, gScales;
    GlobalTensor<int8_t> gCodes;
    // 指向本卡输入，后面按原始行号取数据。
    gX.SetGlobalBuffer(x);
    // 指向整层共用的通道调整系数，后面只需读入一次。
    gSmooth.SetGlobalBuffer(smooth);
    // 指定按专家重排后的整数激活写到哪里。
    gCodes.SetGlobalBuffer(packed);
    // 指定对应行的缩放系数写到哪里。
    gScales.SetGlobalBuffer(packedScale);
    // 从临时空间中分出一行浮点数据，供量化时保存中间结果。
    auto scratchRow = scratch.Get<float>();
    // 把临时区交给向量计算，供逐通道保存量化前的浮点值。
    auto* values = reinterpret_cast<__ubuf__ float*>(scratchRow.GetPhyAddr());
    // 预先取回本层共用的通道系数，后面逐行量化时反复使用。
    DataCopy(scratchRow[width], gSmooth, width);
    // 为即将读入的浮点行取一块空闲空间。
    auto initial = inputs.AllocTensor<bfloat16_t>();
    // 先读第一行，为接下来边计算边读后续行做准备。
    DataCopy(initial, gX[first * width], width);
    // 记下已发起读取的输入行，计算时按原顺序取出。
    inputs.EnQue(initial);
    for (int token = first; token < tokens; token += stride) {
        if (token + stride < tokens) {
            // 为即将读入的浮点行取一块空闲空间。
            auto next = inputs.AllocTensor<bfloat16_t>();
            // 计算当前行之前就发起下一行读取，让计算和搬运重叠。
            DataCopy(next, gX[(token + stride) * width], width);
            // 记下已发起读取的输入行，计算时按原顺序取出。
            inputs.EnQue(next);
        }
        // 取出队列中最早读好的一行，准备量化。
        auto data = inputs.DeQue<bfloat16_t>();
        // 为当前行的整数结果和比例申请一块输出空间。
        auto out = outputs.AllocTensor<int8_t>();
        // 把这一行调整到合适的数值范围并压成整数，供所有命中的专家复用。
        SmoothRow(reinterpret_cast<__ubuf__ bfloat16_t*>(data.GetPhyAddr()), values + width, values,
                  reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()), width / 64);
        // 当前行量化完成，原始浮点输入占用的空间可以装下一行。
        inputs.FreeTensor(data);
        // 将压缩好的行交给负责写出数据的单元。
        outputs.EnQue(out);
        // 取出刚刚量化完成的一行，按目标行号分发给多个专家。
        auto ready = outputs.DeQue<int8_t>();
        for (int slot = token * 8; slot < token * 8 + 8; ++slot) {
            const int target = inverse[slot];
            if (target >= valid) continue;
            // 把同一行量化结果复制到各个有效专家对应的目标位置。
            DataCopy(gCodes[target * width], ready, width);
            // 按相同的行号保存量化比例，确保后续能还原这条输入。
            DataCopyPad(gScales[target], ready[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
        }
        // 确认这行已交给所有命中的专家，才把输出空间还给下一行。
        outputs.FreeTensor(ready);
    }
#endif
}
}  // namespace row_quant

// 在指定流提交平滑量化和按槽位分发的独立内核。
extern "C" void liquid_smooth_dispatch(void* stream, bfloat16_t* x, float* smooth, int32_t* inverse, int32_t* ends,
                                       int8_t* packed, float* packedScale, int experts, int slots,
                                       int width LIQUID_TRACE_HOST_PARAM)
{
    // 复用已算好的位置表，单独完成浮点输入的量化与按专家排列。
    row_quant::LiquidSmoothDispatch<<<blocks, nullptr, stream>>>(x, smooth, inverse, ends, packed, packedScale, experts,
                                                                 slots, width LIQUID_TRACE_ARG);
}
#endif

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
    const int stride = merged ? slots + 32 : experts;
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
#ifdef DEEPEP_LIQUID_STATIC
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
#endif
        auto* ends = src == rank ? selfEnds : summaries + (src - (merged && src > rank)) * stride;
        const int first = base + e ? ends[base + e - 1] : 0;
        const int count = ends[base + e] - first;
        const int sendBase = base ? ends[base - 1] : 0;
#ifdef DEEPEP_LIQUID_STATIC
        // 融合发送时，远端行数表和行比例放在一起。即使某卡没有输入，也要保留它对应的位置。
        if (merged && lane == 0) {
            auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(wireQ) - 16 * experts;
            // 前三个专家先放本地行，算回传位置时也必须采用同样的排列。
            rowEnds[16 * e + (e == extraExpert ? src : slot)] = row + count;
        }
#endif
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
#ifdef DEEPEP_LIQUID_STATIC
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
#endif
        for (int i = lane; i < count; i += 32) {
            const int target = (i < firstRowsPerSource ? headRow : tailRow) + i;
            int route = src * slots + first - sendBase + i;
#ifdef DEEPEP_LIQUID_STATIC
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
#endif
            if (merged) {
                const int field = (src - (src > rank)) * stride + first - sendBase + i;
                dstS[target] = src == rank ? localS[first + i + 32 * (rank + 1)] : wireS[field];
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
extern "C" __global__ __aicore__ void LiquidMap(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ int64_t* groups,
                                                __gm__ int32_t* index, __gm__ int32_t* expert, __gm__ int32_t* stats,
                                                __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ uint32_t* dstQ,
                                                __gm__ float* dstS, Wire w LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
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

// 三种搬运分别把输入按专家排列、把输出按来源卡排列、把回传结果还原成原始行序。
enum Move { Gather, Scatter, Unpack };
#if defined(DEEPEP_LIQUID_STATIC) && defined(__DAV_C310_VEC__)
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
    // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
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

// 按映射同步搬运量化值与比例，完成专家顺序和来源顺序之间的转换。
template <int phase>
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
    const int end = ends[(rank + 1) * local - 1];
    const int rows = phase == Unpack ? ends[16 * local - 1] : static_cast<int>(groups[local - 1]);
    // 每个核按固定的行间隔领取任务，所有核合起来正好搬完整段。
    for (int row = Simt::GetBlockIdx(); row < rows; row += blocks) {
        const int mapped = index[row];
        int from = row;
        int to = row;
        bool remote = false;
        if constexpr (phase == Gather) {
            remote = mapped / slots != rank;
            from = remote ? mapped : begin + mapped % slots;
        } else if constexpr (phase == Scatter) {
            to = mapped;
        } else {
            remote = row < begin || row >= end;
            from = remote ? row : rank * slots + row - begin;
            to = mapped;
        }
        auto* q = remote ? wireQ : srcQ;
        auto* s = remote ? wireS : srcS;
        if (tid == 0) dstS[to] = s[from];
#ifdef DEEPEP_LIQUID_STATIC
        // 把一整行从来源位置复制到表中指定的位置，每个线程只负责其中一部分。
        CopyToken(q + from * width, dstQ + to * width, width);
#else
        for (int i = tid; i < width; i += threads) dstQ[to * width + i] = q[from * width + i];
#endif
    }
}

// 按当前阶段选择行搬运方向，将激活与对应比例写入下游需要的布局。
extern "C" __global__ __aicore__ void LiquidMove(__gm__ uint8_t* base, __gm__ uint32_t* srcQ, __gm__ float* srcS,
                                                 __gm__ uint32_t* dstQ, __gm__ float* dstS, __gm__ int32_t* ends,
                                                 __gm__ int64_t* groups, __gm__ int32_t* index, Wire w,
                                                 int phase LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 记录把各卡输入按专家顺序集中摆放的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Gather, get_block_idx());
    const int capacity = phase == Unpack ? w.slots : 16 * w.slots;
    // 还原原始输入顺序时读回传区，其余搬运从接收区取数据。
    auto* data = base + (phase == Unpack ? w.Return() : w.Inbox());
    auto* q = reinterpret_cast<__gm__ uint32_t*>(data);
    auto* s = reinterpret_cast<__gm__ float*>(data + capacity * w.width);
    if (phase == Gather) {
        // 按专家顺序收集输入，让同一个专家能连续读到自己的全部行。
        Simt::VF_CALL<MoveRows<Gather>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends, groups, index, w.rank,
                                        w.slots, w.local, w.width / 4);
    } else if (phase == Scatter) {
        // 按输入来自哪张卡重新排列计算结果，方便按卡连续回传。
        Simt::VF_CALL<MoveRows<Scatter>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends, groups, index, w.rank,
                                         w.slots, w.local, w.width / 4);
    } else {
        // 把返回的结果放回原始路由位置，后面按选中专家的顺序加权求和。
        Simt::VF_CALL<MoveRows<Unpack>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends, groups, index, w.rank,
                                        w.slots, w.local, w.width / 4);
    }
#endif
}
}  // namespace liquid256

// 启动接收侧建表，可在建表时直接收集小批量输入。
extern "C" void liquid_map(void* stream, uint8_t* base, int32_t* ends, int64_t* groups, int32_t* index, int32_t* expert,
                           int32_t* stats, uint32_t* localQ, float* localS, uint32_t* dstQ, float* dstS, int rank,
                           int slots, int width, int local, int capacitySlots, int merged LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots, merged};
    // 启动接收端建表任务，确定输入交给哪个专家、算完要发回哪里。
    liquid256::LiquidMap<<<liquid256::blocks, nullptr, stream>>>(base, ends, groups, index, expert, stats, localQ,
                                                                 localS, dstQ, dstS, w LIQUID_TRACE_ARG);
}

// 提交指定阶段的行重排任务，保持量化数据和行比例一一对应。
extern "C" void liquid_move(void* stream, uint8_t* base, uint32_t* srcQ, float* srcS, uint32_t* dstQ, float* dstS,
                            int32_t* ends, int64_t* groups, int32_t* index, int rank, int slots, int width, int local,
                            int capacitySlots, int phase LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    // 启动行搬运任务，根据当前步骤整理输入、回传结果或恢复原顺序。
    liquid256::LiquidMove<<<liquid256::blocks, nullptr, stream>>>(base, srcQ, srcS, dstQ, dstS, ends, groups, index, w,
                                                                  phase LIQUID_TRACE_ARG);
}

#ifdef DEEPEP_LIQUID_STATIC
namespace liquid256 {
#ifdef __DAV_C310_VEC__
// 已完成的结果按专家、来源卡和原输入顺序排列。根据最后完成的那行，算出当前可以连续回给每张卡多少行。
__aicore__ inline int ReturnPrefix(__gm__ int32_t* prefix, __gm__ int32_t* expertIds, __gm__ int32_t* destinations,
                                   int first, int begin, int peer, int slots, int end, bool merged,
                                   int extraExpert = -1)
{
    if (!end) return 0;
    const int last = destinations[end - 1] & routeMask;
    const int source = last / slots;
    if (peer == source) return last % slots + 1;
    const int expert = expertIds[end - 1];
    // 如果这一批只算到本地行，远端还没有这个专家的新结果可以收。
    const bool localFirst = merged && (expert < launchExperts || expert == extraExpert) && source == begin / 24;
    const bool afterPeer = !localFirst && peer < source;
    if (expert == 0) {
        // 先算出对方交给专家 0 的总行数，再判断它有多少结果可以先发。
        const int count = ReadGmBypassDCache(prefix + begin) - first;
        const int head = count < firstRowsPerSource ? count : firstRowsPerSource;
        if (last % slots < firstRowsPerSource) return afterPeer ? head : 0;
        return afterPeer ? count : head;
    }
    const int cut = begin + expert + afterPeer;
    // 用这张卡上最后一个已完成的专家边界，算出可以连续发送的行数。
    return cut ? ReadGmBypassDCache(prefix + cut - 1) - first : 0;
}

// 每张远端卡都有一个负责回传的核。先发整数结果，再发对应的比例，最后才通知对方读取。
struct ReturnPeer {
    int peer;
    int begin;
    int first;
    int sent;
    int scalesSent;
    __gm__ int32_t* prefix;

    // 为当前通信核选定对端，定位其路由前缀并重置已发送行数和比例游标。
    __aicore__ inline void Init(__gm__ uint8_t* base, Wire w, int owner)
    {
        // 跳过本卡，确定这个发送核负责把结果送回哪张卡。
        peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
        begin = w.rank * w.local;
        if (w.merged) {
            // 找到当前来源卡发来的行边界表，它决定每个专家的数据从哪里取。
            prefix = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8 - begin;
        } else {
            // 根据每卡的专家总数，定位这张来源卡发来的整行计数表。
            prefix = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
        }
        // 确定对方给本卡的第一条输入，在回传时沿用同一个起点。
        first = begin ? ReadGmBypassDCache(prefix + begin - 1) : 0;
        sent = 0;
        scalesSent = 0;
    }

    // 从上次发送位置到当前就绪边界追加回传 INT8 行，空区间直接跳过。
    __aicore__ inline void Post(__gm__ uint8_t* base, Wire w, __gm__ int8_t* codes, int limit)
    {
        if (limit <= sent) return;
        // 跳过对方已经收到的行，找到本次续传的目标地址。
        const int dst = w.Return() + (first + sent) * w.width;
        auto* src = reinterpret_cast<__gm__ uint8_t*>(codes + (peer * w.slots + sent) * w.width);
        // 从上次发完的位置接着发，只发这次新算好的整数结果。
        MegaMoeUrma::Put(base, dst, src, (limit - sent) * w.width, peer);
        sent = limit;
    }

    // 发送新增行的比例并发布有序通知，使接收方能同时读取对应的 INT8 行和比例。
    __aicore__ inline void PublishScales(__gm__ uint8_t* base, Wire w, __gm__ float* scales, int limit, int signal,
                                         uint64_t sequence)
    {
        // 跳过结果数据和已经送到的比例，定位这次新增的比例。
        const int offset = w.Return() + w.slots * w.width + (first + scalesSent) * sizeof(float);
        auto* data = reinterpret_cast<__gm__ uint8_t*>(scales + peer * w.slots + scalesSent);
        // 把这些行的比例放在整数数据之后发送，让对方收到通知就能还原数值。
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, signal, sequence, offset, data,
                                                  (limit - scalesSent) * sizeof(float));
        scalesSent = limit;
    }

    // 把轮次和累计可读行数编码进进度标志，让对端在最终回传前开始规约。
    __aicore__ inline void PostProgress(__gm__ uint8_t* base, Wire w, __gm__ float* scales, int limit)
    {
        if (limit <= scalesSent) return;
        // 取出这张卡本轮使用的编号，让对方能识别本次通知。
        const auto epoch = ReadGmBypassDCache(LocalEpoch(base, peer));
        const uint64_t progress = (epoch << rowsProgressBits) | static_cast<uint32_t>(limit);
        // 连同比例告诉对方这一轮已经能读到哪一行，允许它提前开始求和。
        PublishScales(base, w, scales, limit, rowsReady, progress);
    }
};

// 找出计算过程中还没发出的最后几行，分配给各核一起压缩。先读完本轮表头，避免下一批更换行距。
__aicore__ inline int PrepareLastReturn(ReturnPeer& sender, Wire w, int owner, __gm__ uint8_t* base,
                                        __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                        __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
                                        __gm__ int8_t* codes, __gm__ float* scales LIQUID_TRACE_PARAM)
{
    int total = 0;
    {
        // 记录第二层结果从点积转换为回传整数行的时间。
        LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, owner);
        // 检查本卡每个专家的行数，确定最后几行由逐专家流程还是分批流程处理。
        const bool stream = gmm::ExpertStream(groups, w.local, w.merged);
        if (stream) {
            // 从 16 张卡中跳过本卡，为负责通信的核分配一张远端卡。
            if (owner < 15) sender.peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
            // 标出本核完成尾部量化的时刻，之后的时间用于等待其他核。
            LIQUID_TRACE_MARK(2);
            return 0;
        }
        // 找到倒数第二批结束的位置，前面的行已经在计算过程中处理过。
        const int third = gmm::WaveEnd(groups, w.local, gmm::parts - 2).row;
        // 查出最后一批中已经提前处理的行，避免重复量化和发送。
        const int front = gmm::TailFrontier(groups, w.local, third, w.merged);
        const int first = front ? front : third;
        if (owner < 15) {
            // 确定本核负责把结果发回哪张卡，并取出这张卡的起始行。
            sender.Init(base, w, owner);
            // 从最后一个专家的结束行扣除起点，算出要回给这张卡的总行数。
            total = ReadGmBypassDCache(sender.prefix + sender.begin + w.local - 1) - sender.first;
            // 把已处理的计算行数换算成发给这张卡的行数，找到续传起点。
            sender.sent =
                ReturnPrefix(sender.prefix, expertIds, destinations, sender.first, sender.begin, sender.peer, w.slots,
                             first, w.merged, w.merged ? static_cast<int>(groups[w.local] >> 32) - 1 : -1);
        }
        // 把最后还没有处理的第二层结果逐行压成整数，放到各自的回传位置。
        row_quant::ReturnRowsPipelined(dot, channels, rowScales, expertIds, codes, scales, destinations, first,
                                       groups[w.local - 1], w.width, GetBlockIdx(), GetBlockNum(), -1);
        // 标出本核完成尾部量化的时刻，之后的时间用于等待其他核。
        LIQUID_TRACE_MARK(2);
        // 把刚才核对的进度交给负责发布消息的单元，确保它按顺序通知其他核。
        SetFlag<HardEvent::S_MTE3>(6);
        // 先让发送单元看到已算好的行范围，再汇报本核写入进度。
        WaitFlag<HardEvent::S_MTE3>(6);
        // 本核最后一段结果写完后向其他核报到。
        asc_sync_inter_arrive(PIPE_MTE3, 0);
        // 等各核写完自己的部分，再把这些行作为一个连续区间发回。
        asc_sync_inter_wait(PIPE_S, 0);
    }
    return total;
}
#endif

// 单独回传时在这里处理最后一批并确认收发完成。融合路径则在两层计算期间分批发出，再由求和任务收尾。
extern "C" __schedmode__(1) __global__ __aicore__
    void LiquidReturn(__gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                      __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
                      __gm__ int8_t* codes, __gm__ float* scales, Wire w LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
    InitSocState();
    // 识别本核负责哪张卡，只有负责远端的核需要发回结果。
    const int owner = GetBlockIdx();
    ReturnPeer sender;
    // 算出还需回传多少行，并把剩余结果准备好。
    const int total = PrepareLastReturn(sender, w, owner, base, dot, channels, rowScales, expertIds, groups,
                                        destinations, codes, scales LIQUID_TRACE_ARG);
    if (owner < 15) {
        // 只记录本核向来源卡回传结果这一段。
        LIQUID_TRACE_SCOPE(TraceStage::Return, owner);
        // 取出这张卡本轮使用的编号，让对方能识别本次通知。
        const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, sender.peer));
        // 最后一条有序通知也确认了这张卡先前发出的各段数据。
        // 把已经就绪但尚未发出的最后几行送回输入所在的卡。
        sender.Post(base, w, codes, total);
        // 补齐每行对应的比例，告诉对方这一轮所有结果都已发出。
        sender.PublishScales(base, w, scales, total, returnSignal, sequence);
        // 记录发出请求与确认发送完成的时间，计算排队等待了多久。
        LIQUID_TRACE_MARK(2);
        // 等本卡发往对方的写入全部完成，才能重用发送空间。
        MegaMoeUrma::Quiet(sender.peer);
        // 记录发出请求与确认发送完成的时间，计算排队等待了多久。
        LIQUID_TRACE_MARK(3);
        // 确认对方也已经把本卡的结果送回，下一步可按原始输入汇总。
        MegaMoeUrma::WaitStartAtLeast(base + sender.peer * signalStride + returnSignal, sequence);
    }
#endif
}

// 把第二层的结果压成整数并发回来源卡，稍后由来源卡单独启动求和。
extern "C" void liquid_return(void* stream, uint8_t* base, int32_t* dot, float* channels, float* rowScales,
                              int32_t* expertIds, int64_t* groups, int32_t* destinations, int8_t* codes, float* scales,
                              int rank, int slots, int width, int local, int capacitySlots,
                              int merged LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots, merged};
    // 在当前执行流中启动回传，交给后续独立的求和任务接收结果。
    LiquidReturn<<<blocks, nullptr, stream>>>(base, dot, channels, rowScales, expertIds, groups, destinations, codes,
                                              scales, w LIQUID_TRACE_ARG);
}

// 每条输入最多有八份专家结果。保存本卡和远端的地址，供后面按原顺序取回。
struct ReturnRows {
    __gm__ int8_t* remoteQ;
    __gm__ float* remoteScale;
    __gm__ int8_t* localQ;
    __gm__ float* localScale;
    __gm__ int32_t* inverse;
    __gm__ float* weights;
    int begin;
    int end;
    int valid;
    int localOffset;
    int width;
    int column;
    int length;
};

// 一条输入需要存八行整数、八个缩放系数和八个路由权重。
constexpr int metaBytes = 9 * 32;

// 按原来选择专家的顺序，取回这一段结果和配套的比例。本卡算出的部分直接从本地读。
__aicore__ inline int FetchContributions(const ReturnRows& src, int token, LocalTensor<int8_t> codes, int first,
                                         int last, __ubuf__ const int32_t* rows)
{
    // 将整数行后面的空间按浮点数使用，存放缩放系数和模型给出的权重。
    auto meta = codes[8 * src.length].ReinterpretCast<float>();
    GlobalTensor<float> weights;
    // 从当前输入对应的八个权重开始读，防止和下一行混用。
    weights.SetGlobalBuffer(src.weights + token * 8);
    // 一次取出该输入选中的 8 个专家各占多大权重，所有输出通道共用。
    DataCopy(meta[64], weights, 8);
    int active = 0;
    for (int s = first; s < last; ++s) {
        const int j = rows ? rows[s] : src.inverse[token * 8 + s];
        if (j >= src.valid) continue;
        const bool local = j >= src.begin && j < src.end;
        const int row = local ? j + src.localOffset : j;
        GlobalTensor<int8_t> data;
        GlobalTensor<float> scale;
        // 本地专家直接取计算结果，远端专家从收件区取同一行的对应列。
        data.SetGlobalBuffer((local ? src.localQ : src.remoteQ) + row * src.width + src.column);
        // 按相同来源和行号找到还原这些数所需的缩放系数。
        scale.SetGlobalBuffer((local ? src.localScale : src.remoteScale) + row);
        // 这段数据只经过一次，直接搬运可以给反复使用的内容腾出缓存。
        if (rows) data.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        // 只读本核要处理的那部分输出通道，放在该专家对应的位置。
        DataCopy(codes[s * src.length], data, src.length);
        // 取回这一行的缩放系数，用于把整数恢复成实际数值。
        DataCopyPad(meta[s * 8], scale, {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0.0f});
        active |= 1 << s;
    }
    return active;
}

// 把同一条输入对应的各个专家结果放在一起，方便接下来加权求和。
__aicore__ inline int LoadContributions(const ReturnRows& src, int token, TQue<QuePosition::VECIN, 2>& inputs)
{
    // 为一条输入要用的多份专家结果和比例分配位置。
    auto codes = inputs.AllocTensor<int8_t>();
    // 一次取齐这条输入的八个专家结果，记下哪些位置真正有效。
    const int active = FetchContributions(src, token, codes, 0, 8, nullptr);
    // 将已取回的结果按顺序交给求和步骤。
    inputs.EnQue(codes);
    return active;
}

#ifdef __DAV_C310_VEC__
// 先按比例还原专家输出，再按模型精度舍入，最后乘路由权重。把两个乘法合起来会改变舍入结果。
template <bool masked, int first = 0, int last = 8>
__simd_vf__ inline void CombineRow(__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* dst, int active, int width,
                                   __ubuf__ float* partial = nullptr)
{
    using namespace AscendC::Reg;
    // 同一组浮点通道都需要参加计算，先把它们全部选中。
    auto mask = CreateMask<float, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ float*>(codes + 8 * width);
    RegTensor<float> scales[8], weights[8];
#pragma unroll
    for (int s = first; s < last; ++s) {
        if (masked && !(active & (1 << s))) continue;
        // 让这一组通道共用同一个行缩放系数，便于还原整数值。
        LoadAlign<float, LoadDist::DIST_BRC_B32>(scales[s], meta + s * 8);
        // 取出模型为这个专家给出的权重，后面用它计算该专家占多少。
        LoadAlign<float, LoadDist::DIST_BRC_B32>(weights[s], meta + 64 + s);
    }
    // 将一个带符号字节还原成浮点数时，先给它加上可精确表示的固定偏移，再把偏移减掉。
    RegTensor<uint32_t> exponent;
    // 准备整数转浮点用的固定值，后面减掉它就能恢复带符号的数。
    Duplicate(exponent, 0x4b000080U);
    for (uint16_t v = 0; v < width / 64; ++v) {
        RegTensor<float> sum;
        if constexpr (first == 0)
            // 从第一个专家开始算时，先把各通道的和清零。
            Duplicate(sum, 0.0f);
        else
            // 前几个专家已经算过，从之前保留的部分和继续加。
            LoadAlign(sum, partial + v * 64);
#pragma unroll
        for (int s = first; s < last; ++s) {
            if (masked && !(active & (1 << s))) continue;
            RegTensor<int8_t> packed;
            RegTensor<uint32_t> decoded;
            RegTensor<float> value;
            // 一次读入该专家 64 个通道的整数结果，并为每个数留出计算空间。
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(packed, codes + s * width + v * 64);
            // 翻转符号位并补上固定高位，方便下一步直接得到浮点数。
            Xor(decoded, reinterpret_cast<RegTensor<uint32_t>&>(packed), exponent, mask);
            // 减去刚才引入的固定偏移，恢复原来的正负整数值。
            Adds(value, reinterpret_cast<RegTensor<float>&>(decoded), -8388736.0f, mask);
            // 乘上这一行的缩放系数，恢复专家输出的数值范围。
            Mul(value, value, scales[s], mask);
            // 先按模型约定舍入到 BF16 精度，保证随后加权的数值与参考结果一致。
            row_quant::RoundBF16(value, mask);
            // 乘以模型分给这个专家的权重，得到它对最终结果的贡献。
            Mul(value, value, weights[s], mask);
            // 按原始路由顺序把这一项加到总和中，避免到达顺序改变舍入结果。
            Add(sum, sum, value, mask);
        }
        if constexpr (last == 8) {
            RegTensor<bfloat16_t> rounded;
            // 最后一项加完后，把各通道的浮点和舍入成模型要求的输出精度。
            Cast<bfloat16_t, float, row_quant::toBf16>(rounded, sum, mask);
            // 把本组通道的最终结果连续写到输出行。
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + v * 64, rounded, mask);
        } else {
            // 剩余专家还在路上，先保存高精度的部分和，下次接着加。
            StoreAlign(partial + v * 64, sum, mask);
        }
    }
}
#endif

// 边回传边加权求和。前几项先到时，先把它们的和留在片上，后面到齐再接着算。
// 不同输入可以先后完成，同一条输入的八项始终按模型给出的顺序相加。
extern "C" __schedmode__(1) __global__ __aicore__
    void LiquidCombineReturn(__gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                             __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
                             __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* inverse, __gm__ int32_t* ends,
                             __gm__ float* weights, __gm__ bfloat16_t* y, __gm__ int32_t* ids,
                             Wire w LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
    InitSocState();
    // 识别本核负责哪张卡，只有负责远端的核需要发回结果。
    const int owner = GetBlockIdx();
    ReturnPeer sender;
    // 定位前面已经发完的行，并把剩余结果压缩好供本核发送。
    const int total = PrepareLastReturn(sender, w, owner, base, dot, channels, rowScales, expertIds, groups,
                                        destinations, codes, scales LIQUID_TRACE_ARG);
    if (owner < 15) {
        // 只记录本核向来源卡回传结果这一段。
        LIQUID_TRACE_SCOPE(TraceStage::Return, owner);
        // 逐专家路径已在计算过程中回传，只有分批路径还需要补发尾部。
        if (!gmm::ExpertStream(groups, w.local, w.merged)) {
            // 第三批若在某个专家中途结束，后续仍需单独通知对方前几组专家已经到齐。
            // 查倒数第二批是否已覆盖可以提前求和的范围，决定需要补发哪种通知。
            const bool early = gmm::WaveEnd(groups, w.local, gmm::parts - 2).row >= groups[notifyEnd - 1];
            sender.scalesSent = w.merged || early ? sender.sent : 0;
            // 只把这张卡还没收到的结果补发过去。
            sender.Post(base, w, codes, total);
            // 取出这张卡本轮使用的编号，让对方能识别本次通知。
            const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, sender.peer));
            // 随缩放系数发出通知，告诉对方可用的是前几组专家还是全部专家。
            sender.PublishScales(base, w, scales, total, early ? returnSignal : prefixReady, sequence);
            // 如果刚才只通知了前几组，再补一个本轮全部完成的通知。
            if (!early) PublishEpoch(base, w.rank, sender.peer, returnSignal);
        }
        // 记下本核提交完最后一次回传的时间。
        LIQUID_TRACE_MARK(2);
    }
    // 记录本核接收结果并做加权求和的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Combine, owner);
#ifdef DEEPEP_LIQUID_TRACE
    // 在路由发生变化后，图形重播可能会选择不同的路径。
    // 清掉上次运行留下的标记，再记下这次用的是哪种处理方式。
    asc_store_dev(timer.record + 12, static_cast<int64_t>(0));
#endif
    // 确保前面写入的中间结果可用，后续会接着使用它们。
    PipeBarrier<PIPE_ALL>();
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
    // 找到各张卡写回结果的区域，供后面按原始路由顺序读取。
    auto* inbox = base + w.Return();
    constexpr int width = 3840;
    ReturnRows src{reinterpret_cast<__gm__ int8_t*>(inbox),
                   reinterpret_cast<__gm__ float*>(inbox + w.slots * width),
                   codes,
                   scales,
                   inverse,
                   weights,
                   begin,
                   ends[(w.rank + 1) * w.local - 1],
                   ends[w.Experts() - 1],
                   w.rank * w.slots - begin,
                   width,
                   0,
                   width};
    // 让各核间隔着分担输入行，每个核都按相同的间距找下一行。
    constexpr int maxTokens = (maxSlots / 8 + blocks - 1) / blocks;
    const int tokens = (w.slots / 8 + blocks - 1 - owner) / blocks;
    constexpr int mapBytes = maxTokens * 8 * sizeof(int32_t);
    constexpr int partials = 2 * mapBytes + 16 * 32;
    constexpr int arena = partials + maxTokens * width * sizeof(float);
    constexpr int bankBytes = 10 * width + 512;
    constexpr int banks = 2;
    static_assert(arena + banks * bankBytes <= 248 * 1024);
    GlobalTensor<bfloat16_t> dst;
    // 把最终的加权结果直接写到调用方提供的输出张量。
    dst.SetGlobalBuffer(y);
    auto* partial = reinterpret_cast<__ubuf__ float*>(partials);
    // 为本核负责的每条输入保留它选中的八个专家编号。
    LocalTensor<int32_t> targets(TPosition::VECCALC, 0, maxTokens * 8);
    // 在相同顺序下保存这八个结果的实际行号。
    LocalTensor<int32_t> positions(TPosition::VECCALC, mapBytes, maxTokens * 8);
    const int laneBegin = owner;
    constexpr int laneStride = blocks;
    // 每张卡的轮次占用独立的 128 字节位置，只需读出保存当前轮次的那部分。
    static_assert(signalStride == 128 && headSignal % 32 == 0);
    constexpr int epochStride = 32 / sizeof(uint64_t);
    // 为每张卡保留本轮应收到的编号，方便后面多次查询。
    LocalTensor<uint64_t> epochs(TPosition::VECCALC, 2 * mapBytes, 16 * epochStride);
    GlobalTensor<uint64_t> sequenceData;
    // 从第 0 张卡开始定位这一批卡间通信的轮次记录。
    sequenceData.SetGlobalBuffer(LocalEpoch(base, 0));
    // 一次读出 16 张卡的轮次编号，后面用来区分本轮消息和上轮残留。
    DataCopy(epochs, sequenceData, DataCopyParams{16, 1, signalStride / 32 - 1, 0});
    int cuts[maxTokens];
    uint32_t pending[maxTokens];
    // 记录每张卡已经回传到哪一行。只有这条输入需要的行全部可读，才可以完成最后的求和。
    // 按行分批回传时可逐行检查进度，逐专家回传时使用专家完成通知。
    const bool rowFrontier = w.merged && !gmm::ExpertStream(groups, w.local, w.merged);
    {
        GlobalTensor<int32_t> experts, packed;
        // 从本核负责的第一行起读取每条输入选中的八个专家。
        experts.SetGlobalBuffer(ids + laneBegin * 8);
        // 按相同的输入顺序读取每个专家结果所在的行号。
        packed.SetGlobalBuffer(inverse + laneBegin * 8);
        const DataCopyParams gather{static_cast<uint16_t>(tokens), 1, static_cast<uint16_t>(laneStride - 1), 0};
        // 读入本核负责的输入选中了哪些专家，由此确定要等哪些卡。
        DataCopy(targets, experts, gather);
        // 读入每个路由位置打包后的行号，到回传区查找对应的计算结果。
        DataCopy(positions, packed, gather);
        // 行号表搬完就发出标记，便于后面查询每行的来源。
        SetFlag<HardEvent::MTE2_S>(7);
        // 等这几张表都搬到片上，再开始判断哪条输入可以先算。
        WaitFlag<HardEvent::MTE2_S>(7);
        if (!rowFrontier) {
            for (int i = 0; i < tokens; ++i) {
                bool ready = src.valid == w.slots;
                uint32_t peers = 0;
#pragma unroll
                for (int slot = 0; slot < 8; ++slot) {
                    // 查出这个位置选中的专家，据此判断是否需要等远端结果。
                    const uint32_t expert = targets.GetValue(i * 8 + slot);
                    const bool late = expert < 384 && expert % 24 >= notifyEnd && expert / 24 != w.rank;
                    if (late) peers |= 1U << (expert / 24);
                    if (slot < prefixSlots && late) ready = false;
                }
                pending[i] = peers;
                cuts[i] = ready ? prefixSlots : 0;
            }
        }
    }
    // 直接使用已搬到片上的行号，避免为每个通道重新查表。
    auto* rows = reinterpret_cast<__ubuf__ const int32_t*>(positions.GetPhyAddr());
    for (int b = 0; b < banks; ++b) {
        // 本轮尚未读取结果，先允许接收区装入第一份输入。
        SetFlag<HardEvent::V_MTE2>(b);
        // 本轮尚无待写出的行，允许求和结果直接写入输出空间。
        SetFlag<HardEvent::MTE3_V>(b);
    }
    int issued = 0;
#ifdef DEEPEP_LIQUID_TRACE
    // 记录可以提前求和的路由位置数。
    asc_store_dev(timer.record + 9, static_cast<int64_t>(prefixSlots));
    int prefixRows = 0;
    for (int i = 0; i < tokens; ++i) prefixRows += !rowFrontier && cuts[i] != 0;
    // 记录有多少条输入能先算一部分。
    asc_store_dev(timer.record + 10, static_cast<int64_t>(prefixRows));
#endif
    // 标记求和所需的专家编号和位置表已经准备好。
    LIQUID_TRACE_MARK(2);
    if (rowFrontier) {
        // 只检查仍有输入依赖的来源卡。已到齐的行可以先算，部分到齐的行可以先保存前几项的和。
        uint32_t pendingPeers[maxTokens] = {};
        int startAt[16], readyUntil[16];
        for (int p = 0; p < 16; ++p) {
            startAt[p] = p ? ends[p * w.local - 1] : 0;
            readyUntil[p] = startAt[p];
        }
        for (int i = 0; i < tokens; ++i) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                // 查出这个位置选中的专家，据此判断是否需要等远端结果。
                const uint32_t expert = targets.GetValue(i * 8 + s);
                if (expert < 384 && expert / 24 != w.rank) pendingPeers[i] |= 1U << (expert / 24);
            }
        }
        uint32_t finalPeers = 1U << w.rank;
        uint32_t active = (1U << tokens) - 1;
        uint32_t ready = 0, readyPrefixes = 0, savedPrefixes = 0;
        constexpr int earlySlots = 3;
        const bool prefixEnabled = src.valid == w.slots;
#ifdef DEEPEP_LIQUID_TRACE
        // 标出本次可以根据已经收到的行数提前开始求和。
        asc_store_dev(timer.record + 12, static_cast<int64_t>(1));
        int observed = 0;
        const bool sample = owner % 14 == 0;
#endif
        // 记录开始检查哪条输入可以先算的时间。
        LIQUID_TRACE_MARK(3);
        while (active) {
            if (!(ready | readyPrefixes)) {
                uint32_t wanted = 0;
                for (uint32_t candidates = active; candidates; candidates &= candidates - 1) {
                    // 取出一条还没检查的输入，看所需结果是否已经到齐。
                    const int i = GetBitCount<1>((candidates & -candidates) - 1);
                    wanted |= pendingPeers[i];
                }
                uint32_t progress = 0;
                for (uint32_t probes = wanted & ~finalPeers; probes; probes &= probes - 1) {
                    // 从待检查的卡里选出下一张，读取它最新的回传进度。
                    const int peer = GetBitCount<1>((probes & -probes) - 1);
                    const uint32_t bit = 1U << peer;
                    // 取出这张卡应当返回的轮次，排除上轮还留在原位置的通知。
                    const uint64_t epoch = epochs.GetValue(peer * epochStride);
                    auto* peerBase = base + peer * signalStride;
                    // 先看这张卡是否已经全部发完，是的话它的所有行都可以读。
                    if (ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(peerBase + returnSignal)) >= epoch) {
                        finalPeers |= bit;
                        progress |= bit;
                    } else {
                        // 读取对方最新公布的累计行数，能用的行先算。
                        const uint64_t value =
                            ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(peerBase + rowsReady));
                        int frontier = (value >> rowsProgressBits) == epoch ? startAt[peer] + (value & rowsProgressMask)
                                                                            : readyUntil[peer];
                        if constexpr (true) {
                            // 如果对方只发来了前几组专家的完成消息，就先检查这些组。
                            if (ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(peerBase + prefixReady)) >=
                                epoch) {
                                const int prefix = ends[peer * 24 + notifyEnd - 1];
                                if (prefix > frontier) frontier = prefix;
                            }
                        }
                        if (frontier > readyUntil[peer]) {
                            readyUntil[peer] = frontier;
                            progress |= bit;
                        }
                    }
                }
                if (progress) {
                    // 把已经核对过的就绪状态传给读取单元，防止它提前取数据。
                    SetFlag<HardEvent::S_MTE2>(0);
                    // 确认哪些行已经可读后，才让搬运单元去读取结果。
                    WaitFlag<HardEvent::S_MTE2>(0);
                }
                for (uint32_t candidates = active; candidates; candidates &= candidates - 1) {
                    // 依次检查候选输入，把可以先处理的行挑出来。
                    const int i = GetBitCount<1>((candidates & -candidates) - 1);
                    const uint32_t contenders = pendingPeers[i] & ~finalPeers;
                    // 最终通知表示来自这张卡的结果已全部到齐，此后无需逐行查询这张卡。
                    if (!contenders) {
                        ready |= 1U << i;
                        continue;
                    }
                    if (!(pendingPeers[i] & progress)) continue;
                    uint32_t waiting = 0, waitingForPrefix = 0;
#pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        // 查出这个位置选中的专家，据此判断是否需要等远端结果。
                        const uint32_t expert = targets.GetValue(i * 8 + s);
                        if (expert >= 384) continue;
                        const int peer = expert / 24;
                        const uint32_t bit = 1U << peer;
                        if ((contenders & bit) && rows[i * 8 + s] >= readyUntil[peer]) {
                            waiting |= bit;
                            if (s < earlySlots) waitingForPrefix |= bit;
                        }
                    }
                    pendingPeers[i] = waiting;
                    const uint32_t tokenBit = 1U << i;
                    if (!waiting)
                        ready |= tokenBit;
                    else if (prefixEnabled && !waitingForPrefix && !(savedPrefixes & tokenBit))
                        readyPrefixes |= tokenBit;
                }
                if (!(ready | readyPrefixes)) continue;
            }
            const bool complete = ready != 0;
            const uint32_t candidates = complete ? ready : readyPrefixes;
            const uint32_t bit = candidates & -candidates;
            // 把选中位置对应的标记还原成本核要处理的输入行号。
            const int i = GetBitCount<1>(bit - 1);
            const int token = laneBegin + i * laneStride;
            if (complete) {
                active &= ~bit;
                ready &= ~bit;
            }
            readyPrefixes &= ~bit;
            const int cut = complete && (savedPrefixes & bit) ? earlySlots : 0;
#ifdef DEEPEP_LIQUID_TRACE
            auto* note = sample ? timer.record + 16 + 3 * observed++ : nullptr;
            if (note) {
                // 记下这次是先算前几项、一次算完还是接着上次的和继续算。
                asc_store_dev(note, static_cast<int64_t>(complete ? (cut ? 3 : 2) : 1));
                // 记下选中本条输入的时间，和后面的求和时间配对。
                asc_store_dev(note + 1, asc_get_system_cycle());
            }
#endif
            const int bank = issued++ % banks;
            const int addr = arena + bank * bankBytes;
            // 留出最多八份专家结果和相应系数的空间。
            LocalTensor<int8_t> codes(TPosition::VECCALC, addr, 8 * width + metaBytes);
            // 给当前行的最终结果单独留出位置，让输入和输出能同时搬运。
            LocalTensor<bfloat16_t> out(TPosition::VECCALC, addr + 8 * width + 512, width);
            // 先确认上一次求和已用完这块输入空间，才能装入下一行。
            WaitFlag<HardEvent::V_MTE2>(bank);
            // 已经算过的部分直接跳过，只读从上次停下的位置到目前已就绪的专家。
            const int mask = FetchContributions(src, token, codes, cut, complete ? 8 : earlySlots, rows + i * 8);
            // 本段专家结果读齐后通知负责加权求和的单元。
            SetFlag<HardEvent::MTE2_V>(bank);
            // 等这一段专家输出和缩放系数都读到片上再开始求和。
            WaitFlag<HardEvent::MTE2_V>(bank);
            // 取出已装好的整数行首地址，后面按专家次序依次读取。
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
            auto* sum = partial + i * width;
            if (!complete) {
                // 后几个专家还没返回，先按顺序累加前几项，并保留高精度的部分和。
                CombineRow<false, 0, earlySlots>(q, nullptr, mask, width, sum);
                // 本次计算已用完输入，允许下一次读取覆盖原来的位置。
                SetFlag<HardEvent::V_MTE2>(bank);
                savedPrefixes |= bit;
#ifdef DEEPEP_LIQUID_TRACE
                // 标记前几项求和结束，后续可据此计算等待剩余结果的间隔。
                if (note) asc_store_dev(note + 2, asc_get_system_cycle());
#endif
                continue;
            }
            // 等上一条输出写回显存，防止新结果把它覆盖。
            WaitFlag<HardEvent::MTE3_V>(bank);
            // 指向本次求和的输出位置，避免覆盖前面保留的部分和。
            auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            if (cut) {
                // 确认前面保存的部分和已经写完，再从它继续加。
                PipeBarrier<PIPE_V>();
                // 从先前存下的部分和继续加上剩下的专家结果。
                CombineRow<false, earlySlots, 8>(q, yRow, mask, width, sum);
            } else if (mask == 255)
                // 八项全部有效，直接按顺序加权求和。
                CombineRow<false>(q, yRow, mask, width);
            else
                // 有些专家位置被屏蔽，只累加实际选中的专家。
                CombineRow<true>(q, yRow, mask, width);
            // 本次计算已用完输入，允许下一次读取覆盖原来的位置。
            SetFlag<HardEvent::V_MTE2>(bank);
            // 当前行求和结束，通知写出单元把结果送回显存。
            SetFlag<HardEvent::V_MTE3>(bank);
            // 等本行加权求和结束，再把结果交给写出单元。
            WaitFlag<HardEvent::V_MTE3>(bank);
            // 把最终值写回原始输入所在的行，先算完的行也能放回正确位置。
            DataCopy(dst[token * w.width], out, width);
            // 通知下一轮计算，上一行结果占用的空间已经释放。
            SetFlag<HardEvent::MTE3_V>(bank);
#ifdef DEEPEP_LIQUID_TRACE
            // 标记完整一行的结果已经交给写出单元。
            if (note) asc_store_dev(note + 2, asc_get_system_cycle());
#endif
        }
#ifdef DEEPEP_LIQUID_TRACE
        // 记录已经观察到的回传状态，用来分析哪些行可以提前算。
        asc_store_dev(timer.record + 13, static_cast<int64_t>(observed));
#endif
        // 记下最后一条输入开始收尾的时刻。
        LIQUID_TRACE_MARK(6);
        for (int b = 0; b < banks; ++b) {
            // 确认最后一次求和读完了本块输入。
            WaitFlag<HardEvent::V_MTE2>(b);
            // 确认本块最后一份输出已写回，随后可以复用临时区。
            WaitFlag<HardEvent::MTE3_V>(b);
        }
        // 标出本核写完结果的时间，后面再单独统计通信收尾。
        LIQUID_TRACE_MARK(7);
        // 本核负责的卡可能没有命中任何行，退出前还要收齐它的最终通知。
        if (owner < 15 && !(finalPeers & (1U << sender.peer))) WaitSource(base, sender.peer, returnSignal);
        // 标记收到对方最后一条通知的时刻。
        LIQUID_TRACE_MARK(11);
        // 本卡已能完成求和，此时再确认发给对方的所有数据都已写完。
        if (owner < 15) MegaMoeUrma::Quiet(sender.peer);
        // 标记本卡向对方发送的请求全部完成。
        LIQUID_TRACE_MARK(8);
        return;
    }
    // 等对方通知前几组专家已经回传，即可先处理这部分结果。
    if (owner < 15) WaitSource(base, sender.peer, prefixReady);
    // 把刚才核对的进度交给负责发布消息的单元，确保它按顺序通知其他核。
    SetFlag<HardEvent::S_MTE3>(6);
    // 等本核检查完前几组结果的通知，再和其他核会合。
    WaitFlag<HardEvent::S_MTE3>(6);
    // 上报本核负责的前段数据已经到齐。
    asc_sync_inter_arrive(PIPE_MTE3, 1);
    // 汇总所有接收核的确认，确保后面各核都能读取前几组结果。
    asc_sync_inter_wait(PIPE_S, 1);
    // 把已经核对过的就绪状态传给读取单元，防止它提前取数据。
    SetFlag<HardEvent::S_MTE2>(7);
    // 确认本轮前几组结果可用，才允许发起本地读取。
    WaitFlag<HardEvent::S_MTE2>(7);
    // 记录开始检查哪条输入可以先算的时间。
    LIQUID_TRACE_MARK(3);
    // 先处理不必等待的输入。后面只等每条输入实际依赖的卡，仍按原来的专家顺序累加。
    uint32_t checked = 0;
    uint32_t remaining = 0;
#ifdef DEEPEP_LIQUID_TRACE
    int waits = 0;
#endif
    for (int pass = 0; pass < 3; ++pass) {
        const bool phase = pass != 0;
        // 确保前面写入的中间结果可用，后续会接着使用它们。
        if (pass == 1) PipeBarrier<PIPE_V>();
        for (int step = 0; step < tokens; ++step) {
            int i = step;
            if (pass == 0 && !cuts[i]) continue;
            if (pass == 1 && pending[i]) {
                remaining |= 1U << i;
                continue;
            }
            if (pass == 2) {
                if (!remaining) break;
                // 优先选还要等的卡最少的输入，数量相同时先处理原始行号小的那条。
                int best = 9;
                uint32_t options = remaining;
                while (options) {
                    // 从还没算完的输入中取出一个候选行。
                    const int k = GetBitCount<1>((options & -options) - 1);
                    // 数一下这行还要等几张卡，优先处理等待最少的行。
                    const int unseen = GetBitCount<1>(pending[k] & ~checked);
                    if (unseen < best) {
                        best = unseen;
                        i = k;
                    }
                    if (!best) break;
                    options &= options - 1;
                }
                remaining &= ~(1U << i);
            }
            const int cut = cuts[i];
            if (pass == 2 && (pending[i] & ~checked)) {
                uint32_t missing = pending[i] & ~checked;
#ifdef DEEPEP_LIQUID_TRACE
                const int pos = 16 + 3 * waits++;
                // 把仍缺数据的卡记录下来，方便对照等待时间找出慢卡。
                asc_store_dev(timer.record + pos, static_cast<int64_t>(missing));
                // 记录等待缺少的结果前后的时刻，便于定位哪条输入被拖慢。
                timer.mark(pos + 1);
#endif
                while (missing) {
                    // 找出下一张仍缺结果的卡，已经确认过的卡可以跳过。
                    const int peer = GetBitCount<1>((missing & -missing) - 1);
                    // 取出这张卡应当返回的轮次，排除上轮还留在原位置的通知。
                    const uint64_t sequence = epochs.GetValue(peer * epochStride);
                    // 等这张卡发回本轮结果，确认一次后其他行也能直接使用。
                    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + returnSignal, sequence);
                    missing &= missing - 1;
                }
                // 把已经核对过的就绪状态传给读取单元，防止它提前取数据。
                SetFlag<HardEvent::S_MTE2>(0);
                // 收到确认后再读取这批数据，避免搬运早于通知。
                WaitFlag<HardEvent::S_MTE2>(0);
                checked |= pending[i];
#ifdef DEEPEP_LIQUID_TRACE
                // 记录等待缺少的结果前后的时刻，便于定位哪条输入被拖慢。
                timer.mark(pos + 2);
#endif
            }
            const int token = laneBegin + i * laneStride;
            const int bank = issued++ % banks;
            const int addr = arena + bank * bankBytes;
            // 留出最多八份专家结果和相应系数的空间。
            LocalTensor<int8_t> codes(TPosition::VECCALC, addr, 8 * width + metaBytes);
            // 给当前行的最终结果单独留出位置，让输入和输出能同时搬运。
            LocalTensor<bfloat16_t> out(TPosition::VECCALC, addr + 8 * width + 512, width);
            // 等上一条输入的计算结束再用这块空间接收新结果。
            WaitFlag<HardEvent::V_MTE2>(bank);
            // 根据上一轮算到的位置，只取当前还需要的专家结果。
            const int current = FetchContributions(src, token, codes, phase ? cut : 0, phase ? 8 : cut, rows + i * 8);
            // 本段专家结果读齐后通知负责加权求和的单元。
            SetFlag<HardEvent::MTE2_V>(bank);
            // 等当前分段的数据和系数都读完再累加。
            WaitFlag<HardEvent::MTE2_V>(bank);
            // 取出已装好的整数行首地址，后面按专家次序依次读取。
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
            auto* row = partial + i * width;
            if (!phase) {
                // 先加前几项，把部分和留在片上，等后面的专家结果到齐。
                CombineRow<false, 0, prefixSlots>(q, nullptr, current, width, row);
                // 本次计算已用完输入，允许下一次读取覆盖原来的位置。
                SetFlag<HardEvent::V_MTE2>(bank);
                continue;
            }
            // 确保上一行已经写回，再把这块空间交给新结果。
            WaitFlag<HardEvent::MTE3_V>(bank);
            // 指向本次求和的输出位置，避免覆盖前面保留的部分和。
            auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            if (cut) {
                // 读出先前的部分和，按原顺序加上剩余专家的结果。
                CombineRow<false, prefixSlots, 8>(q, yRow, current, width, row);
            } else if (current == 255) {
                // 八个位置都有效，一次完成整行加权求和。
                CombineRow<false>(q, yRow, current, width);
            } else {
                // 检查每个位置的有效标记，跳过没有选中专家的项。
                CombineRow<true>(q, yRow, current, width);
            }
            // 本次计算已用完输入，允许下一次读取覆盖原来的位置。
            SetFlag<HardEvent::V_MTE2>(bank);
            // 当前行求和结束，通知写出单元把结果送回显存。
            SetFlag<HardEvent::V_MTE3>(bank);
            // 等最后一次加法和精度转换结束，再写出这一行。
            WaitFlag<HardEvent::V_MTE3>(bank);
            // 把结果写到原始输入对应的行，恢复模型所需的顺序。
            DataCopy(dst[token * w.width], out, width);
            // 通知下一轮计算，上一行结果占用的空间已经释放。
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        // 记下本轮求和结束的时间，便于区分先做的部分和最后补齐的部分。
        LIQUID_TRACE_MARK(4 + pass);
    }
    for (int b = 0; b < banks; ++b) {
        // 等求和单元用完最后一块输入。
        WaitFlag<HardEvent::V_MTE2>(b);
        // 等输出写完再释放本地空间。
        WaitFlag<HardEvent::MTE3_V>(b);
    }
    // 标出本核写完结果的时间，后面再单独统计通信收尾。
    LIQUID_TRACE_MARK(7);
    // 即使本批没有用到某张卡的行，也要收齐它的完成通知才能复用共享区。
    // 即使某张卡没有贡献，也要核对它的轮次，确保下一轮不会误读旧通知。
    if (owner < 15 && !(checked & (1U << sender.peer))) WaitSource(base, sender.peer, returnSignal);
#ifdef DEEPEP_LIQUID_TRACE
    // 与之前的重播相比，新的路线模式可能等待时间更少。
    // 给本轮等待记录写结束标记，避免读到上一次较长的记录。
    asc_store_dev(timer.record + 16 + 3 * waits, static_cast<int64_t>(0));
#endif
    // 标记收到对方最后一条通知的时刻。
    LIQUID_TRACE_MARK(11);
    // 在本地求和之后收尾，确认发往对方的写入全部完成。
    if (owner < 15) MegaMoeUrma::Quiet(sender.peer);
    // 标记本卡向对方发送的请求全部完成。
    LIQUID_TRACE_MARK(8);
#endif
}

// 一起启动结果回传和加权求和。根据之前保存的行号，把输出放回输入原来的位置。
extern "C" void liquid_combine_return(void* stream, uint8_t* base, int32_t* dot, float* channels, float* rowScales,
                                      int32_t* expertIds, int64_t* groups, int32_t* destinations, int8_t* codes,
                                      float* scales, int32_t* inverse, int32_t* ends, float* weights, bfloat16_t* y,
                                      int32_t* ids, int rank, int slots, int width, int local, int capacitySlots,
                                      int merged LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots, merged};
    // 一次启动回传和加权求和，某条输入的结果到齐即可先处理它。
    LiquidCombineReturn<<<blocks, nullptr, stream>>>(base, dot, channels, rowScales, expertIds, groups, destinations,
                                                     codes, scales, inverse, ends, weights, y, ids, w LIQUID_TRACE_ARG);
}

// 对每条输入，找齐本卡和其他卡算出的结果，分别乘上对应专家的权重，再相加写入输出。
extern "C" __global__ __aicore__ void LiquidCombine(__gm__ uint8_t* base, __gm__ int8_t* localQ,
                                                    __gm__ float* localScale, __gm__ int32_t* inverse,
                                                    __gm__ int32_t* ends, __gm__ float* weights, __gm__ bfloat16_t* y,
                                                    Wire w LIQUID_TRACE_PARAM)
{
    // 这一步只安排向量核处理数据，矩阵核无需参与。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    // 记录本核接收结果并做加权求和的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Combine, GetBlockIdx());
    // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
    InitSocState();
    const int tokens = w.slots / 8;
    // 小批量时按每 64 个通道分摊求和。切得太细会让多个核反复读取相同的行比例和路由权重。
    const int shards = tokens < blocks / 8 ? 8 : (tokens < blocks ? blocks / tokens : 1);
    // 按输入行和输出列分工，让输入很少时也能用多个核一起算。
    const int shard = GetBlockIdx() % shards;
    // 一起处理同一行的核从相同的行号开始。
    const int first = GetBlockIdx() / shards;
    if (first >= tokens) return;
    // 按输入行和输出列分工，让输入很少时也能用多个核一起算。
    const int stride = GetBlockNum() / shards;
    const int vectors = w.width / 64;
    const int column = (shard * vectors / shards) * 64;
    const int width = ((shard + 1) * vectors / shards) * 64 - column;
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
    // 找到各张卡写回结果的区域，供后面按原始路由顺序读取。
    auto* inbox = base + w.Return();
    ReturnRows src{reinterpret_cast<__gm__ int8_t*>(inbox),
                   reinterpret_cast<__gm__ float*>(inbox + w.slots * w.width),
                   localQ,
                   localScale,
                   inverse,
                   weights,
                   begin,
                   ends[(w.rank + 1) * w.local - 1],
                   ends[w.Experts() - 1],
                   w.rank * w.slots - begin,
                   w.width,
                   column,
                   width};
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    // 为两组专家结果留出交替读入的空间，当前行求和时可以取下一行。
    pipe.InitBuffer(inputs, 2, 8 * width + metaBytes);
    // 用两块输出空间交替写回，上一行尚未写完时下一行也可以开始。
    pipe.InitBuffer(outputs, 2, width * sizeof(bfloat16_t));
    GlobalTensor<bfloat16_t> dst;
    // 把最终的加权结果直接写到调用方提供的输出张量。
    dst.SetGlobalBuffer(y);
    // 预先把第一条输入的专家结果和系数读到片上，准备开始求和。
    int active = LoadContributions(src, first, inputs);
    for (int token = first; token < tokens; token += stride) {
        const int current = active;
        // 在处理当前行时提前取下一行，让读数据和计算重叠。
        if (token + stride < tokens) active = LoadContributions(src, token + stride, inputs);
        // 从队列取出当前输入对应的各个专家结果。
        auto codes = inputs.DeQue<int8_t>();
        // 为合并后的最终浮点结果预留输出空间。
        auto out = outputs.AllocTensor<bfloat16_t>();
        // 取出已装好的整数行首地址，后面按专家次序依次读取。
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
        // 指向本次求和的输出位置，避免覆盖前面保留的部分和。
        auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
        if (current == 255)
            // 当前行的八个结果全都有效，直接依次累加。
            CombineRow<false>(q, yRow, current, width);
        else
            // 当前行含被屏蔽的位置，只累加真正有效的结果。
            CombineRow<true>(q, yRow, current, width);
        // 当前行的各专家结果已用完，腾出空间接收下一行。
        inputs.FreeTensor(codes);
        // 将已经加权合并的行放入待写队列。
        outputs.EnQue(out);
        // 按原顺序取出算好的行，准备写到调用方的输出张量。
        auto ready = outputs.DeQue<bfloat16_t>();
        // 把本核完成的这部分通道放回输出行的相应列。
        DataCopy(dst[token * w.width + column], ready, width);
        // 本次写入已提交，把暂存位置交回给后续行。
        outputs.FreeTensor(ready);
    }
#endif
}
}  // namespace liquid256

// 单独启动加权求和，把各个专家的结果合并后按输入原来的顺序写回。
extern "C" void liquid_combine(void* stream, uint8_t* base, int8_t* localQ, float* localScale, int32_t* inverse,
                               int32_t* ends, float* weights, bfloat16_t* y, int rank, int slots, int width, int local,
                               int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    // 启动独立求和任务，将各个专家的贡献合成模型要的输出。
    liquid256::LiquidCombine<<<liquid256::blocks, nullptr, stream>>>(base, localQ, localScale, inverse, ends, weights,
                                                                     y, w LIQUID_TRACE_ARG);
}
#endif

#ifdef DEEPEP_LIQUID_STATIC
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
__schedmode__(1) __global__ __aicore__
    void LiquidShortMix(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
                        __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales, __gm__ int32_t* expertIds,
                        __gm__ float* smooth, __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* completion,
                        __gm__ uint8_t* down, __gm__ uint8_t* downParams, __gm__ float* downChannels,
                        __gm__ int8_t* txQ, __gm__ float* txS, __gm__ int32_t* index, int experts LIQUID_TRACE_PARAM)
{
    // 让每个矩阵核配合两个向量核，矩阵乘和准备数据可以同时进行。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // 在一个任务中串起小批量的两次矩阵乘和中间激活，减少分开启动的开销。
    ShortBody<width, hidden, banks>(x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales,
                                    completion, down, downParams, downChannels, txQ, txS, index,
                                    experts LIQUID_TRACE_ARG);
}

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
        if (step >= streamLead && worker < 16) {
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
            }
#ifdef DEEPEP_LIQUID_TRACE
            // 记下本核把这一批结果交给通信设备的时刻。
            if (worker < 15 && flush) ret.mark(mark + 3);
#endif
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
__schedmode__(1) __global__ __aicore__
    void LiquidGmmActivation(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
                             __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                             __gm__ int32_t* expertIds, __gm__ float* smooth, __gm__ int8_t* codes,
                             __gm__ float* scales, __gm__ uint8_t* base, __gm__ int32_t* prefix,
                             __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ int8_t* txQ, __gm__ float* txS,
                             __gm__ int32_t* index, __gm__ uint8_t* down, __gm__ uint8_t* downParams,
                             __gm__ float* downChannels, __gm__ int32_t* stats, Wire w LIQUID_TRACE_PARAM)
{
    // 让每个矩阵核配合两个向量核，矩阵乘和准备数据可以同时进行。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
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
            auto* getMarks =
                trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words;
            // 记录第一组读取的准备时间，检查首批消息是否拖慢取数。
            asc_store_dev(getMarks + 24, asc_get_system_cycle());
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
#endif
        }
        if (stream) {
#ifdef DEEPEP_LIQUID_TRACE
            auto* record =
                trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words;
            // 记录复制本地行的起止时间，便于对照远端读取的进度。
            asc_store_dev(record + 2, asc_get_system_cycle());
#endif
            // 远端读取还在进行时，顺手补齐本卡自己的后续输入。
            CopyLocalTail(base, w, prefix, localQ, x, worker);
#ifdef DEEPEP_LIQUID_TRACE
            // 记录复制本地行的起止时间，便于对照远端读取的进度。
            asc_store_dev(record + 3, asc_get_system_cycle());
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

// 输入少时直接算完这一批，输入多时分批计算，算当前批的同时提前读下一批。
// 提前读两批数据时，分开排队可以让先到的一批先开算。
// 旧版通信库可能只给每张卡一条队列，所以启动前要查清实际可用的数量。
extern "C" void liquid_gmm_activation(void* stream, int8_t* x, uint8_t* packed, uint8_t* params, int64_t* ends,
                                      int32_t* dot, float* channels, float* rowScales, int32_t* expertIds,
                                      float* smooth, int8_t* codes, float* scales, int32_t* completion, uint8_t* base,
                                      int32_t* prefix, uint32_t* localQ, float* localS, int8_t* txQ, float* txS,
                                      int32_t* index, uint8_t* down, uint8_t* downParams, float* downChannels, int rank,
                                      int slots, int width, int local, int capacitySlots,
                                      int merged LIQUID_TRACE_HOST_PARAM)
{
    // 按模型规格和输入行数选择短批计算或分批流水。
    if (slots <= liquid256::StandaloneSlots(local)) {
        if (local == 24) {
            // 针对 3840 维输入启动小批量两层计算，使用三块输入空间轮流搬运。
            liquid256::gmm::LiquidShortMix<3840, 1280, 3><<<28, nullptr, stream>>>(
                x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, completion, down,
                downParams, downChannels, txQ, txS, index, local LIQUID_TRACE_ARG);
        } else {
            // 针对 4096 维输入启动小批量两层计算，按该模型的 1536 维中间层安排空间。
            liquid256::gmm::LiquidShortMix<4096, 1536, 4><<<28, nullptr, stream>>>(
                x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, completion, down,
                downParams, downChannels, txQ, txS, index, local LIQUID_TRACE_ARG);
        }
        return;
    }
    liquid256::Wire wire{rank, slots, width, local, capacitySlots, merged};
#if !defined(__NPU_DEVICE__)
    // 有些机器上只配置了编号为 0 的通信队列。
    // 先按只有一条队列处理，确认能用更多队列后再把读取任务分开。
    uint32_t qpCount = 0;
    if (merged) {
        // 加载计算程序时，通信库可能还没准备好，所以等到真正运行时再查。
        // 查询当前通信库是否提供读取队列数量的接口。
        static const auto query =
            reinterpret_cast<decltype(&aclshmemx_get_qp_num)>(dlsym(RTLD_DEFAULT, "aclshmemx_get_qp_num"));
        // 确认每个对端至少有三条队列，才把相邻两批的读取分开放到两条队列上。
        wire.splitReads = query && query(ACLSHMEM_DATA_OP_UDMA, &qpCount) == 0 && qpCount >= 3;
    }
#endif
    if (local == 40 || slots >= 256 * 8) {
        // 大批量时轮换三块输入空间，让两块后续数据能在计算当前块时提前读入。
        liquid256::gmm::LiquidGmmActivation<3><<<28, nullptr, stream>>>(
            x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, base, prefix, localQ,
            localS, txQ, txS, index, down, downParams, downChannels, completion, wire LIQUID_TRACE_ARG);
    } else {
        // 较小批量用两块输入空间交替读取和计算，减少片上空间占用。
        liquid256::gmm::LiquidGmmActivation<2><<<28, nullptr, stream>>>(
            x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, base, prefix, localQ,
            localS, txQ, txS, index, down, downParams, downChannels, completion, wire LIQUID_TRACE_ARG);
    }
}

#endif
