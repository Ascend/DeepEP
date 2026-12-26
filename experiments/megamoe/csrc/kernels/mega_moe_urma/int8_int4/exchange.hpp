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

// EP16 integer communication and fused-forward support.
//
// Sections below are ordered as protocol helpers, source-side route/pack/send,
// receiver-side map and GET, then return/combine. The static large-batch
// protocol publishes a bounded dispatch prefix and lets receivers GET later
// expert ranges. Ready epochs identify which ranges are safe to consume.
// The short-packet implementation is kept in ``short_packets.hpp``.
namespace liquid256 {
constexpr int shortSlots = 16 * 8;

// The warp scan and the two-producer GMM have different crossover points.
// Only the static path switches to the four-wave protocol.
// 按每卡专家数和权重分组大小确定独立算子的路由槽位上限，供主机和设备选择同一条流水。
__host__ __aicore__ constexpr inline int StandaloneSlots(int local)
{
    if (local != 24) return 80 * 8;
    return (groupK == 64 ? 16 : 24) * 8;
}

// 向 Python 调度器返回设备侧使用的槽位阈值，避免两端分别判断批量大小。
extern "C" int liquid_standalone_slots(int local)
{
    return StandaloneSlots(local);
}

// Metadata is a matrix of exclusive expert ends, indexed [source, global expert].
// Static senders transmit only the part needed by each destination.
// Push a short prefix and GET the remainder directly into FC1 order.
// The local prologue can still compute E2 even when peers pull it.
// Three experts provide a bounded early prefix. FC1 can start from that
// prefix while later expert ranges are still being published or fetched.
constexpr int launchExperts = 3;
// Avoid fragmenting small packets when a source exceeds twice its
// proportional share of the first three experts.
constexpr int minHeadRows = 32;
constexpr int pushedExperts = firstReadExpert;
constexpr int skewPush = launchExperts;
constexpr int hotPush = 2;
constexpr int pullBit = 1 << 30;
constexpr int readGroups = 5;
// Group 0 uses the second push and the same input event as a read group.
constexpr int readCuts[readGroups + 1] = {launchExperts, pushedExperts, 11, 16, 21, 24};

#ifdef DEEPEP_LIQUID_STATIC
// The expected row count is the equal share of E0..2 on one edge.
// Both the SIMT map and the scalar QP owner must infer the same cut.
// 依据首专家和前三个专家的命中行数，确定这条链路从哪个专家开始由接收端 GET。
// 发送侧和建表侧必须使用同一个分界。
__aicore__ constexpr inline int ReadBegin(int stripe, int e0, int slots)
{
    const int expected = slots / (16 * gmm::headDivisor);
    // A large E0 guarantees TrimFirstPacket. Its independent completion
    // lets the receiver overlap E2 reads with the first FC1 tiles.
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
    // Fifteen remote senders each own one prefix + scale packet. Local rows
    // stay in the local pack, so this fits the original sixteen scale stripes.
    int merged = 0;
    bool splitReads = false;
    // 跳过接收卡自身，定位指定源卡的专家前缀和量化比例在收件区中的字节偏移。
    __aicore__ inline int MetaOffset(int source, int receiver) const
    {
        const int stripe = source - (source > receiver);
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
        return 4096 + 16 * Experts() * 4;
    }
    // Combine may still be reading the previous return while a faster peer
    // starts Dispatch with a different batch size. Keep the two ranges disjoint.
    // 用最大容量划定回传区起点，避免下一批改变 BS 后覆盖尚在归并的结果。
    __aicore__ inline int Return() const
    {
        return Inbox() + 16 * capacitySlots * (width + 4);
    }
};

// 让各卡在复用对称窗口前交换就绪状态。
extern "C" __global__ __aicore__ void LiquidBarrier(__gm__ uint8_t* base, int rank)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 32);
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + 2048);
    const auto sequence = AscendC::ReadGmByPassDCache(epoch) + 1ULL;
    AscendC::WriteGmByPassDCache(epoch, static_cast<uint64_t>(sequence));
    MegaMoeUrma::RankBarrier(base, 0, rank, sequence, storage.Get<uint64_t>(), 0);
#endif
}

#if defined(DEEPEP_LIQUID_STATIC) && defined(__DAV_C310_VEC__)
// One AIV owns both directions of a peer edge. The first 2 KiB hold
// incoming epochs, the next 2 KiB hold local counters, one cache line per
// peer. They outlive all graphs and batch sizes sharing this workspace.
// 对指定对端递增并交换本轮序号，避免将上一次图回放的完成信号当成本次数据。
__aicore__ inline void PeerHandshake(__gm__ uint8_t* base, int rank, int peer, AscendC::LocalTensor<uint64_t> signal)
{
    constexpr uint32_t stride = MegaMoeUrma::kSignalSlotBytes;
    static_assert(2 * 16 * stride <= 4096);
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * stride);
    const uint64_t sequence = AscendC::ReadGmBypassDCache(epoch) + 1;
    AscendC::WriteGmBypassDCache(epoch, sequence);
    MegaMoeUrma::PublishDone(base, rank * stride, peer, sequence, signal, 0);
    MegaMoeUrma::WaitStartAtLeast(base + peer * stride, sequence);
}

// The previous Return handshake already retired every reader of this peer's
// dispatch rows and prefix. Its Combine reads only the fixed return region.
// Short batches use the first 32 bytes for MTE. Large batches use one
// immutable local sequence and six independent incoming QP0 signals.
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

// Match the data path's QP and write opcode. SO orders the flag after the
// preceding RO payloads. The source stays live until the final Return Quiet.
// 在同一 QP 上用有序写发布本轮序号，让对端据此消费之前提交的数据。
__aicore__ inline void PublishEpoch(__gm__ uint8_t* base, int rank, int peer, int offset)
{
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
        base + rank * signalStride + offset, reinterpret_cast<__gm__ uint8_t*>(LocalEpoch(base, peer)), nullptr,
        sizeof(uint64_t), peer, MegaMoeUrma::kCommunicationQp, 0U);
}

// WRITE_WITH_NOTIFY ties the signal to these bytes. Empty intervals
// still need an epoch, as a receiver may check a source with no rows.
// 把数据和就绪序号一起发给对端。
// 空区间仍要发布序号，否则接收方会一直等待。
template <const aclshmemx_udma_op_config_t& config>
__aicore__ inline void PutWithEpoch(__gm__ uint8_t* base, Wire w, int peer, int signal, uint64_t sequence, int dst,
                                    __gm__ uint8_t* src, int bytes)
{
    if (bytes == 0) {
        PublishEpoch(base, w.rank, peer, signal);
        return;
    }
    auto* flag = reinterpret_cast<__gm__ uint64_t*>(base + w.rank * signalStride + signal);
    aclshmemx_udma_qp_put_signal_nbi<uint8_t, PIPE_S, config>(base + dst, src, bytes, flag, sequence, peer,
                                                              MegaMoeUrma::kCommunicationQp, nullptr, 0U);
}

// 仅 case3 的 24 本地专家、大批量跨卡边使用接收侧 GET。
// 短批和本卡边保留各自的搬运路径，避免小消息承担 GET 队列调度成本。
__aicore__ inline bool DirectPull(int rank, int peer, int slots, int local)
{
    return local == 24 && slots >= 15 * 32 && rank != peer;
}

// 根据实际推送的行段选择需要等待的信号，避免等候由本卡 GET 的数据。
__aicore__ inline int RequiredSignal(Wire w, int peer, int signal)
{
    if (!w.merged || !DirectPull(w.rank, peer, w.slots, w.local)) return signal;
    return signal == headSignal ? headSignal : middleSignal;
}

// Keep lightly loaded packets contiguous. A heavy expert in the
// launch group releases the bounded E0 head before the rest is posted.
// 判断首批是否过重，决定能否先发送专家 0 的一部分让 FC1 启动。
__aicore__ inline bool TrimFirstPacket(int stripe, int e0, int e1, int e2, int slots)
{
    const int limit = slots / gmm::headLoadDivisor;
    return stripe > minHeadRows && stripe > limit &&
           (e0 > firstRowsPerSource || e0 > limit || e1 > limit || e2 > limit);
}

// A merged prefix is published only after all SIMT writers have retired.
// Packing the INT8 rows on MTE3 can continue while the metadata is sent.
// 专家前缀生成后立即发送建表所需的元数据，允许 INT8 行打包继续执行。
__aicore__ inline uint64_t PostPrefix(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ uint8_t* scales, Wire w,
                                      int peer, int first, int rows)
{
    auto* epoch = LocalEpoch(base, peer);
    const uint64_t sequence = ReadGmBypassDCache(epoch) + 1;
    WriteGmBypassDCache(epoch, sequence);
    asc_sync_data_barrier(DSB_DDR);
    if (w.merged) {
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, prefixSignal, sequence, w.MetaOffset(w.rank, peer),
                                                  scales + (first + peer * 32) * 4, (32 + rows) * 4);
    } else {
        const int begin = peer * w.local;
        const int start = begin ? (begin - 1) / 8 * 8 : 0;
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(
            base, w, peer, prefixSignal, sequence, 4096 + (w.rank * w.Experts() + start) * 4,
            reinterpret_cast<__gm__ uint8_t*>(ends + start), (begin + w.local - start) * 4);
    }
    return sequence;
}

// 按对端切分激活和比例，依次发布首批和后续可读区间。
// 接收方会用同一分界定位需要 GET 的行。
__aicore__ inline void PostDispatch(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ uint8_t* codes,
                                    __gm__ uint8_t* scales, Wire w, int peer, bool packing LIQUID_TRACE_PARAM)
{
    LIQUID_TRACE_SCOPE(TraceStage::Dispatch, peer - (peer > w.rank));
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 31, static_cast<int64_t>(get_block_idx() + 1));
    asc_store_dev(timer.record + 32, static_cast<int64_t>(w.merged));
#endif
    LIQUID_TRACE_MARK(2);
    const int begin = peer * w.local;
    const int first = begin ? ReadGmBypassDCache(ends + begin - 1) : 0;
    const int rows = ReadGmBypassDCache(ends + begin + w.local - 1) - first;
    LIQUID_TRACE_MARK(9);
    const uint64_t sequence = PostPrefix(base, ends, scales, w, peer, first, rows);
    LIQUID_TRACE_MARK(10);
    const bool pull = w.merged && DirectPull(w.rank, peer, w.slots, w.local);
    static_assert(launchExperts == 24 / gmm::headDivisor);
    const int prefixExperts = pull ? launchExperts : w.local / gmm::headDivisor;
    const int stripe = ReadGmBypassDCache(ends + begin + prefixExperts - 1) - first;
    int head = stripe;
    const int e0 = ReadGmBypassDCache(ends + begin) - first;
    const int e1 = pull ? ReadGmBypassDCache(ends + begin + 1) - first - e0 : 0;
    const bool hot =
        pull ? TrimFirstPacket(stripe, e0, e1, stripe - e0 - e1, w.slots) : stripe > w.slots / gmm::headLoadDivisor;
    if (hot) head = e0 < firstRowsPerSource ? e0 : firstRowsPerSource;
    const int target = w.Inbox() + w.rank * w.slots * w.width;
    if (packing) asc_sync_inter_wait(PIPE_S, 1);
    if (!w.merged) {
        MegaMoeUrma::Put(base, w.Inbox() + (16 * w.width + 4 * w.rank) * w.slots, scales + first * 4, rows * 4, peer);
    }
    LIQUID_TRACE_MARK(11);
    MegaMoeUrma::Put(base, target, codes + first * w.width, head * w.width, peer);
    LIQUID_TRACE_MARK(12);
    PublishEpoch(base, w.rank, peer, headSignal);
    LIQUID_TRACE_MARK(13);
    if (pull && hot) {
        // Publish E0's suffix independently of the remaining push range.
        // A receiver may already be reading the next expert over its QP.
        if (e0 > head) {
            PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, expertZeroReady, sequence, target + head * w.width,
                                                      codes + (first + head) * w.width, (e0 - head) * w.width);
        }
        const int readBegin = ReadBegin(stripe, e0, w.slots);
        const int stop = ReadGmBypassDCache(ends + begin + readBegin - 1) - first;
        // Order the middle packet behind a separate E0 suffix. A peer
        // with little E0 traffic can retain the original relaxed posting.
        if (e0 > head || e0 > w.slots / gmm::headLoadDivisor) {
            PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, middleSignal, sequence, target + e0 * w.width,
                                                      codes + (first + e0) * w.width, (stop - e0) * w.width);
        } else {
            PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(base, w, peer, middleSignal, sequence, target + e0 * w.width,
                                                      codes + (first + e0) * w.width, (stop - e0) * w.width);
        }
    } else if (!pull) {
        const int middleEnd = gmm::MiddleExperts(w.local);
        const int middle = ReadGmBypassDCache(ends + begin + middleEnd - 1) - first;
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(base, w, peer, middleSignal, sequence, target + head * w.width,
                                                  codes + (first + head) * w.width, (middle - head) * w.width);
        LIQUID_TRACE_MARK(20);
        const int second = ReadGmBypassDCache(ends + begin + gmm::SecondExperts(w.local) - 1) - first;
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(base, w, peer, secondSignal, sequence, target + middle * w.width,
                                                  codes + (first + middle) * w.width, (second - middle) * w.width);
        LIQUID_TRACE_MARK(30);
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, tailSignal, sequence, target + second * w.width,
                                                  codes + (first + second) * w.width, (rows - second) * w.width);
    }
    LIQUID_TRACE_MARK(14);
#ifdef DEEPEP_LIQUID_TRACE
    if (pull) {
        asc_store_dev(timer.record + 20, static_cast<int64_t>(0));
        asc_store_dev(timer.record + 30, static_cast<int64_t>(0));
    }
    asc_store_dev(timer.record + 33, static_cast<int64_t>(pull ? ReadBegin(stripe, e0, w.slots) : 0));
#endif
    LIQUID_TRACE_MARK(3);
    // In merged mode the MIX prefix owners acquire this header while
    // AIV0 feeds the first five L1 slots. Standalone Map still needs it.
    if (!packing) MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + prefixSignal, sequence);
    LIQUID_TRACE_MARK(4);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 29, static_cast<int64_t>(1));  // per-source gather
    asc_store_dev(timer.record + 15, static_cast<int64_t>(head));
    asc_store_dev(timer.record + 16, static_cast<int64_t>(rows - head));
#endif
}

// Check all dependencies once. A successful probe still needs an S to MTE2 fence.
// 非阻塞检查源卡所需的就绪序号，供当前核选择先搬哪一段。
__aicore__ inline bool SourceReady(__gm__ uint8_t* base, int peer, int signal)
{
    const auto epoch = ReadGmBypassDCache(LocalEpoch(base, peer));
    auto* incoming = base + peer * signalStride;
    const bool priorHead = signal == middleSignal || signal == secondSignal;
    return ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(incoming + signal)) >= epoch &&
           (!priorHead || ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(incoming + headSignal)) >= epoch) &&
           (signal != secondSignal ||
            ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(incoming + middleSignal)) >= epoch);
}

// Each worker acquires a source only when one of its input runs needs it.
// The head signal also covers scales. Middle and second can arrive out
// of order, so a cumulative cut must acquire the preceding ranges too.
// The final SO signal covers the whole queue, including empty ranges.
// 等到依赖的源卡数据全部可读，再让搬运流水读取对应行段。
__aicore__ inline void WaitSource(__gm__ uint8_t* base, int peer, int offset)
{
    const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, peer));
    auto* incoming = base + peer * signalStride;
    if (offset == middleSignal || offset == secondSignal) {
        MegaMoeUrma::WaitStartAtLeast(incoming + headSignal, sequence);
    }
    if (offset == secondSignal) MegaMoeUrma::WaitStartAtLeast(incoming + middleSignal, sequence);
    MegaMoeUrma::WaitStartAtLeast(incoming + offset, sequence);
    SetFlag<HardEvent::S_MTE2>(0);
    WaitFlag<HardEvent::S_MTE2>(0);
}

// The source buffers live through this MIX launch. Only incoming signals
// gate Gather. Retire the outgoing queue while Cube is processing FC2.
// 回收当前核负责的 Dispatch 请求，确保发送缓冲区可以安全复用。
__aicore__ inline void DrainDispatch(Wire w, int owner LIQUID_TRACE_PARAM)
{
#ifdef DEEPEP_LIQUID_TRACE
    auto* record = trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + owner) * TraceSpan::words;
    asc_store_dev(record + 17, asc_get_system_cycle());
#endif
    MegaMoeUrma::Quiet(MegaMoeUrma::PeerForOwner(w.rank, owner));
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(record + 18, asc_get_system_cycle());
#endif
}

// Stage one small peer packet in disjoint UB ranges. Scales can begin
// anywhere within a cache line shared with another sender.
constexpr int shortPacketRows = 8;
constexpr int prefixBytes = (40 + 8) * sizeof(int32_t);
constexpr int packetBytes = prefixBytes + shortPacketRows * (4096 + sizeof(float));

// 将单个报文字段从源地址复制到目标地址，供小包传输逐字段组装。
__aicore__ inline void CopyPacketField(__gm__ uint8_t* remote, __gm__ uint8_t* source,
                                       AscendC::LocalTensor<uint8_t> scratch, uint32_t bytes, int event)
{
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source);
    output.SetGlobalBuffer(remote);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const DataCopyExtParams copy{1U, bytes, 0U, 0U, 0U};
    DataCopyPad(scratch, input, copy, {false, 0U, 0U, 0U});
    SetFlag<HardEvent::MTE2_MTE3>(event);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    DataCopyPad(output, scratch, copy);
}
#endif

// 按对端发送已打包的量化行及比例，根据分发或回传方向选择接收区和通知方式。
extern "C" __global__ __aicore__ void LiquidSend(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ uint8_t* codes,
                                                 __gm__ uint8_t* scales, Wire w, int returning LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    AscendC::InitSocState();
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, get_block_idx());
#ifdef DEEPEP_LIQUID_STATIC
    if (!returning && w.slots > StandaloneSlots(w.local)) {
        PostDispatch(base, ends, codes, scales, w, peer, false LIQUID_TRACE_ARG);
        return;
    }
#endif
    LIQUID_TRACE_SCOPE(returning ? TraceStage::Return : TraceStage::Dispatch, get_block_idx());
#ifdef DEEPEP_LIQUID_STATIC
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, MegaMoeUrma::kSignalCopyBytes + packetBytes);
    auto signal = storage.Get<uint64_t>();
    // Return retires all dispatch readers on this edge. The next return
    // cannot overwrite an active Combine until both peers dispatch again.
    LIQUID_TRACE_MARK(2);
#endif
    if (returning) {
        ends = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
    }
    const int dest = returning ? w.rank : peer;
    const int begin = dest * w.local;
    const int first = begin ? AscendC::ReadGmByPassDCache(ends + begin - 1) : 0;
    const int count = AscendC::ReadGmByPassDCache(ends + begin + w.local - 1) - first;
    const int offset = returning ? w.Return() : w.Inbox();
    const int capacity = returning ? w.slots : 16 * w.slots;
    const int src = returning ? peer * w.slots : first;
    const int dst = returning ? first : w.rank * w.slots;
#ifdef DEEPEP_LIQUID_STATIC
    if (count <= shortPacketRows) {
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 19, static_cast<int64_t>(1));
#endif
        auto* remote = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
        auto packet = storage.Get<uint8_t>()[MegaMoeUrma::kSignalCopyBytes];
        if (!returning) {
            const int start = begin ? (begin - 1) / 8 * 8 : 0;
            CopyPacketField(remote + 4096 + (w.rank * w.Experts() + start) * 4,
                            reinterpret_cast<__gm__ uint8_t*>(ends + start), packet, (begin + w.local - start) * 4, 0);
        }
        if (count) {
            CopyPacketField(remote + offset + dst * w.width, codes + src * w.width, packet[prefixBytes],
                            count * w.width, 1);
            CopyPacketField(remote + offset + capacity * w.width + dst * 4, scales + src * 4,
                            packet[prefixBytes + shortPacketRows * 4096], count * 4, 2);
        }
        LIQUID_TRACE_MARK(3);
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        LIQUID_TRACE_MARK(4);
        PeerHandshake(base, w.rank, peer, signal);
        return;
    }
#endif
    if (!returning) {
#ifdef DEEPEP_LIQUID_STATIC
        // BuildMap and the return sender need only the peer's expert ends
        // and the preceding end. Round the start down to a 32-byte boundary.
        const int start = begin ? (begin - 1) / 8 * 8 : 0;
        MegaMoeUrma::Put(base, 4096 + (w.rank * w.Experts() + start) * 4,
                         reinterpret_cast<__gm__ uint8_t*>(ends + start), (begin + w.local - start) * 4, peer);
#else
        MegaMoeUrma::Put(base, 4096 + w.rank * w.Experts() * 4, reinterpret_cast<__gm__ uint8_t*>(ends),
                         w.Experts() * 4, peer);
#endif
    }
    for (int i = 0; i < count; i += 128) {
        const int n = count - i < 128 ? count - i : 128;
        MegaMoeUrma::Put(base, offset + (dst + i) * w.width, codes + (src + i) * w.width, n * w.width, peer);
        MegaMoeUrma::Put(base, offset + capacity * w.width + (dst + i) * 4, scales + (src + i) * 4, n * 4, peer);
    }
    LIQUID_TRACE_MARK(3);
    if (!returning || count) MegaMoeUrma::Quiet(peer);
    LIQUID_TRACE_MARK(4);
#ifdef DEEPEP_LIQUID_STATIC
    // Publish only after the payload is visible. Even empty edges advance
    // both epochs. Kernel completion joins the 15 incoming edges.
    PeerHandshake(base, w.rank, peer, signal);
#endif
#endif
}
}  // namespace liquid256

// 在调用者的流上发起跨卡握手，协调对称窗口的复用。
extern "C" void liquid_barrier(void* stream, uint8_t* base, int rank)
{
    liquid256::LiquidBarrier<<<1, nullptr, stream>>>(base, rank);
}

// 在当前流提交独立通信内核，按方向传入分发或回传的量化数据。
extern "C" void liquid_send(void* stream, uint8_t* base, int32_t* ends, uint8_t* codes, uint8_t* scales, int rank,
                            int slots, int width, int local, int capacitySlots, int returning LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidSend<<<15, nullptr, stream>>>(base, ends, codes, scales, w, returning LIQUID_TRACE_ARG);
}

namespace liquid256 {
#ifdef DEEPEP_LIQUID_STATIC
// One warp scans the input for each packed position or expert prefix.
// 用 SIMT 线程为小批量 TopK 计算专家分段和每个槽位的打包位置。
template <typename Index, bool saveRows = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteSmall(__gm__ const Index* ids, __gm__ int32_t* inverse,
                                                                    __gm__ int32_t* ends, int experts, int slots,
                                                                    __ubuf__ int32_t* targets)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    constexpr int warps = threads / 32;
    for (int item = Simt::GetBlockIdx() * warps + tid / 32; item < slots + experts; item += blocks * warps) {
        const bool slot = item < slots;
        const Index id = slot ? ids[item] : item - slots;
        const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
        const int limit = slot ? item : slots;
        int count = 0;
        for (int j = lane; j < slots; j += 32) {
            const Index other = ids[j];
            const int dest = other >= 0 && other < experts ? static_cast<int>(other) : experts;
            count += dest < key || (dest == key && j < limit);
        }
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

// Each block owns a contiguous stripe of slots. Count all routes (low 16
// bits) and earlier stripes (high 16 bits) together. At most 4096 slots
// can contribute, so neither half overflows even for a fully masked batch.
constexpr int routeStripe = 80;
constexpr int maxSlots = 512 * 8;
static_assert(maxSlots < (pullBit >> routeBits));
constexpr int maxExperts = 640;
constexpr int stripeUnit = 1 << 16;
constexpr int countMask = stripeUnit - 1;
static_assert(blocks * routeStripe >= maxSlots && maxSlots % threads == 0);
static_assert(maxSlots < stripeUnit / 2);
static_assert(16 * maxSlots <= (1U << routeBits));

// The SIMT prefix scan occupies the first 4 KiB. Keep the VF snapshots
// and the incoming IDs disjoint until all inverse indices are written.
constexpr int countsOffset = 4096;
constexpr int stripeIdsOffset = countsOffset + 2 * maxExperts * sizeof(uint16_t);
constexpr int routeIdsOffset = 8192;
constexpr int mapOffset = 3072;
static_assert((maxExperts + 1 + routeStripe + maxExperts / 32) * sizeof(int32_t) <= mapOffset);
static_assert(stripeIdsOffset + routeStripe * sizeof(uint32_t) <= routeIdsOffset);

#ifdef __DAV_C310_VEC__
// Each match mask selects just the low byte of matching INT32 IDs. Group
// by the upper bits before narrowing so masked IDs never alias valid bins.
// 从一组向量寄存器中提取当前专家区间的计数，累加到局部直方图。
__simd_callee__ inline void CountBank(Reg::RegTensor<uint16_t>& counts, Reg::RegTensor<uint32_t>& bank,
                                      Reg::RegTensor<uint32_t>& keys, uint32_t index, Reg::MaskReg& words)
{
    using namespace AscendC::Reg;
    MaskReg selected;
    Compares<uint32_t, CMPMODE::EQ>(selected, bank, index, words);
    Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::FREQUENCY>(
        counts, reinterpret_cast<RegTensor<uint8_t>&>(keys), selected);
}

// Count both sides of the stripe separately. The boundary is always
// 32-byte aligned, but either side can end part-way through a vector.
// 对融合打包路径的专家编号分组计数，供同一批线程扫描路由位置。
__simd_vf__ inline void MergedRouteCounts(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* counts, uint32_t first,
                                          uint32_t slots)
{
    using namespace AscendC::Reg;
    auto bins = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> bank0, bank1, bank2;
    Duplicate(bank0, uint16_t(0), bins);
    Duplicate(bank1, uint16_t(0), bins);
    Duplicate(bank2, uint16_t(0), bins);
    RegTensor<uint32_t> low;
    Duplicate(low, 127U);
    for (uint32_t start = 0; start < first; start += 64) {
        uint32_t remaining = first - start;
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        LoadAlign(values, ids + start);
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        And(keys, values, low, words);
        CountBank(bank0, bank, keys, 0, words);
        CountBank(bank1, bank, keys, 1, words);
        CountBank(bank2, bank, keys, 2, words);
    }
    StoreAlign(counts + maxExperts, bank0, bins);
    StoreAlign(counts + maxExperts + 128, bank1, bins);
    StoreAlign(counts + maxExperts + 256, bank2, bins);
    for (uint32_t start = first; start < slots; start += 64) {
        uint32_t remaining = slots - start;
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        LoadAlign(values, ids + start);
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        And(keys, values, low, words);
        CountBank(bank0, bank, keys, 0, words);
        CountBank(bank1, bank, keys, 1, words);
        CountBank(bank2, bank, keys, 2, words);
    }
    StoreAlign(counts, bank0, bins);
    StoreAlign(counts + 128, bank1, bins);
    StoreAlign(counts + 256, bank2, bins);
}

// 统计分片内每个专家的命中次数，为大批量路由的前缀扫描准备输入。
__simd_vf__ inline void RouteCounts(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* counts, uint32_t experts, uint32_t slots,
                                    uint32_t first)
{
    using namespace AscendC::Reg;
    auto bins = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> bank0, bank1, bank2, bank3, bank4;
    Duplicate(bank0, uint16_t(0), bins);
    Duplicate(bank1, uint16_t(0), bins);
    Duplicate(bank2, uint16_t(0), bins);
    Duplicate(bank3, uint16_t(0), bins);
    Duplicate(bank4, uint16_t(0), bins);
    RegTensor<uint32_t> low;
    Duplicate(low, 127U);
    for (uint32_t start = 0; start < slots; start += 64) {
        uint32_t remaining = slots - start;
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        LoadAlign(values, ids + start);
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        And(keys, values, low, words);
        CountBank(bank0, bank, keys, 0, words);
        CountBank(bank1, bank, keys, 1, words);
        CountBank(bank2, bank, keys, 2, words);
        if (experts == 640) {
            CountBank(bank3, bank, keys, 3, words);
            CountBank(bank4, bank, keys, 4, words);
        }
        // Snapshot the counts just before the stripe's first vector.
        if (start + 64 == first) {
            StoreAlign(counts + maxExperts, bank0, bins);
            StoreAlign(counts + maxExperts + 128, bank1, bins);
            StoreAlign(counts + maxExperts + 256, bank2, bins);
            StoreAlign(counts + maxExperts + 384, bank3, bins);
            StoreAlign(counts + maxExperts + 512, bank4, bins);
        }
    }
    StoreAlign(counts, bank0, bins);
    StoreAlign(counts + 128, bank1, bins);
    StoreAlign(counts + 256, bank2, bins);
    StoreAlign(counts + 384, bank3, bins);
    StoreAlign(counts + 512, bank4, bins);
}
#endif

// 扫描分片直方图，生成专家行边界、槽位映射和随包发送的比例。
__simt_vf__ __aicore__ LAUNCH_BOUND(384) inline void ScanMergedStripe(__gm__ int32_t* inverse, __gm__ int32_t* ends,
                                                                      __ubuf__ int32_t* starts,
                                                                      __ubuf__ uint16_t* counts, __gm__ int32_t* scales,
                                                                      __ubuf__ const int32_t* rowScales, int stripe,
                                                                      int slots)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int block = Simt::GetBlockIdx();
    const int first = block * stripe;
    // The starts table, twelve totals, twelve valid counts and stripe keys
    // must fit before the per-block destinations in the first 8 KiB of UB.
    static_assert((384 + 12 + 12 + routeStripe) * sizeof(int32_t) <= mapOffset);
    auto* bins = starts + 384;
    auto* valid = bins + 12;
    auto* keys = valid + 12;
    if (tid < stripe) {
        const int id = first + tid < slots ? reinterpret_cast<__ubuf__ const int32_t*>(stripeIdsOffset)[tid] : -1;
        keys[tid] = static_cast<unsigned>(id) < 384 ? id : 384;
    }
    const int n = counts[tid];
    const int prior = block ? counts[maxExperts + tid] : 0;
    const int validCount = Simt::WarpReduceAddSync(prior);
    int prefix = n;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int prev = Simt::WarpShflUpSync(prefix, delta);
        if (lane >= delta) prefix += prev;
    }
    starts[tid] = prefix - n + prior;
    if (lane == 31) {
        bins[warp] = prefix;
        valid[warp] = validCount;
    }
    Simt::ThreadBarrier();
    int before = lane < 12 ? bins[lane] : 0;
    const int validBefore = Simt::WarpReduceAddSync(lane < 12 ? valid[lane] : 0);
#pragma unroll
    for (int delta = 1; delta < 12; delta *= 2) {
        const int prev = Simt::WarpShflUpSync(before, delta);
        if (lane >= delta) before += prev;
    }
    if (block == warp) {
        const int earlier = Simt::WarpShflSync(before, warp ? warp - 1 : 0);
        const int end = (warp ? earlier : 0) + prefix;
        ends[tid] = end;
        // starts[] includes each stripe's previous hits. Subtract them to
        // recover the same global packet origin in both contributing warps.
        const int peer = tid / 24;
        const int base = peer * 24;
        const int chunk = base / 32;
        const int left = Simt::WarpShflSync(before, chunk ? chunk - 1 : 0);
        const int origin = (chunk ? left : 0) + starts[base] - (block ? counts[maxExperts + base] : 0);
        auto* header = scales + origin + 32 * peer;
        const int column = tid - base;
        if (column < 8) header[column] = column == 7 ? origin : 0;
        header[column + 8] = end;
    }
    if (tid >= stripe * 4) return;
    // Four lanes count equal keys before i. Preserve the input order
    // even for repeated experts and move masked slots behind valid rows.
    const int i = tid / 4;
    const int key = keys[i];
    const int sublane = tid % 4;
    int ordinal = 0;
#pragma unroll
    for (int j = 0; j < routeStripe; j += 4) {
        ordinal += (j + sublane < i) && (keys[j + sublane] == key);
    }
    ordinal += Simt::WarpShflDownSync(ordinal, 2);
    ordinal += Simt::WarpShflDownSync(ordinal, 1);
    const int bin = key / 32;
    const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
    const int start = (bin ? earlier : 0) + (key == 384 ? first - validBefore : starts[key]);
    if (!sublane && first + i < slots) {
        const int row = start + ordinal;
        inverse[first + i] = row;
        starts[mapOffset / sizeof(int32_t) + i] = key == 384 ? slots : row;
        if (key < 384) scales[row + 32 * (key / 24 + 1)] = rowScales[(i / 8) * 8];
    }
}

// 合并各分片的专家计数，将原始 TopK 槽位映射为按专家排列的行号。
template <typename Index, int stripe = routeStripe, bool saveRows = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteLarge(__gm__ const Index* ids, __gm__ int32_t* inverse,
                                                                    __gm__ int32_t* ends, __ubuf__ int32_t* histogram,
                                                                    int experts, int slots, __ubuf__ uint16_t* counts)
{
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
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
        // Masked slots follow all valid keys in their original order.
        if (!tid) histogram[experts] = first < slots ? aligned * stripeUnit : 0;
        Simt::ThreadBarrier();
        const int validInWarp = Simt::WarpReduceAddSync(earlierValid);
        if (!lane && validInWarp) Simt::AtomicAdd(histogram + experts, -validInWarp * stripeUnit);
        // Complete the partial vector preceding this stripe.
        const int j = aligned + tid;
        if (j < slots && j < first + stripe) {
            const Index id = ids[j];
            const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
            if (j < first)
                Simt::AtomicAdd(histogram + key, stripeUnit);
            else
                keys[j - first] = key;
        }
    } else {
        for (int e = tid; e <= experts; e += threads) histogram[e] = 0;
        Simt::ThreadBarrier();
        // Issue independent GM reads before the histogram's serial UB atomics.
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
            const int key = id >= 0 && id < experts ? static_cast<int>(id) : experts;
            Simt::AtomicAdd(histogram + key, j < first ? stripeUnit + 1 : 1);
            if (j >= first && j < first + stripe) keys[j - first] = key;
        }
    }
    Simt::ThreadBarrier();
    // Each warp scans a 32-expert bin. Keep the earlier-stripe count in
    // the upper half while replacing the lower half with an inclusive sum.
    constexpr int warps = threads / 32;
    auto* bins = keys + stripe;
    const int binCount = experts / 32;
    for (int bin = warp; bin < binCount; bin += warps) {
        const int e = bin * 32 + lane;
        const int value = histogram[e];
        int prefix = value & countMask;
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            const int prev = Simt::WarpShflUpSync(prefix, delta);
            if (lane >= delta) prefix += prev;
        }
        histogram[e] = (value & ~countMask) | prefix;
        if (lane == 31) bins[bin] = prefix;
    }
    Simt::ThreadBarrier();
    int before = lane < binCount ? bins[lane] : 0;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int prev = Simt::WarpShflUpSync(before, delta);
        if (lane >= delta) before += prev;
    }
    for (int bin = Simt::GetBlockIdx() * warps + warp; bin < binCount; bin += blocks * warps) {
        const int e = bin * 32 + lane;
        const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
        ends[e] = (bin ? earlier : 0) + (histogram[e] & countMask);
    }
    for (int i = warp; i < stripe && first + i < slots; i += warps) {
        const int key = keys[i];
        const int bin = key / 32;
        const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
        const int start = (bin ? earlier : 0) + (key % 32 ? histogram[key - 1] & countMask : 0);
        int count = 0;
        for (int j = lane; j < i; j += 32) count += keys[j] == key;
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
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Route, get_block_idx());
    if (slots <= shortSlots) {
        __ubuf__ int32_t* unused = nullptr;
        Simt::VF_CALL<RouteSmall<Index>>(Simt::Dim3{threads}, ids, inverse, ends, experts, slots, unused);
    } else {
        auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
        __ubuf__ uint16_t* counts = nullptr;
        if constexpr (sizeof(Index) == 4) {
            if (slots >= 2048) {
                InitSocState();
                LocalTensor<uint32_t> data(TPosition::VECCALC, routeIdsOffset, maxSlots);
                GlobalTensor<uint32_t> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
                DataCopy(data, source, slots);
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
                RouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, experts, slots,
                            get_block_idx() * routeStripe / 64 * 64);
                PipeBarrier<PIPE_V>();
            }
        }
        Simt::VF_CALL<RouteLarge<Index>>(Simt::Dim3{threads}, ids, inverse, ends, histogram, experts, slots, counts);
    }
#endif
}

// 为当前批次提交路由建表内核，供后续按专家打包。
extern "C" void liquid_route(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends, int experts, int slots,
                             int bytes LIQUID_TRACE_HOST_PARAM)
{
    if (bytes == 8) {
        LiquidRoute<int64_t><<<blocks, nullptr, stream>>>(reinterpret_cast<int64_t*>(ids), inverse, ends, experts,
                                                          slots LIQUID_TRACE_ARG);
    } else {
        LiquidRoute<int32_t><<<blocks, nullptr, stream>>>(ids, inverse, ends, experts, slots LIQUID_TRACE_ARG);
    }
}

// Both hidden widths fit four 256-word stripes. Issue the row loads before
// stores, including the partial fourth stripe for H=3840.
// 在线程间分摊一行量化激活的复制，避免逐字节搬运。
__simt_callee__ inline void CopyToken(__gm__ const uint32_t* src, __gm__ uint32_t* dst, int words)
{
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

// Both ends of the exchange use the same original-slot to packed-row map.
// 根据路由槽位的目标行号同步排列 INT8 激活与 FP32 比例。
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void PackDispatch(
    __gm__ const uint32_t* q, __gm__ const float* scale, __gm__ const int32_t* inverse, __gm__ const int32_t* ends,
    __gm__ uint32_t* packed, __gm__ float* packedScale, int experts, int slots, int words)
{
    const int block = Simt::GetBlockIdx();
    const int tid = Simt::GetThreadIdx<0>();
    const int valid = ends[experts - 1];
    if (slots <= shortSlots) {
        // Split short batches across columns for more concurrent loads.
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
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Pack, get_block_idx());
    Simt::VF_CALL<PackDispatch>(Simt::Dim3{threads}, q, scale, inverse, ends, packed, packedScale, experts, slots,
                                width / 4);
#endif
}

// 在当前流提交独立打包步骤，复用已生成的路由映射。
extern "C" void liquid_pack_dispatch(void* stream, uint32_t* q, float* scale, int32_t* inverse, int32_t* ends,
                                     uint32_t* packed, float* packedScale, int experts, int slots,
                                     int width LIQUID_TRACE_HOST_PARAM)
{
    LiquidPackDispatch<<<blocks, nullptr, stream>>>(q, scale, inverse, ends, packed, packedScale, experts, slots,
                                                    width LIQUID_TRACE_ARG);
}

namespace row_quant {
#ifdef __DAV_C310_VEC__
// 对单行 BF16 激活应用通道平滑系数，计算量化所需的行峰值。
__simd_vf__ inline void SmoothRow(__ubuf__ bfloat16_t* x, __ubuf__ float* smooth, __ubuf__ float* values,
                                  __ubuf__ int8_t* codes, uint16_t vectors)
{
    auto mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> maximum;
    Duplicate(maximum, 1.0e-12f);
    for (uint16_t i = 0; i < vectors; ++i) {
        RegTensor<bfloat16_t> input;
        RegTensor<float> value, multiplier, magnitude;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(input, x + i * 64);
        LoadAlign(multiplier, smooth + i * 64);
        Cast<float, bfloat16_t, fromBf16>(value, input, mask);
        Mul(value, value, multiplier, mask);
        StoreAlign(values + i * 64, value, mask);
        Abs(magnitude, value, mask);
        Max(maximum, maximum, magnitude, mask);
    }
    Encode(values, codes, reinterpret_cast<__ubuf__ float*>(codes + vectors * 64), maximum, mask, vectors);
}
#endif

// Each AIV computes the inverse for a whole number of tokens and retains
// the destinations in its own UB. The packer only reads this local stripe.
// 在分片内完成路由计数、前缀扫描和激活打包。
// 已有 INT8 输入时直接复用行比例，融合发送时允许先发布表头。
template <typename Input>
__schedmode__(1) __global__ __aicore__
    void LiquidRoutePack(__gm__ int32_t* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ Input* x,
                         __gm__ float* smooth, __gm__ int8_t* packed, __gm__ float* packedScale, int experts, int slots,
                         int width, __gm__ uint8_t* base, int rank LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int block = get_block_idx();
    // The merged path has at least 15 active stripes, covering all 12 header writers.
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
    LocalTensor<int32_t> targets(TPosition::VECCALC, mapOffset, routeStripe);
    LocalTensor<uint32_t> data(TPosition::VECCALC, routeIdsOffset, maxSlots);
    LocalTensor<float> factors(TPosition::VECCALC, smoothOffset, width);
    GlobalTensor<uint32_t> source;
    GlobalTensor<Input> input;
    GlobalTensor<float> multipliers, scales;
    GlobalTensor<int8_t> codes;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
    input.SetGlobalBuffer(x);
    multipliers.SetGlobalBuffer(smooth);
    codes.SetGlobalBuffer(packed);
    scales.SetGlobalBuffer(packedScale);
    const int stop = first + stripe < slots ? first + stripe : slots;
    const int tokens = first < stop ? (stop - first) / 8 : 0;
    constexpr bool prequantized = sizeof(Input) == 1;
    // The SIMT scan also writes the FP32 scale bits. All SIMT accesses
    // must stay in the low 8 KiB of UB, below the original input IDs.
    constexpr int scaleOffset = 3584;
    static_assert(mapOffset + routeStripe * sizeof(int32_t) <= scaleOffset);
    static_assert(scaleOffset + routeStripe * sizeof(int32_t) <= countsOffset);
    static_assert(scaleOffset + routeStripe * sizeof(float) <= 248 * 1024);
    if constexpr (prequantized) {
        // All rows in this stripe fit in UB. Load each token once while routing.
        if (tokens) {
            LocalTensor<int8_t> rows(TPosition::VECCALC, inputOffset, tokens * width);
            LocalTensor<float> rowScales(TPosition::VECCALC, scaleOffset, routeStripe);
            DataCopyPad(rowScales, multipliers[first / 8], {static_cast<uint16_t>(tokens), 4U, 0U, 0U, 0U},
                        {false, 0U, 0U, 0.0f});
            if (base) {
                // Route needs the scale and IDs only. Start its histogram
                // while MTE2 is still loading the INT8 rows for Pack.
                // Route counting uses the vector pipe while MTE2 loads the
                // activation stripe, overlapping metadata work with input IO.
                LocalTensor<uint32_t> inputKeys(TPosition::VECCALC, stripeIdsOffset, routeStripe);
                DataCopy(inputKeys, source[first], tokens * 8);
                DataCopy(data, source, slots);
                SetFlag<HardEvent::MTE2_V>(0);
            }
            DataCopy(rows, input[first / 8 * width], tokens * width);
            SetFlag<HardEvent::MTE2_MTE3>(0);
        }
    }
    {
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 2, static_cast<int64_t>(tokens));
        asc_store_dev(timer.record + 3, static_cast<int64_t>(stripe));
#endif
        if (shortRoute) {
            // Eight warps compute one token's packed positions. Other
            // blocks build the expert ends while this block packs the row.
            static_assert(threads / 32 == 8);
            if constexpr (!prequantized) {
                if (tokens) {
                    LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset, width);
                    DataCopy(factors, multipliers, width);
                    DataCopy(row, input[block * width], width);
                    SetFlag<HardEvent::MTE2_V>(1);
                }
            }
            Simt::VF_CALL<RouteSmall<int32_t, true>>(Simt::Dim3{threads}, ids, inverse, ends, experts, slots,
                                                     reinterpret_cast<__ubuf__ int32_t*>(targets.GetPhyAddr()));
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        } else if (tokens) {
            if (!base || !prequantized) {
                DataCopy(data, source, slots);
                SetFlag<HardEvent::MTE2_V>(0);
            }
            // MTE2 loads the shared coefficients and first two BF16 rows
            // while the vector pipe counts routes and assigns destinations.
            if constexpr (!prequantized) {
                DataCopy(factors, multipliers, width);
                for (int i = 0; i < 2 && i < tokens; ++i) {
                    LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset + i * inputBytes, width);
                    DataCopy(row, input[(first / 8 + i) * width], width);
                    SetFlag<HardEvent::MTE2_V>(i + 1);
                }
            }
            WaitFlag<HardEvent::MTE2_V>(0);
            auto* counts = reinterpret_cast<__ubuf__ uint16_t*>(countsOffset);
            if (base) {
                MergedRouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, first, slots);
            } else {
                RouteCounts(reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr()), counts, experts, slots,
                            first / 64 * 64);
            }
            PipeBarrier<PIPE_V>();
            auto* histogram = reinterpret_cast<__ubuf__ int32_t*>(0);
            if (base) {
                Simt::VF_CALL<ScanMergedStripe>(Simt::Dim3{384}, inverse, ends, histogram, counts,
                                                reinterpret_cast<__gm__ int32_t*>(packedScale),
                                                reinterpret_cast<__ubuf__ const int32_t*>(scaleOffset), stripe, slots);
            } else if (stripe == 32) {
                Simt::VF_CALL<RouteLarge<int32_t, 32, true>>(Simt::Dim3{threads}, ids, inverse, ends, histogram,
                                                             experts, slots, counts);
            } else if (stripe == 64) {
                Simt::VF_CALL<RouteLarge<int32_t, 64, true>>(Simt::Dim3{threads}, ids, inverse, ends, histogram,
                                                             experts, slots, counts);
            } else {
                Simt::VF_CALL<RouteLarge<int32_t, routeStripe, true>>(Simt::Dim3{threads}, ids, inverse, ends,
                                                                      histogram, experts, slots, counts);
            }
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }
    }
    // Even an empty stripe owns its synchronization events and possibly a peer QP.
    if (!tokens && !base) {
        LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
        return;
    }
    if constexpr (prequantized) {
        if (base) asc_sync_inter_arrive(PIPE_V, 0);
        {
            LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
            LocalTensor<int8_t> rows(TPosition::VECCALC, inputOffset, tokens * width);
            LocalTensor<float> rowScales(TPosition::VECCALC, scaleOffset, routeStripe);
            if (tokens) WaitFlag<HardEvent::MTE2_MTE3>(0);
            for (int i = 0; i < tokens; ++i) {
#pragma unroll
                for (int slot = 0; slot < 8; ++slot) {
                    const int target = targets.GetValue(i * 8 + slot);
                    if (target >= slots) continue;
                    DataCopy(codes[target * width], rows[i * width], width);
                    if (!base) DataCopyPad(scales[target], rowScales[i * 8], {1U, 4U, 0U, 0U, 0U});
                }
            }
        }
        if (base) {
            asc_sync_inter_arrive(PIPE_MTE3, 1);
            asc_sync_inter_wait(PIPE_S, 0);
            // Each active AIV owns one peer edge. PostDispatch publishes the
            // bounded prefix and its ready epoch. The receiver can GET later
            // ranges only after the matching epoch says those bytes are live.
            const int owner = (block + 1) % blocks;
            if (owner < 15) {
                const Wire wire{rank, slots, width, experts / 16, slots, 1};
                const int peer = MegaMoeUrma::PeerForOwner(rank, owner);
                PostDispatch(base, ends, reinterpret_cast<__gm__ uint8_t*>(packed),
                             reinterpret_cast<__gm__ uint8_t*>(packedScale), wire, peer, true LIQUID_TRACE_ARG);
            } else {
                asc_sync_inter_wait(PIPE_S, 1);
            }
        }
    } else {
        LIQUID_TRACE_SCOPE(TraceStage::Pack, block);
        for (int bank = 0; bank < 2; ++bank) SetFlag<HardEvent::MTE3_V>(bank);
        for (int i = 0; i < tokens; ++i) {
            const int bank = i % 2;
            LocalTensor<bfloat16_t> row(TPosition::VECCALC, inputOffset + bank * inputBytes, width);
            LocalTensor<int8_t> out(TPosition::VECCALC, outputOffset + bank * outputBytes, width + 32);
            WaitFlag<HardEvent::MTE2_V>(bank + 1);
            WaitFlag<HardEvent::MTE3_V>(bank);
            SmoothRow(reinterpret_cast<__ubuf__ bfloat16_t*>(row.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ float*>(valueOffset),
                      reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()), width / 64);
            if (i + 2 < tokens) {
                SetFlag<HardEvent::V_MTE2>(bank);
                WaitFlag<HardEvent::V_MTE2>(bank);
                DataCopy(row, input[(first / 8 + i + 2) * width], width);
                SetFlag<HardEvent::MTE2_V>(bank + 1);
            }
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            for (int slot = 0; slot < 8; ++slot) {
                const int target = targets.GetValue(i * 8 + slot);
                if (target >= slots) continue;
                DataCopy(codes[target * width], out, width);
                DataCopyPad(scales[target], out[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        for (int bank = 0; bank < 2; ++bank) WaitFlag<HardEvent::MTE3_V>(bank);
    }
#endif
}

// BF16 input is smoothed, quantized, routed, and packed in one device task.
// The INT8 entry below skips input quantization and accepts caller scales.
extern "C" void liquid_route_pack(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends, bfloat16_t* x,
                                  float* smooth, int8_t* packed, float* packedScale, int experts, int slots,
                                  int width LIQUID_TRACE_HOST_PARAM)
{
    LiquidRoutePack<bfloat16_t><<<blocks, nullptr, stream>>>(ids, inverse, ends, x, smooth, packed, packedScale,
                                                             experts, slots, width, nullptr, 0 LIQUID_TRACE_ARG);
}

// 将调用方已量化的 INT8 激活及逐 token 比例接入融合路由流程。
// With a symmetric base address, this task also publishes the route metadata
// and first dispatch data consumed by the receiver's staged GET pipeline.
extern "C" void liquid_route_pack_int8(void* stream, int32_t* ids, int32_t* inverse, int32_t* ends, int8_t* x,
                                       float* scales, int8_t* packed, float* packedScale, int experts, int slots,
                                       int width, uint8_t* base, int rank LIQUID_TRACE_HOST_PARAM)
{
    LiquidRoutePack<int8_t><<<blocks, nullptr, stream>>>(ids, inverse, ends, x, scales, packed, packedScale, experts,
                                                         slots, width, base, rank LIQUID_TRACE_ARG);
}

// The layer shares one Smooth vector. Quantize once per token and fan out
// the same UB row and FP32 scale directly into all valid expert segments.
// 每个 token 只做一次平滑量化，再按路由把结果写入各命中专家的发送区。
extern "C" __global__ __aicore__ void LiquidSmoothDispatch(__gm__ bfloat16_t* x, __gm__ float* smooth,
                                                           __gm__ int32_t* inverse, __gm__ int32_t* ends,
                                                           __gm__ int8_t* packed, __gm__ float* packedScale,
                                                           int experts, int slots, int width LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Pack, GetBlockIdx());
    const int first = GetBlockIdx();
    const int stride = GetBlockNum();
    const int tokens = slots / 8;
    const int valid = ends[experts - 1];
    if (first >= tokens || valid == 0) return;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, width * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, width + 32);
    pipe.InitBuffer(scratch, 2 * width * sizeof(float));
    GlobalTensor<bfloat16_t> gX;
    GlobalTensor<float> gSmooth, gScales;
    GlobalTensor<int8_t> gCodes;
    gX.SetGlobalBuffer(x);
    gSmooth.SetGlobalBuffer(smooth);
    gCodes.SetGlobalBuffer(packed);
    gScales.SetGlobalBuffer(packedScale);
    auto scratchRow = scratch.Get<float>();
    auto* values = reinterpret_cast<__ubuf__ float*>(scratchRow.GetPhyAddr());
    DataCopy(scratchRow[width], gSmooth, width);
    auto initial = inputs.AllocTensor<bfloat16_t>();
    DataCopy(initial, gX[first * width], width);
    inputs.EnQue(initial);
    for (int token = first; token < tokens; token += stride) {
        if (token + stride < tokens) {
            auto next = inputs.AllocTensor<bfloat16_t>();
            DataCopy(next, gX[(token + stride) * width], width);
            inputs.EnQue(next);
        }
        auto data = inputs.DeQue<bfloat16_t>();
        auto out = outputs.AllocTensor<int8_t>();
        SmoothRow(reinterpret_cast<__ubuf__ bfloat16_t*>(data.GetPhyAddr()), values + width, values,
                  reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()), width / 64);
        inputs.FreeTensor(data);
        outputs.EnQue(out);
        auto ready = outputs.DeQue<int8_t>();
        for (int slot = token * 8; slot < token * 8 + 8; ++slot) {
            const int target = inverse[slot];
            if (target >= valid) continue;
            DataCopy(gCodes[target * width], ready, width);
            DataCopyPad(gScales[target], ready[width].ReinterpretCast<float>(), {1U, 4U, 0U, 0U, 0U});
        }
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
    row_quant::LiquidSmoothDispatch<<<blocks, nullptr, stream>>>(x, smooth, inverse, ends, packed, packedScale, experts,
                                                                 slots, width LIQUID_TRACE_ARG);
}
#endif

// For each (expert, source), assign the intersection of its source-major
// wire interval and its expert-major GMM interval. Only valid rows get a map.
// 根据各源卡的专家前缀构造本地 GMM 行号和回传地址，标记由 GET 直接填充的行。
template <bool gather, int writers = blocks>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void BuildMap(
    __gm__ int32_t* summaries, __gm__ int32_t* selfEnds, __gm__ int64_t* groupEnds, __gm__ int32_t* index,
    __gm__ int32_t* expertId, __gm__ int32_t* stats, int rank, int slots, int local, __gm__ uint32_t* wireQ,
    __gm__ float* wireS, __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ uint32_t* dstQ, __gm__ float* dstS,
    int width, int merged, int writer, int extraExpert)
{
    const int lane = Simt::GetThreadIdx<0>() % 32;
    const int experts = local * 16;
    const int base = rank * local;
    const int stride = merged ? slots + 32 : experts;
    for (int pair = writer * 8 + Simt::GetThreadIdx<0>() / 32; pair < local * 16; pair += writers * 8) {
        // Distribute the sixteen sources of a hot expert across blocks.
        const int e = gather ? pair % local : pair / 16;
        // Place each local prefix first so FIX can write it directly.
        // Both E0 head and tail use the same source permutation.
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
        const int row = Simt::WarpReduceAddSync(part);
#ifdef DEEPEP_LIQUID_STATIC
        // At slot == 0, part spans [0, e) on each source. If any remote
        // sender shortened its stripe, only expert 0 is safe to gather.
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
            const int anyTrimmed = Simt::WarpReduceAddSync(static_cast<int>(trimmed));
            const bool shorter = lane < 16 && lane != rank && ReadBegin(part, e0, slots) <= skewPush;
            const auto hasLocalPrologue = Simt::WarpReduceAddSync(static_cast<int>(merged && (wasTrimmed || shorter)));
            const int firstExpert = e0 < firstRowsPerSource ? e0 : firstRowsPerSource;
            const int ready = anyTrimmed ? Simt::WarpReduceAddSync(firstExpert) : row;
            if (lane == 0) {
                const int head = hasLocalPrologue ? ready | gmm::singleExpertStreamDisabled : ready;
                // The epilogue needs the same local-first permutation at
                // an intra-expert cut. Zero in the high word means no change.
                groupEnds[local] = (static_cast<int64_t>(extraExpert + 1) << 32) | head;
            }
        }
#endif
        auto* ends = src == rank ? selfEnds : summaries + (src - (merged && src > rank)) * stride;
        const int first = base + e ? ends[base + e - 1] : 0;
        const int count = ends[base + e] - first;
        const int sendBase = base ? ends[base - 1] : 0;
#ifdef DEEPEP_LIQUID_STATIC
        // Merged remote prefixes live in the scale packet. The vacated
        // prefix area stores 16 exclusive source-row ends per expert.
        if (merged && lane == 0) {
            auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(wireQ) - 16 * experts;
            // For the first three experts, preserve local-first order for
            // Return and GET. Later experts always use the physical slot.
            rowEnds[16 * e + (e == extraExpert ? src : slot)] = row + count;
        }
#endif
        if (slot == 15) {
            if (lane == 0) groupEnds[e] = row + count;
            // One warp per expert already sees all 16 source prefixes.
            if (stats != nullptr) {
                int received = 0;
                if (lane < 16) {
                    auto* source = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
                    received = source[base + e] - (base + e ? source[base + e - 1] : 0);
                }
                const int total = Simt::WarpReduceAddSync(received);
                if (lane == 0) stats[e] = static_cast<uint32_t>(stats[e]) + total;
            }
        }
        int headRow = row;
        int tailRow = row;
#ifdef DEEPEP_LIQUID_STATIC
        const bool splitHead = e == 0 && slots > StandaloneSlots(local);
        if (splitHead) {
            // Keep each source in wire order but group the initial rows of
            // every source together, so Cube can start before the hot tail.
            int n = 0;
            if (lane < 16) {
                auto* source = lane == rank ? selfEnds : summaries + (lane - (merged && lane > rank)) * stride;
                n = source[base] - (base ? source[base - 1] : 0);
            }
            const int head = n < firstRowsPerSource ? n : firstRowsPerSource;
            headRow = Simt::WarpReduceAddSync(laneSlot < slot ? head : 0);
            const int ownHead = count < firstRowsPerSource ? count : firstRowsPerSource;
            tailRow = row + Simt::WarpReduceAddSync(head) - headRow - ownHead;
        }
        const int stripe = merged ? ends[base + launchExperts - 1] - sendBase : 0;
        const int e0 = merged ? ends[base] - sendBase : 0;
        const bool pull = merged && rank != src && e >= ReadBegin(stripe, e0, slots);
#endif
        for (int i = lane; i < count; i += 32) {
            const int target = (i < firstRowsPerSource ? headRow : tailRow) + i;
            int route = src * slots + first - sendBase + i;
#ifdef DEEPEP_LIQUID_STATIC
            // Bits 16..29 count consecutive source rows. Bit 30 selects
            // the direct GET path. Expert zero may have two disjoint runs.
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
            // The warp already knows both offsets. Read directly from the
            // source stripe without waiting for the other map writers.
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

// Standalone Map entry. The fused large-batch path performs equivalent map
// work inside the MIX kernel, so this launch is used only by other branches.
// 分配建表工作并生成专家分组边界，供投影内核按本卡接收量调度。
extern "C" __global__ __aicore__ void LiquidMap(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ int64_t* groups,
                                                __gm__ int32_t* index, __gm__ int32_t* expert, __gm__ int32_t* stats,
                                                __gm__ uint32_t* localQ, __gm__ float* localS, __gm__ uint32_t* dstQ,
                                                __gm__ float* dstS, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Map, get_block_idx());
    auto* summaries = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
    auto* scale = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
    if (w.merged) {
        // Columns [7,31] hold the preceding end and the 24 local ends.
        summaries = reinterpret_cast<__gm__ int32_t*>(scale) + 8 - w.rank * w.local;
        scale += 32;
    }
    if (dstQ && !w.merged) {
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 2, static_cast<int64_t>(1));
#endif
        Simt::VF_CALL<BuildMap<true>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats, w.rank,
                                      w.slots, w.local, q, scale, localQ, localS, dstQ, dstS, w.width, w.merged,
                                      get_block_idx(), -1);
    } else {
        Simt::VF_CALL<BuildMap<false>>(Simt::Dim3{threads}, summaries, ends, groups, index, expert, stats, w.rank,
                                       w.slots, w.local, q, scale, localQ, localS, dstQ, dstS, w.width, w.merged,
                                       get_block_idx(), -1);
    }
#endif
}

// Gather into GMM order, scatter back to the original source segments, then
// restore the local TopK slot order. Q and scale always share the same index.
enum Move { Gather, Scatter, Unpack };
#if defined(DEEPEP_LIQUID_STATIC) && defined(__DAV_C310_VEC__)
// The map is expert-major, with consecutive rows from the same source.
// Coalesce runs inside an eight-row stripe without crossing a source boundary.
// 合并同一源卡的连续行，先搬运已经就绪的区间，并跳过直接拉到目标位置的行。
__aicore__ inline void GatherRuns(__gm__ uint32_t* wireQ, __gm__ float* wireS, __gm__ uint32_t* localQ,
                                  __gm__ float* localS, __gm__ uint32_t* dstQ, __gm__ float* dstS, __gm__ int32_t* ends,
                                  __gm__ int32_t* index, Wire w, int firstRow, int rows, int worker, int workers,
                                  __gm__ uint8_t* base, int signal, int segment LIQUID_TRACE_PARAM)
{
#ifdef DEEPEP_LIQUID_TRACE
    // Gather words 8..191 hold four counts and 15 (peer, begin, end) triples per segment.
    auto* waits = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words + 8 +
                  segment * 46;
    int acquired = 0;
#endif
    constexpr int rowsPerStripe = 8;
    constexpr int banks = 4;
    constexpr int bankBytes = rowsPerStripe * (4096 + sizeof(float));
    static_assert(banks * bankBytes <= 248 * 1024);
    InitSocState();
    // One MTE2 burst for the route interval, including runs from multiple sources.
    constexpr int planBytes = 248 * 1024 - banks * bankBytes;
    const int entries = rows - firstRow;
    const bool cachedPlan = entries > 0 && entries <= planBytes / sizeof(int32_t);
    LocalTensor<int32_t> plan(TPosition::VECCALC, banks * bankBytes, planBytes / sizeof(int32_t));
    if (cachedPlan) {
        GlobalTensor<int32_t> indices;
        indices.SetGlobalBuffer(index);
        DataCopyPad(plan, indices[firstRow], {1U, static_cast<uint32_t>(entries * sizeof(int32_t)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0});
        SetFlag<HardEvent::MTE2_S>(1);
    }
    uint32_t ready = 1U << w.rank;
    const int localBegin = w.rank * w.slots;
    const int first = w.rank ? ends[w.rank * w.local - 1] : 0;
    GlobalTensor<uint32_t> codesOut;
    GlobalTensor<float> scalesOut;
    codesOut.SetGlobalBuffer(dstQ);
    scalesOut.SetGlobalBuffer(dstS);
    for (int bank = 0; bank < banks; ++bank) SetFlag<HardEvent::MTE3_MTE2>(bank);
    if (cachedPlan) WaitFlag<HardEvent::MTE2_S>(1);
    int bank = 0;
    // Keep ownership stable, moving an unready source to the next turn.
    // Probe every source without blocking first so ready peers can fill the
    // four MTE banks. A hard wait is used only on the final pass, when no
    // other source can make progress.
    uint32_t active = 0xffffU;
    while (active) {
        uint32_t pending = 0;
        const bool finalPass = (active & (active - 1)) == 0;
        for (int start = firstRow + worker * rowsPerStripe; start < rows; start += workers * rowsPerStripe) {
            const int stop = start + rowsPerStripe < rows ? start + rowsPerStripe : rows;
            for (int row = start; row < stop;) {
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
                    int required = RequiredSignal(w, peer, signal);
                    if (signal == expertZeroReady) {
                        // A source exceeding the cap always posted the extra
                        // E0 epoch. Smaller sources fit entirely in the head.
                        static_assert(firstRowsPerSource >= maxSlots / gmm::headLoadDivisor);
                        auto* table = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8;
                        const int before = w.rank ? ReadGmBypassDCache(table - 1) : 0;
                        const int rowsE0 = ReadGmBypassDCache(table) - before;
                        required = rowsE0 > firstRowsPerSource ? expertZeroReady : headSignal;
                    }
                    // Defer this peer while other peers have ready rows.
                    // SourceReady is only a probe; WaitSource is the blocking
                    // acquire that also fences remote writes before MTE2.
                    if (!finalPass && !SourceReady(base, peer, required)) {
                        pending |= bit;
                        row += count;
                        continue;
                    }
#ifdef DEEPEP_LIQUID_TRACE
                    auto* entry = waits + 1 + 3 * acquired++;
                    asc_store_dev(entry, static_cast<int64_t>(peer));
                    asc_store_dev(entry + 1, asc_get_system_cycle());
#endif
                    if (finalPass) {
                        WaitSource(base, peer, required);
                    } else {
                        SetFlag<HardEvent::S_MTE2>(0);
                        WaitFlag<HardEvent::S_MTE2>(0);
                    }
#ifdef DEEPEP_LIQUID_TRACE
                    asc_store_dev(entry + 2, asc_get_system_cycle());
#endif
                    ready |= 1U << peer;
                }
                const int from = local ? first + mapped - localBegin : mapped;
                GlobalTensor<uint32_t> codesIn;
                GlobalTensor<float> scalesIn;
                codesIn.SetGlobalBuffer(local ? localQ : wireQ);
                scalesIn.SetGlobalBuffer(local ? localS : wireS);
                const int words = w.width / 4;
                LocalTensor<uint32_t> codes(TPosition::VECCALC, bank * bankBytes, rowsPerStripe * words);
                LocalTensor<float> scales(TPosition::VECCALC, bank * bankBytes + rowsPerStripe * w.width,
                                          rowsPerStripe);
                const DataCopyExtParams scaleCopy{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
                WaitFlag<HardEvent::MTE3_MTE2>(bank);
                DataCopy(codes, codesIn[from * words], count * words);
                if (!w.merged) DataCopyPad(scales, scalesIn[from], scaleCopy, {false, 0U, 0U, 0.0f});
                SetFlag<HardEvent::MTE2_MTE3>(bank);
                WaitFlag<HardEvent::MTE2_MTE3>(bank);
                DataCopy(codesOut[row * words], codes, count * words);
                if (!w.merged) DataCopyPad(scalesOut[row], scales, scaleCopy);
                SetFlag<HardEvent::MTE3_MTE2>(bank);
                bank = (bank + 1) % banks;
                row += count;
            }
        }
        active = pending;
    }
    for (int i = 0; i < banks; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
#ifdef DEEPEP_LIQUID_TRACE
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
    const int tid = Simt::GetThreadIdx<0>();
    const int begin = rank ? ends[rank * local - 1] : 0;
    const int end = ends[(rank + 1) * local - 1];
    const int rows = phase == Unpack ? ends[16 * local - 1] : static_cast<int>(groups[local - 1]);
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
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Gather, get_block_idx());
    const int capacity = phase == Unpack ? w.slots : 16 * w.slots;
    auto* data = base + (phase == Unpack ? w.Return() : w.Inbox());
    auto* q = reinterpret_cast<__gm__ uint32_t*>(data);
    auto* s = reinterpret_cast<__gm__ float*>(data + capacity * w.width);
    if (phase == Gather) {
        Simt::VF_CALL<MoveRows<Gather>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends, groups, index, w.rank,
                                        w.slots, w.local, w.width / 4);
    } else if (phase == Scatter) {
        Simt::VF_CALL<MoveRows<Scatter>>(Simt::Dim3{threads}, q, s, srcQ, srcS, dstQ, dstS, ends, groups, index, w.rank,
                                         w.slots, w.local, w.width / 4);
    } else {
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
    liquid256::LiquidMap<<<liquid256::blocks, nullptr, stream>>>(base, ends, groups, index, expert, stats, localQ,
                                                                 localS, dstQ, dstS, w LIQUID_TRACE_ARG);
}

// 提交指定阶段的行重排任务，保持量化数据和行比例一一对应。
extern "C" void liquid_move(void* stream, uint8_t* base, uint32_t* srcQ, float* srcS, uint32_t* dstQ, float* dstS,
                            int32_t* ends, int64_t* groups, int32_t* index, int rank, int slots, int width, int local,
                            int capacitySlots, int phase LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidMove<<<liquid256::blocks, nullptr, stream>>>(base, srcQ, srcS, dstQ, dstS, ends, groups, index, w,
                                                                  phase LIQUID_TRACE_ARG);
}

#ifdef DEEPEP_LIQUID_STATIC
namespace liquid256 {
#ifdef __DAV_C310_VEC__
// BuildMap orders rows by (expert, source, slot). At an arbitrary cut,
// earlier sources have finished this expert, later ones have not started
// it, and the source at the boundary has an exact packed offset.
// 将 FC2 已完成的行边界换算成该对端可连续发送的行数，处理切点落在专家内部的情况。
__aicore__ inline int ReturnPrefix(__gm__ int32_t* prefix, __gm__ int32_t* expertIds, __gm__ int32_t* destinations,
                                   int first, int begin, int peer, int slots, int end, bool merged,
                                   int extraExpert = -1)
{
    if (!end) return 0;
    const int last = destinations[end - 1] & routeMask;
    const int source = last / slots;
    if (peer == source) return last % slots + 1;
    const int expert = expertIds[end - 1];
    // In the merged path only remote peers are sent. A cut inside
    // the local prefix has not completed any of this expert's peer rows.
    const bool localFirst = merged && (expert < launchExperts || expert == extraExpert) && source == begin / 24;
    const bool afterPeer = !localFirst && peer < source;
    if (expert == 0) {
        const int count = ReadGmBypassDCache(prefix + begin) - first;
        const int head = count < firstRowsPerSource ? count : firstRowsPerSource;
        if (last % slots < firstRowsPerSource) return afterPeer ? head : 0;
        return afterPeer ? count : head;
    }
    const int cut = begin + expert + afterPeer;
    return cut ? ReadGmBypassDCache(prefix + cut - 1) - first : 0;
}

// One owner per peer submits the payload and scale ranges on QP0.
// An ordered scale write publishes the epoch after the preceding code rows.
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
        peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
        begin = w.rank * w.local;
        if (w.merged) {
            prefix = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8 - begin;
        } else {
            prefix = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
        }
        first = begin ? ReadGmBypassDCache(prefix + begin - 1) : 0;
        sent = 0;
        scalesSent = 0;
    }

    // 从上次发送位置到当前就绪边界追加回传 INT8 行，空区间直接跳过。
    __aicore__ inline void Post(__gm__ uint8_t* base, Wire w, __gm__ int8_t* codes, int limit)
    {
        if (limit <= sent) return;
        const int dst = w.Return() + (first + sent) * w.width;
        auto* src = reinterpret_cast<__gm__ uint8_t*>(codes + (peer * w.slots + sent) * w.width);
        MegaMoeUrma::Put(base, dst, src, (limit - sent) * w.width, peer);
        sent = limit;
    }

    // 发送新增行的比例并发布有序通知，使接收方能同时读取对应的 INT8 行和比例。
    __aicore__ inline void PublishScales(__gm__ uint8_t* base, Wire w, __gm__ float* scales, int limit, int signal,
                                         uint64_t sequence)
    {
        const int offset = w.Return() + w.slots * w.width + (first + scalesSent) * sizeof(float);
        auto* data = reinterpret_cast<__gm__ uint8_t*>(scales + peer * w.slots + scalesSent);
        PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_SO>(base, w, peer, signal, sequence, offset, data,
                                                  (limit - scalesSent) * sizeof(float));
        scalesSent = limit;
    }

    // 把轮次和累计可读行数编码进进度标志，让对端在最终回传前开始规约。
    __aicore__ inline void PostProgress(__gm__ uint8_t* base, Wire w, __gm__ float* scales, int limit)
    {
        if (limit <= scalesSent) return;
        const auto epoch = ReadGmBypassDCache(LocalEpoch(base, peer));
        const uint64_t progress = (epoch << rowsProgressBits) | static_cast<uint32_t>(limit);
        PublishScales(base, w, scales, limit, rowsReady, progress);
    }
};

// The last FC2 stripe is produced by all AIVs. Read the peer's packet
// header before the barrier: a later dispatch may use a different stride.
// 确定尾部尚未发送的行，组织各核量化并同步。
// 逐专家流水已在计算阶段完成回传。
__aicore__ inline int PrepareLastReturn(ReturnPeer& sender, Wire w, int owner, __gm__ uint8_t* base,
                                        __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                        __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
                                        __gm__ int8_t* codes, __gm__ float* scales LIQUID_TRACE_PARAM)
{
    int total = 0;
    {
        LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, owner);
        const bool stream = gmm::ExpertStream(groups, w.local, w.merged);
        if (stream) {
            if (owner < 15) sender.peer = MegaMoeUrma::PeerForOwner(w.rank, owner);
            LIQUID_TRACE_MARK(2);
            return 0;
        }
        const int third = gmm::WaveEnd(groups, w.local, gmm::parts - 2).row;
        const int front = gmm::TailFrontier(groups, w.local, third, w.merged);
        const int first = front ? front : third;
        if (owner < 15) {
            sender.Init(base, w, owner);
            total = ReadGmBypassDCache(sender.prefix + sender.begin + w.local - 1) - sender.first;
            sender.sent =
                ReturnPrefix(sender.prefix, expertIds, destinations, sender.first, sender.begin, sender.peer, w.slots,
                             first, w.merged, w.merged ? static_cast<int>(groups[w.local] >> 32) - 1 : -1);
        }
        row_quant::ReturnRowsPipelined(dot, channels, rowScales, expertIds, codes, scales, destinations, first,
                                       groups[w.local - 1], w.width, GetBlockIdx(), GetBlockNum(), -1);
        LIQUID_TRACE_MARK(2);
        SetFlag<HardEvent::S_MTE3>(6);
        WaitFlag<HardEvent::S_MTE3>(6);
        asc_sync_inter_arrive(PIPE_MTE3, 0);
        asc_sync_inter_wait(PIPE_S, 0);
    }
    return total;
}
#endif

// Standalone Return entry. The fused path performs the same row quantization
// and progress publication from MIX wave epilogues, then continues in
// LiquidCombineReturn.
// 收尾独立回传路径，发送剩余行和比例并等待双方完成本轮数据交换。
extern "C" __schedmode__(1) __global__ __aicore__
    void LiquidReturn(__gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                      __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
                      __gm__ int8_t* codes, __gm__ float* scales, Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int owner = GetBlockIdx();
    ReturnPeer sender;
    const int total = PrepareLastReturn(sender, w, owner, base, dot, channels, rowScales, expertIds, groups,
                                        destinations, codes, scales LIQUID_TRACE_ARG);
    if (owner < 15) {
        LIQUID_TRACE_SCOPE(TraceStage::Return, owner);
        const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, sender.peer));
        // The final SO completion releases all contributions on this peer.
        // Defer the small transfers so the earlier waves post just codes.
        sender.Post(base, w, codes, total);
        sender.PublishScales(base, w, scales, total, returnSignal, sequence);
        LIQUID_TRACE_MARK(2);
        MegaMoeUrma::Quiet(sender.peer);
        LIQUID_TRACE_MARK(3);
        MegaMoeUrma::WaitStartAtLeast(base + sender.peer * signalStride + returnSignal, sequence);
    }
#endif
}

// 在当前流提交尾部量化与回传，供后续独立 Combine 读取。
extern "C" void liquid_return(void* stream, uint8_t* base, int32_t* dot, float* channels, float* rowScales,
                              int32_t* expertIds, int64_t* groups, int32_t* destinations, int8_t* codes, float* scales,
                              int rank, int slots, int width, int local, int capacitySlots,
                              int merged LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots, merged};
    LiquidReturn<<<blocks, nullptr, stream>>>(base, dot, channels, rowScales, expertIds, groups, destinations, codes,
                                              scales, w LIQUID_TRACE_ARG);
}

// Read the return inbox directly. One queue entry holds a token's valid
// contributions in original TopK order; local experts bypass the wire.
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

// A queue entry holds eight Q rows, eight independently fetched FP32
// scales (one 32-byte block each) and a contiguous row of TopK weights.
constexpr int metaBytes = 9 * 32;

// 按原 TopK 槽位收集指定区间的量化行和比例，本卡专家直接读取本地结果。
__aicore__ inline int FetchContributions(const ReturnRows& src, int token, LocalTensor<int8_t> codes, int first,
                                         int last, __ubuf__ const int32_t* rows)
{
    auto meta = codes[8 * src.length].ReinterpretCast<float>();
    GlobalTensor<float> weights;
    weights.SetGlobalBuffer(src.weights + token * 8);
    DataCopy(meta[64], weights, 8);
    int active = 0;
    for (int s = first; s < last; ++s) {
        const int j = rows ? rows[s] : src.inverse[token * 8 + s];
        if (j >= src.valid) continue;
        const bool local = j >= src.begin && j < src.end;
        const int row = local ? j + src.localOffset : j;
        GlobalTensor<int8_t> data;
        GlobalTensor<float> scale;
        data.SetGlobalBuffer((local ? src.localQ : src.remoteQ) + row * src.width + src.column);
        scale.SetGlobalBuffer((local ? src.localScale : src.remoteScale) + row);
        // Packed return codes are consumed once per slot.
        if (rows) data.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(codes[s * src.length], data, src.length);
        DataCopyPad(meta[s * 8], scale, {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0.0f});
        active |= 1 << s;
    }
    return active;
}

// 将一个 token 的有效贡献装入规约所需的缓冲区。
__aicore__ inline int LoadContributions(const ReturnRows& src, int token, TQue<QuePosition::VECIN, 2>& inputs)
{
    auto codes = inputs.AllocTensor<int8_t>();
    const int active = FetchContributions(src, token, codes, 0, 8, nullptr);
    inputs.EnQue(codes);
    return active;
}

#ifdef __DAV_C310_VEC__
// Load each slot's scale and weight once for all channel vectors. BF16
// rounding precedes weighting, so these two multipliers stay separate.
// 对每个有效槽位先反量化并按 BF16 舍入，再乘路由权重，按槽位顺序累加到 FP32。
template <bool masked, int first = 0, int last = 8>
__simd_vf__ inline void CombineRow(__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* dst, int active, int width,
                                   __ubuf__ float* partial = nullptr)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ float*>(codes + 8 * width);
    RegTensor<float> scales[8], weights[8];
#pragma unroll
    for (int s = first; s < last; ++s) {
        if (masked && !(active & (1 << s))) continue;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(scales[s], meta + s * 8);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(weights[s], meta + 64 + s);
    }
    // Flip the sign bit in each zero-extended byte. The FP32 mantissa
    // then represents 2^23 + 128 + signed_code exactly.
    RegTensor<uint32_t> exponent;
    Duplicate(exponent, 0x4b000080U);
    for (uint16_t v = 0; v < width / 64; ++v) {
        RegTensor<float> sum;
        if constexpr (first == 0)
            Duplicate(sum, 0.0f);
        else
            LoadAlign(sum, partial + v * 64);
#pragma unroll
        for (int s = first; s < last; ++s) {
            if (masked && !(active & (1 << s))) continue;
            RegTensor<int8_t> packed;
            RegTensor<uint32_t> decoded;
            RegTensor<float> value;
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(packed, codes + s * width + v * 64);
            Xor(decoded, reinterpret_cast<RegTensor<uint32_t>&>(packed), exponent, mask);
            Adds(value, reinterpret_cast<RegTensor<float>&>(decoded), -8388736.0f, mask);
            Mul(value, value, scales[s], mask);
            row_quant::RoundBF16(value, mask);
            Mul(value, value, weights[s], mask);
            Add(sum, sum, value, mask);
        }
        if constexpr (last == 8) {
            RegTensor<bfloat16_t> rounded;
            Cast<bfloat16_t, float, row_quant::toBf16>(rounded, sum, mask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + v * 64, rounded, mask);
        } else {
            StoreAlign(partial + v * 64, sum, mask);
        }
    }
}
#endif

// A prefix notification covers the first notifyEnd local experts. Reduce
// an available leading run of TopK entries in original order, keeping its
// FP32 sum in UB. Rows without a complete prefix use the one-pass path.
// 在回传尾部并行处理已就绪的 token。
// 先保留连续 TopK 前缀的 FP32 部分和，等剩余行到齐再顺序累加。
extern "C" __schedmode__(1) __global__ __aicore__
    void LiquidCombineReturn(__gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                             __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
                             __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* inverse, __gm__ int32_t* ends,
                             __gm__ float* weights, __gm__ bfloat16_t* y, __gm__ int32_t* ids,
                             Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    InitSocState();
    const int owner = GetBlockIdx();
    ReturnPeer sender;
    const int total = PrepareLastReturn(sender, w, owner, base, dot, channels, rowScales, expertIds, groups,
                                        destinations, codes, scales LIQUID_TRACE_ARG);
    if (owner < 15) {
        LIQUID_TRACE_SCOPE(TraceStage::Return, owner);
        if (!gmm::ExpertStream(groups, w.local, w.merged)) {
            // If the third wave stopped inside an earlier expert, release
            // both notifications here, after the remaining scale writes.
            const bool early = gmm::WaveEnd(groups, w.local, gmm::parts - 2).row >= groups[notifyEnd - 1];
            sender.scalesSent = w.merged || early ? sender.sent : 0;
            sender.Post(base, w, codes, total);
            const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, sender.peer));
            sender.PublishScales(base, w, scales, total, early ? returnSignal : prefixReady, sequence);
            if (!early) PublishEpoch(base, w.rank, sender.peer, returnSignal);
        }
        LIQUID_TRACE_MARK(2);
    }
    LIQUID_TRACE_SCOPE(TraceStage::Combine, owner);
#ifdef DEEPEP_LIQUID_TRACE
    // Graph replays may select a different path after routing changes.
    asc_store_dev(timer.record + 12, static_cast<int64_t>(0));
#endif
    PipeBarrier<PIPE_ALL>();
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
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
    // AIVs take strided tokens, including a partial last round. Keep
    // TopK at eight independently of the number of tokens per AIV.
    constexpr int maxTokens = (maxSlots / 8 + blocks - 1) / blocks;
    const int tokens = (w.slots / 8 + blocks - 1 - owner) / blocks;
    constexpr int mapBytes = maxTokens * 8 * sizeof(int32_t);
    constexpr int partials = 2 * mapBytes + 16 * 32;
    constexpr int arena = partials + maxTokens * width * sizeof(float);
    constexpr int bankBytes = 10 * width + 512;
    constexpr int banks = 2;
    static_assert(arena + banks * bankBytes <= 248 * 1024);
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(y);
    auto* partial = reinterpret_cast<__ubuf__ float*>(partials);
    LocalTensor<int32_t> targets(TPosition::VECCALC, 0, maxTokens * 8);
    LocalTensor<int32_t> positions(TPosition::VECCALC, mapBytes, maxTokens * 8);
    const int laneBegin = owner;
    constexpr int laneStride = blocks;
    // Each source owns one 128-byte signal slot. Cache the 32-byte
    // block containing its immutable local epoch alongside the row map.
    static_assert(signalStride == 128 && headSignal % 32 == 0);
    constexpr int epochStride = 32 / sizeof(uint64_t);
    LocalTensor<uint64_t> epochs(TPosition::VECCALC, 2 * mapBytes, 16 * epochStride);
    GlobalTensor<uint64_t> sequenceData;
    sequenceData.SetGlobalBuffer(LocalEpoch(base, 0));
    DataCopy(epochs, sequenceData, DataCopyParams{16, 1, signalStride / 32 - 1, 0});
    int cuts[maxTokens];
    uint32_t pending[maxTokens];
    // The progress path keeps its own ready mask and never reads cuts or pending.
    // Large merged batches can publish monotonically increasing return-row
    // frontiers. That lets each token consume arrived TopK slots before the
    // final peer signal. Other schedules use the expert-prefix notification.
    const bool rowFrontier = w.merged && !gmm::ExpertStream(groups, w.local, w.merged);
    {
        GlobalTensor<int32_t> experts, packed;
        experts.SetGlobalBuffer(ids + laneBegin * 8);
        packed.SetGlobalBuffer(inverse + laneBegin * 8);
        const DataCopyParams gather{static_cast<uint16_t>(tokens), 1, static_cast<uint16_t>(laneStride - 1), 0};
        DataCopy(targets, experts, gather);
        DataCopy(positions, packed, gather);
        SetFlag<HardEvent::MTE2_S>(7);
        WaitFlag<HardEvent::MTE2_S>(7);
        if (!rowFrontier) {
            for (int i = 0; i < tokens; ++i) {
                bool ready = src.valid == w.slots;
                uint32_t peers = 0;
#pragma unroll
                for (int slot = 0; slot < 8; ++slot) {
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
    auto* rows = reinterpret_cast<__ubuf__ const int32_t*>(positions.GetPhyAddr());
    for (int b = 0; b < banks; ++b) {
        SetFlag<HardEvent::V_MTE2>(b);
        SetFlag<HardEvent::MTE3_V>(b);
    }
    int issued = 0;
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 9, static_cast<int64_t>(prefixSlots));
    int prefixRows = 0;
    for (int i = 0; i < tokens; ++i) prefixRows += !rowFrontier && cuts[i] != 0;
    asc_store_dev(timer.record + 10, static_cast<int64_t>(prefixRows));
#endif
    LIQUID_TRACE_MARK(2);
    if (rowFrontier) {
        // Dynamic frontier path. Poll only peers referenced by still-active
        // tokens, combine complete tokens as soon as their rows are visible,
        // and optionally retain the first TopK prefix in FP32 until the tail
        // contributions arrive.
        uint32_t pendingPeers[maxTokens] = {};
        int startAt[16], readyUntil[16];
        for (int p = 0; p < 16; ++p) {
            startAt[p] = p ? ends[p * w.local - 1] : 0;
            readyUntil[p] = startAt[p];
        }
        for (int i = 0; i < tokens; ++i) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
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
        asc_store_dev(timer.record + 12, static_cast<int64_t>(1));
        int observed = 0;
        const bool sample = owner % 14 == 0;
#endif
        LIQUID_TRACE_MARK(3);
        while (active) {
            if (!(ready | readyPrefixes)) {
                uint32_t wanted = 0;
                for (uint32_t candidates = active; candidates; candidates &= candidates - 1) {
                    const int i = GetBitCount<1>((candidates & -candidates) - 1);
                    wanted |= pendingPeers[i];
                }
                uint32_t progress = 0;
                for (uint32_t probes = wanted & ~finalPeers; probes; probes &= probes - 1) {
                    const int peer = GetBitCount<1>((probes & -probes) - 1);
                    const uint32_t bit = 1U << peer;
                    const uint64_t epoch = epochs.GetValue(peer * epochStride);
                    auto* peerBase = base + peer * signalStride;
                    if (ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(peerBase + returnSignal)) >= epoch) {
                        finalPeers |= bit;
                        progress |= bit;
                    } else {
                        const uint64_t value =
                            ReadGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(peerBase + rowsReady));
                        int frontier = (value >> rowsProgressBits) == epoch ? startAt[peer] + (value & rowsProgressMask)
                                                                            : readyUntil[peer];
                        if constexpr (true) {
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
                    SetFlag<HardEvent::S_MTE2>(0);
                    WaitFlag<HardEvent::S_MTE2>(0);
                }
                for (uint32_t candidates = active; candidates; candidates &= candidates - 1) {
                    const int i = GetBitCount<1>((candidates & -candidates) - 1);
                    const uint32_t contenders = pendingPeers[i] & ~finalPeers;
                    // Final notifications cover all eight slots. Skip the
                    // per-slot checks once every producer has retired.
                    if (!contenders) {
                        ready |= 1U << i;
                        continue;
                    }
                    if (!(pendingPeers[i] & progress)) continue;
                    uint32_t waiting = 0, waitingForPrefix = 0;
#pragma unroll
                    for (int s = 0; s < 8; ++s) {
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
                asc_store_dev(note, static_cast<int64_t>(complete ? (cut ? 3 : 2) : 1));
                asc_store_dev(note + 1, asc_get_system_cycle());
            }
#endif
            const int bank = issued++ % banks;
            const int addr = arena + bank * bankBytes;
            LocalTensor<int8_t> codes(TPosition::VECCALC, addr, 8 * width + metaBytes);
            LocalTensor<bfloat16_t> out(TPosition::VECCALC, addr + 8 * width + 512, width);
            WaitFlag<HardEvent::V_MTE2>(bank);
            const int mask = FetchContributions(src, token, codes, cut, complete ? 8 : earlySlots, rows + i * 8);
            SetFlag<HardEvent::MTE2_V>(bank);
            WaitFlag<HardEvent::MTE2_V>(bank);
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
            auto* sum = partial + i * width;
            if (!complete) {
                CombineRow<false, 0, earlySlots>(q, nullptr, mask, width, sum);
                SetFlag<HardEvent::V_MTE2>(bank);
                savedPrefixes |= bit;
#ifdef DEEPEP_LIQUID_TRACE
                if (note) asc_store_dev(note + 2, asc_get_system_cycle());
#endif
                continue;
            }
            WaitFlag<HardEvent::MTE3_V>(bank);
            auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            if (cut) {
                PipeBarrier<PIPE_V>();
                CombineRow<false, earlySlots, 8>(q, yRow, mask, width, sum);
            } else if (mask == 255)
                CombineRow<false>(q, yRow, mask, width);
            else
                CombineRow<true>(q, yRow, mask, width);
            SetFlag<HardEvent::V_MTE2>(bank);
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            DataCopy(dst[token * w.width], out, width);
            SetFlag<HardEvent::MTE3_V>(bank);
#ifdef DEEPEP_LIQUID_TRACE
            if (note) asc_store_dev(note + 2, asc_get_system_cycle());
#endif
        }
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 13, static_cast<int64_t>(observed));
#endif
        LIQUID_TRACE_MARK(6);
        for (int b = 0; b < banks; ++b) {
            WaitFlag<HardEvent::V_MTE2>(b);
            WaitFlag<HardEvent::MTE3_V>(b);
        }
        LIQUID_TRACE_MARK(7);
        if (owner < 15 && !(finalPeers & (1U << sender.peer))) WaitSource(base, sender.peer, returnSignal);
        LIQUID_TRACE_MARK(11);
        if (owner < 15) MegaMoeUrma::Quiet(sender.peer);
        LIQUID_TRACE_MARK(8);
        return;
    }
    if (owner < 15) WaitSource(base, sender.peer, prefixReady);
    SetFlag<HardEvent::S_MTE3>(6);
    WaitFlag<HardEvent::S_MTE3>(6);
    asc_sync_inter_arrive(PIPE_MTE3, 1);
    asc_sync_inter_wait(PIPE_S, 1);
    SetFlag<HardEvent::S_MTE2>(7);
    WaitFlag<HardEvent::S_MTE2>(7);
    LIQUID_TRACE_MARK(3);
    // Keep the original TopK arithmetic order. Complete rows covered by
    // the prefix before waiting for the other rows' actual remote writers.
    // Processing tokens in different orders is safe because each token's
    // eight slot contributions are still accumulated in their original order.
    uint32_t checked = 0;
    uint32_t remaining = 0;
#ifdef DEEPEP_LIQUID_TRACE
    int waits = 0;
#endif
    for (int pass = 0; pass < 3; ++pass) {
        const bool phase = pass != 0;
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
                // Reuse each acquired peer immediately. The lowest token
                // index wins ties. Arithmetic within a token never moves.
                int best = 9;
                uint32_t options = remaining;
                while (options) {
                    const int k = GetBitCount<1>((options & -options) - 1);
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
                asc_store_dev(timer.record + pos, static_cast<int64_t>(missing));
                timer.mark(pos + 1);
#endif
                while (missing) {
                    const int peer = GetBitCount<1>((missing & -missing) - 1);
                    const uint64_t sequence = epochs.GetValue(peer * epochStride);
                    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + returnSignal, sequence);
                    missing &= missing - 1;
                }
                SetFlag<HardEvent::S_MTE2>(0);
                WaitFlag<HardEvent::S_MTE2>(0);
                checked |= pending[i];
#ifdef DEEPEP_LIQUID_TRACE
                timer.mark(pos + 2);
#endif
            }
            const int token = laneBegin + i * laneStride;
            const int bank = issued++ % banks;
            const int addr = arena + bank * bankBytes;
            LocalTensor<int8_t> codes(TPosition::VECCALC, addr, 8 * width + metaBytes);
            LocalTensor<bfloat16_t> out(TPosition::VECCALC, addr + 8 * width + 512, width);
            WaitFlag<HardEvent::V_MTE2>(bank);
            const int current = FetchContributions(src, token, codes, phase ? cut : 0, phase ? 8 : cut, rows + i * 8);
            SetFlag<HardEvent::MTE2_V>(bank);
            WaitFlag<HardEvent::MTE2_V>(bank);
            auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
            auto* row = partial + i * width;
            if (!phase) {
                CombineRow<false, 0, prefixSlots>(q, nullptr, current, width, row);
                SetFlag<HardEvent::V_MTE2>(bank);
                continue;
            }
            WaitFlag<HardEvent::MTE3_V>(bank);
            auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            if (cut) {
                CombineRow<false, prefixSlots, 8>(q, yRow, current, width, row);
            } else if (current == 255) {
                CombineRow<false>(q, yRow, current, width);
            } else {
                CombineRow<true>(q, yRow, current, width);
            }
            SetFlag<HardEvent::V_MTE2>(bank);
            SetFlag<HardEvent::V_MTE3>(bank);
            WaitFlag<HardEvent::V_MTE3>(bank);
            DataCopy(dst[token * w.width], out, width);
            SetFlag<HardEvent::MTE3_V>(bank);
        }
        LIQUID_TRACE_MARK(4 + pass);
    }
    for (int b = 0; b < banks; ++b) {
        WaitFlag<HardEvent::V_MTE2>(b);
        WaitFlag<HardEvent::MTE3_V>(b);
    }
    LIQUID_TRACE_MARK(7);
    // A peer with zero late rows must still retire its epoch before the
    // next graph replay can reuse the shared window.
    if (owner < 15 && !(checked & (1U << sender.peer))) WaitSource(base, sender.peer, returnSignal);
#ifdef DEEPEP_LIQUID_TRACE
    // A new routing pattern may have fewer waits than the previous replay.
    asc_store_dev(timer.record + 16 + 3 * waits, static_cast<int64_t>(0));
#endif
    LIQUID_TRACE_MARK(11);
    if (owner < 15) MegaMoeUrma::Quiet(sender.peer);
    LIQUID_TRACE_MARK(8);
#endif
}

// 提交融合回传和规约内核，复用路由索引将结果写回原 token。
extern "C" void liquid_combine_return(void* stream, uint8_t* base, int32_t* dot, float* channels, float* rowScales,
                                      int32_t* expertIds, int64_t* groups, int32_t* destinations, int8_t* codes,
                                      float* scales, int32_t* inverse, int32_t* ends, float* weights, bfloat16_t* y,
                                      int32_t* ids, int rank, int slots, int width, int local, int capacitySlots,
                                      int merged LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, width, local, capacitySlots, merged};
    LiquidCombineReturn<<<blocks, nullptr, stream>>>(base, dot, channels, rowScales, expertIds, groups, destinations,
                                                     codes, scales, inverse, ends, weights, y, ids, w LIQUID_TRACE_ARG);
}

// 从回传区和本地结果中按 token 收集专家输出，应用路由权重后写出最终激活。
extern "C" __global__ __aicore__ void LiquidCombine(__gm__ uint8_t* base, __gm__ int8_t* localQ,
                                                    __gm__ float* localScale, __gm__ int32_t* inverse,
                                                    __gm__ int32_t* ends, __gm__ float* weights, __gm__ bfloat16_t* y,
                                                    Wire w LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C310_VEC__
    LIQUID_TRACE_SCOPE(TraceStage::Combine, GetBlockIdx());
    InitSocState();
    const int tokens = w.slots / 8;
    // For short batches, partition 64-channel vectors across AIVs. Each
    // shard owns a disjoint output interval and walks all eight slots.
    // Beyond eight shards the duplicated scale and weight loads dominate
    // the small column slices, especially for one or two tokens.
    const int shards = tokens < blocks / 8 ? 8 : (tokens < blocks ? blocks / tokens : 1);
    const int shard = GetBlockIdx() % shards;
    const int first = GetBlockIdx() / shards;
    if (first >= tokens) return;
    const int stride = GetBlockNum() / shards;
    const int vectors = w.width / 64;
    const int column = (shard * vectors / shards) * 64;
    const int width = ((shard + 1) * vectors / shards) * 64 - column;
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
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
    pipe.InitBuffer(inputs, 2, 8 * width + metaBytes);
    pipe.InitBuffer(outputs, 2, width * sizeof(bfloat16_t));
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(y);
    int active = LoadContributions(src, first, inputs);
    for (int token = first; token < tokens; token += stride) {
        const int current = active;
        if (token + stride < tokens) active = LoadContributions(src, token + stride, inputs);
        auto codes = inputs.DeQue<int8_t>();
        auto out = outputs.AllocTensor<bfloat16_t>();
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
        auto* yRow = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
        if (current == 255)
            CombineRow<false>(q, yRow, current, width);
        else
            CombineRow<true>(q, yRow, current, width);
        inputs.FreeTensor(codes);
        outputs.EnQue(out);
        auto ready = outputs.DeQue<bfloat16_t>();
        DataCopy(dst[token * w.width + column], ready, width);
        outputs.FreeTensor(ready);
    }
#endif
}
}  // namespace liquid256

// 提交独立规约内核，将专家输出还原为原始 token 顺序。
extern "C" void liquid_combine(void* stream, uint8_t* base, int8_t* localQ, float* localScale, int32_t* inverse,
                               int32_t* ends, float* weights, bfloat16_t* y, int rank, int slots, int width, int local,
                               int capacitySlots LIQUID_TRACE_HOST_PARAM)
{
    liquid256::Wire w{rank, slots, width, local, capacitySlots};
    liquid256::LiquidCombine<<<liquid256::blocks, nullptr, stream>>>(base, localQ, localScale, inverse, ends, weights,
                                                                     y, w LIQUID_TRACE_ARG);
}
#endif

#ifdef DEEPEP_LIQUID_STATIC
namespace liquid256::gmm {
// Short batches already have expert-ordered activations from BuildMap.
// Both vector lanes expand each weight tile. Between projections AIV1
// quantizes the activation while AIV0 primes its half of the FC2 ring.
// 协调短批次的两层矩阵乘、门控激活及量化，让配对的 AIC 与 AIV 交接中间结果。
template <uint32_t width, uint32_t hidden, uint32_t banks, bool packets = false>
__aicore__ inline void ShortBody(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int64_t* ends,
                                 __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                 __gm__ int32_t* expertIds, __gm__ float* smooth, __gm__ int8_t* codes,
                                 __gm__ float* scales, __gm__ int32_t* completion, __gm__ uint8_t* down,
                                 __gm__ uint8_t* downParams, __gm__ float* downChannels, __gm__ int8_t* txQ,
                                 __gm__ float* txS, __gm__ int32_t* index, int experts LIQUID_TRACE_PARAM)
{
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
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
    if (worker == 0 && get_subblockid() == 1) AscendC::WriteGmBypassDCache(completion, 0);
#endif
    OpenRing<banks, false>();
    RunGmm<banks, Pass::Standalone>(up, ends, dot, experts, {0, 0}, last, 0, sequence LIQUID_TRACE_ARG, expertIds);
    CloseRing<banks, false>();
    AscendC::SyncAll<false>();
#ifdef __DAV_C310_VEC__
    if (get_subblockid() == 1) {
        LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, worker);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(timer.record + 2, static_cast<int64_t>(1));
#endif
        row_quant::ProjectRows<Activation, false, packets>(dot, channels, rowScales, expertIds, smooth, codes, scales,
                                                           nullptr, 0, rows, hidden, worker, get_block_num(), width);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::AtomicAdd(completion, 1);
    }
#endif
    sequence = 0;
    OpenRing<banks, false>();
#ifdef __DAV_C310_CUBE__
#ifdef DEEPEP_LIQUID_TRACE
    auto* wait = trace + (static_cast<int>(TraceStage::Gmm2) * TraceSpan::lanes + worker) * TraceSpan::words;
    asc_store_dev(wait + 189, asc_get_system_cycle());
#endif
    while (AscendC::ReadGmBypassDCache(completion) < get_block_num()) {
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
#endif
    RunGmm<banks, Pass::Standalone>(reduce, ends, dot, experts, {0, 0}, last, 0, sequence LIQUID_TRACE_ARG, expertIds);
    CloseRing<banks, false>();
    AscendC::SyncAll<false>();
#ifdef __DAV_C310_VEC__
    const int lane = 2 * worker + get_subblockid();
    LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, lane);
    if constexpr (!packets) {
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
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    ShortBody<width, hidden, banks>(x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales,
                                    completion, down, downParams, downChannels, txQ, txS, index,
                                    experts LIQUID_TRACE_ARG);
}

#ifdef __DAV_C310_VEC__
// All AIV1 writers contribute rows to each AIC input. Fence the writes
// on MTE3 before releasing the paired Cube's MTE2.
// 在搬运结束后汇合各向量核，通知 Cube 可以读取本段 FC1 输入。
__aicore__ inline void PublishInput(int flag)
{
    asc_sync_inter_arrive(PIPE_MTE3, flag);
    asc_sync_inter_wait(PIPE_MTE3, flag);
    asc_sync_intra_arrive(PIPE_MTE3, flag);
}

// Projection epilogues read the scales on the scalar pipe and the dot
// products on MTE2. Both must follow the matching Cube completion.
// 等待对应投影结果写回，避免向量核提前读取仍在计算的列。
template <bool ahead = false>
__aicore__ inline void WaitProjection(int flag)
{
    asc_sync_intra_wait(PIPE_MTE2, flag);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(7);
    if constexpr (!ahead) AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
}

// The source's own contribution has no WQE. Move it while the remote
// reads are in flight. Stream dispatch guarantees one M tile per expert.
// 将本卡后续专家的激活补到 GMM 输入区，与远端 GET 分工。
__aicore__ inline void CopyLocalTail(__gm__ uint8_t* base, Wire w, __gm__ int32_t* prefix, __gm__ uint32_t* localQ,
                                     __gm__ int8_t* x, int worker)
{
    const int e = pushedExperts + worker;
    if (e >= streamExperts) return;
    const int id = w.rank * w.local + e;
    const int first = prefix[id - 1];
    const int count = prefix[id] - first;
    auto* ends = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    const int row = ReadGmBypassDCache(ends + 16 * e + w.rank) - count;
    GlobalTensor<uint32_t> source, target;
    source.SetGlobalBuffer(localQ);
    target.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x));
    constexpr int rows = 16;
    const int words = w.width / 4;
    LocalTensor<uint32_t> packet(TPosition::VECCALC, 0, rows * words);
    for (int i = 0; i < count; i += rows) {
        const int n = count - i < rows ? count - i : rows;
        DataCopy(packet, source[(first + i) * words], n * words);
        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopy(target[(row + i) * words], packet, n * words);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
}

// BuildMap places the local contribution at slot zero for E0..E2.
// 把源卡编号映射到建表时的行段序号，首批专家需给本卡前缀留出位置。
__aicore__ inline int PeerRowSlot(int expert, int rank, int peer)
{
    return expert < launchExperts ? peer + (peer < rank) : peer;
}

// The stream has at most two outstanding GET groups. A QP can be
// reused only after ReleaseReadGroup has fenced its previous owner.
// 为相邻预取组选择不同的 GET 队列，使本组 Quiet 不会等到下一组。
// 单队列运行时使用 QP0。
__aicore__ inline uint32_t ReadQp(int group, bool split)
{
    return split ? 1 + ((group - 1) & 1) : MegaMoeUrma::kCommunicationQp;
}

// Map publishes each (expert, source) row bound, so later groups need
// neither another SIMT launch nor shared staging space in the epilogue UB.
// The peer owner issues both the GET and its matching Quiet.
// 依据专家前缀和源卡行尾，将一组远端激活直接拉入 FC1 对应行，跳过零命中的专家。
__aicore__ inline void PrefetchGroup(__gm__ uint8_t* base, Wire w, int peer, __gm__ int8_t* x, int group, int worker,
                                     bool stream LIQUID_TRACE_PARAM)
{
    const uint32_t qp = ReadQp(group, stream && w.splitReads);
    auto* table = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8;
    auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    auto* input = base + w.Inbox() + peer * w.slots * w.width;
    auto* output = reinterpret_cast<__gm__ uint8_t*>(x);
    int begin = readCuts[group];
    if (group == 1) {
        const int offset = w.rank ? ReadGmBypassDCache(table - 1) : 0;
        begin = ReadBegin(ReadGmBypassDCache(table + launchExperts - 1) - offset, ReadGmBypassDCache(table) - offset,
                          w.slots);
    }
    const int end = readCuts[group + 1];
#ifdef DEEPEP_LIQUID_TRACE
    if (group == 1) {
        auto* owner =
            trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words;
        asc_store_dev(owner + 92, static_cast<int64_t>(begin));
    }
    // All Gather slots can be filled by peer waits on skewed routes.
    // Store queue submission times on the owning AIV1's Map track.
    auto* marks = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words +
                  80 + 2 * group;
    asc_store_dev(marks, asc_get_system_cycle());
#endif
    int first = ReadGmBypassDCache(table + begin - 1);
    const int limit = ReadGmBypassDCache(table + end - 1);
    for (int e = begin; first < limit && e < end; ++e) {
        const int next = ReadGmBypassDCache(table + e);
        if (next == first) continue;
        const int count = next - first;
        const int slot = PeerRowSlot(e, w.rank, peer);
        const int row = ReadGmBypassDCache(rowEnds + 16 * e + slot) - count;
        auto* dst = output + row * w.width;
        auto* src = input + first * w.width;
        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_RO>(dst, src, nullptr, count * w.width,
                                                                                peer, qp, 0U);
        first = next;
    }
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(marks + 1, asc_get_system_cycle());
#endif
}

// Pull only the rows of the next FC1 wave. The map's row ends and
// source packet prefix locate the intersection without scanning token IDs.
// 对当前波次的行区间与各源卡的专家行段求交，只拉取 FC1 即将消费的部分。
__aicore__ inline void PrefetchRows(__gm__ uint8_t* base, Wire w, int peer, __gm__ int8_t* x, __gm__ int64_t* ends,
                                    int begin, int end, int slot, int worker LIQUID_TRACE_PARAM)
{
    constexpr int qp = MegaMoeUrma::kCommunicationQp;
    auto* table = reinterpret_cast<__gm__ int32_t*>(base + w.MetaOffset(peer, w.rank)) + 8;
    auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(base + 4096);
    auto* input = base + w.Inbox() + peer * w.slots * w.width;
    auto* output = reinterpret_cast<__gm__ uint8_t*>(x);
    const int offset = w.rank ? ReadGmBypassDCache(table - 1) : 0;
    int expert =
        ReadBegin(ReadGmBypassDCache(table + launchExperts - 1) - offset, ReadGmBypassDCache(table) - offset, w.slots);
    while (expert + 1 < w.local && ends[expert] <= begin) ++expert;
    int first = ReadGmBypassDCache(table + expert - 1);
#ifdef DEEPEP_LIQUID_TRACE
    auto* marks = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words +
                  80 + 2 * slot;
    asc_store_dev(marks, asc_get_system_cycle());
#endif
    for (; expert < w.local; ++expert) {
        const int next = ReadGmBypassDCache(table + expert);
        const int count = next - first;
        if (count) {
            const int source = PeerRowSlot(expert, w.rank, peer);
            const int tail = ReadGmBypassDCache(rowEnds + 16 * expert + source);
            const int start = tail - count;
            const int lower = start > begin ? start : begin;
            const int upper = tail < end ? tail : end;
            if (lower < upper) {
                auto* dst = output + lower * w.width;
                auto* src = input + (first + lower - start) * w.width;
                aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_RO>(
                    dst, src, nullptr, (upper - lower) * w.width, peer, qp, 0U);
            }
        }
        if (end <= ends[expert]) break;
        first = next;
    }
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(marks + 1, asc_get_system_cycle());
#endif
}

// Quiet covers all GETs already submitted by this peer owner. Publish the
// input event only after the destination is ready on every participating PE lane.
// 等待当前 GET 组所在队列完成，经过跨核同步后向 Cube 发布该组输入就绪事件。
__aicore__ inline void ReleaseReadGroup(int peer, int worker, int group, bool split LIQUID_TRACE_PARAM)
{
#ifdef DEEPEP_LIQUID_TRACE
    auto* marks =
        trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words + 60 + 2 * group;
    asc_store_dev(marks, asc_get_system_cycle());
#endif
    if (worker < 15) {
        aclshmemx_udma_qp_quiet(peer, ReadQp(group, split));
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
    }
    const int fence = gatherFlag + group;
    asc_sync_inter_arrive(PIPE_MTE3, fence);
    asc_sync_inter_wait(PIPE_MTE3, fence);
    asc_sync_intra_arrive(PIPE_MTE3, fence % 4);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(marks + 1, asc_get_system_cycle());
#endif
}

// Dispatch has retired inter-core slot 14 by the time the stream starts.
// The final pair uses all 28 finished weight lanes and 12 activation lanes.
constexpr int tailReady = 14;
constexpr int peerOwners = 16;
static_assert(tailLanes <= 28);
// 在不同核组上处理最后两个专家的回传量化，等待两组都写完再允许合并发送。
__aicore__ inline void QuantizeTail(__gm__ int64_t* ends, __gm__ int32_t* dot, __gm__ float* channels,
                                    __gm__ float* scales, __gm__ int32_t* expertIds, __gm__ int8_t* txQ,
                                    __gm__ float* txS, __gm__ int32_t* index, int width LIQUID_TRACE_PARAM)
{
    constexpr int last = streamExperts - 1;
    const int block = get_block_idx();
    const bool activationLane = get_subblockid() == 1;
    const int lane = activationLane ? get_block_num() + block - peerOwners : TailOrder(block);
    const int expert = lane < tailLanes ? last - 1 : last;
#ifdef DEEPEP_LIQUID_TRACE
    // AIV0 and AIV1 have disjoint words within the block's return record.
    auto* markers = trace +
                    (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + block) * TraceSpan::words +
                    (activationLane ? 104 : 100);
    asc_store_dev(markers, asc_get_system_cycle());
#endif
    WaitProjection(activationLane ? downFlag + last % streamLead : tailFlag);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(markers + 1, asc_get_system_cycle());
#endif
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // The activation lanes have no E22 quantization of their own.
    auto* detail = Detail(trace, block) + returnOffset + (last - activationLane) * returnWords;
#endif
    row_quant::ReturnRowsPipelined<false, true>(dot, channels, scales, expertIds, txQ, txS, index, ends[expert - 1],
                                                ends[expert], width, lane < tailLanes ? lane : lane - tailLanes,
                                                lane < tailLanes ? tailLanes : blocks - peerOwners - tailLanes,
                                                expert LIQUID_SAMPLE_ARG(detail));
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(markers + 2, asc_get_system_cycle());
#endif
    asc_sync_inter_arrive(PIPE_MTE3, tailReady);
    asc_sync_inter_wait(PIPE_S, tailReady);
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(markers + 3, asc_get_system_cycle());
#endif
}

// Peer owners publish through E21 before waiting on the two writer groups.
// Their next write covers both E22 and E23 in packed order.
// 按专家交错推进 GET、SwiGLU、回传量化和发送。
// 通信核在对应 FC1 消费前放行输入，按前缀和尾部两次通知规约。
__aicore__ inline void StreamEpilogue(ReturnPeer& sender, Wire w, __gm__ uint8_t* base, __gm__ int8_t* x,
                                      __gm__ int64_t* ends, __gm__ int32_t* dot, __gm__ float* channels,
                                      __gm__ float* rowScales, __gm__ int32_t* expertIds, __gm__ float* smooth,
                                      __gm__ int8_t* codes, __gm__ float* scales, __gm__ int8_t* txQ, __gm__ float* txS,
                                      __gm__ int32_t* index, __gm__ float* downChannels LIQUID_TRACE_PARAM)
{
    const int worker = get_block_idx();
    const int peer = worker < 15 ? sender.peer : w.rank;
    auto* rowEnds = reinterpret_cast<__gm__ int32_t*>(base + 4096);
#ifdef DEEPEP_LIQUID_TRACE
    TraceSpan act(trace, TraceStage::ActivationQuant, worker);
    TraceSpan ret(trace, TraceStage::ReturnQuant, blocks + worker);
    asc_store_dev(ret.record + 108, static_cast<int64_t>(tailLanes));
    asc_store_dev(ret.record + 109, static_cast<int64_t>(tailStart));
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    asc_store_dev(ret.record + 110, static_cast<int64_t>(detailStride));
#endif
    asc_store_dev(act.record + 2, static_cast<int64_t>(streamExperts));
    asc_store_dev(act.record + 191, static_cast<int64_t>(12));
#endif
    // Group 1 is already in flight. Release groups 1 and 2 at steps
    // 2 and 6 before groups 3 and 4 reuse their respective QPs at 4 and 8.
    // Older runtimes can only submit the next group after the QP0 Quiet.
    if (worker < peerOwners) asc_sync_inter_arrive(PIPE_MTE3, tailReady);
    int nextRead = 1;
    int nextSubmit = 2;
    constexpr int postAt[readGroups] = {-1, -1, 1, 4, 8};
    constexpr int releaseAt[readGroups] = {-1, 2, 6, 11, 14};
    static_assert(releaseAt[1] < postAt[3] && releaseAt[2] < postAt[4]);
    for (int step = 0; step < streamExperts + streamLead; ++step) {
        if (w.splitReads && worker < 15 && nextSubmit < readGroups && step == postAt[nextSubmit]) {
            PrefetchGroup(base, w, peer, x, nextSubmit, worker, true LIQUID_TRACE_ARG);
            ++nextSubmit;
        }
        if (nextRead < readGroups && step == releaseAt[nextRead]) {
            ReleaseReadGroup(peer, worker, nextRead, w.splitReads LIQUID_TRACE_ARG);
            ++nextRead;
            if (!w.splitReads && worker < 15 && nextRead < readGroups)
                PrefetchGroup(base, w, peer, x, nextRead, worker, true LIQUID_TRACE_ARG);
        }
        // Once activations are assigned to the other 12 lanes, a peer
        // owner can publish its empty arrival ahead of return processing.
        const int upcoming = step + 3;
        if (worker < peerOwners && upcoming >= streamLead && upcoming < streamExperts)
            asc_sync_inter_arrive(PIPE_MTE3, rowFlag + upcoming % rowDepth);
        if (step >= streamLead && worker < 16) {
            const int e = step - streamLead;
            if (e == streamExperts - 2) continue;
            const bool final = e == streamExperts - 1;
            const int mark = 3 + 4 * e;
#ifdef DEEPEP_LIQUID_TRACE
            ret.mark(mark);
#endif
            if (!final) WaitProjection(downFlag + e % streamLead);
#ifdef DEEPEP_LIQUID_TRACE
            ret.mark(mark + 1);
#endif
            // Coalesce contiguous code rows to limit public PUT completions.
            // Always flush before releasing the prefix or the final epoch.
            const bool flush = e % 4 == 0 || e + 1 == notifyEnd || e >= streamExperts - 3;
            if (final) {
                asc_sync_inter_wait(PIPE_S, tailReady);
            } else {
                const int slot = e < launchExperts ? (peer == w.rank ? 0 : peer + (peer < w.rank)) : peer;
                const int pos = 16 * e + slot;
                const int begin = pos ? ReadGmBypassDCache(rowEnds + pos - 1) : 0;
                const int end = ReadGmBypassDCache(rowEnds + pos);
                row_quant::ReturnRowsPipelined<false, true>(
                    dot, downChannels, scales, expertIds, txQ, txS, index, begin, end, w.width, 0, 1,
                    e LIQUID_SAMPLE_ARG(Detail(trace, worker) + returnOffset + e * returnWords));
            }
            if (flush) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
                if (!final) Tick(Detail(trace, worker) + returnOffset + e * returnWords + 3);
#endif
                SetFlag<HardEvent::MTE3_S>(6);
                WaitFlag<HardEvent::MTE3_S>(6);
            }
#ifdef DEEPEP_LIQUID_TRACE
            ret.mark(mark + 2);
#endif
            if (worker < 15 && flush) {
                const int limit = ReadGmBypassDCache(sender.prefix + sender.begin + e) - sender.first;
                const bool notify = e + 1 == notifyEnd || final;
                sender.Post(base, w, txQ, limit);
                if (notify) {
                    sender.PublishScales(base, w, txS, limit, final ? returnSignal : prefixReady,
                                         ReadGmBypassDCache(LocalEpoch(base, peer)));
                }
            }
#ifdef DEEPEP_LIQUID_TRACE
            if (worker < 15 && flush) ret.mark(mark + 3);
#endif
        }
        if (step < streamExperts) {
            const int mark = 3 + step * 3;
#ifdef DEEPEP_LIQUID_TRACE
            if (step < streamLead || worker >= 16) act.mark(mark);
#endif
            // The 15 remote owners plus the local return owner can advance
            // their QPs as soon as the matching FC2 expert has finished.
            const int firstWorker = step < streamLead ? 0 : 16;
            if (worker >= firstWorker) {
#ifdef DEEPEP_LIQUID_TRACE
                act.mark(mark + 1);
#endif
                const int begin = step ? ends[step - 1] : 0;
                row_quant::ActivateStripe(
                    dot, channels, rowScales, smooth, codes, scales, begin, ends[step], worker - firstWorker,
                    get_block_num() - firstWorker, step, upFlag + step % streamLead,
                    step + 1 < streamExperts && (step + 1 < streamLead || worker >= peerOwners) LIQUID_SAMPLE_ARG(
                                                    Detail(trace, worker) + activationOffset + step * activationWords));
            }
            const int flag = rowFlag + step % rowDepth;
            if (worker >= firstWorker) asc_sync_inter_arrive(PIPE_MTE3, flag);
            asc_sync_inter_wait(PIPE_MTE3, flag);
            if (DownColumn(step, worker) >= 0) asc_sync_intra_arrive(PIPE_MTE3, activationFlag + step % streamLead);
#ifdef DEEPEP_LIQUID_TRACE
            if (worker >= firstWorker) act.mark(mark + 2);
#endif
        }
    }
    if (worker >= peerOwners)
        QuantizeTail(ends, dot, downChannels, scales, expertIds, txQ, txS, index, w.width LIQUID_TRACE_ARG);
}
#endif

// 执行融合前向的主流水。
// AIC 执行两层投影，AIV0 展开权重，AIV1 负责接收、激活和回传。
// 按本卡行分布选择逐专家或分波调度。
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
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
    const int experts = w.local;
    const int n = w.local == 24 ? 2560 : 3072;
    const int k = w.width;
    const int worker = get_block_idx();
    const int workers = get_block_num();
    // In merged mode RoutePack already placed the local prefix and published
    // peer headers. AIV0 primes the first W4A8 weight tiles while AIV1
    // builds/consumes dispatch ranges and advances GET. Cube starts after its
    // first activation and weight tiles cross their producer events.
    // In the merged path the preceding RoutePack kernel has published the
    // complete INT8 stripe and the source headers. Overlap dispatch and the
    // first five L1 weight tiles in parallel on the two vector subblocks.
    const bool fusedDispatch = w.merged;
    constexpr int prefixDone = 14;
#ifdef __DAV_C310_VEC__
    const bool projectionLane = get_subblockid() == 0;
    if (fusedDispatch && projectionLane) {
        // Post the unused subblock's tickets before touching the L1 ring.
        asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
        asc_sync_inter_arrive(PIPE_MTE3, headFlag);
        asc_sync_inter_arrive(PIPE_MTE3, mapDone);
    }
#else
    constexpr bool projectionLane = true;
#endif
    // A trimmed E0..2 stripe sets the first input boundary at most
    // to the E0 end. With E1/E2 nonempty it cannot be a single-expert
    // stream. Empty experts also force the multi-tile schedule.
    constexpr int upColumns = 2560 / tile;
    static_assert(launchExperts * upColumns >= 28);
    const int localColumn = (worker + rotation) % 28;
    int localExpert = localColumn / upColumns;
    const int localBase = w.rank * experts;
    const int localFirst = fusedDispatch && localBase ? prefix[localBase - 1] : 0;
    const int localStripe = fusedDispatch ? prefix[localBase + launchExperts - 1] - localFirst : 0;
    const bool localWork = localStripe > minHeadRows && localStripe > w.slots / headLoadDivisor;
    const bool prime = fusedDispatch && !localWork;
    // A tiny local E0 cannot fill the first 10 Cube columns. Give them
    // to the busiest later local expert. Preserve the original E0 order
    // for the ordinary FC1 loop and record the replacement in the map.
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
        OpenRing<banks, true>();
        if (localWork) {
            const int count = prefix[localBase] - localFirst;
            if (extraExpert < 0) localHead = count < firstRowsPerSource ? count : firstRowsPerSource;
            // The first two experts own ten columns each. E2 keeps its
            // last two columns for the regular FC1 loop.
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
                asc_store_dev(mark + 31, static_cast<int64_t>(localExpert));
                mark += 12;
                auto* sample = mark + 1;
#else
                mark += 16;
                __gm__ int64_t* sample = nullptr;
#endif
                asc_store_dev(mark, asc_get_system_cycle());
                asc_store_dev(mark + 3, static_cast<int64_t>(localRows));
#endif
                IssueColumn<banks, true, true>(local, ends, dot, localExpert, column, 0, localRows, pos, 0,
                                               true LIQUID_SAMPLE_ARG(sample));
#ifdef __DAV_C310_VEC__
                FinishWeights<banks, true>(0, pos * 2);
#endif
                CloseRing<banks, true>();
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(mark + 2, asc_get_system_cycle());
#endif
                OpenRing<banks, true>();
            }
        }
    }
    if (fusedDispatch) {
#ifdef __DAV_C310_VEC__
        const int vector = 2 * worker + get_subblockid();
        if (get_subblockid() == 1) {
            AscendC::InitSocState();
            if (worker < 15) {
                const int peer = MegaMoeUrma::PeerForOwner(w.rank, worker);
                // Pack has submitted the header and the head. Cover the
                // remaining network wait with the first AIV0 weight loads.
#ifdef DEEPEP_LIQUID_TRACE
                auto* markers =
                    trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + vector) * TraceSpan::words;
                asc_store_dev(markers + 8, asc_get_system_cycle());
#endif
                WaitSource(base, peer, prefixSignal);
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(markers + 9, asc_get_system_cycle());
#endif
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(6);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(6);
            asc_sync_inter_arrive(PIPE_MTE3, prefixDone);
            // Keep all later operations on this peer's AIV1. Hot stripes
            // already sent the suffix from Pack; only short stripes need it.
            if (worker < 15) {
#ifdef DEEPEP_LIQUID_TRACE
                auto* submit =
                    trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + vector) * TraceSpan::words;
                asc_store_dev(submit + 10, asc_get_system_cycle());
#endif
                const int peer = MegaMoeUrma::PeerForOwner(w.rank, worker);
                const int peerBase = peer * w.local;
                const int peerBegin = peerBase ? ReadGmBypassDCache(prefix + peerBase - 1) : 0;
                const int start = ReadGmBypassDCache(prefix + peerBase + launchExperts - 1);
                const int stripe = start - peerBegin;
                const int e0 = ReadGmBypassDCache(prefix + peerBase) - peerBegin;
                const int e1 = ReadGmBypassDCache(prefix + peerBase + 1) - peerBegin - e0;
                if (!TrimFirstPacket(stripe, e0, e1, stripe - e0 - e1, w.slots)) {
                    const int readBegin = ReadBegin(stripe, e0, w.slots);
                    const int stop = ReadGmBypassDCache(prefix + peerBase + readBegin - 1);
                    const uint64_t sequence = ReadGmBypassDCache(LocalEpoch(base, peer));
                    const int target = w.Inbox() + (w.rank * w.slots + start - peerBegin) * w.width;
                    PutWithEpoch<ACLSHMEMX_UDMA_OP_CONFIG_RO>(
                        base, w, peer, middleSignal, sequence, target,
                        reinterpret_cast<__gm__ uint8_t*>(localQ) + start * w.width, (stop - start) * w.width);
                }
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(submit + 11, asc_get_system_cycle());
#endif
            }
#ifdef DEEPEP_LIQUID_TRACE
            auto* mapMarks = trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + vector) * TraceSpan::words;
            asc_store_dev(mapMarks + 22, asc_get_system_cycle());
#endif
            asc_sync_inter_wait(PIPE_S, prefixDone);
            auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
            auto* scale = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
            auto* summaries = reinterpret_cast<__gm__ int32_t*>(scale) + 8 - w.rank * w.local;
            LIQUID_TRACE_SCOPE(TraceStage::Map, vector);
            Simt::VF_CALL<BuildMap<false, 28>>(Simt::Dim3{threads}, summaries, prefix, ends, index, expertIds, stats,
                                               w.rank, w.slots, w.local, q, scale + 32, localQ, localS,
                                               reinterpret_cast<__gm__ uint32_t*>(x), rowScales, w.width, w.merged,
                                               worker, extraExpert);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(5);
            asc_sync_inter_arrive(PIPE_MTE3, mapDone);
            LIQUID_TRACE_MARK(23);
            asc_sync_inter_wait(PIPE_S, mapDone);
        } else {
            LIQUID_TRACE_SCOPE(TraceStage::Map, vector);
            constexpr uint32_t ahead = inputBanks<banks, true> - 1;
            const uint32_t column = localColumn;
            const uint32_t first = column * (3840 / tile);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            auto* detail = Detail(trace, worker);
#endif
            const uint32_t reads = prime ? primedHalves + ahead : 0;
            for (uint32_t i = 0; i < reads; ++i) {
                LoadWeight<banks, true>(packed, params, first + i / 2, i, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                if (i >= ahead) {
                    Produce<banks, true>(i - ahead LIQUID_SAMPLE_ARG(detail + i - ahead)
                                                 LIQUID_SAMPLE_ARG(column % 10 == 0 && i == ahead));
                }
            }
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(timer.record + 6, static_cast<int64_t>(prime ? primedHalves : 0));
#endif
            // Only the paired Cube gates the schedule choice on AIV0.
            // Retire both empty tickets after Cube observed Map ready.
            LIQUID_TRACE_MARK(23);
            asc_sync_intra_wait(PIPE_S, mapDone);
            asc_sync_inter_wait(PIPE_MTE3, prefixDone);
            asc_sync_inter_wait(PIPE_MTE3, mapDone);
        }
        if (get_subblockid() == 1) {
            asc_sync_intra_arrive(PIPE_S, mapDone);
            LIQUID_TRACE_SCOPE(TraceStage::Gather, worker);
            auto* q = reinterpret_cast<__gm__ uint32_t*>(base + w.Inbox());
            auto* s = reinterpret_cast<__gm__ float*>(base + w.Inbox() + 16 * w.slots * w.width);
            GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales, prefix, index, w, 0,
                       HeadRows(ends, experts), worker, workers, base, headSignal, 0 LIQUID_TRACE_ARG);
            PublishInput(headFlag);
        }
#else
        // Local E1/E2 already acquired Map before their FIX.
        if (!localRows || !localExpert) asc_sync_intra_wait(PIPE_S, PeerFlag(1, mapDone));
        // ID 15 is reused by the FC2 tail after the prologue is consumed.
        asc_sync_intra_arrive(PIPE_S, PeerFlag(0, mapDone));
#endif
    }
    Boundary cuts[parts + 1] = {};
    for (int wave = 0; wave < parts; ++wave) cuts[wave + 1] = WaveEnd(ends, experts, wave);
    const bool stream = ExpertStream(ends, experts, w.merged);
    const int tailFrontier = !stream ? TailFrontier(ends, experts, cuts[parts - 1].row, w.merged) : 0;
#ifdef __DAV_C310_CUBE__
    // The fallback discards the speculative column and returns its
    // five L1 credits. The weight producer also reclaims the UB inputs.
    if (prime && !stream) {
        for (uint32_t slot = 0; slot < primedHalves / 2; ++slot) {
            asc_sync_intra_wait(PIPE_MTE1, PeerFlag(0, slot));
            asc_sync_intra_wait(PIPE_MTE1, PeerFlag(0, 2 * stages + slot));
            asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        }
    }
#endif
#ifdef __DAV_C310_VEC__
    if (prime && !stream && get_subblockid() == 0) {
        for (uint32_t i = 0; i < primedReads; ++i) {
            const uint32_t bank = (primedHalves + i) % inputBanks<banks, true>;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bank);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
        }
    }
    // Send the first complete experts of the second wave before quantizing
    // its remaining rows. Empty experts still advance the same event.
    constexpr int earlyEnd = 12;
    constexpr int packetFlag = sendFlag + parts;  // One additional AIV inter-core event.
    const bool split = w.merged && cuts[1].row == ends[7] && cuts[2].row == ends[13];
    const int splitRow = split ? static_cast<int>(ends[earlyEnd - 1]) : cuts[1].row;
    // A long tail of tiny experts keeps AIV0 busy expanding weights.
    // Share the third return only when the remaining FC2 work is small.
    const int tailExperts = experts - cuts[sharedWave + 1].expert;
    const int returnRows = cuts[sharedWave + 1].row - cuts[sharedWave].row;
    // Avoid a third-wave AIV0 handoff if the fourth wave already
    // publishes its own early return.
    const bool shareReturn = experts == 24 && !tailFrontier && returnRows >= 640 && tailExperts <= experts / 3;
    if (get_subblockid() == 1) {
        // The wire splits by expert, the compute waves by actual row count.
        // A hot expert can cover both early waves. Wait for each wire
        // signal only when the next gather needs rows beyond its prefix.
        const int headRows = ends[experts] & ~singleExpertStreamDisabled;
        const int middleRows = ends[MiddleExperts(experts) - 1];
        const int secondRows = ends[SecondExperts(experts) - 1];
        auto* inbox = base + w.Inbox();
        auto* q = reinterpret_cast<__gm__ uint32_t*>(inbox);
        auto* s = reinterpret_cast<__gm__ float*>(inbox + 16 * w.slots * w.width);
        int begin = HeadRows(ends, experts);
        if (!fusedDispatch) {
            LIQUID_TRACE_SCOPE(TraceStage::Gather, worker);
            GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales, prefix, index, w, 0,
                       begin, worker, workers, base, headSignal, 0 LIQUID_TRACE_ARG);
            PublishInput(headFlag);
        }
        const int owner = worker < 15 ? MegaMoeUrma::PeerForOwner(w.rank, worker) : w.rank;
        // Large case3 cross-rank edges consume the bounded pushed prefix
        // first, then submit GETs only for ranges required by upcoming FC1
        // waves.
        const bool queueReads = w.merged && DirectPull(w.rank, owner, w.slots, w.local);
        const bool demandReads = queueReads && !stream;
        const int pushedRows = queueReads ? ends[hotPush - 1] : 0;
        // An untrimmed head may already include E2. Anchor the first
        // source-ready check at the first possible GET, even on empty peers.
        const int frontier = begin > pushedRows ? begin : pushedRows;
        const int totalRows = ends[experts - 1];
        // When the first push covers a wave but most remaining rows
        // belong to later read groups, retain the one-wave lookahead.
        const bool lateHeavy = pushedRows * 100 >= totalRows * 25 && ends[readCuts[3] - 1] * 100 < totalRows * 60;
        const bool earlyHot = ends[0] * 4 >= totalRows;
        const bool exact = demandReads && !lateHeavy && !earlyHot;
#ifdef DEEPEP_LIQUID_TRACE
        // Words 82..89 hold GET submissions. Four-wave reads also need
        // their actual row interval and the wait for each completion target.
        auto* readMarks =
            trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words;
        if (queueReads) {
            asc_store_dev(readMarks + 90, static_cast<int64_t>(exact ? 2 : demandReads ? 1 : 0));
            asc_store_dev(readMarks + 92, static_cast<int64_t>(0));
            if (demandReads) {
                asc_store_dev(readMarks + 93, static_cast<int64_t>(earlyHot ? 2 : 1));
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
            if (required > submittedGroup && !submittedGroup) WaitSource(base, owner, headSignal);
            for (; submittedGroup < required;)
                PrefetchGroup(base, w, owner, x, ++submittedGroup, worker, false LIQUID_TRACE_ARG);
        };
        // A single AIV1 owns the second push and every GET on its QP.
        if (demandReads && !exact) {
            submitUntil(earlyHot ? 2 : 1);
        } else if (queueReads && stream) {
#ifdef DEEPEP_LIQUID_TRACE
            auto* getMarks =
                trace + (static_cast<int>(TraceStage::Map) * TraceSpan::lanes + 2 * worker + 1) * TraceSpan::words;
            asc_store_dev(getMarks + 24, asc_get_system_cycle());
#endif
            WaitSource(base, owner, headSignal);
            PrefetchGroup(base, w, owner, x, 1, worker, true LIQUID_TRACE_ARG);
        }
        if (stream) {
#ifdef DEEPEP_LIQUID_TRACE
            auto* marks = trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words;
            asc_store_dev(marks + 4, asc_get_system_cycle());
#endif
            // Trace segment 3 stays clear of the GET queue timestamps.
            GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales, prefix, index, w, begin,
                       ends[pushedExperts - 1], worker, workers, base, middleSignal, 3 LIQUID_TRACE_ARG);
            PublishInput(gatherFlag);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(marks + 5, asc_get_system_cycle());
#endif
        }
        if (stream) {
#ifdef DEEPEP_LIQUID_TRACE
            auto* record =
                trace + (static_cast<int>(TraceStage::Gather) * TraceSpan::lanes + worker) * TraceSpan::words;
            asc_store_dev(record + 2, asc_get_system_cycle());
#endif
            CopyLocalTail(base, w, prefix, localQ, x, worker);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(record + 3, asc_get_system_cycle());
#endif
        }
        // With a long E0, cover two GET groups with the first gather and
        // submit the rest after publishing the first wave. Quiet also
        // retires any later groups that have already been submitted.
        for (int cut = 0; !stream && cut < 3; ++cut) {
            const int end = cut == 2 ? cuts[parts].row : cuts[cut + 1].row;
            const int required = demandReads && !exact ? requiredFor(end) : 0;
            if (demandReads && !exact) submitUntil(required);
            const int from = begin > frontier ? begin : frontier;
            const bool needsRead = exact && end > from;
#ifdef DEEPEP_LIQUID_TRACE
            auto* cutMarks = readMarks + 96 + 4 * cut;
            const bool checkCq = needsRead || required > settledGroup;
            if (demandReads) {
                const int64_t range =
                    needsRead ? (static_cast<int64_t>(from) << 32) | end : (checkCq ? submittedGroup : required);
                asc_store_dev(cutMarks, range);
            }
#endif
            if (needsRead) {
                if (from == frontier) {
#ifdef DEEPEP_LIQUID_TRACE
                    asc_store_dev(readMarks + 91, asc_get_system_cycle());
#endif
                    WaitSource(base, owner, headSignal);
                }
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
            asc_store_dev(record + 8 + (cut + 1) * 46, static_cast<int64_t>(0));
            asc_store_dev(record + 2 + 2 * cut, asc_get_system_cycle());
#endif
            if (begin < end) {
                GatherRuns(q, s, localQ, localS, reinterpret_cast<__gm__ uint32_t*>(x), rowScales, prefix, index, w,
                           begin, end, worker, workers, base, signal, cut + 1 LIQUID_TRACE_ARG);
                begin = end;
            }
#ifdef DEEPEP_LIQUID_TRACE
            if (checkCq) asc_store_dev(cutMarks + 1, asc_get_system_cycle());
#endif
            if (needsRead || required > settledGroup) {
                MegaMoeUrma::Quiet(owner);
                settledGroup = submittedGroup;
                SetFlag<HardEvent::S_MTE3>(0);
                WaitFlag<HardEvent::S_MTE3>(0);
            }
#ifdef DEEPEP_LIQUID_TRACE
            if (checkCq) asc_store_dev(cutMarks + 2, asc_get_system_cycle());
#endif
            PublishInput(gatherFlag + cut);
#ifdef DEEPEP_LIQUID_TRACE
            if (demandReads) asc_store_dev(cutMarks + 3, asc_get_system_cycle());
#endif
            if (demandReads && !exact && cut < 2) {
                const int next = cut == 0 ? cuts[2].row : cuts[parts].row;
                submitUntil(earlyHot ? readGroups - 1 : requiredFor(next));
            }
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(record + 3 + 2 * cut, asc_get_system_cycle());
#endif
        }
        ReturnPeer sender;
        if (worker < 15) {
            // Retire empty edges too, before return can release the peer.
#ifdef DEEPEP_LIQUID_TRACE
            auto* dispatch =
                trace + (static_cast<int>(TraceStage::Dispatch) * TraceSpan::lanes + worker) * TraceSpan::words;
            asc_store_dev(dispatch + 6, asc_get_system_cycle());
#endif
            WaitSource(base, owner, RequiredSignal(w, owner, tailSignal));
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(dispatch + 8, asc_get_system_cycle());
#endif
            // The merged path retains the source buffers through the final
            // Return Quiet. The stream consumes queued GETs by completion group.
            if (!w.merged) DrainDispatch(w, worker LIQUID_TRACE_ARG);
            sender.Init(base, w, worker);
        }
        if (stream) {
            StreamEpilogue(sender, w, base, x, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, txQ,
                           txS, index, downChannels LIQUID_TRACE_ARG);
            return;
        }
        // Finish SwiGLU for wave 2 before posting the first return.
        // Cube can issue FC2 for wave 0 as soon as FC1 wave 2 finishes.
        for (int wave = 0; wave <= parts; ++wave) {
            if (wave < parts) {
                LIQUID_TRACE_SCOPE(TraceStage::ActivationQuant, worker);
                LIQUID_TRACE_MARK(3 + 3 * wave);
                WaitProjection<true>(upFlag + wave);
                LIQUID_TRACE_MARK(4 + 3 * wave);
                int beginRow = cuts[wave].row;
                int endRow = cuts[wave + 1].row;
                int lane = worker, lanes = workers;
                // Fifteen lanes just submitted the first return. Give them
                // a shorter final activation stripe to offset that delay.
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
                    // WaitProjection has already acquired this wave's FIX.
                    // The entire slice can reuse E0's channel vector.
                    WaitFlag<HardEvent::MTE2_S>(7);
                    const int chunk = lanes * (streamMaxRows / 12);
                    for (int first = beginRow; first < endRow; first += chunk) {
                        const int stop = first + chunk < endRow ? first + chunk : endRow;
                        row_quant::ActivateStripe(dot, channels, rowScales, smooth, codes, scales, first, stop, lane,
                                                  lanes, 0, -1, false);
                    }
                } else {
                    row_quant::ProjectRows<Activation, true>(dot, channels, rowScales, expertIds, smooth, codes, scales,
                                                             nullptr, beginRow, endRow, n / 2, lane, lanes, k);
                }
                PublishInput(activationFlag + wave);
                LIQUID_TRACE_MARK(5 + 3 * wave);
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(timer.record + 2, static_cast<int64_t>(parts));
#endif
            }
            if (wave < 2) continue;
            const int previous = wave - 2;
            // Consume FC2 wave ``previous`` after a two-wave lead. That lead
            // lets FC2 finish while earlier output waves are already being
            // quantized and published by their owning AIVs.
            LIQUID_TRACE_SCOPE(TraceStage::ReturnQuant, blocks + worker);
            LIQUID_TRACE_MARK(3 + 3 * previous);
            WaitProjection<true>(downFlag + previous);
            LIQUID_TRACE_MARK(4 + 3 * previous);
#ifdef DEEPEP_LIQUID_TRACE
            if (previous == 1) {
                asc_store_dev(timer.record + 21, static_cast<int64_t>(0));
                asc_store_dev(timer.record + 23, static_cast<int64_t>(0));
            }
#endif
            if (split && previous == 1) {
                row_quant::ReturnRowsPipelined<true>(dot, downChannels, scales, expertIds, txQ, txS, index, cuts[1].row,
                                                     splitRow, k, worker, workers);
                LIQUID_TRACE_MARK(21);
                asc_sync_inter_arrive(PIPE_MTE3, packetFlag);
                asc_sync_inter_wait(PIPE_S, packetFlag);
                LIQUID_TRACE_MARK(22);
                if (worker < 15) {
                    const int limit = ReadGmBypassDCache(sender.prefix + sender.begin + earlyEnd - 1) - sender.first;
                    sender.Post(base, w, txQ, limit);
                    LIQUID_TRACE_MARK(23);
                }
            }
            const int end = cuts[previous + 1].row;
            const int producers = shareReturn && previous == sharedWave ? 2 * workers : workers;
            if (split && previous == 1) {
                row_quant::ReturnRowsPipelined(dot, downChannels, scales, expertIds, txQ, txS, index, splitRow, end, k,
                                               worker, producers);
            } else {
                row_quant::ReturnRowsPipelined<true>(dot, downChannels, scales, expertIds, txQ, txS, index,
                                                     previous == 1 ? splitRow : cuts[previous].row, end, k, worker,
                                                     producers);
            }
            LIQUID_TRACE_MARK(5 + 3 * previous);
            asc_sync_inter_arrive(PIPE_MTE3, sendFlag + previous);
            asc_sync_inter_wait(PIPE_S, sendFlag + previous);
            if (worker < 15) {
                const int limit = ReturnPrefix(sender.prefix, expertIds, index, sender.first, sender.begin, sender.peer,
                                               w.slots, end, w.merged, extraExpert);
                LIQUID_TRACE_MARK(12 + 2 * previous);
                const bool advance = w.merged && previous == 2 && end >= ends[notifyEnd - 1];
                sender.Post(base, w, txQ, limit);
                if (w.merged && (previous == parts - 2 || (previous >= 0 && limit - sender.scalesSent >= 1)))
                    sender.PostProgress(base, w, txS, limit);
                if (advance) PublishEpoch(base, w.rank, sender.peer, prefixReady);
                LIQUID_TRACE_MARK(13 + 2 * previous);
            }
        }
        if (tailFrontier) {
#ifdef DEEPEP_LIQUID_TRACE
            auto* last = trace + (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker) *
                                     TraceSpan::words;
            asc_store_dev(last + 24, asc_get_system_cycle());
#endif
            WaitProjection<true>(downFlag + parts - 1);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(last + 25, asc_get_system_cycle());
#endif
            row_quant::ReturnRowsPipelined<true>(dot, downChannels, scales, expertIds, txQ, txS, index,
                                                 cuts[parts - 1].row, tailFrontier, k, worker, workers);
#ifdef DEEPEP_LIQUID_TRACE
            asc_store_dev(last + 26, asc_get_system_cycle());
#endif
            asc_sync_inter_arrive(PIPE_MTE3, sendFlag + parts - 1);
            asc_sync_inter_wait(PIPE_S, sendFlag + parts - 1);
            if (worker < 15) {
                const int limit = ReturnPrefix(sender.prefix, expertIds, index, sender.first, sender.begin, sender.peer,
                                               w.slots, tailFrontier, w.merged, extraExpert);
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(last + 27, asc_get_system_cycle());
#endif
                sender.Post(base, w, txQ, limit);
                sender.PostProgress(base, w, txS, limit);
#ifdef DEEPEP_LIQUID_TRACE
                asc_store_dev(last + 28, asc_get_system_cycle());
#endif
            }
        }
        return;
    }
    // Only a shared third return needs this AIV0 to publish rows.
    // Post the empty contributions now and consume the events after
    // feeding weights. This keeps weight production off the wait path.
    if (tailFrontier) asc_sync_inter_arrive(PIPE_MTE3, sendFlag + parts - 1);
    if (!stream && split) asc_sync_inter_arrive(PIPE_MTE3, packetFlag);
    const int emptyEnd = stream ? gatherFlag + readGroups : sendFlag + (shareReturn ? sharedWave : parts - 1);
    for (int flag = fusedDispatch ? headFlag + 1 : headFlag; flag < emptyEnd; ++flag)
        asc_sync_inter_arrive(PIPE_MTE3, flag);
#endif
    // Give activation two waves of FC1 work to hide behind. AIV0 follows
    // the same order as Cube without waiting on activation or gather.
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
        StreamGmm<banks>(up, reduce, ends, dot, sequence LIQUID_TRACE_ARG);
#ifdef __DAV_C310_VEC__
        FinishWeights<banks, true>(0, sequence * 2 LIQUID_SAMPLE_ARG(Detail(trace, worker)));
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        Tick(Detail(trace, worker) + sequence * 2);
#endif
#endif
        CloseRing<banks, true>();
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_CUBE__)
        auto* record = trace + (static_cast<int>(TraceStage::Gmm1) * TraceSpan::lanes + worker) * TraceSpan::words;
        asc_store_dev(record + 176, asc_get_system_cycle());
#endif
#ifdef __DAV_C310_VEC__
        // Finish reading the last weight banks before reusing UB.
        PipeBarrier<PIPE_ALL>();
        QuantizeTail(ends, dot, downChannels, scales, expertIds, txQ, txS, index, w.width LIQUID_TRACE_ARG);
        for (int flag = headFlag; flag < emptyEnd; ++flag) asc_sync_inter_wait(PIPE_MTE3, flag);
        for (int i = 0; i < rowDepth; ++i) asc_sync_inter_wait(PIPE_MTE3, rowFlag + i);
#endif
        return;
    }
    // Derive the schedule from this rank's map on both Cube and AIV0.
    // The contiguous FC2 quotas require one M tile per expert and complete
    // experts at the 8, 14 and 19 boundaries. Other routes use round robin.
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
    asc_store_dev(schedule + 189, static_cast<int64_t>(linear ? 1 : localWork ? 15 : 0));
#endif
    if (localWork) {
        // Offset FC2 by half the lanes and spread consecutive columns.
        // 15 and 28 are coprime, so each task has exactly one owner.
        reduce.task = (worker * 15 + 14) % 28;
    }
    constexpr int lead = 2;
    for (int wave = 0; wave < parts + lead; ++wave) {
        if (wave < parts) {
            // Skip the precomputed E0 prefix in the first FC1 wave.
            // Preserve the original row boundaries for activation and FC2.
            Boundary first = cuts[wave];
            if (first.row < localHead) first.row = localHead;
            RunGmm<banks, Pass::Up>(up, ends, dot, experts, first, cuts[wave + 1], wave, sequence LIQUID_TRACE_ARG,
                                    nullptr, linear, localWork ? prefix + localBase : nullptr, 0, extraExpert);
        }
        if (wave >= lead) {
            const int ready = wave - lead;
            RunGmm<banks, Pass::Down>(reduce, ends, dot, experts, cuts[ready], cuts[ready + 1], ready,
                                      sequence LIQUID_TRACE_ARG, nullptr, linear, nullptr,
                                      ready == parts - 1 ? tailFrontier : 0);
        }
    }
#ifdef __DAV_C310_VEC__
    FinishWeights<banks, true>(0, sequence * 2);
#endif
    CloseRing<banks, true>();
#ifdef __DAV_C310_VEC__
#ifdef DEEPEP_LIQUID_TRACE
    // AIV1 owns words 0..17 and 21..23. AIV0 records the shared batch in 18..20.
    auto* helper = trace +
                   (static_cast<int>(TraceStage::ReturnQuant) * TraceSpan::lanes + blocks + worker) * TraceSpan::words +
                   18;
    asc_store_dev(helper, shareReturn ? asc_get_system_cycle() : static_cast<int64_t>(0));
#endif
    for (int flag = headFlag; flag < emptyEnd; ++flag) asc_sync_inter_wait(PIPE_MTE3, flag);
    if (split) asc_sync_inter_wait(PIPE_MTE3, packetFlag);
    WaitProjection(downFlag + sharedWave);
    if (shareReturn) {
        // Retire outstanding weight stores before reusing UB for quantization.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(helper + 1, asc_get_system_cycle());
#endif
        row_quant::ReturnRowsPipelined(dot, downChannels, scales, expertIds, txQ, txS, index, cuts[sharedWave].row,
                                       cuts[sharedWave + 1].row, k, worker + workers, 2 * workers);
#ifdef DEEPEP_LIQUID_TRACE
        asc_store_dev(helper + 2, asc_get_system_cycle());
#endif
        asc_sync_inter_arrive(PIPE_MTE3, sendFlag + sharedWave);
        asc_sync_inter_wait(PIPE_MTE3, sendFlag + sharedWave);
    }
    // AIV1 can publish the final prefix only after all shared-wave
    // writers, including this AIV0, have finished their stores.
    if (tailFrontier) asc_sync_inter_wait(PIPE_MTE3, sendFlag + parts - 1);
#endif
#endif
}
}  // namespace liquid256::gmm

// 按输入规模选择短批或分组计算内核，并查询当前运行时的 QP 数量以决定能否交替预取。
// Querying runtime QP capacity lets an older SHMEM runtime safely use the
// single-queue path even when the JIT kernel was built with split-GET support.
extern "C" void liquid_gmm_activation(void* stream, int8_t* x, uint8_t* packed, uint8_t* params, int64_t* ends,
                                      int32_t* dot, float* channels, float* rowScales, int32_t* expertIds,
                                      float* smooth, int8_t* codes, float* scales, int32_t* completion, uint8_t* base,
                                      int32_t* prefix, uint32_t* localQ, float* localS, int8_t* txQ, float* txS,
                                      int32_t* index, uint8_t* down, uint8_t* downParams, float* downChannels, int rank,
                                      int slots, int width, int local, int capacitySlots,
                                      int merged LIQUID_TRACE_HOST_PARAM)
{
    if (slots <= liquid256::StandaloneSlots(local)) {
        if (local == 24) {
            liquid256::gmm::LiquidShortMix<3840, 1280, 3><<<28, nullptr, stream>>>(
                x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, completion, down,
                downParams, downChannels, txQ, txS, index, local LIQUID_TRACE_ARG);
        } else {
            liquid256::gmm::LiquidShortMix<4096, 1536, 4><<<28, nullptr, stream>>>(
                x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, completion, down,
                downParams, downChannels, txQ, txS, index, local LIQUID_TRACE_ARG);
        }
        return;
    }
    liquid256::Wire wire{rank, slots, width, local, capacitySlots, merged};
#if !defined(__NPU_DEVICE__)
    // The host runtime may be an older wheel with only QP0. Never index
    // extra QPs based solely on the version of the JIT kernel.
    uint32_t qpCount = 0;
    if (merged) {
        // The JIT library can be loaded before SHMEM is initialized.
        static const auto query =
            reinterpret_cast<decltype(&aclshmemx_get_qp_num)>(dlsym(RTLD_DEFAULT, "aclshmemx_get_qp_num"));
        wire.splitReads = query && query(ACLSHMEM_DATA_OP_UDMA, &qpCount) == 0 && qpCount >= 3;
    }
#endif
    // A third input bank keeps two K tiles prefetched during head gather.
    if (local == 40 || slots >= 256 * 8) {
        liquid256::gmm::LiquidGmmActivation<3><<<28, nullptr, stream>>>(
            x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, base, prefix, localQ,
            localS, txQ, txS, index, down, downParams, downChannels, completion, wire LIQUID_TRACE_ARG);
    } else {
        liquid256::gmm::LiquidGmmActivation<2><<<28, nullptr, stream>>>(
            x, packed, params, ends, dot, channels, rowScales, expertIds, smooth, codes, scales, base, prefix, localQ,
            localS, txQ, txS, index, down, downParams, downChannels, completion, wire LIQUID_TRACE_ARG);
    }
}

#endif
