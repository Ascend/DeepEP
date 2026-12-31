#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_int4_transport.hpp"
#include "kernels/mega_moe_urma/epilogue/block_epilogue_activation_int4.hpp"

namespace MegaMoeInt4 {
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
    const bool localFirst = merged && (expert < launchExperts || expert == extraExpert) && source == begin / case3Local;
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
__aicore__ inline void LiquidReturn(__gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                      __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
                      __gm__ int8_t* codes, __gm__ float* scales, Wire w LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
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
}  // namespace MegaMoeInt4
