#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_int4_transport.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/mega_moe_int4_grouped_matmul.hpp"

namespace liquid256 {
#ifdef __DAV_C310_VEC__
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
                                                  scales + (fieldsPerRow * first + peer * 32) * 4, (32 + fieldsPerRow * rows) * 4);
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
__aicore__ inline void LiquidSend(__gm__ uint8_t* base, __gm__ int32_t* ends, __gm__ uint8_t* codes,
                                                 __gm__ uint8_t* scales, Wire w, int returning LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    // 初始化本核的搬运和向量指令状态，准备处理这一批数据。
    AscendC::InitSocState();
    // 从 16 张卡中跳过本卡，为负责通信的核分配一张远端卡。
    const int peer = MegaMoeUrma::PeerForOwner(w.rank, get_block_idx());
    // 根据这批的路由数量选择一次发送还是先发一部分。
    if (!returning && w.slots > StandaloneSlots(w.local)) {
        // 先发布专家行数和第一层最早能用的输入，其余数据分段交付。
        PostDispatch(base, ends, codes, scales, w, peer, false LIQUID_TRACE_ARG);
        return;
    }
    // 根据发送方向把耗时记在输入分发或结果回传这一段。
    LIQUID_TRACE_SCOPE(returning ? TraceStage::Return : TraceStage::Dispatch, get_block_idx());
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
    // 给完成通知和待发数据各留一段空间，组包时就不会互相覆盖。
    pipe.InitBuffer(storage, MegaMoeUrma::kSignalCopyBytes + packetBytes);
    // 从片上临时区取一小块空间，专门用来交换本轮的完成消息。
    auto signal = storage.Get<uint64_t>();
    // 本轮回传前，双方都已用完输入区。下一轮要先交换新输入，才可以覆盖这次的回传结果。
    // 记下开始整理本次收发数据的时刻。
    LIQUID_TRACE_MARK(2);
    if (returning) {
        // 根据每卡的专家总数，定位这张来源卡发来的整行计数表。
        ends = reinterpret_cast<__gm__ int32_t*>(base + 4096) + peer * w.Experts();
    }
    const int dest = returning ? w.rank : peer;
    const int begin = dest * w.local;
    // 用前一个专家的结束行，算出这张卡的数据从哪里开始。
    const int first = begin ? AscendC::ReadGmBypassDCache(ends + begin - 1) : 0;
    // 用最后一个专家的结束行减去起点，得到本次要发送的行数。
    const int count = AscendC::ReadGmBypassDCache(ends + begin + w.local - 1) - first;
    // 分发时送到输入区，回传时写到结果区，防止两批数据互相覆盖。
    const int offset = returning ? w.Return() : w.Inbox();
    const int capacity = returning ? w.slots : 16 * w.slots;
    const int src = returning ? peer * w.slots : first;
    const int dst = returning ? first : w.rank * w.slots;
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
    if (!returning) {
        // 只取目标卡负责的专家边界和前一个边界，起始地址向前对齐到 32 字节。
        const int start = begin ? (begin - 1) / 8 * 8 : 0;
        // 只发送对方负责的专家区间和它前面的边界，减少传输量。
        MegaMoeUrma::Put(base, 4096 + (w.rank * w.Experts() + start) * 4,
                         reinterpret_cast<__gm__ uint8_t*>(ends + start), (begin + w.local - start) * 4, peer);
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
    // 即使本轮两个方向都没有数据，也要让双方确认同一轮已经结束。
    PeerHandshake(base, w.rank, peer, signal);
#endif
}
}  // namespace liquid256
