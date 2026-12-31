#pragma once

#include <type_traits>
#include "kernels/mega_moe_urma/common/mega_moe_int4_transport.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/block_prologue_int4.hpp"

namespace MegaMoeInt4 {
// 输入很少时，将输入行、专家编号和路由权重合在一起发给各张卡。
// 每张卡挑出自己负责的行，算完两层后先把同一条输入的本卡结果加起来，只发回一份。
// 原卡按卡号顺序合并各份结果。这样可以减少短批量时的建表和传输开销。
#ifdef __DAV_C310_VEC__
// 专家编号只有 0 到 383，另用 -1 表示忽略。改用 16 位存放，编号和计数表就能一起放进前 8 KiB。
template <int bs>
using MapId = std::conditional_t<(bs > wideMapLimit), int16_t, int32_t>;

// 每个专家编号只占两个字节，省下的位置用来记录每个专家收到了多少行。
__simd_vf__ inline void PackMapIds(__ubuf__ int32_t* src, __ubuf__ int16_t* dst, uint16_t vectors)
{
    using namespace AscendC::Reg;
    // 选中这一组里所有专家编号，准备一起压缩。
    auto mask = CreateMask<int32_t, MaskPattern::ALL>();
    for (uint16_t v = 0; v < vectors; ++v) {
        RegTensor<int32_t> words;
        // 逐组取出 32 位的专家编号，把这些编号集中存到更小的空间。
        LoadAlign(words, src + 64 * v);
        // 每个编号只保留低 16 位，足以表示全部专家和表示跳过的 -1。
        StoreAlign<int16_t, StoreDist::DIST_PACK_B32>(dst + 64 * v, reinterpret_cast<RegTensor<int16_t>&>(words), mask);
    }
}

// 把每条输入选中的专家名单分给多个核去查。即使很多行选了同一位专家，也有多个核一起干活。
template <int bs>
__simt_callee__ inline void SlotMap(__ubuf__ MapId<bs>* ids, __gm__ uint8_t* inbox, __gm__ int64_t* ends,
                                    __gm__ int32_t* map, __gm__ int32_t* experts, __gm__ int32_t* stats,
                                    __gm__ int8_t* q, __gm__ float* scales, int rank, int physical)
{
    constexpr int w = case3Width, slots = bs * 8, total = 16 * slots, stride = bs * w + slots * 8 + ((bs + 7) / 8) * 32;
    // 按线程编号分摊专家编号的检查，避免每个线程都读一遍完整路由。
    const int tid = Simt::GetThreadIdx<0>(), lane = tid % 32, block = physical;
    const int e0 = rank * case3Local;
    for (int item = block * 8 + tid / 32; item < total + case3Local; item += blocks * 8) {
        const bool slot = item < total;
        const int key = slot ? ids[item] : e0 + item - total;
        if (key < e0 || key >= e0 + case3Local) continue;
        int n = 0, same = 0;
        for (int j = lane; j < total; j += 32) {
            const int id = ids[j];
            n += (id >= e0 && id < key) || (id == key && (!slot || j < item));
            same += id == key;
        }
        // 汇总排在当前输入之前的命中次数，得到它应该写入的行号。
        const int row = Simt::WarpReduceAddSync(n);
        if (!slot) {
            // 数出当前专家一共收到多少行，给后面的矩阵乘划定范围。
            const int count = Simt::WarpReduceAddSync(same);
            if (!lane) {
                ends[key - e0] = row;
                if (stats) stats[key - e0] = static_cast<uint32_t>(stats[key - e0]) + count;
            }
            continue;
        }
        int token = (item % slots) / 8;
        auto* packet = inbox + (item / slots) * stride;
        // 用八个标记记下同一条输入有哪些路由落在本卡，回传时可一次合并。
        uint32_t peers = 0;
        if constexpr (bs > 1) {
            const int id = ids[(item & ~7) + (lane & 7)];
            // 把同一条输入落在本卡的专家位置记成八个标记，回传时据此判断要合并几项。
            peers = Simt::WarpBallotSync(lane < 8 && id >= e0 && id < e0 + case3Local);
        }
        if (!lane) {
            map[row] = item | (peers << 12) | ((key - e0) << 20);
            map[total + item] = row;
            if constexpr (bs > 1)
                map[2 * total + row] = reinterpret_cast<__gm__ int32_t*>(packet + bs * w + slots * 4)[item % slots];
            experts[row] = key - e0;
            scales[row] = *reinterpret_cast<__gm__ float*>(packet + bs * w + slots * 8 + 4 * token);
        }
        auto* src = reinterpret_cast<__gm__ uint4*>(packet + token * w);
        auto* dst = reinterpret_cast<__gm__ uint4*>(q + row * w);
        for (int i = lane; i < w / 16; i += 32) dst[i] = src[i];
    }
}

// 为本卡每个专家并行收集命中槽位，构造连续的投影输入和回传映射。
template <int bs>
__simt_callee__ inline void ExpertMap(__ubuf__ MapId<bs>* ids, __gm__ uint8_t* inbox, __gm__ int64_t* ends,
                                      __gm__ int32_t* map, __gm__ int32_t* experts, __gm__ int32_t* stats,
                                      __gm__ int8_t* q, __gm__ float* scales, int rank, int physical)
{
    constexpr int w = case3Width, slots = bs * 8, total = 16 * slots, stride = bs * w + slots * 8 + ((bs + 7) / 8) * 32;
    constexpr int chunks = (total + 255) / 256;
    // 按线程编号分摊专家编号的检查，避免每个线程都读一遍完整路由。
    const int tid = Simt::GetThreadIdx<0>(), lane = tid % 32, warp = tid / 32, block = physical;
    const int e = block % case3Local, key = rank * case3Local + e;
    auto* partial = reinterpret_cast<__ubuf__ int32_t*>(ids + total);
    auto* hits = reinterpret_cast<__ubuf__ uint16_t*>(partial + 16);
    // 本卡实际命中数不超过本批路由位置数的 1.25 倍时，才按专家分配建表工作。
    static_assert(total * sizeof(MapId<bs>) + 64 + slots * 5 / 4 * sizeof(uint16_t) <= 8192);
    uint32_t masks[chunks];
    int lower = 0, count = 0;
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        const int i = (warp * chunks + j) * 32 + lane, id = i < total ? ids[i] : -1;
        lower += id >= rank * case3Local && id < key;
        // 让每组线程一起标出命中当前专家的位置。
        masks[j] = Simt::WarpBallotSync(id == key);
        // 数出标记中的有效位置，得到命中总数或当前输入在这一组的次序。
        count += Simt::Popc(masks[j]);
    }
    // 数出编号比当前专家小的输入行，确定本专家从哪一行开始。
    const int less = Simt::WarpReduceAddSync(lower);
    if (!lane) {
        partial[warp] = less;
        partial[8 + warp] = count;
    }
    // 等每组线程都写好小计，再把小计加在一起。
    Simt::ThreadBarrier();
    // 合计各组的统计结果，得到这个专家在整张表里的起始行。
    const int base = Simt::WarpReduceAddSync(lane < 8 ? partial[lane] : 0);
    // 算出当前专家的总行数，方便确定它的结束位置。
    const int sum = Simt::WarpReduceAddSync(lane < 8 ? partial[8 + lane] : 0);
    // 统计前面几组已经占用的行数，给本组留出独立的写入范围。
    int before = Simt::WarpReduceAddSync(lane < warp ? partial[8 + lane] : 0);
    if (!tid && block < case3Local) {
        ends[e] = base + sum;

        if (stats) stats[e] = static_cast<uint32_t>(stats[e]) + sum;
    }
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        uint32_t mask = masks[j];
        // 数出标记中的有效位置，得到命中总数或当前输入在这一组的次序。
        if (mask & (1U << lane)) hits[before + Simt::Popc(mask & ((1U << lane) - 1))] = (warp * chunks + j) * 32 + lane;
        // 跳过这一组已经填好的位置，下一组接着往后写。
        before += Simt::Popc(mask);
    }
    // 等所有线程看到相同的统计结果，再按统一的行号安排输入。
    Simt::ThreadBarrier();
    for (int h = warp + 8 * (block / case3Local); h < sum; h += 16) {
        const int item = hits[h], token = (item % slots) / 8;
        auto* packet = inbox + (item / slots) * stride;
        // 用八个标记记下同一条输入有哪些路由落在本卡，回传时可一次合并。
        uint32_t peers = 0;
        if constexpr (bs > 1) {
            const int id = ids[(item & ~7) + (lane & 7)];
            // 把同一条输入落在本卡的专家位置记成八个标记，回传时据此判断要合并几项。
            peers = Simt::WarpBallotSync(lane < 8 && id >= rank * case3Local && id < (rank + 1) * case3Local);
        }
        if (!lane) {
            map[base + h] = item | (peers << 12) | (e << 20);
            map[total + item] = base + h;
            if constexpr (bs > 1)
                map[2 * total + base + h] =
                    reinterpret_cast<__gm__ int32_t*>(packet + bs * w + slots * 4)[item % slots];
            experts[base + h] = e;
            scales[base + h] = *reinterpret_cast<__gm__ float*>(packet + bs * w + slots * 8 + 4 * token);
        }
        auto* a = reinterpret_cast<__gm__ uint4*>(packet + token * w);
        auto* out = reinterpret_cast<__gm__ uint4*>(q + (base + h) * w);
        for (int i = lane; i < w / 16; i += 32) out[i] = a[i];
    }
}

// 统计本卡短包命中量，在按专家建表和按槽位建表之间选择。
template <int bs>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void TokenMap(__ubuf__ MapId<bs>* ids, __gm__ uint8_t* inbox,
                                                                  __gm__ int64_t* ends, __gm__ int32_t* map,
                                                                  __gm__ int32_t* experts, __gm__ int32_t* stats,
                                                                  __gm__ int8_t* q, __gm__ float* scales, int rank,
                                                                  int physical)
{
    // 按线程编号分摊专家编号的检查，避免每个线程都读一遍完整路由。
    const int block = physical, tid = Simt::GetThreadIdx<0>(), lane = tid % 32, warp = tid / 32;
    // 输入分布均匀时让两个核一起整理一个专家。某张卡特别忙时，将每个路由位置分给不同的核。
    bool dense = false;
    if constexpr (bs > 1) {
        int local = 0;
#pragma unroll
        for (int i = tid; i < 16 * bs * 8; i += threads) local += (ids[i] >= rank * case3Local && ids[i] < (rank + 1) * case3Local);
        // 先在每组线程内统计有多少次路由落到本卡。
        int partial = Simt::WarpReduceAddSync(local);
        auto* count = reinterpret_cast<__ubuf__ int32_t*>(ids + 16 * bs * 8);
        if (!lane) count[warp] = partial;
        // 等每组线程都写好小计，再把小计加在一起。
        Simt::ThreadBarrier();
        // 把各组的计数相加，用总行数判断工作是否过度集中在本卡。
        int rows = Simt::WarpReduceAddSync(lane < 8 ? count[lane] : 0);
        dense = rows <= bs * 8 * 5 / 4;
        // 等所有线程看到相同的统计结果，再按统一的行号安排输入。
        Simt::ThreadBarrier();
    }
    if (dense) {
        // 命中分布较均匀时，每个专家交给两个核一起整理输入。
        if (block < 48) ExpertMap<bs>(ids, inbox, ends, map, experts, stats, q, scales, rank, physical);
    } else
        // 大量输入集中在本卡时，按路由位置分工，避免一个热门专家拖住其他核。
        SlotMap<bs>(ids, inbox, ends, map, experts, stats, q, scales, rank, physical);
}
#endif

#ifdef __DAV_C310_VEC__
// 直接向对称区写入轮次并等待对端确认，防止跨轮读取旧包。
__aicore__ inline void DirectEpoch(__gm__ uint8_t* base, int rank, int peer)
{
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(base + (16 + peer) * signalStride);
    // 从本地保存的上轮编号加一，得到和这张卡交换的新编号。
    uint64_t seq = ReadGmBypassDCache(epoch) + 1;
    // 找出对方存放本卡通知的地址，后面直接写入本轮编号。
    auto* remote = reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, peer));
    // 先让之前发出的数据对对方可见，再通知对方来取。
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // 直接更新对方的通知位置，让它知道本卡已发完。
    WriteGmBypassDCache(reinterpret_cast<__gm__ uint64_t*>(remote + rank * signalStride), seq);
    // 等对方也写入本轮编号，确认双方已经完成这次交换。
    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride, seq);
    // 将双方刚确认的轮次保存在本卡，下次交换时从这里继续计数。
    WriteGmBypassDCache(epoch, seq);
}
#endif
// 把短批激活、专家编号、路由权重和比例打成一包，使接收卡能自行选出本地行。
template <int bs>
__aicore__ inline void StageToken(__gm__ uint8_t* base, __gm__ int32_t* route, __gm__ int8_t* x, __gm__ float* scale,
                                  __gm__ int64_t* ends, __gm__ int32_t* map, __gm__ int32_t* expert,
                                  __gm__ int32_t* stats, __gm__ int8_t* q, __gm__ float* scales, Wire w, int block,
                                  __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ float* weights LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    // 先初始化本核的搬运状态，再开始装包和发送。
    InitSocState();
    constexpr int width = case3Width, slots = bs * 8, dataSize = bs * width, idSize = 4 * slots,
                  stride = dataSize + 2 * idSize + ((bs + 7) / 8) * 32;
    {
        // 记录向其他卡送出输入和专家编号的时间。
        LIQUID_TRACE_SCOPE(TraceStage::Route, block);
#ifdef DEEPEP_LIQUID_TRACE
        // 记下短包格式的版本，读取流水图时可以正确识别各条记录。
        asc_store_dev(timer.record + 191, static_cast<int64_t>(261224));  // 源端数据包协议
#endif
        if (block < 16) {
            // 在核内留出一整包的位置，将激活和路由信息装在一起。
            LocalTensor<int8_t> payload(TPosition::VECCALC, 0, stride);
            GlobalTensor<int8_t> data;
            // 指向原始输入的整数行，装包时一次读入。
            data.SetGlobalBuffer(x);
            GlobalTensor<int32_t> ids;
            // 从本卡的专家选择表取出每条输入要交给谁。
            ids.SetGlobalBuffer(route);
            GlobalTensor<float> sf;
            // 指向还原每条整数输入所需的缩放系数。
            sf.SetGlobalBuffer(scale);
            // 把输入行复制到包的开头，供对方收到后直接读取。
            DataCopy(payload, data, dataSize);
            GlobalTensor<float> probs;
            // 找到模型给每个专家分配的权重，接收卡加权时要用到。
            probs.SetGlobalBuffer(weights);
            // 附上每个专家的路由权重，接收卡算完就能在本卡先做加权。
            DataCopy(payload[dataSize + idSize].ReinterpretCast<float>(), probs, slots);
            // 包尾只带每行一个缩放系数，接收卡用它还原输入幅度。
            DataCopyPad(payload[dataSize + 2 * idSize].ReinterpretCast<float>(), sf, {1U, bs * 4U, 0U, 0U, 0U},
                        {false, 0U, 0U, 0.0f});
            // 把数据行后面的空间用来存放 32 位专家编号。
            auto header = payload[dataSize].ReinterpretCast<int32_t>();
            // 专家编号已经统一成 32 位，直接放在输入和路由权重之间。
            DataCopy(header, ids, slots);
            // 标出这次装包最后一项已经读完的位置。
            SetFlag<HardEvent::MTE2_MTE3>(0);
            // 确认激活、权重和缩放系数已经装好，避免发出半个包。
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            // 目标是本卡时直接写本地，其他卡则先找到它对应的接收地址。
            auto* peer = block == w.rank ? base : reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, block));
            GlobalTensor<int8_t> remote;
            // 写入对方专门留给本卡的那一段，防止多张卡写到相同位置。
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peer + w.Inbox() + w.rank * stride));
            // 这段数据只传一次，直接读写可以给重复使用的数据留出缓存。
            remote.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            // 一次写入激活和路由信息，接收卡拿到包后就能自行挑选所需的行。
            DataCopyPad(remote, payload, {1U, dataSize + 2 * idSize + bs * 4U, 0U, 0U, 0U});
            // 在最后一次发送之后放置完成标记，稍后再向对方确认。
            SetFlag<HardEvent::MTE3_S>(0);
            // 等完整报文写到对方卡上，才允许发送就绪消息。
            WaitFlag<HardEvent::MTE3_S>(0);
            if (block != w.rank) {
                // 在核内留出交换轮次编号的小块空间。
                LocalTensor<uint64_t> sig(TPosition::VECCALC, stride + slots * 8, 4);
                if constexpr (bs > 1)
                    // 将本轮编号直接写给对方并等待对方确认，避免误用上一批的报文。
                    DirectEpoch(base, w.rank, block);
                else
                    // 只有一行时也要交换完成消息，确保两张卡都能安全读取结果。
                    PeerHandshake(base, w.rank, block, sig);
            }
        } else {
            // 只让没有发送任务的 40 个向量核提前读权重。建表用另一块空间，不会覆盖它们。
            // 如果猜错了最先使用的权重，正常读取时会覆盖这些位置。
            const uint32_t lane = block / 2, half = block % 2;
            auto* tmp = reinterpret_cast<__ubuf__ uint8_t*>(0);
            auto* out = reinterpret_cast<__ubuf__ uint8_t*>(32768);
            for (uint32_t j = 0; j < 5; ++j) {
                const uint32_t t = lane * 15 + j;
                // 没有发送任务的核提前取第一层压缩权重，利用等待其他卡的时间。
                asc_copy_gm2ub_align(tmp, w1 + (2 * t + half) * gmm::packedBytes, 1, gmm::packedBytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
                // 把这半块权重对应的步长和偏移一起取回。
                asc_copy_gm2ub_align(tmp + gmm::packedBytes, p1 + (2 * t + half) * 1024, 1, 1024, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 0, 0);
                // 把输入已经读齐的消息交给负责计算的向量单元。
                SetFlag<HardEvent::MTE2_V>(2);
                // 等权重和分组参数配齐再展开，避免把前一组的系数用在本组。
                WaitFlag<HardEvent::MTE2_V>(2);
                // 每 64 个数共用一组参数，把压缩权重还原成矩阵乘能直接使用的整数。
                gmm::ExpandG64(tmp, out);
                // 算出这一批结果后通知搬运单元，可以开始写出。
                SetFlag<HardEvent::V_MTE3>(2);
                // 等权重展开结束再送给矩阵核。
                WaitFlag<HardEvent::V_MTE3>(2);
                // 把已经准备好的权重送进矩阵核的一级缓存，计算开始时可以直接取用。
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(j * gmm::tileBytes + half * gmm::halfBytes), out,
                                  0, 1, gmm::halfBytes / 32, 0, 0);
                // 标出这一批数据已经送完，下一批可以复用原来的空间。
                SetFlag<HardEvent::MTE3_MTE2>(2);
                // 上一块送完后再复用工作区，防止下一块覆盖还没送走的权重。
                WaitFlag<HardEvent::MTE3_MTE2>(2);
            }
        }
    }
    // 等各卡的短包都到齐，后续才能根据完整的专家编号建表。
    SyncAll<true>();
    // 记录从各卡报文中选出本地输入并排列的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Map, block);
#ifdef DEEPEP_LIQUID_TRACE
    // 标记本次整理行号时已经把输入一起搬好。
    asc_store_dev(timer.record + 2, static_cast<int64_t>(1));  // 建表搬运在行压缩阶段同时进行
#endif
    if (bs > 1 || block < 19) {
        constexpr int total = 16 * slots;
        // 为所有来源卡的编号预留临时位置，批量较大时给压缩后的表留出空间。
        LocalTensor<int32_t> table(TPosition::VECCALC, bs > wideMapLimit ? 8192 : 0, total);
        GlobalTensor<int32_t> ids;
        // 跳过整数激活，直接定位第一张卡报文中的编号段。
        ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base + w.Inbox() + dataSize));
        // 一次从 16 张卡的报文中取出编号部分，跳过中间的激活数据。
        DataCopyPad(table, ids, {16U, idSize, stride - idSize, 0U, 0U}, {false, 0U, 0U, 0});
        // 把输入已经读齐的消息交给负责计算的向量单元。
        SetFlag<HardEvent::MTE2_V>(0);
        // 确认所有来源的编号都已读入，才能开始压缩和计数。
        WaitFlag<HardEvent::MTE2_V>(0);

        auto* compact = reinterpret_cast<__ubuf__ MapId<bs>*>(0);
        if constexpr (bs > wideMapLimit) {
            // 短包行数较多时用 16 位保存编号，把行号表放进核内有限的空间。
            PackMapIds(reinterpret_cast<__ubuf__ int32_t*>(table.GetPhyAddr()), compact, total / 64);
            // 确保较短的编号已经全部写好，再让建表线程读取。
            PipeBarrier<PIPE_V>();
        }
        // 挑出本卡专家需要的输入，按专家排好并记下算完后要发回的地址。
        Simt::VF_CALL<TokenMap<bs>>(Simt::Dim3{threads}, compact, base + w.Inbox(), ends, map, expert, stats, q, scales,
                                    w.rank, block);
    }
#endif
}
}  // namespace MegaMoeInt4
