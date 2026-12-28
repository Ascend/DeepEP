#pragma once

// 输入很少时，将输入行、专家编号和路由权重合在一起发给各张卡。
// 每张卡挑出自己负责的行，算完两层后先把同一条输入的本卡结果加起来，只发回一份。
// 原卡按卡号顺序合并各份结果。这样可以减少短批量时的建表和传输开销。
#include <type_traits>
#include "liquid.hpp"
#include "liquid_gmm.hpp"
#include "exchange.hpp"

namespace liquid256 {
// 小批量时，把每行浮点输入压成 8 位整数，并给每行留一个还原数值用的比例。
extern "C" void liquid_short_input_quant(void* stream, bfloat16_t* x, float* smooth, int8_t* q, float* s, int rows,
                                         int width LIQUID_TRACE_HOST_PARAM)
{
    // 先把浮点输入压成整数，按短包约定为每行保存一个比例。
    LiquidQuantRow<Input, 3840, true><<<blocks, nullptr, stream>>>(x, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                   smooth, q, s, rows, nullptr LIQUID_TRACE_ARG);
}

#ifdef __DAV_C310_VEC__
// 专家编号只有 0 到 383，另用 -1 表示忽略。改用 16 位存放，编号和计数表就能一起放进前 8 KiB。
template <int bs>
using MapId = std::conditional_t<(bs > 10), int16_t, int32_t>;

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
    constexpr int w = 3840, slots = bs * 8, total = 16 * slots, stride = bs * w + slots * 8 + ((bs + 7) / 8) * 32;
    // 按线程编号分摊专家编号的检查，避免每个线程都读一遍完整路由。
    const int tid = Simt::GetThreadIdx<0>(), lane = tid % 32, block = physical;
    const int e0 = rank * 24;
    for (int item = block * 8 + tid / 32; item < total + 24; item += blocks * 8) {
        const bool slot = item < total;
        const int key = slot ? ids[item] : e0 + item - total;
        if (key < e0 || key >= e0 + 24) continue;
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
            peers = Simt::WarpBallotSync(lane < 8 && id >= e0 && id < e0 + 24);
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
    constexpr int w = 3840, slots = bs * 8, total = 16 * slots, stride = bs * w + slots * 8 + ((bs + 7) / 8) * 32;
    constexpr int chunks = (total + 255) / 256;
    // 按线程编号分摊专家编号的检查，避免每个线程都读一遍完整路由。
    const int tid = Simt::GetThreadIdx<0>(), lane = tid % 32, warp = tid / 32, block = physical;
    const int e = block % 24, key = rank * 24 + e;
    auto* partial = reinterpret_cast<__ubuf__ int32_t*>(ids + total);
    auto* hits = reinterpret_cast<__ubuf__ uint16_t*>(partial + 16);
    // 本卡实际命中数不超过本批路由位置数的 1.25 倍时，才按专家分配建表工作。
    static_assert(total * sizeof(MapId<bs>) + 64 + slots * 5 / 4 * sizeof(uint16_t) <= 8192);
    uint32_t masks[chunks];
    int lower = 0, count = 0;
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        const int i = (warp * chunks + j) * 32 + lane, id = i < total ? ids[i] : -1;
        lower += id >= rank * 24 && id < key;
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
    if (!tid && block < 24) {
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
    for (int h = warp + 8 * (block / 24); h < sum; h += 16) {
        const int item = hits[h], token = (item % slots) / 8;
        auto* packet = inbox + (item / slots) * stride;
        // 用八个标记记下同一条输入有哪些路由落在本卡，回传时可一次合并。
        uint32_t peers = 0;
        if constexpr (bs > 1) {
            const int id = ids[(item & ~7) + (lane & 7)];
            // 把同一条输入落在本卡的专家位置记成八个标记，回传时据此判断要合并几项。
            peers = Simt::WarpBallotSync(lane < 8 && id >= rank * 24 && id < (rank + 1) * 24);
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
        for (int i = tid; i < 16 * bs * 8; i += threads) local += (ids[i] >= rank * 24 && ids[i] < (rank + 1) * 24);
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
template <int bs, typename Id>
__aicore__ inline void StageToken(__gm__ uint8_t* base, __gm__ Id* route, __gm__ int8_t* x, __gm__ float* scale,
                                  __gm__ int64_t* ends, __gm__ int32_t* map, __gm__ int32_t* expert,
                                  __gm__ int32_t* stats, __gm__ int8_t* q, __gm__ float* scales, Wire w, int block,
                                  __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ float* weights LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    // 先初始化本核的搬运状态，再开始装包和发送。
    InitSocState();
    constexpr int width = 3840, slots = bs * 8, dataSize = bs * width, idSize = 4 * slots,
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
            GlobalTensor<Id> ids;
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
            if constexpr (sizeof(Id) == 4) {
                // 专家编号本来就是 32 位，直接放进报文的编号区。
                DataCopy(header, ids, slots);
            } else {
                // 为较宽的专家编号留一块临时空间，转换时不会覆盖已经装好的内容。
                LocalTensor<Id> tmp(TPosition::VECCALC, stride, slots);
                // 先把较宽的编号读进临时区，随后逐个转成报文规定的宽度。
                DataCopy(tmp, ids, slots);
                // 把读取完成的时间点标出来，避免后面使用尚未搬完的数据。
                SetFlag<HardEvent::MTE2_S>(1);
                // 等编号全部读入，才能逐个检查它们是否属于有效范围。
                WaitFlag<HardEvent::MTE2_S>(1);
                for (int j = 0; j < slots; ++j) {
                    // 取出一个原始编号，检查它是否对应有效专家。
                    Id id = tmp.GetValue(j);
                    // 只保留有效的专家编号，其他位置统一写成表示跳过的 -1。
                    header.SetValue(j, id >= 0 && id < 384 ? static_cast<int>(id) : -1);
                }
                // 标记专家编号已经全部转换完，允许写入对方的接收区。
                SetFlag<HardEvent::S_MTE3>(1);
                // 等转换过的编号写完，才能把它们和激活一起发出去。
                WaitFlag<HardEvent::S_MTE3>(1);
            }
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
        LocalTensor<int32_t> table(TPosition::VECCALC, bs > 10 ? 8192 : 0, total);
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
        if constexpr (bs > 10) {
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

#ifdef __DAV_C310_VEC__
// 先乘每列和每行的比例，把结果按模型要求保留到 BF16 精度，再乘这个专家的权重。
template <bool first>
__simd_vf__ inline void WeightedFC2(__ubuf__ int32_t* dots, __ubuf__ float* coeff, __ubuf__ float* values, float scale,
                                    float weight)
{
    using namespace AscendC::Reg;
    // 让这一组的全部通道参加计算，逐组处理整行。
    auto m = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t v = 0; v < 3840 / 64; ++v) {
        RegTensor<int32_t> d;
        RegTensor<float> x, ch, sum;
        // 取出第二层当前这组输出通道的整数点积。
        LoadAlign(d, dots + 64 * v);
        // 取出各输出通道对应的权重比例。
        LoadAlign(ch, coeff + 64 * v);
        // 先把点积转成浮点数，后面才能按比例还原。
        Cast<float, int32_t, row_quant::toFloat>(x, d, m);
        // 恢复每个输出通道各自的权重幅度。
        Mul(x, x, ch, m);
        // 再按输入行的比例恢复专家实际输出。
        Muls(x, x, scale, m);
        // 先把专家输出舍入到模型规定的精度，再乘它的路由权重。
        row_quant::RoundBF16(x, m);
        // 按路由分数调整这个专家对最终结果的贡献。
        Muls(x, x, weight, m);
        if constexpr (!first) {
            // 取回同一条输入在本卡其他专家上已经算出的部分和。
            LoadAlign(sum, values + 64 * v);
            // 加入当前专家的贡献，让同一张卡的多个结果可以合并发送。
            Add(x, sum, x, m);
        }
        // 将更新后的部分和保留在片上，供下一位专家继续累加。
        StoreAlign(values + 64 * v, x, m);
    }
}

using namespace AscendC::Reg;
// 找出整行绝对值最大的数，用它决定压缩比例。把压缩后的整数和比例一起发回去。
__simd_callee__ inline void StorePeerCodes(__ubuf__ float* values, __ubuf__ int8_t* packet, RegTensor<float>& peak,
                                           MaskReg& m)
{
    RegTensor<float> sf, divisor, one;
    // 等这一行的浮点和都写完，再按共同的比例压缩。
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    // 选出整行幅度最大的值，让所有通道都能放进一个字节。
    ReduceMax(peak, peak, m);
    // 将行峰值分给每个通道，保证量化时大家用同一个标准。
    Duplicate(peak, peak, m);
    // NPU 以 127 进行标量除法时，使用此四舍五入的 FP32 倒数。
    // 把峰值除以 127，算出每个整数单位代表的实际大小。
    Muls(sf, peak, 1.0f / 127.0f, m);
    // 把这一行的比例放在包尾，接收卡靠它还原数值。
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(reinterpret_cast<__ubuf__ float*>(packet + 3840), sf, m);
    // 限制除数的最小值，全零输入也能安全计算。
    Maxs(divisor, sf, 1.0e-30f, m);
    // 准备常数 1，后面用它求缩放系数的倒数。
    Duplicate(one, 1.0f);
    RegTensor<float> reciprocal, minus;
    // 整行只需求一次倒数，后面每个通道都可以直接乘。
    Div(reciprocal, one, divisor, m);
    // 保存比例的相反数，用于计算整数化之前的余量。
    Muls(minus, divisor, -1.0f, m);
#pragma unroll 4
    for (uint16_t v = 0; v < 3840 / 64; ++v) {
        RegTensor<float> x, ratio;
        RegTensor<int32_t> code;
        // 读取本卡已经加权合并的这一组通道。
        LoadAlign(x, values + 64 * v);
        // 将实际数值换算到整数可以表示的范围。
        Mul(ratio, x, reciprocal, m);
        // 计算近似值换回原单位后差了多少。
        MulAddDst(x, ratio, minus, m);
        // 取整前补回这部分误差，减少临近中点时的舍入偏差。
        MulAddDst(ratio, x, reciprocal, m);
        // 将修正后的数值舍入到最近的整数。
        Cast<int32_t, float, row_quant::toInteger>(code, ratio, m);
        // 每个结果只存一个字节，压缩后直接放进回传包。
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(packet + 64 * v, reinterpret_cast<RegTensor<int8_t>&>(code), m);
    }
}
// 先把本卡上处理同一条输入的专家结果加起来，再压缩一次，整张卡只需发回一份结果。
__simd_vf__ inline void EncodePeer(__ubuf__ float* values, __ubuf__ int8_t* packet)
{
    using namespace AscendC::Reg;
    // 让这一组的全部通道参加计算，逐组处理整行。
    auto m = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> peak;
    // 从零开始找当前行的最大绝对值。
    Duplicate(peak, 0.0f);
    for (uint16_t v = 0; v < 3840 / 64; ++v) {
        RegTensor<float> x;
        // 取回同一输入在本卡所有专家的加权和。
        LoadAlign(x, values + 64 * v);
        // 正负数都只看幅度，避免漏掉绝对值更大的负数。
        Abs(x, x, m);
        // 更新整行峰值，用它确定回传时的整数缩放比例。
        Max(peak, peak, x, m);
    }
    // 把多个本卡专家的和压成一行，只向来源卡回传一份。
    StorePeerCodes(values, packet, peak, m);
}

// 这条输入只选了本卡的一个专家，直接乘上它的权重再压缩，省去求和。
__simd_vf__ inline void SinglePeer(__ubuf__ int32_t* dots, __ubuf__ float* ch, __ubuf__ float* values,
                                   __ubuf__ int8_t* packet, float scale, float weight)
{
    using namespace AscendC::Reg;
    // 让这一组的全部通道参加计算，逐组处理整行。
    auto m = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> peak;
    // 从零开始找当前行的最大绝对值。
    Duplicate(peak, 0.0f);
#pragma unroll 4
    for (uint16_t j = 0; j < 60; ++j) {
        RegTensor<int32_t> d;
        RegTensor<float> x, c, mag;
        // 取出第二层当前这组输出通道的整数点积。
        LoadAlign(d, dots + 64 * j);
        // 取出各输出通道对应的权重比例。
        LoadAlign(c, ch + 64 * j);
        // 先把点积转成浮点数，后面才能按比例还原。
        Cast<float, int32_t, row_quant::toFloat>(x, d, m);
        // 恢复每个输出通道各自的权重幅度。
        Mul(x, x, c, m);
        // 再按输入行的比例恢复专家实际输出。
        Muls(x, x, scale, m);
        // 先把专家输出舍入到模型规定的精度，再乘它的路由权重。
        row_quant::RoundBF16(x, m);
        // 按路由分数调整这个专家对最终结果的贡献。
        Muls(x, x, weight, m);
        // 把这一个专家的加权结果暂存起来，等整行比例确定后再压缩。
        StoreAlign(values + 64 * j, x, m);
        // 正负数都只看幅度，避免漏掉绝对值更大的负数。
        Abs(mag, x, m);
        // 更新整行峰值，用它确定回传时的整数缩放比例。
        Max(peak, peak, mag, m);
    }
    // 只有一个本卡专家命中，直接把加权结果写成回传包。
    StorePeerCodes(values, packet, peak, m);
}

// 按来源卡决定回传哪些行。模式 0 处理全部行，模式 1 先发只命中一个本地专家的行。
// 模式 2 等各个专家算完，再处理命中多个本地专家的行。
template <int bs, int kind = 0>
__aicore__ inline void SendPeerRows(__gm__ uint8_t* base, Wire w, __gm__ int32_t* map, __gm__ int32_t* dots,
                                    __gm__ float* coeffs, __gm__ float* scales, int rows, int lane, int start = 0,
                                    int lanes = 56, int owner = 0)
{
    constexpr int width = 3840, slots = bs * 8, nt = 16 * slots;
    constexpr int stride = bs * width + slots * 8 + ((bs + 7) / 8) * 32;
    // 给一行第二层整数点积留出空间。
    LocalTensor<int32_t> d(TPosition::VECCALC, 0, width);
    // 保留当前专家使用的通道系数，处理下一行时可以继续用。
    LocalTensor<float> c(TPosition::VECCALC, 16384, width);
    // 用浮点数暂存这条输入在本卡的加权和，最后只量化一次。
    LocalTensor<float> val(TPosition::VECCALC, 32768, width);
    // 把量化行和比例放在一块连续空间里，后面可一次发出。
    LocalTensor<int8_t> packet(TPosition::VECCALC, 49152, width + 32);
    // 取出本行整数点积的起点。
    auto* dp = reinterpret_cast<__ubuf__ int32_t*>(d.GetPhyAddr());
    // 定位本专家的逐通道系数。
    auto* cp = reinterpret_cast<__ubuf__ float*>(c.GetPhyAddr());
    // 找到片上保留浮点部分和的位置。
    auto* vp = reinterpret_cast<__ubuf__ float*>(val.GetPhyAddr());
    // 取出即将发回的报文的写入位置。
    auto* pp = reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr());
    int prev = -1;
    for (int row = start + lane; row < rows; row += lanes) {
        // 查这条结果来自哪张卡、对应哪条输入，以及还需合并哪些专家。
        int desc = ReadGmBypassDCache(map + row);
        int item = desc & 4095, tok = item / 8, src = tok / bs, slot = item % 8;
        unsigned int mask = (static_cast<unsigned int>(desc) >> 12) & 255U;
        if constexpr (kind == 1) {
            if (!mask || (mask & (mask - 1))) continue;
        }
        if constexpr (kind == 2) {
            if (!(mask & (mask - 1))) continue;
        }
        if constexpr (bs > 1)
            if (mask & ((1U << slot) - 1U)) continue;
        // 在原始报文中找到这条输入选中的八个专家编号。
        auto* ids = reinterpret_cast<__gm__ int32_t*>(base + w.Inbox() + src * stride + bs * width) + (tok % bs) * 8;
        auto* weights = reinterpret_cast<__gm__ float*>(ids + slots);
        if (bs > 1 && !(mask & (mask - 1))) {
            const int e = desc >> 20;
            GlobalTensor<int32_t> gd;
            // 指向当前命中专家对应的那一行点积。
            gd.SetGlobalBuffer(dots + row * width);
            // 把本行第二层的整数点积读到片上，准备恢复原值。
            DataCopy(d, gd, width);
            if (prev != e) {
                GlobalTensor<float> gc;
                // 按专家编号取出与点积匹配的缩放系数。
                gc.SetGlobalBuffer(coeffs + e * width);
                // 读入这个专家各通道的比例，让本行能按正确的权重还原。
                DataCopy(c, gc, width);
                prev = e;
            }
            // 把输入已经读齐的消息交给负责计算的向量单元。
            SetFlag<HardEvent::MTE2_V>(0);
            // 等点积和比例都读完，再计算该专家的贡献。
            WaitFlag<HardEvent::MTE2_V>(0);
            // 只有一个本卡专家命中，一次完成还原、加权和压缩。
            SinglePeer(dp, cp, vp, pp, scales[row], __builtin_bit_cast(float, map[2 * nt + row]));
            // 计算已经用完这一组点积，可以读入下一组。
            SetFlag<HardEvent::V_MTE2>(0);
            // 等当前行的计算用完点积，再取下一行到同一块空间。
            WaitFlag<HardEvent::V_MTE2>(0);
        } else {
            int hit[8], order[8], count = 0, leader = -1;
            for (int j = 0; j < 8; ++j) {
                if constexpr (bs > 1)
                    if (!(mask & (1U << j))) continue;
                // 把全局专家编号换成本卡内部编号，供后面按专家顺序累加。
                int id = ReadGmBypassDCache(ids + j) - w.rank * 24;
                if (id < 0 || id >= 24) continue;
                if (leader < 0) leader = j;
                int k = count++;
                for (; k > 0 && hit[k - 1] > id; --k) {
                    hit[k] = hit[k - 1];
                    order[k] = order[k - 1];
                }
                hit[k] = id;
                order[k] = j;
            }
            if (leader != slot) continue;
            for (int k = 0; k < count; ++k) {
                // 根据原始路由位置找到对应的计算行，避免把不同专家的结果加错。
                const int srcRow = count == 1 ? row : ReadGmBypassDCache(map + nt + tok * 8 + order[k]);
                GlobalTensor<int32_t> gd;
                // 指向当前命中专家对应的那一行点积。
                gd.SetGlobalBuffer(dots + srcRow * width);
                GlobalTensor<float> gc;
                // 按专家编号取出与点积匹配的缩放系数。
                gc.SetGlobalBuffer(coeffs + hit[k] * width);
                // 把本行第二层的整数点积读到片上，准备恢复原值。
                DataCopy(d, gd, width);
                if (prev != hit[k]) {
                    // 读入这个专家各通道的比例，让本行能按正确的权重还原。
                    DataCopy(c, gc, width);
                    prev = hit[k];
                }
                // 把输入已经读齐的消息交给负责计算的向量单元。
                SetFlag<HardEvent::MTE2_V>(0);
                // 等点积和比例都读完，再计算该专家的贡献。
                WaitFlag<HardEvent::MTE2_V>(0);
                // 取出这一行量化时保存的比例，按原浮点格式读取它的值。
                const uint32_t su = ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(scales + srcRow));
                // 按浮点数的原始位读取缩放系数，保留小数部分。
                const float s = __builtin_bit_cast(float, su);
                // 取出模型分配给这一路专家的权重，用来计算它应该占多少。
                const uint32_t pu = ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(weights + order[k]));
                // 恢复该位置的浮点路由权重，稍后用它决定这项占多少。
                const float p = __builtin_bit_cast(float, pu);
                if (k == 0)
                    // 这是这条输入在本卡的第一项，先将它的加权结果保存下来。
                    WeightedFC2<true>(dp, cp, vp, s, p);
                else
                    // 已有其他专家的部分和，把这一项加进去，避免重复回传。
                    WeightedFC2<false>(dp, cp, vp, s, p);
                // 计算已经用完这一组点积，可以读入下一组。
                SetFlag<HardEvent::V_MTE2>(0);
                // 等当前行的计算用完点积，再取下一行到同一块空间。
                WaitFlag<HardEvent::V_MTE2>(0);
            }
            // 等本卡选中的专家全部加完，再对这条输入统一量化一次。
            EncodePeer(vp, pp);
        }
        // 算出这一批结果后通知搬运单元，可以开始写出。
        SetFlag<HardEvent::V_MTE3>(0);
        // 等整数结果和缩放系数都写进包里，才能发送。
        WaitFlag<HardEvent::V_MTE3>(0);
        // 找到原始输入所在卡的接收区，属于本卡的结果直接留在本地。
        auto* remote = src == w.rank ? base : reinterpret_cast<__gm__ uint8_t*>(aclshmem_ptr(base, src));
        GlobalTensor<int8_t> out;
        // 按原始输入和专家位置定位回传地址，接收方可以直接查找。
        out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(remote + w.Return()) + (item % slots) * (width + 32));
        // 这段数据只传一次，直接读写可以给重复使用的数据留出缓存。
        out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        // 把一行整数和一个行比例一起写回，只传实际有效的字节。
        DataCopyPad(out, packet, {1U, width + 4U, 0U, 0U, 0U});
        // 本包已经写完，下一轮量化可以重用打包空间。
        SetFlag<HardEvent::MTE3_V>(0);
        // 等本包发送完再用这块空间组装下一包。
        WaitFlag<HardEvent::MTE3_V>(0);
    }
}

// 每张卡已在发送前乘过路由权重。原卡只需要还原并按卡号顺序相加。
__simd_vf__ inline void FoldPeers(__ubuf__ int8_t* codes, __ubuf__ bfloat16_t* dst, int count, int width)
{
    using namespace AscendC::Reg;
    // 让这一组的全部通道参加计算，逐组处理整行。
    auto m = CreateMask<float, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ float*>(codes + 8 * width);
    RegTensor<uint32_t> exponent;
    // 准备把一个带符号字节变回浮点数所需的固定高位。
    Duplicate(exponent, 0x4b000080U);
    for (uint16_t v = 0; v < width / 64; ++v) {
        RegTensor<float> sum;
        // 每组输出通道都从零开始累加各张卡的贡献。
        Duplicate(sum, 0.0f);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s >= count) continue;
            RegTensor<float> scale;
            // 取出当前来源卡的缩放比例，整行使用同一个值。
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale, meta + 8 * s);
            RegTensor<int8_t> q;
            RegTensor<uint32_t> u;
            RegTensor<float> x;
            // 每次取 64 个整数结果，为每个数留出后续浮点运算的位置。
            LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(q, codes + s * width + 64 * v);
            // 翻转符号位并设置固定高位，把正负编码转换成带固定偏移的浮点数。
            Xor(u, reinterpret_cast<RegTensor<uint32_t>&>(q), exponent, m);
            // 减掉固定偏移，把每个编码还原成带正负号的数值。
            Adds(x, reinterpret_cast<RegTensor<float>&>(u), -8388736.0f, m);
            // 乘上该卡发来的比例，恢复它已经加权的结果。
            Mul(x, x, scale, m);
            // 按固定卡号顺序相加，让消息到达先后不影响最终值。
            Add(sum, sum, x, m);
        }
        RegTensor<bfloat16_t> bf;
        // 把全部卡相加后的高精度结果舍入到 BF16。
        Cast<bfloat16_t, float, row_quant::toBf16>(bf, sum, m);
        // 连续保存本核负责的通道，准备写回模型输出。
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + 64 * v, bf, m);
    }
}
#endif

// 不同核分担不同行和列。每个核把自己负责的那部分结果按卡号顺序相加。
template <typename Id>
__aicore__ inline void CombinePackets(__gm__ uint8_t* base, __gm__ Id* ids, __gm__ bfloat16_t* y, Wire w,
                                      int block LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    const int bs = w.slots / 8;
    // 为本核选定需要确认回传完成的卡，其余核负责合并。
    const int notify = block < 15 ? MegaMoeUrma::PeerForOwner(w.rank, block) : -1;
    if (notify >= 0) {
        // 对齐回传阶段的计时位置，短包只需确认先前的直接写入已完成。
        LIQUID_TRACE_SCOPE(TraceStage::Return, block);
        // 在核内留出交换轮次编号的小块空间。
        LocalTensor<uint64_t> sig(TPosition::VECCALC, 0, 4);
        // 标记短包的回传确认从这里开始。
        LIQUID_TRACE_MARK(2);
        // 本次直接写入包含在前面的计算中，沿用相同的计时位置。
        LIQUID_TRACE_MARK(3);
        // 标记准备开始交换完成消息的时间。
        LIQUID_TRACE_MARK(4);
        if (bs > 1)
            // 将本轮编号直接写给对方并等待对方确认，避免误用上一批的报文。
            DirectEpoch(base, w.rank, notify);
        else
            // 只有一行时也要交换完成消息，确保两张卡都能安全读取结果。
            PeerHandshake(base, w.rank, notify, sig);
    }
    // 等负责各张卡的核都收到回传通知，再开始读取各卡的结果。
    SyncAll<true>();
    // 记录从各张卡接收部分和到算出最终结果的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Combine, block);
    // 即使最后一组输入行数不足，也要让 56 个向量核合起来覆盖所有通道。
    const int shards = bs == 1 ? 8 : (bs <= blocks / 5 ? 5 : blocks / bs);
    const int token = block / shards, shard = block % shards;

    if (token < bs) {
        const int vectors = w.width / 64, col = shard * vectors / shards * 64;
        const int n = (shard + 1) * vectors / shards * 64 - col;
        // 为这几个输出通道留出最多八份来自不同卡的结果。
        LocalTensor<int8_t> row(TPosition::VECCALC, 0, 8 * n + metaBytes);
        // 在整数行之后留出各张卡的缩放系数位置。
        auto meta = row[8 * n].ReinterpretCast<float>();
        // 给最终浮点结果单独留一块空间，避免覆盖还要参与求和的输入。
        LocalTensor<bfloat16_t> out(TPosition::VECCALC, 8 * n + metaBytes, n);
        // 找到原始输入所在卡的回传区，从中收齐各卡结果。
        auto* inbox = base + w.Return();
        int peers[8], slots[8], count = 0;
        for (int s = 0; s < 8; ++s) {
            Id id = ids[8 * token + s];
            if (id < 0 || id >= 384) continue;
            int peer = id / 24, j = 0;
            while (j < count && peers[j] < peer) ++j;
            if (j < count && peers[j] == peer) continue;
            for (int k = count; k > j; --k) {
                peers[k] = peers[k - 1];
                slots[k] = slots[k - 1];
            }
            peers[j] = peer;
            slots[j] = s;
            ++count;
        }
        for (int s = 0; s < count; ++s) {
            auto* packet = inbox + (8 * token + slots[s]) * (w.width + 32);
            GlobalTensor<int8_t> codes;
            GlobalTensor<float> ratio;
            // 从回传包中本核负责的第一列开始取数。
            codes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packet + col));
            // 从报文末尾取整行共用的缩放比例。
            ratio.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(packet + w.width));
            // 收到的这段整数只用一次，直接读取能减少对缓存的占用。
            codes.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            // 配套比例也只读一次，无需把它长期留在缓存里。
            ratio.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            // 读取本核负责的那几列，只搬本次求和实际用到的数据。
            DataCopy(row[s * n], codes, n);
            // 取出这一份结果在发送时使用的行比例。
            DataCopyPad(meta[s * 8], ratio, {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0.0f});
        }
        // 把输入已经读齐的消息交给负责计算的向量单元。
        SetFlag<HardEvent::MTE2_V>(1);
        // 等各卡数据及其比例到齐，再开始还原和相加。
        WaitFlag<HardEvent::MTE2_V>(1);
        // 取出输入和输出在核内的位置，直接在片上完成合并。
        auto* q = reinterpret_cast<__ubuf__ int8_t*>(row.GetPhyAddr());
        // 找到本核暂存求和结果的起点，稍后一起写回输出行。
        auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
        // 把各卡已经做过加权的部分和还原后按卡号顺序相加。
        FoldPeers(q, dst, count, n);
        // 算出这一批结果后通知搬运单元，可以开始写出。
        SetFlag<HardEvent::V_MTE3>(1);
        // 等求和及舍入结束，再写出这组通道。
        WaitFlag<HardEvent::V_MTE3>(1);
        GlobalTensor<bfloat16_t> gy;
        // 定位到这条输入分给本核的第一列，只写本核算出的部分。
        gy.SetGlobalBuffer(y + token * w.width + col);
        // 将本核计算的几列放回该输入的最终输出行。
        DataCopy(gy, out, n);
    }

#endif
}

}  // namespace liquid256

namespace liquid256::gmm {
#ifdef __DAV_C310_VEC__
// 先用第一层的一半结果决定另一半保留多少，再压成第二层能直接用的整数。
__aicore__ inline void OwnerActivation(__gm__ int32_t* dot, __gm__ float* channels, __gm__ float* sx,
                                       __gm__ float* smooth, __gm__ int8_t* q, __gm__ float* sf, int e, int begin,
                                       int end)
{
    constexpr int I = 1280, H = 3840, chunk = 6;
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
    if (e >= 24) return;
    const int begin = e ? ends[e - 1] : 0, end = ends[e];
    if (end == begin) return;
    Projection up{x, w1, p1, 2560, 3840, 3840, 0}, dn{qa, w2, p2, 3840, 1280, 3840, 0};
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
template <int bs, typename Id>
__schedmode__(1) __global__ __aicore__
    void LiquidRouteShortPeerFold(__gm__ int8_t* rx, __gm__ uint8_t* w1, __gm__ uint8_t* p1, __gm__ int64_t* ends,
                                  __gm__ int32_t* dot, __gm__ float* c1, __gm__ float* sx, __gm__ int32_t* experts,
                                  __gm__ float* smooth, __gm__ int8_t* qa, __gm__ float* sa, __gm__ int32_t* completion,
                                  __gm__ uint8_t* base, __gm__ int8_t* input, __gm__ float* inputScale,
                                  __gm__ int32_t* stats, __gm__ int32_t* map, __gm__ uint8_t* w2, __gm__ uint8_t* p2,
                                  __gm__ float* c2, __gm__ Id* ids, __gm__ float* weights, __gm__ bfloat16_t* out,
                                  Wire w LIQUID_TRACE_PARAM)
{
    // 让一个矩阵核配两个向量核，同时处理矩阵乘和数据收发。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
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
    if constexpr (bs >= 10) {
        int begin = 0, active = 0, peak = 0;
#pragma unroll 4
        for (int e = 0; e < 24; ++e) {
            int end = static_cast<int>(ends[e]), n = end - begin;
            active += (n != 0);
            peak = n > peak ? n : peak;
            begin = end;
        }
        // 每个专家的两个向量核各处理最多四行。只有少数专家有输入，或某个专家行数超过满载均值两倍时，
        // 改用全部 28 个矩阵核和 56 个向量核分摊工作。
        owned = active >= 22 && peak <= 8 && peak * 24 <= 2 * begin;
    }
    if (owned) {
        // 专家负载合适时，给各专家分配固定的核，连续做完两层和可提前发送的行。
        OwnerBody<bs, 5>(rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa, w2, p2, base, w, map,
                         c2 LIQUID_TRACE_ARG);
        // 等各专家写完自己的结果，多个专家命中同一输入时才能一起求和。
        AscendC::SyncAll<false>();
    } else {
        // 如果输入集中在少数专家，就把两层矩阵乘分给全部计算核，让空闲核也能帮忙。
        ShortBody<3840, 1280, (bs > 1 ? 5 : 3), true>(rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa,
                                                      completion, w2, p2, c2, rx, sx, map, 24 LIQUID_TRACE_ARG);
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
// 按本次输入的实际行数选择对应的计算程序，避免多算空行。
extern "C" void liquid_short_forward(void* stream, int8_t* rx, uint8_t* w1, uint8_t* p1, int64_t* ends, int32_t* dot,
                                     float* c1, float* sx, int32_t* experts, float* smooth, int8_t* qa, float* sa,
                                     int32_t* completion, uint8_t* base, int8_t* input, float* inputScale,
                                     int32_t* stats, int32_t* map, uint8_t* w2, uint8_t* p2, float* c2, void* ids,
                                     float* weights, bfloat16_t* out, int rank, int slots, int capacity,
                                     int bytes LIQUID_TRACE_HOST_PARAM)
{
    Wire w{rank, slots, 3840, 24, capacity};
// 按实际批量和专家编号宽度启动短包计算，使用 28 个矩阵核及配套的向量核。
#define SHORT_LAUNCH(B, T)                                                                                           \
    LiquidRouteShortPeerFold<B, T><<<28, nullptr, stream>>>(                                                         \
        rx, w1, p1, ends, dot, c1, sx, experts, smooth, qa, sa, completion, base, input, inputScale, stats, map, w2, \
        p2, c2, reinterpret_cast<T*>(ids), weights, out, w LIQUID_TRACE_ARG)
// 每条输入有 8 个路由位置，按位置总数选择批量，再按编号所占字节选择读取方式。
#define SHORT_BS(B)                   \
    case (B) * 8:                     \
        if (bytes == 8) {             \
            SHORT_LAUNCH(B, int64_t); \
        } else {                      \
            SHORT_LAUNCH(B, int32_t); \
        }                             \
        break
    // 下面每一项处理对应数量的真实输入行，避免为了凑满一批而多发数据。
    switch (slots) {
        SHORT_BS(1);
        SHORT_BS(2);
        SHORT_BS(3);
        SHORT_BS(4);
        SHORT_BS(5);
        SHORT_BS(6);
        SHORT_BS(7);
        SHORT_BS(8);
        SHORT_BS(9);
        SHORT_BS(10);
        SHORT_BS(11);
        SHORT_BS(12);
        SHORT_BS(13);
        SHORT_BS(14);
        SHORT_BS(15);
        SHORT_BS(16);
    }
#undef SHORT_BS
#undef SHORT_LAUNCH
}

}  // namespace liquid256::gmm
