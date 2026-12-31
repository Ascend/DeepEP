#pragma once

#include "kernels/mega_moe_urma/stage/mega_moe_int4_return.hpp"

namespace MegaMoeInt4 {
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
    if constexpr (!jointMode) DataCopy(meta[64], weights, 8);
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
        if constexpr (!jointMode) LoadAlign<float, LoadDist::DIST_BRC_B32>(weights[s], meta + 64 + s);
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
            // 提前加权时第二层已经计入路由权重，避免在归约时再次相乘。
            if constexpr (!jointMode) Mul(value, value, weights[s], mask);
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

#ifdef __DAV_C310_VEC__
// 发送尾批结果与可读通知，队列排空留到没有可规约的行时再做。
__aicore__ inline void SubmitLastReturn(ReturnPeer& sender, int owner, Wire w, __gm__ uint8_t* base,
                                        __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                                        __gm__ int32_t* expertIds, __gm__ int64_t* groups,
                                        __gm__ int32_t* destinations, __gm__ int8_t* codes,
                                        __gm__ float* scales LIQUID_TRACE_PARAM)
{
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
}

// 只查询尚有行依赖的对端。只在收到新进度时建立标量读取到搬运单元之间的顺序。
__aicore__ inline uint32_t PollReturnRows(__gm__ uint8_t* base, __gm__ int32_t* ends,
                                         LocalTensor<uint64_t> epochs, uint32_t wanted, uint32_t& finalPeers,
                                         const int* startAt, int* readyUntil)
{
    constexpr int epochStride = 32 / sizeof(uint64_t);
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
            // 前几组专家已回传时，至少可以规约到这一组的末行。
            auto* prefixEpoch = reinterpret_cast<__gm__ uint64_t*>(peerBase + prefixReady);
            if (ReadGmBypassDCache(prefixEpoch) >= epoch) {
                const int prefix = ends[peer * case3Local + notifyEnd - 1];
                if (prefix > frontier) frontier = prefix;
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
    return progress;
}
#endif

// 边回传边加权求和。前几项先到时，先把它们的和留在片上，后面到齐再接着算。
// 不同输入可以先后完成，同一条输入的八项始终按模型给出的顺序相加。
__aicore__ inline void LiquidCombineReturn(__gm__ uint8_t* base, __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* rowScales,
                             __gm__ int32_t* expertIds, __gm__ int64_t* groups, __gm__ int32_t* destinations,
                             __gm__ int8_t* codes, __gm__ float* scales, __gm__ int32_t* inverse, __gm__ int32_t* ends,
                             __gm__ float* weights, __gm__ bfloat16_t* y, __gm__ int32_t* ids,
                             Wire w LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    InitSocState();
    // 识别本核负责哪张卡，只有负责远端的核需要发回结果。
    const int owner = GetBlockIdx();
    ReturnPeer sender;
    SubmitLastReturn(sender, owner, w, base, dot, channels, rowScales, expertIds, groups, destinations,
                     codes, scales LIQUID_TRACE_ARG);
    // 记录本核接收结果并做加权求和的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Combine, owner);
#ifdef DEEPEP_LIQUID_TRACE
    // 在路由发生变化后，图形重播可能会选择不同的路径。
    // 清掉上次运行留下的标记，再记下这次用的是哪种处理方式。
    asc_store_dev(timer.record + 12, static_cast<int64_t>(0));
#endif
    PipeBarrier<PIPE_ALL>();
    const int begin = w.rank ? ends[w.rank * w.local - 1] : 0;
    // 找到各张卡写回结果的区域，供后面按原始路由顺序读取。
    auto* inbox = base + w.Return();
    constexpr int width = case3Width;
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
                    const bool late = expert < case3Experts && expert % case3Local >= notifyEnd && expert / case3Local != w.rank;
                    if (late) peers |= 1U << (expert / case3Local);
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
    // 每个发送队列只确认一次。没有可做的规约时，利用等待时间处理发送确认。
    bool drainPending = owner < 15;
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
                if (expert < case3Experts && expert / case3Local != w.rank) pendingPeers[i] |= 1U << (expert / case3Local);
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
                const uint32_t progress = PollReturnRows(base, ends, epochs, wanted, finalPeers, startAt, readyUntil);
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
                        if (expert >= case3Experts) continue;
                        const int peer = expert / case3Local;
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
                if (!(ready | readyPrefixes)) {
                    if (jointMode && drainPending) {
                        MegaMoeUrma::Quiet(sender.peer);
                        drainPending = false;
                    }
                    continue;
                }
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
        if (drainPending) MegaMoeUrma::Quiet(sender.peer);
        // 标记本卡向对方发送的请求全部完成。
        LIQUID_TRACE_MARK(8);
        return;
    }
    // 等对方通知前几组专家已经回传，即可先处理这部分结果。
    if (owner < 15) WaitSource(base, sender.peer, prefixReady);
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
                    if (jointMode && drainPending && !SourceReady(base, peer, returnSignal)) {
                        MegaMoeUrma::Quiet(sender.peer);
                        drainPending = false;
                    }
                    MegaMoeUrma::WaitStartAtLeast(base + peer * signalStride + returnSignal, sequence);
                    missing &= missing - 1;
                }
                // 把已经核对过的就绪状态传给读取单元，防止它提前取数据。
                SetFlag<HardEvent::S_MTE2>(0);
                // 收到确认后再读取这批数据，避免搬运早于通知。
                WaitFlag<HardEvent::S_MTE2>(0);
                checked |= pending[i];
                // 记录等到最后一张卡回传的时刻。
                LIQUID_TRACE_MARK(pos + 2);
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
    if (drainPending) MegaMoeUrma::Quiet(sender.peer);
    // 标记本卡向对方发送的请求全部完成。
    LIQUID_TRACE_MARK(8);
#endif
}

// 对每条输入，找齐本卡和其他卡算出的结果，分别乘上对应专家的权重，再相加写入输出。
__aicore__ inline void LiquidCombine(__gm__ uint8_t* base, __gm__ int8_t* localQ,
                                                    __gm__ float* localScale, __gm__ int32_t* inverse,
                                                    __gm__ int32_t* ends, __gm__ float* weights, __gm__ bfloat16_t* y,
                                                    Wire w LIQUID_TRACE_PARAM)
{
#ifdef __DAV_C310_VEC__
    // 记录本核接收结果并做加权求和的时间。
    LIQUID_TRACE_SCOPE(TraceStage::Combine, GetBlockIdx());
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
}  // namespace MegaMoeInt4
