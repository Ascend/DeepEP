#pragma once

#include "kernels/mega_moe_urma/stage/mega_moe_int4_short_dispatch.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_int4_reduce.hpp"

namespace liquid256 {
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
__aicore__ inline void CombinePackets(__gm__ uint8_t* base, __gm__ int32_t* ids, __gm__ bfloat16_t* y, Wire w,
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
            const int32_t id = ids[8 * token + s];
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
