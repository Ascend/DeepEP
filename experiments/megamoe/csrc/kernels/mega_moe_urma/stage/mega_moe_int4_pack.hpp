#pragma once

#include "kernels/mega_moe_urma/stage/mega_moe_int4_route_prepare.hpp"
#include "kernels/mega_moe_urma/epilogue/block_epilogue_activation_int4.hpp"

namespace liquid256 {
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
__aicore__ inline void LiquidRoutePack(__gm__ int32_t* ids, __gm__ int32_t* inverse, __gm__ int32_t* ends, __gm__ Input* x,
                         __gm__ float* smooth, __gm__ int8_t* packed, __gm__ float* packedScale, int experts, int slots,
                         int width, __gm__ uint8_t* base, int rank, __gm__ int32_t* weights LIQUID_TRACE_PARAM)
{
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
            Simt::VF_CALL<RouteSmall>(Simt::Dim3{threads}, ids, inverse, ends, experts, slots,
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
                                                reinterpret_cast<__ubuf__ const int32_t*>(scaleOffset), weights, stripe, slots);
            } else if (stripe == 32) {
                // 本核负责 32 个路由位置，给每个位置算出按专家排列后的行号。
                Simt::VF_CALL<RouteLarge<32>>(Simt::Dim3{threads}, ids, inverse, ends, histogram,
                                              experts, slots, counts);
            } else if (stripe == 64) {
                // 本核负责 64 个路由位置，用前面分片的计数确定这些行接在哪里。
                Simt::VF_CALL<RouteLarge<64>>(Simt::Dim3{threads}, ids, inverse, ends, histogram,
                                              experts, slots, counts);
            } else {
                // 大批量时每核最多处理 80 个位置，末片只给实际存在的输入分配行号。
                Simt::VF_CALL<RouteLarge<routeStripe>>(Simt::Dim3{threads}, ids, inverse, ends, histogram,
                                                       experts, slots, counts);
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
}  // namespace row_quant
}  // namespace liquid256
