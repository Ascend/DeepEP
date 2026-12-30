#pragma once

#include "kernels/mega_moe_urma/catlass_gmm/block_prologue_int4.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/block_mmad_int4.hpp"

namespace liquid256::gmm {
// 0 到 7 表示送给矩阵核的输入已经就绪，8 到 14 用于反向通知向量核读取结果。
constexpr int headFlag = 0;
constexpr int gatherFlag = headFlag + 1;
constexpr int activationFlag = gatherFlag + 3;
constexpr int sendFlag = activationFlag + parts;
constexpr int upFlag = 8;
constexpr int downFlag = upFlag + parts;
constexpr int sharedWave = parts - 2;
static_assert(activationFlag + parts <= upFlag && downFlag + parts <= 16);

struct Projection {
    __gm__ int8_t* input;
    __gm__ uint8_t* packed;
    __gm__ uint8_t* params;
    uint32_t n;
    uint32_t k;
    uint32_t stride;
    uint32_t task;
    __gm__ float* channelParams = nullptr;
    bool shortPrime = false;
    bool smallRank = false;
#ifdef DEEPEP_LIQUID_TRACE
    int issued = 0;
#endif
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
// 初始化各块空间的读写顺序。两层计算共用同一套编号，切到第二层时继续往后使用。
template <uint32_t banks, bool single>
__aicore__ inline void OpenRing()
{
#ifdef __DAV_C310_CUBE__
    // 启动时各输入位置都没有旧数据要等，允许第一批直接写入。
    if constexpr (useFixpipe) AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(0);
    for (uint32_t slot = 0; slot < actBanks; ++slot) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    for (uint32_t slot = 0; slot < stages; ++slot) {
        // 把空的一级缓存位置交给第一个向量核，允许它写入首批权重。
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        // 两个向量核各准备一半时，第二个核也需要收到可以写入的通知。
        if constexpr (!single) asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(1, emptyFlag + slot));
    }
    // 启动时各输入位置都没有旧数据要等，允许第一批直接写入。
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bank);
    // 让结果按行写出，方便后续逐行做门控和量化。
    AscendC::SetMMRowMajor();
    // 配置矩阵结果的写回方式，方便后续按行读出。
    asc_set_l0c_copy_nz_para(1, 0, 0);
#else
    for (uint32_t bank = 0; bank < inputBanks<banks, single>; ++bank) {
        // 初始化压缩权重的输入位置，允许第一批从显存直接读入。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
    }
    for (uint32_t bank = 0; bank < outputBanks<banks, single>; ++bank) {
        // 初始化展开后权重的输出位置，允许向量核直接写入。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
#endif
}

// 等待环形缓冲区中最后的读写完成，安全交还各槽位。
template <uint32_t banks, bool single>
__aicore__ inline void CloseRing()
{
#ifdef __DAV_C310_CUBE__
    // 把完成标记排在本核最后一次结果写回之后。
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
    // 等矩阵结果真正写完再退出，防止后处理提前复用这块空间。
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    // 恢复默认的存放顺序，交给后续任务使用。
    AscendC::SetMMColumnMajor();
    // 等最后的矩阵乘用完两套输入位置。
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    // 确认矩阵单元已经取走一级缓存里的最后几块激活。
    if constexpr (useFixpipe) AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(0);
    for (uint32_t slot = 0; slot < actBanks; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    for (uint32_t bank = 0; bank < inputBanks<banks, single>; ++bank) {
        // 等压缩权重都解码完成，再释放存放输入的片上空间。
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    }
    for (uint32_t bank = 0; bank < outputBanks<banks, single>; ++bank) {
        // 等展开后的最后几块都送到一级缓存，再释放输出空间。
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    // 确认矩阵核已经取走全部权重，后续任务可以重新使用这些位置。
    for (uint32_t slot = 0; slot < stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
#endif
}

#ifdef __DAV_C310_CUBE__
// 等负责取数的核通知这批输入已经到齐，矩阵核才能读它们。
__aicore__ inline void WaitInput(int flag)
{
    // 等负责准备输入的向量核通知本批行已经可读。
    asc_sync_intra_wait(PIPE_MTE2, PeerFlag(1, flag));
#ifdef DEEPEP_LIQUID_TRACE
    // 记录真正通过等待点的时间，单看发出等待指令的时刻会低估等待。
    // 在等待输入的指令之后插入一个可观察的时间点。
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    // 采样时等读取单元真正通过等待点，才能量出等输入用了多久。
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
#endif
}

// 一行的不同列由多个矩阵核分别写回。收齐这些列之后，向量核才能找到整行峰值。
__aicore__ inline void PublishProjection(int flag)
{
    // 本核只计算整行的一部分列，先报告自己负责的列已经写好。
    asc_sync_inter_arrive(PIPE_FIX, flag);
    // 等其他矩阵核也写好自己的列，让后续量化能看到完整的一行。
    asc_sync_inter_wait(PIPE_FIX, flag);
    // 告诉配对的向量核，现在可以按整行计算激活或准备回传了。
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, flag));
}
#endif

// 根据本卡每个专家收到的行数，判断能否逐专家穿插执行两层计算。
// 同一张卡上的矩阵核、向量核和回传任务都要得出相同结论，其他卡可以按自己的行数选择。
__aicore__ inline bool ExpertStream(__gm__ int64_t* ends, int experts, int merged)
{
    if (!merged || experts != 24 || ends[24] != ends[2]) return false;
    // 每个专家都要有输入，且它分给每个核的那部分都要能放进片上空间。
    bool fits = true;
    int previous = 0;
#pragma unroll 4
    for (int e = 0; e < 24; ++e) {
        const int next = ends[e];
        fits &= static_cast<uint32_t>(next - previous - 1) < streamMaxRows;
        previous = next;
    }
    return fits;
}

constexpr int streamLead = 4;
constexpr int streamExperts = 24;
// 把最后一批没有矩阵乘任务的核重新分组，让它们参与最后两个专家的量化。
constexpr int tailLanes = 14;
constexpr int tailStart = 4;
// 将尾部工作映射到参与收尾的核，平衡剩余分块。
__aicore__ inline int TailOrder(int lane)
{
    return (lane + 28 - tailStart) % 28;
}
constexpr int tailFlag = 15;
// 建表的核先通知矩阵核，矩阵核再通知展开权重的核。两边都收到后，收尾时才能再次使用编号 15。
constexpr int mapDone = 15;
constexpr uint32_t primedHalves = 2 * stages;
// 最后一次写入一级缓存时，可能还有三份权重在路上，正式算第一层时可以接着处理。
constexpr uint32_t primedReads = inputBanks<3, true> - 1;
static_assert(inputBanks<2, true> == inputBanks<3, true>);
static_assert(primedHalves + primedReads < 2 * (3840 / tile));
static_assert(3 * stages <= tailFlag && tailFlag < 16);
static_assert(primedHalves % 2 == 0 && primedHalves <= 2 * stages);
// 为输入分发保留编号 0 到 5。中间激活的通知需要多保留几步，避免下一位专家过早覆盖。
constexpr int rowFlag = 6;
constexpr int rowDepth = 8;
static_assert(rowFlag + rowDepth <= 16 && rowDepth > streamLead);

// 最先用 18 到 27 号核计算专家 0 的第一层，让前 15 个核有时间传数据。
// 后面的第二层优先分给工作较少的核，并给负责通信的核少排一些计算。
constexpr int firstUpLane = 18;
constexpr int rotation = 28 - firstUpLane;
// 先排除这一步还在算第一层的核，再给其余核分配第二层要算的列。
__aicore__ inline int DownColumn(int expert, int lane)
{
    constexpr uint32_t owners[streamExperts] = {0xff1f003, 0x7c00ffc, 0x03ff1f0, 0xfc7c00f, 0x8003fff, 0x0ffcec0,
                                                0xf1f003f, 0xc00ffc7, 0x3ff1f00, 0xc7c00ff, 0x003fff8, 0x3bffc00,
                                                0x3e003ff, 0x00fffc4, 0xdf3f003, 0xe000fff, 0x01fffc0, 0xfebc00b,
                                                0x7003ffc, 0x07fff00, 0xf822ff0, 0x8fff003, 0x001fffc, 0xffe000f};
    const uint32_t bit = 1U << lane;
    // 数一数排在本核前面的参与核，得到本核应负责的输出列编号。
    return (owners[expert] & bit) ? AscendC::GetBitCount<1>(owners[expert] & (bit - 1)) : -1;
}

// 调度一个输出列块的权重预取、激活搬入和点积计算，跨相邻行块复用权重。
template <uint32_t banks, bool single, bool local = false>
__aicore__ inline void IssueColumn(Projection& projection, __gm__ int64_t* ends, __gm__ int32_t* dot, int e,
                                   uint32_t col, uint32_t row, uint32_t m, uint32_t& sequence, uint32_t firstPending,
                                   bool linear, __gm__ int64_t* sample = nullptr)
{
    const uint32_t k = projection.k;
    const uint32_t groups = k / tile;
#ifdef __DAV_C310_CUBE__
    auto* scaleBuffer = reinterpret_cast<__cbuf__ uint8_t*>(7 * tileBytes);
    if (projection.channelParams) {
        // 同一列的系数对该专家的所有行相同，和输入一起预取，读取结束后交给 FIX。
        auto* channel = reinterpret_cast<__gm__ uint64_t*>(projection.channelParams) + e * projection.n + col * tile;
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(0);
        asc_copy_gm2l1_align(scaleBuffer, reinterpret_cast<__gm__ uint8_t*>(channel), 1, tile * 8, 0, 0, false,
                            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(0);
        copy_cbuf_to_fbuf(reinterpret_cast<__fbuf__ uint64_t*>(0), reinterpret_cast<__cbuf__ uint64_t*>(scaleBuffer),
                          1, tile * 8 / 64, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(0);
        set_fpc(0);
    }
    auto* x = projection.input;
    // 先读这个输出列块需要的第一块输入，让权重准备同时进行。
    LoadActivation(x + row * k, k, m, sequence);
#else
    auto* packed = projection.packed;
    auto* params = projection.params;
    const uint32_t columns = projection.n / tile;
    constexpr uint32_t halves = single ? 2 : 1;
    constexpr uint32_t ahead = inputBanks<banks, single> - 1;
    const uint32_t startTile = (e * columns + col) * groups;
    // 一个专家有很多行时，尽量保留它的权重，后续行可以接着用。
    const uint32_t expertBegin = !linear && e ? ends[e - 1] : 0;
    const auto policy = !linear && ends[e] - expertBegin > tile ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                                : asc_load_l2_cache_mode::NOTALLOC_KEEP;
    // 更换输出列或切换到下一批时，之前发起的读取仍然有效。两层权重格式相同，可以按原顺序接着搬。
    if constexpr (!single && groupK == 64) {
        // 只有专家和列号都与预读时相同，才能复用第一层已经准备好的权重。
        // 检查本核预取的内容是否刚好对应当前专家和输出列。
        if (projection.shortPrime && sequence == 0 && get_block_idx() >= 8 && e * columns + col == get_block_idx()) {
            constexpr uint32_t count = 5;
            for (uint32_t j = 0; j < count; ++j) {
                // 确认这块一级缓存可交给本次任务，直接沿用之前预取的内容。
                asc_sync_intra_wait(PIPE_MTE3, emptyFlag + j);
                // 通知矩阵核可以使用已经提前展开的这块权重。
                asc_sync_intra_arrive(PIPE_MTE3, PeerFlag(get_subblockid(), j));
            }
            for (uint32_t j = count; j < groups; ++j) {
                // 先取后面一块权重，读取期间可以展开前面已经到达的块。
                LoadWeight<banks, false>(packed, params, startTile + j, j, policy);
                // 取数进度足够领先时，把较早读到的一块展开并送到矩阵核。
                if (j >= count + ahead) Produce<banks, false>(j - ahead);
            }
            sequence += groups;
            return;
        }
    }
    if constexpr (banks == 5 && !single && groupK == 64) {
        // 3840 和 1280 都能分成若干组，每组恰好五块 256 列的权重，因此可以按固定顺序轮换五个位置。
        for (uint32_t p = 0; p < groups; p += 5) {
#pragma unroll
            for (uint32_t j = 0; j < 5; ++j) {
                // 先取后面一块权重，读取期间可以展开前面已经到达的块。
                LoadWeight<5, false>(packed, params, startTile + p + j, j, policy);
                // 取数进度足够领先时，把较早读到的一块展开并送到矩阵核。
                if (sequence != firstPending || p || j == 4) Produce<5, false>((j + 1) % 5);
            }
        }
        sequence += groups;
        return;
    }
    const uint32_t firstHalf = sequence * halves;
    // 已经提前读好的输入沿用原来的存放位置，避免重复搬运。
    const uint32_t skip = single && firstHalf == 0 && firstPending ? firstPending + ahead : 0;
#pragma unroll 2
    for (uint32_t p = skip; p < groups * halves; ++p) {
        const uint32_t current = firstHalf + p;
        // 根据当前列和计算进度，取回下一块要展开的权重和对应参数。
        LoadWeight<banks, single>(packed, params, startTile + p / halves, current, policy);
        if (current >= firstPending + ahead) {
            // 在新权重搬入期间展开较早读完的半块，减少矩阵核等权重的时间。
            Produce<banks, single>(current - ahead, sample ? sample + (current - ahead) : nullptr,
                                   sample && col == 0 && p == ahead);
        }
    }
    sequence += groups;
#endif
#ifdef __DAV_C310_CUBE__
    for (uint32_t g = 0; g < groups; ++g, ++sequence) {
        // 本块开始乘法之前先读下一块输入，两次计算之间就能少等一次搬运。
        if (g + 1 < groups) LoadActivation(x + row * k + (g + 1) * tile, k, m, sequence + 1);
        // 取当前输入与配套权重，分两次乘加到同一个结果里。
        Consume<single>(k, m, sequence, g, sample);
    }
    if constexpr (local) {
        // 先把点积留在矩阵核内部，等知道目标行号再写回。第一个专家总是从第 0 行开始，可以直接写。
        if (e) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            // 记录等待目标行号的起止时间，便于区分提前计算与等待写回。
            asc_store_dev(sample + 20, asc_get_system_cycle());
#endif
            // 等接收端排好各专家的行号，才知道提前算出的本地结果要写到哪里。
            asc_sync_intra_wait(PIPE_S, PeerFlag(1, mapDone));
            row = ends[e - 1];
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            // 记录等待目标行号的起止时间，便于区分提前计算与等待写回。
            asc_store_dev(sample + 21, asc_get_system_cycle());
#endif
        }
    }
    // 每行按模型的隐藏宽度预留。第一层只占前面一部分，门控读完后，第二层就能覆盖这行。
    const uint32_t stride = projection.stride;
    // 把累加后的整数点积按实际行距写回显存，后续向量核会逐行读取。
    if (projection.channelParams) {
        // 行起点与原 INT32 工作区一致，避免两层交错时覆盖其他行；每行只写一半字节。
        auto* output = reinterpret_cast<__gm__ half*>(dot + row * stride) + col * tile;
        asc_copy_l0c2gm(output, reinterpret_cast<__cc__ int32_t*>(0), tile, m, stride * 2,
                        (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        asc_unit_flag_mode::ENABLE_UPDATE, QuantMode_t::VDEQF16,
                        asc_relu_pre_mode::NONE, false, true, false, false);
        return;
    }
    asc_copy_l0c2gm(dot + row * stride + col * tile, reinterpret_cast<__cc__ int32_t*>(0), tile, m, stride,
                    (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::ENABLE_UPDATE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
#endif
}

// 即使某个核没有输出列，也要参加本次会合，防止其他核一直等。
#ifdef __DAV_C310_CUBE__
// 通知配对向量核该专家的投影数据已写回，空闲核也要参与事件交接。
__aicore__ inline void ReleaseExpert(int flag, bool consumer)
{
    // 等分散在其他核上的输出列都写完，确保同一专家的结果完整。
    asc_sync_inter_wait(PIPE_FIX, flag);
    // 只通知紧接着要处理这个专家结果的向量核。
    if (consumer) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, flag));
}
#endif

// 每次前进一步，既可以算新专家的第一层，也可以算较早专家的第二层。
// 在首次需要某一组输入时才等它到齐，避免开头就等全部专家。
template <uint32_t banks>
__aicore__ inline void StreamGmm(Projection& up, Projection& down, __gm__ int64_t* ends, __gm__ int32_t* dot,
                                 uint32_t& sequence LIQUID_TRACE_PARAM)
{
    // 用物理核编号划分计算工作，配对向量核沿用同一编号来准备权重。
    const int lane = get_block_idx();
#ifdef DEEPEP_LIQUID_TRACE
#ifdef __DAV_C310_CUBE__
    const int track = lane;
#else
    const int track = 28 + lane * 2;
#endif
    // 为第一层单独记时，和穿插执行的第二层区分开。
    TraceSpan first(trace, TraceStage::Gmm1, track);
    // 为第二层单独记时，便于查看它何时插入第一层计算。
    TraceSpan second(trace, TraceStage::Gmm2, track);
    // 记下逐专家交错计算的起点。
    first.mark(173);
    // 记下第一个需要主动取数据的专家，方便对照通信时间。
    asc_store_dev(first.record + 177, static_cast<int64_t>(firstReadExpert));
    // 记下第一层从哪个核开始分列，便于还原每核工作量。
    asc_store_dev(first.record + 178, static_cast<int64_t>(firstUpLane));
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
    // 标记本次按专家交错计算两层。
    asc_store_dev(first.record + 190, static_cast<int64_t>(1));
#endif
#endif
    for (int step = 0; step < streamExperts + streamLead; ++step) {
        const int ready = step - streamLead;
        const int upColumn = (lane + 28 + rotation - (step * 10) % 28) % 28;
        // 查找本核在较早专家的第二层是否分到了输出列。
        const int downColumn = ready >= 0 ? DownColumn(ready, lane) : -1;
        const int mark = 3 + step * 5;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
#ifdef __DAV_C310_VEC__
        // 找到本核的详细时间记录，防止与其他核互相覆盖。
        auto* sample = Detail(trace, lane);
#else
        auto* sample = first.record + 174;
#endif
#endif
#if defined(DEEPEP_LIQUID_TRACE) && (defined(__DAV_C310_CUBE__) || !defined(DEEPEP_LIQUID_TRACE_DETAIL))
        // 标记这一步开始调度以及第一层可以开始计算的时间。
        first.mark(mark);
#endif
#ifdef __DAV_C310_CUBE__
        // 只在需要首批行的步骤等输入，其他专家的读取可以继续。
        if (step == 0 || step == 16) WaitInput(headFlag);
        // 首批之后的行也要等接收端整理完毕，才能交给矩阵核。
        if (step == 3 || step == 21) WaitInput(gatherFlag);
        // 首次用到这组远端输入时才等待，前面计算的时间都能用来传输。
        if (step == firstReadExpert) WaitInput(gatherFlag + 1);
        // 走到编号为 11 的这一步才需要第二组输入，前面的计算可以和取数同时进行。
        if (step == 11) WaitInput(gatherFlag + 2);
#else
        // 用过的通知位置每隔八个专家再使用一次，先确认上一次已经结束。
        if (step < streamExperts) {
            const int flag = rowFlag + step % rowDepth;
            // 这个通知位置用过一轮，先确认上一个专家的激活已交付。
            if (step >= rowDepth) asc_sync_inter_wait(PIPE_MTE3, flag);
            // 告诉同组核本核完成了这轮交接，让负责激活的核继续推进。
            asc_sync_inter_arrive(PIPE_MTE3, flag);
        }
#endif
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
        // 标记这一步开始调度以及第一层可以开始计算的时间。
        if (step < streamExperts && upColumn < 10) first.mark(mark + 1);
#elif defined(DEEPEP_LIQUID_TRACE)
        // 标记这一步开始调度以及第一层可以开始计算的时间。
        first.mark(mark + 1);
#endif
        if (step < streamExperts && upColumn < 10) {
            const int row = step ? ends[step - 1] : 0;
            // 计算当前专家分给本核的第一层输出列。
            IssueColumn<banks, true>(up, ends, dot, step, upColumn, row, ends[step] - row, sequence, primedHalves,
                                     true LIQUID_SAMPLE_ARG(sample));
#ifdef DEEPEP_LIQUID_TRACE
            ++up.issued;
#endif
        }
#ifdef __DAV_C310_CUBE__
        // 本核写完第一层的列后报到，等这一行的其他列也完成。
        if (step < streamExperts) asc_sync_inter_arrive(PIPE_FIX, upFlag + step % streamLead);
#ifdef DEEPEP_LIQUID_TRACE
        // 保存当前专家第一层提交完毕的时间，用来对照激活何时启动。
        first.mark(144 + step);
#endif
        // 只有分到这位专家第二层输出列的 15 个核需要等待它的中间结果。
        // 只有负责该专家第二层的核才需要等它的激活结果。
        if (downColumn >= 0) WaitInput(activationFlag + ready % streamLead);
#endif
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
        // 记下本核从第一层转去处理第二层的时刻。
        if (downColumn >= 0 || (step < streamExperts && upColumn < 10)) first.mark(mark + 2);
#elif defined(DEEPEP_LIQUID_TRACE)
        // 记下本核从第一层转去处理第二层的时刻。
        first.mark(mark + 2);
        // 记录当前核拿到了第二层的哪一列，零表示这一步没有分到列。
        asc_store_dev(first.record + mark + 3, static_cast<int64_t>(downColumn + 1));
#endif
        if (downColumn >= 0) {
            const int row = ready ? ends[ready - 1] : 0;
            // 利用当前步骤空出的矩阵核，计算较早专家的第二层输出。
            IssueColumn<banks, true>(down, ends, dot, ready, downColumn, row, ends[ready] - row, sequence, primedHalves,
                                     true LIQUID_SAMPLE_ARG(sample));
#ifdef DEEPEP_LIQUID_TRACE
            ++down.issued;
#endif
        }
#ifdef __DAV_C310_CUBE__
        if (ready >= 0) {
            // 报告当前专家分给本核的第二层结果已经写好。
            asc_sync_inter_arrive(PIPE_FIX, downFlag + ready % streamLead);
        }
        // 先交付较早专家的第二层结果，再通知新专家开始算门控，保证同一通知位置可以安全复用。
        // 将上一个完成第二层计算的专家交给向量核做回传量化。
        if (ready > 0 && ready < streamExperts - 1) ReleaseExpert(downFlag + (ready - 1) % streamLead, lane < 16);
        if (ready == streamExperts - 2) {
            // 等最后几列都写好，让更多向量核一起处理收尾工作。
            asc_sync_inter_wait(PIPE_FIX, downFlag + ready % streamLead);
            // 通知负责这一组尾部行的向量核可以开始压缩结果。
            if (TailOrder(lane) < tailLanes) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, tailFlag));
        }
        if (ready == streamExperts - 1) {
            // 交付最后一个专家的第二层结果，确保收尾时每个专家都能被处理。
            ReleaseExpert(downFlag + ready % streamLead, lane >= 16);
            // 通知负责这一组尾部行的向量核可以开始压缩结果。
            if (TailOrder(lane) >= tailLanes) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, tailFlag));
        }
        if (step > 0 && step <= streamExperts)
            // 把上一位专家的第一层结果交给向量核做门控计算。
            ReleaseExpert(upFlag + (step - 1) % streamLead, step <= streamLead || lane >= 16);
#endif
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
        // 标记本步第二层和结果交接已经完成。
        if (downColumn >= 0) first.mark(mark + 4);
#elif defined(DEEPEP_LIQUID_TRACE)
        // 标记本步第二层和结果交接已经完成。
        first.mark(mark + 4);
#endif
    }
#ifdef DEEPEP_LIQUID_TRACE
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_CUBE__)
    // 在矩阵单元上设置时间观察点，区分指令提交与实际开始执行。
    AscendC::SetFlag<AscendC::HardEvent::M_S>(1);
    // 核对矩阵单元的首次等待已经结束，再结束这段采样。
    AscendC::WaitFlag<AscendC::HardEvent::M_S>(1);
    // 记录矩阵单元通过最后一个采样点的时间。
    first.mark(175);
#endif
    // 记下本核实际提交的列块数量，便于比较两层分工。
    asc_store_dev(first.record + 2, static_cast<int64_t>(up.issued));
    // 记录多少个专家可以轮流使用这组通知，方便区分不同轮次。
    asc_store_dev(first.record + 191, static_cast<int64_t>(rowDepth));
    // 记下本核实际提交的列块数量，便于比较两层分工。
    asc_store_dev(second.record + 2, static_cast<int64_t>(down.issued));
#endif
}

enum class Pass { Standalone, Up, Down };

// 只计算本批实际分到的专家和行，起止位置对齐到已有的矩阵块。
// 本批算完就通知后面的激活或回传任务，其他专家仍可继续计算。
template <uint32_t banks, Pass pass>
__aicore__ inline void RunGmm(Projection& projection, __gm__ int64_t* ends, __gm__ int32_t* dot, int experts,
                              Boundary first, Boundary last, int wave, uint32_t& sequence LIQUID_TRACE_PARAM,
                              __gm__ int32_t* activeExperts = nullptr, bool linear = false,
                              __gm__ int32_t* localPrefix = nullptr, int tailFrontier = 0, int extraExpert = -1)
{
    constexpr bool single = pass != Pass::Standalone;
    const uint32_t n = projection.n;
    auto& task = projection.task;
    const uint32_t columns = n / tile;
    const uint32_t firstPending = single ? 0 : sequence;
#ifdef DEEPEP_LIQUID_TRACE
    const auto phase = n == 2560 || n == 3072 ? TraceStage::Gmm1 : TraceStage::Gmm2;
#ifdef __DAV_C310_CUBE__
    // 分别记录矩阵核和配对向量核的工作区间，避免把等权重也算作矩阵乘。
    LIQUID_TRACE_SCOPE(phase, get_block_idx());
#else
    // 分别记录矩阵核和配对向量核的工作区间，避免把等权重也算作矩阵乘。
    LIQUID_TRACE_SCOPE(phase, 28 + get_block_idx() * 2 + get_subblockid());
#endif
    const int mark = 173 + 4 * wave;
    if constexpr (single) {
        // 记录本批开始等待和输入就绪的时刻。
        timer.mark(mark);
        if (!wave && pass == Pass::Up) {
            // 清掉上一次运行留下的分工记录，再写入本轮的选择。
            asc_store_dev(timer.record + 189, static_cast<int64_t>(0));
            // 清除上次按专家分工的记录，让图中只显示本轮的选择。
            asc_store_dev(timer.record + 190, static_cast<int64_t>(0));
        }
    }
#endif
#ifdef __DAV_C310_CUBE__
    // 第二层开算前只等本批的中间结果，下一批还可以继续做激活。
    if constexpr (pass == Pass::Down) WaitInput(activationFlag + wave);
    if constexpr (pass == Pass::Up) {
        // 第一层先等已推送的首批输入，后续行可以在计算期间继续传输。
        if (wave == 0) WaitInput(headFlag);
        // 进入新一批计算时，确认接收端已经补齐这一批的输入。
        if (wave == 1 || wave == 2) WaitInput(gatherFlag + wave);
    }
    // 标出首批已到达的最后一行，越过这里才需要等后续输入。
    const int head = pass == Pass::Up && !wave ? HeadRows(ends, experts) : 0;
    bool gathering = pass == Pass::Up && !wave;
#endif
    // 记录本批开始等待和输入就绪的时刻。
    if constexpr (single) LIQUID_TRACE_MARK(mark + 1);
    uint32_t begin = first.row;
    // 读取参与计算的核数，用它确定下一轮本核应处理的任务。
    uint32_t taskStride = get_block_num();
    uint32_t stopTask = (last.expert - first.expert) * columns;
    if constexpr (pass == Pass::Up) {
        // 最后两批输入已经到齐，让 22 和 23 号核提前算专家 19 的两列，后面仍按原来的行边界处理。
        if (linear && wave == 2) stopTask += 2;
        if (linear && wave == 3) task += 2;
    }
    if constexpr (pass == Pass::Down) {
        if (linear) {
            // 第一层算一列要读 15 块权重，第二层只需 5 块。给第一层工作少的核多分几列第二层。
            // 这样每个核在两层合计处理 190 或 195 块权重。
            constexpr uint8_t boundaries[parts][29] = {{0,  4,  8,  12, 16, 20, 24, 28, 32, 36,  40,  44,  48,  52, 56,
                                                        60, 64, 69, 74, 79, 84, 89, 94, 99, 104, 108, 112, 116, 120},
                                                       {0,  3,  6,  9,  12, 15, 18, 20, 22, 24, 26, 28, 30, 32, 34,
                                                        36, 38, 42, 46, 50, 54, 58, 62, 66, 70, 75, 80, 85, 90},
                                                       {0,  2,  4,  6,  8,  10, 12, 15, 18, 21, 24, 27, 30, 33, 36,
                                                        39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 71, 73, 75},
                                                       {0,  3,  6,  9,  12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42,
                                                        45, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 69, 72, 75}};
            // 用当前核编号算出本核负责的第一列，避免不同核重复计算。
            const int lane = get_block_idx();
            task = boundaries[wave][lane];
            stopTask = boundaries[wave][lane + 1];
            taskStride = 1;
        }
    }
    if constexpr (banks == 5 && !single && groupK == 64)
        if (projection.smallRank) {
            uint32_t previous = 0, mask = 0;
#pragma unroll 4
            for (int e = 0; e < 24; ++e) {
                uint32_t x = static_cast<uint32_t>(ends[e]);
                if (x != previous) mask |= 1U << e;
                previous = x;
            }
            // 用当前核编号算出本核负责的第一列，避免不同核重复计算。
            const uint32_t lane = get_block_idx();
            // 数出这一轮分给当前核的任务量，确定它负责的列区间。
            uint32_t active = __builtin_popcount(mask);
            for (uint32_t idx = lane; idx < active * columns; idx += 28) {
                const uint32_t ordinal = idx / columns;
                uint32_t msk = mask;
                for (uint32_t skip = 0; skip < ordinal; ++skip) msk &= msk - 1;
                // 从标记里找出接下来有任务的专家，跳过本批没有输入的专家。
                const int e = __builtin_ctz(msk);
                const uint32_t row = e ? static_cast<uint32_t>(ends[e - 1]) : 0;
                const uint32_t end = static_cast<uint32_t>(ends[e]);
                uint32_t c = idx % columns;

                // 当前专家分到的行较少，按输出列直接执行这一块矩阵乘。
                IssueColumn<banks, false>(projection, ends, dot, e, c, row, end - row, sequence, firstPending, true);
                // 每完成一个输出块就记录一次时间，按先后顺序保存。
                LIQUID_TRACE_MARK(3 + projection.issued++);
            }
#ifdef __DAV_C310_VEC__
            // 把提前读取但尚未展开的权重处理完，避免最后几列一直等输入。
            FinishWeights<banks, false>(firstPending, sequence);
#endif
            return;
        }
    for (int outer = first.expert; outer < experts && begin < last.row; ++outer) {
        // 输入少时，直接跳到下一个有输入的专家。
        if (activeExperts) outer = activeExperts[begin];
        const uint32_t stop = linear || ends[outer] >= last.row ? last.row : ends[outer];
        uint32_t end = stop;
        if constexpr (pass == Pass::Down) {
            if (begin < tailFrontier && tailFrontier < end) end = tailFrontier;
        }
        const uint32_t rowTiles = (end - begin + tile - 1) / tile;
        const uint32_t regular = linear ? stopTask : rowTiles * columns;
        uint32_t spill = 0;
        if constexpr (pass == Pass::Up) {
            // 某轮分到工作的核很少时，把剩余行的一半交给空闲核，沿用原来的首批输入范围。
            if (!linear && experts == 24 && (outer == 0 || wave >= 2) && rowTiles >= 3 &&
                (end - begin - 1) % tile + 1 >= 160) {
                const uint32_t remaining = regular % 28;
                if (remaining && remaining <= 4) spill = remaining;
            }
        }
        const uint32_t tasks = regular + spill;
        const uint32_t original = task;
        for (; task < tasks; task += taskStride) {
            const bool suffix = task >= regular;
            const uint32_t job = suffix ? task - spill : task;
            const uint32_t col = job % columns;
            const int e = linear ? first.expert + job / columns : outer;
            uint32_t row = linear ? (e ? ends[e - 1] : 0) : begin + job / columns * tile;
            const uint32_t rowEnd = linear ? ends[e] : end;
            uint32_t m = rowEnd - row < tile ? rowEnd - row : tile;
            if (spill && job >= regular - spill) {
                const uint32_t part = ((m * 50 / 100 + 15) / 16) * 16;
                if (suffix) {
                    row += part;
                    m -= part;
                } else
                    m = part;
            }
            if constexpr (pass == Pass::Up) {
                // 第一批可能只覆盖专家 0 的一部分，只跳过本地提前算完的那些行和列。
                if (localPrefix && e > 0 && (e == extraExpert || e * columns + col < 28) && row == ends[e - 1]) {
                    const uint32_t count = localPrefix[e] - localPrefix[e - 1];
                    const uint32_t skip = count < tile ? count : tile;
                    if (skip >= m) continue;
                    row += skip;
                    m -= skip;
                }
            }
#ifdef __DAV_C310_CUBE__
            if (gathering && row + m > head) {
                // 单独记录用完首批输入后等待剩余行的时间。
                LIQUID_TRACE_MARK(189);
                // 首批行已经算完，继续前先等接收端补齐本批余下的输入。
                WaitInput(gatherFlag);
                // 单独记录用完首批输入后等待剩余行的时间。
                LIQUID_TRACE_MARK(190);
                gathering = false;
            }
#endif
            // 用本核分到的行和列计算当前专家的一个输出块。
            IssueColumn<banks, single>(projection, ends, dot, e, col, row, m, sequence, firstPending, linear);
            // 每个核最多分到 170 个任务，时间记录按这个上限留空间。
            // 每完成一个输出块就记录一次时间，按先后顺序保存。
            LIQUID_TRACE_MARK(3 + projection.issued++);
        }
        // 剩下的行只分给这一轮空闲的核，下一轮仍按原有顺序分列。
        task = spill ? (original + 28 - regular % 28) % 28 : task - tasks;
        if constexpr (pass == Pass::Down) {
#ifdef __DAV_C310_CUBE__
            // 最后一批中较早算完的行先交给回传，矩阵核继续算剩余行。
            if (tailFrontier && end == tailFrontier) PublishProjection(downFlag + parts - 1);
#endif
            // 后续行到齐后，接着计算同一个专家剩下的行。
            if (end < stop) --outer;
        }
        begin = end;
    }
#ifdef __DAV_C310_VEC__
    // 把提前读取但尚未展开的权重处理完，避免最后几列一直等输入。
    if constexpr (!single) FinishWeights<banks, false>(firstPending, sequence);
#endif
#ifdef __DAV_C310_CUBE__
    if constexpr (pass == Pass::Up) {
        // 即使本核只算了首批行，也要接收后续行的通知，避免下一轮误用。
        if (gathering) WaitInput(gatherFlag);
        // 把本批第一层结果交给向量核，后续批次可以同时继续算。
        PublishProjection(upFlag + wave);
    }
    if constexpr (pass == Pass::Down) {
        // 把当前完成的第二层结果交给回传，最后一批由收尾逻辑负责。
        if (wave + 1 < parts) PublishProjection(downFlag + wave);
        // 这一批由两组向量核一起量化，再通知原先准备权重的那一组。
        if (wave == sharedWave) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, downFlag + wave));
    }
#endif
#ifdef DEEPEP_LIQUID_TRACE
    // 保存本核累计完成的工作量，用来核对每批处理了多少块。
    asc_store_dev(timer.record + 2, static_cast<int64_t>(projection.issued));
    // 记录本轮有几个计算批次，让流水图按实际批次拆开显示。
    asc_store_dev(timer.record + 191, static_cast<int64_t>(single ? parts : 1));
    if constexpr (single) {
        // 记录本批计算和结果交接结束的时间。
        timer.mark(mark + 2);
        // 保存本核累计完成的工作量，用来核对每批处理了多少块。
        asc_store_dev(timer.record + mark + 3, static_cast<int64_t>(projection.issued));
    }
#endif
}
#endif

// 一个核展开权重，另一个核同时做矩阵乘。算出的整数结果按专家分开保存。
template <uint32_t banks>
__aicore__ inline void LiquidGmm(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params,
                                     __gm__ int64_t* ends, __gm__ int32_t* dot, uint32_t experts, uint32_t n,
                                     uint32_t k LIQUID_TRACE_PARAM)
{
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    // 初始化各核的搬运与矩阵计算状态。
    asc_init();
    uint32_t sequence = 0;
    // 用物理核编号划分计算工作，配对向量核沿用同一编号来准备权重。
    Projection projection{x, packed, params, n, k, n, static_cast<uint32_t>(get_block_idx())};
    // 设置交替读写的权重和输入位置，让首批搬运可以开始。
    OpenRing<banks, false>();
    // 逐个处理收到输入的专家，把矩阵乘结果写到各自对应的行。
    RunGmm<banks, Pass::Standalone>(projection, ends, dot, experts, {0, 0},
                                    {static_cast<int>(experts), static_cast<int>(ends[experts - 1])}, 0,
                                    sequence LIQUID_TRACE_ARG);
    // 等最后一批输入用完、结果写回，再交还本次占用的临时空间。
    CloseRing<banks, false>();
#endif
}
}  // namespace liquid256::gmm
