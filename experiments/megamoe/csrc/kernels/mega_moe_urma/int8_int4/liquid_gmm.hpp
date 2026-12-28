#pragma once

#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include "liquid_trace.hpp"

// 第一层（FC1）算出两组数，用其中一组控制另一组保留多少，这一步叫 SwiGLU。第二层（FC2）把结果变回输入的宽度。
// 一次只算矩阵中的一小块。向量核（AIV）在核内临时空间（UB）整理数据，再通过一级缓存（L1）把权重交给矩阵核（AIC）。
// 每个计算小组有一个矩阵核和两个向量核。矩阵核负责算两层矩阵乘。
// 第一个向量核把压缩的权重展开，第二个向量核取输入、算两层之间的中间结果，再把最终结果发回去。
// 每块存储空间都有可写和可读的通知，谁要用这块空间谁再等，其他核可以继续工作。
namespace liquid256::gmm {
constexpr uint32_t tile = 256;
constexpr uint32_t tileBytes = tile * tile;
constexpr uint32_t halfBytes = tileBytes / 2;
constexpr uint32_t packedBytes = halfBytes / 2;
constexpr uint32_t metaBytes = groupsPerTile * tile * 2;
// 每次取 128 个权重。每 64 个一组时要读两份参数，每 256 个一组时前后两次可共用一份参数。
struct WeightLayout {
    static constexpr uint32_t paramBytes = groupK == 64 ? metaBytes / 2 : metaBytes;
    static constexpr uint32_t inputBytes = packedBytes + paramBytes;
};

// 融合计算时由一个向量核准备前后两半权重，独立计算时由两个核各准备一半。
template <uint32_t banks, bool single>
constexpr uint32_t inputBanks = single ? 4 : banks;
template <uint32_t banks, bool single>
constexpr uint32_t outputBanks = single ? 3 : banks;
// 权重多预留一块位置，这样即使激活晚到一点，准备权重的核也能继续工作。
constexpr uint32_t stages = 5;
// 预取激活继续使用双缓冲。最后一个 64 KiB 区域留给按列打包的缩放系数。
constexpr uint32_t actBanks = (fixUp || fixDown ? 7 : 8) - stages;
constexpr uint32_t emptyFlag = stages;
// 按行分四批计算。某张卡首批行数过多时，优先只发第一个专家。
constexpr int parts = 4;
constexpr int headDivisor = 8;
// 超过均分行数两倍时，缩小第一批，让最早几行尽快送到。
constexpr int headLoadDivisor = 16 * headDivisor / 2;
// 确定第一段之后的发送边界。分布均匀时，前八个专家够第一层计算 80 个输出列块。
__aicore__ inline int MiddleExperts(int experts)
{
    return experts == 24 ? 8 : experts / 4 + 1;
}

// 选择下一段要发到哪个专家，让后面的第一层计算按需等数据。
__aicore__ inline int SecondExperts(int experts)
{
    return experts == 24 ? 14 : 21;
}

struct Boundary {
    int expert;
    int row;
};

// 用实际收到的行数划分四批，切点落在现有矩阵块边界上，避免为同一块再次展开权重。
// 即使一批恰好没有输入，也要发出完成通知。
__aicore__ inline Boundary WaveEnd(__gm__ int64_t* ends, int experts, int wave)
{
    const int rows = ends[experts - 1];
    if (wave == parts - 1) return {experts, rows};
    // 如果前八个专家占总行数的三分之一到八分之三，按 8、6、5、5 个专家分批。
    // 让第一批多算一会儿，给第二批输入的搬运留出时间。
    if (experts == 24 && rows >= 3072 && ends[7] * 3 >= rows && ends[7] * 8 <= rows * 3) {
        constexpr int boundaries[] = {8, 14, 19};
        const int count = boundaries[wave];
        return {count, static_cast<int>(ends[count - 1])};
    }
    const int target = ((wave + 1) * rows + parts - 1) / parts;
    int e = 0;
    while (e + 1 < experts && ends[e] < target) ++e;
    const int begin = e ? ends[e - 1] : 0;
    // 第一个专家太忙时，把不足一整块的行放在最前面，后续各批就可以整块处理。
    int aligned = begin + (target - begin + tile - 1) / tile * tile;
    if (experts == 24 && rows >= 2048 && e == 0 && ends[0] * 3 >= rows)
        aligned = ends[0] - (ends[0] - target) / tile * tile;
    if (aligned >= ends[e]) return {e + 1, static_cast<int>(ends[e])};
    return {e, aligned};
}

constexpr int singleExpertStreamDisabled = 1 << 30;

// 如果最后一批两侧都有足够多的行，就在已有块边界处分开，先发已经算好的那部分。
__aicore__ inline int TailFrontier(__gm__ int64_t* ends, int experts, int begin, bool merged)
{
    const int rows = ends[experts - 1];
    if (!merged || experts != 24 || rows - begin < 3 * tile || begin >= ends[18] || ends[0] * 3 < rows) return 0;
    const int target = begin + (rows - begin) * 43 / 100;
    int first = begin;
    for (int e = 0; e < experts; ++e) {
        const int end = ends[e];
        if (end <= begin) continue;
        if (end > target) {
            const int point = first + (target - first + tile - 1) / tile * tile;
            const int cut = point < end ? point : end;
            return cut < rows && cut > begin ? cut : 0;
        }
        first = end;
    }
    return 0;
}

// 从表里读出首批能送进第一层的行数。某个专家收到的行太多时，先算其中一部分。
__aicore__ inline int HeadRows(__gm__ int64_t* ends, int experts)
{
    // 建表时已经把本卡先准备好的输入计入首批。
    const int rows = ends[experts] & ~singleExpertStreamDisabled;
    // 第一位专家数据很多时，先用各卡已经送到的行算最多六个行块，再等剩余行。
    const int limit = experts == 24 && rows <= ends[0] ? 6 * static_cast<int>(tile) : 768;
    return rows < limit ? rows : limit;
}

static_assert((stages + actBanks) * tileBytes <= 512 * 1024);

static_assert(tileBytes * sizeof(int32_t) <= 256 * 1024);

// 用编号区分两半权重何时写好、整块空间何时能重用。
// 单核展开时，0 到 4 和 10 到 14 分别标记前后两半，5 到 9 表示矩阵核已用完这一整块。
__aicore__ inline uint32_t PeerFlag(uint32_t producer, uint32_t id)
{
    return (producer << 4) | id;
}

#ifdef __DAV_C310_VEC__
using namespace AscendC::Reg;

// 一个字节里存了两个权重。分别取出前后四位，按这组的比例和偏移量还原成带正负号的整数。
template <uint16_t plane>
__simd_callee__ inline void ExpandPlane(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output, AddrReg& src, AddrReg& dst,
                                        RegTensor<uint16_t>& step, RegTensor<uint16_t>& offset,
                                        RegTensor<int8_t>& shifts, RegTensor<uint8_t>& nibbles,
                                        RegTensor<uint16_t>& signBits, MaskReg& bytes, MaskReg& pairs)
{
    RegTensor<uint8_t> packed;
    RegTensor<uint16_t> value;
    // 取出同一输出通道的压缩权重，每个字节里放了两个数。
    LoadAlign<uint8_t, LoadDist::DIST_US_B8>(packed, input + plane * tile * 16, src);
    // 把需要的四位移到字节低端，分别取出这一对权重。
    ShiftRight(packed, packed, shifts, bytes);
    // 只留下低四位，防止相邻权重的位混进来。
    And(packed, packed, nibbles, bytes);
    // 加载模型时已经检查过，两组乘加结果各自都能放进一个字节。
    value = offset;
    // 按每组的步长和偏移还原两份权重，一次处理两个数。
    MulAddDst(value, reinterpret_cast<RegTensor<uint16_t>&>(packed), step, pairs);
    // 翻转两个字节的符号位，把带偏移的值变回有正负的整数。
    Xor(value, value, signBits, pairs);
    // 把展开后的权重按矩阵核读取的顺序放到片上。
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(output + plane * tile * 32,
                                                 reinterpret_cast<RegTensor<uint8_t>&>(value), dst, bytes);
}

// 将当前权重块对应的步长和偏移搬入片上缓冲区。
__simd_callee__ inline void LoadParams(__ubuf__ uint16_t* params, AddrReg& metadata, RegTensor<uint16_t>& step,
                                       RegTensor<uint16_t>& offset, RegTensor<uint16_t>& byteMask, MaskReg& pairs)
{
    RegTensor<uint16_t> meta;
    // 一次取出同组共用的步长和偏移，后面各列可以反复使用。
    LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params, metadata);
    // 低字节保存步长，先把它单独取出来。
    And(step, meta, byteMask, pairs);
    // 将高字节中的偏移移到低位。
    ShiftRights(offset, meta, static_cast<int16_t>(8), pairs);
    // 把偏移复制到两个字节，方便一条指令同时还原两个权重。
    Muls(offset, offset, static_cast<uint16_t>(257), pairs);
}

// 每 64 个权重共用一组参数。第 1 个和第 33 个放在同一个字节里，后面依次配对。
// 一次读取八个通道，分别取出每个字节的低四位和高四位，就能得到两段连续的权重。
__simd_vf__ inline void ExpandG64(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    constexpr uint16_t groups = tile / 2 / 64;
    constexpr uint32_t planeBytes = tile * 32;
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + packedBytes);
    // 让本次向量运算覆盖所有存放压缩权重的字节。
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    // 把相邻两个字节看作一对，让它们共用一次乘加计算。
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint8_t> nibbles;
    RegTensor<uint16_t> byteMask, signBits;
    // 用二进制的低四个 1 筛出每个字节里的第一个权重。
    Duplicate(nibbles, uint8_t(15), bytes);
    // 准备低八位全为 1 的值，后面用它从参数中取出步长。
    Duplicate(byteMask, uint16_t(255), pairs);
    // 每个字节的最高位都置 1，后面用它把无符号编码转成带符号权重。
    Duplicate(signBits, uint16_t(0x8080), pairs);
    // 每对参数中第二个字节存偏移，把它复制到两个位置就能同时还原一对权重。
    RegTensor<int16_t> permutation;
    // 先生成连续编号，用来定位各通道的偏移参数。
    Arange(permutation, int16_t(0));
    // 让相邻编号隔开两个字节，匹配每个通道的一对参数。
    Muls(permutation, permutation, int16_t(514), pairs);
    // 把读取位置移到每对参数的第二个字节，那里存放偏移。
    Adds(permutation, permutation, int16_t(257), pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        // 定位这轮要处理的八个输出通道的分组参数。
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        // 按每轮 256 字节定位当前八个通道对应的权重块。
        auto row = CreateAddrReg<uint8_t>(i, 256);
        RegTensor<uint8_t> packed[groups], low[groups], high[groups];
        RegTensor<uint16_t> meta[groups], step[groups], first[groups], second[groups];
#pragma unroll
        for (uint16_t j = 0; j < groups; ++j) {
            // 把当前这一组的步长和偏移一起取出，供组内 64 个权重复用。
            LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta[j], params + j * tile, metadata);
            // 一次读入八个通道的压缩权重，每个通道占 32 字节。
            LoadAlign<uint8_t, LoadDist::DIST_NORM>(packed[j], input + j * planeBytes, row);
            // 先取每对参数中的第一个字节作为步长。
            And(step[j], meta[j], byteMask, pairs);
            // 把第二个字节的偏移复制到同组各个位置，省去逐个取值。
            AscendC::Reg::Gather(reinterpret_cast<RegTensor<uint8_t>&>(first[j]),
                                 reinterpret_cast<RegTensor<uint8_t>&>(meta[j]),
                                 reinterpret_cast<RegTensor<uint8_t>&>(permutation));
            second[j] = first[j];
            // 低四位对应这一组前 32 个权重，把它们一起取出。
            And(low[j], packed[j], nibbles, bytes);
            // 高四位对应后 32 个权重，右移后就能套用相同的计算。
            ShiftRights(high[j], packed[j], int16_t(4), bytes);
            // 用步长和偏移还原前半组的 32 个权重。
            MulAddDst(first[j], reinterpret_cast<RegTensor<uint16_t>&>(low[j]), step[j], pairs);
            // 对后半组使用同一对参数，恢复另外 32 个权重。
            MulAddDst(second[j], reinterpret_cast<RegTensor<uint16_t>&>(high[j]), step[j], pairs);
            // 把前半组的无符号数转换成带正负号的权重。
            Xor(first[j], first[j], signBits, pairs);
            // 对后半组做同样的符号转换，保证两半采用相同的数值范围。
            Xor(second[j], second[j], signBits, pairs);
            auto* dst = output + j * 2 * planeBytes;
            // 按矩阵核要读的顺序写入前 32 个权重。
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(dst, reinterpret_cast<RegTensor<uint8_t>&>(first[j]), row,
                                                         bytes);
            // 把后 32 个权重写到紧挨着的下一段。
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(dst + planeBytes,
                                                         reinterpret_cast<RegTensor<uint8_t>&>(second[j]), row, bytes);
        }
    }
}

// 使用同一组参数解码 G256 权重块中的当前半块。
__simd_vf__ inline void ExpandG256(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    // 让本次向量运算覆盖所有存放压缩权重的字节。
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    // 把相邻两个字节看作一对，让它们共用一次乘加计算。
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + packedBytes);
    RegTensor<uint8_t> low, high, nibbles;
    RegTensor<int8_t> shifts;
    RegTensor<uint16_t> step, offset, byteMask, signBits;
    // 低四位已经在正确位置，给这些字节设置零位移。
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(low, 0, bytes);
    // 高四位要向右移动四位才能单独取出。
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(high, 4, bytes);
    // 让相邻位置分别取低四位和高四位，一次拆开一对权重。
    Select(reinterpret_cast<RegTensor<uint8_t>&>(shifts), low, high, pairs);
    // 用二进制的低四个 1 筛出每个字节里的第一个权重。
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(nibbles, 15, bytes);
    // 准备低八位全为 1 的值，后面用它从参数中取出步长。
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(byteMask, 255, pairs);
    // 每个字节的最高位都置 1，后面用它把无符号编码转成带符号权重。
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(signBits, 0x8080, pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        // 定位这轮要处理的八个输出通道的分组参数。
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        // 按每轮 128 字节定位这一组的压缩数据。
        auto src = CreateAddrReg<uint8_t>(i, 128);
        // 按每轮 256 字节定位当前八个通道对应的权重块。
        auto dst = CreateAddrReg<uint8_t>(i, 256);
        // 这 256 个权重共用同一组参数，读一次就可以连续处理下面四段。
        LoadParams(params, metadata, step, offset, byteMask, pairs);
        // 展开当前半块的第 1 段，得到前 32 个权重。
        ExpandPlane<0>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        // 沿用同一组参数，展开第 2 段的 32 个权重。
        ExpandPlane<1>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        // 展开第 3 段，接在前两段之后。
        ExpandPlane<2>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        // 展开最后 32 个权重，凑齐本次矩阵乘需要的 128 个数。
        ExpandPlane<3>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
    }
}

// 压缩权重和分组参数在显存中分开存放。读入时把同一块的数据放在相邻位置，避免解码时用错参数。
template <uint32_t banks, bool single>
__aicore__ inline void LoadWeight(__gm__ uint8_t* packed, __gm__ uint8_t* params, uint32_t weightTile,
                                  uint32_t sequence, asc_load_l2_cache_mode policy)
{
    // 两个向量核共同准备权重时，按各自编号确定负责前半块还是后半块。
    const uint32_t producer = single ? sequence % 2 : get_subblockid();
    const uint32_t bank = sequence % inputBanks<banks, single>;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * WeightLayout::inputBytes);
    // 等向量核用完上一块的压缩数据，再用原位置读入新权重。
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    // 先把当前半块的压缩权重从显存读到核内。
    asc_copy_gm2ub_align(input, packed + (2 * weightTile + producer) * packedBytes, 1, packedBytes, 0, 0, false, policy,
                         0, 0);
    const uint32_t paramOffset = weightTile * metaBytes + (groupK == 64 ? producer * WeightLayout::paramBytes : 0);
    // 把对应的步长和偏移放在权重旁边，避免展开时用错组。
    asc_copy_gm2ub_align(input + packedBytes, params + paramOffset, 1, WeightLayout::paramBytes, 0, 0, false, policy, 0,
                         0);
    // 让计算单元在权重和参数都搬完时收到通知。
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
}

// 把预先读入的权重展开并送到矩阵核的一级缓存。前后两半都被取走后，原位置才能写入新的权重。
template <uint32_t banks, bool single>
__aicore__ inline void Produce(uint32_t sequence LIQUID_SAMPLE_PARAM LIQUID_PROBE_PARAM)
{
    // 两个向量核共同准备权重时，按各自编号确定负责前半块还是后半块。
    const uint32_t producer = single ? sequence % 2 : get_subblockid();
    constexpr uint32_t outputs = outputBanks<banks, single>;
    constexpr uint32_t inputs = inputBanks<banks, single>;
    const uint32_t source = sequence % inputs;
    const uint32_t bank = sequence % outputs;
    static_assert(inputs * WeightLayout::inputBytes + outputs * halfBytes <= 248 * 1024);
    const uint32_t slot = (single ? sequence / 2 : sequence) % stages;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(source * WeightLayout::inputBytes);
    auto* output = reinterpret_cast<__ubuf__ uint8_t*>(inputs * WeightLayout::inputBytes + bank * halfBytes);
    auto* l1 = reinterpret_cast<__cbuf__ uint8_t*>(slot * tileBytes + producer * halfBytes);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // 第一列的首个半块每隔十次出现一次，单独记录它等待输入的时间，避开前 390 个计算记录。
    // 记下开始等待权重的时刻，方便把等待与展开计算分开。
    if (probe) Tick(sample - sequence + 400 + sequence / 10);
#endif
    // 等这半块的权重和参数都读完再开始展开。
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(source);
    // 等上批展开结果已送到矩阵核，再复用它占用的空间。
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // 采样前等之前的向量计算结束，避免把前一块的耗时算进来。
    if (probe) FinishVector();
    // 记录发起权重展开的时刻，用于计算本块的处理时间。
    const int64_t issuedAt = sample ? asc_get_system_cycle() : 0;
#endif
    if constexpr (groupK == 64) {
        // 每 64 个权重使用各自的步长和偏移，恢复成矩阵乘能直接读取的整数。
        ExpandG64(input, output);
    } else {
        // 同一组参数覆盖 256 个权重，本次只展开要用的那一半。
        ExpandG256(input, output);
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    // 采样时等本次展开真正执行完，量出计算本身用了多久。
    if (probe) FinishVector();
    // 记下这半块权重从提交到采样结束的时间，供流水图分析。
    if (sample) RecordIssue(sample, issuedAt);
#endif
    // 原来的压缩数据已用完，可以开始往这个位置读下一块。
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(source);
    // 通知搬运单元把已经展开的权重送往一级缓存。
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bank);
    // 确认权重展开完成，搬运单元才可以读取这些结果。
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bank);
    // 两半权重按顺序写入同一个位置，矩阵核读完第二半才交还整块空间。
    // 先等矩阵核用完上一次的整块权重，防止覆盖还在用的后半块。
    if (!single || producer == 0) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
    // 将展开后的半块送进矩阵核的一级缓存，省去写回显存再读一次。
    copy_ubuf_to_cbuf(l1, output, 0, 1, halfBytes / 32, 0, 0);
    // 标出这半块已送走，向量核可以复用原来的输出空间。
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    // 为当前半块选择通知编号，确保等待方拿到的是同一块权重。
    const uint32_t ready = single ? PeerFlag(0, producer * 2 * stages + slot) : PeerFlag(producer, slot);
    // 通知矩阵核这一半已送到，它可以先算这一半。
    asc_sync_intra_arrive(PIPE_MTE3, ready);
}
// 主循环结束时，最后几次读取可能还没处理完。先展开这几块，再交还片上空间。
template <uint32_t banks, bool single>
__aicore__ inline void FinishWeights(uint32_t first, uint32_t end LIQUID_SAMPLE_PARAM)
{
    constexpr uint32_t ahead = inputBanks<banks, single> - 1;
    for (uint32_t p = end - first < ahead ? first : end - ahead; p < end; ++p) {
        // 处理循环末尾已经读入、还没来得及展开的权重。
        Produce<banks, single>(p LIQUID_SAMPLE_ARG(sample ? sample + p : nullptr));
    }
}

#endif

#ifdef __DAV_C310_CUBE__
// 按行块和 K 分段将量化激活预取到 L1。
__aicore__ inline void LoadActivation(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence)
{
    const uint32_t slot = sequence % actBanks;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + slot) * tileBytes);
    // 等矩阵核取完旧输入，才用同一块一级缓存装新输入。
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    // 设置输入行在一级缓存中的间距，让不同小块落到正确位置。
    asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
    // 从显存取输入的同时改成矩阵核需要的分块顺序，省去单独重排。
    asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, m, tile, 0, false);
    // 输入转成矩阵核需要的排列后，通知下一步可以取走。
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
}

// 把沿输入方向的 256 个数拆成两次各 128 个的乘法。中途保留 32 位整数和，最后一次乘完再写出。
template <bool single>
__aicore__ inline void Consume(uint32_t k, uint32_t m, uint32_t sequence, uint32_t group LIQUID_SAMPLE_PARAM)
{
    const uint32_t slot = sequence % stages;
    const uint32_t activation = sequence % actBanks;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + activation) * tileBytes);
    auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * tileBytes);
    auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
    // 等这一块激活完整地搬入一级缓存，才能送进乘法单元。
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(activation);
    for (uint32_t part = 0; part < 2; ++part) {
        auto* left = reinterpret_cast<__ca__ int8_t*>(part * halfBytes);
        auto* right = reinterpret_cast<__cb__ int8_t*>(part * halfBytes);
        // 等上一次乘法用完这块内部存储，避免下一次搬运覆盖它。
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(part);
        // 把这半块输入送到矩阵乘法的左侧，行数由本专家实际收到的输入决定。
        asc_copy_l12l0a(left, a, 0, part * 4, mBlocks, 4, mBlocks, mBlocks);
        // 为当前半块选择通知编号，确保等待方拿到的是同一块权重。
        const uint32_t ready = single ? PeerFlag(0, part * 2 * stages + slot) : PeerFlag(part, slot);
        // 只等本次要算的半块权重，另一半还可以继续展开。
        asc_sync_intra_wait(PIPE_MTE1, ready);
        // 把对应的半块权重送到矩阵乘法的右侧。
        asc_copy_l12l0b(right, b, 0, part * 4, 16, 4, 16, 16);
        // 两半都取走后，通知准备权重的核可以覆盖这个位置。
        if (!single || part == 1) asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(single ? 0 : part, emptyFlag + slot));
        // 让乘法单元在左右两份数据都准备好之后收到通知。
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(part);
        // 等左右两侧的数据都到齐，再开始本次矩阵乘。
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(part);
        // 只有最后一段乘完才能把整块结果转回按行排列的格式并写出。
        const bool finalProduct = (group + 1) * tile == k && part == 1;
        const auto flag = finalProduct ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (sample && sequence == 0 && part == 0) {
            // 确认第一个 MTE1 -> M 依赖关系，每个 Cube 仅确认一次。
            // 在矩阵单元上设置时间观察点，区分指令提交与实际开始执行。
            AscendC::SetFlag<AscendC::HardEvent::M_S>(1);
            // 打点时确认矩阵单元已通过第一次等待，区分等数据和实际计算。
            AscendC::WaitFlag<AscendC::HardEvent::M_S>(1);
            // 记录矩阵核真正拿到第一批输入的时刻，便于定位开头的等待。
            asc_store_dev(sample, asc_get_system_cycle());
        }
#endif
        // 每次沿输入方向算 128 个数的乘积和，第一段清零，后续各段接着累加。
        asc_mmad(acc, left, right, m, 128, tile, flag, true, false, group == 0 && part == 0);
        // 本次乘法用完左右两块输入后，可以搬入下一对数据。
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(part);
    }
    // 矩阵核已取完这块激活，一级缓存中对应位置可以重新填充。
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(activation);
}
#endif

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
    if constexpr (fixUp || fixDown) AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(0);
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
    if constexpr (fixUp || fixDown) AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(0);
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
                                   bool linear LIQUID_SAMPLE_PARAM)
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
            Produce<banks, single>(current - ahead LIQUID_SAMPLE_ARG(sample ? sample + (current - ahead) : nullptr)
                                                 LIQUID_SAMPLE_ARG(sample && col == 0 && p == ahead));
        }
    }
    sequence += groups;
#endif
#ifdef __DAV_C310_CUBE__
    for (uint32_t g = 0; g < groups; ++g, ++sequence) {
        // 本块开始乘法之前先读下一块输入，两次计算之间就能少等一次搬运。
        if (g + 1 < groups) LoadActivation(x + row * k + (g + 1) * tile, k, m, sequence + 1);
        // 取当前输入与配套权重，分两次乘加到同一个结果里。
        Consume<single>(k, m, sequence, g LIQUID_SAMPLE_ARG(sample));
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
#ifdef DEEPEP_LIQUID_TRACE
                // 每完成一个输出块就记录一次时间，按先后顺序保存。
                timer.mark(3 + projection.issued++);
#endif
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
#ifdef DEEPEP_LIQUID_TRACE
            // 每个核最多分到 170 个任务，时间记录按这个上限留空间。
            // 每完成一个输出块就记录一次时间，按先后顺序保存。
            timer.mark(3 + projection.issued++);
#endif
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
__global__ __aicore__ void LiquidGmm(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params,
                                     __gm__ int64_t* ends, __gm__ int32_t* dot, uint32_t experts, uint32_t n,
                                     uint32_t k LIQUID_TRACE_PARAM)
{
    // 让一个矩阵核配两个向量核，分别做矩阵乘和权重展开。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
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

// 为分组矩阵乘选择对应的设备实例并提交到指定流。
extern "C" void liquid_gmm(void* stream, int8_t* x, uint8_t* packed, uint8_t* params, int64_t* ends, int32_t* dot,
                           int experts, int n, int k LIQUID_TRACE_HOST_PARAM)
{
    if (experts == 40) {
        // 每卡 40 个专家时用四块输入空间交替供数，启动 28 个核共同完成矩阵乘。
        liquid256::gmm::LiquidGmm<4>
            <<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k LIQUID_TRACE_ARG);
    } else {
        // 每卡 24 个专家时用三块输入空间，按实际收到的行数启动矩阵乘。
        liquid256::gmm::LiquidGmm<3>
            <<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k LIQUID_TRACE_ARG);
    }
}
