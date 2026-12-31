#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_int4_compute_contract.hpp"

namespace MegaMoeInt4::gmm {
#ifdef __DAV_C310_VEC__
using namespace AscendC::Reg;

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
    const uint32_t paramOffset = weightTile * metaBytes + producer * WeightLayout::paramBytes;
    // 把对应的步长和偏移放在权重旁边，避免展开时用错组。
    asc_copy_gm2ub_align(input + packedBytes, params + paramOffset, 1, WeightLayout::paramBytes, 0, 0, false, policy, 0,
                         0);
    // 让计算单元在权重和参数都搬完时收到通知。
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
}

// 把预先读入的权重展开并送到矩阵核的一级缓存。前后两半都被取走后，原位置才能写入新的权重。
template <uint32_t banks, bool single>
__aicore__ inline void Produce(uint32_t sequence, __gm__ int64_t* sample = nullptr, bool probe = false)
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
    // 每 64 个权重共用一组步长和偏移。
    ExpandG64(input, output);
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
__aicore__ inline void FinishWeights(uint32_t first, uint32_t end, __gm__ int64_t* sample = nullptr)
{
    constexpr uint32_t ahead = inputBanks<banks, single> - 1;
    for (uint32_t p = end - first < ahead ? first : end - ahead; p < end; ++p) {
        // 处理循环末尾已经读入、还没来得及展开的权重。
        Produce<banks, single>(p, sample ? sample + p : nullptr);
    }
}

#endif
}  // namespace MegaMoeInt4::gmm
