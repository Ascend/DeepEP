#pragma once

#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include "liquid_trace.hpp"

// Fused integer GMM pipeline primitives.
//
// The Cube lane consumes INT8 activations and packed INT4 weights. AIV0
// produces weight tiles, while AIV1 handles activation readiness, GET,
// SwiGLU, return quantization, and progress publication. Ring flags connect
// producers and consumers so buffers can be reused without a whole-kernel
// barrier between every tile.
namespace liquid256::gmm {
constexpr uint32_t tile = 256;
constexpr uint32_t tileBytes = tile * tile;
constexpr uint32_t halfBytes = tileBytes / 2;
constexpr uint32_t packedBytes = halfBytes / 2;
constexpr uint32_t metaBytes = groupsPerTile * tile * 2;
// Each transfer covers K128. G64 has two parameter groups per half,
// whereas both halves of a G256 tile use the same channel parameters.
struct WeightLayout {
    static constexpr uint32_t paramBytes = groupK == 64 ? metaBytes / 2 : metaBytes;
    static constexpr uint32_t inputBytes = packedBytes + paramBytes;
};

// AIV0 feeds both halves in MIX. Standalone splits K between two AIVs.
template <uint32_t banks, bool single>
constexpr uint32_t inputBanks = single ? 4 : banks;
template <uint32_t banks, bool single>
constexpr uint32_t outputBanks = single ? 3 : banks;
// Give the producer one additional L1 tile to absorb short waits for
// activation rows. The activation reader needs only one tile of lookahead.
constexpr uint32_t stages = 5;
constexpr uint32_t actBanks = 8 - stages;
constexpr uint32_t emptyFlag = stages;
// Four row waves. Shrink a heavy peer's head to the first expert.
constexpr int parts = 4;
constexpr int headDivisor = 8;
// Switch to one expert above twice the balanced stripe size over 16 peers.
constexpr int headLoadDivisor = 16 * headDivisor / 2;
// Deliver eight case3 experts for the first 80 column tiles on balanced routes.
// 根据每卡专家数确定中段推送截止位置，供收发双方计算同一段行范围。
__aicore__ inline int MiddleExperts(int experts)
{
    return experts == 24 ? 8 : experts / 4 + 1;
}

// The second wire boundary follows the first two case3 waves.
// 返回第二个分发边界，使后续 FC1 波次能分段等待输入。
__aicore__ inline int SecondExperts(int experts)
{
    return experts == 24 ? 14 : 21;
}

struct Boundary {
    int expert;
    int row;
};

// Round up to an existing M tile boundary. Never insert an extra weight
// expansion or split a row across waves. Empty waves still signal completion.
// 根据专家累计行数划分四波任务，将切点对齐已有的 M 分块以免重复解码权重。
__aicore__ inline Boundary WaveEnd(__gm__ int64_t* ends, int experts, int wave)
{
    const int rows = ends[experts - 1];
    if (wave == parts - 1) return {experts, rows};
    // When the first eight experts carry 1/3 to 3/8 of the rows, use
    // 8/6/5/5 experts. The second gather then overlaps a longer FC1 wave.
    if (experts == 24 && rows >= 3072 && ends[7] * 3 >= rows && ends[7] * 8 <= rows * 3) {
        constexpr int boundaries[] = {8, 14, 19};
        const int count = boundaries[wave];
        return {count, static_cast<int>(ends[count - 1])};
    }
    const int target = ((wave + 1) * rows + parts - 1) / parts;
    int e = 0;
    while (e + 1 < experts && ends[e] < target) ++e;
    const int begin = e ? ends[e - 1] : 0;
    // Align hot E0 backwards so the short tile overlaps the local
    // prefix. Every subsequent interval then contains full M tiles.
    int aligned = begin + (target - begin + tile - 1) / tile * tile;
    if (experts == 24 && rows >= 2048 && e == 0 && ends[0] * 3 >= rows)
        aligned = ends[0] - (ends[0] - target) / tile * tile;
    if (aligned >= ends[e]) return {e + 1, static_cast<int>(ends[e])};
    return {e, aligned};
}

constexpr int singleExpertStreamDisabled = 1 << 30;

// Cut the last FC2 wave at an existing M tile boundary. Limit this to
// skewed ranks with enough work on both sides of the cut to overlap.
// 判断最后一波 FC2 能否再切出可提前回传的一段，返回分界行。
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

// 根据建表结果确定第一批可送入 FC1 的行数，限制热点专家对启动时间的影响。
__aicore__ inline int HeadRows(__gm__ int64_t* ends, int experts)
{
    // BuildMap supplies the common prefix, including locally packed rows.
    const int rows = ends[experts] & ~singleExpertStreamDisabled;
    // BuildMap bounds E0 by each sender's published head. Gather up
    // to six M tiles from those packets before waiting for the suffix.
    const int limit = experts == 24 && rows <= ends[0] ? 6 * static_cast<int>(tile) : 768;
    return rows < limit ? rows : limit;
}

static_assert((stages + actBanks) * tileBytes <= 512 * 1024);

static_assert(tileBytes * sizeof(int32_t) <= 256 * 1024);

// One producer expands all eight K32 planes, or two producers expand four each.
// Bit 4 selects the producer on the Cube side of an intra-block event.
// With one producer, 0..4 and 10..14 distinguish the two K128 halves.
// IDs 5..9 return each L1 slot after both halves have been consumed.
// 将流水槽和核间交接阶段映射为同步标志，避免相邻轮次互相覆盖。
__aicore__ inline uint32_t PeerFlag(uint32_t producer, uint32_t id)
{
    return (producer << 4) | id;
}

#ifdef __DAV_C310_VEC__
using namespace AscendC::Reg;

// 提取当前平面的高低半字节，用步长和偏移恢复有符号 INT8 权重。
template <uint16_t plane>
__simd_callee__ inline void ExpandPlane(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output, AddrReg& src, AddrReg& dst,
                                        RegTensor<uint16_t>& step, RegTensor<uint16_t>& offset,
                                        RegTensor<int8_t>& shifts, RegTensor<uint8_t>& nibbles,
                                        RegTensor<uint16_t>& signBits, MaskReg& bytes, MaskReg& pairs)
{
    RegTensor<uint8_t> packed;
    RegTensor<uint16_t> value;
    LoadAlign<uint8_t, LoadDist::DIST_US_B8>(packed, input + plane * tile * 16, src);
    ShiftRight(packed, packed, shifts, bytes);
    And(packed, packed, nibbles, bytes);
    // prepare_int8_int4_weights verifies both products fit in their own byte.
    value = offset;
    MulAddDst(value, reinterpret_cast<RegTensor<uint16_t>&>(packed), step, pairs);
    Xor(value, value, signBits, pairs);
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(output + plane * tile * 32,
                                                 reinterpret_cast<RegTensor<uint8_t>&>(value), dst, bytes);
}

// 将当前权重块对应的步长和偏移搬入片上缓冲区。
__simd_callee__ inline void LoadParams(__ubuf__ uint16_t* params, AddrReg& metadata, RegTensor<uint16_t>& step,
                                       RegTensor<uint16_t>& offset, RegTensor<uint16_t>& byteMask, MaskReg& pairs)
{
    RegTensor<uint16_t> meta;
    LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params, metadata);
    And(step, meta, byteMask, pairs);
    ShiftRights(offset, meta, static_cast<int16_t>(8), pairs);
    Muls(offset, offset, static_cast<uint16_t>(257), pairs);
}

// One byte pairs the same column of two K32 planes. Eight channels now
// fill a single 256-byte load and share a broadcast of their G64 parameters.
// A G64 parameter pair applies to each 64-wide K group. Expand the two
// groups represented by this K128 half into the signed-byte tile consumed by
// Cube. This conversion stays in the AIV producer and overlaps Cube work on
// the preceding weight tile.
// 对 K128 的两个 64 元素分组分别应用参数，生成 Cube 使用的 INT8 权重。
__simd_vf__ inline void ExpandG64(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    constexpr uint16_t groups = tile / 2 / 64;
    constexpr uint32_t planeBytes = tile * 32;
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + packedBytes);
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint8_t> nibbles;
    RegTensor<uint16_t> byteMask, signBits;
    Duplicate(nibbles, uint8_t(15), bytes);
    Duplicate(byteMask, uint16_t(255), pairs);
    Duplicate(signBits, uint16_t(0x8080), pairs);
    // Broadcast the upper byte of each [step, offset] pair with one VSELR.
    // Every byte lane j reads the offset at (j | 1) from its own register.
    RegTensor<int16_t> permutation;
    Arange(permutation, int16_t(0));
    Muls(permutation, permutation, int16_t(514), pairs);
    Adds(permutation, permutation, int16_t(257), pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        auto row = CreateAddrReg<uint8_t>(i, 256);
        RegTensor<uint8_t> packed[groups], low[groups], high[groups];
        RegTensor<uint16_t> meta[groups], step[groups], first[groups], second[groups];
#pragma unroll
        for (uint16_t j = 0; j < groups; ++j) {
            LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta[j], params + j * tile, metadata);
            LoadAlign<uint8_t, LoadDist::DIST_NORM>(packed[j], input + j * planeBytes, row);
            And(step[j], meta[j], byteMask, pairs);
            AscendC::Reg::Gather(reinterpret_cast<RegTensor<uint8_t>&>(first[j]),
                                 reinterpret_cast<RegTensor<uint8_t>&>(meta[j]),
                                 reinterpret_cast<RegTensor<uint8_t>&>(permutation));
            second[j] = first[j];
            And(low[j], packed[j], nibbles, bytes);
            ShiftRights(high[j], packed[j], int16_t(4), bytes);
            MulAddDst(first[j], reinterpret_cast<RegTensor<uint16_t>&>(low[j]), step[j], pairs);
            MulAddDst(second[j], reinterpret_cast<RegTensor<uint16_t>&>(high[j]), step[j], pairs);
            Xor(first[j], first[j], signBits, pairs);
            Xor(second[j], second[j], signBits, pairs);
            auto* dst = output + j * 2 * planeBytes;
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(dst, reinterpret_cast<RegTensor<uint8_t>&>(first[j]), row,
                                                         bytes);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(dst + planeBytes,
                                                         reinterpret_cast<RegTensor<uint8_t>&>(second[j]), row, bytes);
        }
    }
}

// 使用同一组参数解码 G256 权重块中的当前半块。
__simd_vf__ inline void ExpandG256(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output)
{
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + packedBytes);
    RegTensor<uint8_t> low, high, nibbles;
    RegTensor<int8_t> shifts;
    RegTensor<uint16_t> step, offset, byteMask, signBits;
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(low, 0, bytes);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(high, 4, bytes);
    Select(reinterpret_cast<RegTensor<uint8_t>&>(shifts), low, high, pairs);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(nibbles, 15, bytes);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(byteMask, 255, pairs);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(signBits, 0x8080, pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        auto src = CreateAddrReg<uint8_t>(i, 128);
        auto dst = CreateAddrReg<uint8_t>(i, 256);
        // K256 reuses the same parameters across all planes.
        LoadParams(params, metadata, step, offset, byteMask, pairs);
        ExpandPlane<0>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<1>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<2>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
        ExpandPlane<3>(input, output, src, dst, step, offset, shifts, nibbles, signBits, bytes, pairs);
    }
}

// The checkpoint stores packed codes and group metadata in separate arrays.
// Fetch both into adjacent UB ranges using the same ring-bank index so the
// producer sees a matched tile before it decodes or publishes it to L1.
// 预取下一段压缩权重及匹配的分组参数，为向量核解码做准备。
template <uint32_t banks, bool single>
__aicore__ inline void LoadWeight(__gm__ uint8_t* packed, __gm__ uint8_t* params, uint32_t weightTile,
                                  uint32_t sequence, asc_load_l2_cache_mode policy)
{
    const uint32_t producer = single ? sequence % 2 : get_subblockid();
    const uint32_t bank = sequence % inputBanks<banks, single>;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * WeightLayout::inputBytes);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    asc_copy_gm2ub_align(input, packed + (2 * weightTile + producer) * packedBytes, 1, packedBytes, 0, 0, false, policy,
                         0, 0);
    const uint32_t paramOffset = weightTile * metaBytes + (groupK == 64 ? producer * WeightLayout::paramBytes : 0);
    asc_copy_gm2ub_align(input + packedBytes, params + paramOffset, 1, WeightLayout::paramBytes, 0, 0, false, policy, 0,
                         0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
}

// 在 AIV 上将已预取的权重展开并送到 L1，通知配对的 Cube 消费对应槽位。
// Cube returns the ring credit after both K128 halves have been read. The
// producer must retain the L1 slot until that credit arrives.
template <uint32_t banks, bool single>
__aicore__ inline void Produce(uint32_t sequence LIQUID_SAMPLE_PARAM LIQUID_PROBE_PARAM)
{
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
    // The first half of column zero has sequence divisible by ten.
    // Its input wait uses a separate word after the 390 packed issues.
    if (probe) Tick(sample - sequence + 400 + sequence / 10);
#endif
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(source);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (probe) FinishVector();
    const int64_t issuedAt = sample ? asc_get_system_cycle() : 0;
#endif
    if constexpr (groupK == 64) {
        ExpandG64(input, output);
    } else {
        ExpandG256(input, output);
    }
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
    if (probe) FinishVector();
    if (sample) RecordIssue(sample, issuedAt);
#endif
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(source);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bank);
    // One credit protects the whole L1 tile. Both copies on AIV0 share
    // the same MTE3 queue and Cube returns the credit after the second read.
    if (!single || producer == 0) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
    copy_ubuf_to_cbuf(l1, output, 0, 1, halfBytes / 32, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    const uint32_t ready = single ? PeerFlag(0, producer * 2 * stages + slot) : PeerFlag(producer, slot);
    asc_sync_intra_arrive(PIPE_MTE3, ready);
}
// Only the last inputBanks-1 reads can still be pending. Consume those
// banks before CloseRing reclaims the UB and waits on Cube's credits.
// 回收权重生产流水仍在使用的搬运事件，避免退出时覆盖在途数据。
template <uint32_t banks, bool single>
__aicore__ inline void FinishWeights(uint32_t first, uint32_t end LIQUID_SAMPLE_PARAM)
{
    constexpr uint32_t ahead = inputBanks<banks, single> - 1;
    for (uint32_t p = end - first < ahead ? first : end - ahead; p < end; ++p) {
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
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
    asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, m, tile, 0, false);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
}

// 让 Cube 等待激活及解码权重就绪，将分块送入矩阵乘流水并累加点积。
// Each logical 256-wide K tile is issued as two K128 products. The first
// keeps the INT32 accumulator, and the last product releases the tile result
// to the epilogue.
template <bool single>
__aicore__ inline void Consume(uint32_t k, uint32_t m, uint32_t sequence, uint32_t group LIQUID_SAMPLE_PARAM)
{
    const uint32_t slot = sequence % stages;
    const uint32_t activation = sequence % actBanks;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + activation) * tileBytes);
    auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * tileBytes);
    auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(activation);
    for (uint32_t part = 0; part < 2; ++part) {
        auto* left = reinterpret_cast<__ca__ int8_t*>(part * halfBytes);
        auto* right = reinterpret_cast<__cb__ int8_t*>(part * halfBytes);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(part);
        asc_copy_l12l0a(left, a, 0, part * 4, mBlocks, 4, mBlocks, mBlocks);
        const uint32_t ready = single ? PeerFlag(0, part * 2 * stages + slot) : PeerFlag(part, slot);
        asc_sync_intra_wait(PIPE_MTE1, ready);
        asc_copy_l12l0b(right, b, 0, part * 4, 16, 4, 16, 16);
        if (!single || part == 1) asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(single ? 0 : part, emptyFlag + slot));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(part);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(part);
        // Only the last K128 product releases this tile to the NZ-to-ND store.
        const bool finalProduct = (group + 1) * tile == k && part == 1;
        const auto flag = finalProduct ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (sample && sequence == 0 && part == 0) {
            // Acknowledge the first MTE1 -> M dependency, once per Cube.
            AscendC::SetFlag<AscendC::HardEvent::M_S>(1);
            AscendC::WaitFlag<AscendC::HardEvent::M_S>(1);
            asc_store_dev(sample, asc_get_system_cycle());
        }
#endif
        asc_mmad(acc, left, right, m, 128, tile, flag, true, false, group == 0 && part == 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(part);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(activation);
}
#endif

// The AIV1-to-Cube inputs use 0..7. The reverse FIX signals use
// 8..14. Inter-core event IDs are local to the issuing engine type.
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
    bool shortPrime = false;
    bool smallRank = false;
#ifdef DEEPEP_LIQUID_TRACE
    int issued = 0;
#endif
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
// Keep all bank credits and the K-tile sequence live across both projections.
// 初始化激活与权重环形缓冲区的可写事件，使首轮生产可以启动。
template <uint32_t banks, bool single>
__aicore__ inline void OpenRing()
{
#ifdef __DAV_C310_CUBE__
    for (uint32_t slot = 0; slot < actBanks; ++slot) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    for (uint32_t slot = 0; slot < stages; ++slot) {
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        if constexpr (!single) asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(1, emptyFlag + slot));
    }
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bank);
    AscendC::SetMMRowMajor();
    asc_set_l0c_copy_nz_para(1, 0, 0);
#else
    for (uint32_t bank = 0; bank < inputBanks<banks, single>; ++bank) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
    }
    for (uint32_t bank = 0; bank < outputBanks<banks, single>; ++bank) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
#endif
}

// 等待环形缓冲区中最后的读写完成，安全交还各槽位。
template <uint32_t banks, bool single>
__aicore__ inline void CloseRing()
{
#ifdef __DAV_C310_CUBE__
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::SetMMColumnMajor();
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    for (uint32_t slot = 0; slot < actBanks; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    for (uint32_t bank = 0; bank < inputBanks<banks, single>; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    }
    for (uint32_t bank = 0; bank < outputBanks<banks, single>; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
#endif
}

#ifdef __DAV_C310_CUBE__
// 等待分发侧发布当前行段的就绪标志，再允许 Cube 读取激活。
__aicore__ inline void WaitInput(int flag)
{
    asc_sync_intra_wait(PIPE_MTE2, PeerFlag(1, flag));
#ifdef DEEPEP_LIQUID_TRACE
    // In diagnostic builds record the release of MTE2, not just issue
    // of its asynchronous wait instruction.
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
#endif
}

// A single epilogue row spans columns written by multiple Cubes. Join
// their FIX queues on hardware before notifying either vector lane.
// 为投影写回设置就绪事件，使向量核能消费相应结果。
__aicore__ inline void PublishProjection(int flag)
{
    asc_sync_inter_arrive(PIPE_FIX, flag);
    asc_sync_inter_wait(PIPE_FIX, flag);
    asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, flag));
}
#endif

// All three lanes and the separate final-return kernel select the same
// schedule from the local map. The wire protocol is unchanged on other ranks.
// 检查每个专家是否有数据且行数适合片上处理，决定是否使用逐专家调度。
__aicore__ inline bool ExpertStream(__gm__ int64_t* ends, int experts, int merged)
{
    if (!merged || experts != 24 || ends[24] != ends[2]) return false;
    // Each expert needs a nonempty M tile and one in-UB activation
    // stripe per lane. The row counts can differ across experts and ranks.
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
// AIV0 workers 4..16 have no E23 column. Pair them with worker 17
// while E23 uses the other 14 weight lanes and 12 activation lanes.
constexpr int tailLanes = 14;
constexpr int tailStart = 4;
// 将尾部工作映射到参与收尾的核，平衡剩余分块。
__aicore__ inline int TailOrder(int lane)
{
    return (lane + 28 - tailStart) % 28;
}
constexpr int tailFlag = 15;
// AIV1 -> Cube -> AIV0. Consumed before tailFlag reuses this slot.
constexpr int mapDone = 15;
constexpr uint32_t primedHalves = 2 * stages;
// After the last L1 write, the next three K128 reads are pending in UB.
// Their original MTE2_V events carry over into the first FC1 column.
constexpr uint32_t primedReads = inputBanks<3, true> - 1;
static_assert(inputBanks<2, true> == inputBanks<3, true>);
static_assert(primedHalves + primedReads < 2 * (3840 / tile));
static_assert(3 * stages <= tailFlag && tailFlag < 16);
static_assert(primedHalves % 2 == 0 && primedHalves <= 2 * stages);
// AIV inter-core flags 0..5 belong to dispatch. Keep the activation
// generation live longer than the four-step FC1 lead.
constexpr int rowFlag = 6;
constexpr int rowDepth = 8;
static_assert(rowFlag + rowDepth <= 16 && rowDepth > streamLead);

// E0 uses blocks 18..27 while blocks 0..14 submit dispatch and GET.
// FC1 advances by ten lanes per step. Retain the existing FC2 schedule
// through expert 9. Then assign the least loaded idle lanes first,
// charging peer owners one extra column for the FC2-only steps.
// Each block still handles 190 or 195 K tiles.
constexpr int firstUpLane = 18;
constexpr int rotation = 28 - firstUpLane;
// 根据专家和核编号分配 FC2 输出列，避开本步正在执行 FC1 的核。
__aicore__ inline int DownColumn(int expert, int lane)
{
    constexpr uint32_t owners[streamExperts] = {0xff1f003, 0x7c00ffc, 0x03ff1f0, 0xfc7c00f, 0x8003fff, 0x0ffcec0,
                                                0xf1f003f, 0xc00ffc7, 0x3ff1f00, 0xc7c00ff, 0x003fff8, 0x3bffc00,
                                                0x3e003ff, 0x00fffc4, 0xdf3f003, 0xe000fff, 0x01fffc0, 0xfebc00b,
                                                0x7003ffc, 0x07fff00, 0xf822ff0, 0x8fff003, 0x001fffc, 0xffe000f};
    const uint32_t bit = 1U << lane;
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
    auto* x = projection.input;
    LoadActivation(x + row * k, k, m, sequence);
#else
    auto* packed = projection.packed;
    auto* params = projection.params;
    const uint32_t columns = projection.n / tile;
    constexpr uint32_t halves = single ? 2 : 1;
    constexpr uint32_t ahead = inputBanks<banks, single> - 1;
    const uint32_t startTile = (e * columns + col) * groups;
    // Keep a hot expert's shared weights across M tiles and waves.
    const uint32_t expertBegin = !linear && e ? ends[e - 1] : 0;
    const auto policy = !linear && ends[e] - expertBegin > tile ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                                : asc_load_l2_cache_mode::NOTALLOC_KEEP;
    // Carry the MIX prefetch queue across column and wave boundaries.
    // Both projections have the same packed format. A pending bank
    // only needs its sequence number to complete the UB-to-L1 copy.
    if constexpr (!single && groupK == 64) {
        // Only the actual first FC1 (expert, column) can consume the L1 data
        // from dispatch. The stored tile order is unchanged on a miss.
        if (projection.shortPrime && sequence == 0 && get_block_idx() >= 8 && e * columns + col == get_block_idx()) {
            constexpr uint32_t count = 5;
            for (uint32_t j = 0; j < count; ++j) {
                asc_sync_intra_wait(PIPE_MTE3, emptyFlag + j);
                asc_sync_intra_arrive(PIPE_MTE3, PeerFlag(get_subblockid(), j));
            }
            for (uint32_t j = count; j < groups; ++j) {
                LoadWeight<banks, false>(packed, params, startTile + j, j, policy);
                if (j >= count + ahead) Produce<banks, false>(j - ahead);
            }
            sequence += groups;
            return;
        }
    }
    if constexpr (banks == 5 && !single && groupK == 64) {
        // 3840 and 1280 are both exact multiples of five K256 tiles.
        // The UB and L1 rings turn together; every event ID in the inner
        // loop is known at compile time, even across column boundaries.
        for (uint32_t p = 0; p < groups; p += 5) {
#pragma unroll
            for (uint32_t j = 0; j < 5; ++j) {
                LoadWeight<5, false>(packed, params, startTile + p + j, j, policy);
                if (sequence != firstPending || p || j == 4) Produce<5, false>((j + 1) % 5);
            }
        }
        sequence += groups;
        return;
    }
    const uint32_t firstHalf = sequence * halves;
    // A primed input is already in L1, with its original slot and sequence.
    const uint32_t skip = single && firstHalf == 0 && firstPending ? firstPending + ahead : 0;
#pragma unroll 2
    for (uint32_t p = skip; p < groups * halves; ++p) {
        const uint32_t current = firstHalf + p;
        LoadWeight<banks, single>(packed, params, startTile + p / halves, current, policy);
        if (current >= firstPending + ahead) {
            Produce<banks, single>(current - ahead LIQUID_SAMPLE_ARG(sample ? sample + (current - ahead) : nullptr)
                                                 LIQUID_SAMPLE_ARG(sample && col == 0 && p == ahead));
        }
    }
    sequence += groups;
#endif
#ifdef __DAV_C310_CUBE__
    for (uint32_t g = 0; g < groups; ++g, ++sequence) {
        if (g + 1 < groups) LoadActivation(x + row * k + (g + 1) * tile, k, m, sequence + 1);
        Consume<single>(k, m, sequence, g LIQUID_SAMPLE_ARG(sample));
    }
    if constexpr (local) {
        // Keep the local result in L0C until the output offset is known.
        // E0 starts at row zero and can go directly to FIX.
        if (e) {
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            asc_store_dev(sample + 20, asc_get_system_cycle());
#endif
            asc_sync_intra_wait(PIPE_S, PeerFlag(1, mapDone));
            row = ends[e - 1];
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
            asc_store_dev(sample + 21, asc_get_system_cycle());
#endif
        }
    }
    // FC1 writes 2I columns into an H-wide row. Once SwiGLU has
    // consumed the entire part, FC2 can overwrite exactly those rows.
    const uint32_t stride = projection.stride;
    asc_copy_l0c2gm(dot + row * stride + col * tile, reinterpret_cast<__cc__ int32_t*>(0), tile, m, stride,
                    (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::ENABLE_UPDATE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
#endif
}

// Keep one extra step of FIX work in flight. An empty lane arrives
// without writing a column. Its paired AIV must still consume the signal.
#ifdef __DAV_C310_CUBE__
// 通知配对向量核该专家的投影数据已写回，空闲核也要参与事件交接。
__aicore__ inline void ReleaseExpert(int flag, bool consumer)
{
    asc_sync_inter_wait(PIPE_FIX, flag);
    if (consumer) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(1, flag));
}
#endif

// 以专家为步长交错安排 FC1 和 FC2，在后续专家开始前按组等待对应 GET 输入。
// Rotate columns across the 28 Cube blocks. FC2 for an earlier ready expert
// can issue while FC1 advances, with each event retired before its ring slot
// is reused.
template <uint32_t banks>
__aicore__ inline void StreamGmm(Projection& up, Projection& down, __gm__ int64_t* ends, __gm__ int32_t* dot,
                                 uint32_t& sequence LIQUID_TRACE_PARAM)
{
    const int lane = get_block_idx();
#ifdef DEEPEP_LIQUID_TRACE
#ifdef __DAV_C310_CUBE__
    const int track = lane;
#else
    const int track = 28 + lane * 2;
#endif
    TraceSpan first(trace, TraceStage::Gmm1, track);
    TraceSpan second(trace, TraceStage::Gmm2, track);
    first.mark(173);
    asc_store_dev(first.record + 177, static_cast<int64_t>(firstReadExpert));
    asc_store_dev(first.record + 178, static_cast<int64_t>(firstUpLane));
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
    asc_store_dev(first.record + 190, static_cast<int64_t>(1));
#endif
#endif
    for (int step = 0; step < streamExperts + streamLead; ++step) {
        const int ready = step - streamLead;
        const int upColumn = (lane + 28 + rotation - (step * 10) % 28) % 28;
        const int downColumn = ready >= 0 ? DownColumn(ready, lane) : -1;
        const int mark = 3 + step * 5;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
#ifdef __DAV_C310_VEC__
        auto* sample = Detail(trace, lane);
#else
        auto* sample = first.record + 174;
#endif
#endif
#if defined(DEEPEP_LIQUID_TRACE) && (defined(__DAV_C310_CUBE__) || !defined(DEEPEP_LIQUID_TRACE_DETAIL))
        first.mark(mark);
#endif
#ifdef __DAV_C310_CUBE__
        if (step == 0 || step == 16) WaitInput(headFlag);
        if (step == 3 || step == 21) WaitInput(gatherFlag);
        if (step == firstReadExpert) WaitInput(gatherFlag + 1);
        if (step == 11) WaitInput(gatherFlag + 2);
#else
        // Join the paired AIV1 writers from the weight lane. Recycle each
        // event after eight experts, without stalling the corresponding FC1.
        if (step < streamExperts) {
            const int flag = rowFlag + step % rowDepth;
            if (step >= rowDepth) asc_sync_inter_wait(PIPE_MTE3, flag);
            asc_sync_inter_arrive(PIPE_MTE3, flag);
        }
#endif
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
        if (step < streamExperts && upColumn < 10) first.mark(mark + 1);
#elif defined(DEEPEP_LIQUID_TRACE)
        first.mark(mark + 1);
#endif
        if (step < streamExperts && upColumn < 10) {
            const int row = step ? ends[step - 1] : 0;
            IssueColumn<banks, true>(up, ends, dot, step, upColumn, row, ends[step] - row, sequence, primedHalves,
                                     true LIQUID_SAMPLE_ARG(sample));
#ifdef DEEPEP_LIQUID_TRACE
            ++up.issued;
#endif
        }
#ifdef __DAV_C310_CUBE__
        if (step < streamExperts) asc_sync_inter_arrive(PIPE_FIX, upFlag + step % streamLead);
#ifdef DEEPEP_LIQUID_TRACE
        first.mark(144 + step);
#endif
        // Only the 15 consumers of this expert need its activated rows.
        if (downColumn >= 0) WaitInput(activationFlag + ready % streamLead);
#endif
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
        if (downColumn >= 0 || (step < streamExperts && upColumn < 10)) first.mark(mark + 2);
#elif defined(DEEPEP_LIQUID_TRACE)
        first.mark(mark + 2);
        asc_store_dev(first.record + mark + 3, static_cast<int64_t>(downColumn + 1));
#endif
        if (downColumn >= 0) {
            const int row = ready ? ends[ready - 1] : 0;
            IssueColumn<banks, true>(down, ends, dot, ready, downColumn, row, ends[ready] - row, sequence, primedHalves,
                                     true LIQUID_SAMPLE_ARG(sample));
#ifdef DEEPEP_LIQUID_TRACE
            ++down.issued;
#endif
        }
#ifdef __DAV_C310_CUBE__
        if (ready >= 0) {
            asc_sync_inter_arrive(PIPE_FIX, downFlag + ready % streamLead);
        }
        // AIV1 handles the preceding FC2 before publishing FC1 activation.
        // This also retires each slot before its next generation is issued.
        if (ready > 0 && ready < streamExperts - 1) ReleaseExpert(downFlag + (ready - 1) % streamLead, lane < 16);
        if (ready == streamExperts - 2) {
            asc_sync_inter_wait(PIPE_FIX, downFlag + ready % streamLead);
            if (TailOrder(lane) < tailLanes) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, tailFlag));
        }
        if (ready == streamExperts - 1) {
            ReleaseExpert(downFlag + ready % streamLead, lane >= 16);
            if (TailOrder(lane) >= tailLanes) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, tailFlag));
        }
        if (step > 0 && step <= streamExperts)
            ReleaseExpert(upFlag + (step - 1) % streamLead, step <= streamLead || lane >= 16);
#endif
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
        if (downColumn >= 0) first.mark(mark + 4);
#elif defined(DEEPEP_LIQUID_TRACE)
        first.mark(mark + 4);
#endif
    }
#ifdef DEEPEP_LIQUID_TRACE
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_CUBE__)
    AscendC::SetFlag<AscendC::HardEvent::M_S>(1);
    AscendC::WaitFlag<AscendC::HardEvent::M_S>(1);
    first.mark(175);
#endif
    asc_store_dev(first.record + 2, static_cast<int64_t>(up.issued));
    asc_store_dev(first.record + 191, static_cast<int64_t>(rowDepth));
    asc_store_dev(second.record + 2, static_cast<int64_t>(down.issued));
#endif
}

enum class Pass { Standalone, Up, Down };

// 按指定波次的行边界推进分组矩阵乘，衔接跨专家和跨波次的预取状态。
// ``first`` and ``last`` come from actual receive counts and are aligned to
// complete M tiles. Each finished wave can release activation and return
// work while later experts continue.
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
    LIQUID_TRACE_SCOPE(phase, get_block_idx());
#else
    LIQUID_TRACE_SCOPE(phase, 28 + get_block_idx() * 2 + get_subblockid());
#endif
    const int mark = 173 + 4 * wave;
    if constexpr (single) {
        timer.mark(mark);
        if (!wave && pass == Pass::Up) {
            asc_store_dev(timer.record + 189, static_cast<int64_t>(0));
            asc_store_dev(timer.record + 190, static_cast<int64_t>(0));
        }
    }
#endif
#ifdef __DAV_C310_CUBE__
    if constexpr (pass == Pass::Down) WaitInput(activationFlag + wave);
    if constexpr (pass == Pass::Up) {
        if (wave == 0) WaitInput(headFlag);
        if (wave == 1 || wave == 2) WaitInput(gatherFlag + wave);
    }
    const int head = pass == Pass::Up && !wave ? HeadRows(ends, experts) : 0;
    bool gathering = pass == Pass::Up && !wave;
#endif
    if constexpr (single) LIQUID_TRACE_MARK(mark + 1);
    uint32_t begin = first.row;
    uint32_t taskStride = get_block_num();
    uint32_t stopTask = (last.expert - first.expert) * columns;
    if constexpr (pass == Pass::Up) {
        // The final gather has already released both waves. Give two
        // columns of expert 19 to cores 22 and 23 before starting FC2.
        // Leave the row boundaries for SwiGLU and the return path intact.
        if (linear && wave == 2) stopTask += 2;
        if (linear && wave == 3) task += 2;
    }
    if constexpr (pass == Pass::Down) {
        if (linear) {
            // One FC1 column consumes fifteen weight tiles, one FC2 column five.
            // Give more FC2 work to the lanes with just eight FC1 columns.
            // Prefixes over 28 physical cores partition 120/90/75/75 FC2
            // columns. Total cost over both layers is 190 or 195 K tiles.
            constexpr uint8_t boundaries[parts][29] = {{0,  4,  8,  12, 16, 20, 24, 28, 32, 36,  40,  44,  48,  52, 56,
                                                        60, 64, 69, 74, 79, 84, 89, 94, 99, 104, 108, 112, 116, 120},
                                                       {0,  3,  6,  9,  12, 15, 18, 20, 22, 24, 26, 28, 30, 32, 34,
                                                        36, 38, 42, 46, 50, 54, 58, 62, 66, 70, 75, 80, 85, 90},
                                                       {0,  2,  4,  6,  8,  10, 12, 15, 18, 21, 24, 27, 30, 33, 36,
                                                        39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 71, 73, 75},
                                                       {0,  3,  6,  9,  12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42,
                                                        45, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 69, 72, 75}};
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
            const uint32_t lane = get_block_idx();
            uint32_t active = __builtin_popcount(mask);
            for (uint32_t idx = lane; idx < active * columns; idx += 28) {
                const uint32_t ordinal = idx / columns;
                uint32_t msk = mask;
                for (uint32_t skip = 0; skip < ordinal; ++skip) msk &= msk - 1;
                const int e = __builtin_ctz(msk);
                const uint32_t row = e ? static_cast<uint32_t>(ends[e - 1]) : 0;
                const uint32_t end = static_cast<uint32_t>(ends[e]);
                uint32_t c = idx % columns;

                IssueColumn<banks, false>(projection, ends, dot, e, c, row, end - row, sequence, firstPending, true);
#ifdef DEEPEP_LIQUID_TRACE
                timer.mark(3 + projection.issued++);
#endif
            }
#ifdef __DAV_C310_VEC__
            FinishWeights<banks, false>(firstPending, sequence);
#endif
            return;
        }
    for (int outer = first.expert; outer < experts && begin < last.row; ++outer) {
        // Short projections can jump directly to the next nonempty expert.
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
            // Move half of the residual M work to idle Cubes in a
            // sparse round. The first expert and later waves can use the
            // split without changing the first wave's gather boundary.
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
                // E0 is trimmed at the wave boundary. Skip only the
                // local rows and columns that the prologue actually wrote.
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
                LIQUID_TRACE_MARK(189);
                WaitInput(gatherFlag);
                LIQUID_TRACE_MARK(190);
                gathering = false;
            }
#endif
            IssueColumn<banks, single>(projection, ends, dot, e, col, row, m, sequence, firstPending, linear);
#ifdef DEEPEP_LIQUID_TRACE
            // At most ceil((256 + 40) * 16 / 28) = 170 tasks per lane.
            timer.mark(3 + projection.issued++);
#endif
        }
        // The remainder jobs only use idle lanes in this stripe.
        // Preserve the original downstream column rotation.
        task = spill ? (original + 28 - regular % 28) % 28 : task - tasks;
        if constexpr (pass == Pass::Down) {
#ifdef __DAV_C310_CUBE__
            if (tailFrontier && end == tailFrontier) PublishProjection(downFlag + parts - 1);
#endif
            // Continue the same expert after the published M tiles.
            if (end < stop) --outer;
        }
        begin = end;
    }
#ifdef __DAV_C310_VEC__
    if constexpr (!single) FinishWeights<banks, false>(firstPending, sequence);
#endif
#ifdef __DAV_C310_CUBE__
    if constexpr (pass == Pass::Up) {
        // A core assigned only head rows still consumes the second event.
        if (gathering) WaitInput(gatherFlag);
        PublishProjection(upFlag + wave);
    }
    if constexpr (pass == Pass::Down) {
        if (wave + 1 < parts) PublishProjection(downFlag + wave);
        if (wave == sharedWave) asc_sync_intra_arrive(PIPE_FIX, PeerFlag(0, downFlag + wave));
    }
#endif
#ifdef DEEPEP_LIQUID_TRACE
    asc_store_dev(timer.record + 2, static_cast<int64_t>(projection.issued));
    asc_store_dev(timer.record + 191, static_cast<int64_t>(single ? parts : 1));
    if constexpr (single) {
        timer.mark(mark + 2);
        asc_store_dev(timer.record + mark + 3, static_cast<int64_t>(projection.issued));
    }
#endif
}
#endif

// 在独立混合核中协调权重展开和矩阵乘，将各专家的 INT32 点积写入输出区。
template <uint32_t banks>
__global__ __aicore__ void LiquidGmm(__gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params,
                                     __gm__ int64_t* ends, __gm__ int32_t* dot, uint32_t experts, uint32_t n,
                                     uint32_t k LIQUID_TRACE_PARAM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    asc_init();
    uint32_t sequence = 0;
    Projection projection{x, packed, params, n, k, n, static_cast<uint32_t>(get_block_idx())};
    OpenRing<banks, false>();
    RunGmm<banks, Pass::Standalone>(projection, ends, dot, experts, {0, 0},
                                    {static_cast<int>(experts), static_cast<int>(ends[experts - 1])}, 0,
                                    sequence LIQUID_TRACE_ARG);
    CloseRing<banks, false>();
#endif
}

}  // namespace liquid256::gmm

// 为分组矩阵乘选择对应的设备实例并提交到指定流。
extern "C" void liquid_gmm(void* stream, int8_t* x, uint8_t* packed, uint8_t* params, int64_t* ends, int32_t* dot,
                           int experts, int n, int k LIQUID_TRACE_HOST_PARAM)
{
    if (experts == 40) {
        liquid256::gmm::LiquidGmm<4>
            <<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k LIQUID_TRACE_ARG);
    } else {
        liquid256::gmm::LiquidGmm<3>
            <<<28, nullptr, stream>>>(x, packed, params, ends, dot, experts, n, k LIQUID_TRACE_ARG);
    }
}
