// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/ll_transport.h>
#include <ubx/kernels/combine_ep16_layout.h>
#include <deep_ep/common/compiled.hpp>
#include <c_api/defs/defs.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/sync/sync.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_broadcast.h>
#include <c_api/reg_compute/compute/reg_compare.h>
#include <c_api/reg_compute/compute/reg_index.h>
#include <c_api/reg_compute/compute/reg_logic.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/compute/reg_permute_sel.h>
#include <c_api/reg_compute/compute/reg_reduce.h>
#include <c_api/reg_compute/gather/ub_gather.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/scatter/ub_scatter.h>
#include <c_api/reg_compute/store/storealign.h>

namespace UbxCombine::Ep16 {
using Row = Layout::RowLayout<EP16_HIDDEN>;
}

namespace UbxCombine::Ep16::PayloadProbe {
constexpr uint32_t fragmentBytes = Layout::blockBytes;
constexpr uint32_t tileWidth = Layout::TileWidth(EP16_HIDDEN);
constexpr uint32_t payloadBytes = 2U * tileWidth, fragments = payloadBytes / fragmentBytes;
constexpr uint32_t witness = 480, blocksPerSlot = Layout::mailboxBlocks;
constexpr uint32_t stride = Layout::mailboxBytes, footerBlock = blocksPerSlot - 1U;
constexpr uint32_t escapeReady = 1U << fragments, footer = footerBlock * fragmentBytes + witness;
static_assert(fragments > 0 && fragments <= footerBlock);

// A zeroed SHMEM stripe is empty. Encode only a zero witness as 1. A row
// containing either 0 or 1 also publishes a 32-byte record with the bitmap of
// original zeros. Thus even all-zero rows and arbitrary NaN payloads round-trip.
__simd_vf__ inline void Encode(__ubuf__ uint32_t* first, __ubuf__ uint32_t* record)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t n = fragments, headerWords = 8, firstWord = 1;
    const auto active = asc_update_mask_b32(n);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, ones, zeros, bits, zeroBits, special, sum, hasEscape, value, header;
    asc_duplicate_scalar(ones, 1U, all);
    asc_duplicate_scalar(zeros, 0U, all);
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(7), all);
    auto probes = asc_gather(first, index, active);
    const auto empty = asc_eq_scalar(probes, 0U, active);
    asc_scatter(first, ones, index, empty);
    asc_shiftleft(bits, ones, lane, active);
    asc_select(zeroBits, bits, zeros, empty);
    asc_reduce_sum(sum, zeroBits, active);
    asc_duplicate_scalar(special, 0U, all);
    asc_duplicate_scalar_merge(special, escapeReady, asc_lt_scalar(probes, 2U, active));
    asc_reduce_max(hasEscape, special, active);
    asc_or(value, sum, hasEscape, all);
    asc_select(header, value, zeros, asc_update_mask_b32(firstWord));
    asc_storealign(record, header, asc_update_mask_b32(headerWords));
}

__simd_vf__ inline void RestoreZeros(__ubuf__ uint32_t* first, uint32_t mask)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t n = fragments;
    const auto active = asc_update_mask_b32(n);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t ones, zeros, index, bits, bitmap;
    asc_duplicate_scalar(ones, 1U, all);
    asc_duplicate_scalar(zeros, 0U, all);
    asc_duplicate_scalar(bitmap, mask, all);
    asc_shiftleft(bits, ones, lane, active);
    asc_and(bits, bits, bitmap, active);
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(7), all);
    asc_scatter(first, zeros, index, asc_ne_scalar(bits, 0U, active));
}

// The caller owns the lane and has made its payload visible to Vector.
__aicore__ inline void Put(const __gm__ UbxDispatch::CommArgs* args, uint32_t peer, uint64_t offset,
                           AscendC::LocalTensor<uint8_t> packet)
{
    using namespace AscendC;
    UbxTransport::Check(args, peer, offset, stride);
    if (!args->peerMems[peer]) {
        Trap();
        return;
    }
    auto record = packet[payloadBytes].ReinterpretCast<uint32_t>();
    Encode(reinterpret_cast<__ubuf__ uint32_t*>(packet[witness].GetPhyAddr()),
           reinterpret_cast<__ubuf__ uint32_t*>(record.GetPhyAddr()));
    // Payload is unconditional. Issue it while Scalar reads the escape bitmap.
    auto dst = UbxTransport::Tensor(args->peerMems[peer] + offset, true);
    UbxTransport::Sync<HardEvent::V_MTE3>(7U);
    DataCopy(dst, packet, payloadBytes);
    UbxTransport::Sync<HardEvent::V_S>(7U);
    const bool escaped = record.GetValue(0U) != 0U;
    if (escaped) DataCopy(dst[footer], packet[payloadBytes], 32U);
}

__aicore__ inline void PadTile(AscendC::LocalTensor<uint8_t> packet, uint32_t elements)
{
    if constexpr (EP16_HIDDEN % tileWidth != 0U) {
        if (elements < tileWidth) {
            AscendC::Duplicate(packet[elements * 2U].ReinterpretCast<float>(), 0.0f, (tileWidth - elements) / 2U);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void CopyAndPut(const __gm__ UbxDispatch::CommArgs* args, uint32_t peer, uint64_t offset,
                                  AscendC::LocalTensor<uint8_t> packet, AscendC::GlobalTensor<uint16_t> source,
                                  uint32_t lane, uint32_t elements)
{
    AscendC::DataCopy(packet.ReinterpretCast<uint16_t>(), source, elements);
    UbxTransport::Sync<AscendC::HardEvent::MTE2_V>(lane);
    PadTile(packet, elements);
    Put(args, peer, offset, packet);
}

__aicore__ inline void Load(AscendC::LocalTensor<uint16_t> input, AscendC::GlobalTensor<uint8_t> src,
                            AscendC::LocalTensor<float> snapshot, uint32_t row, AscendC::LocalTensor<float> zeros)
{
    using namespace AscendC;
    auto data = input.ReinterpretCast<uint8_t>();
    const auto bitmap = snapshot.ReinterpretCast<uint32_t>().GetValue((row * blocksPerSlot + footerBlock) * 8U);
    DataCopy(data, src, payloadBytes);
    // Read the complete row before resetting its probes. A racing reset would
    // overwrite real BF16 data. Only escaped zero words need a Vector repair.
    UbxTransport::Sync<HardEvent::MTE2_MTE3>(7U);
    DataCopyPad(src[witness], zeros.ReinterpretCast<uint8_t>(), {uint16_t(blocksPerSlot), 32U, 0U, 480U, 0U});
    if (bitmap & (escapeReady - 1U)) {
        UbxTransport::Sync<HardEvent::MTE2_V>(7U);
        RestoreZeros(reinterpret_cast<__ubuf__ uint32_t*>(data[witness].GetPhyAddr()), bitmap);
        PipeBarrier<PIPE_V>();
    }
}
}  // namespace UbxCombine::Ep16::PayloadProbe

namespace UbxCombine::Ep16::Reduction {

#if EP16_FP16
using Element = half;
using VectorElement = vector_half;
#else
using Element = bfloat16_t;
using VectorElement = vector_bfloat16_t;
#endif

__simd_callee__ inline void ToFloat(vector_float& out, VectorElement in, vector_bool mask)
{
#if EP16_FP16
    asc_half2float(out, in, mask, ASC_POSITION_EVEN);
#else
    asc_bfloat162float(out, in, mask, ASC_POSITION_EVEN);
#endif
}

// One VF per snapshot. A vector lane represents one TopK slot. In each lane,
// a zero witness, or an escaped witness with no recovery record, blocks the row.
__simd_vf__ inline void ReadyRows(__ubuf__ uint32_t* result, __ubuf__ uint32_t* snapshot, uint32_t rows)
{
    using namespace PayloadProbe;
    const auto live = asc_update_mask_b32(rows);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t offsets, ones, bits, sum;
    asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), uint32_t(blocksPerSlot * 8U), live);
    auto records = asc_gather(snapshot + footerBlock * 8U, offsets, live);
    const auto noRecord = asc_eq_scalar(records, 0U, live);
    vector_uint32_t blocked;
    asc_duplicate_scalar(blocked, 0U, live);
    for (uint16_t f = 0; f < fragments; ++f) {
        auto w = asc_gather(snapshot + uint32_t(f) * 8U, offsets, live);
        auto missing = asc_or(asc_eq_scalar(w, 0U, live), asc_and(asc_eq_scalar(w, 1U, live), noRecord, live), live);
        asc_duplicate_scalar_merge(blocked, 1U, missing);
    }
    const auto missingRow = asc_ne_scalar(blocked, 0U, live);
    asc_duplicate_scalar(ones, 1U, live);
    asc_shiftleft(bits, ones, lane, live);
    asc_duplicate_scalar_merge(bits, 0U, missingRow);
    asc_reduce_sum(sum, bits, live);
    uint32_t one = 1U;
    asc_storealign(result, sum, asc_update_mask_b32(one));
}

template <bool First = false>
__simd_vf__ inline void WeightedAdd(__ubuf__ float* dst, __ubuf__ Element* src, float weight)
{
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < PayloadProbe::tileWidth / 64U; ++i) {
        VectorElement packed;
        vector_float x, sum, product, result;
        asc_loadalign_unpack(packed, src + 64U * i);
        ToFloat(x, packed, mask);
        if constexpr (First)
            asc_duplicate_scalar(sum, 0.0f, mask);
        else
            asc_loadalign(sum, dst + 64U * i);
        asc_mul_scalar(product, x, weight, mask);
        asc_add(result, sum, product, mask);
        asc_storealign(dst + 64U * i, result, mask);
    }
}

// With a two-slot queue, both rows are resident. Preserve the original FP32
// addition order, including the subtotal calculated before these two rows.
template <bool First = false>
__simd_vf__ inline void AddTwo(__ubuf__ float* accum, __ubuf__ Element* a, __ubuf__ Element* b, float wa, float wb)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < PayloadProbe::tileWidth / 64; ++i) {
        const uint32_t offset = uint32_t(i) * 64U;
        VectorElement av, bv;
        vector_float sum, x, y, wx, wy, first, total;
        if constexpr (First)
            asc_duplicate_scalar(sum, 0.0f, all);
        else
            asc_loadalign(sum, accum + offset);
        asc_loadalign_unpack(av, a + offset);
        asc_loadalign_unpack(bv, b + offset);
        ToFloat(x, av, all);
        ToFloat(y, bv, all);
        asc_mul_scalar(wx, x, wa, all);
        asc_mul_scalar(wy, y, wb, all);
        asc_add(first, sum, wx, all);
        asc_add(total, first, wy, all);
        asc_storealign(accum + offset, total, all);
    }
}

template <uint32_t Depth>
class InputQueue {
    static_assert(Depth == 2U || Depth == 4U);
    uint32_t used_ = 0;

public:
    __aicore__ inline uint32_t Acquire()
    {
        const uint32_t lane = used_ & (Depth - 1U);
        if (used_ >= Depth) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
        ++used_;
        return lane;
    }
    __aicore__ inline void Loaded(uint32_t lane)
    {
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
    }
    __aicore__ inline void WaitLoaded(uint32_t lane)
    {
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
    }
    __aicore__ inline void Release(uint32_t lane)
    {
        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
    }
    __aicore__ inline void Drain()
    {
        for (uint32_t lane = 0; lane < Depth && lane < used_; ++lane)
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
        used_ = 0;
    }
};
using RowQueue = InputQueue<2U>;
}  // namespace UbxCombine::Ep16::Reduction
