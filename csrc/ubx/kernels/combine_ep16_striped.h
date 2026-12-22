// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/combine_ep16_compact.h>

namespace UbxCombine::Striped {
using namespace AscendC;

// Split a short batch along the hidden dimension. The local and final
// reducers on opposite ranks own identical (token, frame range) pairs.
constexpr uint32_t senders = 20, strips = 18, finalStart = senders + strips;
constexpr uint32_t frame = 512, rowBytes = strips * frame, payload = 16 * 480 + 2 * 256;
constexpr uint32_t subtotalSlot = 8, memberBase = 9, tokenBytes = (memberBase + 8) * rowBytes;
constexpr uint32_t routeSlot = Pair8Layout::stripTokens * tokenBytes;
constexpr uint32_t ubSize = 96 * 1024, descBase = 1536;
constexpr uint64_t mailbox = 92ULL << 20;
static_assert(finalStart + strips == 56 && Pair8Layout::stripTokens <= strips);
static_assert(payload == Pair8::rowHidden * 2 && !DEEPEP_PAIR8_FP16 && Pair8::routeK == 8);
static_assert(uint64_t(Pair8Layout::rowsPerStripe) * Pair8Layout::mailboxBytes <= mailbox);
static_assert(mailbox + routeSlot + strips * frame <= deep_ep::kPair8ShapeStripe);
static_assert(4096U + 10U * rowBytes <= ubSize);
static_assert(descBase + (Pair8Layout::stripTokens * 128U + senders - 1U) / senders * 12U <= 4096U);

__simd_callee__ inline vector_uint32_t EpochTags(uint32_t lo, uint32_t hi)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    const auto parity = asc_and(reinterpret_cast<vector_uint32_t&>(lane), asc_duplicate_scalar(1U), all);
    return asc_select(asc_duplicate_scalar(lo), asc_duplicate_scalar(hi), asc_eq_scalar(parity, 0U, all));
}

// The first 16 frames carry 480 B each. The final 512 B of the row are
// split across two frames so all witnesses are in the same place.
__simd_vf__ inline void StampFrames(__ubuf__ uint32_t* packet, uint32_t lo, uint32_t hi)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t words = 8U;
    const auto tail = asc_update_mask_b32(words);
    const auto tags = EpochTags(lo, hi);
    // Define every byte sent to another rank, including both short-frame gaps.
    for (uint16_t i = 0; i < 16; ++i) asc_storealign(packet + 128U * i + 120U, tags, tail);
    asc_storealign(packet + 128U * 16 + 64U, tags, all);
    asc_storealign(packet + 128U * 17 + 64U, tags, all);
}

template <uint32_t Stride>
__simd_vf__ inline void Match(__ubuf__ uint32_t* stamps, __ubuf__ uint32_t* result, uint32_t lo, uint32_t hi,
                              uint32_t count, uint16_t frames)
{
    uint32_t first = 1;
    const auto active = asc_update_mask_b32(count);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t offsets, bits, matches, ready;
    asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), Stride, active);
    auto low = asc_gather(stamps, offsets, active);
    auto high = asc_gather(stamps + 1, offsets, active);
    auto valid = asc_and(asc_eq_scalar(low, lo, active), asc_eq_scalar(high, hi, active), active);
    for (uint16_t j = 1; j < frames; ++j) {
        low = asc_gather(stamps + 128U * j, offsets, active);
        high = asc_gather(stamps + 128U * j + 1U, offsets, active);
        valid =
            asc_and(valid, asc_and(asc_eq_scalar(low, lo, active), asc_eq_scalar(high, hi, active), active), active);
    }
    asc_shiftleft(bits, asc_duplicate_scalar(1U), lane, active);
    asc_select(matches, bits, asc_duplicate_scalar(0U), valid);
    asc_reduce_sum(ready, matches, active);
    asc_storealign(result, ready, asc_update_mask_b32(first));
}

__simd_callee__ inline void Accumulate(vector_float& sum, __ubuf__ bfloat16_t* row, vector_float weight,
                                       vector_bool mask)
{
    vector_bfloat16_t data;
    vector_float x, product;
    asc_loadalign_unpack(data, row);
    Pair8Reduce::ToFloat(x, data, mask);
    asc_mul(product, x, weight, mask);
    asc_add(sum, sum, product, mask);
}

__simd_callee__ inline void RoundStore(__ubuf__ bfloat16_t* out, vector_float sum, vector_bool mask)
{
    vector_bfloat16_t packed;
    asc_float2bfloat16_rn_sat(packed, sum, mask, ASC_POSITION_EVEN);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(out), reinterpret_cast<vector_uint32_t&>(packed), mask);
}

__simd_callee__ inline void AddSubtotal(vector_float& sum, __ubuf__ bfloat16_t* row, vector_bool mask)
{
    vector_bfloat16_t data;
    vector_float x;
    asc_loadalign_unpack(data, row);
    Pair8Reduce::ToFloat(x, data, mask);
    asc_add(sum, sum, x, mask);
}

// Maintain K order separately for each half of the ranks.
template <bool Short>
__simd_callee__ inline void WeightedRows(vector_float& a, vector_float& b, vector_float& c, vector_float& d,
                                         __ubuf__ bfloat16_t* rows, __ubuf__ float* weights, uint32_t order,
                                         uint16_t count, vector_bool all, vector_bool end)
{
    for (uint16_t i = 0; i < count; ++i) {
        const uint32_t k = (order >> (3U * i)) & 7U;
        auto* row = rows + k * strips * 256;
        vector_float weight;
        asc_loadalign_brc_elem(weight, weights + k);
        Accumulate(a, row, weight, all);
        Accumulate(b, row + 64, weight, all);
        if constexpr (!Short) {
            Accumulate(c, row + 128, weight, all);
            Accumulate(d, row + 192, weight, end);
        }
    }
}

template <bool Short>
__simd_vf__ inline void Fold(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights, __ubuf__ bfloat16_t* out,
                             uint32_t order, uint16_t count, uint32_t subtotal, uint32_t relay, uint32_t lo,
                             uint32_t hi)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t tail = 48;
    const auto end = asc_update_mask_b32(tail);
    vector_float a, b, c, d;
    asc_duplicate_scalar(a, 0.0f, all);
    b = a;
    c = a;
    d = a;
    WeightedRows<Short>(a, b, c, d, rows, weights, order, count, all, end);
    if (subtotal) {
        auto* row = rows + subtotalSlot * strips * 256;
        AddSubtotal(a, row, all);
        AddSubtotal(b, row + 64, all);
        if constexpr (!Short) {
            AddSubtotal(c, row + 128, all);
            AddSubtotal(d, row + 192, end);
        }
    }
    if (relay) {
        uint32_t words = Short ? 64U : 8U;
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(out) + (Short ? 64U : 120U), EpochTags(lo, hi),
                       asc_update_mask_b32(words));
    }
    RoundStore(out, a, all);
    RoundStore(out + 64, b, all);
    if constexpr (!Short) {
        RoundStore(out + 128, c, all);
        RoundStore(out + 192, d, end);
    }
}

__aicore__ inline void Send(const __gm__ UbxDispatch::CommArgs* args, LocalTensor<uint8_t> ub, GM_ADDR expert,
                            GM_ADDR destinations, uint32_t n, uint64_t base, uint64_t epoch)
{
    const uint32_t core = GetBlockIdx(), rank = args->rank;
    const uint32_t first = core * n / senders, last = (core + 1) * n / senders;
    if (first == last) return;
    const uint32_t lo = uint32_t(epoch), hi = uint32_t(epoch >> 32);
    auto desc = ub[descBase].ReinterpretCast<uint32_t>();
    constexpr uint32_t depth = 4;
    DataCopyPad(ub[descBase], UbxTransport::Tensor(destinations + first * 12U), {1U, (last - first) * 12U, 0U, 0U, 0U},
                {false, 0U, 0U, 0});
    SetFlag<HardEvent::MTE2_S>(7);
    // Reorder only this sender's resident triples. A single row
    // keeps the original overlap of descriptor and payload DMA.
    const bool reorder = last - first > 1U;
    uint32_t members = 0U, direct = 0U;
    if (reorder) WaitFlag<HardEvent::MTE2_S>(7);
    for (uint32_t i = first; i < last; ++i) {
        uint32_t row = i - first;
        if (reorder) {
            // At most 32 rows per window, including skewed buckets.
            const uint32_t baseRow = row & ~31U;
            if (row == baseRow) {
                const uint32_t count = last - i < 32U ? last - i : 32U;
                for (uint32_t k = 0; k < count; ++k)
                    members |= (((desc.GetValue(3U * (baseRow + k)) ^ rank) >> 3U) & 1U) << k;
                direct = (0xffffffffU >> (32U - count)) ^ members;
            }
            const uint32_t mask = members ? members : direct;
            const uint32_t next = __builtin_ctz(mask);
            row = baseRow + next;
            members &= members - 1U;
            direct &= ~(1U << next);
        }
        auto src = UbxTransport::Tensor(expert + uint64_t(first + row) * payload);
        const uint32_t j = i - first;
        const uint32_t lane = j % depth;
        auto packet = ub[4096U + lane * rowBytes];
        if (j >= depth) WaitFlag<HardEvent::MTE3_MTE2>(lane);
        DataCopy(packet, src, {16U, 15U, 0U, 1U});
        DataCopy(packet[16U * frame], src[16U * 480U], {2U, 8U, 0U, 8U});
        SetFlag<HardEvent::MTE2_V>(0);
        // Payload DMA skips the stamps. Fill each used lane once.
        if (j < depth) StampFrames(reinterpret_cast<__ubuf__ uint32_t*>(packet.GetPhyAddr()), lo, hi);
        if (!reorder) WaitFlag<HardEvent::MTE2_S>(7);
        const uint32_t owner = desc.GetValue(3U * row), k = desc.GetValue(3U * row + 2U);
        const bool member = ((rank ^ owner) & 8U);
        const uint32_t dest = member ? owner ^ 8U : owner;
        const uint32_t slot = member ? memberBase + k : k;
        const uint32_t t = desc.GetValue(3U * row + 1U);
        const uint64_t offset = base + t * tokenBytes + slot * rowBytes;
        UbxTransport::Check(args, dest, offset, rowBytes);
        auto dst = UbxTransport::Tensor(args->peerMems[dest] + offset, true);
        WaitFlag<HardEvent::MTE2_V>(0);
        UbxTransport::Sync<HardEvent::V_MTE3>(0);
        DataCopy(dst, packet, rowBytes);
        // Signal only slots that will be reused.
        if (i + depth < last) SetFlag<HardEvent::MTE3_MTE2>(lane);
    }
}

__aicore__ inline void Reduce(const __gm__ UbxDispatch::CommArgs* args, LocalTensor<uint8_t> ub, GM_ADDR output,
                              uint32_t high, uint32_t worker, uint32_t token, bool relay, uint64_t base, uint64_t epoch)
{
    const uint32_t rank = args->rank;
    const uint32_t lo = uint32_t(epoch), hi = uint32_t(epoch >> 32);
    auto local = args->peerMems[rank];
    auto packet = ub[1024U];
    auto info = ub[128U].ReinterpretCast<uint32_t>();
    const uint32_t lane = worker / high;
    const uint32_t width = 1U + (strips - 1U - token) / high;
    const uint32_t strip = lane * strips / width;
    const uint16_t frames = (lane + 1U) * strips / width - strip;
    const uint32_t owner = relay ? rank ^ 8U : rank;
    if (relay) {
        auto tag = packet[96U].ReinterpretCast<uint64_t>();
        auto src = UbxTransport::Tensor(local + base + routeSlot + worker * frame, true);
        do {
            UbxTransport::Sync<HardEvent::S_MTE2>(7);
            DataCopy(packet, src, frame);
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
        } while (tag.GetValue(0U) != epoch);
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
    }
    asc_vf_call<Pair8::CompactRouteMasks>(dim3(32), reinterpret_cast<__ubuf__ const uint32_t*>(packet.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ uint32_t*>(info.GetPhyAddr()), 1U, owner);
    UbxTransport::Sync<HardEvent::V_S>(7);
    const uint32_t masks = info.GetValue(0U);
    const uint32_t remote = (masks >> 8) & 255U;
    const uint32_t direct = masks & 255U;
    const uint32_t keys = relay ? remote : direct;
    const bool subtotal = !relay && remote;
    const uint32_t used = keys | (subtotal ? 1U << subtotalSlot : 0U);
    const uint16_t span = subtotal ? 9U : 8U;
    const uint32_t offset = strip < 16 ? strip * 480U : 7680U + (strip - 16U) * 256U;
    const uint32_t start = relay ? memberBase * rowBytes : 0U;
    const uint64_t tokenBase = base + token * tokenBytes;
    auto src = UbxTransport::Tensor(local + tokenBase + start + strip * frame, true);
    auto rows = ub[4096];
    auto result = ub[4096U + 9U * strips * frame];
    auto ready = ub[512].ReinterpretCast<uint32_t>();
    // Overlap the first read with K ordering. One frame is already
    // a useful snapshot. For wider strips defer the full DMA until
    // each required expert has at least written its last frame.
    auto hint = ub[2048U];
    auto hinted = ub[768U].ReinterpretCast<uint32_t>();
    const uint32_t stamp = frames * frame - 32U;
    bool prefetched = frames == 1U;
    if (used) {
        if (prefetched)
            DataCopy(rows, src, {span, 16U, (strips - 1U) * 16U, (strips - 1U) * 16U});
        else if (keys)
            DataCopy(hint, src[stamp], {8U, 1U, rowBytes / 32U - 1U, 0U});
    }
    uint32_t order = 0xfac688U, count = 8U;  // K0..7
    if (keys != 255U) {
        order = count = 0U;
        for (uint32_t m = keys; m; m &= m - 1U) {
            order |= uint32_t(__builtin_ctz(m)) << (3U * count);
            ++count;
        }
    }
    bool subtotalOnly = false;
    if (used) {
        // A matching hint cannot authorize consumption. The snapshot
        // loop below still checks every participating frame and epoch.
        if (!prefetched && keys) {
            for (;;) {
                UbxTransport::Sync<HardEvent::MTE2_V>(0);
                Match<8>(reinterpret_cast<__ubuf__ uint32_t*>(hint.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint32_t*>(hinted.GetPhyAddr()), lo, hi, 8U, 1U);
                UbxTransport::Sync<HardEvent::V_S>(0);
                if ((hinted.GetValue(0U) & keys) == keys) break;
                UbxTransport::Sync<HardEvent::S_MTE2>(0);
                DataCopy(hint, src[stamp], {8U, 1U, rowBytes / 32U - 1U, 0U});
            }
        }
        for (;;) {
            // Keep verified DIRECT frames in UB when only the subtotal is missing.
            if (subtotalOnly) {
                DataCopy(rows[subtotalSlot * strips * frame], src[subtotalSlot * rowBytes], frames * frame);
            } else if (prefetched) {
                prefetched = false;
            } else {
                DataCopy(rows, src,
                         {span, uint16_t(16U * frames), uint16_t(16U * (strips - frames)),
                          uint16_t(16U * (strips - frames))});
            }
            UbxTransport::Sync<HardEvent::MTE2_V>(0);
            Match<128 * strips>(reinterpret_cast<__ubuf__ uint32_t*>(rows[480].GetPhyAddr()),
                                reinterpret_cast<__ubuf__ uint32_t*>(ready.GetPhyAddr()), lo, hi, span, frames);
            UbxTransport::Sync<HardEvent::V_S>(0);
            const uint32_t seen = ready.GetValue(0) & used;
            if (seen == used) break;
            subtotalOnly = (used ^ seen) == (1U << subtotalSlot);
            UbxTransport::Sync<HardEvent::S_MTE2>(0);
        }
    }
    if (!relay || keys) {
        auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(rows.GetPhyAddr());
        auto* weights = reinterpret_cast<__ubuf__ float*>(packet[64U].GetPhyAddr());
        auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr());
        for (uint16_t f = 0; f < frames; ++f) {
            if (strip + f < 16)
                Fold<false>(data + f * 256U, weights, out + f * 256U, order, count, subtotal, relay, lo, hi);
            else
                Fold<true>(data + f * 256U, weights, out + f * 256U, order, count, subtotal, relay, lo, hi);
        }
        UbxTransport::Sync<HardEvent::V_MTE3>(0);
        if (relay) {
            auto* dst = args->peerMems[owner] + tokenBase + subtotalSlot * rowBytes + strip * frame;
            DataCopy(UbxTransport::Tensor(dst, true), result, frames * frame);
        } else {
            auto dst = UbxTransport::Tensor(output + token * payload + offset);
            const uint16_t full = strip + frames <= 16U ? frames : strip < 16U ? 16U - strip : 0U;
            if (full) DataCopy(dst, result, {full, 15U, 1U, 0U});
            if (full < frames) DataCopy(dst[480U * full], result[frame * full], {uint16_t(frames - full), 8U, 8U, 0U});
        }
    }
}

__aicore__ inline void Run(const __gm__ UbxDispatch::CommArgs* args, GM_ADDR expert, GM_ADDR destinations, GM_ADDR ids,
                           GM_ADDR weights, GM_ADDR output, uint32_t own, uint32_t peer, uint32_t rows, uint32_t high)
{
    const uint32_t core = GetBlockIdx(), rank = args->rank;
    const bool relay = core >= senders && core < finalStart;
    const uint32_t worker = core < senders ? 0U : core - (relay ? senders : finalStart);
    const uint32_t token = worker % high;
    const bool publish = core >= finalStart && token < own;
    LocalTensor<uint8_t> ub(TPosition::VECCALC, 0U, ubSize);
    auto packet = ub[1024U];
    if (publish) {
        DataCopy(packet, UbxTransport::Tensor(ids + token * 64U), 64U);
        DataCopy(packet[64U], UbxTransport::Tensor(weights + token * 32U), 32U);
    }

    // The tiled and striped transports have independent generations. Advance
    // even idle workers so the paired readers agree after a ragged replay.
    auto state = Pair8::Kernel::BankState().ReinterpretCast<uint64_t>();
    const uint64_t epoch = state.GetValue(1U) + 1ULL;
    const uint64_t base = Pair8Layout::BankOffset(epoch & 1U) + mailbox;
    state.SetValue(1U, epoch);
    UbxTransport::Sync<HardEvent::S_MTE3>(7);
    auto counter = UbxTransport::Tensor(args->peerMems[rank] + Pair8Layout::CounterOffset(core), true);
    DataCopy(counter, state.ReinterpretCast<uint8_t>(), 32U);

    if (publish) {
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        Duplicate(packet[96U].ReinterpretCast<uint32_t>(), 0U, (frame - 96U) / 4U);
        UbxTransport::Sync<HardEvent::V_S>(7);
        packet[96U].ReinterpretCast<uint64_t>().SetValue(0U, epoch);
        UbxTransport::Sync<HardEvent::S_MTE3>(7);
        auto* dst = args->peerMems[rank ^ 8U] + base + routeSlot + worker * frame;
        DataCopy(UbxTransport::Tensor(dst, true), packet, frame);
    }
    if (core < senders)
        Send(args, ub, expert, destinations, rows, base, epoch);
    else if (token < (relay ? peer : own))
        Reduce(args, ub, output, high, worker, token, relay, base, epoch);
    PipeBarrier<PIPE_ALL>();
}

}  // namespace UbxCombine::Striped
