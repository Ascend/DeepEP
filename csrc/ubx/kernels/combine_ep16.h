// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/combine_ep16_compact.h>
#ifdef EP16_STRIPED
#include <ubx/kernels/combine_ep16_striped.h>
#endif
#ifdef EP16_PACKED
#include <ubx/kernels/combine_ep16_packed.h>
#endif
#ifdef EP16_NETWORK
#include <ubx/kernels/combine_ep16_urma.h>
#endif

namespace UbxCombine::Pair8 {
// Only the general tiled path uses the minimum to balance uneven batches.
#ifdef EP16_STRIPED
constexpr bool needMinLength = false;
#else
constexpr bool needMinLength = kWaves > 1U;
#endif
__simd_vf__ inline void LengthBounds(__ubuf__ uint32_t* table, __ubuf__ uint32_t* out)
{
    uint32_t n = 16U, one = 1U;
    const auto active = asc_update_mask_b32(n);
    const auto first = asc_update_mask_b32(one);
    vector_uint32_t values, high;
    asc_loadalign(values, table);
    if constexpr (needMinLength) {
        vector_uint32_t low;
        asc_reduce_min(low, values, active);
        asc_storealign(out, low, first);
    }
    asc_reduce_max(high, values, active);
    asc_storealign(out + 8U, high, first);
}

// Dispatch initializes only valid records. A fixed-size replay must clear
// the local suffix without probing uninitialized records on either plane.
__aicore__ inline void ZeroTail(GM_ADDR output, uint32_t first, uint32_t end)
{
    const uint32_t start = first + GetBlockIdx();
    if (start >= end) return;
    LocalTensor<uint16_t> zerosUb(TPosition::VECCALC, 0U, rowHidden);
    GlobalTensor<uint16_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    Duplicate(zerosUb.ReinterpretCast<float>(), 0.0f, rowHidden / 2U);
    UbxTransport::Sync<HardEvent::V_MTE3>(7);
    for (uint32_t t = start; t < end; t += GetBlockNum()) DataCopy(out[t * rowHidden], zerosUb, rowHidden);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunDevice(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR counts, GM_ADDR ids,
                                 GM_ADDR weights, GM_ADDR output, uint32_t bs, uint32_t rowLimit, uint32_t pitch,
                                 GM_ADDR lengths)
{
    GlobalTensor<uint32_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(lengths));
    LocalTensor<uint32_t> params(TPosition::VECCALC, 0U, 64U);
    LocalTensor<uint32_t> bounds(TPosition::VECCALC, 256U, 16U);
    DataCopy(params, src, 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);

    const auto* args = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
    const uint32_t rank = args->rank, core = GetBlockIdx();
    const auto local = args->peerMems[rank];
    // These reads target disjoint UB lines. Only the selected transport
    // advances its generation. A replay can switch transport safely.
    Kernel::PrefetchBank(local, core);
#ifdef EP16_PACKED
    constexpr bool packed = true;
    Pair8Codec::PrefetchEpoch(local, core);
#else
    constexpr bool packed = false;
#endif
#ifdef EP16_NETWORK
    constexpr bool network = true;
    LocalTensor<uint64_t> epoch(TPosition::VECCALC, 352U, 4U);
    Pair8Urma::Kernel::PrefetchEpoch(epoch, local, rank, core);
#else
    constexpr bool network = false;
#endif
#if defined(EP16_STRIPED) && !defined(EP16_PACKED)
    const bool needsRows = core < Striped::senders;
#else
    const bool needsRows = network || core < senders;
#endif
    LocalTensor<int32_t> last(TPosition::VECCALC, 320U, 8U);
    if (needsRows) {
        GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
        DataCopyPad(last, prefix[EP16_EXPERTS - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
    LengthBounds(reinterpret_cast<__ubuf__ uint32_t*>(params.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ uint32_t*>(bounds.GetPhyAddr()));
    UbxTransport::Sync<HardEvent::MTE2_S>(7);
    const uint32_t own = params.GetValue(rank), peer = params.GetValue(rank ^ 8U);
    const uint32_t rows = needsRows ? uint32_t(last.GetValue(0U)) : 0U;
    UbxTransport::Sync<HardEvent::V_S>(7);
    const uint32_t high = bounds.GetValue(8U);
    if (high > pitch || own > bs || rows > rowLimit) {
        Trap();
        return;
    }

    const auto transport = Pair8Layout::SelectTransport(high, packed, network);
    switch (transport) {
#ifdef EP16_NETWORK
        case Pair8Layout::Transport::Network: {
            const uint64_t prev = epoch.GetValue(0U);
            UbxTransport::Sync<HardEvent::S_MTE2>(7);
            Pair8Urma::Kernel wave(prev, rows);
            wave.Run(comm, expert, destinations, ids, weights, output, own, peer, high);
            break;
        }
#endif
#ifdef EP16_PACKED
        case Pair8Layout::Transport::Packed: {
            UbxTransport::Sync<HardEvent::S_MTE2>(7);
            if (high > Pair8Codec::tailFirst) {
                Pair8Codec::CodecKernel<true> codec;
                codec.Run(comm, expert, destinations, ids, output, own, peer, high, rows, weights);
            } else {
                Pair8Codec::CodecKernel<false> codec;
                codec.Run(comm, expert, destinations, ids, output, own, peer, high, rows, weights);
            }
            break;
        }
#endif
        default: {
#ifdef EP16_STRIPED
            UbxTransport::Sync<HardEvent::S_MTE2>(7);
            if (high) Striped::Run(args, expert, destinations, ids, weights, output, own, peer, rows, high);
#else
            const uint32_t low = needMinLength ? bounds.GetValue(0U) : high;
            const auto schedule = Pair8Layout::MakeSchedule(own, peer, low, high);
            UbxTransport::Sync<HardEvent::S_MTE2>(7);
            Kernel compact(schedule, rows);
            compact.Run(comm, expert, destinations, ids, output, own, peer, weights);
#endif
        }
    }
    if (bs > own) ZeroTail(output, own, bs);
}
}  // namespace UbxCombine::Pair8
