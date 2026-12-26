// Copyright (c) 2026, Lu Lu
#pragma once

#include "common/mega_moe_shared_bf16_args.hpp"
#include "epilogue/block_saved_gate_up_mxfp8.hpp"
#include "epilogue/block_epilogue_swiglu_w8a8_backward.hpp"

namespace MegaMoeSharedBF16 {
using namespace AscendC;

// All offsets within this state are bytes. F is a multiple of 64, so a flattened
// tile crossing a row boundary never splits a 32-element MX group or a mask byte.
struct SavedGateUp {
    uint64_t gate, up, gateScale, upScale, gateHigh, upLow, upHigh;

    __aicore__ inline explicit SavedGateUp(const MegaMoeImpl::SharedBF16Args& s)
    {
        const uint64_t n = uint64_t(s.m) * s.f;
        gate = s.savedGateUp;
        up = gate + n;
        gateScale = up + n;
        upScale = gateScale + n / 32;
        gateHigh = upScale + n / 32;
        upLow = gateHigh + n / 8;
        upHigh = upLow + n / 8;
    }

    __aicore__ inline void Save(LocalTensor<bfloat16_t> g, LocalTensor<bfloat16_t> u, uint64_t pos,
                                uint32_t count, float limit) const
    {
        // The largest forward tile has 4096 elements in each of three BF16 buffers.
        // Keep the encoder below the routed prefix/weight metadata and the MX activation scratch.
        // Pack compact scales with a full unaligned vector load even on the
        // final row. Keep that read inside compactScale, away from output scales.
        using Encoder = MegaMoeBF16Impl::SavedGateUpMxFp8<32, 256, 32, 32 * 1024, EVENT_ID0>;
        static_assert(4096 / 32 + 256 + 32 <= Encoder::Layout::kGroups * 2);
        static_assert(Encoder::Layout::totalBytesWithClipMasks <= 128 * 1024);
        Encoder encoder;
        const bool clip = limit > 0;
        for (uint32_t offset = 0; offset < count;) {
            const uint32_t left = count - offset;
            const uint16_t rows = left < 256 ? 1 : left / 256;
            const uint16_t cols = left < 256 ? left : 256;
            encoder.Save(g[offset], u[offset], reinterpret_cast<GM_ADDR>(gate), reinterpret_cast<GM_ADDR>(up),
                         reinterpret_cast<GM_ADDR>(gateScale), reinterpret_cast<GM_ADDR>(upScale),
                         clip ? reinterpret_cast<GM_ADDR>(gateHigh) : nullptr,
                         clip ? reinterpret_cast<GM_ADDR>(upLow) : nullptr,
                         clip ? reinterpret_cast<GM_ADDR>(upHigh) : nullptr, limit, rows, cols, cols, pos + offset);
            // Retire all stores, including a short final run, before reusing scratch.
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_V, EVENT_ID0>();
            offset += uint32_t(rows) * cols;
        }
    }
};

// Each load slot lives independently of the BF16 operands and dZ quantization.
// The caller's MTE2_V and V_MTE2 events also protect these packed bytes.
template <uint32_t Block, uint32_t Base, uint32_t Slots = 1>
struct SavedGateUpTile {
    static_assert(Block % 1024 == 0);
    static constexpr uint32_t kScale = Block / 32, kMask = Block / 8;
    // Leave one vector for the final short scale load.
    static constexpr uint32_t kBytes = 2 * Block + 2 * kScale + 3 * kMask + 256;
    static_assert(Base + Slots * kBytes <= 248 * 1024);
    uint32_t base;
    __aicore__ inline explicit SavedGateUpTile(uint32_t slot = 0) : base(Base + slot * kBytes) {}

    __aicore__ inline LocalTensor<int8_t> Bytes(uint32_t offset) const
    {
        return LocalTensor<int8_t>{TPosition::VECIN, base + offset, kBytes - offset};
    }

    __aicore__ inline void Read(uint32_t dst, uint64_t src, uint32_t bytes) const
    {
        GlobalTensor<int8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src));
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        DataCopyPad(Bytes(dst), gm, copy, DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
    }

    __aicore__ inline void Load(const MegaMoeImpl::SharedBF16Args& s, uint64_t pos, uint32_t count) const
    {
        const SavedGateUp src(s);
        Read(0, src.gate + pos, count);
        Read(Block, src.up + pos, count);
        Read(2 * Block, src.gateScale + pos / 32, count / 32);
        Read(2 * Block + kScale, src.upScale + pos / 32, count / 32);
        if (s.limit > 0) {
            Read(kMasks, src.gateHigh + pos / 8, count / 8);
            Read(kMasks + kMask, src.upLow + pos / 8, count / 8);
            Read(kMasks + 2 * kMask, src.upHigh + pos / 8, count / 8);
        }
    }

    __aicore__ inline void Decode(LocalTensor<bfloat16_t> g, LocalTensor<bfloat16_t> u, uint32_t count,
                                  bool clip) const
    {
        // The routed decoder expects scales with a 32-byte UB pitch. Flatten
        // 1024 elements into each full row, then decode one optional short row.
        const uint16_t rows = count / 1024;
        const uint32_t tail = count % 1024;
        if (rows) DecodeRows(g, u, 0, rows, 1024);
        if (tail) DecodeRows(g, u, count - tail, 1, tail);
        PipeBarrier<PIPE_V>();
        if (clip) {
            // Signed infinities recover the exact FP32 bound even if the MXFP8
            // approximation of a clipped value landed back inside the interval.
            ApplyMasks(g, u, count, 0x7f80U, 0xff80U);
        }
    }

    __aicore__ inline void MaskGradients(LocalTensor<bfloat16_t> dg, LocalTensor<bfloat16_t> du, uint32_t count) const
    {
        PipeBarrier<PIPE_V>();
        ApplyMasks(dg, du, count, 0, 0);
    }

private:
    static constexpr uint32_t kMasks = 2 * Block + 2 * kScale;
    __aicore__ inline void DecodeRows(LocalTensor<bfloat16_t> g, LocalTensor<bfloat16_t> u, uint32_t offset,
                                      uint16_t rows, uint32_t columns) const
    {
        using MegaMoeTrainW8A8Vec::DecodeMxFp8Rows;
        DecodeMxFp8Rows(Bytes(offset), Bytes(2 * Block + offset / 32), g[offset], rows, columns);
        DecodeMxFp8Rows(Bytes(Block + offset), Bytes(2 * Block + kScale + offset / 32), u[offset], rows, columns);
    }

    __aicore__ inline void ApplyMasks(LocalTensor<bfloat16_t> g, LocalTensor<bfloat16_t> u, uint32_t count,
                                      uint16_t high, uint16_t low) const
    {
        Replace(g, Bytes(kMasks), count, high);
        Replace(u, Bytes(kMasks + kMask), count, low);
        PipeBarrier<PIPE_V>();
        Replace(u, Bytes(kMasks + 2 * kMask), count, high);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ static inline void Replace(LocalTensor<bfloat16_t> dst, LocalTensor<int8_t> bits, uint32_t count,
                                          uint16_t replacement)
    {
        auto* out = reinterpret_cast<__ubuf__ uint16_t*>(dst.GetPhyAddr());
        auto* packed = reinterpret_cast<__ubuf__ uint8_t*>(bits.GetPhyAddr());
        const uint16_t repeats = (count + 127U) / 128U;
        __VEC_SCOPE__
        {
            auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<uint16_t> value;
            Reg::Duplicate(value, replacement, all);
            uint32_t remaining = count;
            for (uint16_t i = 0; i < repeats; ++i) {
                Reg::MaskReg clipped;
                Reg::DataCopy<uint8_t, Reg::MaskDist::DIST_US>(clipped, packed + i * 16U);
                auto valid = Reg::UpdateMask<uint16_t>(remaining);
                Reg::And(clipped, clipped, valid, all);
                Reg::DataCopy(out + i * 128U, value, clipped);
            }
        }
    }
};
}  // namespace MegaMoeSharedBF16
