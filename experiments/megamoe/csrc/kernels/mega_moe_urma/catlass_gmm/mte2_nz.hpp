// Copyright (c) 2026
#pragma once

namespace UrmaMegaMoeImpl::GmmKernel {

// DAV-3510: ND2NZ and DN2NZ share one MTE2_NZ_PARA on the issuing AIC.
// Keep its shadow local to one output tile. No assumption about register
// contents survives an opaque copy, a tile boundary or a kernel launch.
struct Mte2NzState {
    uint64_t last = 0;  // Every valid transfer has at least one matrix.

    __aicore__ inline void Invalidate()
    {
        last = 0;
    }

    __aicore__ inline void Configure(uint16_t count, uint16_t nStride, uint16_t c0Stride, uint16_t matrixBlocks)
    {
        const uint64_t key =
            uint64_t(count) | (uint64_t(nStride) << 16) | (uint64_t(c0Stride) << 32) | (uint64_t(matrixBlocks) << 48);
        if (last != key) {
            set_mte2_nz_para(key);
            last = key;
        }
    }

    // N, D, source strides (bytes) and addresses are operands of each DMA.
    // A uses the default cache mode and a full 32-byte C0. The caller sets
    // the common destination layout once, outside the source segment loop.
    template <class Dst, class Src>
    __aicore__ static inline void CopyA(const Dst& dst, const Src& src, uint32_t pitch, uint32_t rows, uint32_t k)
    {
        copy_gm_to_cbuf_multi_nd2nz(reinterpret_cast<__cbuf__ int8_t*>(dst.GetPhyAddr()),
                                    reinterpret_cast<__gm__ int8_t*>(const_cast<__gm__ uint8_t*>(src.GetPhyAddr())), 0,
                                    uint64_t(pitch), 0, rows, k, 0ULL, false);
    }

    template <bool Nd, class Dst, class Src, class Params>
    __aicore__ inline void CopyScale(const Dst& dst, const Src& src, const Params& p)
    {
        // Source and matrix strides in the scale descriptors count half elements.
        // The SPR holds destination strides in 32-byte blocks.
        auto out = reinterpret_cast<__cbuf__ half*>(dst.GetPhyAddr());
        auto in = const_cast<__gm__ half*>(src.GetPhyAddr());
        const uint64_t pitch = uint64_t(p.srcDValue) * sizeof(half);
        const uint16_t blocks = p.dstNzMatrixStride * sizeof(half) / 32U;
        if constexpr (Nd) {
            Configure(p.ndNum, p.dstNzNStride, p.dstNzC0Stride, blocks);
            copy_gm_to_cbuf_multi_nd2nz(out, in, 0, pitch, 0, p.nValue, p.dValue,
                                        uint64_t(p.srcNdMatrixStride) * sizeof(half), false);
        } else {
            Configure(p.dnNum, p.dstNzNStride, p.dstNzC0Stride, blocks);
            copy_gm_to_cbuf_multi_dn2nz(out, in, 0, pitch, 0, p.nValue, p.dValue,
                                        uint64_t(p.srcDnMatrixStride) * sizeof(half), false);
        }
    }
};
}  // namespace UrmaMegaMoeImpl::GmmKernel
