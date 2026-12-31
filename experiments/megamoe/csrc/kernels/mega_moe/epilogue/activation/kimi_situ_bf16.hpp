// Copyright (c) 2026, Lu Lu

// BF16 Kimi K3 routed experts. The activation and its derivatives are
// FP32 until the caller stores a GEMM operand.
#pragma once
#include "epilogue/activation/swiglu_math.hpp"

namespace MegaMoeImpl::Activation {
using KimiReg = AscendC::Reg::RegTensor<float>;
using KimiMask = AscendC::Reg::MaskReg;

#define MEGA_MOE_SITUGLU_COMPUTE_TANH_TWOPATH(result, zReg, msk, oneReg, absReg, sqrReg, polyReg, tmpReg, expReg, \
                                              c1Reg, c2Reg, cmpMask)                                              \
    do {                                                                                                          \
        AscendC::Reg::Mul(sqrReg, zReg, zReg, msk);                                                               \
        AscendC::Reg::Muls(polyReg, sqrReg, 0.0157396831f, msk);                                                  \
        AscendC::Reg::Adds(polyReg, polyReg, -0.0523039624f, msk);                                                \
        AscendC::Reg::FusedMulDstAdd(polyReg, sqrReg, c2Reg, msk);                                                \
        AscendC::Reg::FusedMulDstAdd(polyReg, sqrReg, c1Reg, msk);                                                \
        AscendC::Reg::Mul(polyReg, polyReg, sqrReg, msk);                                                         \
        AscendC::Reg::FusedMulDstAdd(polyReg, zReg, zReg, msk);                                                   \
        AscendC::Reg::Muls(expReg, zReg, -2.0f, msk);                                                             \
        AscendC::Reg::Exp(expReg, expReg, msk);                                                                   \
        AscendC::Reg::Adds(expReg, expReg, 1.0f, msk);                                                            \
        AscendC::Reg::Div(tmpReg, oneReg, expReg, msk);                                                           \
        AscendC::Reg::Muls(tmpReg, tmpReg, 2.0f, msk);                                                            \
        AscendC::Reg::Adds(tmpReg, tmpReg, -1.0f, msk);                                                           \
        AscendC::Reg::Abs(absReg, zReg, msk);                                                                     \
        AscendC::Reg::CompareScalar<float, AscendC::CMPMODE::GE>(cmpMask, absReg, 0.60000002384185791016f, msk);  \
        AscendC::Reg::Select(result, tmpReg, polyReg, cmpMask);                                                   \
    } while (0)

__simd_callee__ inline void KimiTanh(KimiReg& out, KimiReg& z, KimiReg& one, KimiMask& m)
{
    KimiReg c1, c2, a, sq, poly, tmp, ex;
    KimiMask choose;
    AscendC::Reg::Duplicate(c1, -0.333327681f);
    AscendC::Reg::Duplicate(c2, 0.133152977f);
    MEGA_MOE_SITUGLU_COMPUTE_TANH_TWOPATH(out, z, m, one, a, sq, poly, tmp, ex, c1, c2, choose);
}

#undef MEGA_MOE_SITUGLU_COMPUTE_TANH_TWOPATH

template <bool Backward>
__simd_callee__ inline void KimiSiTU(KimiReg& gate, KimiReg& up, KimiReg& h, KimiReg& upstream,
                                     KimiReg& dg, KimiReg& du, KimiMask& m)
{
    using namespace AscendC::Reg;
    KimiReg one, tg, tu, tmp, sigmoid, gateValue, upValue;
    Duplicate(one, 1.0f);
    Muls(tmp, gate, 0.25f, m);
    KimiTanh(tg, tmp, one, m);
    Muls(tmp, up, 0.04f, m);
    KimiTanh(tu, tmp, one, m);
    Muls(tmp, gate, -1.0f, m);
    Exp(tmp, tmp, m);
    Adds(tmp, tmp, 1.0f, m);
    Div<float, &kAccurateSwiGluDiv>(sigmoid, one, tmp, m);
    Muls(gateValue, tg, 4.0f, m);
    Mul(gateValue, gateValue, sigmoid, m);
    Muls(upValue, tu, 25.0f, m);
    Mul(h, gateValue, upValue, m);
    if constexpr (Backward) {
        // d(4*tanh(g/4)*sigmoid(g))/dg and d(25*tanh(u/25))/du.
        Mul(tmp, tg, tg, m);
        Sub(tmp, one, tmp, m);
        Mul(dg, tmp, sigmoid, m);
        Sub(tmp, one, sigmoid, m);
        Mul(tmp, tmp, gateValue, m);
        Add(dg, dg, tmp, m);
        Mul(dg, dg, upValue, m);
        Mul(dg, dg, upstream, m);
        Mul(tmp, tu, tu, m);
        Sub(tmp, one, tmp, m);
        Mul(du, tmp, gateValue, m);
        Mul(du, du, upstream, m);
    }
}

__simd_callee__ inline void KimiSiTUForward(KimiReg& h, KimiReg& gate, KimiReg& up, KimiMask& m)
{
    KimiReg unused;
    KimiSiTU<false>(gate, up, h, unused, unused, unused, m);
}
}  // namespace MegaMoeImpl::Activation
