// Copyright (c) 2026, Lu Lu
#pragma once

#include "../common/mega_moe_aiv0_tail.hpp"
#include "../common/mega_moe_ep4_sort.hpp"
#include "../common/mega_moe_utils.hpp"

namespace MegaMoeImpl {

// Fixed EP4 S0 (128 experts/rank) ascending bitonic comparator.
// Low 7 bits of each key hold the physical expert ID (0..127), making all keys unique
// and breaking equal-count ties by ascending physical ID.
struct Ep4AscendCompare {
    using Vec = AscendC::Reg::RegTensor<int32_t>;
    Vec lane;
    Reg::MaskReg all;

    __simd_callee__ inline void Within(Vec& a, Vec& b, uint32_t flip)
    {
        Vec partner, mask, tmp, other, larger, smaller;
        // lane XOR flip = lane + flip - 2 * (lane AND flip).
        Reg::Duplicate(mask, static_cast<int32_t>(flip), all);
        Reg::And(tmp, lane, mask, all);
        Reg::Add(tmp, tmp, tmp, all);
        Reg::Add(partner, lane, mask, all);
        Reg::Sub(partner, partner, tmp, all);
        Reg::MaskReg lower;
        Reg::Compare<int32_t, CMPMODE::LT>(lower, lane, partner, all);
        auto& index = reinterpret_cast<Reg::RegTensor<uint32_t>&>(partner);
        Reg::Gather(other, a, index);
        Reg::Max(larger, a, other, all);
        Reg::Min(smaller, a, other, all);
        Reg::Select(a, smaller, larger, lower);
        Reg::Gather(other, b, index);
        Reg::Max(larger, b, other, all);
        Reg::Min(smaller, b, other, all);
        Reg::Select(b, smaller, larger, lower);
    }

    __simd_callee__ inline void Across(Vec& a, Vec& b)
    {
        Vec reflected, other;
        Reg::Duplicate(reflected, 63, all);
        Reg::Sub(reflected, reflected, lane, all);
        Reg::Gather(other, b, reinterpret_cast<Reg::RegTensor<uint32_t>&>(reflected));
        // Write b first while a still holds its original values.
        Reg::Max(b, a, other, all);
        Reg::Min(a, a, other, all);
    }
};

// Permute raw 4-rank counts in prefix[0..511] according to execToPhys in tmp[256..383]
// (staging through tmp[384..895]) and compute inclusive prefix sum in place.
__simd_callee__ inline void PermuteAndPrefixEp4CountsInline(__ubuf__ int32_t* prefix, __ubuf__ int32_t* tmp)
{
    using Vec = Reg::RegTensor<int32_t>;
    auto all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Vec lane, mask, src, index, expert, value;
    Reg::Arange(lane, 0);
    Reg::Duplicate(mask, 3, all);
    Reg::And(src, lane, mask, all);
    for (uint32_t off = 0U; off < 512U; off += 64U) {
        Reg::Adds(index, lane, static_cast<int32_t>(off), all);
        Reg::ShiftRights(index, index, static_cast<int16_t>(2), all);
        Reg::Gather(expert, tmp + 256, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index), all);
        Reg::Muls(index, expert, 4, all);
        Reg::Add(index, index, src, all);
        Reg::Gather(value, prefix, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index), all);
        Reg::StoreAlign(tmp + 384 + off, value, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t off = 0U; off < 512U; off += 64U) {
        Reg::LoadAlign(value, tmp + 384 + off);
        Reg::StoreAlign(prefix + off, value, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    InclusivePrefixSumInt32(prefix, 512U);
    // Vector-pack 128 int32 expert IDs (0..127) in tmp[256..383] into 32 packed words in tmp[384..415]
    // (lanes 32..63 wrap safely into tmp[416..447] inside tmp[0..895]), eliminating V_S/scalar pack/S_MTE3.
    Vec packLane, packMask, baseIdx, b0, b1, b2, b3, packed;
    Reg::Duplicate(packMask, 31, all);
    Reg::And(packLane, lane, packMask, all);
    Reg::Muls(baseIdx, packLane, 4, all);
    Reg::Duplicate(packMask, 127, all);
    Reg::Gather(b0, tmp + 256, reinterpret_cast<Reg::RegTensor<uint32_t>&>(baseIdx), all);
    Reg::And(b0, b0, packMask, all);
    Reg::Adds(baseIdx, baseIdx, 1, all);
    Reg::Gather(b1, tmp + 256, reinterpret_cast<Reg::RegTensor<uint32_t>&>(baseIdx), all);
    Reg::And(b1, b1, packMask, all);
    Reg::Adds(baseIdx, baseIdx, 1, all);
    Reg::Gather(b2, tmp + 256, reinterpret_cast<Reg::RegTensor<uint32_t>&>(baseIdx), all);
    Reg::And(b2, b2, packMask, all);
    Reg::Adds(baseIdx, baseIdx, 1, all);
    Reg::Gather(b3, tmp + 256, reinterpret_cast<Reg::RegTensor<uint32_t>&>(baseIdx), all);
    Reg::And(b3, b3, packMask, all);
    Reg::Muls(b1, b1, 256, all);
    Reg::Muls(b2, b2, 65536, all);
    Reg::Muls(b3, b3, 16777216, all);
    Reg::Add(packed, b0, b1, all);
    Reg::Add(packed, packed, b2, all);
    Reg::Add(packed, packed, b3, all);
    Reg::StoreAlign(tmp + 384, packed, all);
}

// Physical totals -> tmp[0..127], exec totals -> tmp[128..255], execToPhys -> tmp[256..383].
// Supported compile-time OrderMode specializations (both share the 28-stage bitonic sort):
//   EP4_EXPERT_ORDER_CMHC (1): Cold20 -> Med44 -> Hot24 -> Cold40
//   EP4_EXPERT_ORDER_CHMC (2): Cold20 -> Hot24 -> Med44 -> Cold40
template <uint8_t OrderMode>
__simd_vf__ inline void SortEp4CountTableAscVF(__ubuf__ int32_t* prefix, __ubuf__ int32_t* tmp)
{
    static_assert(GetVecLen() == 64 * sizeof(int32_t));
    using Vec = Reg::RegTensor<int32_t>;
    auto all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Vec lane, index, value, total, first, second, mask, expert;
    Reg::Arange(lane, 0);
    for (uint32_t base = 0U; base < 128U; base += 64U) {
        Reg::Adds(index, lane, static_cast<int32_t>(base), all);
        Reg::Muls(index, index, 4, all);
        Reg::Duplicate(total, 0, all);
        for (uint32_t source = 0U; source < 4U; ++source) {
            Reg::Gather(value, prefix, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index), all);
            Reg::Adds(index, index, 1, all);
            Reg::Add(total, total, value, all);
        }
        Reg::StoreAlign(tmp + base, total, all);
        // Ascending key: (total << 7) | phys. Ties preserve ascending physical ID.
        Reg::Muls(value, total, 128, all);
        Reg::Adds(value, value, static_cast<int32_t>(base), all);
        Reg::Add(value, value, lane, all);
        Reg::StoreAlign(tmp + 128 + base, value, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign(first, tmp + 128);
    Reg::LoadAlign(second, tmp + 192);
    Ep4AscendCompare cmp{lane, all};
    SortEp4Keys(first, second, cmp);
    Reg::StoreAlign(tmp + 128, first, all);
    Reg::StoreAlign(tmp + 192, second, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::Duplicate(mask, 127, all);
    {
        Vec thresh, altIdx, remapped0, remapped1;
        Reg::MaskReg cond;
        if constexpr (OrderMode == EP4_EXPERT_ORDER_CMHC) {
            // exec 0..19 <- asc 0..19, exec 20..87 <- asc 60..127, exec 88..127 <- asc 20..59.
            // First half: (lane < 20) ? lane : (lane + 40).
            Reg::Duplicate(thresh, 20, all);
            Reg::Compare<int32_t, CMPMODE::LT>(cond, lane, thresh, all);
            Reg::Adds(altIdx, lane, 40, all);
            Reg::Select(index, lane, altIdx, cond);
            Reg::Gather(remapped0, tmp + 128, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index), all);

            // Second half: (lane < 24) ? (lane + 104) : (lane - 4).
            Reg::Duplicate(thresh, 24, all);
            Reg::Compare<int32_t, CMPMODE::LT>(cond, lane, thresh, all);
            Reg::Adds(index, lane, 104, all);
            Reg::Duplicate(altIdx, 4, all);
            Reg::Sub(altIdx, lane, altIdx, all);
            Reg::Select(index, index, altIdx, cond);
            Reg::Gather(remapped1, tmp + 128, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index), all);
        } else {
            static_assert(OrderMode == EP4_EXPERT_ORDER_CHMC);
            // exec 0..19 <- asc 0..19, exec 20..43 <- asc 104..127, exec 44..87 <- asc 60..103, exec 88..127 <-
            // asc 20..59. First half: (lane < 20) ? lane : ((lane < 44) ? (lane + 84) : (lane + 16)).
            Reg::Duplicate(thresh, 44, all);
            Reg::Compare<int32_t, CMPMODE::LT>(cond, lane, thresh, all);
            Reg::Adds(index, lane, 84, all);
            Reg::Adds(altIdx, lane, 16, all);
            Reg::Select(altIdx, index, altIdx, cond);
            Reg::Duplicate(thresh, 20, all);
            Reg::Compare<int32_t, CMPMODE::LT>(cond, lane, thresh, all);
            Reg::Select(index, lane, altIdx, cond);
            Reg::Gather(remapped0, tmp + 128, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index), all);

            // Second half: (lane < 24) ? (lane + 80) : (lane - 4).
            Reg::Duplicate(thresh, 24, all);
            Reg::Compare<int32_t, CMPMODE::LT>(cond, lane, thresh, all);
            Reg::Adds(index, lane, 80, all);
            Reg::Duplicate(altIdx, 4, all);
            Reg::Sub(altIdx, lane, altIdx, all);
            Reg::Select(index, index, altIdx, cond);
            Reg::Gather(remapped1, tmp + 128, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index), all);
        }
        // Adaptive uniform-routing guard (branchless SIMD, ~0.05 us):
        // Fall back to natural identity order 0..127 when p90 < 2*p10 && max < 2*p50 (or max == 0).
        // Uses tmp[128..255] = sorted ascending keys (count << 7 | phys) before tmp[128..255] is overwritten.
        Vec qIdx, p10, p50, p90, maxCnt, zero, one, f1, f2, f0;
        Reg::MaskReg m1, m2, m0, uniformMask;
        Reg::Duplicate(zero, 0, all);
        Reg::Duplicate(one, 1, all);
        Reg::Duplicate(qIdx, 12, all);
        Reg::Gather(p10, tmp + 128, reinterpret_cast<Reg::RegTensor<uint32_t>&>(qIdx), all);
        Reg::ShiftRights(p10, p10, static_cast<int16_t>(7), all);
        Reg::Duplicate(qIdx, 64, all);
        Reg::Gather(p50, tmp + 128, reinterpret_cast<Reg::RegTensor<uint32_t>&>(qIdx), all);
        Reg::ShiftRights(p50, p50, static_cast<int16_t>(7), all);
        Reg::Duplicate(qIdx, 115, all);
        Reg::Gather(p90, tmp + 128, reinterpret_cast<Reg::RegTensor<uint32_t>&>(qIdx), all);
        Reg::ShiftRights(p90, p90, static_cast<int16_t>(7), all);
        Reg::Duplicate(qIdx, 127, all);
        Reg::Gather(maxCnt, tmp + 128, reinterpret_cast<Reg::RegTensor<uint32_t>&>(qIdx), all);
        Reg::ShiftRights(maxCnt, maxCnt, static_cast<int16_t>(7), all);
        Reg::Add(p10, p10, p10, all);
        Reg::Compare<int32_t, CMPMODE::LT>(m1, p90, p10, all);
        Reg::Select(f1, one, zero, m1);
        Reg::Add(p50, p50, p50, all);
        Reg::Compare<int32_t, CMPMODE::LT>(m2, maxCnt, p50, all);
        Reg::Select(f2, one, zero, m2);
        Reg::Compare<int32_t, CMPMODE::LT>(m0, maxCnt, one, all);
        Reg::Select(f0, one, zero, m0);
        Reg::And(f1, f1, f2, all);
        Reg::Add(f1, f1, f0, all);
        Reg::Compare<int32_t, CMPMODE::LT>(uniformMask, zero, f1, all);

        // Keep remapped0/remapped1 in registers (avoids tmp+384/448 round-trip and 1 LocalMemBar).
        // Consume remapped1 before overwriting tmp+128 to eliminate any WAR hazard under --cce-auto-sync=off.
        Vec remapped1Totals;
        Reg::And(expert, remapped1, mask, all);
        Reg::Adds(qIdx, lane, 64, all);
        Reg::Select(expert, qIdx, expert, uniformMask);
        Reg::StoreAlign(tmp + 320, expert, all);
        Reg::ShiftRights(remapped1Totals, remapped1, static_cast<int16_t>(7), all);

        Reg::And(expert, remapped0, mask, all);
        Reg::Select(expert, lane, expert, uniformMask);
        Reg::StoreAlign(tmp + 256, expert, all);
        Reg::ShiftRights(total, remapped0, static_cast<int16_t>(7), all);
        Reg::LoadAlign(qIdx, tmp);
        Reg::Select(total, qIdx, total, uniformMask);
        Reg::StoreAlign(tmp + 128, total, all);

        Reg::LoadAlign(qIdx, tmp + 64);
        Reg::Select(remapped1Totals, qIdx, remapped1Totals, uniformMask);
        Reg::StoreAlign(tmp + 192, remapped1Totals, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    PermuteAndPrefixEp4CountsInline(prefix, tmp);
}

// Dispatch mode 1 (CMHC) or 2 (CHMC) on UB prefix[0..511] and tmp[0..895], then pack 128 bytes
// of uint8 execToPhys into tmp[384..415] for 2-cacheline loading on AIC/AIV0.
__aicore__ inline void BuildEp4OrderedCountTable(LocalTensor<int32_t>& prefixTensor, LocalTensor<int32_t>& tmpTensor,
                                                 uint8_t orderMode, uint32_t bs)
{
    (void)bs;
    auto* prefixPtr = reinterpret_cast<__ubuf__ int32_t*>(prefixTensor.GetPhyAddr());
    auto* tmpPtr = reinterpret_cast<__ubuf__ int32_t*>(tmpTensor.GetPhyAddr());
    if (orderMode == EP4_EXPERT_ORDER_CMHC) {
        asc_vf_call<SortEp4CountTableAscVF<EP4_EXPERT_ORDER_CMHC>>(prefixPtr, tmpPtr);
    } else {
        asc_vf_call<SortEp4CountTableAscVF<EP4_EXPERT_ORDER_CHMC>>(prefixPtr, tmpPtr);
    }
    // Wait for vector stores (including vectorized 128B pack into tmp[384..415]) before MTE3 copies 640B.
    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
}

}  // namespace MegaMoeImpl
