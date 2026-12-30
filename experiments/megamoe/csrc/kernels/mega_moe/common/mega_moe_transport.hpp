// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>
#include "mega_moe_balance_layout.hpp"

namespace MegaMoeTransport {
enum Stage : uint32_t {
    ForwardDispatch = 1U,
    ForwardCombine = 2U,
    BackwardRedispatch = 4U,
    BackwardDispatch = 8U,
    BackwardCombine = 16U
};
#ifdef DEEPEP_MEGAMOE_UDMA
constexpr uint32_t kTrainingDefault = ForwardDispatch | ForwardCombine | BackwardRedispatch |
                                     BackwardDispatch | BackwardCombine;
#else
constexpr uint32_t kTrainingDefault = 0;
#endif
constexpr uint32_t kBF16Default = kTrainingDefault;
constexpr uint32_t kW8A8Default = kTrainingDefault;
// Internal launch flags. Public transport masks use only the five stage bits.
constexpr uint32_t kW8A8UdmaTuning = 1U << 5;
constexpr uint32_t kW8A8PhasedDispatch = 1U << 6;
constexpr uint32_t kW8A8UdmaSchedule = 1U << 7;
constexpr uint32_t kLegacyDispatchWindowRows = 24U;
constexpr uint32_t kMaxDispatchRows = 128U;
// Only the host launch policy can set these, never the public UDMA mask.
// The forward and backward descriptors are independent.
constexpr uint32_t kFlexShift = 8U;
// FlexBal uses bounded waves and keeps its GET credits independent of
// the native adaptive schedule and pipeline mask.
constexpr uint32_t kFlexDirectRows = 1U << 16;
constexpr uint32_t kFlexDeferQuiet = 1U << 17;
constexpr uint32_t kFlexFrontload = 1U << 18;
constexpr uint32_t kFlexFoldCutoff = 1U << 19;
constexpr uint32_t kFlexFixCarry = 1U << 20;
constexpr uint32_t kFlexMetaBatch = 1U << 21;
constexpr uint32_t kFlexFinalPacked = 1U << 22;
constexpr uint32_t kFlexGuestPrefix = 1U << 23;
constexpr uint32_t kFlexPeerCut = 1U << 24;
constexpr uint32_t kFlexSaveBatch = 1U << 25;
constexpr uint32_t kFlexGmm2Lag2 = 1U << 26;
constexpr uint32_t kFlexRouteSplit = 1U << 27;
constexpr uint32_t kFlexBurst8 = 1U << 28;
constexpr uint32_t kFlexSharedEarly = 1U << 29;
// Bits [30..31] encode the MegaMoE sparse peer-QP mode:
//   0=dense, 1=on_demand (4+8), 2=sparse4w12 (4+12).
constexpr uint32_t kSparseQpShift = 30U;
constexpr uint32_t kSparseQpMask = 3U << kSparseQpShift;

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t SparseQpMode(uint32_t stages)
{
    return (stages >> kSparseQpShift) & 3U;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t SparseQpSpec(uint32_t stages)
{
    switch (SparseQpMode(stages)) {
        case 1U: return 4U;
        case 2U: return 12U;
        default: return 0U;
    }
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t SparseQpLanes(uint32_t stages)
{
    const uint32_t mode = SparseQpMode(stages);
    return (mode == 1U || mode == 2U) ? 4U : 0U;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t SparseQpWeightLanes(uint32_t stages)
{
    const uint32_t mode = SparseQpMode(stages);
    return mode == 1U ? 8U : (mode == 2U ? 12U : 0U);
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t WithSparseQpLanes(uint32_t stages, uint32_t spec)
{
    const uint32_t mode = spec == 4U ? 1U : (spec == 12U ? 2U : 0U);
    return (stages & ~kSparseQpMask) | (mode << kSparseQpShift);
}

enum PipelineBit : uint32_t {
    kFlexProduce = 1U << 8, kFlexFix = 1U << 9, kFlexCombine = 1U << 10,
    kFlexFold = 1U << 11, kFlexShared = 1U << 12,
    kFlexGrad = 1U << 8, kFlexDx = 1U << 9, kFlexDp = 1U << 10, kFlexOwner = 1U << 11,
    kDiagInputs = 1U << 13, kDiagActivation = 1U << 14, kDiagPublish = 1U << 15
};
static_assert((kW8A8PhasedDispatch | kW8A8UdmaSchedule | kW8A8UdmaTuning | 31U) < (1U << kFlexShift));
static_assert(kFlexProduce == (1U << kFlexShift) && kFlexGrad == kFlexProduce);

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool PipelineEnabled(uint32_t stages, uint32_t feature)
{
    return (stages & feature) != 0;
}
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t W8A8StageMask(uint32_t stages)
{
    return stages & 31U;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8UdmaTuning(uint32_t stages)
{
    return (stages & kW8A8UdmaTuning) != 0;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8UdmaSchedule(uint32_t stages)
{
    return UseW8A8UdmaTuning(stages) && (stages & kW8A8UdmaSchedule);
}

// The producer and every receiver must derive the same wire format from
// launch-wide properties, never from local expert counts or available rows.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8DirectRows(uint32_t stages)
{
    return UseW8A8UdmaSchedule(stages) || (stages & kFlexDirectRows);
}

// Permute logical GET work only. The physical worker still owns its QP, quiet
// and completion flags.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
uint32_t W8A8GetSourceWorker(const T& a, uint32_t worker, uint32_t workers, Stage stage)
{
    if (!UseW8A8UdmaSchedule(a.udmaStages) || !(a.udmaStages & stage) ||
        !a.ranksPerNode || a.world <= a.ranksPerNode || (a.ranksPerNode | a.world | workers) % 8U ||
        worker >= workers)
        return worker;
    // One or more sources per worker: every stride of 'workers' starts a
    // complete group of eight. This also permutes whole dY WavePlan lanes.
    if (a.world >= workers) return worker ^ 4U;
    // Multiple workers per source: swap source quartets, keeping the same
    // member within each band (e.g. EP16 with 32 workers swaps by eight).
    if (workers % a.world) return worker;
    const uint32_t quartet = 4U * (workers / a.world);
    return (worker / quartet) % 2U ? worker - quartet : worker + quartet;
}

}  // namespace MegaMoeTransport
