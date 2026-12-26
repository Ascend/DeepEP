// Copyright (c) 2026, Lu Lu
#pragma once
#include "mega_moe_transport.hpp"

// Keep forward-only scheduling out of the backward device translation unit.
namespace MegaMoeTransport {
// All workers must agree before exchanging work, independent of local
// Combine progress. Require two nonempty turns of at most 24 rows each.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool UseForwardFrontload(uint32_t mode, uint32_t wave, uint32_t workers, uint32_t limit,
                                   uint64_t begin, uint64_t end, uint64_t capacity)
{
    constexpr uint32_t required = kFlexFrontload | kFlexDirectRows;
    constexpr uint32_t turn = 32U * kLegacyDispatchWindowRows;
    return (mode & required) == required && wave && workers == 32U && limit == kLegacyDispatchWindowRows &&
           end <= capacity && end >= begin + turn + 32U && end <= begin + 2U * turn;
}

struct DispatchTurn {
    uint32_t worker, offset;
};

// Preserve full-wave peer quotas and exact run boundaries. Pair the row
// bands j and j^16, exchange their 24-row heads and keep both suffixes
// local. The two workers complete the lower band first, then the upper.
// The logical bands rotate by the global row prefix. Physical QPs never move.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr DispatchTurn GetDispatchTurn(uint32_t worker, uint32_t begin, uint32_t offset, bool frontload)
{
    if (!frontload) return {worker, offset};
    const bool lower = ((worker - begin) & 16U) == 0U;
    if (lower == (offset == 0U)) return {worker, kLegacyDispatchWindowRows};
    return {worker ^ 16U, 0U};
}

// A completed four-wave batch can cross exactly one bounded Dispatch turn.
// No more PUTs are allowed until AfterDispatch() retires that batch.
struct ForwardCombineDrain {
    static constexpr uint32_t kWaves = 4U;
    bool pending = false;

    inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
    __aicore__
#endif
    constexpr bool FinishWave(uint32_t wave, bool pipeline, bool deferAcrossDispatch)
    {
        if (!pipeline) return true;
        if ((wave + 1U) % kWaves) return false;
        pending = deferAcrossDispatch;
        return !pending;
    }

    inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
    __aicore__
#endif
    constexpr bool AfterDispatch()
    {
        const bool retire = pending;
        pending = false;
        return retire;
    }
};

// The cumulative four-wave PUT budget must fit beside a single GET turn.
// The same bound sizes the sender's private completion tags.
constexpr uint32_t kFlexWaveRowsPerWorker = 2U * kLegacyDispatchWindowRows;
constexpr uint32_t kFlexDrainRowsPerWorker = ForwardCombineDrain::kWaves * kFlexWaveRowsPerWorker;

// A receipt identifies one (token, route) in the low 16 bits. Each AIV
// owns four rows per Down group and tracks completed groups in one word.
constexpr uint32_t kFlexFoldRows = 256U;
constexpr uint32_t kFlexFoldWorkers = kFlexFoldRows / 4U;

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool FitsFlexFold(uint32_t world, uint32_t slots, uint32_t tokens, uint32_t topk, uint32_t hidden)
{
    return MegaMoeBalance::SupportsWorldSize(world) && slots && slots % 2U == 0U &&
           MegaMoeBalance::FitsBalanceSlots(world, slots / 2U, slots / 2U) &&
           tokens && tokens <= 32U * kFlexFoldRows && topk && topk <= 32U &&
           uint64_t(tokens) * topk <= 65536U && hidden && hidden % 256U == 0U;
}

// Use only launch-wide properties. In particular a rank with no replicas or
// no tokens to send must still agree on the route handshake and wire layout.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t FlexForwardCapabilities(uint32_t world, uint32_t slots, uint32_t tokens, uint32_t topk,
                                            uint32_t hidden, uint32_t ffn, uint32_t cubes, uint32_t groups,
                                            bool saveMx)
{
    if (!MegaMoeBalance::SupportsWorldSize(world) || !slots || slots % 2U ||
        !MegaMoeBalance::FitsBalanceSlots(world, slots / 2U, slots / 2U) ||
        !tokens || !topk || !hidden || !ffn || hidden % 256U || ffn % 256U || !cubes || !groups) return 0U;
    // Both BF16 and MXFP8 consume canonical runs. Only MXFP8 encodes its
    // data, scales and optional clip masks in batches.
    uint32_t mode = kFlexProduce | kFlexFix | kFlexShared | kFlexDirectRows;
    const uint32_t rowsPerGroup = (256U + cubes - 1U) / cubes;
    if (groups > kFlexWaveRowsPerWorker / rowsPerGroup) return mode;
    mode |= kFlexCombine | kFlexDeferQuiet | kFlexGuestPrefix | kFlexBurst8;
    if (tokens >= 512U) mode |= kFlexGmm2Lag2 | kFlexFixCarry;
    if (saveMx) mode |= kFlexSaveBatch;
    if (topk == 8U) mode |= kFlexMetaBatch;
    if (world == 32U) mode |= kFlexPeerCut;  // ForwardPeerCut32 scans exactly 32 counts.
    if (cubes == 32U && groups * rowsPerGroup > kLegacyDispatchWindowRows) mode |= kFlexFrontload;
    const uint32_t workers = 2U * cubes;
    // A compact base span must fit the route UB of each paired sender.
    const uint32_t experts = world * slots;
    if (workers == kFlexFoldWorkers && experts % workers == 0U && experts / workers <= 8U &&
        world <= cubes && cubes % world == 0U) mode |= kFlexRouteSplit;
    if (workers == kFlexFoldWorkers && topk <= 32U) {
        // Final-only reduction needs neither receipt words nor a group bitmap.
        mode |= kFlexFold | kFlexFinalPacked;
        if (FitsFlexFold(world, slots, tokens, topk, hidden)) mode |= kFlexFoldCutoff;
        // Two route buffers are recycled for Shared. At least four rounded
        // output rows must remain resident while the route buffers are live.
        if (topk >= 2U && hidden >= 4U * 256U &&
            (2ULL * topk + 4U) * hidden * 2U <= 224U * 1024U) mode |= kFlexSharedEarly;
    }
    return mode;
}

// The non-grouped Shared Down schedule advances by the worker count. Resume
// on that same arithmetic progression, even when only one tile fits in a gap.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr uint32_t SharedDownGapSpan(uint32_t first, uint32_t limit, uint32_t stride)
{
    if (first >= limit) return 0U;
    return stride == 1U && limit - first >= 2U ? 2U : stride;
}

// All 64 physical AIVs must choose the same handshake. Never branch on
// the number of active experts or on a worker's local route ownership.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool UseForwardRouteSplit(uint32_t mode, uint32_t world, uint32_t workers, bool rail)
{
    constexpr uint32_t required = kFlexRouteSplit | kFlexDirectRows | kFlexProduce | kFlexCombine | 31U;
    return (mode & required) == required && !(mode & (kDiagInputs | kDiagActivation | kDiagPublish)) &&
           workers == 64U && world && world <= workers / 2U && (workers / 2U) % world == 0U && !rail;
}

template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseTunedDispatchWindow(const T& t)
{
    return t.topkWeightsPrefetch && (t.udmaStages & ForwardDispatch) &&
           UseW8A8UdmaTuning(t.udmaStages);
}

// A naturally wide plan is still fixed-width. Only the training launch can opt in.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UsePhasedDispatch(const T& t)
{
    return UseW8A8UdmaSchedule(t.udmaStages) && (t.udmaStages & kW8A8PhasedDispatch) && t.mGroupsPerWave >= 4U &&
           t.scratchWaveSlots == 0U && UseTunedDispatchWindow(t);
}

// Host staging, receive ring and turn share one upper bound, including both edge Waves.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
uint32_t TunedDispatchWindowRows(const T& t)
{
    if (!UseW8A8UdmaSchedule(t.udmaStages)) return kLegacyDispatchWindowRows;
    if (UsePhasedDispatch(t)) {
        return (t.mGroupsPerWave * 256U + t.aicNum - 1U) / t.aicNum;
    }
    return t.mGroupsPerWave == 8U ? 64U : 48U;
}
}  // namespace MegaMoeTransport
