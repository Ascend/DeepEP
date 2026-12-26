// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

namespace MegaMoeTrainW8A8 {
// W8A8 uses one byte per data element and two E8M0 scales per 64 K elements.
// SF_EVENT_BASE reserves both data ranges even when A/B share the same event ID.
template <uint32_t M, uint32_t N, uint32_t K, uint32_t L1Bytes>
struct MxPipelineBudget {
    static_assert(M > 0 && N > 0 && K > 0 && K % 64 == 0, "MX tiles require complete scale pairs");
    static constexpr uint32_t kScaleStages = 2;
    static constexpr uint32_t kEvents = 8;
    static constexpr uint32_t kMaxScaleK = 4096; // Validated prefetch span, in elements.
    static constexpr uint64_t kDataBytes = (uint64_t(M) + N) * K;
    static constexpr uint64_t kScaleBytes = kDataBytes / 32 * kScaleStages;

    // Reserve one K block in each scale buffer before maximizing data overlap.
    static_assert(L1Bytes >= 2 * kDataBytes + kScaleBytes, "MX double buffering exceeds L1");
    static constexpr uint32_t kByEvents = (kEvents - kScaleStages) / 2;
    static constexpr uint32_t kByL1 = (L1Bytes - kScaleBytes) / kDataBytes;
    static constexpr uint32_t kDataStages = kByL1 < kByEvents ? kByL1 : kByEvents;

    static constexpr uint32_t kScaleCapacity = (L1Bytes - kDataStages * kDataBytes) / kScaleBytes;
    static constexpr uint32_t kScaleKBlocks = kScaleCapacity < kMaxScaleK / K ? kScaleCapacity : kMaxScaleK / K;
    static_assert(kScaleKBlocks > 0, "No complete MX scale block fits the prefetch span");
};
} // namespace MegaMoeTrainW8A8
