#pragma once

#include <deep_gemm/common.hpp>

#if DG_DEVICE_CODE
#include <c_api/asc_simd.h>
#include <deep_gemm/layout/sym_buffer.hpp>
#endif

namespace deep_gemm::clock_align {

constexpr uint32_t kSamples = 64;
constexpr uint32_t kWarmupSamples = 8;
constexpr uint32_t kSampleWords = 4;
constexpr uint64_t kTimeoutCycles = 10'000'000'000ull;  // 10 seconds on Ascend 950

struct alignas(kL2SectorBytes) Mailbox {
    uint64_t ready, request, received, replied;
};
static_assert(sizeof(Mailbox) == kL2SectorBytes);

#if DG_DEVICE_CODE
__aicore__ inline uint64_t read_cycle() {
    return static_cast<uint64_t>(asc_get_system_cycle());
}

// Each field has a single writer. Sequence numbers and each writer's timestamps
// increase within a launch. Zeroed mailboxes mark the start of a calibration.
__aicore__ inline uint64_t poll(__gm__ uint64_t* field, uint64_t previous, uint64_t start) {
    do {
        const auto value = asc_load_dev(field);
        if (value > previous)
            return value;
    } while (read_cycle() - start < kTimeoutCycles);
    return 0;
}

template <int = 0>
__global__ __mix__(0, 1) void clock_sync_impl(__gm__ Mailbox* mailboxes, __gm__ int64_t* offsets,
                                             uint32_t rank, uint32_t world, __gm__ int64_t* samples) {
    asc_init();
    const auto start = read_cycle();
    __ubuf__ uint64_t last_requests[layout::kNumMaxRanks];
    for (uint32_t peer = 1; rank == 0 and peer < world; ++peer)
        last_requests[peer] = 0;
    auto* local = mailboxes + rank;
    uint64_t last_t1 = 0, last_t2 = 0;
    for (uint32_t round = 0; round < kWarmupSamples + kSamples; ++round) {
        uint64_t t0, t1, t2, t3;
        if (rank == 0) {
            for (uint32_t peer = 1; peer < world; ++peer) {
                // Load only the peer's mapping. Use the same UBMEM VA arithmetic as SymBuffer::map.
                const auto address = __builtin_bit_cast(uint64_t, mailboxes + peer) + asc_load_dev(offsets + peer);
                auto* remote = __builtin_bit_cast(__gm__ Mailbox*, address);
                asc_store_dev(&remote->ready, uint64_t{round + 1});
                const auto request = poll(&mailboxes[peer].request, last_requests[peer], start);
                if (request == 0)
                    return;
                const auto received = read_cycle();
                last_requests[peer] = request;
                asc_store_dev(&remote->received, received);
                asc_store_dev(&remote->replied, read_cycle());
            }
            t0 = t1 = t2 = t3 = read_cycle();
        } else {
            if (poll(&local->ready, round, start) == 0)
                return;
            const auto address = __builtin_bit_cast(uint64_t, local) + asc_load_dev(offsets);
            auto* remote = __builtin_bit_cast(__gm__ Mailbox*, address);
            t0 = read_cycle();
            asc_store_dev(&remote->request, t0);
            t2 = poll(&local->replied, last_t2, start);
            t3 = read_cycle();
            t1 = poll(&local->received, last_t1, start);
            if (t1 == 0 or t2 == 0)
                return;
            last_t1 = t1;
            last_t2 = t2;
        }
        if (round >= kWarmupSamples) {
            auto* row = samples + (round - kWarmupSamples) * kSampleWords;
            asc_store_dev(row, static_cast<int64_t>(t0));
            asc_store_dev(row + 1, static_cast<int64_t>(t1));
            asc_store_dev(row + 2, static_cast<int64_t>(t2));
            asc_store_dev(row + 3, static_cast<int64_t>(t3));
        }
    }
}

template <int = 0>
__global__ __mix__(0, 1) void clock_sleep_until_impl(uint64_t deadline, __gm__ int64_t* cycles) {
    asc_init();
    const auto entered = read_cycle();
    auto now = entered;
    if (deadline > entered and deadline - entered <= kTimeoutCycles) {
        while (now < deadline)
            now = read_cycle();
    }
    asc_store_dev(cycles, static_cast<int64_t>(entered));
    asc_store_dev(cycles + 1, static_cast<int64_t>(now));
}
#endif

} // namespace deep_gemm::clock_align
