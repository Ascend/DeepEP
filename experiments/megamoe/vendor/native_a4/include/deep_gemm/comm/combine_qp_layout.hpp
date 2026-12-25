#pragma once

#include <deep_gemm/common.hpp>

namespace deep_gemm::urma {

constexpr uint32_t kCombineNumLanes = 2;

__aicore__ constexpr uint32_t combine_num_lanes(uint32_t num_ranks) {
    return num_ranks == 32 or num_ranks == 64 ? kCombineNumLanes : 1;
}

// Assign consecutive Width-row windows round-robin to SQ owners. A WRITE
// may extend into the next window, whose owner ignores the covered rows.
template <uint32_t Width>
__aicore__ constexpr uint32_t first_push_row(uint32_t begin, uint32_t core) {
    constexpr uint32_t span = Width * kNumAICores;
    uint32_t start = begin / span * span + core * Width;
    if (start + Width <= begin)
        start += span;
    return start < begin ? begin : start;
}

template <uint32_t Width>
__aicore__ constexpr uint32_t next_push_row(uint32_t row, uint32_t sent) {
    const uint32_t start = row / Width * Width;
    return row + sent < start + Width ? row + sent : start + Width * kNumAICores;
}

// Lane 1 uses the 2-port endpoint; lane 0 uses the 6-port endpoint.
__aicore__ constexpr uint32_t combine_lane(uint32_t core, uint32_t rank, uint32_t num_ranks) {
    return combine_num_lanes(num_ranks) == kCombineNumLanes and core % 4 == rank % 4 ? 1 : 0;
}

// Every lane retains the original [owner SQs][peer-rank channels] layout.
__aicore__ constexpr uint32_t combine_lane_table_offset(uint32_t lane, uint32_t num_owners, uint32_t num_ranks) {
    return lane * (num_owners + num_ranks);
}

} // namespace deep_gemm::urma
