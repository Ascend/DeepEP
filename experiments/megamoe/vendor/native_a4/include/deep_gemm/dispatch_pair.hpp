#pragma once
#include <cstdint>
#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

// Sum floor((start + i * stride) / count) over a prefix of up to 24-bit length.
__aicore__ constexpr __attribute__((always_inline)) uint64_t dispatch_floor_sum(
    uint32_t rows, uint32_t count, uint32_t stride, uint32_t start) {
    uint64_t total = 0;
    while (true) {
        if (stride >= count) {
            total += (static_cast<uint64_t>(rows) * (rows - 1) / 2) * (stride / count);
            stride %= count;
        }
        if (start >= count) {
            total += static_cast<uint64_t>(rows) * (start / count);
            start %= count;
        }
        const uint64_t end = static_cast<uint64_t>(rows) * stride + start;
        if (end < count)
            return total;
        rows = end / count;
        start = end % count;
        const uint32_t old_count = count;
        count = stride;
        stride = old_count;
    }
}

// Count visits to [begin, end) in the first 'rows' permuted source rows.
// The two floors differ by one exactly when i * stride % count is in this peer.
__aicore__ constexpr __attribute__((always_inline)) uint32_t dispatch_peer_prefix(
    uint32_t rows, uint32_t count, uint32_t stride, uint32_t begin, uint32_t end) {
    if (rows == 0 || (begin == 0 && end == count))
        return rows;
    return dispatch_floor_sum(rows, count, stride, count - begin)
         - dispatch_floor_sum(rows, count, stride, count - end);
}

// Keep the original rank permutation and compact GM rows within each block or POD pass.
struct DispatchDestination {
    uint32_t base = 0, rows = 0, first_row = 0, start = 0, wraps = 0;

    __aicore__ constexpr void init(uint32_t dst_begin, uint32_t length, uint32_t first,
                                  uint32_t count, uint32_t stride) {
        base = dst_begin;
        rows = length;
        first_row = first;
        if (rows == count)
            return;
        start = static_cast<uint64_t>(first) * stride % count;
        wraps = dispatch_floor_sum(rows, count, stride, start);
    }

    __aicore__ constexpr uint32_t row(uint32_t src, uint32_t count, uint32_t stride) const {
        if (rows == count)
            return base + src;
        // Adding count - src creates one extra wrap for each residue >= src.
        // The remaining residues are precisely the rows preceding src in GM.
        return base + rows + wraps - dispatch_floor_sum(rows, count, stride, start + count - src);
    }

    // Previous blocks consume a contiguous prefix of this peer's metadata.
    // Within this block, row(begin) is the first GM row belonging to the peer.
    __aicore__ constexpr uint32_t slot(uint32_t dst, uint32_t begin, uint32_t end,
                                      uint32_t count, uint32_t stride, uint32_t* first_dst = nullptr) const {
        const uint32_t prior = dispatch_peer_prefix(first_row, count, stride, begin, end);
        const uint32_t peer_dst = begin == 0 ? base : row(begin, count, stride);
        if (first_dst != nullptr)
            *first_dst = peer_dst;
        return prior + (dst - peer_dst);
    }
};

// Shared with the CPU test. The next logical row must belong to this same
// peer and to the same M tile; the caller must separately check arrival.
__aicore__ constexpr bool dispatch_pair_room(uint32_t row, uint32_t valid_m, uint32_t row_stride,
                                  uint32_t stage, uint32_t stages) {
    return row < valid_m && valid_m - row > row_stride && stage + 1 < stages;
}

__aicore__ constexpr bool dispatch_pair_same_peer(uint32_t next, uint32_t peer_begin, uint32_t peer_end) {
    return peer_begin <= next && next < peer_end;
}

// Keep the original positive source stride limit for paired pulls.
// Reversed, duplicate and widely separated source rows keep the old path.
__aicore__ constexpr uint32_t dispatch_pair_stride(uint32_t first, uint32_t second, uint32_t row_stride) {
    return second > first && second - first <= row_stride ? second - first : 0;
}

} // namespace deep_gemm::mega_moe
