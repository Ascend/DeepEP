// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

#include "csrc/kernels/mega_moe/common/mega_moe_shared_bf16_job_rotation.hpp"

namespace {
using namespace MegaMoeImpl;

// A wide Down tile must retire every covered consumer group exactly once
// per column, including tails shorter than a single counter group.
void Check(uint32_t rows, uint32_t width, uint32_t workers)
{
    const uint32_t columns = (width + kSharedDownColumns - 1) / kSharedDownColumns;
    const auto jobs = SharedWideTileCount(rows, width);
    const auto previous = SharedWideTileCount(width, rows * 2);
    std::vector<uint32_t> ready(SharedDownRowGroups(rows));
    std::vector<uint32_t> visits(jobs);
    for (uint32_t worker = 0; worker < workers; ++worker) {
        // Rotation changes tile ownership only. Down itself starts at worker.
        for (uint64_t j = SharedWeightFirstJob(worker, workers, previous); j < jobs; j += workers) {
            ++visits[j];
        }
        for (uint32_t j = worker; j < jobs; j += workers) {
            const uint32_t start = j / columns * kSharedWideRows;
            const uint32_t end = std::min(rows, start + kSharedWideRows);
            assert(start / kSharedActivationRows == (end - 1) / kSharedActivationRows);
            ++ready.at(start / kSharedDownRows);
            if (end - start > kSharedDownRows) {
                ++ready.at(start / kSharedDownRows + 1);
            }
        }
    }
    for (auto count : visits) assert(count == 1);
    for (auto count : ready) assert(count == columns);
}
}  // namespace

int main()
{
    for (uint32_t workers : {1U, 7U, 16U, 32U, 36U, 48U}) {
        for (uint32_t rows = 1; rows <= 2 * MegaMoeImpl::kSharedActivationRows + 1; ++rows) {
            for (uint32_t width : {64U, 256U, 320U, 768U, 1280U, 4160U}) {
                Check(rows, width, workers);
            }
        }
    }
}
