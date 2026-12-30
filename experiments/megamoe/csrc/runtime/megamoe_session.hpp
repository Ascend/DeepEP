// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "runtime/session.hpp"

namespace deepep::megamoe {

std::unique_ptr<Session> create_runtime(int rank, int size, uint64_t bytes, const std::string& endpoint,
                                        unsigned timeout, bool bf16 = false, const std::string& backend = "mte",
                                        uint32_t udma_qps = 0, bool udma_port_weighted_qps = false,
                                        std::shared_ptr<SymmetricWeightArena> weight_arena = {},
                                        const std::vector<uint8_t>& uid = {},
                                        uint32_t udma_sparse_lanes = 0, uint32_t ranks_per_node = 0,
                                        uint32_t udma_token_qps = 0);

}  // namespace deepep::megamoe
