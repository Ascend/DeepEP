// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#include "runtime/megamoe_session.hpp"

#include <cstdlib>
#include <stdexcept>

#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"

namespace deepep::megamoe {
namespace {

SessionOptions options_for(bool bf16, const std::string& backend)
{
    SessionOptions options;
    if (bf16) {
        if (backend != "mte") {
            throw std::invalid_argument("MegaMoE BF16 training requires the training backend");
        }
        options.megamoe_train = true;
        options.maximum_bytes = (1ULL << 63) - 1U;
        return options;
    }
    options.megamoe = true;
    if (backend == "mte") {
        options.maximum_bytes = Session::kMegaMoeCapacityLimit;
        return options;
    }
    if (backend != "urma") {
        throw std::invalid_argument("MegaMoE backend must be mte or urma");
    }

    options.udma = true;
    options.maximum_bytes = 32ULL << 30;
    options.required_peer_transports = ACLSHMEM_TRANSPORT_MTE | ACLSHMEM_TRANSPORT_UDMA;
    options.dedicated_peer_qp = true;

    const char* resource_mode = std::getenv("DEEPEP_MEGAMOE_RESOURCE_MODE");
    if (resource_mode != nullptr && resource_mode[0] != '\0') {
        const std::string mode(resource_mode);
        if (mode == "elastic") {
            options.dedicated_peer_qp = false;
        } else if (mode != "dedicated") {
            throw std::invalid_argument("DEEPEP_MEGAMOE_RESOURCE_MODE must be dedicated or elastic");
        }
    }
    return options;
}

}  // namespace

std::unique_ptr<Session> create_runtime(int rank, int size, uint64_t bytes, const std::string& endpoint,
                                        unsigned timeout, bool bf16, const std::string& backend,
                                        uint32_t udma_qps, bool udma_port_weighted_qps,
                                        std::shared_ptr<SymmetricWeightArena> weight_arena,
                                        const std::vector<uint8_t>& uid,
                                        uint32_t udma_sparse_lanes, uint32_t ranks_per_node,
                                        uint32_t udma_token_qps)
{
    auto options = options_for(bf16, backend);
    options.megamoe_udma_qps = udma_qps;
    options.udma_port_weighted_qps = udma_port_weighted_qps;
    options.megamoe_udma_sparse_lanes = udma_sparse_lanes;
    options.megamoe_ranks_per_node = ranks_per_node;
    options.megamoe_udma_token_qps = udma_token_qps;
    options.weight_arena = std::move(weight_arena);
    return std::make_unique<Session>(rank, size, bytes, endpoint, timeout, options, uid);
}

}  // namespace deepep::megamoe
