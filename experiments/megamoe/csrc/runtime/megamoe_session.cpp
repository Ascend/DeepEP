// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#include "runtime/megamoe_session.hpp"

#include <cstdlib>
#include <stdexcept>

#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"

namespace deepep::megamoe {
namespace {

SessionOptions options_for(bool bf16, bool require_udma, bool reserve_peer_qp)
{
    SessionOptions options;
    if (bf16) {
        if (require_udma || reserve_peer_qp) {
            throw std::invalid_argument("MegaMoE BF16 training cannot request UDMA resources");
        }
        options.megamoe_train = true;
        options.maximum_bytes = (1ULL << 63) - 1U;
        return options;
    }
    options.megamoe = true;
    options.maximum_bytes = require_udma ? (32ULL << 30) : Session::kMegaMoeCapacityLimit;
    options.udma = require_udma || reserve_peer_qp;
    if (!options.udma) return options;

    // Completion signals always use MTE. Reserving a private QP alone
    // permits peer-local MTE fallback when a UDMA link is unavailable.
    options.required_peer_transports = ACLSHMEM_TRANSPORT_MTE;
    if (require_udma) options.required_peer_transports |= ACLSHMEM_TRANSPORT_UDMA;
    options.dedicated_peer_qp = true;

    const char* resource_mode = std::getenv("DEEPEP_MEGAMOE_RESOURCE_MODE");
    if (resource_mode != nullptr && resource_mode[0] != '\0') {
        const std::string mode(resource_mode);
        if (mode == "elastic") {
            if (reserve_peer_qp) throw std::invalid_argument("Reserved peer QPs require dedicated UDMA queues");
            options.dedicated_peer_qp = false;
        } else if (mode != "dedicated") {
            throw std::invalid_argument("DEEPEP_MEGAMOE_RESOURCE_MODE must be dedicated or elastic");
        }
    }
    return options;
}

}  // namespace

std::unique_ptr<Session> create_runtime(int rank, int size, uint64_t bytes, const std::string& endpoint,
                                        unsigned timeout, bool bf16, bool require_udma, bool reserve_peer_qp)
{
    return std::make_unique<Session>(rank, size, bytes, endpoint, timeout,
                                     options_for(bf16, require_udma, reserve_peer_qp));
}

}  // namespace deepep::megamoe
