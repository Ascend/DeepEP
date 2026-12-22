#include "instances.hpp"
#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>
#include "host/init/shmem_host_init.h"

namespace {
std::recursive_mutex mutex;
// 128 IDs work with both HBM-only and HBM+DRAM SDK builds.
// Group Buffers (Session / Direct) allocate bottom-up from 0; independent
// instances (EngramBuffer) allocate top-down from 127 (or by domain-negotiated
// highest common free ID) so subgroup occupancy never skews EP group IDs.
std::array<bool, 128> occupied{};
std::array<bool, 128> independent{};
std::string configuration;
bool shmem_qp_frozen = false;
bool udma_qp_configured = false;
uint32_t udma_qp_count = 0;
std::vector<uint64_t> udma_qp_masks;
}  // namespace

extern "C" std::recursive_mutex* deepep_instance_mutex()
{
    return &mutex;
}
extern "C" bool deepep_has_any_instances()
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    for (bool used : occupied)
        if (used) return true;
    return false;
}
extern "C" bool deepep_has_instances()
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    for (size_t id = 0; id < occupied.size(); ++id)
        if (occupied[id] && !independent[id]) return true;
    return false;
}

extern "C" bool deepep_is_only_instance(uint32_t id)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return id < occupied.size() && occupied[id] && std::count(occupied.begin(), occupied.end(), true) == 1;
}

extern "C" uint32_t deepep_next_instance()
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    for (uint32_t id = 0; id < occupied.size(); ++id)
        if (!occupied[id]) return id;
    throw std::runtime_error("All DeepEP SHMEM instance IDs are in use");
}
extern "C" void deepep_free_instance_mask(uint64_t* out_lo, uint64_t* out_hi)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    uint64_t lo = 0;
    uint64_t hi = 0;
    for (uint32_t id = 0; id < 64; ++id)
        if (!occupied[id]) lo |= (uint64_t{1} << id);
    for (uint32_t id = 64; id < 128; ++id)
        if (!occupied[id]) hi |= (uint64_t{1} << (id - 64));
    if (out_lo != nullptr) *out_lo = lo;
    if (out_hi != nullptr) *out_hi = hi;
}
extern "C" uint32_t deepep_reserve_instance(const char* requested)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (!requested) throw std::invalid_argument("Missing SHMEM configuration");
    if (deepep_has_instances()) {
        if (configuration != requested)
            throw std::runtime_error(
                "Live Buffers require the same device, EP membership and SHMEM transport configuration");
    } else {
        if (!deepep_has_any_instances() && aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED)
            throw std::runtime_error("SHMEM is owned outside DeepEP");
        configuration = requested;
    }
    const auto id = deepep_next_instance();
    occupied[id] = true;
    independent[id] = false;
    return id;
}
extern "C" uint32_t deepep_reserve_independent_instance()
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (!deepep_has_any_instances() && aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED)
        throw std::runtime_error("SHMEM is owned outside DeepEP");
    for (size_t rev = occupied.size(); rev > 0; --rev) {
        const uint32_t id = static_cast<uint32_t>(rev - 1);
        if (!occupied[id]) {
            occupied[id] = true;
            independent[id] = true;
            return id;
        }
    }
    throw std::runtime_error("All DeepEP SHMEM instance IDs are in use");
}
extern "C" uint32_t deepep_reserve_independent_instance_id(uint32_t id)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (id >= occupied.size()) throw std::invalid_argument("Requested SHMEM instance ID out of range");
    if (!deepep_has_any_instances() && aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED)
        throw std::runtime_error("SHMEM is owned outside DeepEP");
    if (occupied[id])
        throw std::runtime_error("Requested SHMEM instance ID " + std::to_string(id) + " is already in use");
    occupied[id] = true;
    independent[id] = true;
    return id;
}
extern "C" void deepep_mark_shmem_qp_frozen()
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    shmem_qp_frozen = true;
}
extern "C" void deepep_release_instance(uint32_t id)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (id >= occupied.size() || !occupied[id]) throw std::runtime_error("Invalid SHMEM instance release");
    occupied[id] = false;
    independent[id] = false;
    if (!deepep_has_instances()) configuration.clear();
    if (!deepep_has_any_instances()) {
        shmem_qp_frozen = false;
        udma_qp_configured = false;
        udma_qp_count = 0;
        udma_qp_masks.clear();
    }
}
namespace deepep {
void select_instance(uint32_t id)
{
    if (aclshmemx_instance_ctx_set(id) != 0) throw std::runtime_error("Cannot select Buffer SHMEM instance");
}

void configure_udma_qps(uint32_t qp_count, const uint64_t* masks, size_t mask_count)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (mask_count > 0 && masks == nullptr) throw std::invalid_argument("Missing UDMA peer QP masks");
    if (shmem_qp_frozen) {
        const bool same_masks = udma_qp_masks.size() == mask_count &&
                                (mask_count == 0 || std::equal(udma_qp_masks.begin(), udma_qp_masks.end(), masks));
        if (udma_qp_configured && udma_qp_count == qp_count && same_masks) {
            return;
        }
        throw std::runtime_error(
            "SHMEM UDMA QP configuration is frozen by an active instance and conflicts with the requested QP settings; "
            "destroy all live SHMEM instances (including EngramBuffer) before changing UDMA QP configuration");
    }
    udma_qp_configured = false;
    udma_qp_count = 0;
    udma_qp_masks.clear();
    const int qp_status = aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, qp_count);
    if (qp_status != 0) {
        throw std::runtime_error("aclshmemx_set_qp_num failed (status=" + std::to_string(qp_status) + ")");
    }
    const int mask_status =
        aclshmemx_set_udma_peer_qp_masks(mask_count == 0 ? nullptr : masks, static_cast<uint32_t>(mask_count));
    if (mask_status != 0) {
        throw std::runtime_error("aclshmemx_set_udma_peer_qp_masks failed (status=" + std::to_string(mask_status) +
                                 ")");
    }
    udma_qp_configured = true;
    udma_qp_count = qp_count;
    if (mask_count == 0) {
        udma_qp_masks.clear();
    } else {
        udma_qp_masks.assign(masks, masks + mask_count);
    }
}

void finish_failed_init(uint32_t id)
{
    // The SDK restores the previous context on failure and removes a new
    // nonzero context on successful rollback. Never inspect the fallback.
    const auto rc = aclshmemx_instance_ctx_set(id);
    if (id != 0 && rc == ACLSHMEM_INNER_ERROR) return;
    if (rc != 0) throw std::runtime_error("Cannot select failed SHMEM instance");
    const auto status = aclshmemx_init_status();
    if (status == ACLSHMEM_STATUS_NOT_INITIALIZED) return;
    // Only SHM_CREATED permits local finalize after a failed SDK init.
    if (status != ACLSHMEM_STATUS_SHM_CREATED || aclshmemx_finalize(id) != 0)
        throw std::runtime_error("Incomplete SHMEM initialization rollback for instance " + std::to_string(id));
}
}  // namespace deepep

extern "C" void deepep_instance_barrier(uint32_t id, uint64_t ffts)
{
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) throw std::runtime_error("Cannot create barrier stream");
    deepep_instance_sync_do(stream, id, ffts, false);
    const auto status = aclrtSynchronizeStream(stream);
    const auto cleanup = aclrtDestroyStream(stream);
    if (status != ACL_SUCCESS || cleanup != ACL_SUCCESS) throw std::runtime_error("Buffer instance barrier failed");
}
