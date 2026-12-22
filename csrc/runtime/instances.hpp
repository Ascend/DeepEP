#pragma once
#include <cstddef>
#include <cstdint>
#include <mutex>

// Both native modules link one registry. The C boundary also works when torch
// and the lightweight pybind module use different libstdc++ string ABIs.
extern "C" {
std::recursive_mutex* deepep_instance_mutex();
uint32_t deepep_next_instance();
void deepep_free_instance_mask(uint64_t* out_lo, uint64_t* out_hi);
uint32_t deepep_reserve_instance(const char* configuration);
uint32_t deepep_reserve_independent_instance();
uint32_t deepep_reserve_independent_instance_id(uint32_t id);
void deepep_release_instance(uint32_t id);
void deepep_mark_shmem_qp_frozen();
bool deepep_has_instances();
bool deepep_has_any_instances();
bool deepep_is_only_instance(uint32_t id);
}

namespace deepep {
using InstanceLock = std::lock_guard<std::recursive_mutex>;
inline std::recursive_mutex& instance_mutex()
{
    return *deepep_instance_mutex();
}
// Call under InstanceLock. Host malloc/free/ptr operate on the selected SDK
// context. Device launches instead carry an immutable instance ID.
void select_instance(uint32_t id);
void finish_failed_init(uint32_t id);
// Manage process-wide SHMEM UDMA QP settings across all SHMEM instances.
// SHMEM freezes process-wide QP configuration once any instance initializes
// until the last instance in the process is finalized. Call under InstanceLock.
void configure_udma_qps(uint32_t qp_count, const uint64_t* masks, size_t mask_count);
}  // namespace deepep

extern "C" void deepep_instance_sync_do(void* stream, uint32_t instance_id, uint64_t ffts, bool wait_handle);
extern "C" void deepep_instance_barrier(uint32_t instance_id, uint64_t ffts);
