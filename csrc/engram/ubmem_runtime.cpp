// Ascend 950 (DAV_3510) UnifiedBus UBMEM symmetric-memory runtime for DeepEP Engram.
// Built on public CANN AscendCL and ACLSHMEM C APIs (no AddressInfo, HCOMM,
// HCCL, or internal SHMEM host-state dependencies). Uses independent SHMEM instance
// IDs allocated from the top down so EngramBuffer coexists with ElasticBuffer,
// Direct Buffer, and MegaMoE without disturbing EP group instance numbering.

#include <acl/acl.h>
#include <acl/acl_rt.h>
#ifndef DEEPEP_ENGRAM_HAS_INSTANCES
#include <dlfcn.h>
#include <link.h>
#endif

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "host/data_plane/shmem_host_rma.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"
#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"

#ifdef DEEPEP_ENGRAM_HAS_INSTANCES
#include "runtime/instances.hpp"
#endif

namespace {

constexpr int32_t kMaxScaleupRanks = 256;
constexpr uint64_t kHuge1gPageBytes = 1ULL << 30;
constexpr size_t kLastErrorCapacity = 512;
constexpr int32_t kRcInstanceIdConflict = -28;
constexpr int32_t kRcHuge1gUnsupported = -30;

thread_local char g_last_error[kLastErrorCapacity] = {};
std::array<bool, 128> g_prereserved_engram_ids{};

int32_t set_error(const char* msg, int32_t code = -1) noexcept
{
    if (msg == nullptr) {
        g_last_error[0] = '\0';
    } else {
        (void)std::snprintf(g_last_error, sizeof(g_last_error), "%s", msg);
    }
    return code;
}

int32_t set_error(const std::string& msg, int32_t code = -1) noexcept
{
    return set_error(msg.c_str(), code);
}

void clear_error() noexcept
{
    g_last_error[0] = '\0';
}

#ifdef DEEPEP_ENGRAM_HAS_INSTANCES

std::recursive_mutex& instance_mutex() noexcept
{
    return *deepep_instance_mutex();
}

void free_instance_mask(uint64_t* out_lo, uint64_t* out_hi)
{
    deepep_free_instance_mask(out_lo, out_hi);
}

uint32_t reserve_independent_instance(int32_t requested_id)
{
    if (requested_id >= 0) {
        return deepep_reserve_independent_instance_id(static_cast<uint32_t>(requested_id));
    }
    return deepep_reserve_independent_instance();
}

void mark_shmem_qp_frozen()
{
    deepep_mark_shmem_qp_frozen();
}

void release_instance(uint32_t id)
{
    deepep_release_instance(id);
}

#else

std::recursive_mutex g_local_instance_mutex;
std::array<bool, 128> g_local_occupied{};

using MutexFn = std::recursive_mutex* (*)();
using FreeMaskFn = void (*)(uint64_t*, uint64_t*);
using ReserveIndepFn = uint32_t (*)();
using ReserveIndepIdFn = uint32_t (*)(uint32_t);
using MarkFrozenFn = void (*)();
using ReleaseFn = void (*)(uint32_t);

struct DynamicInstanceRegistry {
    void* dl_handle = nullptr;
    MutexFn mutex_fn = nullptr;
    FreeMaskFn free_mask_fn = nullptr;
    ReserveIndepFn reserve_fn = nullptr;
    ReserveIndepIdFn reserve_id_fn = nullptr;
    MarkFrozenFn mark_frozen_fn = nullptr;
    ReleaseFn release_fn = nullptr;
    bool any_symbol = false;
    bool resolved = false;
};

std::mutex g_dynamic_registry_mu;
DynamicInstanceRegistry g_dynamic_registry{};

bool has_local_occupied() noexcept
{
    std::lock_guard<std::recursive_mutex> lock(g_local_instance_mutex);
    for (bool used : g_local_occupied) {
        if (used) {
            return true;
        }
    }
    return false;
}

struct LoadedLibSearch {
    char path[4096]{};
    bool found = false;
};

int match_instances_phdr(struct dl_phdr_info* info, size_t, void* data) noexcept
{
    if (info == nullptr || info->dlpi_name == nullptr || info->dlpi_name[0] == '\0') {
        return 0;
    }
    const char* name = info->dlpi_name;
    const size_t len = std::strlen(name);
    constexpr const char kLibName[] = "libdeepep_instances.so";
    constexpr size_t kLibNameLen = sizeof(kLibName) - 1;
    const bool matches = (len == kLibNameLen && std::strcmp(name, kLibName) == 0) ||
                         (len > kLibNameLen && name[len - kLibNameLen - 1] == '/' &&
                          std::strcmp(name + (len - kLibNameLen), kLibName) == 0);
    if (matches) {
        auto* search = static_cast<LoadedLibSearch*>(data);
        if (len < sizeof(search->path)) {
            std::memcpy(search->path, name, len + 1);
            search->found = true;
        }
        return 1;
    }
    return 0;
}

void* find_loaded_instances_handle() noexcept
{
    if (void* handle = dlopen("libdeepep_instances.so", RTLD_NOLOAD | RTLD_LAZY | RTLD_LOCAL)) {
        return handle;
    }
    LoadedLibSearch search{};
    (void)dl_iterate_phdr(&match_instances_phdr, &search);
    if (search.found) {
        return dlopen(search.path, RTLD_NOLOAD | RTLD_LAZY | RTLD_LOCAL);
    }
    return nullptr;
}

DynamicInstanceRegistry resolve_dynamic_registry() noexcept
{
    std::lock_guard<std::mutex> lk(g_dynamic_registry_mu);
    if (g_dynamic_registry.resolved) {
        return g_dynamic_registry;
    }
    DynamicInstanceRegistry out{};
    // Probe already-loaded libdeepep_instances.so even when opened with RTLD_LOCAL
    // by full path or via deep_ep._C; fall back to RTLD_DEFAULT for globally
    // preloaded builds.
    void* handle = find_loaded_instances_handle();
    auto lookup = [handle](const char* name) -> void* {
        if (handle != nullptr) {
            if (void* sym = dlsym(handle, name)) {
                return sym;
            }
        }
        return dlsym(RTLD_DEFAULT, name);
    };
    out.mutex_fn = reinterpret_cast<MutexFn>(lookup("deepep_instance_mutex"));
    out.free_mask_fn = reinterpret_cast<FreeMaskFn>(lookup("deepep_free_instance_mask"));
    out.reserve_fn = reinterpret_cast<ReserveIndepFn>(lookup("deepep_reserve_independent_instance"));
    out.reserve_id_fn = reinterpret_cast<ReserveIndepIdFn>(lookup("deepep_reserve_independent_instance_id"));
    out.mark_frozen_fn = reinterpret_cast<MarkFrozenFn>(lookup("deepep_mark_shmem_qp_frozen"));
    out.release_fn = reinterpret_cast<ReleaseFn>(lookup("deepep_release_instance"));
    out.any_symbol = (out.mutex_fn != nullptr || out.free_mask_fn != nullptr || out.reserve_fn != nullptr ||
                      out.reserve_id_fn != nullptr || out.mark_frozen_fn != nullptr || out.release_fn != nullptr);
    out.resolved = (out.mutex_fn != nullptr && out.free_mask_fn != nullptr && out.reserve_fn != nullptr &&
                    out.reserve_id_fn != nullptr && out.mark_frozen_fn != nullptr && out.release_fn != nullptr);
    if (out.resolved) {
        out.dl_handle = handle;
        g_dynamic_registry = out;
    } else if (handle != nullptr) {
        dlclose(handle);
    }
    return out;
}

void require_consistent_dynamic_registry(const DynamicInstanceRegistry& registry)
{
    if (registry.any_symbol && !registry.resolved) {
        throw std::runtime_error("Incomplete or mismatched DeepEP instance registry symbols (libdeepep_instances.so)");
    }
    if (registry.resolved && has_local_occupied()) {
        throw std::runtime_error(
            "DeepEP instance registry (libdeepep_instances.so) was loaded while standalone Engram SHMEM instances "
            "were active; destroy active standalone instances before sharing the registry");
    }
}

std::recursive_mutex& instance_mutex() noexcept
{
    if (has_local_occupied()) {
        return g_local_instance_mutex;
    }
    const auto registry = resolve_dynamic_registry();
    return registry.resolved ? *registry.mutex_fn() : g_local_instance_mutex;
}

void free_instance_mask(uint64_t* out_lo, uint64_t* out_hi)
{
    const auto registry = resolve_dynamic_registry();
    require_consistent_dynamic_registry(registry);
    if (registry.resolved) {
        registry.free_mask_fn(out_lo, out_hi);
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(g_local_instance_mutex);
    uint64_t lo = 0;
    uint64_t hi = 0;
    for (uint32_t id = 0; id < 64; ++id) {
        if (!g_local_occupied[id]) lo |= (uint64_t{1} << id);
    }
    for (uint32_t id = 64; id < 128; ++id) {
        if (!g_local_occupied[id]) hi |= (uint64_t{1} << (id - 64));
    }
    if (out_lo != nullptr) *out_lo = lo;
    if (out_hi != nullptr) *out_hi = hi;
}

uint32_t reserve_independent_instance(int32_t requested_id)
{
    const auto registry = resolve_dynamic_registry();
    require_consistent_dynamic_registry(registry);
    if (registry.resolved) {
        if (requested_id >= 0) {
            return registry.reserve_id_fn(static_cast<uint32_t>(requested_id));
        }
        return registry.reserve_fn();
    }
    std::lock_guard<std::recursive_mutex> lock(g_local_instance_mutex);
    bool any = false;
    for (bool used : g_local_occupied) {
        if (used) {
            any = true;
            break;
        }
    }
    if (!any && aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
        throw std::runtime_error("SHMEM is owned outside DeepEP");
    }
    if (requested_id >= 0) {
        const uint32_t id = static_cast<uint32_t>(requested_id);
        if (id >= g_local_occupied.size()) {
            throw std::invalid_argument("Requested SHMEM instance ID out of range");
        }
        if (g_local_occupied[id]) {
            throw std::runtime_error("Requested SHMEM instance ID is already in use");
        }
        g_local_occupied[id] = true;
        return id;
    }
    for (size_t rev = g_local_occupied.size(); rev > 0; --rev) {
        const uint32_t id = static_cast<uint32_t>(rev - 1);
        if (!g_local_occupied[id]) {
            g_local_occupied[id] = true;
            return id;
        }
    }
    throw std::runtime_error("All DeepEP SHMEM instance IDs are in use");
}

void mark_shmem_qp_frozen()
{
    const auto registry = resolve_dynamic_registry();
    require_consistent_dynamic_registry(registry);
    if (registry.resolved) {
        registry.mark_frozen_fn();
    }
}

void release_instance(uint32_t id)
{
    {
        std::lock_guard<std::recursive_mutex> lock(g_local_instance_mutex);
        if (id < g_local_occupied.size() && g_local_occupied[id]) {
            g_local_occupied[id] = false;
            return;
        }
    }
    const auto registry = resolve_dynamic_registry();
    require_consistent_dynamic_registry(registry);
    if (registry.resolved) {
        registry.release_fn(id);
        return;
    }
    throw std::runtime_error("Invalid SHMEM instance release");
}

#endif

struct Huge1gBacking {
    int32_t user_dev_id = 0;
    aclrtDrvMemHandle handle = nullptr;
    void* source = nullptr;
    uint64_t bytes = 0;
    bool mapped = false;
};

int32_t release_huge1g_backing(Huge1gBacking* backing, bool preserve_last_error = false) noexcept
{
    if (backing == nullptr) {
        return 0;
    }
    int32_t first_err = 0;
    char err_buf[256] = {};
    auto record_err = [&](int32_t code, const char* fmt, int64_t arg0) noexcept {
        if (first_err == 0) {
            first_err = code;
            (void)std::snprintf(err_buf, sizeof(err_buf), fmt, static_cast<long long>(arg0));
        }
    };

    const aclError dev_rc = aclrtSetDevice(backing->user_dev_id);
    if (dev_rc != ACL_SUCCESS) {
        record_err(-60, "aclrtSetDevice failed during 1 GiB backing release: %lld", static_cast<int64_t>(dev_rc));
        if (!preserve_last_error) {
            (void)std::snprintf(g_last_error, sizeof(g_last_error), "%s", err_buf);
        }
        return first_err;
    }

    if (backing->mapped && backing->source != nullptr) {
        const aclError rc = aclrtUnmapMem(backing->source);
        if (rc != ACL_SUCCESS) {
            record_err(-61, "aclrtUnmapMem failed: %lld", static_cast<int64_t>(rc));
        } else {
            backing->mapped = false;
        }
    }
    if (!backing->mapped && backing->source != nullptr) {
        const aclError rc = aclrtReleaseMemAddress(backing->source);
        if (rc != ACL_SUCCESS) {
            record_err(-62, "aclrtReleaseMemAddress failed: %lld", static_cast<int64_t>(rc));
        } else {
            backing->source = nullptr;
        }
    }
    if (!backing->mapped && backing->source == nullptr && backing->handle != nullptr) {
        const aclError rc = aclrtFreePhysical(backing->handle);
        if (rc != ACL_SUCCESS) {
            record_err(-63, "aclrtFreePhysical failed: %lld", static_cast<int64_t>(rc));
        } else {
            backing->handle = nullptr;
        }
    }

    if (first_err == 0) {
        delete backing;
        return 0;
    }
    if (!preserve_last_error && err_buf[0] != '\0') {
        (void)std::snprintf(g_last_error, sizeof(g_last_error), "%s", err_buf);
    }
    return first_err;
}

struct UbMemDomainCtx {
    int32_t user_dev_id = 0;
    uint64_t buf_bytes = 0;
    int32_t scaleup_rank = 0;
    int32_t num_scaleup_ranks = 1;
    bool single_rank = true;

    void* local_buf = nullptr;
    bool owns_acl_buf = false;
    bool used_shmem_alloc = false;
    bool used_huge1g_buffer = false;

    uint32_t instance_id = 0;
    bool instance_reserved = false;
    bool shmem_initialized = false;
    bool shmem_init_failed = false;
    Huge1gBacking* huge_backing = nullptr;

    std::vector<uint64_t> host_peer_ptrs;
    void* dev_peer_ptrs = nullptr;
    void* dev_error_status = nullptr;
};

int32_t cleanup_ctx(UbMemDomainCtx* ctx, bool preserve_last_error = false, bool collective = true) noexcept
{
    if (ctx == nullptr) {
        return 0;
    }
    int32_t first_err = 0;
    char err_buf[256] = {};

    auto record_err = [&](int32_t code, const char* fmt, int64_t arg0 = 0, int64_t arg1 = 0) noexcept {
        if (first_err == 0) {
            first_err = code;
            (void)std::snprintf(err_buf, sizeof(err_buf), fmt, static_cast<long long>(arg0),
                                static_cast<long long>(arg1));
        }
    };

    auto store_last_error = [&]() noexcept {
        if (!preserve_last_error && err_buf[0] != '\0') {
            (void)std::snprintf(g_last_error, sizeof(g_last_error), "%s", err_buf);
        }
    };

    const bool needs_device = ctx->shmem_initialized || ctx->shmem_init_failed || ctx->huge_backing != nullptr ||
                              (ctx->owns_acl_buf && ctx->local_buf != nullptr) || ctx->dev_peer_ptrs != nullptr ||
                              ctx->dev_error_status != nullptr;
    if (needs_device) {
        const aclError dev_rc = aclrtSetDevice(ctx->user_dev_id);
        if (dev_rc != ACL_SUCCESS) {
            record_err(-50, "aclrtSetDevice(%lld) failed during cleanup: %lld", ctx->user_dev_id,
                       static_cast<int64_t>(dev_rc));
            store_last_error();
            return first_err;
        }
    }

    if (ctx->shmem_initialized || ctx->shmem_init_failed || ctx->instance_reserved || ctx->huge_backing != nullptr) {
        std::lock_guard<std::recursive_mutex> lock(instance_mutex());
        if (ctx->shmem_init_failed) {
            // Mirror deepep::finish_failed_init: a failed non-zero instance may
            // already have been removed by the SDK; only SHM_CREATED permits
            // local finalize rollback.
            const int sel_rc = aclshmemx_instance_ctx_set(ctx->instance_id);
            if (ctx->instance_id != 0 && sel_rc == ACLSHMEM_INNER_ERROR) {
                ctx->shmem_init_failed = false;
            } else if (sel_rc != 0) {
                record_err(-51, "aclshmemx_instance_ctx_set(%lld) failed during init rollback: %lld", ctx->instance_id,
                           static_cast<int64_t>(sel_rc));
            } else {
                const int status = aclshmemx_init_status();
                if (status == ACLSHMEM_STATUS_NOT_INITIALIZED) {
                    ctx->shmem_init_failed = false;
                } else if (status == ACLSHMEM_STATUS_SHM_CREATED) {
                    const int fin_rc = aclshmemx_finalize(ctx->instance_id);
                    if (fin_rc != 0) {
                        record_err(-52, "aclshmemx_finalize(%lld) failed during init rollback: %lld", ctx->instance_id,
                                   static_cast<int64_t>(fin_rc));
                    } else {
                        ctx->shmem_init_failed = false;
                    }
                } else {
                    record_err(-52, "Unexpected SHMEM status %lld during init rollback of instance %lld",
                               static_cast<int64_t>(status), ctx->instance_id);
                }
            }
        }
        if (ctx->shmem_initialized) {
            const int sel_rc = aclshmemx_instance_ctx_set(ctx->instance_id);
            if (sel_rc != 0) {
                record_err(-51, "aclshmemx_instance_ctx_set(%lld) failed during cleanup: %lld", ctx->instance_id,
                           static_cast<int64_t>(sel_rc));
            } else if (collective) {
                if (ctx->used_shmem_alloc && ctx->local_buf != nullptr) {
                    aclshmem_free(ctx->local_buf);
                    ctx->local_buf = nullptr;
                    ctx->used_shmem_alloc = false;
                }
                const int fin_rc = aclshmemx_finalize(ctx->instance_id);
                if (fin_rc != 0) {
                    record_err(-52, "aclshmemx_finalize(%lld) failed: %lld", ctx->instance_id,
                               static_cast<int64_t>(fin_rc));
                } else {
                    ctx->shmem_initialized = false;
                    ctx->local_buf = nullptr;
                    ctx->used_shmem_alloc = false;
                }
            } else {
                // Local abort MUST NOT call aclshmem_free(), which executes a
                // collective control barrier and would deadlock when peers are
                // not entering aclshmem_free() together. aclshmemx_abort()
                // tears down the symmetric heap and instance locally.
                const int abort_rc = aclshmemx_abort();
                if (abort_rc != 0) {
                    record_err(-52, "aclshmemx_abort(%lld) failed: %lld", ctx->instance_id,
                               static_cast<int64_t>(abort_rc));
                } else {
                    ctx->shmem_initialized = false;
                    ctx->local_buf = nullptr;
                    ctx->used_shmem_alloc = false;
                }
            }
        }
        if (!ctx->shmem_initialized && !ctx->shmem_init_failed && ctx->huge_backing != nullptr) {
            const int32_t huge_rc = release_huge1g_backing(ctx->huge_backing, /*preserve_last_error=*/true);
            if (huge_rc != 0) {
                record_err(-53, "release_huge1g_backing failed during cleanup: %lld", huge_rc);
            } else {
                ctx->huge_backing = nullptr;
            }
        }
        if (!ctx->shmem_initialized && !ctx->shmem_init_failed && ctx->huge_backing == nullptr &&
            ctx->instance_reserved) {
            try {
                release_instance(ctx->instance_id);
                ctx->instance_reserved = false;
            } catch (...) {
                record_err(-55, "release_instance(%lld) failed during cleanup", ctx->instance_id);
            }
        }
    }

    if (ctx->owns_acl_buf && ctx->local_buf != nullptr) {
        const aclError arc = aclrtFree(ctx->local_buf);
        if (arc != ACL_SUCCESS) {
            record_err(-54, "aclrtFree(local_buf) failed: %lld", static_cast<int64_t>(arc));
        } else {
            ctx->local_buf = nullptr;
            ctx->owns_acl_buf = false;
        }
    }
    if (ctx->dev_peer_ptrs != nullptr) {
        const aclError arc = aclrtFree(ctx->dev_peer_ptrs);
        if (arc != ACL_SUCCESS) {
            record_err(-54, "aclrtFree(dev_peer_ptrs) failed: %lld", static_cast<int64_t>(arc));
        } else {
            ctx->dev_peer_ptrs = nullptr;
        }
    }
    if (ctx->dev_error_status != nullptr) {
        const aclError arc = aclrtFree(ctx->dev_error_status);
        if (arc != ACL_SUCCESS) {
            record_err(-54, "aclrtFree(dev_error_status) failed: %lld", static_cast<int64_t>(arc));
        } else {
            ctx->dev_error_status = nullptr;
        }
    }

    if (first_err == 0) {
        delete ctx;
        return 0;
    }
    store_last_error();
    return first_err;
}

struct CtxGuard {
    UbMemDomainCtx* ptr = nullptr;
    void** out_retained_ctx = nullptr;
    explicit CtxGuard(UbMemDomainCtx* p, void** out_ctx = nullptr) noexcept : ptr(p), out_retained_ctx(out_ctx) {}
    ~CtxGuard() noexcept
    {
        if (ptr != nullptr) {
            const int32_t crc = cleanup_ctx(ptr, /*preserve_last_error=*/true, /*collective=*/false);
            if (crc != 0 && out_retained_ctx != nullptr) {
                *out_retained_ctx = ptr;
            }
            ptr = nullptr;
        }
    }
    UbMemDomainCtx* release() noexcept
    {
        auto* p = ptr;
        ptr = nullptr;
        return p;
    }
};

template <typename Fn>
int32_t run_c_api(Fn&& fn) noexcept
{
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return set_error("Host memory allocation failed inside ubmem_runtime", -100);
    } catch (const std::exception& e) {
        (void)std::snprintf(g_last_error, sizeof(g_last_error), "Unhandled C++ exception in ubmem_runtime: %s",
                            e.what() != nullptr ? e.what() : "unknown");
        return -101;
    } catch (...) {
        return set_error("Unknown C++ exception in ubmem_runtime", -102);
    }
}

int32_t upload_peer_ptrs_and_error_status(UbMemDomainCtx* ctx, uint64_t* out_peer_ptrs)
{
    const size_t bytes = ctx->host_peer_ptrs.size() * sizeof(uint64_t);
    aclError arc = aclrtMalloc(&ctx->dev_peer_ptrs, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (arc != ACL_SUCCESS || ctx->dev_peer_ptrs == nullptr) {
        return set_error("aclrtMalloc(dev_peer_ptrs) failed: " + std::to_string(arc), -14);
    }
    arc = aclrtMemcpy(ctx->dev_peer_ptrs, bytes, ctx->host_peer_ptrs.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (arc != ACL_SUCCESS) {
        return set_error("aclrtMemcpy(dev_peer_ptrs) failed: " + std::to_string(arc), -15);
    }
    arc = aclrtMalloc(&ctx->dev_error_status, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    if (arc != ACL_SUCCESS || ctx->dev_error_status == nullptr) {
        return set_error("aclrtMalloc(dev_error_status) failed: " + std::to_string(arc), -16);
    }
    arc = aclrtMemset(ctx->dev_error_status, sizeof(int32_t), 0, sizeof(int32_t));
    if (arc != ACL_SUCCESS) {
        return set_error("aclrtMemset(dev_error_status) failed: " + std::to_string(arc), -17);
    }
    if (out_peer_ptrs != nullptr) {
        std::memcpy(out_peer_ptrs, ctx->host_peer_ptrs.data(), bytes);
    }
    return 0;
}

}  // namespace

extern "C" {

const char* deepep_ubmem_last_error() noexcept
{
    return g_last_error;
}

uint32_t deepep_ubmem_unique_id_size() noexcept
{
    return static_cast<uint32_t>(sizeof(aclshmemx_uniqueid_t));
}

int32_t deepep_ubmem_free_instance_mask(uint64_t* out_lo, uint64_t* out_hi)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (out_lo == nullptr || out_hi == nullptr) {
            return set_error("out_lo and out_hi must not be null", -2);
        }
        free_instance_mask(out_lo, out_hi);
        return 0;
    });
}

int32_t deepep_ubmem_reserve_instance_id(int32_t requested_instance_id)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (requested_instance_id < 0 || requested_instance_id >= 128) {
            return set_error("requested_instance_id must be in [0, 127]", -2);
        }
        std::lock_guard<std::recursive_mutex> lock(instance_mutex());
        const size_t idx = static_cast<size_t>(requested_instance_id);
        if (g_prereserved_engram_ids[idx]) {
            return set_error(
                "Requested SHMEM instance ID " + std::to_string(requested_instance_id) + " is already in use",
                kRcInstanceIdConflict);
        }
        try {
            (void)reserve_independent_instance(requested_instance_id);
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what() != nullptr ? e.what() : "SHMEM instance reservation failed";
            if (msg.find("already in use") != std::string::npos) {
                return set_error(msg, kRcInstanceIdConflict);
            }
            return set_error(msg, -29);
        }
        g_prereserved_engram_ids[idx] = true;
        return 0;
    });
}

int32_t deepep_ubmem_release_instance_id(int32_t instance_id)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (instance_id < 0 || instance_id >= 128) {
            return set_error("instance_id must be in [0, 127]", -2);
        }
        std::lock_guard<std::recursive_mutex> lock(instance_mutex());
        const size_t idx = static_cast<size_t>(instance_id);
        if (!g_prereserved_engram_ids[idx]) {
            return 0;
        }
        release_instance(static_cast<uint32_t>(instance_id));
        g_prereserved_engram_ids[idx] = false;
        return 0;
    });
}

int32_t deepep_ubmem_get_unique_id(uint8_t* out_uid, uint32_t* inout_len)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        constexpr uint32_t kUidSize = static_cast<uint32_t>(sizeof(aclshmemx_uniqueid_t));
        if (inout_len == nullptr) {
            return set_error("inout_len must not be null", -2);
        }
        if (out_uid == nullptr || *inout_len < kUidSize) {
            *inout_len = kUidSize;
            return 1;
        }
        std::lock_guard<std::recursive_mutex> lock(instance_mutex());
        aclshmemx_uniqueid_t uid{};
        const int rc = aclshmemx_get_uniqueid(&uid);
        if (rc != 0) {
            return set_error("aclshmemx_get_uniqueid failed: " + std::to_string(rc), -20);
        }
        std::memcpy(out_uid, &uid, sizeof(uid));
        *inout_len = kUidSize;
        return 0;
    });
}

int32_t deepep_ubmem_get_device_info(int32_t user_dev_id, int32_t* out_vec_cores, int32_t* out_cube_cores,
                                     int64_t* out_ub_bytes, int32_t* out_npu_arch)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        const uint32_t dev = static_cast<uint32_t>(user_dev_id);
        int64_t vec_cores = 0;
        int64_t cube_cores = 0;
        int64_t ub_bytes = 0;
        int64_t npu_arch = 0;

        aclError rc = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vec_cores);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtGetDeviceInfo(VECTOR_CORE_NUM) failed: " + std::to_string(rc), -1);
        }
        rc = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube_cores);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtGetDeviceInfo(CUBE_CORE_NUM) failed: " + std::to_string(rc), -1);
        }
        rc = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &ub_bytes);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtGetDeviceInfo(UBUF_PER_VECTOR_CORE) failed: " + std::to_string(rc), -1);
        }
        rc = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_NPU_ARCH, &npu_arch);
        if (rc != ACL_SUCCESS) {
            npu_arch = 0;
        }

        if (out_vec_cores != nullptr) {
            *out_vec_cores = static_cast<int32_t>(vec_cores);
        }
        if (out_cube_cores != nullptr) {
            *out_cube_cores = static_cast<int32_t>(cube_cores);
        }
        if (out_ub_bytes != nullptr) {
            *out_ub_bytes = ub_bytes;
        }
        if (out_npu_arch != nullptr) {
            *out_npu_arch = static_cast<int32_t>(npu_arch);
        }
        return 0;
    });
}

int32_t deepep_ubmem_get_topology_attrs(int32_t user_dev_id, int64_t* out_super_pod_id, int64_t* out_server_id,
                                        int64_t* out_form_factor)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        const uint32_t dev = static_cast<uint32_t>(user_dev_id);
        int64_t super_pod_id = -1;
        int64_t server_id = -1;
        int64_t form_factor = -1;

        int64_t val = 0;
        if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_SUPER_POD_ID, &val) == ACL_SUCCESS) {
            super_pod_id = val;
        }
        if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_SUPER_POD_SERVER_ID, &val) == ACL_SUCCESS) {
            server_id = val;
        }
        if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_DEVICE_FORM_FACTOR, &val) == ACL_SUCCESS) {
            form_factor = val;
        }

        if (out_super_pod_id != nullptr) {
            *out_super_pod_id = super_pod_id;
        }
        if (out_server_id != nullptr) {
            *out_server_id = server_id;
        }
        if (out_form_factor != nullptr) {
            *out_form_factor = form_factor;
        }
        return 0;
    });
}

int32_t deepep_ubmem_alloc_huge1g_backing(int32_t user_dev_id, uint64_t num_bytes, void** out_backing)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (num_bytes == 0 || out_backing == nullptr) {
            return set_error("deepep_ubmem_alloc_huge1g_backing requires num_bytes > 0 and non-null out_backing", -2);
        }
        *out_backing = nullptr;
        if (num_bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - (kHuge1gPageBytes - 1)) {
            return set_error("1 GiB huge-page size overflows during alignment", -2);
        }

        aclError rc = aclrtSetDevice(user_dev_id);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtSetDevice failed: " + std::to_string(rc), -6);
        }

        aclrtPhysicalMemProp prop{};
        prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
        prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
        prop.memAttr = ACL_HBM_MEM_HUGE1G;
        prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = user_dev_id;
        prop.reserve = 0;

        size_t granularity = 0;
        rc = aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity);
        if (rc != ACL_SUCCESS || granularity != kHuge1gPageBytes) {
            return set_error("ACL_HBM_MEM_HUGE1G granularity check failed (rc=" + std::to_string(rc) +
                                 ", granularity=" + std::to_string(granularity) + ")",
                             kRcHuge1gUnsupported);
        }

        const uint64_t huge_bytes = ((num_bytes + kHuge1gPageBytes - 1) / kHuge1gPageBytes) * kHuge1gPageBytes;
        auto* backing = new Huge1gBacking();
        backing->user_dev_id = user_dev_id;
        backing->bytes = huge_bytes;

        rc = aclrtMallocPhysical(&backing->handle, static_cast<size_t>(huge_bytes), &prop, 0);
        if (rc != ACL_SUCCESS || backing->handle == nullptr) {
            delete backing;
            return set_error("aclrtMallocPhysical(HUGE1G) failed: " + std::to_string(rc), -6);
        }
        rc = aclrtReserveMemAddress(&backing->source, static_cast<size_t>(huge_bytes), 0, nullptr, 0);
        if (rc != ACL_SUCCESS || backing->source == nullptr) {
            const int32_t rel_rc = release_huge1g_backing(backing, /*preserve_last_error=*/true);
            if (rel_rc != 0) {
                *out_backing = backing;
            }
            return set_error("aclrtReserveMemAddress(HUGE1G) failed: " + std::to_string(rc), -6);
        }
        rc = aclrtMapMem(backing->source, static_cast<size_t>(huge_bytes), 0, backing->handle, 0);
        if (rc != ACL_SUCCESS) {
            const int32_t rel_rc = release_huge1g_backing(backing, /*preserve_last_error=*/true);
            if (rel_rc != 0) {
                *out_backing = backing;
            }
            return set_error("aclrtMapMem(HUGE1G) failed: " + std::to_string(rc), -6);
        }
        backing->mapped = true;

        aclrtMemAccessDesc access{};
        access.flags = ACL_RT_MEM_ACCESS_FLAGS_READWRITE;
        access.location = prop.location;
        rc = aclrtMemSetAccess(backing->source, static_cast<size_t>(huge_bytes), &access, 1);
        if (rc != ACL_SUCCESS) {
            const int32_t rel_rc = release_huge1g_backing(backing, /*preserve_last_error=*/true);
            if (rel_rc != 0) {
                *out_backing = backing;
            }
            return set_error("aclrtMemSetAccess(HUGE1G) failed: " + std::to_string(rc), -6);
        }

        *out_backing = backing;
        return 0;
    });
}

int32_t deepep_ubmem_free_huge1g_backing_ref(void** backing_slot)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (backing_slot == nullptr || *backing_slot == nullptr) {
            return 0;
        }
        auto* backing = static_cast<Huge1gBacking*>(*backing_slot);
        const int32_t rc = release_huge1g_backing(backing, /*preserve_last_error=*/false);
        if (rc == 0) {
            *backing_slot = nullptr;
        }
        return rc;
    });
}

int32_t deepep_ubmem_create_domain(int32_t user_dev_id, uint64_t num_bytes, int32_t scaleup_rank,
                                   int32_t num_scaleup_ranks, const uint8_t* uid_bytes, uint32_t uid_len,
                                   int32_t prefer_huge1g, void** inout_huge1g_backing, int32_t timeout_secs,
                                   int32_t requested_instance_id, uint64_t* out_base_ptr, uint64_t* out_peer_ptrs,
                                   int32_t* out_used_huge1g, int32_t* out_instance_id, void** out_ctx)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (num_bytes == 0 || num_scaleup_ranks < 1 || num_scaleup_ranks > kMaxScaleupRanks || scaleup_rank < 0 ||
            scaleup_rank >= num_scaleup_ranks || timeout_secs <= 0 || out_base_ptr == nullptr ||
            out_peer_ptrs == nullptr || out_ctx == nullptr) {
            return set_error("Invalid arguments to deepep_ubmem_create_domain", -2);
        }
        if (num_scaleup_ranks > 1) {
            if (uid_bytes == nullptr || uid_len != sizeof(aclshmemx_uniqueid_t)) {
                return set_error("Multi-rank SHMEM UBMEM domain requires a valid aclshmemx_uniqueid_t", -2);
            }
            if (num_bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return set_error("SHMEM UBMEM domain size exceeds int64 range", -2);
            }
            if (inout_huge1g_backing != nullptr && *inout_huge1g_backing != nullptr) {
                const auto* candidate = static_cast<const Huge1gBacking*>(*inout_huge1g_backing);
                if (candidate->user_dev_id != user_dev_id || candidate->bytes < num_bytes ||
                    candidate->handle == nullptr || candidate->source == nullptr || !candidate->mapped) {
                    return set_error("Invalid 1 GiB UBMEM backing for requested device or size", -2);
                }
            }
        }
        *out_ctx = nullptr;
        *out_base_ptr = 0;
        if (out_used_huge1g != nullptr) {
            *out_used_huge1g = 0;
        }
        if (out_instance_id != nullptr) {
            *out_instance_id = -1;
        }

        CtxGuard guard(new UbMemDomainCtx(), out_ctx);
        auto* ctx = guard.ptr;
        ctx->user_dev_id = user_dev_id;
        ctx->buf_bytes = num_bytes;
        ctx->scaleup_rank = scaleup_rank;
        ctx->num_scaleup_ranks = num_scaleup_ranks;
        ctx->single_rank = (num_scaleup_ranks == 1);

        // Transfer ownership of any pre-reserved multi-rank instance ID into
        // CtxGuard immediately so any subsequent error (including aclrtSetDevice
        // or aclrtGetCurrentContext failure) releases the slot deterministically.
        if (!ctx->single_rank && requested_instance_id >= 0 && requested_instance_id < 128) {
            std::lock_guard<std::recursive_mutex> lock(instance_mutex());
            const size_t idx = static_cast<size_t>(requested_instance_id);
            if (g_prereserved_engram_ids[idx]) {
                g_prereserved_engram_ids[idx] = false;
                ctx->instance_id = static_cast<uint32_t>(requested_instance_id);
                ctx->instance_reserved = true;
            }
        }

        aclError arc = aclrtSetDevice(user_dev_id);
        if (arc != ACL_SUCCESS) {
            return set_error("aclrtSetDevice(" + std::to_string(user_dev_id) + ") failed: " + std::to_string(arc), -6);
        }

        if (ctx->single_rank) {
            void* ptr = nullptr;
            int32_t used_1g = 0;
            bool allocated = false;
            if (prefer_huge1g != 0) {
                arc = aclrtMalloc(&ptr, static_cast<size_t>(num_bytes), ACL_MEM_MALLOC_HUGE1G_ONLY);
                if (arc == ACL_SUCCESS && ptr != nullptr) {
                    used_1g = 1;
                    allocated = true;
                } else {
                    ptr = nullptr;
                }
            }
            if (!allocated) {
                arc = aclrtMalloc(&ptr, static_cast<size_t>(num_bytes), ACL_MEM_MALLOC_HUGE_FIRST);
                if (arc != ACL_SUCCESS || ptr == nullptr) {
                    return set_error("aclrtMalloc(" + std::to_string(num_bytes) + ") failed: " + std::to_string(arc),
                                     -6);
                }
            }
            ctx->local_buf = ptr;
            ctx->owns_acl_buf = true;
            if ((reinterpret_cast<uintptr_t>(ptr) & 31U) != 0U) {
                return set_error("aclrtMalloc returned pointer not 32-byte aligned", -6);
            }
            arc = aclrtMemset(ptr, static_cast<size_t>(num_bytes), 0, static_cast<size_t>(num_bytes));
            if (arc != ACL_SUCCESS) {
                return set_error("aclrtMemset failed: " + std::to_string(arc), -7);
            }
            ctx->host_peer_ptrs = {reinterpret_cast<uint64_t>(ptr)};
            const int32_t up_rc = upload_peer_ptrs_and_error_status(ctx, out_peer_ptrs);
            if (up_rc != 0) {
                return up_rc;
            }
            *out_base_ptr = reinterpret_cast<uint64_t>(ptr);
            if (out_used_huge1g != nullptr) {
                *out_used_huge1g = used_1g;
            }
            *out_ctx = guard.release();
            return 0;
        }

        aclrtContext acl_ctx = nullptr;
        arc = aclrtGetCurrentContext(&acl_ctx);
        if (arc != ACL_SUCCESS || acl_ctx == nullptr) {
            return set_error("Initialize the framework NPU context before creating an EngramBuffer", -6);
        }

        Huge1gBacking* huge_backing = nullptr;
        if (inout_huge1g_backing != nullptr && *inout_huge1g_backing != nullptr) {
            huge_backing = static_cast<Huge1gBacking*>(*inout_huge1g_backing);
            ctx->huge_backing = huge_backing;
            *inout_huge1g_backing = nullptr;
        }

        {
            std::lock_guard<std::recursive_mutex> lock(instance_mutex());
            if (!ctx->instance_reserved) {
                ctx->instance_id = reserve_independent_instance(requested_instance_id);
                ctx->instance_reserved = true;
            }

            aclshmemx_init_attr_t attr{};
            aclshmemx_uniqueid_t uid{};
            std::memcpy(&uid, uid_bytes, sizeof(uid));

            const int64_t local_mem_size = (huge_backing != nullptr) ? 0 : static_cast<int64_t>(num_bytes);
            int src = aclshmemx_set_attr_uniqueid_args(scaleup_rank, num_scaleup_ranks, local_mem_size, &uid, &attr);
            if (src != 0) {
                return set_error("aclshmemx_set_attr_uniqueid_args failed: " + std::to_string(src), -21);
            }
            // Populate optional/multi-instance fields after UID args setup without
            // overwriting option_attr.version set by default member initialization.
            attr.ip_port[0] = '\0';
            attr.instance_id = ctx->instance_id;
            attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
            attr.option_attr.shm_init_timeout = static_cast<unsigned>(timeout_secs);
            attr.option_attr.shm_create_timeout = static_cast<unsigned>(timeout_secs);
            attr.option_attr.control_operation_timeout = static_cast<unsigned>(timeout_secs);
            // Inherit any already-frozen process-level UDMA/sync settings so
            // EngramBuffer coexists cleanly with ElasticBuffer / Direct / MegaMoE.
            attr.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DEFAULT;
            attr.runtime_config.sync_timeout_us = 0;

            auto mark_if_rollback_needed = [&]() noexcept -> bool {
                const int sel_rc = aclshmemx_instance_ctx_set(ctx->instance_id);
                if (ctx->instance_id != 0 && sel_rc == ACLSHMEM_INNER_ERROR) {
                    return false;
                }
                if (sel_rc != 0 || aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
                    ctx->shmem_init_failed = true;
                    return true;
                }
                return false;
            };

            if (huge_backing != nullptr) {
                aclshmemx_buffer_optional_attr_t optional_attr{};
                optional_attr.mem_handle = huge_backing->handle;
                aclshmemx_buffer_desc_t descriptor{};
                descriptor.addr = huge_backing->source;
                descriptor.size = huge_backing->bytes;
                descriptor.optional_attr = &optional_attr;

                const int init_rc =
                    aclshmemx_init_attr_with_buffers(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr, &descriptor, 1);
                if (init_rc != 0) {
                    const bool needs_rollback = mark_if_rollback_needed();
                    if (init_rc == ACLSHMEM_NOT_SUPPORTED && !needs_rollback) {
                        return set_error("aclshmemx_init_attr_with_buffers(1G) not supported by active SHMEM SDK",
                                         kRcHuge1gUnsupported);
                    }
                    return set_error("aclshmemx_init_attr_with_buffers failed: " + std::to_string(init_rc), -22);
                }
                ctx->shmem_initialized = true;
                mark_shmem_qp_frozen();
                ctx->used_huge1g_buffer = true;
                ctx->local_buf = aclshmemx_get_buffer_ptr(huge_backing->source);
                if (ctx->local_buf == nullptr) {
                    return set_error("aclshmemx_get_buffer_ptr returned nullptr for 1 GiB UBMEM workspace", -23);
                }
            } else {
                const int init_rc = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
                if (init_rc != 0) {
                    (void)mark_if_rollback_needed();
                    return set_error("aclshmemx_init_attr(MTE) failed: " + std::to_string(init_rc), -22);
                }
                ctx->shmem_initialized = true;
                mark_shmem_qp_frozen();
                ctx->local_buf = aclshmem_align(512U, static_cast<size_t>(num_bytes));
                if (ctx->local_buf == nullptr) {
                    return set_error("aclshmem_align(" + std::to_string(num_bytes) + ") returned nullptr", -23);
                }
                ctx->used_shmem_alloc = true;
            }

            if ((reinterpret_cast<uintptr_t>(ctx->local_buf) & 31U) != 0U) {
                return set_error("SHMEM workspace pointer is not 32-byte aligned", -24);
            }
            arc = aclrtMemset(ctx->local_buf, static_cast<size_t>(num_bytes), 0, static_cast<size_t>(num_bytes));
            if (arc != ACL_SUCCESS) {
                return set_error("aclrtMemset(SHMEM workspace) failed: " + std::to_string(arc), -7);
            }

            // Same-domain MTE reachability is a precondition of the Scale-Up
            // domain; rely solely on public aclshmem_ptr() without reading
            // non-public SHMEM state symbols.
            ctx->host_peer_ptrs.assign(static_cast<size_t>(num_scaleup_ranks), 0U);
            for (int32_t peer = 0; peer < num_scaleup_ranks; ++peer) {
                void* remote_ptr = aclshmem_ptr(ctx->local_buf, peer);
                if (remote_ptr == nullptr) {
                    return set_error("aclshmem_ptr returned nullptr for scale-up peer " + std::to_string(peer), -26);
                }
                if ((reinterpret_cast<uintptr_t>(remote_ptr) & 31U) != 0U) {
                    return set_error(
                        "aclshmem_ptr returned unaligned address for scale-up peer " + std::to_string(peer), -26);
                }
                ctx->host_peer_ptrs[static_cast<size_t>(peer)] = reinterpret_cast<uint64_t>(remote_ptr);
            }
        }

        const int32_t up_rc = upload_peer_ptrs_and_error_status(ctx, out_peer_ptrs);
        if (up_rc != 0) {
            return up_rc;
        }

        *out_base_ptr = reinterpret_cast<uint64_t>(ctx->local_buf);
        if (out_used_huge1g != nullptr) {
            *out_used_huge1g = ctx->used_huge1g_buffer ? 1 : 0;
        }
        if (out_instance_id != nullptr) {
            *out_instance_id = static_cast<int32_t>(ctx->instance_id);
        }
        *out_ctx = guard.release();
        return 0;
    });
}

int32_t deepep_ubmem_memcpy_d2d(void* dst, const void* src, uint64_t num_bytes, void* stream)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (num_bytes == 0) {
            return 0;
        }
        aclError rc = ACL_SUCCESS;
        if (stream == nullptr) {
            rc = aclrtMemcpy(dst, static_cast<size_t>(num_bytes), src, static_cast<size_t>(num_bytes),
                             ACL_MEMCPY_DEVICE_TO_DEVICE);
        } else {
            rc = aclrtMemcpyAsync(dst, static_cast<size_t>(num_bytes), src, static_cast<size_t>(num_bytes),
                                  ACL_MEMCPY_DEVICE_TO_DEVICE, static_cast<aclrtStream>(stream));
        }
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtMemcpy(D2D) failed: " + std::to_string(rc), -9);
        }
        return 0;
    });
}

int32_t deepep_ubmem_flush_l2()
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        aclError rc = aclrtSynchronizeDevice();
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtSynchronizeDevice failed: " + std::to_string(rc), -9);
        }
        rc = aclrtDeviceL2CacheFlush(nullptr);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtDeviceL2CacheFlush failed: " + std::to_string(rc), -9);
        }
        return 0;
    });
}

int32_t deepep_ubmem_get_device_ptrs(void* ctx_ptr, uint64_t* out_peer_ptrs_dev, uint64_t* out_error_status_dev)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_ptr == nullptr) {
            return set_error("ctx_ptr must not be null", -2);
        }
        auto* ctx = static_cast<UbMemDomainCtx*>(ctx_ptr);
        if (out_peer_ptrs_dev != nullptr) {
            *out_peer_ptrs_dev = reinterpret_cast<uint64_t>(ctx->dev_peer_ptrs);
        }
        if (out_error_status_dev != nullptr) {
            *out_error_status_dev = reinterpret_cast<uint64_t>(ctx->dev_error_status);
        }
        return 0;
    });
}

int32_t deepep_ubmem_check_error(void* ctx_ptr, int32_t clear_after_read, int32_t* out_error_code)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_ptr == nullptr || out_error_code == nullptr) {
            return set_error("Invalid arguments to deepep_ubmem_check_error", -2);
        }
        auto* ctx = static_cast<UbMemDomainCtx*>(ctx_ptr);
        if (ctx->dev_error_status == nullptr) {
            *out_error_code = 0;
            return 0;
        }
        int32_t code = 0;
        aclError arc = aclrtMemcpy(&code, sizeof(code), ctx->dev_error_status, sizeof(code), ACL_MEMCPY_DEVICE_TO_HOST);
        if (arc != ACL_SUCCESS) {
            return set_error("aclrtMemcpy(error_status D2H) failed: " + std::to_string(arc), -18);
        }
        if (clear_after_read != 0 && code != 0) {
            arc = aclrtMemset(ctx->dev_error_status, sizeof(int32_t), 0, sizeof(int32_t));
            if (arc != ACL_SUCCESS) {
                return set_error("aclrtMemset(error_status) failed: " + std::to_string(arc), -19);
            }
        }
        *out_error_code = code;
        return 0;
    });
}

int32_t deepep_ubmem_destroy_domain(void* ctx_ptr)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        return cleanup_ctx(static_cast<UbMemDomainCtx*>(ctx_ptr), /*preserve_last_error=*/false, /*collective=*/true);
    });
}

int32_t deepep_ubmem_destroy_domain_ref(void** ctx_slot)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_slot == nullptr || *ctx_slot == nullptr) {
            return 0;
        }
        auto* ctx = static_cast<UbMemDomainCtx*>(*ctx_slot);
        const int32_t rc = cleanup_ctx(ctx, /*preserve_last_error=*/false, /*collective=*/true);
        if (rc == 0) {
            *ctx_slot = nullptr;
        }
        return rc;
    });
}

int32_t deepep_ubmem_abort_domain_ref(void** ctx_slot)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_slot == nullptr || *ctx_slot == nullptr) {
            return 0;
        }
        auto* ctx = static_cast<UbMemDomainCtx*>(*ctx_slot);
        const int32_t rc = cleanup_ctx(ctx, /*preserve_last_error=*/false, /*collective=*/false);
        if (rc == 0) {
            *ctx_slot = nullptr;
        }
        return rc;
    });
}

}  // extern "C"
