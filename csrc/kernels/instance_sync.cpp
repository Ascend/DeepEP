#include "kernel_operator.h"
#include "shmem.h"

#if defined(DEEPEP_TARGET_A3) && !defined(__ASC_NPU_HOST__) && !defined(__NPU_ARCH__)
extern "C" __global__ __aicore__ void deepep_instance_sync_kernel(uint32_t instance_id, uint64_t ffts, bool wait_handle)
#else
extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__
    void deepep_instance_sync_kernel(uint32_t instance_id, uint64_t ffts, bool wait_handle)
#endif
{
#if defined(DEEPEP_TARGET_A3) && defined(KERNEL_TASK_TYPE_DEFAULT) && !defined(__ASC_NPU_HOST__) && \
    !defined(__NPU_ARCH__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    aclshmemx_instance_ctx_set(instance_id);
    AscendC::SetSyncBaseAddr(ffts);
    if (wait_handle)
        aclshmemi_handle(ACLSHMEM_TEAM_WORLD);
    else
        aclshmemx_sync_vec_all();
}

extern "C" __attribute__((visibility("default"))) void deepep_instance_sync_do(void* stream, uint32_t instance_id,
                                                                               uint64_t ffts, bool wait_handle)
{
    deepep_instance_sync_kernel<<<1, nullptr, stream>>>(instance_id, ffts, wait_handle);
}
