// Copyright (c) 2026, Lu Lu

#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include "kernels/dispatch/core_policy.hpp"

// AOT uses the same fixed block count as JIT. Check every visible device
// before any rank can enter the first collective Notify.
int main(int argc, char** argv)
{
    if (argc != 2 || aclInit(nullptr) != ACL_SUCCESS) {
        std::fprintf(stderr, "Cannot initialize ACL for the Mesh HT check\n");
        return 1;
    }
    uint32_t count = 0;
    bool ready = aclrtGetDeviceCount(&count) == ACL_SUCCESS && count > 0 && count == std::strtoul(argv[1], nullptr, 10);
    if (!ready) {
        std::fprintf(stderr, "Mesh HT expected %s visible devices, ACL reported %u\n", argv[1], count);
    }
    for (uint32_t device = 0; ready && device < count; ++device) {
        int64_t available = 0;
        auto status = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &available);
        if (status != ACL_SUCCESS || available <= 0) {
            std::fprintf(stderr, "Cannot query AIV count for logical device %u (status=%d)\n", device, status);
            ready = false;
            break;
        }
        std::printf("Mesh HT logical device %u: %lld available AIVs\n", device, static_cast<long long>(available));
        try {
            deepep::dispatch_jit::select_block_count(static_cast<uint32_t>(available));
        } catch (const std::invalid_argument& error) {
            std::fprintf(stderr, "%s\n", error.what());
            ready = false;
        }
    }
    return aclFinalize() == ACL_SUCCESS && ready ? 0 : 1;
}
