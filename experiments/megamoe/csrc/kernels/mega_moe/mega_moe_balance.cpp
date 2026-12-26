// Copyright (c) 2026, FlexBal contributors
// MoonEP placement kernel.

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "common/mega_moe_balance_layout.hpp"

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "common/moonep_placement.hpp"
#include "common/moonep_rank_barrier.hpp"
#include "mc2_common/mc2_moe_context.hpp"

#endif

using namespace AscendC;

__mix__(1, 2) __global__ __aicore__ void mega_moe_moonep_placement(
    GM_ADDR countsAddress, GM_ADDR destinationsAddress, GM_ADDR copiesAddress, int32_t home, int32_t capacity)
{
#if defined(__NPU_DEVICE__)
    if constexpr (g_coreType == AIV) {
        if (GetBlockIdx() != 0) return;
        InitSocState();
        constexpr int maxExperts = 8 * MegaMoeBalance::kMaxHomeExperts;
        int counts[maxExperts], destinations[maxExperts * 8], copies[maxExperts];
        const int experts = home * 8;
        for (int e = 0; e < experts; ++e) {
            counts[e] = ReadGmByPassDCache(reinterpret_cast<__gm__ int*>(countsAddress) + e);
        }
        const bool valid = MegaMoeBalance::PlaceMoonEp(counts, home, capacity, destinations, copies);
        for (int i = 0; i < experts * 8; ++i) {
            WriteGmByPassDCache(reinterpret_cast<__gm__ int*>(destinationsAddress) + i,
                                valid ? destinations[i] : -1);
        }
        for (int i = 0; i < experts; ++i) {
            WriteGmByPassDCache(reinterpret_cast<__gm__ int*>(copiesAddress) + i, valid ? copies[i] : -2);
        }
    }
#endif
}

extern "C" __attribute__((visibility("default"))) void moonep_placement_do(
    void* stream, uint8_t* counts, uint8_t* destinations, uint8_t* copies, int32_t home, int32_t capacity)
{
    mega_moe_moonep_placement<<<1, nullptr, stream>>>(counts, destinations, copies, home, capacity);
}
