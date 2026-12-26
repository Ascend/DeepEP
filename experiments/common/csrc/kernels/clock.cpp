// Device marks share the cycle counter used by Wave timers. Keep these
// kernels outside the MegaMoE profiler name filter and off its hot path.
#include <cstdint>
#include "kernel_operator.h"

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void ep_clock_gate(GM_ADDR out, uint64_t deadline)
{
#if defined(__NPU_DEVICE__)
    const uint64_t entry = AscendC::GetSystemCycle();
    uint64_t now = entry;
    // A stale target or a mismatched clock domain must not wedge a stream.
    // The host validates both sides of the wait after all collective calls.
    if (deadline > entry && deadline - entry <= 2000000000ULL) {
        do {
            now = AscendC::GetSystemCycle();
        } while (now < deadline);
    }
    auto* stamps = reinterpret_cast<__gm__ uint64_t*>(out);
    AscendC::WriteGmByPassDCache(stamps, entry);
    if (deadline != 0U) AscendC::WriteGmByPassDCache(stamps + 1, now);
#endif
}

extern "C" __attribute__((visibility("default"))) void ep_clock_launch(void* stream, uint64_t* out, uint64_t deadline)
{
    ep_clock_gate<<<1, 0, stream>>>(reinterpret_cast<uint8_t*>(out), deadline);
}
