// Diagnostic support for the standalone NPU CI experiment.
#include "runtime/aiv_capacity.hpp"

extern "C" uint32_t probe_aiv() noexcept
{
    try {
        return deepep::QueryAvailableVectorCores();
    } catch (...) {
        return 0;
    }
}
