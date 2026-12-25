// Scalar memory events use PIPE_S_CAL for race clocks but consume PIPE_S
// synchronization. Only redundancy bookkeeping needs the alias.
#include "sync_sanitizer/sync_sanitizer.h"
#include <dlfcn.h>
#include <stdexcept>

namespace Sanitizer {
namespace {
using Check = void (*)(SyncSanitizer*, const SanEvent&);
constexpr const char* kSymbol = "_ZN9Sanitizer13SyncSanitizer17DoRedundancyCheckERKNS_8SanEventE";

Check Original()
{
    static auto check = reinterpret_cast<Check>(dlsym(RTLD_NEXT, kSymbol));
    if (!check) throw std::runtime_error("Original CANN redundancy checker is unavailable");
    return check;
}
}  // namespace

void SyncSanitizer::DoRedundancyCheck(const SanEvent& event)
{
    auto check = Original();
    if ((event.type == EventType::MEM_EVENT || event.type == EventType::TIME_EVENT) &&
        event.pipe == PipeType::PIPE_S_CAL) {
        const auto previous = pipeRedundancyEvents_.find(PipeType::PIPE_S);
        if (previous != pipeRedundancyEvents_.end() && previous->second.baseEvent.coreId == event.loc.coreId &&
            previous->second.baseEvent.blockType == event.loc.blockType) {
            auto activity = event;
            activity.pipe = PipeType::PIPE_S;
            check(this, activity);
            return;
        }
    }
    check(this, event);
}
}  // namespace Sanitizer
