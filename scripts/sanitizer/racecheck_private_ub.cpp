// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
// Delegate retained events to the pinned CANN checker.
#include "race_sanitizer/alg_framework/mem_event_checker.h"
#include <dlfcn.h>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace Sanitizer {
namespace {
using Scanline = void (*)(const MemEventChecker*, MemEventChecker::RaceMemEventsIdx&,
                          MemEventChecker::RaceMemEventsIdx&);
constexpr const char* SYMBOL =
    "_ZNK9Sanitizer15MemEventChecker17ScanlineAlgorithmERSt6vectorISt4pairINS0_12EventIdxInfoES3_ESaIS4_EES7_";

Scanline OriginalScanline()
{
    static auto function = reinterpret_cast<Scanline>(dlsym(RTLD_NEXT, SYMBOL));
    if (!function) {
        throw std::runtime_error("Cannot resolve the original CANN ScanlineAlgorithm");
    }
    return function;
}

MemType EventMemory(const MemEvent& event)
{
    return event.isDynamic ? event.dynamicMemInfo.memType : event.memInfo.memType;
}
}  // namespace

void MemEventChecker::ScanlineAlgorithm(RaceMemEventsIdx& races, RaceMemEventsIdx& dcci) const
{
    auto original = OriginalScanline();
    if (checkType_ != RaceCheckType::CROSS_BLOCK_CHECK || kernelType_ != KernelType::AIVEC ||
        !IsAscend95(deviceType_)) {
        original(this, races, dcci);
        return;
    }
    for (const auto& event : events_) {
        if (EventMemory(event) == MemType::UB && event.loc.blockType != BlockType::AIVEC) {
            original(this, races, dcci);
            return;
        }
    }
    // The original NeedCrossCoreCheck rejects every AIVEC/AIVEC UB pair.
    // Keep all vector clocks and restore the original event indices and stream.
    // The checker invokes this scan synchronously after its pipeline has drained.
    auto& events = const_cast<std::vector<MemEvent>&>(events_);
    std::vector<MemEvent> saved;
    std::vector<uint64_t> indices;
    saved.swap(events);
    const auto race_begin = races.size();
    const auto dcci_begin = dcci.size();
    try {
        for (uint64_t index = 0; index < saved.size(); ++index) {
            if (EventMemory(saved[index]) != MemType::UB) {
                indices.push_back(index);
                events.push_back(saved[index]);
            }
        }
        original(this, races, dcci);
        for (auto index = race_begin; index < races.size(); ++index) {
            races[index].first.eventIdx = indices.at(races[index].first.eventIdx);
            races[index].second.eventIdx = indices.at(races[index].second.eventIdx);
        }
        for (auto index = dcci_begin; index < dcci.size(); ++index) {
            dcci[index].first.eventIdx = indices.at(dcci[index].first.eventIdx);
            dcci[index].second.eventIdx = indices.at(dcci[index].second.eventIdx);
        }
        std::fprintf(stderr, "[EP16 RACECHECK HOST] private_ub_events=%zu retained_events=%zu original_scanline=1\n",
                     saved.size() - events.size(), events.size());
    } catch (...) {
        saved.swap(events);
        throw;
    }
    saved.swap(events);
}
}  // namespace Sanitizer
