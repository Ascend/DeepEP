// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
#include "race_sanitizer/alg_framework/mem_event_checker.h"
#include <dlfcn.h>
#include <cassert>
#include <cstddef>
#include <iostream>
#include <string>

using namespace Sanitizer;
using Scanline = void (*)(const MemEventChecker*, MemEventChecker::RaceMemEventsIdx&,
                          MemEventChecker::RaceMemEventsIdx&);
constexpr const char* SYMBOL =
    "_ZNK9Sanitizer15MemEventChecker17ScanlineAlgorithmERSt6vectorISt4pairINS0_12EventIdxInfoES3_ESaIS4_EES7_";

MemEvent Event(MemType memory, uint32_t core, BlockType block, PipeType pipe, AccessType access, uint64_t address,
               uint64_t serial)
{
    SanEvent wire{};
    wire.type = EventType::MEM_EVENT;
    wire.loc.coreId = core;
    wire.loc.blockType = block;
    wire.pipe = pipe;
    wire.serialNo = serial;
    wire.eventInfo.memInfo.memType = memory;
    wire.eventInfo.memInfo.opType = access;
    wire.eventInfo.memInfo.addr = address;
    wire.eventInfo.memInfo.blockNum = 1;
    wire.eventInfo.memInfo.blockSize = 32;
    wire.eventInfo.memInfo.repeatTimes = 1;
    wire.eventInfo.memInfo.maskMode = MaskMode::MASK_NORM;
    MemEvent event(wire);
    event.vt.resize(8 * static_cast<uint32_t>(PipeType::SIZE), 1);
    event.pipeSerialNo = serial;
    return event;
}

bool Same(const MemEventChecker::RaceMemEventsIdx& lhs, const MemEventChecker::RaceMemEventsIdx& rhs)
{
    if (lhs.size() != rhs.size()) return false;
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i].first.eventIdx != rhs[i].first.eventIdx || lhs[i].second.eventIdx != rhs[i].second.eventIdx ||
            lhs[i].first.dynamicErrorIdx != rhs[i].first.dynamicErrorIdx ||
            lhs[i].second.dynamicErrorIdx != rhs[i].second.dynamicErrorIdx)
            return false;
    }
    return true;
}

int main(int argc, char** argv)
{
    assert(argc == 2);
    static_assert(sizeof(MemEvent) == 224, "Installed CANN MemEvent ABI differs");
    static_assert(offsetof(MemEvent, loc) == 168, "Installed CANN location ABI differs");
    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
    auto original = reinterpret_cast<Scanline>(dlsym(library, SYMBOL));
    if (!original) throw std::runtime_error(dlerror());
    for (const std::string mode : {"cross_gm", "cross_ub", "inner_ub", "single_pipe_ub", "mixed_ub", "a2_ub",
                                   "gm_nonoverlap", "gm_with_ub", "dynamic_ub"}) {
        MemEventChecker checker;
        auto kind = mode == "mixed_ub" ? KernelType::MIX : KernelType::AIVEC;
        auto device = mode == "a2_ub" ? DeviceType::ASCEND_910B1 : DeviceType::ASCEND_950PR_950z;
        auto check = mode == "inner_ub"         ? RaceCheckType::SINGLE_BLOCK_CHECK
                     : mode == "single_pipe_ub" ? RaceCheckType::SINGLE_PIPE_CHECK
                                                : RaceCheckType::CROSS_BLOCK_CHECK;
        checker.Init(kind, device, check);
        auto memory = mode.find("gm") != std::string::npos ? MemType::GM : MemType::UB;
        auto reader_core = (mode == "inner_ub" || mode == "single_pipe_ub" || mode == "mixed_ub") ? 0U : 1U;
        auto writer_block = mode == "mixed_ub" ? BlockType::AICUBE : BlockType::AIVEC;
        auto reader_pipe = mode == "single_pipe_ub" ? PipeType::PIPE_MTE2 : PipeType::PIPE_V;
        auto writer = Event(memory, 0, writer_block, PipeType::PIPE_MTE2, AccessType::WRITE, 1024, 1);
        auto reader = Event(memory, reader_core, BlockType::AIVEC, reader_pipe, AccessType::READ,
                            mode == "gm_nonoverlap" ? 2048 : 1024, 2);
        if (mode == "dynamic_ub") {
            writer.isDynamic = true;
            writer.dynamicMemInfo.memType = MemType::UB;
            writer.dynamicMemInfo.minAddr = 1024;
            writer.dynamicMemInfo.maxAddr = 1056;
        }
        if (mode == "gm_with_ub") {
            checker.PushEvent(Event(MemType::UB, 0, BlockType::AIVEC, PipeType::PIPE_MTE2, AccessType::WRITE, 0, 3));
        }
        uint32_t writer_pipe = GetPipeIdxByMemEvent<RaceCheckType::CROSS_BLOCK_CHECK>(writer, kind, device);
        uint32_t read_pipe = GetPipeIdxByMemEvent<RaceCheckType::CROSS_BLOCK_CHECK>(reader, kind, device);
        if (check == RaceCheckType::SINGLE_BLOCK_CHECK || check == RaceCheckType::SINGLE_PIPE_CHECK) {
            writer_pipe = static_cast<uint32_t>(writer.pipe);
            read_pipe = static_cast<uint32_t>(reader.pipe);
        }
        writer.vt.at(writer_pipe) = 2;
        reader.vt.at(read_pipe) = 2;
        checker.PushEvent(writer);
        checker.PushEvent(reader);
        MemEventChecker::RaceMemEventsIdx before, after, dcci_before, dcci_after;
        original(&checker, before, dcci_before);
        checker.ScanlineAlgorithm(after, dcci_after);
        assert(Same(before, after) && Same(dcci_before, dcci_after));
        if (mode == "cross_gm" || mode == "inner_ub" || mode == "mixed_ub" || mode == "a2_ub" || mode == "gm_with_ub")
            assert(!before.empty());
        if (mode == "cross_ub" || mode == "gm_nonoverlap" || mode == "dynamic_ub") assert(before.empty());
        std::cout << mode << " baseline_pairs=" << before.size() << " candidate_pairs=" << after.size()
                  << " event_count=" << checker.events_.size() << '\n';
    }
}
