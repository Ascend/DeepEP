// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
// Synthetic CPU fixture only; no assumptions about native object layout.
#include <cstdlib>
#include <unistd.h>
#include <chrono>
#include <string>
struct Fixture {
    unsigned long dim;
    unsigned char memory;
};
extern "C" void fixture_init(void*, unsigned long) asm("_ZN19SanitizerLaunchInit4InitEm");
extern "C" bool fixture_headers(const void*, unsigned char*) asm("_ZNK19SanitizerLaunchInit13BlockHeadsH2DEPh");
extern "C" unsigned char* fixture_process(void*) asm("_ZN19SanitizerLaunchInit7ProcessEv");
extern "C" void fixture_init(void* self, unsigned long dim)
{
    static_cast<Fixture*>(self)->dim = dim;
}
extern "C" bool fixture_headers(const void*, unsigned char* memory)
{
    const char* delay = getenv("FIXTURE_DELAY_US");
    if (delay) usleep(strtoul(delay, nullptr, 10));
    *memory = 0xa5;
    return !getenv("FIXTURE_HEADER_FALSE");
}
extern "C" unsigned char* fixture_process(void* self)
{
    auto object = static_cast<Fixture*>(self);
    if (object->dim == 0) return nullptr;
    return fixture_headers(object, &object->memory) ? &object->memory : nullptr;
}
extern "C" int fixture_entry(unsigned long dim)
{
    Fixture object{};
    fixture_init(&object, dim);
    auto result = fixture_process(&object);
    return (dim == 0 || getenv("FIXTURE_HEADER_FALSE")) ? result == nullptr
                                                        : result == &object.memory && *result == 0xa5;
}

using FixtureClock = std::chrono::steady_clock;
thread_local FixtureClock::time_point response_ready;
thread_local std::string response_payload;
thread_local unsigned response_calls;
extern "C" long fixture_wait(const void*, std::string&, unsigned) asm(
    "_ZNK12LocalProcess4WaitERNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEj");
extern "C" bool fixture_interact(unsigned, const std::string&, void*) asm(
    "_ZN14InteractHelper8InteractINSt7__cxx1112basic_stringIcSt11char_"
    "traitsIcESaIcEEE20KernelRecordResponseLj600EEEb10PacketTypeRKT_RT0_");
extern "C" long fixture_wait(const void*, std::string& output, unsigned)
{
    ++response_calls;
    output.clear();
    if (getenv("FIXTURE_RESPONSE_NEVER") || FixtureClock::now() < response_ready) return 0;
    output = response_payload;
    return static_cast<long>(output.size());
}
extern "C" bool fixture_interact(unsigned, const std::string&, void* response)
{
    const char* value = getenv("FIXTURE_WAIT_TIMEOUT");
    return fixture_wait(nullptr, *static_cast<std::string*>(response), value ? strtoul(value, nullptr, 10) : 600) > 0;
}
extern "C" int fixture_response_entry(unsigned packet, unsigned bytes, std::string* output)
{
    const char* delay = getenv("FIXTURE_RESPONSE_DELAY_MS");
    response_ready = FixtureClock::now() + std::chrono::milliseconds(delay ? strtoul(delay, nullptr, 10) : 40);
    response_payload.assign(bytes, 'x');
    if (bytes > 4) response_payload[3] = '\0';
    response_calls = 0;
    bool result = fixture_interact(packet, "unchanged-record", output);
    if (result && *output != response_payload) return -1;
    // The scoped override must not escape the Interact call.
    response_ready = FixtureClock::now() + std::chrono::milliseconds(40);
    std::string outside;
    if (fixture_wait(nullptr, outside, 600) != 0) return -2;
    return result ? 1 : 0;
}
