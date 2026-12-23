// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
// Synthetic CPU fixture only; no assumptions about native object layout.
#include <cstdlib>
#include <unistd.h>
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
