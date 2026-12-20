#pragma once
#include <cstdint>

struct LlA4Args {
    uint64_t output, counts;
    uint64_t w1, sf1, w2, sf2, sw1, ssf1, sw2, ssf2;
    uint64_t base, offsets, timer;
    uint32_t rank, bs;
    float clamp;
};

// Each CTP plane has 32 submission queue owners and 64 peer handles.
// The host validates the global expert count before dispatching this specialization.
extern "C" void deepep_launch_ll_a4(void* stream, const LlA4Args& a, uint64_t channels, uint64_t rows,
                                    uint32_t experts);
