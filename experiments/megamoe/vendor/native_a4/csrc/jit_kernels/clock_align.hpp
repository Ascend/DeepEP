#pragma once

#include <deep_gemm/clock_align.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm::clock_align {

static auto compile_sync() {
    return jit->compile("clock_sync", R"(
#include <deep_gemm/clock_align.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::clock_align::clock_sync_impl<>);
}
)");
}

static auto compile_sleep_until() {
    return jit->compile("clock_sleep_until", R"(
#include <deep_gemm/clock_align.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::clock_align::clock_sleep_until_impl<>);
}
)");
}

static void launch_sync(void* mailboxes, int64_t* offsets, uint32_t rank, uint32_t world, int64_t* samples) {
    const auto kernel = compile_sync();
    jit->launch(kernel, {.stream = get_current_npu_stream(), .num_blocks = 1},
                mailboxes, offsets, rank, world, samples);
}

static void launch_sleep_until(uint64_t deadline, int64_t* cycles) {
    const auto kernel = compile_sleep_until();
    jit->launch(kernel, {.stream = get_current_npu_stream(), .num_blocks = 1}, deadline, cycles);
}

} // namespace deep_gemm::clock_align
