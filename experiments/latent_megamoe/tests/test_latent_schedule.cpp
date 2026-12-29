// g++ -std=c++17 test_latent_schedule.cpp -o /tmp/test_latent_schedule
#include <cassert>
#include "../csrc/kernels/latent_schedule.hpp"

using namespace Latent;

static_assert(CanOverlapRoutes(true, 512) && !CanOverlapRoutes(true, 513));
static_assert(!CanOverlapRoutes(false, 1));
static_assert(CanDispatchEarly(true, 2));
static_assert(CanDispatchEarly(true, 1));
static_assert(!CanDispatchEarly(true, 0));
static_assert(!CanDispatchEarly(false, 2));
static_assert(InitialDispatchWaves(false, 8192, 2, 256) == 2);
static_assert(InitialDispatchWaves(true, 8192, 0, 256) == 2);
static_assert(InitialDispatchWaves(true, 2048, 2, 256) == 2);
static_assert(InitialDispatchWaves(true, 2049, 1, 256) == 10);
static_assert(InitialDispatchWaves(true, 8192, 2, 256) == 61);
static_assert(InitialDispatchWaves(true, 32768, 2, 256) == 61);
static_assert(InitialQuantRows(2048, true, true) == 2048);
static_assert(InitialQuantRows(2049, true, true) == 2049);
static_assert(InitialQuantRows(8192, true, true) == 8192);
static_assert(InitialQuantRows(2049, true, false) == 2048);
static_assert(InitialQuantRows(8192, false, false) == 8192);
static_assert(InitialQuantRows(160, true, false) == 160);
static_assert(!UseDualUb(0) && UseDualUb(1) && UseDualUb(160) && UseDualUb(256));
static_assert(!UseDualUb(257) && !UseDualUb(700) && !UseDualUb(8192));
static_assert(WaveLag(160) == 0 && WaveLag(256) == 0 && WaveLag(257) == 1);
static_assert(WaveLag(2048) == 1 && WaveLag(2049) == 3);
static_assert(ReductionBurst(0, 8) == 0 && ReductionBurst(32, 0) == 0);
static_assert(ReductionBurst(32, 12) == 3 && ReductionBurst(32, 1) == 4);

struct Boundary {
    uint32_t expert;
    uint32_t endToken;
};

int main()
{
    // Partial experts, empty ranks, short drains, and multiple ring wraps.
    for (uint32_t lag = 0; lag < kWaveSlots; ++lag) {
        for (uint32_t count = 0; count < 129; ++count) {
            WaveQueue<Boundary> queue;
            uint32_t out = 0;
            for (uint32_t i = 0; i < count; ++i) {
                assert(i - out < kWaveSlots);
                queue.Push({i / 3, i * 256});
                const bool last = i + 1 == count;
                while (queue.Ready(lag, last)) {
                    const auto end = queue.Pop();
                    assert(end.expert == out / 3 && end.endToken == out * 256);
                    ++out;
                }
                assert(last || i + 1 - out <= lag);
            }
            assert(out == count && !queue.Ready(lag, true));
        }
    }
}
