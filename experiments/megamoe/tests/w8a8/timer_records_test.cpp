// Run the actual MegaMoE timer with deterministic cycle and GM primitives.
// The test compares the ordered transcript between default and fused builds.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#define __aicore__
#define __gm__
#define ASCEND_IS_AIV (true)
#define DEEPEP_MEGAMOE_TIMER 1
using GM_ADDR = uint8_t*;
constexpr int PIPE_ALL = 0;
namespace AscendC {
enum { AIC, AIV };
enum class HardEvent { MTE2_S };
int64_t ticks = 0, words = 0;
int syncs = 0;
int GetBlockIdx() { return 3; }
int GetTaskRation() { return 2; }
int GetSubBlockIdx() { return 1; }
int64_t GetSystemCycle() {
    std::printf("C %lld\n", static_cast<long long>(++ticks));
    return ticks;
}
template <int> void PipeBarrier() { assert(false); }
template <HardEvent> void SyncFunc() { ++syncs; std::puts("S"); }
template <class T> struct GlobalTensor {
    T* base;
    void SetGlobalBuffer(T* p) { base = p; }
    T GetValue(int i) const { return base[i]; }
    struct Store {
        T* base;
        int index;
        void operator=(T value) {
            assert(index >= 16 && index < words);
            std::printf("W %d %lld\n", index, static_cast<long long>(value));
            base[index] = value;
        }
    };
    Store operator()(int i) { return {base, i}; }
};
}
constexpr int g_coreType = AscendC::AIV;
#include "kernels/mega_moe/timer/ascend_timer_device.hpp"

int main()
{
    using namespace MegaMoeTrainTimer;
    for (int count : {kUpstreamDynamicTypes, int(DYNAMIC_TYPE_COUNT)}) {
        for (auto version : {kVersion, kForwardWaveVersion, kBackwardWaveVersion}) {
            Layout layout{6, 2, count};
            AscendC::words = layout.Elements(version != kVersion);
            std::vector<int64_t> data(AscendC::words, -1);
            data[1] = version; data[2] = layout.cores; data[3] = layout.capacity; data[6] = count;
            MegaMoeTrainTimerDevice timer;
            timer.Init(reinterpret_cast<GM_ADDR>(data.data()));
            assert(timer.PhysicalCoreId() == 5);
            timer.Start(KERNEL_TIMING);
            timer.SetWave(11);
            {
                MegaMoeTrainTimerTileScope tile(&timer, AIV_SWIGLU, 3, 32, 256, 128, 256, 1792);
                MegaMoeTrainTimerWaitScope wait(&timer, AIV_SYNC_WAIT);
            }
            {
                MegaMoeTrainTimerSpanScope span(&timer, AIV_COMBINE);
                MegaMoeTrainTimerPassiveScope wait(&timer, AIV_SWIGLU_WAIT, 3, 32, 128);
            }
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            { MegaMoeTrainTimerFlagScope flag(&timer, true, 1, 3, 7, 2); }
#endif
            for (int i = 0; i < 3; ++i) {
                MegaMoeTrainTimerPassiveScope slot(&timer, AIV_BW_OWNER_DW1_SUM, 5, i * 128, 128,
                                                   256, 128, 256, 4096, 256, 0x4403, 1);
            }
            timer.End(KERNEL_TIMING);
            timer.FlushDynamicCounts();
            const auto counts = data.data() + layout.CountsOffset() + 5 * layout.CountStride();
            assert(counts[AIV_SYNC_WAIT] == 1 && counts[AIV_COMBINE] == 1);
            if (count == DYNAMIC_TYPE_COUNT) assert(counts[AIV_BW_OWNER_DW1_SUM] == 3);  // report overflow
            const auto meta = data.data() + layout.MetadataOffset();
            const auto wait = meta + (5 * count + AIV_SYNC_WAIT) * layout.capacity * kMetadataWords;
            assert(wait[6] == ((int64_t(AIV_SWIGLU + 1) << 32) | 1));
        }
    }
    assert(AscendC::syncs == 6);
}
