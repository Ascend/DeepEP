// Copyright (c) 2026, Lu Lu

// Exercise the device carry itself. Check ordering, stale aliases and the
// producer metadata on both slots, without attempting to simulate hardware.
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#define __gm__

namespace AscendC {
constexpr int AIC = 1, g_coreType = AIC, EVENT_ID6 = 6, EVENT_ID7 = 7;
enum class HardEvent { FIX_S };
enum class MemDsbT { ALL };
int armed = 0;
int barriers = 0;
int preBarrierWrites = -1;
std::vector<int32_t*> writes;
template<MemDsbT> void DataSyncBarrier() {
    assert(!armed);
    if (barriers == 0) preBarrierWrites = int(writes.size());
    ++barriers;
}
template<HardEvent> void WaitFlag(int id) {
    assert(armed == id);
    armed = 0;
}
void WriteGmByPassDCache(int32_t* p, int32_t v) {
    assert(!armed && barriers == 1 && v > 0 && v <= 8);
    writes.push_back(p);
    *p = v;
}
void AtomicAdd(int32_t* p, int32_t v) {
    assert(!armed && barriers == 1 && v == 1);
    writes.push_back(p);
    *p += v;
}
constexpr int GetBlockIdx() { return 19; }
}
namespace MegaMoeImpl { constexpr int INT_CACHELINE = 16; }

#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
struct MegaMoeTrainTimerDevice {
    struct MetadataContext { uint32_t row; };
    MetadataContext ctx;
    uint32_t wave;
    void SetWave(uint32_t w) { wave = w; }
    MetadataContext SaveMetadataContext() { return ctx; }
    void RestoreMetadataContext(MetadataContext c) { ctx = c; }
};
struct MegaMoeTrainTimerRestoreTask {
    MegaMoeTrainTimerDevice* t;
    uint32_t row;
    explicit MegaMoeTrainTimerRestoreTask(MegaMoeTrainTimerDevice* p) : t(p), row(p ? p->ctx.row : 0) {}
    ~MegaMoeTrainTimerRestoreTask() { if (t) t->ctx.row = row; }
};
struct MegaMoeTrainTimerFlagScope {
    static inline uint32_t source, wave, kind, batch, calls;
    MegaMoeTrainTimerFlagScope(MegaMoeTrainTimerDevice* t, bool pub, uint32_t section, int, int core,
                               uint32_t count, bool keep) {
        if (!t) return;
        assert(pub && keep && core == 19 && AscendC::armed);
        source = t->ctx.row;
        wave = t->wave;
        kind = section;
        batch = count;
        ++calls;
    }
};
#endif
#include "kernels/mega_moe/common/mega_moe_fix_carry.hpp"

int main() {
    using namespace AscendC;
    using namespace MegaMoeImpl;
    ForwardFixCarry carry{};
    int32_t gm[2][64 * INT_CACHELINE]{};
    int32_t expected[2][64]{};
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    MegaMoeTrainTimerDevice timer{};
    using Trace = MegaMoeTrainTimerFlagScope;
#endif
    for (int expert = 0; expert < 8; ++expert)
    for (uint32_t slot : {0U, 1U})
    for (uint32_t count = 1; count <= 4; ++count)
    for (int projection : {0, 1}) {
        if (projection == 0 && count > 2) continue;
        const uint32_t first = expert * 4;
        const uint32_t original[] = {first, first + 32, first, first + 3};
        uint32_t indices[] = {first, first + 32, first, first + 3};
        carry.Retire();
        writes.clear();
        barriers = 0;
        preBarrierWrites = -1;
        armed = slot ? EVENT_ID7 : EVENT_ID6;
        carry.currentWave = 8;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        carry.timer = expert ? &timer : nullptr;
        timer.ctx.row = first;
        timer.wave = carry.currentWave;
        const auto before = Trace::calls;
#endif
        auto* base = gm[projection];
        carry.Save(base, projection ? 0 : expert + 1, slot, indices, count);
        // The caller's mutable problem, wave, address and scheduler storage change.
        for (auto& i : indices) i = 63;
        base = gm[1 - projection];
        assert(base != carry.base);
        carry.currentWave = 7;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        timer.ctx.row = first + 64;
        timer.wave = carry.currentWave;
#endif
        assert(armed && writes.empty());
        carry.Retire();
        carry.Retire();
        assert(!armed && writes.size() == count && barriers == 2 && preBarrierWrites == 0);
        for (uint32_t i = 0; i < count; ++i) {
            assert(writes[i] == gm[projection] + original[i] * INT_CACHELINE);
            auto& e = expected[projection][original[i]];
            e = projection ? e + 1 : expert + 1;
        }
        for (int plane : {0, 1})
            for (uint32_t row = 0; row < 64; ++row)
                assert(gm[plane][row * INT_CACHELINE] == expected[plane][row]);
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        assert(Trace::calls == before + (expert != 0));
        if (expert) {
            assert(Trace::kind == uint32_t(0x82 + projection) && Trace::wave == 8 &&
                   Trace::source == first && Trace::batch == count);
        }
        assert(timer.ctx.row == first + 64 && timer.wave == 7);
#endif
    }
}
