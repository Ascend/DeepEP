// Inject a delayed penultimate GM publication and verify pre/post DSB ordering
// around AscendC::AtomicAdd(+1) in retirePendingDb().
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
#include "kernels/mega_moe/stage/mega_moe_staged_wave_backward.hpp"
#define __gm__
#define __aicore__
enum class HardEvent { FIX_S };
enum class MemDsbT { ALL };
constexpr int EVENT_ID6 = 6, EVENT_ID7 = 7, DB_SEQUENCE = 3;
int armed;
int dsbSinceRetire;
int totalDsb;
unsigned worker;
int32_t lines[16][32];
unsigned GetBlockIdx() { return worker; }
int32_t* FlagAddress(int section, unsigned expert, unsigned lane) {
    assert(section == DB_SEQUENCE && expert < 16 && lane < 32);
    return &lines[expert][lane];
}
template<HardEvent> void WaitFlag(int event) {
    assert(armed == event);
    armed = 0;
    dsbSinceRetire = 0;
}
template<MemDsbT> void DataSyncBarrier() {
    assert(!armed);
    ++dsbSinceRetire;
    ++totalDsb;
}
struct Publication { int32_t* line; int value; bool add; };
std::vector<Publication> writes;
void WriteGmByPassDCache(int32_t* line, int v) {
    assert(!armed && dsbSinceRetire == 1);
    writes.push_back({line, v, false});
}
namespace AscendC {
void AtomicAdd(int32_t* line, int v) {
    assert(!armed && dsbSinceRetire == 1);
    writes.push_back({line, v, true});
}
}
using Plan = MegaMoeImpl::StagedBackwardWavePlan<256>;
int main() {
    unsigned matches = 0;
    for (unsigned p = 227; p <= 230; ++p)
    for (unsigned pivot = 0; pivot < 33; ++pivot)
    for (unsigned chunk = 1; chunk <= 33; ++chunk)
    for (worker = 0; worker < 32; ++worker) {
        Plan plan(8275, 1792, 32, pivot * 256, p, chunk);
        std::vector<std::pair<unsigned, unsigned>> cube, vec;
        plan.ForEachDhpRowWithNext(worker, 7, p*7%32, [&](auto r, auto, auto col, auto...) {
            cube.emplace_back(r, col);
        });
        plan.ForEachDhpRow(worker, 7, p*7%32, [&](auto r, auto, auto col, auto) {
            vec.emplace_back(r, col);
        });
        assert(cube == vec);
        if ((worker != 17 && worker != 18) || cube.size() != 7 || cube.back().first != 8192) continue;
        ++matches;
        writes.clear();
        totalDsb = 0;
        lines[7][worker] = 0;
        unsigned dbFixSlot = 0, pendingDbExpert = 7;
        bool hasPendingDb = false;
#include "retire.hpp"
        for (unsigned i = 0; i < cube.size(); ++i) {
            retirePendingDb();
            assert(!armed);
            if (i > 0) assert(dsbSinceRetire == 2);
            dbFixSlot ^= 1;
            armed = dbFixSlot ? EVENT_ID7 : EVENT_ID6;
            hasPendingDb = true;
        }
        retirePendingDb();
        assert(!armed && dsbSinceRetire == 2);
        retirePendingDb();
        assert(!armed && writes.size() == 7 && totalDsb == 14);
        std::swap(writes[5], writes[6]);
        for (auto w : writes) {
            assert(w.line == &lines[7][worker] && w.add && w.value == 1);
            *w.line = w.add ? *w.line + w.value : w.value;
        }
        assert(lines[7][worker] == 7);
    }
    assert(matches);
}
