// Copyright (c) 2026, Lu Lu

// CPU schedule injection for the two forward barriers sharing a peer line.
#include <cassert>
#include <cstdint>
#include "common/mega_moe_balance_layout.hpp"
#include <type_traits>

#define __aicore__
#define __gm__
using GM_ADDR = unsigned char*;
constexpr uint32_t world = 32, cores = 64;
GM_ADDR g_winRankAddr_[world];
struct AivJobContext { uint32_t jobIndex, totalJobs; };
enum class MemDsbT { ALL };
constexpr int AIC = 0, g_coreType = 1, PIPE_ALL = 0;
template <MemDsbT> void DataSyncBarrier() {}
template <int> void PipeBarrier() {}
template <bool> void SyncAll() {}
void SyncTopkValidIndexSendCores(GM_ADDR, const AivJobContext&, int32_t) {}

struct StillPolling {};
int budget;
template <class T> T ReadGmByPassDCache(T* address)
{
    if (--budget < 0) throw StillPolling{};
    return *address;
}
template <class T> void WriteGmByPassDCache(T* address, T value) { *address = value; }
namespace AscendC {
using ::DataSyncBarrier;
using ::MemDsbT;
using ::ReadGmByPassDCache;
}
#include "common/mega_moe_forward_epoch.hpp"
using namespace MegaMoeImpl;
#include "rank_sync_device.hpp"

template <class F> bool completes(F operation)
{
    budget = 16;
    try {
        operation();
        return true;
    } catch (StillPolling&) {
        return false;
    }
}

// AIV1-only input advances both physical counters. Full-AIV output must
// still consume its own phase, even if the input wait saw the next arrival.
void checkPair(uint32_t rank, uint32_t peer, ForwardRankEpoch previous, bool ahead, bool paired)
{
    auto local = g_winRankAddr_[rank];
    auto* incoming = reinterpret_cast<ForwardRankEpoch*>(local) + peer * INT_CACHELINE;
    auto* outgoing = reinterpret_cast<ForwardRankEpoch*>(g_winRankAddr_[peer]) + rank * INT_CACHELINE;
    const uint32_t core = paired ? 2 * peer : peer;
    auto* counter = ForwardRankCounter(local, core);
    *counter = previous;
    *incoming = previous;
    const auto input = previous + 1;
    const auto output = input + 1;
    budget = 1;
    const int32_t tag = ForwardCountTag<true>(local, core);
    assert(tag == ((input & 0x7F) | 0x80));
    auto enter = [&] {
        if (paired) CrossRankSyncInWorldSize<true>(local, rank, world, {peer, world}, core, nullptr);
        else CrossRankSyncInWorldSize(local, rank, world, {peer, cores});
    };
    // Pause after publishing input. A stale peer must keep us polling.
    assert(!completes(enter));
    assert(*outgoing == input && *counter == previous);
    // The peer saw our input and may have overwritten its input with output.
    // Restarting the pending wait re-publishes the same input value.
    *incoming = ahead ? output : input;
#ifndef DEEPEP_MEGAMOE_W8A8_TRAINING
    if (ahead) {
        assert(!completes(enter));
        return;
    }
#endif
    assert(completes(enter));
    assert(*counter == input && ForwardCountTag<false>(local, core) == tag);
    if (paired) assert(*ForwardRankCounter(local, core + 1) == input);
    // The other physical lanes also finished input before the local join.
    *ForwardRankCounter(local, peer) = input;
    *incoming = output;
    assert(completes([&] { CrossRankSyncInWorldSize(local, rank, world, {peer, cores}); }));
    assert(*outgoing == output && *ForwardRankCounter(local, peer) == output);
}

int main()
{
    constexpr uint32_t words = RANK_SYNC_COUNTER_OFFSET_BYTES / 4 + cores * INT_CACHELINE;
    static ForwardRankEpoch windows[world][words];
    for (uint32_t rank = 0; rank < world; ++rank) g_winRankAddr_[rank] = reinterpret_cast<GM_ADDR>(windows[rank]);
#ifdef DEEPEP_MEGAMOE_W8A8_TRAINING
    static_assert(std::is_same_v<ForwardRankEpoch, uint32_t>);
    constexpr ForwardRankEpoch starts[] = {0, 126, 127, 0x7ffffffeU, 0x7fffffffU, UINT32_MAX - 1, UINT32_MAX};
#else
    static_assert(std::is_same_v<ForwardRankEpoch, int32_t>);
    constexpr ForwardRankEpoch starts[] = {0, 126, 127};
#endif
    for (auto start : starts)
        for (uint32_t rank = 0; rank < world; ++rank)
            for (uint32_t peer = 0; peer < world; ++peer)
                if (rank != peer)
                    for (int mode = 0; mode < 4; ++mode)
                        checkPair(rank, peer, start, mode & 1, mode & 2);

    // BF16 has a separate signed counter and must retain its exact wait.
    static int32_t local[words], remote[words];
    GM_ADDR bf[] = {reinterpret_cast<GM_ADDR>(local), reinterpret_cast<GM_ADDR>(remote)};
    const auto bf16 = [&] { Bf16CrossRankSyncInWorldSize(bf, bf[0], RANK_SYNC_COUNTER_OFFSET_BYTES, 0, 2, {1, 2}); };
    local[INT_CACHELINE] = 2;
    assert(!completes(bf16));
    local[INT_CACHELINE] = 1;
    assert(completes(bf16));
}
