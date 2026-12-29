// Byte offsets relative to the registered start of one W4 view.
#pragma once
#include <cstdint>

namespace MegaMoePanel {
#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_WINDOW_FN __host__ __aicore__ static constexpr
#else
#define MEGAMOE_WINDOW_FN static constexpr
#endif

struct Window {
    static constexpr uint32_t Rows = 1024;
    // Fixed storage bounds. The number of ranks and the expert pitch come
    // from the plan; output assignment still uses both AIVs on 32 cores.
    static constexpr uint32_t Peers = 64;
    static constexpr uint32_t MatrixCores = 32;
    static constexpr uint32_t VectorCores = 2 * MatrixCores;
    // The registered pair of CLOS planes has a 3:1 bandwidth ratio.
    static constexpr uint32_t HostRanks = 8;
    static constexpr uint32_t WideSenders = MatrixCores / 4U * 3U;
    static_assert(MatrixCores % 4U == 0 && MatrixCores / 4U <= HostRanks);
    static constexpr uint32_t MaxExperts = 1024;
    static constexpr uint32_t MaxLocal = 128;
    static constexpr uint32_t MaxWidth = 8192;
    static constexpr uint32_t MaxRoutes = 16;
    static constexpr uint32_t RoutePitch = Rows * sizeof(uint64_t);
    static constexpr uint32_t Directory = 128 * 1024;
    static constexpr uint32_t CountPage = MaxExperts * sizeof(uint32_t);
    static constexpr uint32_t Records = Directory + 2 * CountPage;
    static constexpr uint32_t RecordPage = RoutePitch * MaxExperts;
    static constexpr uint32_t Input = 24 << 20;
    // One 64-bit head per (source, expert) for every launch. Keep both
    // generations in the gap after the panel counters, outside the row lists.
    static constexpr uint32_t HeadPage = MaxExperts * sizeof(uint64_t);
    static constexpr uint32_t Heads = Input - 2 * HeadPage;
    static constexpr uint32_t Ready = 34 << 20;
    static constexpr uint32_t Statistics = 35 << 20;
    static constexpr uint32_t Results = 38 << 20;

    MEGAMOE_WINDOW_FN bool singleOwner(uint32_t bs)
    {
        return bs <= VectorCores;
    }

    // Table rows 0 and 1 hold the wide and narrow peer maps. Extra wide
    // rows supply distinct send queues without changing either peer map.
    struct SenderQueue {
        uint32_t plane, tableRow, peer;
    };

    MEGAMOE_WINDOW_FN SenderQueue senderQueue(uint32_t core, uint32_t rank, uint32_t world)
    {
        const uint32_t lane = (core + rank / HostRanks) % MatrixCores;
        const uint32_t plane = (lane % 4U == 3U);
        const uint32_t slot = plane ? lane / 4U : (lane / 4U) * 3U + lane % 4U;
        const uint32_t peers = world - HostRanks;
        const uint32_t group = slot / peers;
        const uint32_t peer = slot - group * peers;
        return {plane, group ? group + 1U : plane, peer < rank / HostRanks * HostRanks ? peer : peer + HostRanks};
    }

    MEGAMOE_WINDOW_FN bool validGroup(int64_t world, int64_t local)
    {
        return world >= 2 && world <= Peers && (world <= 8 || world % 8 == 0) && local >= 1 && local <= MaxLocal &&
               world * local <= MaxExperts;
    }
    MEGAMOE_WINDOW_FN bool fits(int64_t h, int64_t k, int64_t shared = 0)
    {
        return h >= 1024 && h <= MaxWidth && h % 512 == 0 && k >= 1 && k <= MaxRoutes && (shared == 0 || shared == 1) &&
               (k + shared) * h * 2 <= (208 << 10);
    }
    MEGAMOE_WINDOW_FN uint32_t bankBytes(uint32_t h, uint32_t k)
    {
        return Rows * h * k * 2U;
    }
    MEGAMOE_WINDOW_FN uint32_t bytes(uint32_t h, uint32_t k)
    {
        return Results + 2U * bankBytes(h, k);
    }

    static_assert(Records + 2 * RecordPage <= Input);
    static_assert(Input + Rows * (MaxWidth + MaxWidth / 32) <= Ready);
    static_assert(Ready + 2 * Rows * 32 <= Statistics);
};
#undef MEGAMOE_WINDOW_FN
}  // namespace MegaMoePanel
