// Host-side unit tests for EP4 S0 MXFP8 Turbo 4-switch suite:
//   - EP4_MXFP8_DEDUP_COMBINE (bit 3)
//   - EP4_MXFP8_COMBINE_OPT (bits 0..1: 0..3 -> 6-slot decoupled + 2656/2688/2816 B stride)
//   - EP4_MXFP8_UNPERMUTE_OPT (bit 2: fused DeQuantAccumMxFp8 + 4-ahead cross-token prefetch)
//   - EP4_GMM2_N512 (bit 4: GMM2 10xN256 -> 5xN512 L1A-resident)
//   - EP4_W0_GROUPS (bits 5..7: W0 short-wave hot-expert avoidance 6/8/10/12)

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "mega_moe_quantized_tiling.hpp"
#include "plan_quantized_policy.hpp"
#include "kernels/mega_moe/common/mega_moe_aiv0_tail.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_dedup_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_ep4_sort.hpp"
#include "kernels/mega_moe/common/mega_moe_peermem.hpp"
#include "kernels/mega_moe/common/mega_moe_workspace.hpp"

namespace {

using namespace MegaMoeImpl;
using namespace deepep::megamoe;

void TestTilingAbiAndBitPack()
{
    static_assert(sizeof(MegaMoeTilingData) == 224, "MegaMoeTilingData size must remain 224");
    static_assert(offsetof(MegaMoeTilingData, groupedMatmulMode) == 52);
    static_assert(offsetof(MegaMoeTilingData, dedupMode) == 53);
    static_assert(offsetof(MegaMoeTilingData, decodeOpt) == 54);
    static_assert(offsetof(MegaMoeTilingData, decodeEarlyShared) == 55);
    static_assert(offsetof(MegaMoeTilingData, topoType) == 56);
    static_assert(offsetof(MegaMoeTilingData, dedupPipelineOpt) == 68);
    static_assert(offsetof(MegaMoeTilingData, ep4S0Prefill) == 69);
    static_assert(offsetof(MegaMoeTilingData, ep4S0ExpOpt) == 70);
    static_assert(offsetof(MegaMoeTilingData, dispatchBatchSlices) == 71);
    static_assert(offsetof(MegaMoeTilingData, combineSyncSlotCountPerExpert) == 72);
    static_assert(offsetof(MegaMoeTilingData, isPerExpertWeightTensor) == 208);
    static_assert(offsetof(MegaMoeTilingData, sharedWeightList) == 209);
    static_assert(offsetof(MegaMoeTilingData, numMaxTokensPerRank) == 212);
    static_assert(offsetof(MegaMoeTilingData, dispatchRanksPerNode) == 216);

    assert(DecodeEp4W0Groups(0U) == 0U);
    assert(DecodeEp4W0Groups(EP4_EXP_W0_8) == 8U);

    // Default W0 short-wave policy: W0=8 at/above BS4096 ONLY when expertOrder == 0;
    // when Expert-Order reordering is active (order > 0), default W0=0 to avoid slicing Cold20 W0 head.
    static_assert(Ep4DefaultW0Groups(512U) == 0U);
    static_assert(Ep4DefaultW0Groups(1024U) == 0U);
    static_assert(Ep4DefaultW0Groups(2048U) == 0U);
    static_assert(Ep4DefaultW0Groups(4095U) == 0U);
    static_assert(Ep4DefaultW0Groups(4096U) == 8U);
    static_assert(Ep4DefaultW0Groups(8192U) == 8U);
    static_assert(Ep4DefaultW0Groups(4096U, 1) == 0U);
    static_assert(Ep4DefaultW0Groups(8192U, 2) == 0U);
}

void TestStrideUbAndPeerFit()
{
    const uint32_t base = static_cast<uint32_t>(CalcCombineTokenBytes(2560, 2, true));
    assert(base == 2656U);
    assert(Ep4Mxfp8CombineStrideBytes(base) == 2688U);
    assert(2688U % 64U == 0U);
    assert(2688U == EP4_MXFP8_COMBINE_MAX_STRIDE);
    assert(2688U < 5120U);

    // 6-slot decoupled MXFP8 Combine UB fits comfortably within 192 KiB / 216 KiB PR budget.
    const uint64_t totalUb = DedupCombineUbBytes(
        2560U, 10U, EP4_DECOUPLED_COMBINE_OUT_SLOTS, EP4_MXFP8_COMBINE_MAX_STRIDE, EP4_MXFP8_COMBINE_TEMP_BYTES);
    assert(totalUb <= DEDUP_MIN_UB_BYTES);
    assert(totalUb <= EP4_PR_UB_BYTES);
}

void TestWorkspaceAndW0WaveParity()
{
    // Verify W0 short-wave count math matches exact wave iteration.
    for (uint32_t w0 : {0U, 8U}) {
        for (uint32_t totalGroups : {1U, 6U, 7U, 20U, 26U, 120U, 263U, 510U}) {
            uint64_t waves = 0U;
            uint32_t rem = totalGroups;
            while (rem > 0U) {
                const uint32_t lim = (waves == 0U && w0 > 0U) ? w0 : 20U;
                rem = rem > lim ? rem - lim : 0U;
                ++waves;
            }
            const uint64_t formula = (w0 > 0U && totalGroups > w0)
                                         ? (1U + ((totalGroups - w0) + 19U) / 20U)
                                         : ((totalGroups + (w0 > 0U ? w0 : 20U) - 1U) / (w0 > 0U ? w0 : 20U));
            assert(waves == formula);
        }
    }

    // Verify WorkspaceInfo parity across all flag combinations.
    for (uint32_t bs : {1024U, 2048U, 4096U, 8192U}) {
        for (bool mxfp8 : {false, true}) {
            for (bool n512 : {false, true}) {
                MegaMoeTilingData t{};
                t.moeExpertPerRank = 128U;
                t.bs = bs;
                t.h = 2560U;
                t.hiddenDim = 1280U;
                t.epWorldSize = 4U;
                t.maxOutputSize = bs * 4U * 10U;
                t.topK = 10U;
                t.aicNum = 32U;
                t.blockAivNum = 64U;
                t.combineQuantMode = mxfp8 ? MXFP8_E4M3_COMM_QUANT : COMBINE_NO_QUANT;
                t.groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
                t.dedupMode = DEDUP_DISPATCH | DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE | DEDUP_CACHED_PREPASS;
                t.decodeEarlyShared = HEADTAIL_PREPASS | HEADTAIL_UNPERMUTE;
                t.topoType = TOPO_TYPE_MTE;
                t.sharedExpertNum = 0U;
                t.dedupPipelineOpt = DEDUP_DISPATCH_DEEP;
                t.ep4S0Prefill = EP4_S0_PACKED | EP4_S0_BATCH | EP4_S0_FAST_INIT |
                                 (Ep4DefaultWsCombine(bs) ? EP4_S0_WS_COMBINE : 0U);
                t.ep4S0ExpOpt = (mxfp8 ? EP4_EXP_MXFP8_DEDUP_COMBINE : 0U) |
                                (n512 ? EP4_EXP_GMM2_N512 : 0U) | EP4_EXP_W0_8;
                t.mGroupsPerWave = EP4_S0_WAVE_GROUPS;
                t.numMaxTokensPerRank = 8192U;

                WorkspaceInfo ws(nullptr, &t, 1U, true);
                assert(ws.flagResetElementCount > 0);
                assert(ws.gmm2SubmittedPtr != nullptr);
                assert(ws.gmm1MmadResPtr == ws.gmm2MmadResPtr);
                assert(ws.workspaceSize > 0);
            }
        }
    }
}

struct HostAscendCompare {
    using Vec = std::array<int32_t, 64>;
    static void Within(Vec& a, Vec& b, uint32_t flip)
    {
        for (Vec* v : {&a, &b}) {
            Vec next = *v;
            for (uint32_t lane = 0; lane < 64; ++lane) {
                const uint32_t partner = lane ^ flip;
                const int32_t lo = std::min((*v)[lane], (*v)[partner]);
                const int32_t hi = std::max((*v)[lane], (*v)[partner]);
                next[lane] = (lane < partner) ? lo : hi;
            }
            *v = next;
        }
    }
    static void Across(Vec& a, Vec& b)
    {
        Vec nextA{}, nextB{};
        for (uint32_t lane = 0; lane < 64; ++lane) {
            const int32_t other = b[63U - lane];
            nextB[lane] = std::max(a[lane], other);
            nextA[lane] = std::min(a[lane], other);
        }
        a = nextA;
        b = nextB;
    }
};

void TestEp4ExpertOrder()
{
    for (int m = 0; m <= 2; ++m) {
        const char s[2] = {static_cast<char>('0' + m), '\0'};
        assert(ResolveEp4ExpertOrder(s) == m);
    }
    assert(ResolveEp4ExpertOrder("3") == -1);
    assert(ResolveEp4ExpertOrder("-1") == -1);
    assert(ResolveEp4ExpertOrder("") == -1);
    assert(ResolveEp4ExpertOrder("auto") == -1);

    // Verify 2-bit zero-conflict encoding in prefillAiv1RowSlots[7:6].
    for (uint8_t low = 0U; low < 64U; ++low) {
        assert(DecodeEp4ExpertOrder(low) == EP4_EXPERT_ORDER_NATURAL);
    }
    const std::array<uint8_t, 3> expectedEnc = {0x00U, 0x40U, 0x80U};
    for (uint8_t mode = 0U; mode <= 2U; ++mode) {
        const uint8_t enc = EncodeEp4ExpertOrder(mode);
        assert(enc == expectedEnc[mode]);
        assert(DecodeEp4ExpertOrder(enc) == mode);
        assert((enc & 0x3FU) == 0U);
    }
    assert(EncodeEp4ExpertOrder(3U) == 0U);
    assert(DecodeEp4ExpertOrder(0xC0U) == EP4_EXPERT_ORDER_NATURAL);

    // Verify CMHC / CHMC remaps are exact bijections on [0..127]
    // and match the exact two-half 64-lane SIMD formulas used in SortEp4CountTableAscVF.
    auto verifyRemap = [](auto refFn, auto simdHalf0, auto simdHalf1) {
        std::array<bool, 128> seen{};
        for (uint32_t e = 0; e < 128; ++e) {
            const uint32_t src = refFn(e);
            const uint32_t simd = e < 64U ? simdHalf0(e) : simdHalf1(e - 64U);
            assert(src < 128U && src == simd && !seen[src]);
            seen[src] = true;
        }
    };
    verifyRemap(
        Ep4CmhcSrcIndex,
        [](uint32_t lane) { return lane < 20U ? lane : lane + 40U; },
        [](uint32_t lane) { return lane < 24U ? lane + 104U : lane - 4U; });
    verifyRemap(
        Ep4ChmcSrcIndex,
        [](uint32_t lane) { return lane < 20U ? lane : (lane < 44U ? lane + 84U : lane + 16U); },
        [](uint32_t lane) { return lane < 24U ? lane + 80U : lane - 4U; });

    // Verify SortEp4Keys<HostAscendCompare> across skewed, adversarial & random cases.
    uint32_t rng = 0x12345678U;
    auto nextRand = [&]() -> uint32_t {
        rng = rng * 1664525U + 1013904223U;
        return rng;
    };
    for (uint32_t trial = 0; trial < 120; ++trial) {
        std::array<uint32_t, 128> totals{};
        if (trial == 0) {
            totals.fill(0U);
        } else if (trial == 1) {
            totals.fill(320U);
        } else if (trial == 2) {
            for (uint32_t i = 0; i < 128; ++i) totals[i] = 1000U - i * 7U;
        } else if (trial == 3) {
            for (uint32_t i = 0; i < 128; ++i) totals[i] = (i % 4 == 0) ? 2000U : 10U;
        } else {
            for (uint32_t i = 0; i < 128; ++i) {
                // Heavy-tailed MoE routing counts (0..2500).
                const uint32_t r = nextRand() % 100U;
                totals[i] = r < 20 ? (nextRand() % 50U) : (r < 80 ? (50U + nextRand() % 450U) : (500U + nextRand() % 2000U));
            }
        }

        HostAscendCompare::Vec first{}, second{};
        for (uint32_t i = 0; i < 64; ++i) {
            first[i] = static_cast<int32_t>((totals[i] << 7U) | i);
            second[i] = static_cast<int32_t>((totals[64U + i] << 7U) | (64U + i));
        }
        // Verify stateful instance-comparator overload matches std::sort identically.
        struct HostInstanceCompare {
            uint32_t withinCalls = 0U;
            uint32_t acrossCalls = 0U;
            void Within(HostAscendCompare::Vec& a, HostAscendCompare::Vec& b, uint32_t flip)
            {
                ++withinCalls;
                HostAscendCompare::Within(a, b, flip);
            }
            void Across(HostAscendCompare::Vec& a, HostAscendCompare::Vec& b)
            {
                ++acrossCalls;
                HostAscendCompare::Across(a, b);
            }
        };
        HostInstanceCompare instCmp{};
        SortEp4Keys(first, second, instCmp);
        assert(instCmp.withinCalls == 27U && instCmp.acrossCalls == 1U);
        std::array<int32_t, 128> expected{};
        for (uint32_t i = 0; i < 128; ++i) expected[i] = static_cast<int32_t>((totals[i] << 7U) | i);
        std::sort(expected.begin(), expected.end());

        // Verify vectorized 128-byte expert-ID pack formula matches bit-shift pack with zero int32 overflow.
        std::array<int32_t, 128> asc{};
        for (uint32_t i = 0; i < 64; ++i) {
            asc[i] = first[i];
            asc[64U + i] = second[i];
        }
        auto checkPack128 = [](const std::array<int32_t, 128>& keys) {
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t b0 = static_cast<uint32_t>(keys[4U * i + 0U]) & 127U;
                const uint32_t b1 = static_cast<uint32_t>(keys[4U * i + 1U]) & 127U;
                const uint32_t b2 = static_cast<uint32_t>(keys[4U * i + 2U]) & 127U;
                const uint32_t b3 = static_cast<uint32_t>(keys[4U * i + 3U]) & 127U;
                const int32_t vecPack = static_cast<int32_t>(b0) +
                                        static_cast<int32_t>(b1) * 256 +
                                        static_cast<int32_t>(b2) * 65536 +
                                        static_cast<int32_t>(b3) * 16777216;
                const uint32_t bitPack = b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
                assert(vecPack >= 0 && static_cast<uint32_t>(vecPack) == bitPack);
            }
        };
        checkPack128(asc);
        // Extreme (127,127,127,127) boundary -> 0x7F7F7F7F (< INT32_MAX, no signed overflow).
        std::array<int32_t, 128> maxIds{};
        maxIds.fill(static_cast<int32_t>((EP4_PACKED_MAX_ROWS << 7U) | 127U));
        checkPack128(maxIds);
        // Verify lane 32..63 wrap-around packLane = lane & 31 matches reordered execToPhys.
        std::array<int32_t, 128> cmhc{};
        for (uint32_t e = 0; e < 128; ++e) cmhc[e] = asc[Ep4CmhcSrcIndex(e)];
        checkPack128(cmhc);
        for (uint32_t lane = 32U; lane < 64U; ++lane) {
            assert((lane & 31U) == lane - 32U);
        }
        for (uint32_t i = 0; i < 128; ++i) {
            assert(asc[i] == expected[i]);
            if (i > 0) assert(asc[i - 1] < asc[i]);
        }

        // Verify Mode 1 (CMHC) and Mode 2 (CHMC) bijection & band invariants.
        auto checkMappedMode = [&](auto srcFn) {
            std::array<bool, 128> seen{};
            uint64_t sum = 0U;
            uint64_t origSum = 0U;
            for (uint32_t e = 0; e < 128; ++e) {
                const uint32_t key = static_cast<uint32_t>(asc[srcFn(e)]);
                const uint32_t phys = key & 127U;
                const uint32_t cnt = key >> 7U;
                assert(phys < 128 && !seen[phys] && totals[phys] == cnt);
                seen[phys] = true;
                sum += cnt;
                origSum += totals[e];
            }
            assert(sum == origSum);
        };
        checkMappedMode(Ep4CmhcSrcIndex);
        checkMappedMode(Ep4ChmcSrcIndex);
        // Mode 1 (CMHC): Cold20 max <= Cold40 min <= Cold40 max <= Med44 min <= Med44 max <= Hot24 min.
        assert((asc[Ep4CmhcSrcIndex(19)] >> 7) <= (asc[Ep4CmhcSrcIndex(88)] >> 7));
        assert((asc[Ep4CmhcSrcIndex(127)] >> 7) <= (asc[Ep4CmhcSrcIndex(20)] >> 7));
        assert((asc[Ep4CmhcSrcIndex(63)] >> 7) <= (asc[Ep4CmhcSrcIndex(64)] >> 7));
        // Mode 2 (CHMC): Cold20 max <= Cold40 min <= Cold40 max <= Med44 min <= Med44 max <= Hot24 min.
        assert((asc[Ep4ChmcSrcIndex(19)] >> 7) <= (asc[Ep4ChmcSrcIndex(88)] >> 7));
        assert((asc[Ep4ChmcSrcIndex(127)] >> 7) <= (asc[Ep4ChmcSrcIndex(44)] >> 7));
        assert((asc[Ep4ChmcSrcIndex(87)] >> 7) <= (asc[Ep4ChmcSrcIndex(20)] >> 7));
    }

    // Verify WorkspaceInfo appends expertExecOrderPtr without shifting any existing offset.
    MegaMoeTilingData base{};
    base.moeExpertPerRank = 128U;
    base.bs = 4096U;
    base.h = 2560U;
    base.hiddenDim = 1280U;
    base.epWorldSize = 4U;
    base.maxOutputSize = 4096U * 4U * 10U;
    base.topK = 10U;
    base.aicNum = 32U;
    base.blockAivNum = 64U;
    base.combineQuantMode = COMBINE_NO_QUANT;
    base.groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
    base.dedupMode = DEDUP_DISPATCH | DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE | DEDUP_CACHED_PREPASS;
    base.decodeEarlyShared = HEADTAIL_PREPASS | HEADTAIL_UNPERMUTE;
    base.topoType = TOPO_TYPE_MTE;
    base.dedupPipelineOpt = DEDUP_DISPATCH_DEEP;
    base.ep4S0Prefill = EP4_S0_PACKED | EP4_S0_BATCH | EP4_S0_FAST_INIT | EP4_S0_WS_COMBINE;
    base.mGroupsPerWave = EP4_S0_WAVE_GROUPS;
    base.numMaxTokensPerRank = 8192U;

    WorkspaceInfo ws0(nullptr, &base, 1U, true);
    assert(ws0.expertExecOrderPtr == nullptr);
    for (uint8_t mode = 1U; mode <= 2U; ++mode) {
        MegaMoeTilingData ord = base;
        ord.prefillAiv1RowSlots = EncodeEp4ExpertOrder(mode);
        WorkspaceInfo wsOrd(nullptr, &ord, 1U, true);
        assert(wsOrd.expertExecOrderPtr == reinterpret_cast<GM_ADDR>(ws0.workspaceSize));
        assert(wsOrd.dedupRowsPtr == ws0.dedupRowsPtr);
        assert(wsOrd.dedupGroupsPtr == ws0.dedupGroupsPtr);
        assert(wsOrd.gmm1MmadResPtr == ws0.gmm1MmadResPtr);
        assert(wsOrd.workspaceSize == ws0.workspaceSize + 1024);
    }

    // Default Expert-Order v2 policy:
    //   - MXFP8: mode 1 (CMHC) across all BS (with W0=0)
    //   - Lossless BF16: mode 2 (CHMC, W0=0) for BS<3072 or BS>=6144; mode 0 (W0=8) in [3072, 6144)
    static_assert(Ep4DefaultExpertOrder(true, 512U) == 1);
    static_assert(Ep4DefaultExpertOrder(true, 1024U) == 1);
    static_assert(Ep4DefaultExpertOrder(true, 2048U) == 1);
    static_assert(Ep4DefaultExpertOrder(true, 4096U) == 1);
    static_assert(Ep4DefaultExpertOrder(true, 8192U) == 1);
    static_assert(Ep4DefaultExpertOrder(false, 512U) == 2);
    static_assert(Ep4DefaultExpertOrder(false, 1024U) == 2);
    static_assert(Ep4DefaultExpertOrder(false, 2048U) == 2);
    static_assert(Ep4DefaultExpertOrder(false, 3071U) == 2);
    static_assert(Ep4DefaultExpertOrder(false, 3072U) == 0);
    static_assert(Ep4DefaultExpertOrder(false, 4096U) == 0);
    static_assert(Ep4DefaultExpertOrder(false, 6143U) == 0);
    static_assert(Ep4DefaultExpertOrder(false, 6144U) == 2);
    static_assert(Ep4DefaultExpertOrder(false, 8192U) == 2);

    // Verify adaptive uniform-routing guard.
    static_assert(Ep4ShouldSkipReorderUniform(0U, 0U, 0U, 0U));
    static_assert(Ep4ShouldSkipReorderUniform(320U, 320U, 320U, 320U));
    static_assert(Ep4ShouldSkipReorderUniform(32U, 40U, 48U, 58U));
    static_assert(Ep4ShouldSkipReorderUniform(297U, 320U, 343U, 370U));
    static_assert(!Ep4ShouldSkipReorderUniform(300U, 300U, 300U, 900U));
    static_assert(!Ep4ShouldSkipReorderUniform(0U, 10U, 50U, 100U));
    static_assert(!Ep4ShouldSkipReorderUniform(20U, 120U, 210U, 400U));
}

void TestWrapSafeBarrierAndWsCombineCas()
{
    auto reached = [](int32_t val, int32_t target) -> bool {
        return static_cast<int32_t>(static_cast<uint32_t>(val) - static_cast<uint32_t>(target)) >= 0;
    };
    assert(!reached(0, 1));
    assert(reached(1, 1));
    assert(reached(2, 1));
    assert(reached(10, 1));
    assert(!reached(15600, 15601));
    assert(reached(15601, 15601));
    assert(reached(15602, 15601));
    // 31-bit wrap-around: INT32_MAX -> INT32_MIN.
    constexpr int32_t kMax = 0x7fffffff;
    constexpr int32_t kMin = static_cast<int32_t>(0x80000000U);
    assert(!reached(kMax, kMin));
    assert(reached(kMin, kMin));
    assert(reached(kMin + 1, kMin));

    // Stress-test lock-free packed 32-bit CAS double-ended claim protocol across two concurrent threads.
    for (uint32_t totalBatches : {1U, 2U, 3U, 17U, 64U, 192U}) {
        for (int round = 0; round < 50; ++round) {
            std::atomic<uint32_t> state{0U};
            std::vector<int> claimed(totalBatches, 0);
            std::thread aiv1([&]() {
                uint32_t f = 0U;
                while (true) {
                    uint32_t cur = state.load(std::memory_order_relaxed);
                    bool ok = false;
                    while (true) {
                        const uint32_t fc = cur & 0xFFFFU;
                        const uint32_t bc = cur >> 16U;
                        if (fc + bc >= totalBatches) break;
                        const uint32_t next = (bc << 16U) | (fc + 1U);
                        if (state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                        std::memory_order_relaxed)) {
                            ok = true;
                            break;
                        }
                    }
                    if (!ok) break;
                    claimed[f++] += 1;
                }
            });
            std::thread aiv0([&]() {
                uint32_t b = 0U;
                while (true) {
                    uint32_t cur = state.load(std::memory_order_relaxed);
                    bool ok = false;
                    while (true) {
                        const uint32_t fc = cur & 0xFFFFU;
                        const uint32_t bc = cur >> 16U;
                        if (fc + bc >= totalBatches) break;
                        const uint32_t next = ((bc + 1U) << 16U) | fc;
                        if (state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                        std::memory_order_relaxed)) {
                            ok = true;
                            break;
                        }
                    }
                    if (!ok) break;
                    claimed[totalBatches - 1U - b++] += 1;
                }
            });
            aiv1.join();
            aiv0.join();
            const uint32_t fin = state.load();
            assert((fin & 0xFFFFU) + (fin >> 16U) == totalBatches);
            for (uint32_t i = 0; i < totalBatches; ++i) {
                assert(claimed[i] == 1);
            }
        }
    }
}

}  // namespace

int main()
{
    assert(DedupCombineUbBytes(2560U, 10U) == 152U * 1024U);
    assert(DedupCombineUbBytes(2560U, 10U) <= DEDUP_MIN_UB_BYTES);
    TestTilingAbiAndBitPack();
    TestStrideUbAndPeerFit();
    TestWorkspaceAndW0WaveParity();
    TestEp4ExpertOrder();
    TestWrapSafeBarrierAndWsCombineCas();
    std::printf("megamoe_ep4_mxfp8_combine_test: ALL PASSED\n");
    return 0;
}
