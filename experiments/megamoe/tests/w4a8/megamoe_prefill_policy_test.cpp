#include <cassert>
#include <cstddef>
#include <cstdio>

#include "plan_quantized_policy.hpp"

#if __has_include("kernel_tiling/kernel_tiling.h")
#include "mega_moe_quantized_tiling.hpp"
static_assert(sizeof(MegaMoeTilingData) == 224);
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
#endif

using namespace deepep::megamoe;
using namespace MegaMoeImpl;

static_assert(PrioritizeDedupFix(false, false, false));
static_assert(PrioritizeDedupFix(false, true, false));
static_assert(PrioritizeDedupFix(true, true, true));
static_assert(!PrioritizeDedupFix(true, true, false));
static_assert(!PrioritizeDedupFix(true, false, true));

constexpr uint8_t kPipeline = DEDUP_DISPATCH | DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE | DEDUP_CACHED_PREPASS;

void CheckEp4PackedPrefill()
{
    static_assert(DEDUP_ROW_WORDS * sizeof(int32_t) == 32U);
    static_assert(EP4_PACKED_MAX_TOKENS == 8192U && EP4_PACKED_MAX_ROWS == 327680U);
    static_assert(INT_CACHELINE == 16U);
    for (uint32_t counter = 0; counter <= 2621440U; counter += INT_CACHELINE) {
        for (uint32_t tile : {0U, 1023U, 1024U, 1408U}) {
            const auto word = Ep4ReadyWord(tile, counter);
            assert(word == (((counter >> 4U) << 11U) | tile));
            assert(Ep4Counter(word) == counter);
        }
    }
    for (uint32_t flat = 0; flat <= 81919U; ++flat) {
        const auto word = (flat << EP4_RANK_BITS) | 3U | 0xfff80000U;
        assert(Ep4Flat(word) == flat);
    }
    const auto ready = Ep4ReadyWord(1408U, 2621440U);
    assert(ready == (163840U << 11U) + 1408U && (ready >> 29U) == 0U);
    assert((ready & 2047U) == 1408U && Ep4Counter(ready) == 2621440U);
    for (uint32_t row = 0U; row < (1U << 19U); ++row) {
        for (uint32_t slot = 0U; slot < EP4_TOPK; slot += 2U) {
            // Complementary high planes detect leakage into the adjacent slot.
            const uint32_t other = row ^ 0x7ffffU;
            uint32_t high = 0, upper = 0, top = 0;
            const auto pair = Ep4PackPair(row, other, slot, high, upper, top);
            const uint32_t d0 = 3U | (81919U << 2U) | (upper << 19U) | ((top & 512U) << 20U);
            const uint32_t flags = 0x1ffdU | (high << 13U) | (top << 23U);
            assert(Ep4Flat(d0) == 81919U && (d0 & 3U) == 3U && (d0 >> 30U) == 0U);
            assert(Ep4Member(pair, flags, d0, slot) == row);
            assert(Ep4Member(pair, flags, d0, slot + 1U) == other);
            if (row < (1U << 17U)) {
                high = upper = top = 0U;
                const auto narrow = Ep4PackPair(row, row, slot, high, upper, top);
                assert(upper == 0U && top == 0U);
                const uint32_t d0Narrow = 3U | (81919U << 2U);
                const uint32_t flagsNarrow = 0x1ffdU | (high << 13U);
                assert(Ep4Member(narrow, flagsNarrow, d0Narrow, slot) == row);
                assert(Ep4Member(narrow, flagsNarrow, d0Narrow, slot + 1U) == row);
            }
        }
    }
    // With slot 8 and slot 9 both at the last real row, bit 31 of flags
    // and bit 29 of rank must coexist, including an int32_t UB round trip.
    uint32_t high = 0, upper = 0, top = 0;
    const auto last = Ep4PackPair(327679U, 327679U, 8U, high, upper, top);
    const int32_t signedFlags = static_cast<int32_t>(top << 23U);
    assert(signedFlags < 0 && top == 768U);
    for (uint32_t slot : {8U, 9U}) {
        assert(Ep4Member(last, static_cast<uint32_t>(signedFlags), 1U << 29U, slot) == 327679U);
    }
    static_assert(Ep4TailSuffixSlices(0, 1) == 0);
    static_assert(Ep4TailSuffixSlices(20, 1) == 17);
    static_assert(Ep4TailSuffixSlices(15, 8) == 8);
    static_assert(Ep4TailSuffixSlices(1, 1) == 1);
    static_assert(Ep4TailSuffixSlices(20, 18) == 0);
    static_assert(Ep4TailSuffixSlices(20, 20) == 0);
    assert(DedupCombineUbBytes(2560, EP4_TOPK) == 152U * 1024U);
    assert(DedupCombineUbBytes(2560, EP4_TOPK) <= DEDUP_MIN_UB_BYTES);
    const uint32_t fixed = 128U * 3U + 512U + 2U * ((EP4_PACKED_MAX_TOKENS + 7U) / 8U * 8U);
    const uint32_t perToken = DedupGroupWords(EP4_TOPK) + 1U + EP4_TOPK * DEDUP_ROW_WORDS;
    const uint32_t capacity = (DEDUP_MIN_UB_BYTES / sizeof(int32_t) - fixed) / perToken / 32U * 32U;
    assert(fixed == EP4_PREPASS_FIXED && perToken == EP4_PREPASS_WORDS && capacity == 224U &&
           (fixed + capacity * perToken) * sizeof(int32_t) == 184704U);
    assert(DedupDeepDispatchUbBytes(EP4_PACKED_RECORD_BYTES, EP4_TOPK, EP4_PACKED_MAX_ROWS, 128U, 64U) <=
           DEDUP_MIN_UB_BYTES);
#if __has_include("kernel_tiling/kernel_tiling.h")
    MegaMoeTilingData t{};
    t.bs = 2048;
    t.aicNum = 28;
    t.blockAivNum = 56;
    t.epWorldSize = 4;
    t.moeExpertPerRank = 128;
    t.topK = 10;
    t.h = 2560;
    t.hiddenDim = 1280;
    t.maxOutputSize = 81920;
    t.dedupPipelineOpt = DEDUP_DISPATCH_DEEP;
    t.decodeEarlyShared = HEADTAIL_PREPASS | EncodeAiv0TailWaves(1U);
    auto lag = t;
    lag.bs = 1024;
    lag.dedupMode = kPipeline;
    assert(Gmm2WaveLagEnabled(lag));
    lag.sharedExpertNum = 1;
    assert(!Gmm2WaveLagEnabled(lag));
    lag.sharedExpertNum = 0;
    lag.dedupMode = DEDUP_DISPATCH;
    assert(!Gmm2WaveLagEnabled(lag));
    lag.bs = 4096;
    assert(Gmm2WaveLagEnabled(lag));
    t.dedupMode = kPipeline | DEDUP_COMPACT_ROWS | DEDUP_TAIL_HALF_WAVE;
    for (uint32_t w : {4096U, 8192U}) {
        for (uint32_t b = 511; b <= w; ++b) {
            auto test = t;
            test.bs = b;
            test.numMaxTokensPerRank = w;
            test.maxOutputSize = b * 40U;
            test.decodeEarlyShared = HEADTAIL_PREPASS;
            test.dedupMode = kPipeline | DEDUP_COMPACT_ROWS;
            const bool ok = SelectEp4S0Prefill(test, EP4_PACKED_RECORD_BYTES);
            const bool expectedOk = b >= 512U;
            assert(ok == expectedOk);
            if (ok) {
                assert(test.ep4S0Prefill == (EP4_S0_PACKED | EP4_S0_POST_FIX | EP4_S0_BATCH | EP4_S0_FAST_INIT));
                assert(test.mGroupsPerWave == EP4_S0_WAVE_GROUPS);
                assert(test.dispatchBatchSlices == 8U);
                assert(Gmm2WaveLagEnabled(test));
            }
        }
    }
    auto limit = t;
    limit.dedupMode = kPipeline;
    limit.numMaxTokensPerRank = EP4_PACKED_MAX_TOKENS;
    limit.maxOutputSize = EP4_PACKED_MAX_ROWS;
    assert(SupportsEp4S0Prefill(limit, EP4_PACKED_RECORD_BYTES));
    assert(Ep4DescriptorFits(limit));
    limit.numMaxTokensPerRank++;
    assert(!Ep4DescriptorFits(limit));
    limit.numMaxTokensPerRank--;
    for (uint32_t invalid : {0U, EP4_PACKED_MAX_ROWS + 1U}) {
        limit.maxOutputSize = invalid;
        assert(!Ep4DescriptorFits(limit));
    }
    for (auto shared : {1U, 2U, 8U}) {
        auto test = t;
        test.sharedExpertNum = shared;
        assert(!SelectEp4S0Prefill(test, EP4_PACKED_RECORD_BYTES));
        assert(!test.ep4S0Prefill);
    }
    for (auto cores : {8U, 27U, 28U, 29U, 32U}) {
        auto test = t;
        test.aicNum = cores;
        test.blockAivNum = 2U * cores;
        assert(SelectEp4S0Prefill(test, EP4_PACKED_RECORD_BYTES));
        assert(test.ep4S0Prefill == (EP4_S0_PACKED | EP4_S0_POST_FIX | EP4_S0_BATCH | EP4_S0_FAST_INIT));
    }
    for (unsigned bits = 0; bits < 16U; ++bits) {
        auto opt = t;
        opt.bs = 2048U;
        opt.numMaxTokensPerRank = 8192U;
        opt.maxOutputSize = 81920U;
        opt.dedupMode = kPipeline;
        opt.decodeEarlyShared = HEADTAIL_PREPASS;
        opt.dispatchBatchSlices = 2U;
        const bool ws = bool(bits & 1U);
        const bool fi = bool(bits & 2U);
        const bool s8 = bool(bits & 4U);
        const bool pf = bool(bits & 8U);
        assert(SelectEp4S0Prefill(opt, EP4_PACKED_RECORD_BYTES, {ws, fi, s8, pf}));
        assert(bool(opt.ep4S0Prefill & EP4_S0_WS_COMBINE) == ws);
        assert(bool(opt.ep4S0Prefill & EP4_S0_FAST_INIT) == fi);
        assert(opt.dispatchBatchSlices == (s8 ? 8U : 2U));
        assert(bool(opt.ep4S0Prefill & EP4_S0_POST_FIX) == pf);
        assert(bool(opt.ep4S0Prefill & EP4_S0_PACKED));
        assert(bool(opt.ep4S0Prefill & EP4_S0_BATCH));
    }
    t.blockAivNum = 55;
    assert(!SupportsEp4S0Prefill(t, EP4_PACKED_RECORD_BYTES));
    t.aicNum = t.blockAivNum = 0;
    assert(!SupportsEp4S0Prefill(t, EP4_PACKED_RECORD_BYTES));
#endif
}

void CheckPolicyDefaults()
{
    static_assert(ResolveBinaryToggle("0") == 0 && ResolveBinaryToggle("1") == 1 && ResolveBinaryToggle("auto") == -1 &&
                  ResolveBinaryToggle("") == -1);
    static_assert(ResolveDedupSetting("auto") == 1 && ResolveDedupSetting("both") == 1 &&
                  ResolveDedupSetting("off") == 0 && ResolveDedupSetting("dispatch") == -1 &&
                  ResolveDedupSetting("combine") == -1 && ResolveDedupSetting("invalid") == -1);

    static_assert(Ep4RouteShape(4, 128, 10, 2560));
    static_assert(!Ep4RouteShape(8, 64, 10, 2560));
    static_assert(!Ep4RouteShape(4, 64, 10, 2560));
    static_assert(!Ep4RouteShape(4, 128, 8, 2560));
    static_assert(!Ep4RouteShape(4, 128, 10, 3072));

    static_assert(!Ep4DefaultWsCombine(512U));
    static_assert(!Ep4DefaultWsCombine(1024U));
    static_assert(!Ep4DefaultWsCombine(2047U));
    static_assert(Ep4DefaultWsCombine(2048U));
    static_assert(Ep4DefaultWsCombine(4096U));
    static_assert(Ep4DefaultWsCombine(8192U));

    static_assert(Ep4DefaultSlices8(512U) && Ep4DefaultSlices8(3276U) && !Ep4DefaultSlices8(3277U) &&
                  !Ep4DefaultSlices8(4096U) && Ep4DefaultSlices8(4097U) && Ep4DefaultSlices8(8192U) &&
                  !Ep4DefaultSlices8(8193U));

    static_assert(Ep4DefaultTailHalfWaves(511U) == 0U);
    static_assert(Ep4DefaultTailHalfWaves(512U) == 0U);
    static_assert(Ep4DefaultTailHalfWaves(1023U) == 0U);
    static_assert(Ep4DefaultTailHalfWaves(1024U) == 3U);
    static_assert(Ep4DefaultTailHalfWaves(2048U) == 3U);
    static_assert(Ep4DefaultTailHalfWaves(3276U) == 3U);
    static_assert(Ep4DefaultTailHalfWaves(3277U) == 4U);
    static_assert(Ep4DefaultTailHalfWaves(4096U) == 4U);
    static_assert(Ep4DefaultTailHalfWaves(4097U) == 6U);
    static_assert(Ep4DefaultTailHalfWaves(8192U) == 6U);
    static_assert(Ep4DefaultTailHalfWaves(8193U) == 0U);

    static_assert(EP4_S0_WS_COMBINE == 16U && EP4_S0_FAST_INIT == 64U && EP4_S0_UB216 == 128U);
    static_assert(EP4_PR_ACT_ROWS == 160U && EP4_PR_ACT_QUANT_END == 206848U && EP4_PR_ACT_INPUT_END == 212992U);

    constexpr uint8_t pipeline = DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE;
    static_assert(SupportsAiv0TailWaves(pipeline));
    static_assert(!SupportsAiv0TailWaves(DEDUP_DISPATCH));
    static_assert(SupportsExtendedAiv0Tail(0, pipeline));
    static_assert(!SupportsExtendedAiv0Tail(1, pipeline));
    static_assert(!SupportsExtendedAiv0Tail(0, DEDUP_DISPATCH));

    for (uint32_t half = 0; half < 16; ++half) {
        uint8_t headTail = HEADTAIL_PREPASS | EncodeAiv0TailWaves(half / 2U);
        uint8_t mode = pipeline | ((half & 1U) ? DEDUP_TAIL_HALF_WAVE : 0U);
        struct TailPlan {
            uint32_t sharedExpertNum;
            uint8_t dedupMode, decodeEarlyShared;
        } t{0, mode, headTail};
        assert(DecodeAiv0TailHalfWaves(t) == half);
        t.sharedExpertNum = 1;
        assert(DecodeAiv0TailHalfWaves(t) == (half & 7U));
        for (uint32_t waves = 0; waves <= 8; ++waves) {
            const uint32_t whole = half / 2U;
            assert(Aiv0TailSplitWave(waves, whole) == (waves <= whole ? waves : waves - whole));
        }
    }
}

int main()
{
    CheckEp4PackedPrefill();
    CheckPolicyDefaults();
    std::printf("megamoe_prefill_policy_test: ALL PASSED\n");
    return 0;
}
