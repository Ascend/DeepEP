#pragma once

#include <atomic>
#include <cstdlib>
#include <string>
#include <string_view>

#include <c10/util/Exception.h>

#include "flexbal_train_policy.hpp"

namespace deepep::megamoe {

inline uint32_t W8A8TrainingTransport(uint32_t stages)
{
    stages = MegaMoeTransport::W8A8StageMask(stages);
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    static_assert(MegaMoeTransport::kW8A8Default == 31U);
    TORCH_CHECK(stages == 31U, "flexbal_dev requires all five UDMA stages");
    stages |= MegaMoeTransport::kW8A8UdmaTuning | MegaMoeTransport::kW8A8UdmaSchedule;
#elif defined(DEEPEP_MEGAMOE_UDMA)
    const auto enabled = [](const char* name) {
        const char* env = std::getenv(name);
        const std::string_view value = env ? env : "1";
        TORCH_CHECK(value == "0" || value == "1", name, " must be 0 or 1");
        return value == "1";
    };
    const bool tuning = enabled("DEEPEP_MEGAMOE_W8A8_UDMA_TUNING");
    const bool schedule = enabled("DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE");
    if (tuning) {
        stages |= MegaMoeTransport::kW8A8UdmaTuning;
        if (schedule) stages |= MegaMoeTransport::kW8A8UdmaSchedule;
    }
#endif
    return stages;
}

// Both symmetric payloads and each expert's dY/dX scratch have 2*H bytes
// per row. Preserve the logical H and H/32 widths inside each aligned row.
inline uint32_t W8A8MxRowBytes(uint32_t stages, MegaMoeTransport::Stage stage, uint32_t hidden, bool bf16)
{
    if (!MegaMoeTransport::UseW8A8DirectRows(stages) || !(stages & stage) || bf16 ||
        hidden < 1024U || hidden > 8192U || hidden % 64U) return 0;
    return (hidden + hidden / 32U + 127U) & ~127U;
}

// A Gate/Up pair is one job. Grow a Wave only within its current GMM1
// round budget, looking for an exact divisor of the nominal expert load.
// A dense workspace may join two interior Waves if this saves an AIC round.
template <class T>
inline void ConfigureW8A8Dispatch(T& t)
{
    const uint32_t groups = t.mGroupsPerWave;
    if (groups < 2U || groups % 2U || !t.aicNum || !t.moeExpertPerRank || t.scratchWaveSlots ||
        !MegaMoeTransport::UseW8A8UdmaSchedule(t.udmaStages) || !MegaMoeTransport::UseTunedDispatchWindow(t)) return;
    const uint64_t jobs = (uint64_t(t.hiddenDim) / 2U + 255U) / 256U;
    const uint64_t down = (uint64_t(t.h) + 255U) / 256U;
    const uint64_t rows = uint64_t(t.bs) * t.topK;
    const uint64_t unit = uint64_t(t.moeExpertPerRank) * 256U;
    const auto rounds = [&](uint64_t n) { return (n + t.aicNum - 1U) / t.aicNum; };
    const uint64_t budget = rounds(groups * jobs) * t.aicNum;
    const uint32_t limit = MegaMoeTransport::kMaxDispatchRows * t.aicNum / 256U;
    if (!rows || !jobs || !down) return;
    for (uint32_t edge = groups; edge <= limit && edge * jobs <= budget; edge += 2U) {
        if (rows % (unit * edge)) continue;
        t.mGroupsPerWave = edge;
        const uint32_t steady = 2U * edge;
        if (steady <= limit && rows % (unit * steady) == 0U &&
            (rounds(steady * jobs) < 2U * rounds(edge * jobs) || rounds(steady * down) < 2U * rounds(edge * down))) {
            t.mGroupsPerWave = steady;
            t.udmaStages |= MegaMoeTransport::kW8A8PhasedDispatch;
        }
        return;
    }
}

// Set on a real launch. Read outside the benchmark loop, without a device fence.
inline std::atomic<uint32_t> flexForwardTransportFlags = 0;
inline std::atomic<uint32_t> flexForwardMask = 0;
inline std::atomic<uint32_t> flexBackwardMask = 0;
inline std::atomic<uint32_t> flexBackwardTransportFlags = 0;

inline uint32_t FlexBackwardTransport(const MegaMoeTrainW8A8::TrainParams& a)
{
    using namespace MegaMoeTransport;
    // Optional transport overrides require the complete FlexBal pipeline.
    // The base producer/owner/dP paths also work without any overrides.
    constexpr uint32_t full = kFlexGrad | kFlexDx | kFlexDp | kFlexOwner;
    if ((a.udmaStages & full) != full ||
        !(a.shared.quantizeBackwardTokens ||
          MegaMoeTrainW8A8::HasExternalSharedBackwardOperands(a.shared))) return 0U;
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    const uint32_t flags = flexbal::DefaultBackwardFlags(a);
#else
    // An explicit per-direction preset (including all zeros) owns that
    // direction. Do not fill in missing bits from a different schedule.
    bool overridden = false;
    const auto enabled = [&](const char* name) {
        const char* value = std::getenv(name);
        if (!value || !*value) return false;
        overridden = true;
        const std::string_view mode(value);
        TORCH_CHECK(mode == "0" || mode == "1", std::string(name) + " must be 0 or 1");
        return mode == "1";
    };
    const bool ownerDp = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_DP");
    const bool balance = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_BALANCE");
    TORCH_CHECK(!balance || ownerDp, "DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_BALANCE requires BWD_OWNER_DP");
    const bool gradFirst = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_GRAD_FIRST");
    TORCH_CHECK(!gradFirst || ownerDp, "DEEPEP_MEGAMOE_FLEXBAL_BWD_GRAD_FIRST requires BWD_OWNER_DP");
    const bool dpHandoff = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_DP_HANDOFF");
    TORCH_CHECK(!dpHandoff || ownerDp, "DEEPEP_MEGAMOE_FLEXBAL_BWD_DP_HANDOFF requires BWD_OWNER_DP");
    const bool ownerSum = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_SUM");
    const bool packed = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_PACKED_PARTIALS");
    const bool prefetch = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_PREFETCH");
    TORCH_CHECK(!prefetch || (ownerSum && packed),
                "DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_PREFETCH requires BWD_OWNER_SUM and BWD_PACKED_PARTIALS");
    const bool dx32 = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_DX_32");
    const bool dxWide = enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_DX_WIDE");
    TORCH_CHECK(!(dx32 && dxWide), "DEEPEP_MEGAMOE_FLEXBAL_BWD_DX_WIDE conflicts with BWD_DX_32");
    uint32_t flags =
           (enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_QP4") ? MegaMoeTrainW8A8::kRotateTokenQp4 : 0U) |
           (enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_W1_MTE") ? MegaMoeTrainW8A8::kReplicaW1Mte : 0U) |
           (ownerDp ? MegaMoeTrainW8A8::kOwnerDp : 0U) |
           (enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_OWNER_FOLD") ? MegaMoeTrainW8A8::kOwnerFold : 0U) |
           (dx32 ? MegaMoeTrainW8A8::kDx32 : 0U) |
           (ownerSum ? MegaMoeTrainW8A8::kOwnerSum : 0U) |
           (enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_GUEST_PIPE") ? MegaMoeTrainW8A8::kGuestPipe : 0U) |
           (enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_DY_PIPE") ? MegaMoeTrainW8A8::kDyPipe : 0U) |
           (balance ? MegaMoeTrainW8A8::kOwnerBalance : 0U) |
           (enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_HP_PIPE") ? MegaMoeTrainW8A8::kHpPipe : 0U) |
           (dxWide ? MegaMoeTrainW8A8::kDxWide : 0U) |
           (packed ? MegaMoeTrainW8A8::kPackedPartials : 0U) |
           (gradFirst ? MegaMoeTrainW8A8::kGradFirst : 0U) |
           (dpHandoff ? MegaMoeTrainW8A8::kDpHandoff : 0U) |
           (prefetch ? MegaMoeTrainW8A8::kOwnerPrefetch : 0U) |
           (enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_TAIL_X") ? MegaMoeTrainW8A8::kTailX : 0U) |
           (enabled("DEEPEP_MEGAMOE_FLEXBAL_BWD_DP_OVERLAP") ? MegaMoeTrainW8A8::kDpOverlap : 0U);
    if (!overridden && UseW8A8UdmaSchedule(a.udmaStages)) flags = flexbal::DefaultBackwardFlags(a);
#endif
    return flexbal::EligibleBackwardFlags(a, flags);
}

inline uint32_t FlexLaunch(uint32_t stages, bool backward, bool eligible, bool hasFlexBal,
                           bool dedicatedSources = false, uint32_t forwardCapabilities = ~0U,
                           bool fusedForward = false)
{
    using namespace MegaMoeTransport;
    const uint32_t scheduled = W8A8TrainingTransport(stages);
    // Registered weights use a bounded Wave. Its four-wave Combine
    // budget assumes at most 24 simultaneous GETs.
    // Native can use the adaptive schedule. Eligible FlexBal backward may
    // use the source-owned 128-row dY window independently of that budget.
    const uint32_t transport = hasFlexBal ? scheduled & ~kW8A8UdmaSchedule : scheduled;
    auto& active = backward ? flexBackwardMask : flexForwardMask;
    active = 0;
    if (!backward) flexForwardTransportFlags = 0;
    // A dedicated GET lane can use the native packed X/dY layout independently
    // of Q's physical slot count, dP ownership and forward quiet protocol.
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    TORCH_CHECK(eligible && hasFlexBal && stages == kW8A8Default, "flexbal_dev requires the fused FlexBal pipeline");
    const uint32_t flags = backward ? flexbal::kBackwardPipeline : flexbal::kForwardPipeline;
    TORCH_CHECK(backward || (flags & forwardCapabilities) == flags, "Incomplete FlexBal forward pipeline");
    uint32_t internal = backward ? 0U : flexbal::kForwardPolicy;
    // The fused device entry omits progressive receipt publication and
    // polling. Never admit a fold launch that lost its final-only bit.
    TORCH_CHECK(backward || (internal & forwardCapabilities & kFlexFinalPacked),
                "flexbal_dev requires final packed reduction");
#else
    const bool sourceOnly = backward && hasFlexBal && dedicatedSources && !eligible;
    if ((!eligible && !sourceOnly) || stages != 31U || kW8A8Default != 31U) return transport;
    bool overridden = false;
    auto option = [&](const char* name, const char* fallback) -> std::string_view {
        const auto* v = std::getenv(name);
        if (!v || !*v) return fallback;
        overridden = true;
        return v;
    };
    const auto mode = option("DEEPEP_MEGAMOE_FLEXBAL_PIPELINE", "auto");
    TORCH_CHECK(mode == "auto" || mode == "optimized" || mode == "legacy", "Invalid FlexBal pipeline");
    if (mode == "legacy") return transport;
    if (sourceOnly) return scheduled;
    uint32_t flags = (backward ? 15U : 31U) << kFlexShift;
    auto off = option("DEEPEP_MEGAMOE_FLEXBAL_DISABLE", "");
    const bool ablation = !off.empty();
    while (!off.empty()) {
        const auto comma = off.find(',');
        const auto name = off.substr(0, comma);
        const char* names[] = {"produce", "fix", "combine", "fold", "shared", "grad", "dx", "dp", "owner"};
        unsigned i = 0;
        while (i < 9 && name != names[i]) ++i;
        TORCH_CHECK(i < 9, "Unknown FlexBal component");
        if (backward == (i >= 5)) flags &= ~(1U << (kFlexShift + (i % 5)));
        if (comma == std::string_view::npos) break;
        off.remove_prefix(comma + 1);
    }
    if (!backward) flags &= forwardCapabilities;
    const auto diag = option("DEEPEP_MEGAMOE_FLEXBAL_DIAGNOSTIC", "none");
    TORCH_CHECK(diag == "none" || diag == "inputs" || diag == "activation" || diag == "publish",
                "Unknown FlexBal diagnostic");
    if (!backward && diag != "none") {
        flags |= diag == "inputs" ? kDiagInputs : diag == "activation" ? kDiagActivation : kDiagPublish;
    }
    const bool direct = !backward && hasFlexBal && (flags & kFlexProduce) && UseW8A8UdmaSchedule(scheduled);
    uint32_t internal = direct ? kFlexDirectRows : 0U;
    if (direct && (flags & kFlexCombine) && diag == "none") {
        overridden = ablation;
        const auto defer = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_DEFER_QUIET", "1");
        TORCH_CHECK(defer == "0" || defer == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_DEFER_QUIET must be 0 or 1");
        if (defer == "1") internal |= kFlexDeferQuiet;
        const auto frontload = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_FRONTLOAD", "0");
        TORCH_CHECK(frontload == "0" || frontload == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_FRONTLOAD must be 0 or 1");
        if (frontload == "1") internal |= kFlexFrontload;
        const auto batch = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_META_BATCH", "0");
        TORCH_CHECK(batch == "0" || batch == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_META_BATCH must be 0 or 1");
        if (batch == "1") internal |= kFlexMetaBatch;
        const auto guestPrefix = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_GUEST_PREFIX", "0");
        TORCH_CHECK(guestPrefix == "0" || guestPrefix == "1",
                    "DEEPEP_MEGAMOE_FLEXBAL_FWD_GUEST_PREFIX must be 0 or 1");
        if (guestPrefix == "1") internal |= kFlexGuestPrefix;
        const auto peerCut = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_PEER_CUT", "0");
        TORCH_CHECK(peerCut == "0" || peerCut == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_PEER_CUT must be 0 or 1");
        if (peerCut == "1") internal |= kFlexPeerCut;
        const auto saveBatch = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_SAVE_BATCH", "0");
        TORCH_CHECK(saveBatch == "0" || saveBatch == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_SAVE_BATCH must be 0 or 1");
        if (saveBatch == "1") internal |= kFlexSaveBatch;
        const auto gmm2Lag2 = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_GMM2_LAG2", "0");
        TORCH_CHECK(gmm2Lag2 == "0" || gmm2Lag2 == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_GMM2_LAG2 must be 0 or 1");
        if (gmm2Lag2 == "1") internal |= kFlexGmm2Lag2;
        const auto routeSplit = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_ROUTE_SPLIT", "0");
        TORCH_CHECK(routeSplit == "0" || routeSplit == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_ROUTE_SPLIT must be 0 or 1");
        if (routeSplit == "1") internal |= kFlexRouteSplit;
        const auto burst8 = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_BURST8", "0");
        TORCH_CHECK(burst8 == "0" || burst8 == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_BURST8 must be 0 or 1");
        if (burst8 == "1") internal |= kFlexBurst8;
        if (flags & kFlexFix) {
            const auto carry = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_FIX_CARRY", "0");
            TORCH_CHECK(carry == "0" || carry == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_FIX_CARRY must be 0 or 1");
            if (carry == "1") internal |= kFlexFixCarry;
        }
        if (flags & kFlexFold) {
            const auto cutoff = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_FOLD_CUTOFF", "0");
            TORCH_CHECK(cutoff == "0" || cutoff == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_FOLD_CUTOFF must be 0 or 1");
            const auto finalPacked = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_FINAL_PACKED", "0");
            TORCH_CHECK(finalPacked == "0" || finalPacked == "1",
                        "DEEPEP_MEGAMOE_FLEXBAL_FWD_FINAL_PACKED must be 0 or 1");
            // No sender cutoff exists when all reductions follow the output handshake.
            if (finalPacked == "1" || !(forwardCapabilities & kFlexFoldCutoff)) internal |= kFlexFinalPacked;
            else if (cutoff == "1") internal |= kFlexFoldCutoff;
            const auto early = option("DEEPEP_MEGAMOE_FLEXBAL_FWD_SHARED_EARLY", "0");
            TORCH_CHECK(early == "0" || early == "1", "DEEPEP_MEGAMOE_FLEXBAL_FWD_SHARED_EARLY must be 0 or 1");
            if (early == "1" && (internal & kFlexFinalPacked) && (flags & kFlexShared)) internal |= kFlexSharedEarly;
        }
        // Apply defaults before the capability mask. Peer counts, UB space
        // and supported route layouts still limit each component separately.
        if (!overridden && fusedForward && (flags & flexbal::kForwardPipeline) == flexbal::kForwardPipeline &&
            (forwardCapabilities & kFlexFinalPacked)) {
            // Same validated recipe in all wheels. Preserve explicit controls,
            // ineligible layouts and the generic peer-cut default below.
            internal = flexbal::kForwardPolicy;
        } else if (!overridden) {
            internal |= kFlexFrontload | kFlexFixCarry | kFlexMetaBatch | kFlexGuestPrefix |
                        kFlexPeerCut | kFlexRouteSplit | kFlexBurst8;
            // Direct dense waves retain activation rows through the final packed
            // reduction. Use the second GMM2 queue entry where the launch
            // capability mask permits it, leaving explicit overrides intact.
            if (flags & kFlexFold) internal |= kFlexFinalPacked | kFlexSharedEarly | kFlexGmm2Lag2;
        }
    }
#endif
    if (!backward) {
        internal &= forwardCapabilities;
        // The ABI reports bits 16..29 of the forward descriptor as bits 0..13.
        flexForwardTransportFlags = internal >> 16U;
    }
    active = flags >> kFlexShift;
    return (backward ? scheduled : transport) | flags | internal;
}

}  // namespace deepep::megamoe
