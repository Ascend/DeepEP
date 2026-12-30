// Copyright (c) 2026, Lu Lu
#ifndef MEGA_MOE_COMBINE_PIPELINE_H
#define MEGA_MOE_COMBINE_PIPELINE_H

#include "kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp"

namespace MegaMoeImpl {

// The metadata is consumed at issue. Only row bodies and their MTE3 credits survive a transition.
class CrossExpertCombinePipeline {
public:
    __aicore__ inline bool Enabled(const Params& params) const
    {
        return UseHierarchicalRoce(params.tilingData);
    }

    // The caller has acquired this slice's GMM2-ready counter. Ownership and
    // route metadata are identical to RunTokenCombineSlice<true>.
    __aicore__ inline void IssueSlice(const MoeStageCommonConfig& common, const Params& params,
                                      const ExpertLoopState& state, uint32_t rowStart, const WorkRange& owned,
                                      int32_t rowStep = 1)
    {
        if (!initialized_) {
            const uint32_t stride = CalcGatewayCombinePacketRowBytes(common.tokenHiddenDim);
#if defined(DEEPEP_EP32_NATIVE) || defined(DEEPEP_EP32_TOKEN_PIPELINE)
            const uint32_t slots = NativeReturnSlots(stride);
#else
            const uint32_t slots = params.tilingData->bf16Decode && stride * 4U <=
                WAVE_COMBINE_UB_LIMIT - WAVE_COMBINE_UB_BASE ? 4U : 2U;
#endif
            mask_ = slots - 1U;
            buffers_ = slots == 4U ? InitWaveCombineBuffers<COMBINE_NO_QUANT, true, 4U>(common, scratch_, true)
                                    : InitWaveCombineBuffers<COMBINE_NO_QUANT, true, 2U>(common, scratch_, true);
#if defined(DEEPEP_EP32_NATIVE) || defined(DEEPEP_EP32_TOKEN_PIPELINE)
            // Direct SwiGLU uses [128,136) KiB, MX scratch starts at 192 KiB, Cube at 208 KiB.
            const uint32_t bytes = slots * buffers_.slotStrideBytes;
            independent_ = bytes <= 44U * 1024U && UsePacketizedGatewayCombine(params.tilingData);
            if (independent_)
                scratch_.rowBufferTensor = LocalTensor<bfloat16_t>(TPosition::VECIN, 140U * 1024U, bytes / 2U);
#endif
            initialized_ = true;
        }
        GlobalTensor<bfloat16_t> source;
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL)
        auto* sourceBase=state.expertIdx<8U?params.workspaceInfo.gmm2MmadResPtr:
                HeadBase(params.peermemInfo,state.expertIdx+12U)+262144U-state.expertIdx*208U*8192U;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sourceBase));
#else
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.gmm2MmadResPtr));
#endif
        const uint64_t offset = params.peermemInfo.combineSendPtr - params.peermemInfo.rankSyncInWorldPtr;
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL)
        // One metadata line per row. Preserve the original +/- step on wire.
        static_assert(META_INFO_SIZE == 8U);
        const unsigned stride = rowStep < 0 ? unsigned(-rowStep) : unsigned(rowStep);
        if (!owned.count || owned.count > WAVE_COMBINE_META_INFO_TOKEN_CAPACITY || !stride) trap();
        const auto baseRow = static_cast<uint64_t>(state.globalTokenStartIndex) + rowStart + owned.start -
                             (rowStep < 0 ? (owned.count - 1U) * stride : 0U);
        GlobalTensor<int32_t> rvmeta;
        rvmeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr));
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        // Source gather runs in ascending logical order, even for RemoteFirst.
        // Preserve its reverse indexing below. No read touches the hole.
        auto* rec = reinterpret_cast<__gm__ uint64_t*>(HeadBase(params.peermemInfo, common.rankId) + 57344U +
                                                       state.expertIdx * 64U);
        uint64_t ticket = ReadGmByPassDCache(rec);
        if (uint32_t(ticket >> 32) != params.tilingData->hierarchicalSequence) trap();
        unsigned left = uint32_t(ticket) & 65535U, right = uint32_t(ticket) >> 16;
        const unsigned first = unsigned(baseRow) - state.globalTokenStartIndex;
        if (left + right > 208U || first + (owned.count - 1) * stride >= left + right) trap();
        unsigned low = first < left ? (left - 1U - first) / stride + 1U : 0U;
        if (low > owned.count) low = owned.count;
        if (low)
            DataCopy(scratch_.metaInfoTensor, rvmeta[baseRow * META_INFO_SIZE],
                     DataCopyParams{uint16_t(low), 1U, uint16_t(stride - 1U), 0U});
        if (owned.count > low)
            DataCopy(scratch_.metaInfoTensor[low * META_INFO_SIZE],
                     rvmeta[(baseRow + low * stride + 208U - left - right) * META_INFO_SIZE],
                     DataCopyParams{uint16_t(owned.count - low), 1U, uint16_t(stride - 1U), 0U});
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
#endif
        for (uint32_t i = 0U; i < owned.count; ++i) {
            const uint32_t slot = nextSlot_;
            if (inFlight_ > mask_) RetireOldest();
            const int32_t localRow = static_cast<int32_t>(owned.start) + static_cast<int32_t>(i) * rowStep;
            const uint32_t row = rowStart + static_cast<uint32_t>(localRow);
            const uint64_t globalRow = static_cast<uint64_t>(state.globalTokenStartIndex) + row;
            // A reused slot has already retired its MTE3 completion, even across experts.
            auto send = [&](auto& route) __aicore__ {
                SendWaveCombineToken<COMBINE_NO_QUANT, false>(common, buffers_, scratch_, params, source, offset,
                                                              globalRow, route, slot);
            };
#ifdef DEEPEP_EP32_DIRECT96
            if (owned.count <= 2U && UsePacketizedGatewayCombine(params.tilingData)) {
                static_assert(META_INFO_SIZE == INT32_PER_256B && Direct96::returnWord < META_INFO_SIZE);
                auto* meta = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr);
                uint32_t word = ReadGmByPassDCache(meta + globalRow * META_INFO_SIZE + Direct96::returnWord);
                send(word);
            } else
#endif
            {
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL)
                auto route=scratch_.metaInfoTensor[(rowStep<0?owned.count-1U-i:i)*META_INFO_SIZE];
                send(route);
#else
                PreloadWaveCombineMetaInfo(params, scratch_, globalRow, 1U, 0U);
                send(scratch_.metaInfoTensor);
#endif
            }
            ++inFlight_;
            nextSlot_ = (slot + 1U) & mask_;
        }
    }

#if defined(DEEPEP_EP32_NATIVE) || defined(DEEPEP_EP32_TOKEN_PIPELINE)
    __aicore__ inline bool Independent() const { return !inFlight_ || independent_; }

    __aicore__ inline void BeforeActivation(bool direct)
    {
        if (!direct || !independent_) Drain(!direct);
    }
#endif
    __aicore__ inline bool HasPending() const { return inFlight_ != 0U; }
    __aicore__ inline void Drain(bool gmActivation = false)
    {
        if (!inFlight_) return;
        while (inFlight_) RetireOldest();
#if defined(DEEPEP_EP32_NATIVE) || defined(DEEPEP_EP32_TOKEN_PIPELINE)
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
        // The GM activation loads gate/up on MTE2 then waits MTE2_V before its first VF.
        // Direct FIX input has no such edge. Keep the explicit handoff for a shared ring.
#ifdef DEEPEP_EP32_DIRECT96
        if (!independent_)
#else
        if (!independent_ || !gmActivation)
#endif
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#endif
        nextSlot_ = 0U;
    }

private:
    WaveCombineBufferConfig buffers_{};
    WaveCombineScratch scratch_{};
    bool initialized_ = false;
#if defined(DEEPEP_EP32_NATIVE) || defined(DEEPEP_EP32_TOKEN_PIPELINE)
    bool independent_ = false;
#endif
    uint32_t mask_ = 0U, inFlight_ = 0U, nextSlot_ = 0U;

    __aicore__ inline void RetireOldest()
    {
        const uint32_t slot = (nextSlot_ - inFlight_) & mask_;
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
#if !defined(DEEPEP_EP32_NATIVE) && !defined(DEEPEP_EP32_TOKEN_PIPELINE)
        // Observe completion on Scalar as well, before allowing V/Scalar to
        // overwrite stage UB. This orders through MTE2, not a global PIPE_ALL.
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        --inFlight_;
    }
};

}  // namespace MegaMoeImpl
#endif
