// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

// Gather one group of route identities per owner. Keep DMA credits until its last use.

namespace MegaMoeImpl
{
using namespace AscendC;

// The metadata is consumed at issue. Only row bodies and their MTE3 credits survive a transition.
class PackTailReturnPipeline
{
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
            const uint32_t slots = NativeReturnSlots(stride);
            mask_ = slots - 1U;
            buffers_ = slots == 4U ? InitWaveCombineBuffers<COMBINE_NO_QUANT, true, 4U>(common, scratch_, true)
                                   : InitWaveCombineBuffers<COMBINE_NO_QUANT, true, 2U>(common, scratch_, true);
            // Direct SwiGLU uses [128,136) KiB, MX scratch starts at 192 KiB, Cube at 208 KiB.
            const uint32_t bytes = slots * buffers_.slotStrideBytes;
            independent_ = bytes <= 44U * 1024U && UsePacketizedGatewayCombine(params.tilingData);
            if (independent_)
                scratch_.rowBufferTensor = LocalTensor<bfloat16_t>(TPosition::VECIN, 140U * 1024U, bytes / 2U);
            initialized_ = true;
        }
        GlobalTensor<bfloat16_t> source;
        auto sourceBase = state.globalTokenStartIndex >= 5120U
                              ? params.workspaceInfo.gmm2MmadResPtr
                              : HeadBase(params.peermemInfo, state.expertIdx) + 262144U -
                                    uint64_t(state.globalTokenStartIndex) * 8192U;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sourceBase));
        const uint64_t offset = params.peermemInfo.combineSendPtr - params.peermemInfo.rankSyncInWorldPtr;
        static_assert(META_INFO_SIZE == 8U);
        const unsigned delta = rowStep < 0 ? unsigned(-rowStep) : unsigned(rowStep);
        if (!owned.count || owned.count > WAVE_COMBINE_META_INFO_TOKEN_CAPACITY || !delta)
            trap();
        const auto firstRow = uint64_t(state.globalTokenStartIndex) + rowStart + owned.start -
                              (rowStep < 0 ? (owned.count - 1U) * delta : 0U);
        const bool extension = firstRow >= 5120U;
        auto* directory = reinterpret_cast<__gm__ uint64_t*>(HeadBase(params.peermemInfo, common.rankId) + 57344U +
                                                             state.expertIdx * 64U);
        unsigned begin = unsigned(firstRow);
        if (!extension && common.rankId < 16U) {
            // Only the other host's rows enter the wire path for the first
            // M tile. Their physical indices are right-aligned at landing.
            const uint64_t frozen = ReadGmByPassDCache(directory);
            if (unsigned(frozen >> 32U) != params.tilingData->hierarchicalSequence)
                trap();
            begin += 256U - (unsigned(frozen) & 65535U) - (unsigned(frozen) >> 16U);
        }
        GlobalTensor<int32_t> meta;
        meta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr));
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        DataCopy(scratch_.metaInfoTensor, meta[uint64_t(begin) * META_INFO_SIZE],
                 DataCopyParams{uint16_t(owned.count), 1U, uint16_t(delta - 1U), 0U});
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        for (uint32_t i = 0U; i < owned.count; ++i) {
            const uint32_t slot = nextSlot_;
            if (inFlight_ > mask_)
                RetireOldest();
            const int32_t localRow = static_cast<int32_t>(owned.start) + static_cast<int32_t>(i) * rowStep;
            const uint32_t row = rowStart + static_cast<uint32_t>(localRow);
            const uint64_t globalRow = static_cast<uint64_t>(state.globalTokenStartIndex) + row;
            // A reused slot has already retired its MTE3 completion, even across experts.
            auto send = [&](auto& route) __aicore__ {
                SendWaveCombineToken<COMBINE_NO_QUANT, false>(common, buffers_, scratch_, params, source, offset,
                                                              globalRow, route, slot);
            };
            {
                auto route = scratch_.metaInfoTensor[(rowStep < 0 ? owned.count - 1U - i : i) * META_INFO_SIZE];
                if (extension && ((unsigned(route.GetValue(RANK_ID)) ^ common.rankId) & 16U) == 0U) {
                    // Retain the immutable original route in GM. Only the local
                    // send address uses the origin's allocated output slot.
                    const unsigned dst = unsigned(route.GetValue(7U));
                    if (dst >= 4096U)
                        trap();
                    route.SetValue(TOKEN_ID, dst >> 3);
                    route.SetValue(TOPK_INDEX, dst & 7U);
                }
                send(route);
            }
            ++inFlight_;
            nextSlot_ = (slot + 1U) & mask_;
        }
    }

    __aicore__ inline bool Independent() const
    {
        return !inFlight_ || independent_;
    }

    __aicore__ inline bool HasPending() const
    {
        return inFlight_ != 0U;
    }
    __aicore__ inline void Drain(bool gmActivation = false)
    {
        if (!inFlight_)
            return;
        while (inFlight_)
            RetireOldest();
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
        // The GM activation loads gate/up on MTE2 then waits MTE2_V before its first VF.
        // Direct FIX input has no such edge. Keep the explicit handoff for a shared ring.
        if (!independent_ || !gmActivation)
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        nextSlot_ = 0U;
    }

  private:
    WaveCombineBufferConfig buffers_{};
    WaveCombineScratch scratch_{};
    bool initialized_ = false;
    bool independent_ = false;
    uint32_t mask_ = 0U, inFlight_ = 0U, nextSlot_ = 0U;

    __aicore__ inline void RetireOldest()
    {
        const uint32_t slot = (nextSlot_ - inFlight_) & mask_;
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
        --inFlight_;
    }
};

} // namespace MegaMoeImpl
