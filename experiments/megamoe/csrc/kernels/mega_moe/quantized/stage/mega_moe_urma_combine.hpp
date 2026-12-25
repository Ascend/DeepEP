// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "mega_moe_gmm2_combine.hpp"
#include "shmem.h"

namespace MegaMoeOptimizedImpl {

// Each peer is owned by one AIV1 for the entire invocation. In particular, neither
// reordering experts nor changing the number of rows may create a second SQ writer.
__aicore__ inline uint32_t CombineQp(const MoeStageCommonConfig& common, const AivJobContext& job)
{
    const bool dual = common.worldSize == 32U || common.worldSize == 64U;
    return dual && job.jobIndex % 4U == common.rankId % 4U ? 1U : 0U;
}

__aicore__ inline void DrainUrmaPeers(const MoeStageCommonConfig& common, const AivJobContext& job, uint64_t pending)
{
    for (uint32_t peer = job.jobIndex; peer < common.worldSize; peer += job.totalJobs) {
        if ((pending & (1ULL << peer)) != 0U) {
            aclshmemx_udma_qp_quiet(peer, CombineQp(common, job));
        }
    }
}

__aicore__ inline uint32_t ContiguousReturnRows(const Params& params, uint64_t first, uint32_t limit,
                                                uint32_t peer, uint64_t destination)
{
    uint32_t count = 1U;
    while (count < limit) {
        const auto next = CombineImpl::LoadGmCombineTokenRoute(params, first + count);
        if (next.dstRankId != peer || CombineImpl::GetCombineDstRowIndex(next, params) != destination + count) break;
        ++count;
    }
    return count;
}

__aicore__ inline void CombineReadyRows(const Params& params, const MoeStageCommonConfig& common,
                                       const AivJobContext& job, const GMMAddrInfo& addr, uint32_t rows,
                                       uint32_t tilesPerGroup, uint64_t& pending)
{
    if (job.jobIndex >= common.worldSize) return;
    const uint32_t rowBytes = common.tokenHiddenDim * sizeof(bfloat16_t);
    const uint32_t width = common.tokenNum >= 128U && common.tokenNum <= 512U ? 4U : 1U;
    const uint64_t first = (addr.metaInfoGlobal - params.workspaceInfo.metaInfoPtr) / (META_INFO_SIZE * sizeof(int32_t));
    const uint64_t base = params.peermemInfo.combineSendPtr - params.peermemInfo.rankSyncInWorldPtr;
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(addr.gmm2OutGlobal));
    WaveCombineScratch scratch;
    const auto buffers = InitWaveCombineBuffers<false, 2U>(common, scratch);
    uint32_t issued = 0;
    for (uint32_t start = 0; start < rows; start += L1_TILE_M_256) {
        WaitUntilGmFlagAtLeast(addr.gmm2CombineSyncCounter + start / L1_TILE_M_256 * INT_CACHELINE, tilesPerGroup);
        const uint32_t end = start + L1_TILE_M_256 < rows ? start + L1_TILE_M_256 : rows;
        for (uint32_t row = start; row < end; ++row) {
            const auto route = CombineImpl::LoadGmCombineTokenRoute(params, first + row);
            const uint32_t peer = route.dstRankId;
            if (peer % job.totalJobs != job.jobIndex) continue;
            if (params.tilingData->combineLocalPeers & (1ULL << peer)) {
                if (issued < buffers.rowBufferCount) {
                    SendWaveCombineToken<false>(common, buffers, scratch, params, output, base, row, route, issued);
                } else {
                    SendWaveCombineToken<true>(common, buffers, scratch, params, output, base, row, route,
                                               issued % buffers.rowBufferCount);
                }
                ++issued;
                continue;
            }
            const uint64_t dst = CombineImpl::GetCombineDstRowIndex(route, params);
            const uint32_t limit = end - row < width ? end - row : width;
            const uint32_t count = ContiguousReturnRows(params, first + row, limit, peer, dst);
            // SHMEM translates the local symmetric destination. Do not pre-translate it to the remote MTE address.
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(
                params.peermemInfo.combineSendPtr + dst * rowBytes,
                addr.gmm2OutGlobal + static_cast<uint64_t>(row) * rowBytes, nullptr, count * rowBytes, peer,
                CombineQp(common, job), 0U);
            pending |= 1ULL << peer;
            row += count - 1U;
        }
    }
    DrainCombineRowBuffers(issued, buffers.rowBufferCount, buffers.eventBase);
}

}  // namespace MegaMoeOptimizedImpl
