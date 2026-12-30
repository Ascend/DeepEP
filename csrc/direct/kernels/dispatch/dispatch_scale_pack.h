#pragma once

#include <cstdint>

#include "kernel_operator.h"
#include "kernels/dispatch/dispatch_diagnostics.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/vector_functions.h"

namespace ascend_deepep {

constexpr uint32_t kDispatchScalePackThreads = 128;

// Keep the exact FP32/INT32 bits for both aligned pairs and arbitrary strides.
__simt_callee__ inline void GatherDispatchScaleRows(const __gm__ uint32_t* src, __gm__ uint32_t* dst,
    const __gm__ int32_t* indices, uint32_t count, uint32_t tokens, uint32_t scales,
    uint64_t token_stride, uint64_t scale_stride, uint32_t use_uint2)
{
    if (use_uint2) {
        // Flatten only this channel. The host bounds a peer's packed bytes to
        // UINT32_MAX, so the pair count and final 128-thread step fit uint32_t.
        const uint32_t pairs = scales / 2U;
        const auto* input = reinterpret_cast<const __gm__ uint2*>(src);
        auto* output = reinterpret_cast<__gm__ uint2*>(dst);
        for (uint32_t i = threadIdx.x; i < count * pairs; i += kDispatchScalePackThreads) {
            const uint32_t row = i / pairs;
            const int32_t token = indices[row];
            if (token < 0 || uint32_t(token) >= tokens) {
                DEEPEP_DISPATCH_SIMT_TRAP("stage=scale_gather row=%u token=%d tokens=%u scales=%u",
                                          row, token, tokens, scales);
                return;
            }
            output[i] = input[uint64_t(token) * (token_stride / 2U) + i % pairs];
        }
        return;
    }
    for (uint32_t row = threadIdx.x / 32U; row < count; row += kDispatchScalePackThreads / 32U) {
        const int32_t token = indices[row];
        if (token < 0 || uint32_t(token) >= tokens) {
            DEEPEP_DISPATCH_SIMT_TRAP("stage=scale_gather row=%u token=%d tokens=%u scales=%u",
                                      row, token, tokens, scales);
            return;
        }
        for (uint32_t col = threadIdx.x % 32U; col < scales; col += 32U)
            dst[uint64_t(row) * scales + col] = src[uint64_t(token) * token_stride + uint64_t(col) * scale_stride];
    }
}

__simt_vf__ __launch_bounds__(kDispatchScalePackThreads) inline void
CopyDispatchSelfScalesVf(const __gm__ uint32_t* src, __gm__ uint32_t* dst, const __gm__ int32_t* indices,
    uint32_t count, uint32_t tokens, uint32_t scales, uint64_t token_stride, uint64_t scale_stride,
    uint32_t use_uint2)
{
    GatherDispatchScaleRows(src, dst, indices, count, tokens, scales, token_stride, scale_stride, use_uint2);
    asc_threadfence();
}

__simt_callee__ inline void GatherDispatchScaleChannel(
    const __gm__ uint32_t* src, __gm__ uint32_t* dst, const __gm__ int32_t* plan,
    uint32_t rank, uint32_t peer, uint32_t channel, uint32_t channels, uint32_t plan_stride,
    uint32_t tokens, uint32_t scales, uint64_t token_stride, uint64_t scale_stride,
    uint32_t begin, uint32_t end, uint32_t use_uint2)
{
    if (end < begin || end > tokens || (DEEPEP_CLOS_DEBUG && end - begin > plan_stride)) {
        DEEPEP_DISPATCH_SIMT_TRAP("stage=scale_prefix rank=%u peer=%u channel=%u begin=%u end=%u tokens=%u stride=%u",
                                  rank, peer, channel, begin, end, tokens, plan_stride);
        return;
    }
    if (end == begin) return;
    GatherDispatchScaleRows(src, dst + (uint64_t(peer) * tokens + begin) * scales,
        plan + (uint64_t(peer) * channels + channel) * plan_stride, end - begin, tokens, scales,
        token_stride, scale_stride, use_uint2);
}

// Build each peer's compact send order. Channels own disjoint prefix ranges;
// source views may be strided and all copies preserve the original 32-bit bits.
__simt_vf__ __launch_bounds__(kDispatchScalePackThreads) inline void
PackDispatchPeerScalesVf(const __gm__ uint32_t* src, __gm__ uint32_t* dst,
    const __gm__ int32_t* plan, const __gm__ int32_t* prefixes,
    uint32_t rank, uint32_t channels, uint32_t plan_stride,
    uint32_t tokens, uint32_t scales, uint64_t token_stride, uint64_t scale_stride,
    uint32_t first_task, uint32_t end_task, uint32_t task_step, uint32_t use_uint2)
{
    for (uint32_t task = first_task; task < end_task; task += task_step) {
        const uint32_t peer = task / channels, channel = task % channels;
        if (peer == rank) continue; // Existing local-copy owner handles self.
        const uint32_t begin = channel ? prefixes[task - 1] : 0;
        const uint32_t end = prefixes[task];
        GatherDispatchScaleChannel(src, dst, plan, rank, peer, channel, channels, plan_stride,
            tokens, scales, token_stride, scale_stride, begin, end, use_uint2);
    }
    asc_threadfence();
}

// Without helper cores, one VF handles every nonempty peer range of this sender.
// Remote ranks index the GM plan, while local sender slots index the cached UB prefixes.
__simt_vf__ __launch_bounds__(kDispatchScalePackThreads) inline void
PackDispatchScaleBatchVf(const __gm__ uint32_t* src, __gm__ uint32_t* dst, const __gm__ int32_t* plan,
    const __ubuf__ int32_t* prefixes, const __ubuf__ uint32_t* batch, uint32_t count,
    uint32_t rank, uint32_t channels, uint32_t plan_stride, uint32_t tokens, uint32_t scales,
    uint64_t token_stride, uint64_t scale_stride, uint32_t first, uint32_t limit, uint32_t use_uint2)
{
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t peer = batch[2U * i];
        const uint32_t offset = batch[2U * i + 1U];
        uint32_t previous = first ? prefixes[offset + first - 1U] : 0;
        for (uint32_t ch = first; ch < limit; ++ch) {
            const uint32_t last = prefixes[offset + ch];
            GatherDispatchScaleChannel(src, dst, plan, rank, peer, ch, channels, plan_stride,
                tokens, scales, token_stride, scale_stride, previous, last, use_uint2);
            previous = last;
        }
    }
    asc_threadfence();
}

// Normalize an arbitrary nonnegative-stride [token, scale] view into the compact
// row-major SHMEM staging consumed by both MTE and UDMA dispatch paths.
__simt_vf__ __launch_bounds__(kDispatchScalePackThreads) inline void
PackDispatchScalesSimtVf(
    const __gm__ uint32_t* src,
    __gm__ uint32_t* dst,
    uint32_t num_tokens,
    uint32_t num_scales,
    uint64_t scale_token_stride,
    uint64_t scale_hidden_stride,
    uint32_t worker_index,
    uint32_t worker_count) {
    const uint32_t thread_index = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t token = worker_index;
         token < num_tokens;
         token += worker_count) {
        for (uint32_t scale = thread_index;
             scale < num_scales;
             scale += kDispatchScalePackThreads) {
            dst[static_cast<uint64_t>(token) * num_scales + scale] = src[
                static_cast<uint64_t>(token) * scale_token_stride +
                static_cast<uint64_t>(scale) * scale_hidden_stride];
        }
    }
    asc_threadfence();
}

}  // namespace ascend_deepep
