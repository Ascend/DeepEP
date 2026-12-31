// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "w8a8_plan_setup.hpp"
#include "kernels/mega_moe/common/mega_moe_forward_transport.hpp"

namespace deepep::megamoe {

int64_t w8a8_training_buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                                  bool bf16_dispatch)
{
    const bool slots = (experts >= 1 && experts <= 128) ||
                       (world == 2 && experts == 256 && MegaMoeBalance::FitsBalanceSlots(world, 128, 128));
    TORCH_CHECK(world >= 2 && world <= 128 && slots && tokens >= 1 && tokens <= 65536 &&
                    topk >= 1 && topk <= 32 && topk <= world * experts && hidden >= 1024 && hidden <= 8192 &&
                    hidden % 64 == 0,
                "Invalid buffer shape");
    // The buffer outlives BS/weight-mode changes. Reserve the decode rail/count
    // layout as well; prefill continues to bind its original device offsets.
    const MegaMoeImpl::PeermemSizeParams params{
        tokens, topk, hidden, experts, world, 2, 1, true, false, MegaMoeImpl::TOPO_TYPE_MTE, true, bf16_dispatch};
    // Reserve a distinct completion word per route after Combine. This
    // space must be part of the advertised size, not implicit alignment slack.
    const int64_t ready = MegaMoeTransport::FitsFlexFold(world, experts, tokens, topk, hidden)
                              ? tokens * topk * sizeof(int32_t) : 0;
    return AlignUp<int64_t>(MegaMoeImpl::EXCEPTION_DUMP_REGION_SIZE + MegaMoeImpl::CalcPeermemLeastSize(params) + ready,
                            2LL << 20);
}

}  // namespace deepep::megamoe
