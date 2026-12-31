// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>
#include <tuple>
#include <vector>
#include <torch/extension.h>

#include <host_utils.hpp>
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"

namespace deepep::megamoe::bf16 {

int64_t balance_buffer_size(int64_t world, int64_t hidden, int64_t intermediate, int64_t home_experts,
                            int64_t replica_slots, bool zero_copy_weights = false, uint32_t grad_element_bytes = 4);
int64_t rank_planner_window_size(int64_t world, int64_t home_experts);

// One instance borrows the appended part of one SymmBuffer. Callers serialize
// it with that buffer's existing stream/lock and invoke collectives in the
// same order on every rank. Physical weights are per-call autograd state.
class BalancePlan {
public:
    BalancePlan(uintptr_t address, int64_t bytes, int64_t base_offset, int rank, int world, torch::Tensor like,
                int64_t hidden, int64_t intermediate, int64_t home_experts, int64_t replica_slots,
                bool zero_copy_weights = false, uint32_t grad_element_bytes = 4);

#if DEEPEP_MEGAMOE_BUILD_BF16_TRAIN
    void restore_replica_weights(torch::Tensor weight1, torch::Tensor weight2, torch::Tensor physical_to_logical,
                                 torch::Tensor output1, torch::Tensor output2);
    torch::Tensor make_forward_descriptor(torch::Tensor physical_to_logical, torch::Tensor ready, bool stream_weights,
                                          c10::optional<torch::Tensor> peer_home_weights = c10::nullopt);
#endif
    void enable_rank_planner();
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rank_outputs(torch::Tensor ids, bool capture = false);
    torch::Tensor rank_control(uint64_t signature, bool error);
    void rank_plan(torch::Tensor ids, torch::Tensor physical, torch::Tensor map, torch::Tensor work, int64_t capacity,
                   bool proportional = false, c10::optional<uint64_t> signature = c10::nullopt,
                   c10::optional<torch::Tensor> probabilities = c10::nullopt, bool rank_prefix = false,
                   bool integrated_admission = false, bool trap_on_failure = false);
    MegaMoeBalance::ReplicaDescriptor make_forward_descriptor(torch::Tensor mapping, torch::Tensor ready,
                                                              bool owner_push, bool staged_udma_pull,
                                                              const std::vector<uint64_t>& symmetric_weights);
    void close();
    uint32_t aic_workers() const { return platform_.aic; }
    uint64_t base_offset() const { return config_.baseOffset; }
    uint64_t buffer_bytes() const { return layout_.totalBytes; }

private:
    void CheckAlive() const;
    void CheckMap(const torch::Tensor& mapping) const;
    void CheckReplicaReady(const torch::Tensor& ready) const;
    void Record(const torch::Tensor& tensor) const;

    uintptr_t address_;
    int64_t capacity_bytes_;
    bool rank_enabled_ = false;
    PlatformInfo platform_;
    MegaMoeBalance::KernelConfig config_;
    MegaMoeBalance::WindowLayout layout_;
    torch::Tensor context_;
    torch::Tensor admission_result_;
};

}  // namespace deepep::megamoe::bf16
