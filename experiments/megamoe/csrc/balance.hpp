// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <array>
#include <cstdint>
#include <tuple>
#include <vector>
#include <torch/extension.h>

#include "host_utils.hpp"
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"

namespace deepep::megamoe::bf16 {

int64_t balance_buffer_size(int64_t world, int64_t hidden, int64_t intermediate, int64_t home_experts,
                            int64_t replica_slots);
int64_t rank_planner_window_size(int64_t world, int64_t home_experts);

// One instance borrows the appended part of one SymmBuffer. Callers serialize
// it with that buffer's existing stream/lock and invoke collectives in the
// same order on every rank. Physical weights are per-call autograd state.
class BalancePlan {
public:
    BalancePlan(uintptr_t address, int64_t bytes, int64_t base_offset, int rank, int world, torch::Tensor like,
                int64_t hidden, int64_t intermediate, int64_t home_experts, int64_t replica_slots);

#ifndef DEEPEP_MEGAMOE_MOONEP_ONLY
    std::tuple<torch::Tensor, torch::Tensor> moonep_plus(torch::Tensor counts, int64_t capacity);
#endif
    void enable_rank_planner(const std::vector<int64_t>& cost_ns = {}, int32_t planner_mode = 0,
                             bool locality_quota = false, bool fp32_dw = true, bool has_shared = true);
    void set_v4_options(int32_t planner_mode, bool locality_quota, bool fp32_dw, bool has_shared);
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rank_outputs(torch::Tensor ids, bool capture = false);
    void rank_plan(torch::Tensor ids, torch::Tensor physical, torch::Tensor map, torch::Tensor work, int64_t capacity,
                   bool proportional, bool fixed_owner, int32_t planner_mode = -1, bool locality_quota = false,
                   bool fp32_dw = true, bool has_shared = true);
    MegaMoeBalance::ReplicaDescriptor make_forward_descriptor(torch::Tensor mapping, torch::Tensor ready, bool owner_push,
                                          bool staged_udma_pull, const std::vector<uint64_t>& symmetric_weights);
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
    std::array<int32_t, 5> placement_cost_ns_{};
    int32_t v4_planner_mode_ = 0;
    bool v4_locality_quota_ = false;
    bool v4_fp32_dw_ = true;
    bool v4_has_shared_ = true;
    PlatformInfo platform_;
    MegaMoeBalance::KernelConfig config_;
    MegaMoeBalance::WindowLayout layout_;
    torch::Tensor context_;
};

}  // namespace deepep::megamoe::bf16
