// Copyright (c) 2026, FlexBal contributors

#include "balance.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"
#include "kernels/mega_moe/common/moonep_small_replicas.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include "check.hpp"
#include "plan.hpp"
#include "kernels/mega_moe/mc2_common/mc2_moe_context.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#ifndef DEEPEP_MEGAMOE_MOONEP_ONLY
extern "C" void moonep_placement_do(void* stream, uint8_t* counts, uint8_t* destination, uint8_t* copies,
                                     int32_t home, int32_t capacity);
#endif

extern "C" void moonep_rank_budget_do(uint32_t blocks, void* stream, uint8_t* ids, uint8_t* peers, uint8_t* mapped,
                               uint8_t* slots, uint8_t* work, int32_t rank, int32_t world, int32_t routes, int32_t home,
                               int32_t capacity, uint64_t offset, bool capture, bool proportional, bool fixed_owner,
                               int32_t row_ns, int32_t owner_replica_ns, int32_t worker_replica_ns,
                               int32_t active_ns, int32_t uncertainty_ns, int32_t homeBudget, int32_t planner_mode, bool locality_quota,
                               int32_t hidden, int32_t ffn, int32_t topk, bool fp32_dw, bool has_shared);

namespace deepep::megamoe::bf16 {
namespace {

void CheckDimensions(int64_t world, int64_t hidden, int64_t intermediate, int64_t home, int64_t replicas)
{
    TORCH_CHECK(MegaMoeBalance::SupportsWorldSize(world), "FlexBal requires EP in [2, 128]");
    TORCH_CHECK(MegaMoeBalance::FitsBalanceSlots(world, home, replicas),
                "Unsupported FlexBal home/replica slot layout");
    TORCH_CHECK(hidden > 0 && hidden <= 131072 && hidden % 256 == 0 && intermediate > 0 &&
                    intermediate <= 131072 && intermediate % 256 == 0,
                "FlexBal H and F must be multiples of 256 in [256,131072]");

}

uint8_t* Ptr(const torch::Tensor& tensor)
{
    return static_cast<uint8_t*>(tensor.data_ptr());
}

}  // namespace

int64_t balance_buffer_size(int64_t world, int64_t hidden, int64_t intermediate, int64_t home_experts,
                            int64_t replica_slots)
{
    CheckDimensions(world, hidden, intermediate, home_experts, replica_slots);
    const MegaMoeBalance::WindowLayout layout(world, hidden, intermediate, home_experts, replica_slots);
    TORCH_CHECK(layout.totalBytes <= uint64_t(std::numeric_limits<int64_t>::max()), "balance window overflow");
    return static_cast<int64_t>(layout.totalBytes);
}

int64_t rank_planner_window_size(int64_t world, int64_t home_experts)
{
    TORCH_CHECK(MegaMoeBalance::SupportsWorldSize(world) &&
                    MegaMoeBalance::FitsBalanceSlots(world, home_experts, home_experts),
                "Invalid FlexBal rank planner layout");
    return MegaMoeBalance::RankWindow(world, home_experts).bytes;
}

BalancePlan::BalancePlan(uintptr_t address, int64_t bytes, int64_t base_offset, int rank, int world,
                          torch::Tensor like, int64_t hidden, int64_t intermediate, int64_t home_experts,
                          int64_t replica_slots)
    : address_(address), capacity_bytes_(bytes),
      platform_(GetPlatformInfo()),
      config_{static_cast<uint64_t>(base_offset), static_cast<uint32_t>(rank), static_cast<uint32_t>(world),
              static_cast<uint32_t>(hidden), static_cast<uint32_t>(intermediate),
              static_cast<uint32_t>(home_experts), static_cast<uint32_t>(replica_slots)},
      layout_(world, hidden, intermediate, home_experts, replica_slots)
{
    CheckDimensions(world, hidden, intermediate, home_experts, replica_slots);
    CheckTensor(like, 2, "balance reference input");
    TORCH_CHECK(like.scalar_type() == torch::kBFloat16, "balance reference input must be BF16");
    TORCH_CHECK(address != 0 && rank >= 0 && rank < world && base_offset >= 0 && base_offset % 512 == 0,
                "invalid balance window address, rank or offset");
    TORCH_CHECK(bytes > 0 && uint64_t(bytes) <= std::numeric_limits<uintptr_t>::max() - address,
                "balance window address range overflow");
    TORCH_CHECK(bytes >= base_offset && uint64_t(bytes - base_offset) >= layout_.totalBytes,
                "symmetric buffer is too small for balance control and gradient scratch");
    TORCH_CHECK(aclshmem_my_pe() == rank && aclshmem_n_pes() == world,
                "balance identity disagrees with the root Session");
    TORCH_CHECK(platform_.aic * 2 <= MegaMoeBalance::kMaxVectorCores, "too many AIV workers for balance counters");

    Mc2Aclnn::Bf16MoeContext host{};
    host.epRankId = rank;
    host.rankSizePerServer = world;
    FillPeerAddresses(host.epHcclBuffer, reinterpret_cast<void*>(address), world);
    context_ = torch::empty({static_cast<int64_t>(sizeof(host))}, like.options().dtype(torch::kUInt8));
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(context_.data_ptr(), sizeof(host), &host, sizeof(host),
                                       ACL_MEMCPY_HOST_TO_DEVICE));
    // Construction is followed by the wrapper's collective barrier. Only the
    // control suffix is initialized; every payload byte is overwritten before use.
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(reinterpret_cast<uint8_t*>(address) + base_offset, layout_.controlBytes,
                                       0, layout_.controlBytes));
}

void BalancePlan::CheckAlive() const
{
    TORCH_CHECK(address_ != 0, "balance plan has been closed");
}

void BalancePlan::CheckMap(const torch::Tensor& mapping) const
{
    CheckTensor(mapping, 2, "physical_to_logical");
    TORCH_CHECK(mapping.device() == context_.device() && mapping.scalar_type() == torch::kInt32 &&
                    mapping.size(0) == config_.world && mapping.size(1) == config_.home + config_.replicas,
                "physical_to_logical must be int32 [world, home+replicas] on the plan device");
}

void BalancePlan::Record(const torch::Tensor& tensor) const
{
    c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), c10_npu::getCurrentNPUStream());
}

#ifndef DEEPEP_MEGAMOE_MOONEP_ONLY
std::tuple<torch::Tensor, torch::Tensor> BalancePlan::moonep_plus(torch::Tensor counts, int64_t capacity)
{
    CheckAlive();
    CheckTensor(counts, 1, "expert counts");
    TORCH_CHECK(config_.world == 8 && config_.replicas == config_.home, "MoonEP+ requires EP8 and S=L");
    TORCH_CHECK(counts.device() == context_.device() && counts.scalar_type() == torch::kInt32 &&
                counts.numel() == 8 * config_.home && capacity > 0 && capacity <= INT32_MAX,
                "invalid MoonEP+ input shape, dtype, device or capacity");
    auto destinations = torch::empty({counts.numel(), 8}, counts.options());
    auto copies = torch::empty({8, config_.home}, counts.options());
    moonep_placement_do(c10_npu::getCurrentNPUStream().stream(), Ptr(counts), Ptr(destinations),
                        Ptr(copies), config_.home, static_cast<int32_t>(capacity));
    Record(counts);
    return {destinations, copies};
}
#endif

void BalancePlan::enable_rank_planner(const std::vector<int64_t>& cost_ns, int32_t planner_mode,
                                      bool locality_quota, bool fp32_dw, bool has_shared)
{
    CheckAlive();
    TORCH_CHECK(cost_ns.empty() || planner_mode == 0,
                "cost placement and v4 placement are mutually exclusive");
    std::array<int32_t, 5> cost{};
    if (!cost_ns.empty()) {
        TORCH_CHECK(config_.world == MegaMoeBalance::kMoonEpWorld &&
                    (cost_ns.size() == 4 || cost_ns.size() == 5) && cost_ns[0] > 0,
                    "cost placement requires EP8 and four or five costs with positive row cost");
        for (size_t i = 0; i < cost_ns.size(); ++i) {
            TORCH_CHECK(cost_ns[i] >= 0 && cost_ns[i] <= INT32_MAX, "invalid rank placement cost");
            cost[i] = static_cast<int32_t>(cost_ns[i]);
        }
    }
    const uint64_t offset = config_.baseOffset + layout_.totalBytes;
    const auto bytes = rank_planner_window_size(config_.world, config_.home);
    TORCH_CHECK(!rank_enabled_ && config_.home == config_.replicas &&
                offset + bytes <= uint64_t(capacity_bytes_), "invalid rank planner window");
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(reinterpret_cast<void*>(address_ + offset),
                                       bytes, 0, bytes));
    placement_cost_ns_ = cost;
    v4_planner_mode_ = planner_mode;
    v4_locality_quota_ = locality_quota;
    v4_fp32_dw_ = fp32_dw;
    v4_has_shared_ = has_shared;
    rank_enabled_ = true;
}

void BalancePlan::set_v4_options(int32_t planner_mode, bool locality_quota, bool fp32_dw, bool has_shared)
{
    CheckAlive();
    TORCH_CHECK(!placement_cost_ns_[0] || planner_mode == 0,
                "cost placement and v4 placement are mutually exclusive");
    v4_planner_mode_ = planner_mode;
    v4_locality_quota_ = locality_quota;
    v4_fp32_dw_ = fp32_dw;
    v4_has_shared_ = has_shared;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> BalancePlan::rank_outputs(torch::Tensor ids, bool capture)
{
    CheckAlive();
    CheckTensor(ids, 2, "logical IDs");
    TORCH_CHECK(rank_enabled_ && ids.device() == context_.device() && ids.scalar_type() == torch::kInt32 &&
                ids.numel() > 0 && ids.numel() <= INT32_MAX / config_.world, "invalid rank planner input");
    const auto stride = MegaMoeBalance::RankExpertStride(config_.world, config_.home);
    const MegaMoeBalance::RankWorkspace ws(stride, config_.world);
    #ifndef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(!capture, "rank planner capture requires a Timer wheel");
#endif
    // Planner outputs are invocation-owned, including mapping retained for replay.
    // Keep separate, DMA-aligned views without three device allocations.
    const int64_t physicalWords = ids.numel();
    const int64_t mapWords = int64_t{config_.world} * 2 * config_.home;
    const int64_t mapStart = MegaMoeBalance::Align(physicalWords, 128);
    const int64_t workStart = mapStart + MegaMoeBalance::Align(mapWords, 128);
    const int64_t workWords = ws.size + (capture ? MegaMoeBalance::kRankTimerInts : 0);
    auto scratch = torch::empty({workStart + workWords}, ids.options());
    return {scratch.narrow(0, 0, physicalWords).view(ids.sizes()),
            scratch.narrow(0, mapStart, mapWords).view({config_.world, 2 * config_.home}),
            scratch.narrow(0, workStart, workWords)};
}

void BalancePlan::rank_plan(torch::Tensor ids, torch::Tensor physical, torch::Tensor map, torch::Tensor work,
                            int64_t capacity, bool proportional, bool fixed_owner, int32_t planner_mode,
                            bool locality_quota, bool fp32_dw, bool has_shared)
{
    CheckAlive();
    CheckTensor(ids, 2, "logical IDs");
    CheckTensor(physical, 2, "physical IDs");
    CheckMap(map);
    CheckTensor(work, 1, "planner workspace");
    const auto stride = MegaMoeBalance::RankExpertStride(config_.world, config_.home);
    const MegaMoeBalance::RankWorkspace ws(stride, config_.world);
    bool capture = false;
#ifdef DEEPEP_MEGAMOE_TIMER
    capture = work.numel() == ws.size + MegaMoeBalance::kRankTimerInts;
#endif
    const bool use_stored = planner_mode < 0;
    const int32_t eff_planner_mode = use_stored ? v4_planner_mode_ : planner_mode;
    const bool eff_locality_quota = use_stored ? v4_locality_quota_ : locality_quota;
    const bool eff_fp32_dw = use_stored ? v4_fp32_dw_ : fp32_dw;
    const bool eff_has_shared = use_stored ? v4_has_shared_ : has_shared;
    TORCH_CHECK(!fixed_owner || !placement_cost_ns_[0], "fixed owner and cost placement are mutually exclusive");
    TORCH_CHECK(!placement_cost_ns_[0] || eff_planner_mode == 0,
                "cost placement and v4 placement are mutually exclusive");
    TORCH_CHECK(rank_enabled_ && capacity >= ids.numel() && capacity <= INT32_MAX && ids.numel() > 0 &&
                ids.numel() <= INT32_MAX / config_.world && ids.size(1) > 0 && ids.size(1) <= 32 &&
                ids.sizes() == physical.sizes() && (work.numel() == ws.size || capture),
                "invalid rank planner dimensions or insufficient capacity");
    for (const auto* t : {&ids, &physical, &work})
        TORCH_CHECK(t->device() == context_.device() && t->scalar_type() == torch::kInt32, "invalid rank tensor");
    const auto stream = c10_npu::getCurrentNPUStream();
    for (const auto* t : {&ids, &physical, &map, &work, &context_}) Record(*t);
    const auto homeBudget = MegaMoeBalance::HomeRowBudget(config_.world, config_.home, config_.hidden, config_.ffn,
                                                          ids.size(0), ids.size(1), capacity, proportional, fixed_owner);
    moonep_rank_budget_do(MegaMoeBalance::kRankBlocks, stream.stream(), Ptr(ids), Ptr(context_), Ptr(physical),
                   Ptr(map), Ptr(work), config_.rank, config_.world, ids.numel(), config_.home, capacity,
                   config_.baseOffset + layout_.totalBytes, capture, proportional, fixed_owner,
                   placement_cost_ns_[0], placement_cost_ns_[1], placement_cost_ns_[2], placement_cost_ns_[3],
                   placement_cost_ns_[4], homeBudget, eff_planner_mode, eff_locality_quota,
                   static_cast<int32_t>(config_.hidden), static_cast<int32_t>(config_.ffn),
                   static_cast<int32_t>(ids.size(1)), eff_fp32_dw, eff_has_shared);
}

void BalancePlan::CheckReplicaReady(const torch::Tensor& ready) const
{
    CheckTensor(ready, 4, "replica ready");
    TORCH_CHECK(ready.device() == context_.device() && ready.scalar_type() == torch::kInt32 && ready.size(0) == 2 &&
                    ready.size(1) == config_.home + config_.replicas && ready.size(2) == platform_.aic &&
                    ready.size(3) == MegaMoeBalance::kReadyLineInts,
                "replica ready must be int32 [2, physical_experts, aic_workers, 16]");
}

MegaMoeBalance::ReplicaDescriptor BalancePlan::make_forward_descriptor(torch::Tensor physical_to_logical, torch::Tensor ready, bool owner_push,
                                                    bool staged_udma_pull,
                                                    const std::vector<uint64_t>& symmetric_weights)
{
    CheckAlive();
    CheckMap(physical_to_logical);
    CheckReplicaReady(ready);
    TORCH_CHECK(symmetric_weights.size() == 4 &&
                std::all_of(symmetric_weights.begin(), symmetric_weights.end(), [](uint64_t p) { return p != 0; }),
                "FlexBal requires four registered MXFP8 weight and scale addresses");
    MegaMoeBalance::ReplicaDescriptor descriptor{{
        static_cast<int64_t>(config_.baseOffset),
        owner_push ? -static_cast<int64_t>(layout_.grad1Offset) : 0,
        static_cast<int64_t>(owner_push ? layout_.grad2Offset : 0), reinterpret_cast<int64_t>(physical_to_logical.data_ptr()),
        reinterpret_cast<int64_t>(ready.data_ptr()), static_cast<int64_t>(config_.home),
        static_cast<int64_t>(config_.home + config_.replicas), static_cast<int64_t>(platform_.aic),
        0, 0, static_cast<int64_t>(staged_udma_pull)}};
    for (size_t i = 0; i < symmetric_weights.size(); ++i)
        descriptor.words[MegaMoeBalance::kSymW1 + i] = static_cast<int64_t>(symmetric_weights[i]);
    Record(physical_to_logical);
    Record(ready);
    return descriptor;
}

void BalancePlan::close()
{
    address_ = 0;
    context_ = torch::Tensor();
}

}  // namespace deepep::megamoe::bf16
