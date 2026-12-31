// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include "plan.hpp"
#include "host_utils.hpp"
#include "balance.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"
#if DEEPEP_MEGAMOE_BUILD_INFERENCE
#include "plan_urma.hpp"
#include "jit/mega_moe_jit.hpp"
#endif
#include "shmem.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_constants_quant.hpp"
#include "kernels/mega_moe/common/mega_moe_transport.hpp"

#if DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN
#include "w8a8_udma_policy.hpp"
#include "kernels/mega_moe/common/mega_moe_stage_mx.hpp"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <c10/core/DeviceGuard.h>
extern "C" void stage_mx_replica_do(void*, const MegaMoeImpl::StageMxArgs*);

static void StageMxReplica(const std::vector<torch::Tensor>& src, const std::vector<torch::Tensor>& dst)
{
    TORCH_CHECK(src.size() == dst.size() && (src.size() == 4 || src.size() == 8),
                "Expected one or two sets of four MXFP8 planes");
    MegaMoeImpl::StageMxArgs args{};
    args.count = src.size();
    const auto device = src.front().device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "Expected NPU weights");
    const c10::DeviceGuard guard(device);
    for (size_t i = 0; i < src.size(); ++i) {
        const auto& a = src[i];
        const auto& b = dst[i];
        TORCH_CHECK(a.device() == device && b.device() == device && a.is_contiguous() && b.is_contiguous() &&
                    a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() && a.element_size() == 1 &&
                    a.numel() > 0 && a.numel() % 32 == 0, "Invalid MXFP8 staging plane");
        args.sources[i] = reinterpret_cast<uint64_t>(a.data_ptr());
        args.destinations[i] = reinterpret_cast<uint64_t>(b.data_ptr());
        args.bytes[i] = a.numel();
    }
    for (size_t i = 0; i < src.size(); ++i) {
        for (size_t j = 0; j < src.size(); ++j) {
            const auto begin = args.destinations[i], end = begin + args.bytes[i];
            TORCH_CHECK(end <= args.sources[j] || begin >= args.sources[j] + args.bytes[j],
                        "Staging would overwrite an input plane");
            TORCH_CHECK(i == j || end <= args.destinations[j] || begin >= args.destinations[j] + args.bytes[j],
                        "Overlapping staging destinations");
        }
    }
    stage_mx_replica_do(c10_npu::getCurrentNPUStream().stream(), &args);
}
#endif

namespace deepep::megamoe {
void BindWaveWindow(pybind11::module_&);
void BindClock(pybind11::module_&);
}  // namespace deepep::megamoe
namespace py = pybind11;

PYBIND11_MODULE(_C, module)
{
    module.attr("api_protocol") = 17;
    module.attr("build_mode") = DEEPEP_MEGAMOE_BUILD_MODE;
    module.attr("inference_enabled") = bool(DEEPEP_MEGAMOE_BUILD_INFERENCE);
    module.attr("w8a8_training_enabled") = bool(DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN);
    module.attr("bf16_training_enabled") = bool(DEEPEP_MEGAMOE_BUILD_BF16_TRAIN);
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    module.attr("timer_detail_enabled") = true;
#else
    module.attr("timer_detail_enabled") = false;
#endif
    module.attr("quantized_enabled") = bool(DEEPEP_MEGAMOE_BUILD_INFERENCE);
    module.attr("jit_enabled") = bool(DEEPEP_MEGAMOE_BUILD_INFERENCE);
    module.attr("bf16_enabled") = bool(DEEPEP_MEGAMOE_BUILD_BF16_TRAIN);
#if DEEPEP_MEGAMOE_BUILD_INFERENCE
    deepep::megamoe::BindWaveWindow(module);
    deepep::megamoe::BindClock(module);
    module.def("_is_28_core", []() { return deepep::megamoe::Is28Core(); });
    module.def("ll_device_supported", []() {
        const auto p = deepep::megamoe::GetPlatformInfo();
        return deepep::megamoe::Is28Core(p) || (p.aic == 32 && p.aiv == 64 && p.block_dim == 32);
    });
    module.def("init_megamoe_jit", &deepep::megamoe::init_mega_moe_jit, py::arg("package_root"),
               py::arg("ascend_home") = "");
#endif
    module.def("_symmetric_weight_view", [](const torch::Tensor& like, uintptr_t address,
                                            const std::vector<int64_t>& shape, torch::ScalarType dtype,
                                            const py::capsule& capsule) {
        auto owner = *capsule.get_pointer<std::shared_ptr<void>>();
        return at_npu::native::from_blob(reinterpret_cast<void*>(address), shape,
                                         [owner = std::move(owner)](void*) {}, like.options().dtype(dtype));
    });
    module.attr("bf16_default_udma_stages") = MegaMoeTransport::kBF16Default;
    module.attr("w8a8_default_udma_stages") = MegaMoeTransport::kW8A8Default;
#ifdef DEEPEP_MEGAMOE_UDMA
    module.def("training_udma_qps", [] { return deepep::megamoe::GetPlatformInfo().aic; });
#endif

#if DEEPEP_MEGAMOE_BUILD_BF16_TRAIN || DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN
    module.attr("rank_planner_window_bytes") = MegaMoeBalance::kRankWindowBytes;
#ifdef DEEPEP_MEGAMOE_TIMER
#define DEEPEP_RANK_LABEL(name) #name,
    module.attr("rank_timer_marks") = std::vector<std::string>{DEEPEP_RANK_MARKS(DEEPEP_RANK_LABEL)};
#undef DEEPEP_RANK_LABEL
    module.attr("rank_timer_lanes") = MegaMoeBalance::kRankBlocks;
#endif
    module.attr("w8a8_balance_protocol") = 5;
    module.def("rank_window_size", [](uint32_t world, uint32_t home) {
        return MegaMoeBalance::RankWindow(world, world == 8 ? MegaMoeBalance::kMaxHomeExperts : home).bytes;
    });
    module.def("rank_planner_window_size", &deepep::megamoe::bf16::rank_planner_window_size,
               py::arg("world"), py::arg("home_experts"));
    module.attr("max_balance_ep_ranks") = MegaMoeBalance::kMaxWorld;
    module.def("bf16_balance_buffer_size", &deepep::megamoe::bf16::balance_buffer_size, py::arg("world"),
               py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"), py::arg("replica_slots"),
               py::arg("zero_copy_weights") = false, py::arg("grad_element_bytes") = 4U);
    auto replica_cls = py::class_<MegaMoeBalance::ReplicaDescriptor>(module, "ReplicaDescriptor");
    module.attr("_ReplicaDescriptor") = replica_cls;
    using deepep::megamoe::bf16::BalancePlan;
    py::class_<BalancePlan>(module, "BalancePlan")
        .def(py::init<uintptr_t, int64_t, int64_t, int, int, torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool,
                      uint32_t>(),
             py::arg("address"), py::arg("bytes"), py::arg("base_offset"), py::arg("rank"), py::arg("world"),
             py::arg("like"), py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"),
             py::arg("replica_slots"), py::arg("zero_copy_weights") = false, py::arg("grad_element_bytes") = 4U)
        .def("enable_rank_planner", &BalancePlan::enable_rank_planner,
             py::arg("cost_ns") = std::vector<int64_t>{}, py::arg("planner_mode") = 0,
             py::arg("locality_quota") = false, py::arg("fp32_dw") = true, py::arg("has_shared") = true)
        .def("set_v4_options", &BalancePlan::set_v4_options, py::arg("planner_mode"), py::arg("locality_quota"),
             py::arg("fp32_dw") = true, py::arg("has_shared") = true)
        .def("rank_control", &BalancePlan::rank_control)
        .def("rank_outputs", &BalancePlan::rank_outputs, py::arg("ids"), py::arg("capture") = false)
        .def("rank_plan", &BalancePlan::rank_plan, py::arg("ids"), py::arg("physical"), py::arg("mapping"),
             py::arg("work"), py::arg("capacity"), py::arg("proportional") = false, py::arg("fixed_owner") = false,
             py::arg("planner_mode") = -1, py::arg("locality_quota") = false, py::arg("fp32_dw") = true,
             py::arg("has_shared") = true, py::arg("signature") = c10::nullopt,
             py::arg("probabilities") = c10::nullopt, py::arg("rank_prefix") = false,
             py::arg("integrated_admission") = false, py::arg("trap_on_failure") = false)
#if DEEPEP_MEGAMOE_BUILD_BF16_TRAIN
        .def("moonep_plus", &BalancePlan::moonep_plus)
        .def("publish_weights", &BalancePlan::publish_weights, py::arg("weight1"), py::arg("weight2"),
             py::arg("map") = c10::nullopt)
        .def("restore_replica_weights", &BalancePlan::restore_replica_weights, py::arg("weight1"), py::arg("weight2"),
             py::arg("physical_to_logical"), py::arg("output1"), py::arg("output2"))
        .def("make_forward_descriptor",
             py::overload_cast<torch::Tensor, torch::Tensor, bool, c10::optional<torch::Tensor>>(
                 &BalancePlan::make_forward_descriptor),
             py::arg("physical_to_logical"), py::arg("ready"), py::arg("stream_weights") = false,
             py::arg("peer_home_weights") = c10::nullopt)
        .def("reduce_gradients", &BalancePlan::reduce_gradients, py::arg("grad1"), py::arg("grad2"),
             py::arg("physical_to_logical"))
#endif
        .def("make_forward_descriptor",
             py::overload_cast<torch::Tensor, torch::Tensor, bool, bool, const std::vector<uint64_t>&>(
                 &BalancePlan::make_forward_descriptor),
             py::arg("mapping"), py::arg("ready"), py::arg("owner_push"), py::arg("staged_udma_pull"),
             py::arg("symmetric_weights"))
        .def_property_readonly("aic_workers", &BalancePlan::aic_workers)
        .def_property_readonly("base_offset", &BalancePlan::base_offset)
        .def_property_readonly("buffer_bytes", &BalancePlan::buffer_bytes)
        .def("close", &BalancePlan::close);
#endif

#if DEEPEP_MEGAMOE_BUILD_INFERENCE || DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN
    using deepep::megamoe::Plan;
#if DEEPEP_MEGAMOE_BUILD_INFERENCE
    module.attr("small_batch_max_tokens") = MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS;
    module.def("buffer_size", &deepep::megamoe::buffer_size, py::arg("world"), py::arg("experts"), py::arg("tokens"),
               py::arg("topk"), py::arg("hidden"), py::arg("require_optimized") = false, py::arg("backend") = "mte",
               py::arg("route_weight_before_quant") = false, py::arg("is_a4w4") = false, py::arg("native_ll") = false,
               py::arg("double_combine") = false);
    module.def("max_workspace_bytes", &deepep::megamoe::max_workspace_bytes, py::arg("hidden"), py::arg("intermediate"),
               py::arg("topk"), py::arg("experts"), py::arg("world"), py::arg("max_tokens"), py::arg("is_a8w4"),
               py::arg("shared_experts"), py::arg("ranks_per_node"), py::arg("route_weight_before_quant") = false,
               py::arg("variable_token_counts") = false, py::arg("include_urma") = false,
               py::arg("shared_intermediate") = 0, py::arg("include_mte") = true, py::arg("is_a4w4") = false,
               py::arg("native_ll") = false, py::arg("banked") = false);
    module.def("allocate_timer", &deepep::megamoe::allocate_timer, py::arg("example"), py::arg("backend") = "mte");
    module.def("_prefix_capacity", &deepep::megamoe::prefix_capacity);
    module.def("_inference_max_recv_tokens", &deepep::megamoe::InferenceMaxRecvTokens);
#endif
#if DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN
    module.def("flexbal_pipeline_masks", [] {
        return py::make_tuple(deepep::megamoe::flexForwardMask.load(), deepep::megamoe::flexBackwardMask.load());
    });
    module.def("flexbal_forward_transport_flags", [] {
        return deepep::megamoe::flexForwardTransportFlags.load(std::memory_order_relaxed);
    });
    module.def("flexbal_backward_transport_flags", [] {
        return deepep::megamoe::flexBackwardTransportFlags.load(std::memory_order_relaxed);
    });
    module.def("_stage_mx_replica", &StageMxReplica);
    module.def("w8a8_training_buffer_size", &deepep::megamoe::w8a8_training_buffer_size, py::arg("ep"),
               py::arg("experts"), py::arg("tokens"), py::arg("topk"), py::arg("hidden"),
               py::arg("save_dispatched_x") = true);
    module.def("quantize_shared_w8a8_2d", &deepep::megamoe::QuantizeSharedW8A8);
    using deepep::megamoe::StreamAllocations;
    using deepep::megamoe::W8A8ForwardState;
    py::class_<StreamAllocations>(module, "_StreamAllocations")
        .def(py::init<>())
        .def("remember", [](StreamAllocations& owner, const std::vector<torch::Tensor>& tensors) {
            for (const auto& tensor : tensors) owner.RememberAllocation(tensor);
        });
    py::class_<W8A8ForwardState>(module, "W8A8ForwardState")
        .def_readonly("counts", &W8A8ForwardState::counts)
        .def_readonly("offsets", &W8A8ForwardState::offsets)
        .def_readonly("dispatch", &W8A8ForwardState::dispatch)
        .def_readonly("scales", &W8A8ForwardState::scales)
        .def_readonly("routes", &W8A8ForwardState::routes)
        .def_readonly("gate_up", &W8A8ForwardState::gate_up)
        .def_readonly("timer", &W8A8ForwardState::timer);
#endif
    py::class_<Plan>(module, "Plan")
        .def(py::init<torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, uint64_t,
                      uint64_t, int64_t, int64_t, bool, bool, c10::optional<torch::Tensor>, const std::string&,
                      c10::optional<torch::Tensor>, int64_t, bool, uint64_t, uint32_t, bool, uint32_t, bool, bool,
                      int64_t, bool>(),
             py::arg("example"), py::arg("intermediate"), py::arg("topk"), py::arg("experts"), py::arg("world"),
             py::arg("max_tokens"), py::arg("is_a8w4"), py::arg("shared_experts"), py::arg("ranks_per_node"),
             py::arg("ffts"), py::arg("symmetric_address"), py::arg("symmetric_bytes"), py::arg("local_rank") = -1,
             py::arg("route_weight_before_quant") = false, py::arg("variable_token_counts") = false,
             py::arg("workspace_hint") = py::none(), py::arg("backend") = "mte", py::arg("context_hint") = py::none(),
             py::arg("shared_intermediate") = 0, py::arg("is_a4w4") = false, py::arg("ll_channels") = 0,
             py::arg("protocol_bs") = 0, py::arg("all_equal") = false, py::arg("wave_rows") = 0,
             py::arg("prefix_capable") = false, py::arg("w8a8_training") = false, py::arg("max_recv_tokens") = 0,
             py::arg("route_weight_before_gmm2") = false)
#if DEEPEP_MEGAMOE_BUILD_INFERENCE
        .def_property_readonly("flash_schedule", &Plan::flash_schedule)
        .def("forward", &Plan::forward, py::arg("x"), py::arg("x_scales"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("weight_scales1"), py::arg("weight_scales2"),
             py::arg("timer"), py::arg("shared_weight1"), py::arg("shared_weight2"), py::arg("shared_weight_scales1"),
             py::arg("shared_weight_scales2"), py::arg("out"), py::arg("use_optimized") = false,
             py::arg("activation_clamp") = py::none(), py::arg("routed_table") = py::none(),
             py::arg("shared_table") = py::none(), py::arg("shared_is_nz") = false, py::arg("x_fp4") = py::none(),
             py::arg("x_fp4_sf") = py::none(), py::arg("rms_weight") = py::none(), py::arg("rms_eps") = 1e-6,
             py::arg("soft_clamp") = false, py::arg("shared_mx") = std::vector<torch::Tensor>{},
             py::arg("udma_stages") = 0, py::arg("shared_x") = c10::nullopt, py::arg("shared_out") = c10::nullopt)
        .def_property_readonly("is_a4w4", &Plan::is_a4w4)
        .def("warmup_jit", &Plan::warmup_jit, py::arg("shared_mode") = 0)
        .def("release_urma_channels", &Plan::release_urma_channels)
        .def("enable_compute_replay", &Plan::enable_compute_replay)
        .def("disable_compute_replay", &Plan::disable_compute_replay)
        .def_property_readonly("compute_replay_enabled", &Plan::compute_replay_enabled)
        .def("prepare_local_compute", &Plan::prepare_local_compute, py::arg("data"), py::arg("scales"),
             py::arg("counts"))
        .def("local_compute_output", &Plan::local_compute_output)
        .def_property_readonly("optimized_available", &Plan::optimized_available)
#endif
#if DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN
        .def("training_forward", &Plan::training_forward, py::arg("x"), py::arg("ids"), py::arg("p"), py::arg("w1"),
             py::arg("w2"), py::arg("s1"), py::arg("s2"), py::arg("out"), py::arg("limit"), py::arg("save_gate_up"),
             py::arg("save_dispatched_x"), py::arg("capture_timer"), py::arg("fp32_topk"),
             py::arg("inputs") = StreamAllocations{}, py::arg("shared") = std::vector<torch::Tensor>{},
             py::arg("dispatch_bf16") = false, py::arg("udma_stages") = MegaMoeTransport::kW8A8Default,
             py::arg("replica") = c10::nullopt, py::arg("home") = std::vector<torch::Tensor>{},
             py::arg("planner") = nullptr, py::arg("planner_inputs") = std::vector<torch::Tensor>{},
             py::arg("proportional") = false, py::arg("fixed_owner") = false)
#endif
        .def_property_readonly("workspace_bytes", &Plan::workspace_bytes)
        .def_property_readonly("workspace_tensor", &Plan::workspace_tensor);
#if DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN
    using deepep::megamoe::W8A8BackwardPlan;
    module.def("w8a8_backward_buffer_size", &deepep::megamoe::w8a8_backward_buffer_size, py::arg("world"),
               py::arg("experts"), py::arg("tokens"), py::arg("topk"), py::arg("hidden"), py::arg("replay") = false);
    py::class_<W8A8BackwardPlan>(module, "W8A8BackwardPlan")
        .def(py::init<uintptr_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, const torch::Tensor&,
                      uint64_t, int64_t>(),
             py::arg("address"), py::arg("bytes"), py::arg("max_tokens"), py::arg("hidden"), py::arg("ffn"),
             py::arg("topk"), py::arg("experts"), py::arg("world"), py::arg("like"), py::arg("ffts"),
             py::arg("ranks_per_node") = 0)
        .def("backward", &W8A8BackwardPlan::backward, py::arg("dy"), py::arg("packed_p"), py::arg("dispatch"),
             py::arg("scales"), py::arg("maps"), py::arg("offsets"), py::arg("compressed"), py::arg("weight_pairs"),
             py::arg("limit"), py::arg("capture_timer"), py::arg("inputs") = StreamAllocations{},
             py::arg("shared") = std::vector<torch::Tensor>{}, py::arg("recompute_shared") = false,
             py::arg("source_replay") = false, py::arg("token_pair") = std::vector<torch::Tensor>{},
             py::arg("dispatch_bf16") = false, py::arg("udma_stages") = MegaMoeTransport::kW8A8Default,
             py::arg("transpose_weight_grad") = false, py::arg("fp32_weight_grad") = true,
             py::arg("weight_grad_out") = std::vector<torch::Tensor>{},
             py::arg("balance_map") = c10::nullopt, py::arg("balance_offset") = 0, py::arg("balance_epoch") = 0,
             py::arg("replica") = c10::nullopt, py::arg("home_weights") = std::vector<torch::Tensor>{},
             py::arg("flexbal_fast_path") = false, py::arg("route_weights_from_maps") = false,
             py::arg("token_pitch_rows") = 0);
#endif
#endif

#if DEEPEP_MEGAMOE_BUILD_BF16_TRAIN
    module.attr("balance_protocol") = 4;
    module.attr("_k3_balanced_situ") = 1;
    module.attr("bf16_forward_schedule") = 0;
    module.def("bf16_buffer_size", &deepep::megamoe::bf16::buffer_size, py::arg("max_tokens"), py::arg("hidden"),
               py::arg("intermediate"), py::arg("topk"), py::arg("world"), py::arg("local_experts"),
               py::arg("max_recv"), py::arg("need_grad") = true);
    using deepep::megamoe::bf16::BackwardResult;
    using deepep::megamoe::bf16::BF16Plan;
    using deepep::megamoe::bf16::ForwardResult;
    py::class_<ForwardResult>(module, "ForwardResult")
        .def_readonly("y", &ForwardResult::y)
        .def_readonly("counts", &ForwardResult::counts)
        .def_readonly("saved_state", &ForwardResult::saved_state)
        .def_readonly("dispatch_output", &ForwardResult::dispatch_output)
        .def_readonly("timer", &ForwardResult::timer)
        .def_readonly("planner_min_status", &ForwardResult::planner_min_status)
        .def_readonly("planner_has_replicas", &ForwardResult::planner_has_replicas);
    py::class_<BackwardResult>(module, "BackwardResult")
        .def_readonly("dx", &BackwardResult::dx)
        .def_readonly("dtopk_weights", &BackwardResult::dtopk_weights)
        .def_readonly("dw1", &BackwardResult::dw1)
        .def_readonly("dw2", &BackwardResult::dw2)
        .def_readonly("timer", &BackwardResult::timer);
    using deepep::megamoe::bf16::BF16SessionContext;
    py::class_<BF16SessionContext, std::shared_ptr<BF16SessionContext>>(module, "_BF16SessionContext")
        .def("data_ptr", &BF16SessionContext::data_ptr)
        .def("_release", &BF16SessionContext::release);
    py::class_<BF16Plan>(module, "BF16Plan")
        .def(py::init<uintptr_t, int64_t, int, int, torch::Tensor, bool, int, uint32_t, uint32_t,
                      c10::optional<std::shared_ptr<BF16SessionContext>>>(),
             py::arg("address"), py::arg("bytes"), py::arg("rank"), py::arg("world_size"), py::arg("like"),
             py::arg("weight_before_gmm2"), py::arg("ranks_per_node") = 0, py::arg("udma_stages") = 0U,
             py::arg("udma_qps") = 0U, py::arg("context") = c10::nullopt)
        .def_property_readonly("_context", &BF16Plan::session_context)
        .def("_use_k3_situ", &BF16Plan::UseKimiSiTU)
        .def("prepare", &BF16Plan::prepare)
        .def_property_readonly("workspace_bytes", &BF16Plan::workspace_bytes)
        .def("forward", &BF16Plan::forward, py::arg("out"), py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("max_recv_tokens"), py::arg("swiglu_limit"),
             py::arg("save_gmm1_output"), py::arg("capture_timer"), py::arg("save_dispatched_x") = true,
             py::arg("replica_descriptor") = c10::nullopt, py::arg("shared") = std::vector<torch::Tensor>{},
             py::arg("home_weights") = std::vector<torch::Tensor>{}, py::arg("planner_status") = c10::nullopt,
             py::arg("compact_replica_weights") = false, py::arg("rank_planner") = nullptr,
             py::arg("planner_inputs") = std::vector<torch::Tensor>{}, py::arg("planner_signature") = 0,
             py::arg("rank_proportional") = false, py::arg("rank_prefix") = false, py::arg("async_planner") = false)
        .def("backward", &BF16Plan::backward, py::arg("grad_y"), py::arg("topk_weights"), py::arg("weight1"),
             py::arg("weight2"), py::arg("counts"), py::arg("saved_state"), py::arg("dispatch_output"),
             py::arg("max_recv_tokens"), py::arg("swiglu_limit"), py::arg("save_gmm1_output"), py::arg("capture_timer"),
             py::arg("physical_map") = c10::nullopt, py::arg("balance_offset") = 0, py::arg("home_experts") = 0,
             py::arg("shared") = std::vector<torch::Tensor>{}, py::arg("recompute_shared") = false,
             py::arg("source_replay") = false, py::arg("home_weights") = std::vector<torch::Tensor>{},
             py::arg("compact_replica_weights") = false, py::arg("restore_replicas_in_kernel") = false,
             py::arg("peer_home_weights") = c10::nullopt, py::arg("weight_grad_out") = c10::nullopt,
             py::arg("fp32_weight_grad") = true)
        .def("close", &BF16Plan::close);
#endif
    module.def("ffts_config", [] { return shmemx_get_ffts_config(); });
    module.attr("timer_numel") = AscendTimer::TOTAL_BUFFER_SIZE;
#ifdef DEEPEP_MEGAMOE_TIMER
    module.attr("timer_enabled") = true;
#else
    module.attr("timer_enabled") = false;
#endif
}
