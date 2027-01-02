// Copyright (c) 2026, Lu Lu
// Pybind11 bindings for Atlas A3 MegaMoE (_C extension).

#include <torch/extension.h>
#include "plan_a3.hpp"
#include "shmem.h"

namespace py = pybind11;

PYBIND11_MODULE(_C, module)
{
    module.attr("api_protocol") = 22;
    module.attr("target_arch") = "Ascend910_93";
    module.attr("a3_enabled") = true;
    module.attr("quantized_enabled") = true;
    module.attr("bf16_enabled") = true;
    module.attr("jit_enabled") = false;
    module.attr("timer_enabled") = false;

    module.def("a3_buffer_size", &deepep::megamoe::a3::CalculateSymmetricWindowBytes, py::arg("world_size"),
               py::arg("num_experts"), py::arg("max_tokens_per_rank"), py::arg("topk"), py::arg("hidden"),
               py::arg("mma_type"));
    module.def("a3_workspace_size", &deepep::megamoe::a3::CalculateWorkspaceBytes, py::arg("world_size"),
               py::arg("num_experts"), py::arg("max_tokens_per_rank"), py::arg("topk"), py::arg("hidden"),
               py::arg("intermediate"), py::arg("shared_experts"), py::arg("mma_type"), py::arg("max_recv_tokens") = 0);
    module.def("ffts_config", [] { return shmemx_get_ffts_config(); });

    using deepep::megamoe::a3::A3Plan;
    py::class_<A3Plan>(module, "A3Plan")
        .def(py::init<uintptr_t, int64_t, int, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                      const std::string&, int64_t, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>>(),
             py::arg("symmetric_address"), py::arg("symmetric_bytes"), py::arg("rank"), py::arg("world_size"),
             py::arg("num_experts"), py::arg("max_tokens_per_rank"), py::arg("topk"), py::arg("hidden"),
             py::arg("intermediate"), py::arg("shared_experts"), py::arg("mma_type"), py::arg("max_recv_tokens") = 0,
             py::arg("workspace_hint") = py::none(), py::arg("context_hint") = py::none())
        .def("forward", &A3Plan::forward, py::arg("x"), py::arg("x_scales") = py::none(), py::arg("topk_ids"),
             py::arg("topk_weights"), py::arg("weight1"), py::arg("weight2"), py::arg("weight_scales1") = py::none(),
             py::arg("weight_scales2") = py::none(), py::arg("bias1") = py::none(), py::arg("bias2") = py::none(),
             py::arg("shared_weight1") = py::none(), py::arg("shared_weight2") = py::none(),
             py::arg("shared_scales1") = py::none(), py::arg("shared_scales2") = py::none(),
             py::arg("shared_bias1") = py::none(), py::arg("shared_bias2") = py::none(), py::arg("out") = py::none(),
             py::arg("cumulative_counts") = py::none(), py::arg("activation_clamp") = py::none(),
             py::arg("external_epoch") = py::none(), py::arg("end_barrier") = false, py::arg("discard_counts") = false)
        .def("set_workspace", &A3Plan::set_workspace, py::arg("workspace"))
        .def("close", &A3Plan::close)
        .def_property_readonly("workspace_bytes", &A3Plan::workspace_bytes)
        .def_property_readonly("workspace_tensor", &A3Plan::workspace_tensor)
        .def_property_readonly("context_tensor", &A3Plan::context_tensor)
        .def_property_readonly("epoch", &A3Plan::epoch);
}
