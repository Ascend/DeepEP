// The native A4 kernel is compiled by DeepEP's pinned Ascend DeepJIT.
// Keep its host declarations private to this translation unit.
#include <hccl/hccl.h>
#include <torch/python.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

// The legacy timer exports a different AscendTimer enum in this DSO.
#define AscendTimer DeepEpNativeA4Timer
#include "../vendor/native_a4/csrc/apis/mega_moe.hpp"
#undef AscendTimer

aclrtStream deep_gemm::get_current_npu_stream()
{
    return c10_npu::getCurrentNPUStream();
}

namespace deepep::megamoe {
void register_native_a4(pybind11::module_& parent)
{
    auto module = parent.def_submodule("native_a4");
    deep_gemm::mega_moe::register_apis(module);
    module.def("init_jit", [](const std::string& root) {
        deep_gemm::init_jit(DEEPEP_A4_SIGNATURE, root);
    });
}
}  // namespace deepep::megamoe
