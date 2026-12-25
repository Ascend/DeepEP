// Calibration and timed release run on the caller stream. The standard
// MegaMoE entry waits on this same stream before it enqueues device work.
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "shmem.h"

extern "C" void ep_clock_launch(void* stream, uint64_t* out, uint64_t deadline);

namespace deepep::megamoe {
namespace {
void ClockMarks(torch::Tensor output, int64_t deadline, int64_t rank, int64_t world)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(output.device().type() == c10::DeviceType::PrivateUse1 &&
                    output.get_device() == stream.device_index() && output.scalar_type() == torch::kInt64 &&
                    output.dim() == 1 && output.is_contiguous(),
                "clock output must be a contiguous int64 vector on the active NPU");
    TORCH_CHECK(deadline >= 0 && (deadline ? output.numel() == 2 : output.numel() == 10),
                "expected 10 clock marks or two release timestamps");
    TORCH_CHECK(world > 0 && rank >= 0 && rank < world && aclshmem_n_pes() == world && aclshmem_my_pe() == rank,
                "clock calibration requires the active MegaMoE SHMEM group");
    auto* stamps = reinterpret_cast<uint64_t*>(output.data_ptr<int64_t>());
    if (deadline == 0) {
        // Consecutive marks bracket each collective. No control packets or
        // remote memory are allocated in the operator's symmetric window.
        ep_clock_launch(stream.stream(), stamps, 0U);
        for (int64_t i = 1; i < output.numel(); ++i) {
            aclshmemx_barrier_all_on_stream(stream.stream());
            ep_clock_launch(stream.stream(), stamps + i, 0U);
        }
    } else {
        ep_clock_launch(stream.stream(), stamps, static_cast<uint64_t>(deadline));
    }
    c10_npu::NPUCachingAllocator::recordStream(output.storage().data_ptr(), stream);
}
}  // namespace

void BindClock(pybind11::module_& mod)
{
    mod.def("_clock_marks", &ClockMarks);
}
}  // namespace deepep::megamoe
