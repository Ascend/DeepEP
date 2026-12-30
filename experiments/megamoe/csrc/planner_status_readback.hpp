// Copyright (c) 2026, Wanhao Zhang

#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>

namespace deepep::megamoe::bf16 {

// BF16Plan serializes calls. The event and pinned buffer can be reused after
// the copy stream has completed, independently of the main forward stream.
class PlannerStatusReadback {
public:
    explicit PlannerStatusReadback(c10::Device device) : device_(device) {}
    PlannerStatusReadback(const PlannerStatusReadback&) = delete;
    PlannerStatusReadback& operator=(const PlannerStatusReadback&) = delete;

    ~PlannerStatusReadback()
    {
        try {
            const c10::DeviceGuard guard(device_);
            if (stream_) {
                if (pending_.defined()) (void)aclrtSynchronizeStream(stream_);
                (void)aclrtDestroyStream(stream_);
            }
            if (ready_) (void)aclrtDestroyEvent(ready_);
            if (host_) (void)aclrtFreeHost(host_);
        } catch (...) {
            // The device context may already be gone during process shutdown.
        }
    }

    bool initialize(std::size_t words)
    {
        words_ = words;
        return aclrtCreateEvent(&ready_) == ACL_SUCCESS &&
               aclrtCreateStream(&stream_) == ACL_SUCCESS &&
               aclrtMallocHost(&host_, bytes()) == ACL_SUCCESS;
    }

    bool record(aclrtStream producer) const
    {
        return !pending_.defined() && aclrtRecordEvent(ready_, producer) == ACL_SUCCESS;
    }

    bool enqueue(const torch::Tensor& status)
    {
        if (aclrtStreamWaitEvent(stream_, ready_) != ACL_SUCCESS) return false;
        pending_ = status;
        if (aclrtMemcpyAsync(host_, bytes(), status.data_ptr(), bytes(),
                            ACL_MEMCPY_DEVICE_TO_HOST, stream_) == ACL_SUCCESS) return true;
        pending_.reset();
        return false;
    }

    std::pair<int32_t, bool> finish()
    {
        const auto result = aclrtSynchronizeStream(stream_);
        TORCH_CHECK(result == ACL_SUCCESS, "failed to synchronize BF16 planner status readback, acl error ", result);
        pending_.reset();
        const auto* words = static_cast<const int32_t*>(host_);
        return {*std::min_element(words, words + words_),
                std::any_of(words, words + words_, [](int32_t value) { return value != 0; })};
    }

private:
    std::size_t bytes() const { return words_ * sizeof(int32_t); }

    c10::Device device_;
    aclrtStream stream_ = nullptr;
    aclrtEvent ready_ = nullptr;
    void* host_ = nullptr;
    std::size_t words_ = 0;
    torch::Tensor pending_;
};

}  // namespace deepep::megamoe::bf16
