// Copyright (c) 2026, Lu Lu
#pragma once
#include "shared_bf16_launch.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

namespace deepep::megamoe::shared {

// Kept alive until the launch is enqueued on the stream that allocated the workspace.
template <class Policy>
struct W8A8Launch {
    typename Policy::Args args{};
    std::vector<torch::Tensor> scratch;

    void AllocateBf16ForwardFlags(const torch::Tensor& like, int64_t blocks)
    {
        if (!args.w1) return;
        const int64_t rows = MegaMoeImpl::kBf16SharedDownRows;
        const int64_t groups = (args.m + rows - 1) / rows;
        const int64_t coreFlags = static_cast<int64_t>(MegaMoeImpl::Bf16SharedForwardFlag::Count) * blocks;
        args.waveFlags = reinterpret_cast<uint64_t>(
            scratch.emplace_back(torch::zeros({coreFlags + groups, MegaMoeImpl::INT_CACHELINE},
                                              like.options().dtype(torch::kInt32))).data_ptr());
    }

    W8A8Launch(const std::vector<torch::Tensor>& tensors, const torch::Tensor& like, float limit,
               const typename Policy::Allocations& inputs, bool backward, bool recompute = false, int64_t blocks = 0,
               bool fp32_weight_grad = false, bool allowBackwardTokenQuant = false,
               bool allowRoutedQuantizedDy = false, uint64_t replaySource = 0)
    {
        if (tensors.empty()) return;
        const size_t base = backward ? 6 : 4;
        const bool separate = (tensors.size() % 2) != 0;
        const size_t suffix = separate ? (backward ? 3U : 1U) : 0U;
        TORCH_CHECK(tensors.size() >= 4U + suffix, "Missing shared tensors");
        const size_t size = tensors.size() - suffix;
        const bool mx = size != base;
        const bool useRoutedQuantizedX = !backward && size == base + 4;
        // Compact W8A8 input: two dgrad pairs and, on recompute, one forward W1 pair.
        // The full operand list remains available for external-reference checks.
        const bool quantizeBackwardTokens = backward && allowBackwardTokenQuant &&
                                            size == base + (recompute ? 6 : 4);
        const bool useRoutedQuantizedDy = quantizeBackwardTokens && allowRoutedQuantizedDy && !separate;
        TORCH_CHECK(!mx || (!separate && useRoutedQuantizedX) || quantizeBackwardTokens ||
                        size == base + (backward ? (recompute ? 14 : 10) : 6),
                    "Incomplete shared MXFP8 expert state");
        const bool transpose = SetLayout(args, tensors, like, limit, recompute, separate, mx);
        const int64_t m = args.m, h = args.h, f = args.f;
        const auto input = BindInputs(tensors, like, [&](const torch::Tensor& tensor) {
            inputs.RecordIfForeign(tensor);
        });
        const auto& saved = tensors[3];
        const bool packedGateUp = saved.defined() && saved.scalar_type() == torch::kUInt8;
        // Packed saved state cannot double as the BF16 projection workspace.
        // Align each region exactly as allocate() does below.
        const auto bytesFor = [](int64_t bytes) { return (bytes + 511) / 512 * 512; };
        const bool useArena = !Policy::kNative && useRoutedQuantizedX && blocks > 0;
        uint64_t next = 0;
        if (useArena) {
            const auto waveLines = static_cast<int64_t>(MegaMoeImpl::SharedWaveFlag::Count) * blocks + (m + 255) / 256;
            const auto bytes = (packedGateUp ? bytesFor(4 * m * f) : 0) +
                               bytesFor(2 * m * h) + bytesFor(m * h) + bytesFor(m * h / 32) +
                               bytesFor(m * f) + bytesFor(m * f / 32) +
                               bytesFor(waveLines * MegaMoeImpl::INT_CACHELINE * int64_t{4});
            next = reinterpret_cast<uint64_t>(
                scratch.emplace_back(torch::empty({bytes}, like.options().dtype(torch::kUInt8))).data_ptr());
        }
        auto allocate = [&](at::IntArrayRef shape, torch::ScalarType dtype) {
            if (useArena) {
                const auto start = next;
                int64_t bytes = c10::elementSize(dtype);
                for (const auto length : shape) bytes *= length;
                next += bytesFor(bytes);
                return start;
            }
            return reinterpret_cast<uint64_t>(
                scratch.emplace_back(torch::empty(shape, like.options().dtype(dtype))).data_ptr());
        };
        auto temp = [&](at::IntArrayRef shape) { return allocate(shape, like.scalar_type()); };
        if constexpr (!Policy::kNative) args.useRoutedQuantizedInput = useRoutedQuantizedX || useRoutedQuantizedDy;
        // Explicit MX input is consumed through mxX only. Never treat its bytes as BF16 X.
        if (!Policy::kNative && !backward && mx && !useRoutedQuantizedX &&
            tensors[0].scalar_type() == at::kFloat8_e4m3fn) {
            TORCH_CHECK(tensors[0].is_same(tensors[base]), "Expected the supplied MXFP8 shared X operand");
        } else {
            args.x = input(0, {m, h}, "shared X");
        }
        // The weight slots carry shape metadata in MXFP8 mode. The GEMMs consume the MX pairs below.
        if (!mx) {
            args.w1 = input(1, {1, 2 * f, h}, "shared_l1_weights");
            args.w2 = input(2, {1, h, f}, "shared_l2_weights");
        }
        if (packedGateUp) {
            const int64_t elements = m * f;
            const int64_t bytes = 2 * elements + 2 * (elements / 32) + (limit > 0 ? 3 * (elements / 8) : 0);
            TORCH_CHECK(!recompute && saved.device() == like.device() && saved.is_contiguous() &&
                            saved.dim() == 1 && saved.numel() == bytes,
                        "Invalid shared MXFP8 Gate/Up state for the current shape, clamp or recompute mode");
            inputs.RecordIfForeign(saved);
            args.savedGateUp = reinterpret_cast<uint64_t>(saved.data_ptr());
            // The forward projections and activation still consume BF16. Backward decodes straight into UB.
            if (!backward) args.gateUp = temp({2, m, f});
        } else {
            args.gateUp = input(3, {2, m, f}, "shared Gate/Up");
        }
        if (!mx || backward) args.activation = temp({m, f});
        if (backward) {
            args.dy = separate ? input(size, {m, h}, "shared dY") : reinterpret_cast<uint64_t>(like.data_ptr());
            args.dh = temp({m, f});
            args.dz = temp({2, m, f});
            args.dxGate = separate ? input(size + 1, {m, h}, "shared dX") : temp({m, h});
            // Native MX accumulates both terms into dxGate in L0C.
            if (!Policy::kNative || !mx) {
                args.dxUp = separate && !mx ? input(size + 2, {m, h}, "shared dX Up") : temp({m, h});
            }
            const auto dtype = fp32_weight_grad ? torch::kFloat32 : torch::kBFloat16;
            args.dw1 = input(4, tensors[1].sizes(), "shared dW1", dtype);
            args.dw2 = input(5, tensors[2].sizes(), "shared dW2", dtype);
            args.transposeWeightGrad = transpose;
            args.fp32WeightGrad = fp32_weight_grad;
        } else {
            args.output = separate ? input(size, {m, h}, "shared Y") : temp({m, h});
        }
        if (mx) {
            size_t index = base;
            auto operand = [&](int64_t rows, int64_t k) -> MegaMoeImpl::SharedMXPair {
                const auto data = input(index++, {rows, k}, "shared MXFP8 operand", at::kFloat8_e4m3fn);
                return {data, input(index++, {rows, k / 32}, "shared MXFP8 scale", at::kByte)};
            };
            // [K, N] weights use [K / 64, N, 2] interleaved scale pairs.
            // Both forward weights must agree, including at square shapes.
            auto forwardWeight = [&](int64_t rows, int64_t k) -> MegaMoeImpl::SharedMXPair {
                if (!args.rowMajorForward) return operand(rows, k);
                const auto data = input(index++, {k, rows}, "row-major shared MXFP8 operand", at::kFloat8_e4m3fn);
                return {data, input(index++, {k / 64, rows, 2}, "row-major shared MXFP8 scale", at::kByte)};
            };
            auto quantBuffer = [&](int64_t elements) -> MegaMoeImpl::SharedMXPair {
                return {allocate({elements}, torch::kUInt8), allocate({elements / 32}, torch::kUInt8)};
            };
            if (!backward || recompute) {
                // A matching replay source is bound to its peer window on the device.
                const bool reuseX = quantizeBackwardTokens && args.x == replaySource &&
                                    (Policy::kNative ? useRoutedQuantizedDy : !separate && replaySource != 0);
                if constexpr (Policy::kNative) args.useRoutedQuantizedX = useRoutedQuantizedX || reuseX;
                if (!reuseX) {
                    args.mxX = (useRoutedQuantizedX || quantizeBackwardTokens) ? quantBuffer(m * h) : operand(m, h);
                }
                args.rowMajorForward = tensors.at(index + 1).dim() == 3;
                args.mxW1 = forwardWeight(2 * f, h);
            }
            if (backward) {
                const int64_t pad = (m + 63) / 64 * 64;
                if constexpr (Policy::kNative) {
                    args.useRoutedQuantizedDy = useRoutedQuantizedDy;
                    // Tails, local dY and recompute need both feature-axis operands before dHp.
                    args.waitSharedFeatures = quantizeBackwardTokens &&
                                              (!useRoutedQuantizedDy || recompute || m % 256 || h % 256);
                }
                if (!useRoutedQuantizedDy)
                    args.mxDy = quantizeBackwardTokens ? quantBuffer(m * h) : operand(m, h);
                args.interleavedDgrad = tensors.at(index).sizes() == at::IntArrayRef({h, 2 * f});
                args.mxW1T = args.interleavedDgrad ? operand(h, 2 * f) : operand(2 * h, f);
                args.mxW2T = operand(f, h);
                args.quantizeBackwardTokens = quantizeBackwardTokens;
                args.mxXToken = quantizeBackwardTokens ? quantBuffer(h * pad) : operand(h, pad);
                args.mxDyToken = quantizeBackwardTokens ? quantBuffer(h * pad) : operand(h, pad);
                args.mxDz = quantBuffer(2 * m * f);
                args.mxDzToken = quantBuffer(2 * f * pad);
                args.mxActivationToken = quantBuffer(f * pad);
            } else {
                args.mxW2 = forwardWeight(h, f);
                args.mxActivation = quantBuffer(m * f);
            }
        }
        if (!backward && blocks > 0) {
            const int64_t rows = mx ? 256U : MegaMoeImpl::kBf16SharedDownRows;
            const int64_t flags = static_cast<int64_t>(MegaMoeImpl::SharedWaveFlag::Count) * blocks;
            args.waveFlags = allocate({flags + (m + rows - 1) / rows, MegaMoeImpl::INT_CACHELINE}, torch::kInt32);
        } else if (backward && blocks > 0) {
            const auto counters = Policy::BackwardCounters(args, mx);
            args.waveFlags = reinterpret_cast<uint64_t>(
                scratch.emplace_back(torch::zeros({counters, MegaMoeImpl::INT_CACHELINE},
                                                  like.options().dtype(torch::kInt32))).data_ptr());
        }
    }
};
}  // namespace deepep::megamoe::shared
