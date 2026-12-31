# MegaMoE FlexBal Training (BF16 & W8A8)

FlexBal adds dynamic device-side load balancing (`flexbal=True`) to MegaMoE training on Ascend NPU for both `bf16xbf16` and `fp8xfp8` (`mma_type`) paths.

## Public Entry Points

Create a buffer through `SymmBuffer(..., need_grad=True, flexbal=True)`:

- **BF16 training (`mma_type="bf16xbf16"`)**:
  - `bf16_mega_moe(...)` or `mega_moe(...)` dispatches to `BalancedBF16Buffer` when `flexbal=True`.
  - Default `gmm1_save_type="bf16"`, `weight_grad_dtype=torch.float32`, dense SHMEM link.
  - Supports `gmm1_save_type="none"` (Gate/Up recomputation), `shared_gmm1_save_type`, `weight_grad_out`, and fused/separate shared experts.
- **W8A8 training (`mma_type="fp8xfp8"`)**:
  - `fp8_fp4_mega_moe(...)` or `mega_moe(...)` dispatches through `W8A8Buffer` (`_w8a8.py`) and the unified Native + FlexBal autograd engine (`_w8a8_autograd.py`).
  - Supports `prepare_w8a8_weights`, `prepare_shared_w8a8_weights`, `prepare_quantized_w8a8_weights`, and `register_w8a8_weights`.
  - Default `gmm1_save_type="bf16"`, `shared_gmm1_save_type="bf16"`, `weight_grad_dtype=torch.float32`, `fuse_shared_and_redispatch=True` when shared experts are enabled and `save_dispatched_x=False`.

## Weight Registration and Single-Slot Reuse

W8A8 FlexBal replicates hot expert weights across ranks via symmetric memory:

1. **Multi-layer slots**: set `symmetric_weight_layers=N` and call `prepare_w8a8_weights(..., sym_buffer=buf, symmetric_layer=slot)` (or `register_w8a8_weights(...)` to D2D-stage framework-quantized weights).
2. **Single-slot reuse across layers**: keep `symmetric_weight_layers=1` and pass `phase="forward"` for forward plus a per-call `backward_weights_provider` returning `(routed, shared)` for backward (`phase="backward"` or `phase="backward_recompute"`). Slot epochs guard against overwriting live weights still referenced by pending backwards.

## Runtime Architecture

- **Device Rank Planner (`moonep_rank.cpp`)**: computes balanced replica placements and proportional source quotas on device across EP2–EP128 (with identity fallback when routing is balanced or exceeds capacity).
- **W8A8 Training Kernels**: unified forward/backward pipeline with 64-AIV route split, UDMA double-buffered owner gradient reduction (`fp32` default), and fused shared-expert overlap.
- **BF16 Training Kernels**: physical replica execution, dense X relay (`dense_x_relay`), and FP32 owner gradient reduction.

## Protocol Versions

Aligned relative to the upstream base extension:

| Protocol | Value | Scope |
| --- | --- | --- |
| `api_protocol` | `18` | MegaMoE Python/C++ host ABI |
| `balance_protocol` | `1` | BF16 FlexBal balance window & planner ABI |
| `w8a8_balance_protocol` | `1` | W8A8 FlexBal symmetric weight & planner ABI |
| `runtime_protocol` | `1` | SHMEM runtime ABI |
