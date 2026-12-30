# MegaMoE W8A8 FlexBal 单槽对称权重复用：框架侧适配指南（路线 B）

本文说明当 `SymmBuffer(..., mma_type="fp8xfp8", need_grad=True, flexbal=True)` 开启后，训练框架如何适配 **路线 B（单槽对称权重复用 + 框架普通 NPU 显存预量化权重自动搬运）**，彻底解决按层常驻 `SymmetricWeightArena` 导致的 OOM 问题。

> 本文档对应分支 `fix/flexbal-weight-slot-reuse`，全部为 Python 层改动（`api_protocol == 15` 不变；若底层 C++/Device `.so` 已编译自基线版本 `3dc9d78`，无需重新编译）。

---

## 1. 背景与显存收益

### 为什么此前容易 OOM

在 FlexBal 模式下，算子需要将本地专家的 MXFP8 权重（含 `float8_e4m3fn` 数据与 `float8_e8m0fnu` scale）放入 SHMEM 对称权重区 `SymmetricWeightArena`，以便远端 rank 拉取热点专家副本。

单个对称槽位的字节数为：

$$\text{slot\_bytes} = 6 \times E_{\text{local}} \times H \times F \times \frac{33}{32}$$

此前若想让 $N_{\text{layers}}$ 层 MoE 共享一个 `SymmBuffer` 且互不踩踏，往往需要按层数预分配 `symmetric_weight_layers = N_layers` 个常驻槽位；当 `symmetric_weight_layers=1` 但未配合 `backward_weights_provider` 时，后一层的反向/前向又会覆写前面层仍需在反向阶段使用的 `dgrad_pair`。

### 单槽复用 + 路线 B 方案

- **`SymmBuffer` 只保留 1 个（或双槽 Ping-Pong 2 个）对称权重槽位**（`symmetric_weight_layers=1` 是 `flexbal=True` 时的默认值）。
- **框架侧无需调用 DeepEP 重新量化**，继续将自行量化好的 `PreparedW8A8Weight` 放在普通 NPU 显存中，直接传入 `fp8_fp4_mega_moe(..., prepared_weights=..., backward_weights_provider=...)`。
- **按阶段单向 D2D 搬运**：
  - **前向**：算子仅将本层 `forward_pair`（单向，占 $3 \times E_{\text{local}} \times H \times F \times \frac{33}{32}$ 字节）以纯 D2D `copy_` 写入槽 `0`，不将普通显存权重或 `dgrad_pair` 保存进 `autograd.Function` 的 `ctx`。
  - **反向**：算子先在**未持有 `buf._lock` 之前**调用 `backward_weights_provider()` 取回本层的 `dgrad_pair`，再将其单向 D2D `copy_` 写入槽 `0` 并执行反向计算。
- **数据竞争安全保证**：FlexBal 前向末尾与反向首尾均内置全集群跨卡同步栅栏（`CrossRankSyncInWorldSize` / `RankFence`），且 `SymmBuffer` 内部维护每槽位就绪事件与使用完成事件（`_wait_symmetric_slot_free` / `_record_symmetric_slot_ready` / `_mark_symmetric_slot_used`），单槽跨层/跨 microbatch 复用天然无竞态。
- **典型单向搬运规模参考**：
  - 单向体积为 $3 \times E_{\text{local}} \times H \times F \times \frac{33}{32}$ 字节（如 $E_{\text{local}}=8, H=3584, F=1792$ 时约 159 MiB；$E_{\text{local}}=8, H=7168, F=2560$ 时约 454 MiB），纯 HBM D2D `copy_` 在 Ascend 950 上约 0.05–0.15 ms；若配合第 3 节的 `register_w8a8_weights` 异步预取，可进一步完全隐藏在相邻 Attention 计算之后。

---

## 2. 框架侧最小改动清单（3 处改动）

与非 FlexBal W8A8 训练接入方式（见 [w8a8-training-framework-integration.md](./w8a8-training-framework-integration.md)）保持完全一致，框架侧只需做好以下 3 点：

### 改动 1：`SymmBuffer` 初始化保留单槽（默认值即 1）

200B 使用 [flexbal_train 整网配置](flexbal-train-ep32-fp32.md)。本节展示框架已提供量化权重的场景，主测使用 FP32 路由、双 BF16 保存和四个 FP32 梯度缓冲。

创建共享 `SymmBuffer` 时开启 `flexbal=True`，并将 `symmetric_weight_layers` 保持默认 `None`（自动为 `1`）或显式设为 `1`（若需第 3 节双槽 Ping-Pong 异步预取，再设为 `2`）。`max_recv_tokens` 可直接省略，算子会自动按 Planner `1.15×` 阈值向上 256 对齐推导（例如 `4096×8 → 37888`；仅 `flexbal_fixed_owner=True` 时仍需显式传入）：

```python
buf = SymmBuffer(
    ep_group,
    num_experts=E_global,
    num_max_tokens_per_rank=max_tokens_per_rank,
    num_topk=K,
    hidden=H,
    intermediate_hidden=F,
    mma_type="fp8xfp8",
    need_grad=True,
    flexbal=True,
    symmetric_weight_layers=1,
    max_recv_tokens=None,
    flexbal_proportional=True, flexbal_planner="device",
    num_shared_experts=1, shared_precision="mxfp8", shared_weight_quant="2d",
    fuse_shared_and_redispatch=True, save_dispatched_x=False, dispatch_bf16=False,
    forward_dispatch="udma", forward_combine="udma",
    backward_redispatch="udma", backward_dispatch="udma", backward_combine="udma",
    gmm1_save_type="bf16",
    shared_gmm1_save_type="bf16",
)
```

### 改动 2：前向直接传入普通 NPU 显存的 `prepared_weights` 与 `backward_weights_provider`

- **不要**在 `prepare_w8a8_weights(...)` 上为了 FlexBal 额外传 `sym_buffer` 重新量化。
- 框架将自己量化好的连续 E4M3 / E8M0 张量封装为 `(PreparedW8A8Weight(w1_fwd_pair, None, weight_stream, ready), PreparedW8A8Weight(w2_fwd_pair, None, weight_stream, ready))`（若此时双向均在手，也可以都填，前向阶段算子只会搬运 `forward_pair` 且不会把 `dgrad_pair` 存入 `ctx`）。
- 若使用融合共享专家（`prepared_shared_weights`），同样只传前向所需的 `forward` 对即可（`dgrad_pair=None` 调用 `prepare_shared_w8a8_weights`）。
- **必须**同时传入 `backward_weights_provider`，否则训练态下向 FlexBal 传入普通 NPU 显存权重会立即抛出 `ValueError`。

### 改动 3：实现 `backward_weights_provider()` 返回普通 NPU 显存的 `dgrad_pair`

- 签名：无参可调用对象 `() -> (routed, shared)`。
  - 无预量化共享权重时返回 `((w1_mx, w2_mx), None)`；
  - 有 `prepared_shared_weights` 时返回 `((w1_mx, w2_mx), shared_mx)`。
- 路由 `routed` 中两项 `PreparedW8A8Weight` 必须提供有效的 `dgrad_pair`（`forward_pair` 可为 `None`）。
- 若前向传了 `prepared_shared_weights` 且未保存共享 Gate/Up（`save_shared_gate_up=False`），`shared_mx` 除 `dgrad` 外还须包含 `forward` W1（详见 [w8a8-training-framework-integration.md](./w8a8-training-framework-integration.md)）。
- **切勿在回调闭包中捕获前向的 `prepared_weights` / `forward_pair` 张量**，否则前向显存无法及时释放。
- 推荐沿用外层 `autograd.Function` + 每 microbatch 独立的 `ctx.pending_weights.pop` 队列方式传入，示例可直接拷贝使用：

```python
import torch
from deep_ep_experimental.megamoe import (
    SymmBuffer,
    fp8_fp4_mega_moe,
    prepare_shared_w8a8_weights,
)
from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight


class FrameworkMoEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, p, w1_placeholder, w2_placeholder, sw1, sw2, buf, layer_key,
                forward_routed_loader, backward_routed_loader,
                forward_shared_loader=None, backward_shared_loader=None,
                weight_grad_out=None):
        # 1. 框架在普通 NPU 显存里准备本层前向 MXFP8 权重（无需进 SHMEM）
        fwd_routed = forward_routed_loader(layer_key)  # tuple of 2 PreparedW8A8Weight(fwd_pair, None, stream, ready)
        fwd_shared = forward_shared_loader(layer_key) if forward_shared_loader is not None else None

        buf.topk_idx = ids
        buf.topk_weights = p  # 200B 回放传缩放一次后的完整 FP32 路由概率
        y = torch.empty_like(x)

        ctx.pending_weights = []
        ctx.layer_key = layer_key
        ctx.backward_routed_loader = backward_routed_loader
        ctx.backward_shared_loader = backward_shared_loader

        # 2. 内层启用梯度的图中调用 fp8_fp4_mega_moe：
        #    算子自动将 forward_pair D2D 拷贝到 buf 的槽 0，不在 ctx 中滞留普通显存权重
        with torch.enable_grad():
            fp8_fp4_mega_moe(
                y,
                w1_placeholder,
                w2_placeholder,
                buf,
                sw1,
                sw2,
                x=x,
                prepared_weights=fwd_routed,
                prepared_shared_weights=fwd_shared,
                backward_weights_provider=ctx.pending_weights.pop,
                activation_clamp=10.0,  # 本例使用 200B 训练阈值
                weight_grad_dtype=torch.float32,
                weight_grad_out=weight_grad_out,
            )

        grad_inputs = (x, p) if weight_grad_out is not None else (x, p, w1_placeholder, w2_placeholder)
        ctx.save_for_backward(y, *grad_inputs)
        return y

    @staticmethod
    def backward(ctx, dy):
        y, *grad_inputs = ctx.saved_tensors
        # 3. 反向时重新获取/取回本层普通 NPU 显存的 dgrad_pair（无需进 SHMEM）
        bwd_routed = ctx.backward_routed_loader(ctx.layer_key)  # tuple of 2 PreparedW8A8Weight(None, dgrad_pair, stream, ready)
        bwd_shared = (
            ctx.backward_shared_loader(ctx.layer_key)
            if ctx.backward_shared_loader is not None
            else None
        )
        ctx.pending_weights.append((bwd_routed, bwd_shared))
        try:
            grads = torch.autograd.grad(y, grad_inputs, dy)
        finally:
            ctx.pending_weights.clear()

        dx, dp = grads[0], grads[1]
        dw1 = grads[2] if len(grads) > 2 else None
        dw2 = grads[3] if len(grads) > 3 else None
        return (dx, None, dp, dw1, dw2) + (None,) * 9
```

> 关键内部保障：`W8A8Function.backward` 会在**获取 `buf._lock` 之前**调用 `ctx.backward_weights_provider()`，因此回调内部如果调用同一 `buf` 上的 `register_w8a8_weights` 或 `prepare_w8a8_weights`，不会发生锁死锁。

---

## 3. 进阶用法：使用 `register_w8a8_weights` 做异步零开销预取（可选）

若 Nsight / msprof 上发现单层 ~0.05–0.15 ms 的单向 D2D `copy_` 处于关键路径，可利用新增公共 API `register_w8a8_weights` 在独立 `prefetch_stream` 上异步预取（与相邻 Attention 重叠）：

```python
from deep_ep_experimental.megamoe import register_w8a8_weights
```

接口签名：

```python
def register_w8a8_weights(
    prepared_weights: tuple[PreparedW8A8Weight, PreparedW8A8Weight],
    *,
    sym_buffer: SymmBuffer,
    symmetric_layer: int = 0,
) -> tuple[PreparedW8A8Weight, PreparedW8A8Weight]: ...
```

工作机制与并行保证：

- **去除了全局流串行化**：`prepare_w8a8_weights` 与 `register_w8a8_weights` 内部不再调用 `sym_buffer._runtime.use_caller_stream()`，不会对整个 `SymmBuffer` 插入全局 `wait_stream`。
- **按槽位精细同步**：只在目标槽位 `symmetric_layer` 上等待生产者 `weight.ready` 事件以及该槽位上一轮消费者/写入者事件（`_wait_symmetric_slot_free(slot, stream)`），搬运完成后记录槽位就绪事件（`_record_symmetric_slot_ready`）与 `epoch`。
- **两种异步重叠模式**：
  - **单槽模式（`symmetric_weight_layers=1`）**：在上一层或同层 Attention 期间，在 `prefetch_stream` 上调用 `staged = register_w8a8_weights(ordinary_prepared, sym_buffer=buf, symmetric_layer=0)`，只要上一轮使用槽 `0` 的 MoE kernel 已经执行完毕，即可立即开始拷贝，与当前 Attention 完全并发。
  - **双槽 Ping-Pong（`symmetric_weight_layers=2`）**：在 `prefetch_stream` 上轮流写入 `symmetric_layer = layer_idx % 2`，槽 `1` 的 D2D 搬运甚至可以与槽 `0` 正在运行的 MoE kernel 本身并发，互不等待。
- **透传结果**：将 `register_w8a8_weights(...)` 返回的已注册对象直接传给 `fp8_fp4_mega_moe(..., prepared_weights=staged)` 或由 `backward_weights_provider` 返回即可，算子内部识别到已位于 `_symmetric_weight_arena` 后会走零拷贝快路径，不重复搬运。

---

## 4. 契约与防呆检查表

| 检查项 | 要求与内部行为 |
| --- | --- |
| **路由张量形状与 dtype** | `W1 forward_pair`: data `float8_e4m3fn [E_local, 2F, H]`，scale `float8_e8m0fnu [E_local, 2F, H // 64, 2]`；`W2 forward_pair`: data `[E_local, H, F]`，scale `[E_local, H, F // 64, 2]`；`W1 dgrad_pair`: data `[E_local, H, 2F]`，scale `[E_local, H, F // 32, 2]`；`W2 dgrad_pair`: data `[E_local, F, H]`，scale `[E_local, F, H // 64, 2]`。全部须位于 `buf` 所在 NPU 且内存连续（`is_contiguous()`）。 |
| **生产流与事件** | 每份 `PreparedW8A8Weight` 须准确携带写入该方向张量的 `stream` 与 `ready` 事件；算子会在搬运或消费流上等待 `ready` 并自动调用 `record_stream`，防止 PyTorch Caching Allocator 提前复用普通显存。 |
| **全 EP rank 一致性** | 所有 EP rank 必须按完全一致的槽位顺序与前/反向次序调用（每次调用后全集群走内部对称屏障）。 |
| **省略回调时的防呆保护** | 训练态（`torch.is_grad_enabled()` 且任一梯度输入需要求导）向 FlexBal 传普通 NPU 显存权重却不传 `backward_weights_provider`，会立即抛出 `ValueError`（提示 `FlexBal requires registered forward and dgrad weights in one layer slot, or pass backward_weights_provider to stage framework-quantized weights into slot 0`）。若使用显式注册槽位但省略回调且反向前该槽位被他层覆写，会因 `epoch` 不匹配抛出 `ValueError`（提示 `Symmetric weight slot ... was overwritten before backward`）。 |
| **`gmm1_save_type="none"` 重计算模式** | 路由 Gate/Up 重算时，前向已在本地独立保存物理 `W1/S1` 且不再连带钉住 `W2/S2` 缓冲区；路由 `backward_weights_provider` 仍只需提供 `dgrad_pair`。仅当同时启用融合共享专家且 `save_shared_gate_up=False` 时，共享权重回调才需要额外包含 `forward` W1。 |
| **单卡推理 / `no_grad`** | 当未开启梯度且所有输入不需梯度（推理/eval）时，即使传入普通 NPU 显存的 `prepared_weights` 且不传 `backward_weights_provider`，也会自动单向搬运前向权重到槽 `0` 正常执行。 |

---

## 5. 验证清单（容器 / NPU 环境）

完成框架适配后，建议按以下两级验证：

### 5.1 仓库单测验证

1. **宿主/无 NPU 单元测试**（Mock Torch + Mock Backend）：
   ```bash
   pytest experiments/megamoe/tests/test_flexbal_slot_reuse.py -v
   ```
   覆盖：按阶段单slot复用、普通显存路线 B 自动单向 D2D 搬运（零 `_block_quant` 调用）、`register_w8a8_weights` 双槽异步预取无全局流阻塞、`backward_weights_provider` 在锁外调用防死锁、槽位覆写 epoch 校验报错、`gmm1_save_type="none"` 不钉住 `W2/S2`。

2. **CPU PyTorch Autograd 完整端到端单测**（需安装 `torch` 的环境，如开发容器内）：
   ```bash
   pytest experiments/megamoe/tests/w8a8/test_backward_weights_provider.py -v
   ```
   重点关注新增用例 `test_flexbal_single_slot_reuse_with_provider` 与 `test_flexbal_route_b_single_slot_auto_staging_no_requant`。

### 5.2 NPU 上板实测核对要点

1. **HBM 峰值显存对比**：确认训练期间只分配 1 个 `SymmetricWeightArena` 槽位（`symmetric_weight_layers=1`），多层模型不随层数线性增长，OOM 消失。
2. **精度对齐**：同种子固定路由与输入，对比 `symmetric_weight_layers=N` 全驻留基线与单槽路线 B 的输出 `y`、`dX`、`dP`、`dW1`、`dW2` 逐 bit 或 ULP 一致。
3. **Trace 耗时检查**：在 `msprof` / PyTorch Profiler 中检查 D2D `copy_` 耗时；若希望完全掩盖，可按第 3 节切到 `register_w8a8_weights` 异步预取流模式，观察其是否成功隐藏在 Attention 阶段内。
