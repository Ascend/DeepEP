<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# MegaMoE

[HY4-Flash BF16 融合训练优化、配置与验证](docs/hy4-flash-bf16.md)

MegaMoE 在 Ascend950 上融合专家路由、两次分组矩阵乘、SwiGLU 和结果归并。各路径共用 `deep_ep_experimental.megamoe` 包和 `SymmBuffer`，由 `mma_type` 选择计算类型。构建和多机批量测试脚本位于 [scripts/](scripts/)。

| 路径 | `mma_type` | 公开接口 | 共享专家 |
| --- | --- | --- | --- |
| W4A8 推理 | `"fp8xfp4"` | `fp8_fp4_mega_moe` | 每卡 0～8 个 |
| W8A8 推理与训练（Native / FlexBal） | `"fp8xfp8"`（`need_grad` / `flexbal` / `route_weight_before_gmm2`） | `fp8_fp4_mega_moe`、`fp8_fp8_mega_moe`、`mega_moe` | 每卡 0～8 个（BF16 或 MXFP8）；训练支持融合共享专家 |
| BF16 推理与训练（Native / FlexBal） | `"bf16xbf16"`（`need_grad` / `flexbal` / `route_weight_before_gmm2`） | `bf16_mega_moe`、`mega_moe` | 每卡 0～8 个 BF16 共享专家；训练支持融合共享专家 |

BF16 与 W8A8 两条路径均已统一到 `SymmBuffer` + 单一 `_C` 扩展 + 单一 `libmegamoe_kernel.so`：
- **训推一体**：推理（`need_grad=False`）默认使用后乘（`route_weight_before_gmm2=False`，通信与计算更轻）；显式传入 `route_weight_before_gmm2=True` 时切换为前乘，与对应路径的 Native 训练前向保持逐 bit 一致（W4A8 保持原有后乘推理不变）。
- **负载均衡与非负载均衡统一**：BF16 与 W8A8 训练均通过 `SymmBuffer(..., need_grad=True, flexbal=False|True)` 切换 Native 与 FlexBal 路径，并共用 `bf16_mega_moe` / `fp8_fp4_mega_moe` / `mega_moe`。
- **临时兼容层说明**：既有的 `BalancedBF16Buffer`、`balanced_bf16_mega_moe`、`fast_bf16_mega_moe` 仍作为临时兼容入口保留（转发至同一底层实现），**计划在后续正式版本合入前移除**，新接入请直接使用统一的 `SymmBuffer(..., mma_type="bf16xbf16", need_grad=True, flexbal=True)` 与 `bf16_mega_moe`。负载均衡算法与验收细节见 [负载均衡说明](docs/balancing.md)。

## 训练构建模式与快速迭代

`DEEPEP_MEGAMOE_BUILD_MODE` 仅保留三种构建模式，所有模式均产出**单一 `_C` 扩展与单一 `libmegamoe_kernel.so`**：

| 构建模式 | 包含路径 | 说明 |
| --- | --- | --- |
| `full`（默认） | BF16 推理/训练（含 FlexBal）+ W8A8 推理/训练（含 FlexBal）+ W4A8 推理 | 全功能发布包 |
| `w8a8_train` | W8A8 训练（Native + FlexBal，含共享专家融合与在线均衡） | W8A8 快速迭代训练包；调用推理或 BF16 时明确报错 |
| `bf16_train` | BF16 训练（Native + FlexBal，含共享专家融合与在线均衡） | BF16 快速迭代训练包；调用量化推理或 W8A8 时明确报错 |

切换模式时请分开保存 wheel，避免同名文件覆盖。安装后可在 `deep_ep/_build_info.json` 查看 `megamoe.build_mode`。

在已准备好原有 CANN、Torch、SHMEM 和 CATLASS 的仓库根目录执行以下命令。
重复执行最后一条命令即可增量构建，保留 build 目录，优先使用本地磁盘。

```bash
export DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON
export DEEPEP_MEGAMOE_UDMA=ON
export DEEPEP_MEGAMOE_BUILD_MODE=bf16_train DEEPEP_MEGAMOE_TIMER=OFF
export DEEPEP_MEGAMOE_OBJECT_CACHE="$HOME/.cache/deepep-bf16"
mkdir -p -m 700 "$DEEPEP_MEGAMOE_OBJECT_CACHE"
export CMAKE_BUILD_PARALLEL_LEVEL=8
python -m pip wheel -v --no-deps --no-build-isolation . -w "dist/$DEEPEP_MEGAMOE_BUILD_MODE"
```

前向、反向、balance 和 moonep_rank 各有独立设备对象。Bisheng 分别提取 Vector、Cube 和 Host
的依赖，公共头变更会重新检查相关对象。可选缓存需使用私有绝对路径，命中时显示
`[MegaMoE] hit`。编译器、参数、源码或依赖内容变化会更换缓存键。跨容器复用时保持源码和 SDK
挂载路径一致。直接替换同路径工具链或系统头时应使用全新构建目录和缓存。

### 200B EP32 固定路由回放

四台各执行一次。每台设置相同的 MASTER_ADDR、MASTER_PORT 和 ROUTES，NODE_RANK 分别为 0–3。
使用已安装的对应 wheel。输入为 [32,4096,8] 整数 NPY，专家编号 0–255，每个 token 无重复。
P50-corr 文件 SHA256 为 `6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8`。

传入 ProcessGroup 或 StoreGroup 时，默认由组内 rank 0 生成 SHMEM UID，所有 rank 经组内通信取得同一份 UID。
若使用已有 TCP 建链脚本，可在所有 rank 上显式设置相同的 `DEEPEP_SHMEM_ENDPOINT`。下例第一行可省略。

```bash
export DEEPEP_SHMEM_ENDPOINT="tcp://$MASTER_ADDR:$((MASTER_PORT+1))"
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  experiments/megamoe/tests/bf16/test_balanced_mega_moe.py \
  --proportional --fuse-shared-and-redispatch --gradient-return tile \
  --seq 4096 --hidden 3584 --ffn 1792 --topk 8 --home 8 --replica-slots 8 \
  --save bf16 --probability-dtype fp32 --clamp 10 --ranks-per-node 8 \
  --routes-npy "$ROUTES" --capacity 78080 --warmup 5 --loops 30 --timeout 300
```

对照使用普通 BF16 加独立共享专家和外部重分发，FlexBal 用融合路径。
逐 rank 检查物理路由、配额、槽计数及输出、dX、路由权重梯度、两组路由和两组共享权重梯度。
仅接受最终 PASS 的结果。每次采样的 `event_ms` 依次为前向、反向、同卡配对前反向的跨卡最大值，
包含公开接口内的调度与通信。wall 单独统计。评估代码改动时，对比相同输入上不同 wheel
的 balanced 项，普通路径与融合路径之差包含共享分支和重分发的实现差异。

## 1. 输入、输出与公开接口

下文用 `B` 表示每卡输入 token 数，`H` 表示隐藏维度，`I` 表示 SwiGLU 输出宽度（BF16 测试中的 `--ffn`），`K` 表示 TopK。`E` 为全局路由专家数，`L = E / EP` 为每卡路由专家数，`S` 为每卡共享专家数。两个原位接口默认写入调用方分配的 BF16 输出 `y[B,H]`，返回 `None`。分离输出见下文。

### 量化推理接口（W4A8、W8A8）

```python
# 常用参数，默认原位写入 y。
def fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=None, shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    recipe=(1, 1, 32), activation="swiglu",
    activation_clamp=None, fast_math=True,
    *, x=None, timer=None, shared_x=None, shared_out=None,
): ...
```

| 参数/输入 | 类型、形状与用途 |
| --- | --- |
| `y` | 调用方预分配的 BF16 `[B,H]` 输出，不能与输入重叠 |
| `sym_buffer.x / x_sf` | 默认输入：FP8 E4M3 `[B,H]` + E8M0 `[B,H/32]`，调用前填入 buffer 的前 B 行 |
| `x` | 可选 BF16 `[B,H]`，覆盖 buffer 中的 FP8 输入；内部量化为 FP8，**不是 BF16 GEMM** |
| `sym_buffer.topk_idx` | int32 `[B,K]`，全局专家 ID，同 token 不重复且不能为 -1 |
| `sym_buffer.topk_weights` | FP32 `[B,K]` 路由权重；BF16/FP8 输入均从 buffer 读取路由 |
| `l1_weights / l2_weights` | 两对 `(weight, scale)`，W4A8 使用 FP4 E2M1，W8A8 使用 FP8 E4M3，两者的 scale 均为 E8M0 |
| `shared_l1_weights / shared_l2_weights` | 两份共享权重须同时提供，数量与 S 一致。W4A8 使用 FP4 权重对，W8A8 见下文 |
| `cumulative_local_expert_recv_stats` | 可选 int32 `[L]`，在原值上累加专家接收 token 数 |
| `timer` | 可选，仅 W4A8 支持。单独诊断时传入新分配的 `buffer.allocate_timer()` |

`recipe/activation/activation_clamp/fast_math` 当前仅支持签名中的默认值。所有张量在 buffer 所在 NPU 上。
量化输入 buffer 是普通 NPU 存储。传入已有的 FP8 数据和 scale 时，`AIV_QUANT` 负责打包到通信区，不会再次量化。

在测试或推理前调用 `w1, w2 = transform_weights_for_mega_moe(raw_w1, raw_w2)`，从原始 ND 权重准备输入。这一步不计入算子耗时。两种量化格式的原始布局如下。

| 权重 | W4A8，uint8，每字节打包两个 FP4 值 | W8A8，FP8 E4M3 | E8M0 scale |
| --- | --- | --- | --- |
| GMM1 | `[L,2I,H/2]` | `[L,2I,H]` | `[L,2I,H/64,2]` |
| GMM2 | `[L,H,I/2]` | `[L,H,I]` | `[L,H,I/64,2]` |

原始 GMM1 权重沿输出维先放 Gate，再放 Up。W4A8 转换为 Ascend NZ 格式，路由 GMM1 同时保留两套权重和 scale：实际 B≤256 使用 `[gate128, up128]` 融合布局，B>256 使用 `[gate | up]` 配对布局。GMM2 只保留一份。W8A8 的 FP8 权重保持原布局。

默认准备的路由权重可与 FP4 共享专家一起使用。首次调用会为实际 BS 准备并缓存兼容布局。图捕获前，先用同一组权重和批量范围（BS≤256 或 BS>256）执行一次普通前向。若需在模型加载阶段完成转换，可显式使用 `layout="legacy", legacy_batch_size=BS`。显式 `layout="tiled"` 要求使用优化入口。

请完整保留返回的 `w1` 和 `w2`，并将它们作为不可变权重使用。更新权重或更换设备时，从原始 ND 重新转换。W4A8 共享专家将首维 L 换成 S，并传入 `shared=True`，共享 GMM1 使用 planar 布局。
原生 FP8 共享权重使用 `[S,2I,H]` 和 `[S,H,I]`，通过同一接口从 ND 准备为 NZ。FP4 共享权重继续使用打包维度。

W4A8 在单卡 BS > 256 时将路由 GMM2 延后一波。完成当前波 GMM1 后，矩阵核先推进下一波 GMM1，再执行当前波的 GMM2。

W4A8 的 `SymmBuffer` 支持 `variable_token_counts=True`，允许各 rank 的输入 token 数不同。屏蔽位置使用专家编号 `-1` 和权重 `0`。设置 `route_weight_before_quant=True` 时，在中间激活量化前乘路由权重。普通 MTE 的预乘权和变长 A8W4 要求 H 按 256 对齐。预乘权按 K 个 FP32 权重分配传输空间，按 32 字节对齐。K 范围为 1～min(32,E)，实际容量受 SHMEM 和片上缓存限制。前向的 `activation_clamp` 参数用于限制激活范围。

量化路径支持 `retain_prepared_plan()` 保留计算图的执行计划和工作区。无共享专家的优化 W4A8 路径在普通完整前向后可调用 `enable_compute_replay()`，让同一 BS 的后续调用重放本地专家计算。重放期间输出缓冲区保持原值。调用 `disable_compute_replay()` 或切换 BS 会清除重放状态；再次启用前需执行一次普通完整前向。保留多个 BS 的图计划会保留各自的工作区。底层本地计算计划通过 `prepare_local_compute(data, scales, counts)` 接收分发后的输入和专家计数，构造时要求 `route_weight_before_quant=False`。

下面以 W4A8 为例，`SymmBuffer` 中的模型参数与测试 JSON 含义相同。各 rank 在设置本机 NPU 后建立通信组。

```python
from deep_ep_experimental.megamoe import (
    StoreGroup, SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe,
)

# torchrun 启动后先 torch.npu.set_device(local_rank)。
group = StoreGroup.from_env()  # 主机协调用 TCPStore，算子通信用 SHMEM + MTE
buffer = SymmBuffer(
    group, num_experts=384, num_max_tokens_per_rank=4096, num_topk=6,
    hidden=7168, intermediate_hidden=3072,
    num_shared_experts=0, mma_type="fp8xfp4", activation="swiglu",
    ranks_per_node=8, timeout=120,
)
```

填入输入和路由后，依次调用 `buffer.validate_inputs(B)`、`buffer.prepare(B)` 和 `fp8_fp4_mega_moe(...)`。直接传 BF16 激活时，预检和算子调用都传 `x=x_bf16`。各 rank 按相同顺序调用；固定 BS 时切换 B 在计时前集体调用 `prepare(B)`，变长 BS 时使用 `variable_token_counts=True` 并让每个 rank 传入自己的实际 B。它会确保各 rank 使用同一通信协议。所有 rank 使用结束后同序调用 `buffer.destroy()`、`group.close()`。完整调用及异常处理见 [example.py](python/deep_ep_experimental/megamoe/example.py)。

量化推理支持 EP=2～128，E 须能被 EP 整除，每卡最多 128 个路由专家。B=1～65536，H=1024～8192 且为 64 的倍数，I=256～4096 且为 128 的倍数，1≤K≤min(32,E)。优化的 A8W4、A4W4 默认允许各 rank 输入不同的 B，可用 `variable_token_counts=False` 强制等长。A8W8 保持等长。同一缓冲区内的前向与图重放应串行提交。

量化接口签名参照 DeepGEMM `78b6900`。兼容入口 `mega_moe(x, ids, weights, w1, w2, buffer, ...)` 返回 `(y, per_call_counts)`。

#### W4 路由权重

A8W4 和 A4W4 在构造 `SymmBuffer` 时用 `route_weight_before_quant` 选择乘权位置。普通 Wave 按精度和乘权位置分别实例化内核。该参数只影响路由专家，共享专家不乘路由权重。A4W4 在两种模式下都将路由中间激活量化为 MXFP4。

| 参数 | 路由专家计算顺序 | 执行路径 |
|---|---|---|
| `False` | SwiGLU → 量化 → GMM2 → 乘权 → 归并 | 符合下节条件时可使用 LL |
| `True` | SwiGLU → 乘权 → 量化 → GMM2 → 归并 | 符合下节条件时可使用 LL |

benchmark、CPU Golden 和级联验证应指定相同的 `--route-weight-before-quant` 或 `--no-route-weight-before-quant`。省略参数时沿用配置，`deepll-a8w4` 和 `deepll-a4w4` 预设默认前乘。`SymmBuffer.mixed_ll` 的 W4 路径默认前乘，设 `route_weight_before_quant=False` 可切换到 GMM2 后乘权。

A8W4 后乘权时，LL 和普通 MTE 对中间激活使用不同的 FP8 缩放规则。CPU Golden 命令在两条路径均可能执行时分别生成参考结果，benchmark 根据预热后实际启动的路径读取缓存。仅验证其中一条时，可在生成参考结果时使用 `--panel`（LL）或 `--no-panel`（普通路径）。A8W4 前乘权命中 URMA 时，参考计算在乘权后先舍入到 BF16，再按组最大指数确定 FP8 尺度。Golden 为可能使用 URMA 的前乘权配置分别准备缓存，预热后按实际后端选择。升级后请重新生成缓存。

普通 A8W4 使用旧版路由权重布局或 FP4 共享专家时，各卡须采用一致的兼容布局和相同的 BS。默认配置可在集体 `prepare(B)` 后回退到定长后乘权。显式要求前乘权或变长时，不支持该布局的调用会报错。

#### A8W4 的 Direct URMA 路径

当 URMA 后端建立直连通道后，所有批量的 Dispatch 都直接从原始输入读取远端 token，省去按专家展开的发送缓冲区。通信核负责收集 scale，本卡路由的行仍需写入本地接收区。未能建立直连时，SHMEM 使用连续发送缓冲区。输入、权重和 scale 的布局保持不变。

Combine 在 GMM2 输出区能容纳本卡全部接收行时直接按专家区间回传。接收行数超出容量时，Combine 改用环形缓冲区重排，Dispatch 仍然直读。Ascend 950DT 根据每个专家和每个来源的实际行数、环形缓冲区容量决定是否合并中间计算波次。

当两种后端均可用时，自动选路先按每卡缓冲区容量决定是否初始化 URMA。定长调用按实际每卡 BS 选路。变长调用在各 rank 完成 `prepare(local_bs)` 后，使用本次协商的每卡平均 BS 选路，向下取整。MTE 工作区仍按协商的上界检查。每当任意 rank 的 BS 变化，所有 rank 都要重新调用 `prepare`。未调用 `prepare` 时，按约定容量选路，前向不新增集合通信。

28 核（28 AIC、56 AIV、28 个调度块）的 A8W4 后乘权有一项例外。EP8/EP16、H=5120、I=2304、K=6、路由专家 384、共享专家 1，且每卡容量为 3072～16384 行时，自动模式仅初始化 MTE。同一缓冲区内较小的批次也使用 MTE。需要 URMA 时在创建缓冲区前显式指定。32 核继续使用下表规则。

以下为其余场景的推理起点。记 I 为中间维度，K 为 TopK，S 为共享专家数，`A(x) = 256 × ceil(x / 256)`。只有达到起点时才优先选择 URMA。起点是性能策略，不能替代硬件、拓扑和容量检查。

| 并行规模 | 自动选择 URMA 的条件 |
|---|---|
| EP4 | S=1 时为 `max(1280, A(5 × I / K))`，S=0 时为 `max(1280, A(8 × I / K))` |
| EP8 | S=1 时为 `max(2048, A((I / K)² / 64))`，S=0 时优先使用 MTE |
| EP16 | 默认 MTE。若 MTE 不支持该形状或超出对称内存容量，且 URMA 可用，则使用 URMA |

| 模型 | EP4 起点 | EP8 起点 |
|---|---:|---:|
| model_1 | 1280 | 2048 |
| DeepSeek V4.1 Flash | 2048 | 2304 |
| DeepSeek V4 Pro，S=0 | 4096 | 优先 MTE |
| DeepSeek V4 Pro，S=1 | 2560 | 4096 |

若 MTE 不支持该形状或容纳不下本次调用，在 URMA 可用时仍会选 URMA。计算回放、FP4 共享权重等不支持 URMA 的请求仍走 MTE。使用专属 URMA 输入格式时，在所有 rank 上显式设置 `DEEPEP_MEGAMOE_BACKEND=urma`。可通过 `buffer.last_launched_backend` 和 `buffer.last_launched_ll` 确认实际路径。单机 FullMesh 使用 `DEEPEP_MEGAMOE_URMA_CLOS=0`，测试 CLOS 时设为 `1`。在具备相应互连的 POD 上，可用下面的命令测量预热后的 EP8 时延。

```bash
DEEPEP_MEGAMOE_BACKEND=urma DEEPEP_MEGAMOE_URMA_CLOS=0 \
torchrun --standalone --nproc-per-node=8 -m deep_ep_experimental.megamoe.benchmark \
    --config deepseek_v4_1 --bs-values 128,256,512 --capacity 1024 --input fp8 \
    --no-route-weight-before-quant --no-variable-token-counts \
    --mode perf --routing balanced --output-dir urma-ep8
```

#### W4 低时延推理

`SymmBuffer` 支持 MTE 和 URMA Runtime。LL 是 MTE 内部的低时延执行路径，按实际输入、拓扑和资源自动选择。单机用 MTE 回传，多机可同时使用独占 UDMA 队列。显式指定 `mte` 或 `urma` 会关闭自动 LL 选路。

- 单机支持 2～8 个 rank，多机支持 2～8 个完整的 8 卡节点。按节点连续排列 rank，通过 `ranks_per_node` 或 torchrun 的 `LOCAL_WORLD_SIZE` 提供每机卡数。多机 LL 需要同序 HCCL 进程组。28 核在所有 rank 同一拓扑层两两具备单跳 UB_MEM 链路时使用 FullMesh 直连，否则沿用两条带宽比为 3∶1 的 CLOS 平面。32 核多机沿用 CLOS。计算侧按设备选择 28 个 AIC 和 56 个 AIV 或 32 个 AIC 和 64 个 AIV。
- 路由专家均匀切分，总数不超过 1024，每卡 1～128 个，K 为 1～16，S 为 0 或 1。缓冲区容量为 1～1024，支持各 rank 使用不同本地 BS。每个 token 的有效路由专家不重复。
- H 为 1024～8192 的 512 倍数，I 为 256～4096 的 128 倍数。BF16 归并帧满足 `2 * H * (K + S) <= 208 * 1024`。I 未按 256 对齐时，首次预热在私有权重副本中补齐 Gate、Up、Down 和量化尺度。调用方仍传原始 I。
- LL 支持量化前乘权和 GMM2 后乘权的 A8W4、A4W4、标准 SwiGLU（可选正限幅）、缓冲区内的量化输入和同宽 A8W8 共享专家。权重可用连续的预处理张量或 A8W4 连续 `PreparedWeights`。TensorList、训练、软限幅和融合 RMSNorm 继续按各自能力选路。
- LL 窗口占用 `38 MiB + 4 * 1024 * H * K` 字节，包含两个回传区。普通 Wave 支持同一配置时，单精度缓冲区为其保留独立地址。各 rank 在预热时共同确定执行路径。更换权重、输入来源或融合操作后，同序执行 `prepare(B)` 并重新预热。图捕获与计时期间复用同一组权重和缓冲区。LL 需要实时路由，计算回放使用普通 MTE。
- 多个同精度层可以串行共用一个 Buffer。每层保留一套预处理后的权重和 scale，首次使用时在所有 rank 同序执行 `prepare(B)` 并预热该层。完成预热后，在输入来源、权重布局、执行路径和融合操作不变的情况下，可以轮换这些层，也可以分别捕获计算图。重复调用请复用同一批张量对象，重新创建视图会导致缓存未命中。
- LL 为每套活跃的路由和共享权重组合保留转换后的布局，会增加常驻显存。释放源张量后，对应的普通缓存自动释放。调用 `buffer.invalidate_ll_weights()` 会清空该 Buffer 所有层的普通缓存。在 `torch.inference_mode()` 下原地更新权重或 scale 后，所有 rank 必须同序执行此操作，再调用 `prepare(B)` 并重新预热。已捕获的图仍引用原有布局，更新权重后需要重新捕获。图使用的布局保留到 Buffer 销毁。
- 双卡回归可运行 `torchrun --standalone --nproc-per-node=2 experiments/megamoe/tests/w4a4/ll_multilayer_smoke.py`，分别检查 A8W4 和 A4W4 两层交替回放与各层预热输出是否逐元素一致。
- 普通 MTE 的 A4W4 支持 EP2～128、每卡 1～128 个专家、S0/S1、每卡容量 1～65536、H 为 1024～8192 的 256 倍数、I 为 256～4096 的 128 倍数。使用 `mma_type="fp4xfp4"`，按 `layout="a4w4_nd"` 准备权重，调用 `fp4_fp4_mega_moe`。
- 65536 是输入行数上限。实际可用容量还受 1 GiB 对称通信窗口和工作区显存限制，取决于 H、TopK、专家数和乘权位置。普通 W4 在容量不超过 1024 时默认量化前乘权，超过 1024 时默认 GMM2 后乘权。各容量均默认支持变长。两项可独立选择。LL 的容量上限仍为 1024。
- 28 核仅启用 MTE 的普通 W4 路径（H 为 256 的倍数）在窗口超限时缩小物理容量。各 rank 根据共同的行数上界确定分段数，在一次内核调用内依次复用通信窗口及工作区。输入和输出保留完整行数。分段模式不保留全量 Dispatch 数据，因此不支持计算重放。32 核沿用单窗口和原工作区布局，显式 MTE 超限时会报错。

**变长 W4 的协议和执行计划**

为避免不同卡读写不同的路由格式，`SymmBuffer.prepare(B)` 在原有的集体检查中收集本轮各卡的实际 BS。最大 BS 不超过 64 时 LL 把首条路由和计数合并发布，超过 64 时分开发布。各卡 BS 不同时，接收上界向上取到最接近的 2 的幂，并限制在容量内，让相近的最大 BS 复用执行计划。各卡只处理真实行数。等长时使用本地 BS。报告中的 `max_bs` 是协商得到的实际最大值，`protocol_bs` 是执行计划使用的上界。

每个 Buffer 最多缓存 128 个普通计划，计算图和显式保留的计划独立保活。使用计时器前先按实际输入和融合选项预热，再调用 `allocate_timer()`，让计时器与本次执行后端一致。命中 URMA 时，benchmark 在各选中 rank 的批次目录下直接输出 `urma_trace.json` 和 `communication_bandwidth.json`，无需运行 Wave 计时器解析脚本。

从未执行 `prepare` 的单精度变长 buffer 始终使用共享容量。开始集体准备后，只要任一卡的 BS 改变，所有 rank 都应在下一次前向前同序调用 `prepare`，包括本地 BS 未变的 rank。单卡检查无法发现其他卡的 BS 已改变。

**在同一会话交替执行 A4W4 和 A8W4**

两种精度共用通信会话和工作流，各自保留输入、工作区和执行计划。只用 W4 时可通过 `modes` 省去 A8W8 的分配。各卡须选择相同的精度集合，并按相同顺序调用前向。

```python
owner = SymmBuffer.mixed_ll(
    group, num_experts=384, num_max_tokens_per_rank=2249, num_topk=6,
    hidden=5120, intermediate_hidden=2304, num_shared_experts=1,
    modes=("a4w4", "a8w4"), variable_token_counts=True, route_weight_before_quant=False,
)
try:
    owner.prepare(local_bs)
    # 分别填写 owner.a4w4 和 owner.a8w4 的输入，再调用各自的前向。
finally:
    owner.destroy()
```

- 首次变长前向前及任一卡 BS 改变时，所有卡调用 `owner.prepare(local_bs)`。各卡一次协商两种精度的接收上界，全部准备成功后一起切换计划。BS 不变时可直接交替前向。W4 在各容量下默认支持变长，MixedLL 默认前乘权。
- 所有 LL 视图已预热，且仅改变 BS 或路由值时，可用 `owner.prepare(local_bs, reuse_ll=True)` 复用各卡已确认的 LL 选择。更换输入存储、权重布局或融合操作时，使用默认值重新预热。
- 省略 `modes` 时仍创建 A8W4、A4W4 和 A8W8。未选择的视图为 `None`。A8W8 只支持等长，变长后需在所有卡以相同 BS 调用 `owner.prepare` 才能恢复使用。等长时仍可轮换已准备的等长尺寸。

仅更改 BS 或路由值时，普通变长 W4 buffer 可使用 `prepare(B, reuse_ll=True)`。只有所有 rank 都请求复用且此前均已选中 LL 才跳过下一次 LL 能力确认。更换输入存储、权重布局或融合操作时使用默认的 `prepare(B)` 并重新预热。原地更新权重仍须按上文调用 `invalidate_ll_weights()`。

普通 MTE Wave 的融合归并会一次搬入同一 token 的多条专家结果并在向量核内累加。允许屏蔽路由时，每个向量核检查自己负责的本地 ID。只要该分区有负编号，便使用能跳过无效槽的逐路由实现。显式固定模式跳过检查。

例如，以下命令在单机四卡上执行动态 W4 内核。预先设置 `DEEPEP_SHMEM_ENDPOINT` 为所有参与 rank 可达的空闲 TCP 端口。

```bash
torchrun --standalone --nproc-per-node=4 \
  --module deep_ep_experimental.megamoe.benchmark --config ep64_ll_a8w4_e384 \
  --mode perf --require-ll --input fp8 --bs-values 32,96 --output-dir ./ll-results
```

多机使用 torchrun 的 `--nnodes`、`--node-rank`、`--master-addr` 和 `--master-port`，每机 `--nproc-per-node=8`。配置中的 `numerics` 可选 `deepll-a8w4` 或 `deepll-a4w4`。`last_launched_backend` 沿用主干的 `mte_legacy`、`mte_optimized` 和 `urma`。`uses_ll` 表示已注册窗口，`last_launched_ll` 表示最近的前向实际使用了 LL。性能统计先取每轮最慢 rank 的时延，再计算 P50、P95。

**EP64 LL 标准回归**

`scripts/run_flash_ep64.py` 复用 `batch_launch.py` 一次运行 24 个规格：A8W4 / A4W4 两种精度 × 每卡 6 / 7 个路由专家（E=384 / 448）× BS=32,64,128,256,512,1024。配置为 `ep64_ll_a8w4_*`、`ep64_ll_a4w4_*`，数值规则分别为 `deepll-a8w4`、`deepll-a4w4`；每次前向要求实际命中 LL panel。默认 `--mode both` 先执行 accuracy 再执行 perf，两种模式共用同一组 24 个规格；`--precision a8w4|a4w4` 可只跑一种精度。

```bash
# 离线打印 24 个规格，不启动设备
python experiments/megamoe/scripts/run_flash_ep64.py --plan
# 在控制机部署并运行全部 accuracy 和 perf 用例
python experiments/megamoe/scripts/run_flash_ep64.py --hosts-file "$HOSTS_FILE"
# 只运行 A4W4 的性能用例
python experiments/megamoe/scripts/run_flash_ep64.py --hosts-file "$HOSTS_FILE" --precision a4w4 --mode perf
```

`--hosts-file`、环境变量和 `--wheel` / `--skip-build` 的要求与 `batch_launch.py` 相同。首个子任务完成后，后续任务直接使用其 `artifacts.json` 记录的 wheel 路径，并检查提交号和 wheel 摘要是否一致。若首次使用 `--skip-build` 时已有多个匹配的安装包，请用 `--wheel` 指定其中一个。

入口只读取所选精度的配置。标准用例固定使用 SwiGLU、限幅 10.0、量化前乘权和容量 1024，不启用 RMSNorm。汇总性能时，控制机从共享目录读取各卡的 `kernel_samples.json`，核对实际内核和调度信息，逐轮重算 64 卡的最大时延，并校验 30 轮统计与保留的后 15 轮逐卡样本。请保留各卡的原始文件直至汇总完成。

完整结果写入 `benchmark-runs/flash_ep64_<编号>.json`，其中 `case_count=24`（仅筛选一个精度时为 12）。混合精度层间切换由 `tests/w4a4/mixed_ll_ep64.py` 单独验证。

#### BF16 与 W8A8 融合共享推理

使用 `full` 构建，设置 `need_grad=False` 与 `num_shared_experts=S`。S 为 0 时省略共享权重。S 为 1～8 时，每个共享专家使用相同的 Hs 和 Fs，两者可以独立于路由 H 和 I。权重形状为 `[S,2*Fs,Hs]` 与 `[S,Hs,Fs]`，也支持两者最后两维同时转置。W1 在每个专家内部按 Gate、Up 排列。多专家在提交前折叠为一个宽度为 `S*Fs` 的 FFN，所有 Gate 在前，所有 Up 在后。W2 沿输入维拼接。共享与路由计算在同一设备核中执行。

- **同 H** 默认把共享结果加到路由结果。显式传入 `shared_x` 或 `shared_out` 会改为分离输出。**异 H** 必须传入 `shared_x[B,Hs]`。分离模式下两个入口都返回 `(y, shared_output)`，省略 `shared_out` 时自动分配 BF16 输出。输出不得与输入或彼此重叠。
- BF16 使用 BF16 权重和输入，Hs 和 `S*Fs` 按 64 对齐。负载均衡训练 buffer 可以在 `torch.no_grad()` 下执行，保留其训练侧路由权重语义。
- W8A8 要求 Hs、Fs 各按 64 对齐。`shared_precision="bf16"` 使用 BF16 权重和 BF16 共享输入。`"mxfp8"` 支持 BF16 权重自动量化，也可传入两个预量化的 `(E4M3, E8M0)` 权重对。尺度按逻辑 `[S,N,K/64,2]` 或 `[S,N,K/32]` 排列，数据转置时尺度仍按逻辑顺序提供。折叠仅重排量化字节和尺度，不重新量化权重。
- W8A8 路由输入可显式传 BF16 或 `(E4M3[B,H], E8M0[B,H/32])`。MXFP8 共享输入也接受对应 Hs 的二元组。需要 BF16 共享计算且路由输入已量化时，请另外传 BF16 `shared_x`。使用位置参数入口且启用共享专家时，须显式提供 `x` 或 `shared_x`。传入 BF16 共享权重选择 MXFP8 时，量化准备带来额外开销。

```python
# buffer 已配置 S=2，sw1 和 sw2 是两个共享专家的 BF16 权重。
y, shared_output = mega_moe(
    x, ids, p, w1, w2, buffer, shared_l1_weights=sw1, shared_l2_weights=sw2,
    shared_x=x_shared,
)
```

#### W4A8 共享专家策略

W4A8 路由专家沿用 Prefill 的 Wave 调度。当 S>0 时，共享专家按本次实际 B 选择小 BS 或 Prefill 策略，容量 `num_max_tokens_per_rank` 不参与判断。

| 项目 | B<=256 | B>256 |
| --- | --- | --- |
| 输入 | 双 AIV Quant → AIV 同步 → Route → reset → 共享输入准备 | 双 AIV Quant → reset → 共享输入准备 |
| 本卡全核屏障后 | AIC/AIV0 共享 GMM1，AIV1 count/prefix/Dispatch | AIC/AIV0 共享 GMM1，AIV1 Route/子组及跨卡同步/count/Dispatch |
| 共享 GMM1 | 完整 gate/up 输出 N192 独立任务 | N256 gate/up 配对任务 |
| 共享 GMM2 | N224 | N256 |

两条路径均使用 CATLASS 后端、M256 和 N256 共享 SwiGLU。路由专家在 B≤256 使用逻辑 N128/物理 N256 融合；B>256 使用 gate256/up256 配对任务。
Token Combine 按实际单卡 B 选择：B≤256 使用六槽，B>256 使用两槽，与是否开启共享专家无关。
小 BS 使用逐槽 epoch/count 就绪协议，每个物理 AIV 本地推进一次 epoch，
输出握手再推进一次；大 BS 使用输入/输出跨卡握手。共享 GMM1 后无需全核屏障。
共享 SwiGLU 在 AIV1 上优先于 Combine，共享 GMM2 按本核路由完成及共享激活就绪推进。
S=0 的 W4A8 小 BS 也使用上述量化完成/count 就绪协议；W8A8 使用输入/输出跨卡握手。

W4A8 路由专家（S=0）的接收容量超过 8 个 Wave 时，Dispatch、量化激活及 GMM 输出使用 8 个循环槽。每个槽在该 Wave 的所有 Combine 发送完成后归还。专家计数、路由映射和通信窗口按原容量分配。量化路径的 tiling ABI 为 224 字节。

W4A8 在 B≤256 时使用较小 wave、rail 路由中转和打包 count。
rail 按每8个 rank 一组，EP≤8 或完整8卡分组启用，其余 EP 回退直发路由。
B>256 保留 Prefill 输入协议，所有路径保留输出跨卡同步。

量化与 BF16 前向共用 Wave 预算公式，各路径按自己的 GMM tile 数确定分组。CATLASS GMM 的布局和同步机制见 [GMM 说明](csrc/kernels/mega_moe/catlass_gmm/README.md)。

<a name="bf16前向与训练"></a>

### BF16 接口

推理和训练调用同一个 `bf16_mega_moe`。`SymmBuffer.need_grad` 决定路由权重的乘法位置和反向语义。仅含路由专家的推理和训练使用 `num_shared_experts=0`，两个共享权重参数留空。

单共享专家融合训练配置 `num_shared_experts=1`、`need_grad=True`、`shared_gmm1_save_type="bf16"`。共享权重分别为连续 BF16 张量 `[1,2F_shared,H]` 和 `[1,H,F_shared]`，共享宽度为 64 的倍数。使用 `redispatch_x=True` 时，反向从保留的源 X 和路由状态在核内重派发。单共享专家下 `save_dispatched_x=False` 也会启用这条路径。选择保存已派发的 X 时使用 `save_dispatched_x=True, redispatch_x=False`。不融合时，原有的 `dispatch_rebuilder` 用法仍然有效。

显式输入接口 `y, counts = mega_moe(x, ids, p, w1, w2, buffer, shared_l1_weights=sw1, shared_l2_weights=sw2)` 保持缓冲区输入不变。两种接口均可传入 `weight_grad_out=(dw1, dw2)`，融合训练还支持 `(dw1, dw2, dsw1, dsw2)`。这些张量须与对应权重的形状、设备和 BF16 类型一致，连续、无重叠且不要求梯度。反向覆盖指定输出，相应权重不再通过 autograd 累加梯度。

```python
# 常用参数，默认原位写入 y。
def bf16_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=None, shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    activation="swiglu", activation_clamp=None, fast_math=True,
    *, weight_grad_out=None, shared_x=None, shared_out=None,
): ...
```

| 参数 | 类型、形状与用途 |
| --- | --- |
| `sym_buffer.x` / `y` | 连续 BF16 `[B,H]`。`y` 使用独立存储，调用前 `requires_grad=False`。传给 `y.backward(grad_y)` 的 `grad_y` 也为 BF16 `[B,H]` |
| `sym_buffer.topk_idx` | 连续 int32 `[B,K]`，存放全局专家 ID |
| `sym_buffer.topk_weights` | 连续 BF16 或 FP32 `[B,K]`。每个 TopK slot 对应一个权重 `p`，返回的 `dP` 与 `p` 同类型 |
| `l1_weights` / `l2_weights` | 连续 BF16 张量，成对使用 `[L,2I,H]` / `[L,H,I]` 或 `[L,H,2I]` / `[L,I,H]` |
| `cumulative_local_expert_recv_stats` | 可选的 int32 `[L]`，在原值上累加各本地专家接收的行数 |
| `activation_clamp` | `None` 或 0 表示不截断；正值对 Gate 作上界截断、对 Up 作双侧截断。激活使用 `"swiglu"`，`fast_math=True` |

| `need_grad` / `route_weight_before_gmm2` | 前向乘权位置 | 反向 |
| --- | --- | --- |
| `need_grad=False`, `route_weight_before_gmm2=False`（推理默认，后乘） | SwiGLU 输出进入 GMM2，源 rank 在 Combine 中乘 `p` 并累加（通信与计算更轻） | 仅前向；开启 autograd 且任一输入要求梯度时会报错 |
| `need_grad=False`, `route_weight_before_gmm2=True`（推理前乘，训推一体） | `Hp = SiLU_FP32(Gate) × Up × FP32(p)` 后进入 GMM2，与对应 Native 训练前向逐 bit 一致 | 仅前向（BF16 与 W8A8 均支持；W4A8 不支持） |
| `need_grad=True`（训练，固定前乘） | 同前乘；`flexbal=False` 走 Native，`flexbal=True` 走 FlexBal 负载均衡 | 通过 `y.backward(grad_y)` 计算 `dX`、`dP`、`dW1`、`dW2`（及融合共享梯度） |

各 rank 先设置当前 NPU、使用相同的 SHMEM endpoint，再传入已初始化的 PyTorch EP 通信组，或使用 `StoreGroup.from_env(bf16=True)`。下面以 EP8、每卡 4 个专家为例。传入原始 `x`、`topk_weights`、`w1`、`w2` 张量，每个张量可独立设置 `requires_grad`。示例在前向前对需要梯度的张量设置 `requires_grad=True`。

```python
import torch
from deep_ep_experimental.megamoe import SymmBuffer, bf16_mega_moe

buffer = SymmBuffer(
    ep_group, num_experts=32, num_max_tokens_per_rank=4096,
    num_topk=6, hidden=7168, intermediate_hidden=3072,
    mma_type="bf16xbf16", need_grad=True,
    gmm1_save_type="bf16", max_recv_tokens=27648,
)
buffer.x = x
buffer.topk_idx = topk_idx
buffer.topk_weights = topk_weights
buffer.validate_inputs(x.shape[0])  # 预检，在计时区间外执行
buffer.prepare(x.shape[0])         # 可选：提前准备临时 workspace

y = torch.empty_like(x, requires_grad=False)
bf16_mega_moe(y, w1, w2, buffer)
y.backward(grad_y)
buffer.destroy()                  # 所有反向完成后，所有 rank 同序释放
```

推理时构造 `need_grad=False` 的 buffer，填入相同的输入和权重，调用 `bf16_mega_moe(y, w1, w2, buffer)` 即可。连续推理若复用预分配的 `y`，应在调用流上先排入对上一份结果的读取，再发起下一次前向。其他流也在读取该结果时，调用流须先等待这些读取完成。训练 buffer 在 `torch.no_grad()` 下仍按训练顺序乘权，同时跳过构图和跨调用保存。

BF16 支持 EP=2～1024，E 须能被 EP 整除，本分支将每卡物理专家槽位上限扩至 64，E≤2048。负载均衡接口进一步限定为每卡最多 32 个 Home 和 32 个副本。Host `tile` 策略支持 EP2/4/8/16/32/64/128。在线 `moonep_rank_proportional` 支持 EP8/16/32/64/128，要求每卡副本槽数等于 Home 数。`moonep_plus` 和 `moonep_rank` 使用原 EP8 协议。EP32/64 的真机门禁和 P1 对照见 [多机验收](docs/balancing.md#large-ep-bf16)。B=1～65536，1≤K≤min(32,E)，H 和 I 均为 256 的倍数，具体形状还须满足 Dispatch 和激活的 UB 容量。`max_recv_tokens` 按单个 rank 接收的路由行数配置。训练必须显式传入；推理和 W4A8 使用相同的默认上限 `num_max_tokens_per_rank × EP × min(K,L)`。每个 token 的 TopK 专家互不重复，最多有 `min(K,L)` 条路由落到同一 rank，因此该值覆盖路由集中到热卡的情况。已知峰值时可指定较紧的容量。

`num_max_tokens_per_rank` 是每个 EP rank 单次输入 `x[B,H]` 的最大行数，不乘 EP 或 TopK。扩容到 65536 需要同时更新 Python 和 Host 扩展并重新编译安装。较大的 B 仍受显存容量限制。对于各 rank 都为 B=49152、K=10 的 EP8 `moonep_rank_proportional` 训练，`max_recv_tokens=565248` 覆盖现有 115% Home 直通门槛及目标均衡负载，保持与更大接收容量相同的配额和副本选择；其他策略不能直接套用这一容量。

#### 训练保存状态

`gmm1_save_type` 决定 Gate/Up 的来源，默认保存 BF16，也可选 `mxfp8` 量化保存或 `none` 在反向重算，见[反向调度](#bf16-反向调度)。dP 在 FP32 中计算并归约，送入 GMM 的 Hp 和 dZ 使用 BF16。SHMEM 窗口由运行时持有，Host Plan 借用该窗口，按输入形状、类型和保存配置复用 tiling 及前向临时 workspace；权重布局在每次调用时确定。Host 和设备使用同一套缓冲区偏移公式。

每张源卡在 SHMEM 中按 token 存一份前向 X，反向在同一区域存一份 dY。专家卡按路由索引取行。
路由索引、前乘所需的 p 和 Combine 回传槽按每卡源 token 数乘以 TopK 分配。 每次反向读取对应前向保存的索引，因此多个 microbatch 可以连续前向后逆序反向。

训练时 `SymmBuffer(..., save_dispatched_x=True)` 默认将专家端 X 和 TopK weight 保存在本次前向的 autograd context 中。行序依次为本地专家、源 EP rank、源内 token/TopK slot。BF16、MXFP8 的 Gate/Up 也按此顺序保存，MXFP8 的 scale 和 clipping 掩码与对应行对齐。

框架自行重建时设置 `save_dispatched_x=False`，并在每次前向前设置 `sym_buffer.dispatch_rebuilder` 为该 microbatch 的无参函数。反向调用该函数取得连续的设备端 UInt8 缓冲。缓冲依次存放 `[max_recv_tokens, H]` BF16 X 和 `[max_recv_tokens]` 原 dtype 的 p，两段分别按 512 字节对齐。异步重建时，回调须让调用流等待生产端事件。每个前向独立记录回调，支持多前向后逆序反向。直接调用原生 Plan 的框架可以在 `plan.forward(..., capture_timer=False, save_dispatched_x=False)` 后将重建张量传入 `backward`。

BF16 前反向在框架当前 NPU 流上执行。同一 `SymmBuffer` 切换调用流时，新流会等待上一条流已提交的工作，之后再复用共享通信区。反向临时 workspace 在调用流上分配，用完即可按流序复用。前反向同流时，前向保存的原始张量在最后一个引用释放后也可复用。若框架重建了 `dispatch_output`，或 autograd hook 换回了新的存储，算子会登记反向使用流，保护尚未完成的读取。

同一 EP 组的调用顺序、配置和 p 的 dtype 须一致。

#### BF16 前向缓冲

前向按 Wave 从多个源 rank 取行，供 GMM1 和 SwiGLU 连续计算。推理与训练统一使用交错流水模式（与 W8A8 交错 Wave 调度对齐，不再区分 0/1 编译开关）。接收容量超过 8 个 Wave 时，临时 X 和 GMM2 输出共用 8 个循环槽，可借用的 Y 空间计入槽容量。每个槽容纳一个 Wave 的全部专家切片。

量化与 BF16 共用专家内的路由索引、peer 映射和行区间计算。量化路径搬运 token 和 scale，BF16 训练搬运 X 和配对的路由权重 p；源 rank 按原 TopK slot 顺序用 FP32 累加各路结果。两者的 SwiGLU 共用数学公式，量化路径使用默认除法，BF16 使用高精度除法。

| 调度 | Hp 空间 | 同一槽何时可覆盖 |
| --- | --- | --- |
| 模式 0，GMM1/GMM2 交错 | 与临时 X 等行数，独立存放 | 上一轮使用该槽的 Combine 全部发完，Dispatch 才能写下一轮 X。 |
| 模式 1，GMM1/GMM2 分阶段 | 按完整接收容量分配 | 上一轮整行 Hp 就绪后可以覆盖 X。全部 SwiGLU tile 完成后 GMM2 接管循环槽，每次回绕等待上一轮 Combine 发完。 |

#### BF16 反向调度

| `gmm1_save_type` | Gate/Up 来源与计算方式 |
| --- | --- |
| `bf16` | 直接读取前向保存的 BF16 Gate/Up，结合 dHp 计算 dP、Hp 和 dZ。 |
| `mxfp8` | 按行读取每 32 列的量化值和 scale，以 FP32 解码后舍入到 BF16。启用 clipping 时读取同行的掩码。 |
| `none` | 使用前向保存或框架重建的 X，按整专家重算 GMM1。SwiGLUGrad 等重算的 Gate/Up 和对应的 dHp 就绪后计算。 |

保存 Gate/Up 时，反向可使用 Wave 调度。每个专家的 dO 按规范行序划为 128 行块，尾块取实际行数。每个专家只选一次块序，Dispatch、dHp、SwiGLUGrad 共用。令 `Cmax` 为接收容量截断后单个源 rank 发给该专家的最大行数。专家的有效行数不超过一波容量时，从本 rank 的起始块依次访问并回绕。超过一波容量时，每 `ceil(Cmax / 128)` 块一组，先访问各组第一个块，再访问各组第二个块。只有一组或每组仅一块时，自然按顺序访问。各块始终写回自己的规范行地址。

AIV 写完本块 dO 后发布 ready。AIC 等本块就绪再算 dHp；SwiGLUGrad 等对应 dHp 列就绪。AIC 等 dO 时可为已有完整 dO 和 Hp 的前序专家算一个 dW2 输出 tile，算完重查 dO。后续 dW2 跳过已完成的 tile。dW1、dW2 的每个输出 tile 始终沿整专家的行做归约。

每个元素的 dHp 参与乘积后，Hp 才可覆盖同一位置。dHp 和 dW2 读完该专家的 dO 后 dX 才可覆盖 dO。三种保存模式的 dP 均按对应设备小算子的 FP32 整行求和顺序归约。各专家按源 rank 前缀将结果写入独立 SHMEM 回传区，每条 route 的 dP 与输入 p 同类型。跨卡发送核回读确认后进入屏障，源卡再恢复原 token 和 TopK slot 顺序。

## 2. 编译安装

W4A8、W8A8 和 BF16 使用同一个 wheel，包含一个 MegaMoE Host 扩展和设备库 `libmegamoe_kernel.so`，沿用根仓选定的 SHMEM 运行库。先准备 Linux、Ascend950、CANN 9.2.0、Python ≥3.11 及匹配的 Torch/torch_npu 环境，再在该环境中运行：

```bash
git clone https://github.com/lueelu/DeepEP.git
cd DeepEP
source /path/to/cann/set_env.sh
bash experiments/megamoe/scripts/build.sh
python -m pip show ascend-deepep
```

`build.sh` 默认开启 `DEEPEP_BUILD_MEGAMOE` 和 `DEEPEP_MEGAMOE_TIMER`，自动初始化锁定版本的 SHMEM/CATLASS 子模块，校验已有 SHMEM 或按需构建，再构建并安装 wheel。`PYTHON=/path/to/python` 可指定解释器，`DEEPEP_MEGAMOE_TIMER=OFF` 可关闭设备打点。已激活 Conda 时，脚本优先使用该环境的运行库。

已有 SDK 可通过 `SHMEM_ROOT`、`CATLASS_ROOT` 指定。仓内子模块须与[依赖锁文件](../../dependencies.lock.json)一致，且工作区干净。需要重建仓内 SHMEM 时，停止使用该 SDK 的作业后传 `--rebuild-shmem`。wheel 位于 `dist/build-*/`，运行前按脚本输出设置 SHMEM 的 `LD_LIBRARY_PATH`。

直接从根目录构建时，基础包的 `pip wheel` 默认关闭 MegaMoE。按[构建文档](../../docs/build.md)准备好 SHMEM、CATLASS 和 Python 构建依赖后，用以下命令启用量化推理和 BF16 前反向。安装时选择本次生成的 wheel（下例假设 `dist/` 中只有这一个 wheel）。

```bash
export DEEPEP_NPU_ARCH=Ascend950
export DEEPEP_BUILD_MEGAMOE=ON
python -m build --wheel --no-isolation
python -m pip install --force-reinstall --no-deps dist/*.whl
```

## 3. 多机测试

`SymmBuffer` 的 `ranks_per_node` 默认为 `0`。同一 EP 组内，各机的 rank 数相同且按机器连续编号时，可填每机参与该组的 rank 数，例如 `8`。

各节点使用同一 wheel，并加载相同的 CANN 和 SHMEM 环境。W4A8 的批量脚本从控制机启动；BF16 的推理和训练使用同一测试脚本，在每个节点运行 `torchrun`。W8A8 可通过量化接口调用，当前批量脚本固定生成 FP4 权重，没有权重 dtype 开关。`--input bf16` 只切换 W4A8 的激活输入。

### W4A8 批量测试

控制机通过 SSH 访问各节点，每个节点需要 8 张空闲 NPU。各节点使用相同绝对路径的共享 checkout 和匹配的 Conda/CANN 环境。在仓库外创建机器配置，将示例地址替换为分配到的节点，通过 `--hosts-file` 传入。

```json
{
  "hosts": ["<node-1>", "<node-2>", "<node-3>", "<node-4>"],
  "master": "<node-1>"
}
```

EP32/64/128 分别需要4/8/16个不同节点。`master` 可省略，默认使用列表首节点。
主节点排在 rank0～7，其余节点保持列表顺序。仓库不提供实际机器池。
在一台控制机设置远端环境后启动：

```bash
export CONDA_BASE=/path/to/conda
export CONDA_ENV=your_env
export ASCEND_ENV=/path/to/cann/set_env.sh
export HOSTS_FILE=/path/outside/checkout/hosts.json
# REMOTE_USER 默认为控制机当前用户，可按需覆盖；默认使用 SSH 密钥。
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --ep-size 32 --plan
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --ep-size 32
```

入口编译一次、逐节点安装同一 wheel，再运行测试及解析 timer；不会更新 Git 分支。
`CONDA_BASE`、`CONDA_ENV`、`ASCEND_ENV` 必须显式设置，路径对应每台远端机器。
密码登录可设置 `SSH_AUTH=password` 并安装 sshpass，密码通过交互输入或 `SSHPASS` 提供。
实际机器配置、凭据和输出报告不要加入版本控制。

#### 常用参数

| 参数 | 默认 / 作用 |
| --- | --- |
| `--mode perf\|accuracy` | 默认 perf 执行性能测试；accuracy 检查全量输出和专家计数 |
| `--input fp8\|bf16` | 默认 fp8；只改变输入类型，权重仍为 FP4 |
| `--config NAME或路径` | 默认 `deepseek_v4_pro`；可传模型 JSON 路径 |
| `--bs-values 96,4096` | 覆盖 JSON 中 BS 列表；每个 BS 单独启动 |
| `--capacity 1024` | 指定 API 和 Golden 共同使用的 SymmBuffer capacity，默认取 BS 列表最大值 |
| `--variable-token-counts` / `--no-variable-token-counts` | 在相同等长输入上对比变长和固定协议，省略时使用 API 默认值。实际变长输入用下方的级联测试 |
| `--require-ll` | LL 专项验收时要求所有 rank 在 warmup 后实际使用 LL panel，任一 rank 回退即失败 |
| `--routing balanced\|random\|skewed` | 默认 balanced；random/skewed 用于精度压力测试 |
| `--no-timer` | 关闭打点和解析；默认自动保存、解析主节点 rank0～7 |
| `--no-parse-timer` | 跳过自动流水解析，保留原始 timer 和耗时拆分 |
| `--ep-size 32\|64\|128` | 默认64；分别为4/8/16台八卡机器 |
| `--hosts-file 路径 / --master-ip IP` | 必填机器列表 JSON / 覆盖列表内的主节点 |
| `--master-port / --shmem-port` | 默认29654 / 26733，必须不同且未占用 |
| `--skip-build / --wheel 路径` | 复用已安装身份匹配的唯一 wheel / 指定共享 wheel；不再编译，但仍向各机安装 |
| `--prepare-only / --plan` | 只部署并检查 / 只预览 |
| `--timeout 秒` | 每阶段、每 BS 默认7200秒 |

`balanced` 路由按全局 `[token, top-k]` 顺序轮转目标 rank，再轮转卡内 expert。
精度使用相同路由生成 CPU Golden。修改算子或包内 Python 后，需要重新构建安装，
首次运行时省略 `--skip-build`；修改文档或启动脚本无需重编算子。

以下命令使用8节点机器文件，执行 EP64：

```bash
# 全量精度测试，关闭设备打点。
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --mode accuracy --bs-values 96,4096 --no-timer

# W4A8 使用 BF16 激活输入，容量 96 默认前乘权，测性能并解析流水。
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --input bf16 --bs-values 96

# EP128：将 HOSTS_FILE 改为包含16个节点的配置。
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --ep-size 128
```

#### 模型和共享专家配置

默认模型：H=7168、I=3072（gate+up 总宽6144）、全局384路由专家、TopK=6、S=0。
EP32/64/128 分别每卡12/6/3个路由专家；共享专家不计入384，`num_shared_experts` 表示**每卡**数量。

已提供两个配置，只有 `num_shared_experts` 不同，其余模型、BS、seed 和轮次一致：

- [`deepseek_v4_pro`](python/deep_ep_experimental/megamoe/configs/deepseek_v4_pro.json)：无共享专家，默认配置。
- [`deepseek_v4_pro_shared1`](python/deep_ep_experimental/megamoe/configs/deepseek_v4_pro_shared1.json)：每卡额外1个共享专家，不减少原有路由专家。

```bash
# 每卡1个共享专家，全量精度检查 BS96/4096。
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --config deepseek_v4_pro_shared1 --mode accuracy --no-timer

# 使用相同配置执行性能测试，并自动采集、解析主节点8卡流水。
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --config deepseek_v4_pro_shared1
```

需要其他数量可复制 JSON、修改 `num_shared_experts` 后使用 `--config /path/to/case.json`。
脚本按配置生成共享专家权重，算子和 CPU Golden 使用同一组权重。共享专家数由 JSON 的 `num_shared_experts` 指定，命令行没有 `--shared-experts` 开关。warmup、iters 和 seed 也在 JSON 中设置。

### BF16 多机测试

在每台机器上运行下面的命令。以两台八卡机器为例，`NODE_RANK` 分别设为 0、1，`MASTER_ADDR`、`MASTER_PORT`、`SHMEM_PORT` 和共享输出目录 `REPORT_DIR` 取相同值。预留三个互不冲突的端口：`MASTER_PORT`、`SHMEM_PORT` 及 `SHMEM_PORT + 2`。设备列表使用本机卡号，EP 取全局 `WORLD_SIZE`。

示例运行 EP16、每卡 3 个路由专家的训练前反向。`--expert-per-rank` 只统计路由专家。

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  experiments/megamoe/tests/bf16/test_mega_moe.py 0,1,2,3,4,5,6,7 \
  --seq 8192 --hidden 5120 --ffn 2304 --topk 6 --expert-per-rank 3 \
  --topk-weight-dtype bf16 --data-profile equal_weights --routed-scaling-factor 1 \
  --routing-mode balanced --swiglu-limit 10 --save-gmm1-output bf16 \
  --shmem-ip-port "tcp://${MASTER_ADDR}:${SHMEM_PORT}" --output "$REPORT_DIR"
```

在同一条命令上加 `--inference` 即可测 BF16 推理前向。训练时加 `--timer` 可采集前反向，`--timer-ranks` 选择采集的全局 rank。`--output` 使用新目录；跨节点收集打点时，各节点须能读取同一共享目录。

## 4. 测试与验证范围

组件 [tests/](tests/) 下的公共回归覆盖 Python 接口、运行时生命周期、wheel 和跨 rank 计时统计。W4A8 与 BF16 的专项用例分别位于 [tests/w4a8/](tests/w4a8/) 和 [tests/bf16/](tests/bf16/)。以下 pytest 命令运行 CPU 回归，不启动 NPU kernel。在仓库根目录运行：

```bash
python -m pip install -r experiments/megamoe/tests/requirements.txt
python -m pytest experiments/megamoe/tests -q
```

| 设备验证路径 | 精度对照 | 性能和打点 |
| --- | --- | --- |
| W4A8 推理 | 同输入的 CPU Golden，对比全量输出和专家计数，包含配置的共享专家 | profiler 统计前向 kernel 耗时；Timer 单独采集 |
| W8A8 推理 | W4A8 批量脚本只覆盖 FP4 权重，W8A8 需使用 FP8 权重单独验证 | 当前量化 Timer 仅支持 W4A8 |
| BF16 推理 | CPU FP64 真值和设备小算子，对比后乘权的 Y 和专家计数 | 连续下发前向，统计稳态耗时 |
| BF16 训练 | CPU FP64 真值和设备小算子，检查 Y、专家计数、dX、dP、dW1、dW2 | 分别测前向、反向和完整前反向，可单独采集训练 Timer |

Ascend950 设备验证按配置分别记录：

- 构建安装检查基础包与 MegaMoE wheel，以及 MegaMoE 启用时 Timer 开、关两种构建。
- 精度覆盖各路径支持的输入类型、路由分布、接收容量边界和多次调用；共享专家用例只在 W4A8 下运行。
- 生命周期检查同一 buffer 切换 B、多流使用、初始化与销毁，以及多机长时间运行。
- 各 EP 规模分别核验。性能对照固定输入、软件版本和计时范围，分别记录各测试入口的性能指标。

### W4 变长和路由切换验证

单机双卡可用下列命令检查普通 MTE A4W4 跨过 1024 的批量切换。测试复用同一个缓冲区，按顺序重复两轮，并核对后端、专家计数和全部输出。去掉 `--variable-capacity 4097` 可测等长输入，将 `--no-route-weight-before-quant` 改为 `--route-weight-before-quant` 可测前乘权。切换参数时请使用新的输出目录。

```bash
torchrun --standalone --nproc-per-node=2 experiments/megamoe/tests/w4a4/npu_cascade.py \
  --experts 16 --hidden 1024 --intermediate-hidden 256 --topk 6 --mode a4w4 \
  --require-mte --bs-values 1024,1025,2048,4097 --variable-capacity 4097 \
  --no-route-weight-before-quant --repeat-batches 2 --output-dir ./a4-mte-variable-post
```

单机 EP8 可在配置好 SHMEM 端口后运行以下命令，在同一个计划中依次检查全有效、最后一张卡屏蔽一个槽、全部屏蔽和恢复有效。加 `--require-mte` 时只接受普通优化 MTE Wave，去掉该参数时要求 LL。可切换为 `--mode a4w4`，也可加 `--no-shared` 测试无共享专家的情况。

```bash
torchrun --standalone --nproc-per-node=8 experiments/megamoe/tests/w4a4/npu_cascade.py \
  --experts 384 --mode a8w4 --bs-values 32,64,65,128 --variable-capacity 1024 \
  --require-mte --check-route-switch --no-route-weight-before-quant --output-dir ./wave-check
```

各卡在同一轮使用相同的 BS，也可以逐轮切换 BS。下例按给定顺序循环 20 轮，检查两块回传区交替使用时的结果。首轮与独立参考计算比较，后续各轮与首轮逐元素比较。将 `--repeat-batches 20` 替换为 `--check-queue-overflow` 可单独检查同一专家的路由计数超出本卡 BS 后，异常结果能否返回且后两轮合法输入能否恢复。日常调用仍需用 `validate_inputs` 检查单个 token 内的重复专家编号。

```bash
torchrun --standalone --nproc-per-node=2 experiments/megamoe/tests/w4a4/npu_cascade.py \
  --experts 16 --hidden 1024 --intermediate-hidden 256 --topk 6 --mode a4w4 \
  --bs-values 32,63,64,65,255,256,257,1024 --repeat-batches 20 \
  --no-route-weight-before-quant --output-dir ./ll-repeat
```

### W4A8 测试结果

W4A8 精度覆盖 FP8 和 BF16 两种激活输入、均衡及非均衡路由。小 BS 和 Prefill 的切换可用 B=255/256/257/512、S=0/1/2 检查；同一 buffer 反复切换 `256 → 257 → 256` 可检查同步协议和槽位复用。连续调用还需覆盖 epoch 回绕。CPU Golden 缓存在 `benchmark-golden/`，相同配置可复用。

`batch_launch.py` 在终端输出各 BS 的 `[PERF]` 或 `[ACCURACY SUMMARY]`，报告保存到 `benchmark-runs/ep<EP>_<时间>_<编号>/`。性能来自关闭 Timer 时 profiler 采集的 kernel Duration；原始打点来自单独的采集调用。 流水分析默认解析主节点 rank 0～7，导出时间线 JSON 和各阶段耗时。

| 目录内文件 | 内容 |
| --- | --- |
| `summary.txt` | 各 BS 的性能/精度汇总 |
| `logs/node_<n>_<stage>*.log` | 各节点的构建、Golden、运行、解析日志 |
| `bs_<B>/rank_0/bs_<B>/accuracy.json` | 全部 rank 的精度报告 |
| `bs_<B>/rank_<r>/bs_<B>/profiling.json` | 性能汇总；同目录保留 `kernel_samples.json` 和 `profiler/` |
| `bs_<B>/bs_<B>/timer/` | 主节点8卡原始 `.bin`、`rank_<r>_npu_time.json`、CSV 和 `timer_breakdown.txt/json` |

共享专家的 Timer 分别标记 GMM1、GMM2、两者的前处理以及 SwiGLU，共五类事件。N192/N224 的 tile 元数据记录实际 N 分块，沿用现有 JSON 格式；没有独立的 count 诊断事件。原始 Timer 数据可离线解析。

```bash
python -m deep_ep_experimental.megamoe.timer /实际结果目录/bs_96/bs_96/timer --ranks 0-7
```

所有 BS 执行成功后，终端输出 `[DONE] all nodes completed`；执行或报告校验失败时返回非零退出码。

<a name="bf16测试"></a>

### BF16 测试

以下单机八卡示例覆盖训练前向和反向，TopK weight 为 FP32，Gate/Up 保存为 BF16，SwiGLU 不截断。多机使用[同一入口](#bf16-多机测试)。 输入生成、CPU FP64 真值、设备小算子参考和精度评价都在同一测试入口。使用 `--help` 可查看精度、性能和 Timer 参数。

```bash
python experiments/megamoe/tests/bf16/test_mega_moe.py 0,1,2,3,4,5,6,7 \
  --seq 4096 --hidden 7168 --ffn 3072 --topk 6 --expert-per-rank 4 \
  --topk-weight-dtype fp32 --save-gmm1-output bf16 --swiglu-limit 0
```

| 在同一测试命令上选择 | 检查内容或计时口径 |
| --- | --- |
| `--inference --skip performance --bitwise` | 推理前向。Y 和专家计数与设备小算子逐 bit 对照 |
| `--skip performance --bitwise` | 按所选保存模式，将每个 rank 的 Y、dX、dP、dW1、dW2 与设备小算子全张量逐 bit 比较，另核对专家计数 |
| `--skip performance --bitwise-bigop` | 在双标杆检查之外，逐元素比较上述五项输出与未压缩 BigOp 的原始字节。即使选择 MXFP8 保存，对照仍为未压缩 BigOp。counts 单独按整数值检查；报告列出各项的差异元素数和首个差异的展平索引，有差异即判失败 |
| `--skip precision` | 训练每轮取 EP 组最慢 rank，分别报告前向、反向、完整前反向的 P50 和线性插值 P95，见 `summary.json` 的 `ep_performance`。加 `--profile-forward-kernel` 单独采集设备 kernel |
| `--inference --skip precision` | 连续下发推理前向，统计稳态耗时 |
| `--timer` | 单独采集训练前反向的设备时间线，解析方式见[核内打点](#bf16-核内打点) |

训练可通过 `--save-gmm1-output` 选择 `bf16`、`mxfp8` 或 `none`，并切换 BF16/FP32 路由权重和 balanced/random 路由。各 rank 的 `shmem_bytes` 为实际分配的对称窗口字节数。`event_tail_half_rank_max_mean_ms` 取正式轮次的后半段，逐轮取各 rank 最长 Event 耗时，再求平均。

**与 BigOp、MC 对照。** 同机使用 `--compare-forward` 或 `--compare-backward`，同时构建 MegaMoE 和 EP_GMM_FUSED。对照时固定形状、路由、TopK weight 类型和 seed。三条路径依次启动，逐 rank 核对输入指纹。

- `--compare-forward` 比较三种前向，MegaMoE 按指定保存模式执行训练前向。MC 使用 `alltoallv_gmm` 和 `gmm_alltoallv`，与 BigOp 共用乘权、激活和 TopK 归并。路由计划和权重布局提前准备，计时包含每次调用的数据重排、通信和计算；MC 关闭 AllToAllV 输出导出。
- `--compare-backward` 使用 `save=bf16`，分别测训练前向和完整反向。MC 前向导出专家端 X，反向用 AllToAllV-GMM 计算 dHp 并导出 dO，再用 GMM-AllToAllV 回传各路 dX。三路使用相同的输入和上游梯度 dY，逐 rank 核对 Y、dX、dP、dW1、dW2，反向 Event 和 kernel 计时均从前向建图完成后开始。

`summary.json` 中的三路性能报告分别列出 NPU Event 和设备 kernel 耗时（ms）。Event 单独采样。kernel 耗时按 rank 和轮次统计，分别对一次前向或反向中的计算、通信区间取并集，重叠部分只计一次。两列均取正式轮次的后半段，逐轮取最慢 rank 再求平均。各 rank 的原始样本和 profiler 导出保存在 `--output` 指定的新目录。

**多 microbatch 生命周期。** 两卡回归在同一 `SymmBuffer` 上连续前向、逆序反向，逐字节比较各 microbatch 与串行执行的输出和梯度。三种保存模式均覆盖跨流恢复保存张量、使用框架重建的 `dispatch_output` 和非连续 `grad_y`。加 `--stress-iterations 32` 可检查连续复用。

```bash
torchrun --standalone --nproc-per-node=2 experiments/megamoe/tests/bf16/bf16_lifecycle.py
```

#### BF16 核内打点

构建时启用 `DEEPEP_MEGAMOE_TIMER=ON`，由 `deep_ep_experimental.megamoe.timer.bf16.capture.TimerCapture` 单独采集前反向。

前向时间线在每个物理核上按实际 Wave 标记 Dispatch、GMM1、SwiGLU、GMM2 和 Combine。例如 `wave_1_AIC_GMM1_0` 是该核在 Wave 1 上的第一个 GMM1 任务；同一核、同一 Wave 内的 GMM1 任务从 0 编号。事件详情含专家号和行段。

反向 Wave 的编号表示 dO Dispatch、dHp 和 SwiGLUGrad 的访问顺序。同一波可包含同一专家内相隔较远的块，事件中的起始行是专家内的规范行号。

`wave_7_AIC_BW_DHP_E2` 表示 Wave 7 计算专家 2 的 dHp。`wave_7_AIC_BW_DW2_EARLY_E1` 表示该核等待 Wave 7 的 dO 时，提前计算了专家 1 的一个 dW2 输出 tile。常规 dW2 显示为 `AIC_BW_DW2_E1`。`save=none` 走专家调度，先重算 GMM1。

反向主图保留 Wave 内的工作片段。对于 dW1、常规 dW2、GMM1 重算等专家阶段，同一物理核连续执行同一专家的工作显示为一块；遇到其他任务或已记录的等待则断开。块长包含相邻 tile 间的调度间隔，`active_us` 是块内各打点片段的时长之和。`*_backward_detail_trace.json` 保留逐 tile 坐标和时间。

每个 AIV 的 dP 归约和回传在反向主图上显示为一段 `AIV_BW_DP_REDUCE_SEND`。在明细图中展开 `AIV_BW_DP_REDUCE`，可查看各批 `AIV_BW_DP_SEND` 的起止时间、专家和目标 rank。

时间线 JSON 的事件列表在 `traceEvents` 字段中。`ts`、`dur` 的单位为微秒；`displayTimeUnit: "ns"` 让 Chrome 按纳秒区分同一核上相邻的短事件。

同一组 EP8 原始文件可以导出两种视图。默认隐藏等待；带等待的前向主图展示各核每个 Wave 的首个阶段等待，详细图保留采集到的全部等待。

```bash
python -m deep_ep_experimental.megamoe.timer.bf16 timer --ranks 0-7 --no-include-wait --output-dir traces/work
python -m deep_ep_experimental.megamoe.timer.bf16 timer --ranks 0-7 --include-wait --output-dir traces/with-wait
```

打开 `all_rank_forward_trace.json` 查看 8 个 rank，或打开 `rank_0_forward_trace.json` 单看一张卡。每个 rank 使用自己的前向起点，跨卡横坐标表示相对进度。
