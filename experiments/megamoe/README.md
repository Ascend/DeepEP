<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# MegaMoE

200B EP32 日常迭代和整网交付统一使用 `flexbal_train` 和 `SymmBuffer`，见 [FP32 dW 整网接入与验收](docs/flexbal-train-ep32-fp32.md)。两种模型的调用和迁移说明见 [MXFP8 FlexBal 单层训练接口](docs/flexbal_train.md)。下文还记录了兼容构建的开发和诊断接口。

MegaMoE 在 Ascend950 上融合专家路由、两次分组矩阵乘、SwiGLU 和结果归并。各路径共用 `deep_ep_experimental.megamoe` 包和 `SymmBuffer`，由 `mma_type` 选择计算类型。构建和多机批量测试脚本位于 [scripts/](scripts/)。

| 路径 | `mma_type` | 公开接口 | 共享专家 |
| --- | --- | --- | --- |
| W4A8 推理 | `"fp8xfp4"` | `fp8_fp4_mega_moe` | 每卡 0～8 个 |
| W8A8 推理与训练 | `"fp8xfp8"` | `fp8_fp4_mega_moe` | 可选 1 个本地共享专家，默认 MXFP8 投影，也支持 BF16 投影 |
| BF16 推理与训练 | `"bf16xbf16"` | `bf16_mega_moe` | 可选 1 个本地 BF16 共享专家 |

## 1. 输入、输出与公开接口

下文用 `B` 表示每卡输入 token 数，`H` 表示隐藏维度，`I` 表示 SwiGLU 输出宽度（BF16 测试中的 `--ffn`），`K` 表示 TopK。`E` 为全局路由专家数，`L = E / EP` 为每卡路由专家数，`S` 为每卡共享专家数。两个接口均原地写入调用方分配的 BF16 输出 `y[B,H]`，返回 `None`。

### 量化推理接口（W4A8、W8A8）

```python
# 公开调用签名；原位写入 y，返回 None。
def fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=None, shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    recipe=(1, 1, 32), activation="swiglu",
    activation_clamp=None, fast_math=True,
    *, x=None, timer=None, prepared_weights=None,
) -> None: ...
```

| 参数/输入 | 类型、形状与用途 |
| --- | --- |
| `y` | 调用方预分配的 BF16 `[B,H]` 输出，不能与输入重叠 |
| `sym_buffer.x / x_sf` | 默认输入：FP8 E4M3 `[B,H]` + E8M0 `[B,H/32]`，调用前填入 buffer 的前 B 行 |
| `x` | 可选 BF16 `[B,H]`，覆盖 buffer 中的 FP8 输入；内部量化为 FP8，**不是 BF16 GEMM** |
| `sym_buffer.topk_idx` | int32 `[B,K]`，全局专家 ID，同 token 不重复且不能为 -1 |
| `sym_buffer.topk_weights` | FP32 `[B,K]` 路由权重；BF16/FP8 输入均从 buffer 读取路由 |
| `l1_weights / l2_weights` | 两对 `(weight, scale)`，W4A8 使用 FP4 E2M1，W8A8 使用 FP8 E4M3，两者的 scale 均为 E8M0 |
| `shared_l1_weights / shared_l2_weights` | W4A8 的两对共享权重可同为打包 FP4 或原生 FP8 E4M3，scale 均为 E8M0。W8A8 使用两份 BF16 权重，形状为 `[1,2I_shared,H]` 和 `[1,H,I_shared]`，同时传入原始 BF16 X。默认关闭共享专家 |
| `cumulative_local_expert_recv_stats` | 可选 int32 `[L]`，在原值上累加专家接收 token 数 |
| `timer` | 可选，仅 W4A8 支持。单独诊断时传入新分配的 `buffer.allocate_timer()` |

`recipe/activation/fast_math` 使用签名中的默认值。此处的量化推理入口不接受 `activation_clamp`，训练的截断规则见下文。所有张量在 buffer 所在 NPU 上。
量化输入 buffer 是普通 NPU 存储。传入已有的 FP8 数据和 scale 时，`AIV_QUANT` 负责打包到通信区，不会再次量化。

在测试或推理前调用 `w1, w2 = transform_weights_for_mega_moe(raw_w1, raw_w2)`，从原始 ND 权重准备输入。这一步不计入算子耗时。两种量化格式的原始布局如下。

| 权重 | W4A8，uint8，每字节打包两个 FP4 值 | W8A8，FP8 E4M3 | E8M0 scale |

W8A8 的路由专家在推理和训练都支持两种权重布局。W1 沿输出维先存 Gate，再存 Up。

| 布局 | W1 | W2 |
| --- | --- | --- |
| Canonical | `[E,2F,H]` | `[E,H,F]` |
| Megatron | `[E,H,2F]` | `[E,F,H]` |

推理的 GEMM 直接读取相应布局的连续 FP8 数据。两种布局的 E8M0 scale 都按逻辑输出通道排列，W1 为 `[E,2F,ceil(H/64),2]`，W2 为 `[E,H,ceil(F/64),2]`。
| --- | --- | --- | --- |
| GMM1 | `[L,2I,H/2]` | `[L,2I,H]` | `[L,2I,H/64,2]` |
| GMM2 | `[L,H,I/2]` | `[L,H,I]` | `[L,H,I/64,2]` |

原始 GMM1 权重沿输出维先放 Gate，再放 Up。W4A8 优化入口使用按计算块打包的路由权重和 E8M0 scale，将 Gate 与 Up 按 128 列配对，所有支持的 BS 都沿用这套执行布局。与 GitCode 一致，`keep_planar` 默认为 `True`，准备融合 GMM1 布局时也保留一份 planar 布局。传入 `keep_planar=False` 可只保留执行所需的布局。W8A8 的 FP8 权重保持原布局。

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

#### W4 低时延推理

`SymmBuffer` 沿用主干的 MTE 和 URMA Runtime。LL 是 MTE 内部的低时延执行路径，按实际输入、拓扑和资源自动选择。单机用 MTE 回传，多机可同时使用独占 UDMA 队列。EP4/8 沿用主干的大批量 URMA 选择条件。

- 单机支持 2～8 个 rank，多机支持 2～8 个完整的 8 卡节点。按节点连续排列 rank，通过 `ranks_per_node` 或 torchrun 的 `LOCAL_WORLD_SIZE` 提供每机卡数。多机 LL 需要同序 HCCL 进程组和两条带宽比为 3∶1 的 CLOS 平面。计算侧需要 32 个 AIC 和 64 个 AIV。
- 路由专家均匀切分，总数不超过 1024，每卡 1～128 个，K 为 1～16，S 为 0 或 1。缓冲区容量为 1～1024，支持各 rank 使用不同本地 BS。每个 token 的有效路由专家不重复。
- H 为 1024～8192 的 512 倍数，I 为 256～4096 的 128 倍数。BF16 归并帧满足 `2 * H * (K + S) <= 208 * 1024`。I 未按 256 对齐时，首次预热在私有权重副本中补齐 Gate、Up、Down 和量化尺度。调用方仍传原始 I。
- LL 支持量化前乘权和 GMM2 后乘权的 A8W4、A4W4、标准 SwiGLU（可选正限幅）、缓冲区内的量化输入和同宽 A8W8 共享专家。权重可用连续的预处理张量或 A8W4 连续 `PreparedWeights`。TensorList、训练、软限幅和融合 RMSNorm 继续按各自能力选路。
- LL 窗口占用 `38 MiB + 4 * 1024 * H * K` 字节，包含两个回传区。普通 Wave 支持同一配置时，单精度缓冲区为其保留独立地址。各 rank 在预热时共同确定执行路径。更换权重、输入来源或融合操作后，同序执行 `prepare(B)` 并重新预热。图捕获与计时期间复用同一组权重和缓冲区。LL 需要实时路由，计算回放使用普通 MTE。
- 多个同精度层可以串行共用一个 Buffer。每层保留一套预处理后的权重和 scale，首次使用时在所有 rank 同序执行 `prepare(B)` 并预热该层。完成预热后，在输入来源、权重布局、执行路径和融合操作不变的情况下，可以轮换这些层，也可以分别捕获计算图。重复调用请复用同一批张量对象，重新创建视图会导致缓存未命中。
- LL 为每套活跃的路由和共享权重组合保留转换后的布局，会增加常驻显存。释放源张量后，对应的普通缓存自动释放。调用 `buffer.invalidate_ll_weights()` 会清空该 Buffer 所有层的普通缓存。在 `torch.inference_mode()` 下原地更新权重或 scale 后，所有 rank 必须同序执行此操作，再调用 `prepare(B)` 并重新预热。已捕获的图仍引用原有布局，更新权重后需要重新捕获。图使用的布局保留到 Buffer 销毁。
- 双卡回归可运行 `torchrun --standalone --nproc-per-node=2 experiments/megamoe/tests/w4a4/ll_multilayer_smoke.py`，分别检查 A8W4 和 A4W4 两层交替回放与各层预热输出是否逐元素一致。
- 普通 MTE 的 A4W4 支持 EP2～128、每卡 1～128 个专家、S0/S1、每卡容量 1～65536、H 为 1024～8192 的 256 倍数、I 为 256～4096 的 128 倍数。使用 `mma_type="fp4xfp4"`，按 `layout="a4w4_nd"` 准备权重，调用 `fp4_fp4_mega_moe`。
- 65536 是输入行数上限。实际可用容量还受 1 GiB 对称通信窗口和工作区显存限制，取决于 H、TopK、专家数和乘权位置。普通 W4 在容量不超过 1024 时默认量化前乘权，超过 1024 时默认 GMM2 后乘权。各容量均默认支持变长。两项可独立选择。LL 的容量上限仍为 1024。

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

#### 共享专家策略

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

### BF16 与 W8A8 训练的 Gate/Up 保存和截断

训练时在 `SymmBuffer` 上独立设置 `gmm1_save_type`（路由）和 `shared_gmm1_save_type`（共享）。BF16 和 W8A8 两路均默认保存 `"bf16"`。Python `None` 取默认值，字符串 `"none"` 表示反向重算。若需复现旧版 W8A8 路由压缩保存，显式设置 `gmm1_save_type="mxfp8"`。共享投影精度 `shared_precision` 与保存格式独立。原参数 `save_shared_gate_up=False` 等价于共享不保存，与显式保存冲突时会报错。

| 保存模式 | 跨越前反向的状态 | 反向输入 |
|---|---|---|
| `"none"` | 不保留 Gate/Up，重算需能取得原始 X 的相应方向和正向 W1 | 重新执行 GMM1 |
| `"bf16"` | 截断前 BF16 Gate 和 Up | 两个原值平面，直接按原值判定越界 |
| `"mxfp8"` | E4M3 值、每 32 列一份 E8M0 scale，若开启截断另存三个位图 | 在 UB 解码，用前向越界位图决定梯度 |

调用 `bf16_mega_moe` 或训练态 `fp8_fp4_mega_moe` 时传 `activation_clamp=L`。默认 `None` 或 0 关闭截断。正的有限 FP32 阈值同时用于路由和共享，先计算 `g=min(Gate,L)`、`u=clamp(Up,-L,L)`，再计算 `SiLU(g)*u`。恰好等于边界时保留梯度。量化后即便跨过阈值，也只按量化前 Gate 高、Up 低、Up 高三种越界判定清零对应梯度。每次前向分别记录阈值。保存模式不改变前向计算，MXFP8 回读会影响梯度，精度验证使用各自参考。

融合共享专家在前向使用 BF16 临时投影，选 MXFP8 时只持久保留压缩状态。路由保存按接收容量分配，共享保存按本地 token 数分配。每个 Gate/Up 元素对的有效负载分别为 BF16 的 4 字节、MXFP8 的 2.0625 字节或带截断掩码的 2.4375 字节，未含对齐和临时空间。

### 框架接管共享专家

BF16 和 W8A8 都默认融合共享专家。需要框架接管时，在每次调用前分别设置 `sym_buffer.shared_forward` 和 `sym_buffer.shared_backward`。两者可以独立启用。保留原生反向时，框架前向必须与原生共享投影、激活和舍入规则匹配。W8A8 使用 `prepared_shared_weights` 时须保留融合前反向。

- `shared_forward(x, sw1, sw2, save, limit)` 先于路由 kernel 发起，返回无参等待函数。路由 kernel 入队后调用等待函数，取得 `(shared_y, gate_up)`。只返回共享分支的输出 `[M,H]`，算子负责与路由结果相加。为匹配原生舍入请返回 BF16。保存时返回截断前的 BF16 原值 `[2,M,F_shared]`，压缩由算子处理。重算或无梯度调用时 `save=False`，可返回 `None` 作为第二项。
- `shared_backward(x, sw1, sw2, gate_up, dy, limit)` 返回无参等待函数，调用后取得 `(dx, dw1, dw2)`。重算时 `gate_up=None`。压缩并开启截断时，适配层以正负无穷标记原始越界值，回调必须先按阈值截断再计算激活。
- 两个回调收到同一批次的 FP32 阈值，0 表示关闭。开启时只有严格越界的分量梯度清零，注意核对框架在等号处的梯度规则。前向也支持仅关键字参数 `*, limit`。四参数旧前向回调仅可在关闭截断时使用。
- 异流执行时，生产流先等待输入就绪并记录输入张量的用流。等待函数让调用流等待完成事件，并在返回张量上调用 `record_stream` 记录消费流。外部共享计算与结果相加不在路由主核 Timer 内，性能评估还需检查完整调用耗时。

### W8A8 训练接口

沿用 `fp8_fp4_mega_moe`。`SymmBuffer` 使用 `mma_type="fp8xfp8"`、`need_grad=True`，X、W1、W2 传原始 BF16 Tensor。框架可在创建 buffer 时通过 `max_recv_tokens` 指定每卡的接收容量，该值须覆盖路由最集中的 rank 实际收到的行数。省略时使用自动容量。

路由 SwiGLU 先将未加权激活舍入到 BF16，再用 FP32 乘 TopK 权重，结果转回 BF16 后量化。反向用同样舍入的激活与 dHp 在 FP32 计算内积得到 dP。框架准备一维 MXFP8 操作数时，使用 `npu_dynamic_mx_quant(..., scale_alg=1)`。每 32 个元素共用一份 E8M0 scale，非零组按 `ceil(log2(amax / 448))` 取指数。

- `save_dispatched_x=True` 时，前向按专家规范行序保存通信使用的 X、相应的 scale 和同行 TopK weight。设为 `False` 时，反向优先使用框架为本次前向登记的重传结果。没有框架回调时，算子复用前向路由表重传 X。
- `dispatch_bf16=False`（默认）时，源卡沿 H 将 X 和 dY 量化成 E4M3，连同 E8M0 scale 发送。专家端需要 token 向操作数时，先解码为 BF16，再沿 token 量化。设为 `True` 时，需要 token 方向的阶段搬原始 BF16，两个方向各自从原值量化。前向只需要 H 方向时，两种设置都发 MXFP8。重传和本地路由使用相同的量化规则。
- 框架回调在默认模式下可返回 `(X_h, scale_h, p)`，原值模式下可返回 `(X_bf16, p)`。框架也可按所选模式预先准备好方向，返回 `(X_h, scale_h, X_token, scale_token, p)`。已保存 Gate/Up 时，后者的 H 向数据和 scale 可传 `None`。X 和 p 都按本地专家、源 rank、源内 token/slot 排列。token 向量化从每个专家的首行起每 32 行一组，GEMM 存储补齐到 64 行。
- 共享专家使用 `num_shared_experts=1`，共享 Gate/Up 默认以 BF16 保存。`save_shared_gate_up=False` 时，反向从本地 X 和共享 W1 重算。该选项独立于路由专家的 `gmm1_save_type`。共享权重的 GMM1 输出通道按 Gate、Up 排列。
- W8A8 共享投影默认使用 MXFP8，三个投影分别舍入到 BF16。`shared_precision="bf16"` 改用 BF16 投影。两种精度的推理和训练前向使用同一 Wave 调度，Gate/Up 与路由准备并行，SwiGLU 按 tile 穿插，Down 按行组交给 Unpermute。
- 共享专家融合前向时，路由 Wave 按接收容量分配临时区。路由传 MXFP8 X 时，共享投影复用源卡 H 向量化结果；路由传 BF16 X 时，共享投影在源卡量化，路由 GMM1 在专家卡量化。框架执行共享前向时，路由临时区仍按原条件使用 8 槽。
- 前向融合后，框架可在调用前设置 `sym_buffer.shared_backward`。回调接收本地 X、两份共享权重、保存的 Gate/Up（重算时为 `None`）、dY 和裁剪上限，返回等待函数。等待函数返回共享 dX、dW1、dW2。反向先发起共享回调，框架可将共享计算与 X 重传重叠。算子在启动路由反向 kernel 前调用等待函数，路由 kernel 结束后合并两支 dX。未设置回调时，共享梯度在反向 kernel 内计算。每次前向分别记录其共享回调和路由重传回调。
- 路由保存 BF16 或 MXFP8 时，反向只需 W1、W2 的转置操作数。选 `"none"` 时还需 W1 的正向量化结果，按整专家重算 Gate/Up。
- W8A8 训练的路由权重默认按 `32×32` 块量化，每块共用一个 E8M0 scale。框架可调用 `prepare_w8a8_weights(W1, W2)`，从本地 FP32/BF16 权重的 BF16 数值准备正向和转置布局，反向使用同一份 FP8 值的转置。需要逐行量化时传 `weight_quant="1d"`，正向和转置各自沿 K 每 32 个值量化。将结果作为 `prepared_weights=` 传给 `fp8_fp4_mega_moe`，同一参数版本的多个 microbatch 可复用，优化器更新后重新准备。位置参数 W1/W2 承接梯度。内置共享 MXFP8 权重也按 `32×32` 块量化。框架自量化时，使用 `prepare_shared_w8a8_weights` 打包双方向操作数，再通过 `prepared_shared_weights=` 传入。
- W8A8 训练的权重准备函数直接接受 Canonical 或 Megatron 权重。两者共用正向和 dgrad 的量化操作数格式，反向按传入的 W1/W2 形状返回梯度。框架侧如何省去 BF16 预转置、处理单向 MXFP8 和共享权重，见[两种权重布局接入方案](docs/w8a8-weight-layout-adaptation.md)。

BF16 和 W8A8 训练的 `ranks_per_node` 默认为 `8`。EP rank 按节点连续编号且每台机器的 rank 数相同时，可传入实际数量，EP 组大小须能被它整除。其他分组布局显式传 `0`。

W8A8 训练的权重量化、前向和反向均在调用方当前 NPU 流上执行。同一 buffer 切换调用流时，新流等待上一条流已提交的工作。MXFP8 反向复用解码后的 Gate/Up；开启裁剪时，梯度沿用前向保存的裁剪掩码。

路由专家设为 `gmm1_save_type="mxfp8"` 或 `"bf16"` 时，反向按 Wave 衔接 dO Dispatch、dHp 和 SwiGLUGrad。dO 的一个专家内 256 行块到齐后，AIC 即可计算对应的 dHp，AIV 按已完成的 tile 消费结果。权重梯度仍沿完整专家的规范行序归约。`gmm1_save_type="none"` 沿用整专家 GMM1 重算和原反向调度。共享专家通过 `shared_gmm1_save_type` 独立控制保存与重算。

<a name="bf16前向与训练"></a>

### BF16 接口

推理和训练调用同一个 `bf16_mega_moe`。`SymmBuffer.need_grad` 决定路由权重的乘法位置和反向语义。默认只算路由专家。配置 `num_shared_experts=1` 并传入两份共享权重时，前向同时计算本地 BF16 共享专家。

```python
# 公开调用签名；原位写入 y，返回 None。
def bf16_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=None, shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    activation="swiglu", activation_clamp=None, fast_math=True,
    *, weight_grad_dtype=None, weight_grad_out=None,
) -> None: ...
```

| 参数 | 类型、形状与用途 |
| --- | --- |
| `sym_buffer.x` / `y` | 连续 BF16 `[B,H]`。`y` 使用独立存储，调用前 `requires_grad=False`。传给 `y.backward(grad_y)` 的 `grad_y` 也为 BF16 `[B,H]` |
| `sym_buffer.topk_idx` | 连续 int32 `[B,K]`，存放全局专家 ID |
| `sym_buffer.topk_weights` | 连续 BF16 或 FP32 `[B,K]`。每个 TopK slot 对应一个权重 `p`，返回的 `dP` 与 `p` 同类型 |
| `l1_weights` / `l2_weights` | 连续 BF16 张量，成对使用 `[L,2I,H]` / `[L,H,I]` 或 `[L,H,2I]` / `[L,I,H]` |
| `shared_l1_weights` / `shared_l2_weights` | 连续 BF16 张量 `[1,2I_shared,H]` / `[1,H,I_shared]`。第一份权重按 Gate、Up 排列，`I_shared` 为 64 的倍数 |
| `cumulative_local_expert_recv_stats` | 可选的 int32 `[L]`，在原值上累加各本地专家接收的行数 |
| `activation_clamp` | `None` 或 0 表示不截断；正值对 Gate 作上界截断、对 Up 作双侧截断。激活使用 `"swiglu"`，`fast_math=True` |
| `weight_grad_dtype` / `weight_grad_out` | 训练原生 dW 默认 FP32，可显式选择 BF16。可传入两个路由 dW 输出缓冲，融合共享反向时也可一并传入两个共享 dW。PyTorch 的 `.grad` 遵循参数 dtype |

| `need_grad` | 前向乘权位置 | 反向 |
| --- | --- | --- |
| `False`（默认，推理） | SwiGLU 输出以 BF16 进入 GMM2，源 rank 按 TopK slot 在 FP32 中乘 `p` 并累加 | 仅前向；开启 autograd 且任一输入要求梯度时会报错 |
| `True`（训练） | `Hp = BF16(SiLU_FP32(Gate) × Up × FP32(p))`，随后进入 GMM2 | 通过 `y.backward(grad_y)` 计算所需的 `dX`、`dP`、`dW1`、`dW2` |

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

BF16 支持 EP=2～1024，E 须能被 EP 整除，每卡 1～32 个路由专家，E≤2048。B=1～16384，1≤K≤min(32,E)，H 和 I 均为 256 的倍数，具体形状还须满足 Dispatch 和激活的 UB 容量。`max_recv_tokens` 按单个 rank 接收的路由行数配置。训练必须显式传入；推理和 W4A8 使用相同的默认上限 `num_max_tokens_per_rank × EP × min(K,L)`。每个 token 的 TopK 专家互不重复，最多有 `min(K,L)` 条路由落到同一 rank，因此该值覆盖路由集中到热卡的情况。已知峰值时可指定较紧的容量。

#### 训练保存状态

共享 Gate/Up 默认保存为 BF16。`save_shared_gate_up=False` 时从本地 X 和共享 W1 重算。默认由算子计算共享反向。框架接管时，在该 microbatch 前向前设置 `sym_buffer.shared_backward(x, shared_w1, shared_w2, gate_up, dy, limit)` 回调。回调返回无参函数，调用后取得共享 dX、dW1、dW2；异步实现应在取数时让调用流等待共享梯度就绪。重算时回调收到的 `gate_up` 为 `None`。

`gmm1_save_type` 决定 Gate/Up 的来源，默认保存 BF16，也可选 `mxfp8` 量化保存或 `none` 在反向重算，见[反向调度](#bf16-反向调度)。dP 在 FP32 中计算并归约，送入 GMM 的 Hp 和 dZ 使用 BF16。SHMEM 窗口由运行时持有，Host Plan 借用该窗口，按输入形状、类型和保存配置复用 tiling 及前向临时 workspace；权重布局在每次调用时确定。Host 和设备使用同一套缓冲区偏移公式。

每张源卡在 SHMEM 中按 token 存一份前向 X，反向在同一区域存一份 dY。专家卡按路由索引取行。
融合共享专家反向且路由 Gate/Up 已保存时，AIV0 搬运路由 dY，AIV1 同时计算共享 SwiGLU 梯度。算子内重传 X 时临时借用 dX 回传区发布源 X，所有 peer 取完 X 后再写回 dX。路由 Gate/Up 需要重算时，先取齐重算所需的 X。
路由索引、前乘所需的 p 和 Combine 回传槽按每卡源 token 数乘以 TopK 分配。 每次反向读取对应前向保存的索引，因此多个 microbatch 可以连续前向后逆序反向。

训练时 `SymmBuffer(..., save_dispatched_x=True)` 默认将专家端 X 和 TopK weight 保存在本次前向的 autograd context 中。行序依次为本地专家、源 EP rank、源内 token/TopK slot。BF16、MXFP8 的 Gate/Up 也按此顺序保存，MXFP8 的 scale 和 clipping 掩码与对应行对齐。

`save_dispatched_x=False` 时，默认由反向 kernel 用该 microbatch 的源卡 X、p 和前向路由表重传。专家端按与前向保存相同的行序接收。融合共享反向时，发布源端输入与共享 dHp 并行，专家端收取 X/p 与共享权重及输入梯度计算并行。

框架自行重建时，在每次前向前设置 `sym_buffer.dispatch_rebuilder` 为该 microbatch 的无参函数。反向调用该函数取得连续的设备端 UInt8 缓冲。缓冲依次存放 `[max_recv_tokens, H]` BF16 X 和 `[max_recv_tokens]` 原 dtype 的 p，两段分别按 512 字节对齐。异步重建时，回调须让调用流等待生产端事件。一次调用的所有 EP rank 采用相同的重传方式。每个前向独立记录输入来源，支持多前向后逆序反向。

直接调用原生 Plan 时，`forward(..., save_dispatched_x=False)` 后可将框架重建的 UInt8 张量传给 `backward` 的 `dispatch_output`。选择算子重传时，此位置传本次前向的 BF16 源 X，并设置 `source_replay=True`。

BF16 前反向在框架当前 NPU 流上执行。同一 `SymmBuffer` 切换调用流时，新流会等待上一条流已提交的工作，之后再复用共享通信区。反向临时 workspace 在调用流上分配，用完即可按流序复用。前反向同流时，前向保存的原始张量在最后一个引用释放后也可复用。若框架重建了 `dispatch_output`，或 autograd hook 换回了新的存储，算子会登记反向使用流，保护尚未完成的读取。

同一 EP 组的调用顺序、配置和 p 的 dtype 须一致。

#### BF16 前向缓冲

前向按 Wave 从多个源 rank 取行，供 GMM1 和 SwiGLU 连续计算。推理固定使用模式 0，训练默认也使用模式 0；训练构建时设置 `DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=1` 可切到模式 1。接收容量超过 8 个 Wave 时，临时 X 和 GMM2 输出共用 8 个循环槽，可借用的 Y 空间计入槽容量。每个槽容纳一个 Wave 的全部专家切片。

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

默认配置下，W4A8、W8A8 和 BF16 使用同一个 wheel，包含一个 MegaMoE Host 扩展和设备库 `libmegamoe_kernel.so`，沿用根仓选定的 SHMEM 运行库。以下命令默认构建完整包。只需要训练时，完成克隆和 CANN 环境加载后，直接用下一节的训练命令替换默认构建命令即可。先准备 Linux、Ascend950、CANN 9.2.0、Python ≥3.11 及匹配的 Torch/torch_npu 环境，再在该环境中运行：

```bash
git clone -b feature/xixing-megamoe-moon-ep32 https://github.com/WanhaoZhang/DeepEP.git
cd DeepEP
source /path/to/cann/set_env.sh
bash experiments/megamoe/scripts/build.sh
"${PYTHON:-python3}" -m pip show ascend-deepep
```

`build.sh` 默认开启 MegaMoE 和 UDMA，按发布配置关闭设备打点。脚本自动初始化锁定版本的 SHMEM/CATLASS 子模块，校验已有 SHMEM 或按需构建，再构建并安装 wheel。`PYTHON=/path/to/python` 可指定解释器。需要采集设备打点时设置 `DEEPEP_MEGAMOE_TIMER=ON`。已激活 Conda 时，脚本优先使用该环境的运行库。

### 选择训练构建模式

`DEEPEP_MEGAMOE_BUILD_MODE` 在构建时生效。日常只开发 W8A8 训练时，在仓库根目录执行

```bash
DEEPEP_MEGAMOE_BUILD_MODE=w8a8_train bash experiments/megamoe/scripts/build.sh
# 按构建脚本末尾提示设置 LD_LIBRARY_PATH，然后检查已安装的 wheel
"${PYTHON:-python3}" -I -c 'from deep_ep_experimental.megamoe import build_mode; print(build_mode())'
```

| 取值 | W8A8 训练 | BF16 训练 | 推理 |
| --- | --- | --- | --- |
| `full`（默认） | 支持 | 支持 | 支持 |
| `train` | 支持 | 支持 | 不含 |
| `w8a8_train` | 支持 | 不含 | 不含 |
| `flexbal_train` | W8A8 训练，保留动态精度与 clamp，使用 rank planner | 不含 | 不含 |
| `flexbal_dev` | 融合 MXFP8，支持 FP32/BF16 路由和 dW、非零 clamp | 不含 | 不含 |
| `bf16_train` | 不含 | 支持 | 不含 |

训练构建用 `SymmBuffer(..., need_grad=True)` 选择训练接口。训练中的 `torch.no_grad()` 仍可用。推理或计算重放请用 `full`。仅改变运行环境变量不能恢复未编译的入口。直接构建 wheel 时还需 `DEEPEP_BUILD_MEGAMOE=ON`。同一环境安装另一模式会替换当前 wheel，可从 `build_mode()` 和 `deep_ep/_build_info.json` 核对实际安装的版本。

`train` 和 `w8a8_train` 使用相同的 W8A8 训练设备代码。训练计划已将路由权重整理为统一布局，前向省去未使用的推理布局和旧共享分支。反向按实际 tile 大小及 dP 缓存条件裁剪冗余路径。W8A8 路由和共享专家保留 `none`、`bf16` 和 `mxfp8` 三种 GMM1 保存方式。原生融合仍支持 clamp 和 X 重传。内核保留原优化等级和内联策略，前反向调用没有新增检查或同步。

### FlexBal 日常迭代与整网交付

200B EP32 的 P50-corr 和整网用同一套 `flexbal_train` 构建。用 `SymmBuffer` 接入设备端比例规划，前反向分阶段准备权重。具体参数及 A/B 步骤见 [整网接入与验收](docs/flexbal-train-ep32-fp32.md)。

```bash
DEEPEP_MEGAMOE_BUILD_MODE=flexbal_train DEEPEP_MEGAMOE_UDMA=ON bash experiments/megamoe/scripts/build.sh
```

- 路由权重由调用方传入完整 FP32。路由和共享 GMM1 的 Gate/Up 默认保存 BF16。四个 dW 显式提供 FP32 输出缓冲。200B 回放使用 clamp 10，路由权重只缩放一次，系数为 2.5。
- `flexbal_dev` 用于固定形状的[单层预注册对照](docs/flexbal_train.md)。它支持相同的主测精度和非零 clamp，共享 GMM1 固定保存 BF16，不支持分阶段权重回调。两个 FlexBal 模式都要求 UDMA，保留设备 rank planner。需要独立 EP8 placement 入口时选 `w8a8_train` 或 `full`。
- 正式整网运行时 `DEEPEP_MEGAMOE_LAUNCH_BARRIER` 不设置或设为 0。独立主核 profiler 采样时再对齐启动。

### 增量编译

构建脚本按模式分开保存 CMake 构建目录和打包目录。首次切换到某个模式需要构建，切回原模式可以继续使用它的增量目录。前反向会并行编译，整包耗时取决于最长的编译任务及后续链接和打包。仅删去其他入口不保证按对象数量等比例加速。

在同一个源码目录重复执行 `build.sh` 会复用 CMake 构建目录。设备入口分别记录 Host、Cube 和 Vector 的头文件依赖。修改 W8A8 反向专用头时，只重编引用它的入口并重新链接。共享头、编译器或入口编译参数变化也会触发相应的重建。请保留 `build/` 并确保源文件修改时间准确。替换整个工具链或保留旧时间戳覆盖源码后，请改用全新的构建目录。

前向专用的 Dispatch 调度放在 `common/mega_moe_forward_transport.hpp` 中。只修改这个文件不会触发 W8A8 反向编译。修改共用的 `common/mega_moe_transport.hpp` 时仍会重编前反向。

如需在重新生成构建目录后复用设备对象，可在**编译时**设置 `DEEPEP_MEGAMOE_OBJECT_CACHE` 为可信的私有绝对路径。建议按工具链版本隔离，并使用本地磁盘。编译器工作目录固定在同一源码树的 `experiments/megamoe` 下，因此切换构建目录仍可命中。源码路径、编译参数、编译器和依赖文件内容均参与校验。缓存命中仍会生成当前依赖表，按当前源码打包 wheel。取消该环境变量即可关闭对象缓存，同目录的增量构建仍生效。首次冷编或实际修改反向代码仍需编译反向对象。

```bash
export DEEPEP_MEGAMOE_OBJECT_CACHE="$HOME/.cache/megamoe-cann92"
DEEPEP_MEGAMOE_BUILD_MODE=w8a8_train PIP_VERBOSE=1 bash experiments/megamoe/scripts/build.sh
```

详细日志里 `[MegaMoE] compile` 表示编译，`[MegaMoE] hit` 表示校验后恢复。CMake 判断入口已经是最新时，两种日志都不会出现。

需要先检查 W8A8 训练的设备代码时，可以复用已配置为 `flexbal_dev`、`flexbal_train`、`full`、`train` 或 `w8a8_train` 的 CMake 目录。先用 `find build -name CMakeCache.txt` 找到已开启 MegaMoE 的配置，取文件所在的目录作为 `BUILD_DIR`。确认缓存中的源码路径、CANN 和构建开关与本次一致。旧目录首次引入以下新目标时，在仓库根目录先执行一次 `cmake -S . -B "$BUILD_DIR"` 更新构建规则。

```bash
cmake --build "$BUILD_DIR" --target megamoe_check_w8a8 --parallel 2
```

只改一侧时可将目标换成 `megamoe_check_w8a8_forward` 或 `megamoe_check_w8a8_backward`。这三个目标用原编译参数加 `-fsyntax-only` 检查训练入口的 Host 包装、Cube 和 Vector 代码，不生成设备对象，不写对象缓存。独立的 Host 绑定、设备指令生成、栈和 UB 资源限制、链接及上卡验证仍需走正常构建。运行时调整 UDMA 调度或 FlexBal 策略标志无需重新打包。切换编译期开关后要重新配置。

需要提前生成正式设备对象时，用 `megamoe_objects_w8a8_forward`、`megamoe_objects_w8a8_backward` 或 `megamoe_objects_w8a8`。例如只改了反向调度，可以执行

```bash
cmake --build "$BUILD_DIR" --target megamoe_objects_w8a8_backward
```

这些目标复用正式构建的编译规则和依赖检查，不单独链接库或更新已安装的 wheel。继续在同一构建目录生成完整包时，未变化的对象会被复用。上机前仍需完成构建和安装。

| 修改内容 | 需要更新的设备对象 |
| --- | --- |
| 运行时的 UDMA Schedule、FlexBal 流水选择、clamp、GMM1 保存类型 | 不需要重新编译，按新配置重新创建计划或发起调用 |
| W8A8 训练专用的前向或反向头文件 | 只更新依赖该头文件的入口 |
| W8A8 训练共用的 MXFP8 流水策略 | 更新 W8A8 训练前反向 |
| `BF16_FORWARD_SCHEDULE` | 仅更新 Host，调度值通过 tiling 传给设备 |

表中编译选项省略了 `DEEPEP_MEGAMOE_` 前缀。更改编译选项后，Host 扩展和发布包仍要按新配置构建。切换 Timer 或变更前反向共用的布局、同步协议时，以真实依赖为准。

### W8A8 训练流水

W8A8 训练只编译一套前反向入口。数据和 Scale 独立缓冲，固定启用权重预取和 dW 连续调度。dW 按 M 方向每 4 个块分组，关闭 N 方向的 XOR 和蛇形遍历。前向 GMM2 分块重排和前向 Unpermute 流水化的实验分支已移除。原有的八个编译调优环境变量不再生效，训练计算顺序沿用此前的默认配置。

[MXFP8 流水策略](csrc/kernels/mega_moe/catlass_gmm/w8a8_tuning.hpp) 用 `constexpr` 按分块大小、L1 容量和[流水事件预算](csrc/kernels/mega_moe/catlass_gmm/mx_pipeline_budget.hpp) 计算缓冲级数。先为两级 Scale 留出空间，再尽量增加数据缓冲级数，剩余 L1 用于扩大 Scale 每级覆盖的 K 范围，最多覆盖 4096 个元素。当前 `256 × 256 × 256` 分块下，A 和 B 的三级数据缓冲共占 384 KiB，Scale 每级覆盖 16 个 K256 块，两级共占 128 KiB，合计 512 KiB。

### 训练与推理通信

W8A8 训练的 UDMA 调优有两个运行时开关。`DEEPEP_MEGAMOE_W8A8_UDMA_TUNING` 控制五段传输调优，`DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE` 控制调优开启时的分组、窗口和行包布局。两者均只接受 `0` 或 `1`，默认均为 `1`。切换时请统一设置同一 EP 组的所有 rank，见[通信调度与行包布局](docs/w8a8-training-framework-integration.md)。

FlexBal 全流水启用 UDMA Schedule 时，前向默认按设备能力启用预取、分批发布和共享专家提前计算。反向按调用方指定的 dW 类型选路，不改变梯度精度。

- 200B EP32 使用外置共享反向操作数并满足完整流水条件时，FP32 dW 复用分条带的 W1ᵀ MTE 预取和 dP 交接，保留 FP32 归主。五段 UDMA 只描述激活和梯度的主传输，不包含副本权重和副本 dW。
- 其余适用的 FP32 dW 非转置布局中，融合共享专家路径可由 AIV0 在共享梯度准备期间通过备用 QP 预取 W2ᵀ。W2ᵀ 完成后，每个来源的第一份 W1ᵀ 通过备用 QP 读取，同来源的后续副本保留 MTE。
- 启用副本 dW GET 时，W1ᵀ 请求完成后，AIV0 可复用备用 QP 读取已就绪的 FP32 梯度。提前归主最多用 20 路，收尾最多用 24 路，双缓冲共需 6 MiB。跨节点运行时，同节点来源最多使用其中 8 路。每块最多预取贡献表的前两个来源，按原顺序累加。额外来源、辅助核及无可用备用 QP 的路径仍用 MTE。
- BF16 dW 采用 MTE 分条带预取 W1ᵀ，并启用单来源归约和 dP 交接。两种精度均保留原有的布局、容量和就绪条件。

FlexBal 的 32 核 UDMA Combine 在满足条件时使用两队各 16 核，每核分配 16 行，同一 peer 单批最多提交 16 笔。前向 Y 在同一 Wave 内配对相邻的完整 256 行组，各组就绪后即可发送。没有配对、尾组或暂存空间不足时沿用原分工。反向 dX 在启用 FP32 副本梯度 GET 的整行路径按完整组轮转，跨专家延续顺序，尾组不占轮次。半行路径和 Dispatch 的提交粒度保持原样。无需额外环境变量。

同一 EP 组应保持配置一致。未显式指定时，EP32、M4096、H3584、F1792、Top8、每卡 8 个原生专家的完整流水在已注册融合 MXFP8、满足专用布局时，BF16 保存的前向标志为 `15607`，MXFP8 保存多一位批量量化标志，值为 `16119`。外置共享反向操作数、非转置 FP32 dW 的目标回放使用 `2732815`（`fc1a049d` 时为 `2208527`），新增独立的 `kOwnerAllPeerGet` 允许同机和跨机副本使用备用 QP 归主，保留原 dX 和权重预取分工。其余符合条件的 FP32 混合预取路径可见 `2560516`。最终值依赖实际可用的布局、槽数和通信资源。这些策略均支持非零 clamp。使用 `w8a8_train` 或 `flexbal_train` 时，任一非空的 `DEEPEP_MEGAMOE_FLEXBAL_FWD_*` 或 `DEEPEP_MEGAMOE_FLEXBAL_BWD_*` 调优项会让对应方向沿用原有手动配置规则，包括显式设为 `0`。使用预设脚本时，请清除对应方向的显式调优项以切回自动选择。

FlexBal 反向会把按 hidden 维量化的 dY 转为按 token 维量化，供 dW2 读取。默认情况下，能按条带发布就绪、条带任务完整且无法均分给 32 个工作核时，按物理专家槽轮换起始核，并用两个输出缓冲交替写回。其余任务保持原分工。这个选择由当前专家的行数和列宽决定，不依赖模型名、EP 大小或 GMM1 保存类型。

`DEEPEP_MEGAMOE_FLEXBAL_BWD_DY_PIPE` 未设置或设为 `0` 时采用上述自动选择。设为 `1` 时，沿用按前序专家累计任务数轮转的流水，仍需满足 dW2 就绪队列、分核和缓冲条件。两种模式使用相同的条带就绪协议。

FlexBal 的整行 dX 发送也按本卡的实际分配选路。开启 dW2 就绪队列及 dX 流水后，如果本卡有数据、所有非空物理专家的行数都是 1,024 的倍数，且没有选择宽窗口，32 个发送核自动分成 4 组。每个 256 行块交给一组的 8 个核，每核发送 32 行。每 4 块各组正好轮转一次。判断复用已有的专家行数扫描，不改变接收端的行布局、就绪协议或跨卡同步。

`DEEPEP_MEGAMOE_FLEXBAL_BWD_DX_32` 未设置或设为 `0` 时按上面的规则自动选择，设为 `1` 时允许对不规则专家中的完整块也分组。尾块仍由全部发送核处理。`DEEPEP_MEGAMOE_FLEXBAL_BWD_DX_WIDE=1` 保留宽窗口，与强制分组互斥。Host 报告的传输标志记录下发配置，自动分组取决于每个 rank 的 `physical_counts`。

BF16 和 W8A8 训练共用编译开关 `DEEPEP_MEGAMOE_UDMA`。`build.sh` 默认随 MegaMoE 开启 UDMA，直接从根目录构建 wheel 时该开关默认 `OFF`。设为 `OFF` 时五段远端通信都使用 MTE。开启 UDMA 后，`SymmBuffer` 的默认选择如下。

| 训练类型 | 前向 Dispatch X (`forward_dispatch`) | 前向 Combine Y (`forward_combine`) | 反向重传 X (`backward_redispatch`) | 反向 Dispatch dY (`backward_dispatch`) | 反向 Combine dX (`backward_combine`) |
|---|---|---|---|---|---|
| W8A8（mask 31） | UDMA | UDMA | UDMA | UDMA | UDMA |
| BF16（mask 31） | UDMA | UDMA | UDMA | UDMA | UDMA |

W8A8 和 BF16 推理默认使用 MTE。开启 UDMA 构建后，`forward_dispatch` 和 `forward_combine` 可以分别选择前向通信方式。普通 W8A8 训练以完整 token 行发送 Y 和 dX，反向按 256 行及尾组发布就绪。FlexBal 的物理专家使用 MTE Combine 时，前向 Y 和反向 dX 会在列块就绪后发送，对应的 UDMA Combine 使用整行。BF16 反向保存 Gate/Up 时按专家发布，重算时按 GM 缓冲区的行段发布。

构造 `SymmBuffer` 时，每个参数都可单独指定为 `"mte"` 或 `"udma"`，省略的阶段沿用表中的默认值。W8A8 训练的 GMM 流水和专家轮转随默认 kernel 启用，UDMA Forward Combine 在同一个 kernel 内按 EP 自动选路，覆盖 EP64 和 EP128。原生权重梯度默认用 FP32 写回。BF16 参数经 PyTorch autograd 返回的 `.grad` 遵循参数 dtype，框架可提供 `weight_grad_out` 保留 FP32 结果。前向保存 dispatched X 时，反向直接使用保存的数据。各 rank 使用相同设置。本卡数据使用本地拷贝，`dispatch_bf16` 单独控制通信数据类型。

已有 SDK 可通过 `SHMEM_ROOT`、`CATLASS_ROOT` 指定。仓内子模块须与[依赖锁文件](../../dependencies.lock.json)一致，且工作区干净。需要重建仓内 SHMEM 时，停止使用该 SDK 的作业后传 `--rebuild-shmem`。wheel 位于 `dist/build-*/`，运行前按脚本输出设置 SHMEM 的 `LD_LIBRARY_PATH`。

直接从根目录构建时，基础包的 `pip wheel` 默认关闭 MegaMoE。按[构建文档](../../docs/build.md)准备好 SHMEM、CATLASS 和 Python 构建依赖后，用以下命令启用量化推理和 BF16 前反向。安装时选择本次生成的 wheel（下例假设 `dist/` 中只有这一个 wheel）。

```bash
export DEEPEP_NPU_ARCH=Ascend950
export DEEPEP_BUILD_MEGAMOE=ON
python -m build --wheel --no-isolation
python -m pip install --force-reinstall --no-deps dist/*.whl
```

## 3. 多机测试

仓内 W8A8 训练入口优先使用 `torchrun` 的 `LOCAL_WORLD_SIZE`，省略时使用 `8`。每机 8 rank、按机器连续编号、EP≥32 且有 32 个 AIC 时，训练 kernel 自动交错逻辑 UDMA 队列。

各节点使用同一 wheel，并加载相同的 CANN 和 SHMEM 环境。W4A8 的批量脚本从控制机启动；BF16 的推理和训练使用同一测试脚本，在每个节点运行 `torchrun`。W8A8 可通过量化接口调用，当前批量脚本固定生成 FP4 权重，没有权重 dtype 开关。`--input bf16` 只切换 W4A8 的激活输入。

### W4A8 批量测试

控制机通过 SSH 访问各节点，每个节点需要 8 张空闲 NPU。各节点使用相同绝对路径的共享 checkout 和匹配的 Conda/CANN 环境。在仓库外创建机器配置，将示例地址替换为分配到的节点，通过 `--hosts-file` 传入。

```json
{
  "hosts": ["192.0.2.1", "192.0.2.2", "192.0.2.3", "192.0.2.4"],
  "master": "192.0.2.1"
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

BF16 训练融合共享专家的逐 bit 回归使用 [test_shared_bitwise.py](tests/bf16/test_shared_bitwise.py)。下面的单机 EP8 示例默认使用 DS Pro shape `M4096/H7168/F3072/TopK6`、每卡 6 个路由专家和 1 个共享专家。

```bash
DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29862 \
torchrun --standalone --nproc-per-node=8 \
  experiments/megamoe/tests/bf16/test_shared_bitwise.py --output ./bf16-shared-check
```

`report.json` 记录各 rank 的 Y、专家计数、dX、dP、路由 dW1/dW2 和共享 dW1/dW2 的逐 bit 检查。共享权重梯度复用 NPU GroupedMatmul 参考。加 `--shared-forward framework` 可检查框架异流共享前向与原生反向的衔接。用 `--shared-gmm1-save-type bf16`、`mxfp8` 或 `none` 切换共享保存策略，`--swiglu-limit` 控制截断。

## 4. 测试与验证范围

组件 [tests/](tests/) 下的公共回归覆盖 Python 接口、运行时生命周期、wheel 和跨 rank 计时统计。W4A8 与 BF16 的专项用例分别位于 [tests/w4a8/](tests/w4a8/) 和 [tests/bf16/](tests/bf16/)。以下 pytest 命令运行 CPU 回归，不启动 NPU kernel。在仓库根目录运行：

```bash
python -m pip install -r experiments/megamoe/tests/requirements.txt
python -m pytest experiments/megamoe/tests -q
```

| 设备验证路径 | 精度对照 | 性能和打点 |
| --- | --- | --- |
| W4A8 推理 | 同输入的 CPU Golden，对比全量输出和专家计数，包含配置的共享专家 | profiler 统计前向 kernel 耗时；Timer 单独采集 |
| W8A8 推理 | W4A8 批量脚本只覆盖 FP4 权重，W8A8 需使用 FP8 权重单独验证 | 推理 Timer 目前支持 W4A8 |
| W8A8 矩阵乘 | 逐专家核对 GMM1 和 GMM2 的 BF16 输出 | 独立测量单专家和多专家连续分核，比较不同 M、N、K 分块的耗时和 MFU |
| W8A8 训练 | [训练验证](tests/w8a8/run_training.py)与 NPU 小算子逐 bit 对照前向输出和梯度，覆盖 `bf16`、`mxfp8`、`none` 保存模式及启用时的共享 dW1/dW2；[Dispatch 重建](tests/w8a8/dispatch_rebuild.py)核对 X、scale 和 TopK weight 的行序及显存 | 分别报告前反向 Event 与单融合 kernel 的耗时，每轮取最慢 rank 后统计 P50；`--timer` 在性能采样后导出前反向时间线 |
| BF16 推理 | CPU FP64 真值和设备小算子，对比后乘权的 Y 和专家计数 | 连续下发前向，统计稳态耗时 |
| BF16 训练 | CPU FP64 真值和设备小算子，检查 Y、专家计数、dX、dP、dW1、dW2；融合共享专家使用独立的逐 bit 回归 | 分别测前向、反向和完整前反向，可单独采集训练 Timer |

BF16 和 W8A8 训练都支持 `--kernel-benchmark host|device`。每次前向和对应的反向分别采样，进入每个阶段前先等各卡完成上一阶段。两种模式都统计 profiler 中融合 kernel 的 Duration，每轮取最慢 rank，再计算 P50。

入核同步只用一个运行时开关 `DEEPEP_MEGAMOE_LAUNCH_BARRIER`，默认关闭，正式 wheel 无需重新编译。设置为 `1` 或 `ON` 后，BF16 和 W8A8 训练会在前向、反向主核各自发射前，在同一计算流上执行 SHMEM barrier。**同一 EP 组的所有 rank 必须使用相同设置，并按相同顺序调用算子。**

指定 `--kernel-benchmark` 时，`device` 在采样期间开启设备同步，`host` 在采样期间关闭设备同步。两者都会在结束时恢复进程原有的环境设置。每次前向和反向先同步本卡，等待 2 ms，再做组内 barrier，预热、主核采样和 Timer 均采用此顺序。主核耗时不含等待和 barrier。`device` 模式在 `*.intervals.json` 中记录起点、时长及设备 barrier 结束到 kernel 开始的间隔，单位为 µs。加 `--timer` 时以相同方式另采一对前反向。

#### W8A8 训练示例（8 卡，P2 Small 均衡单卡负载）

验证脚本默认以每个专家的 32×32 权重块为单位量化 W1/W2，共享 MXFP8 专家使用相同规则。前反向复用同一组 FP8 值，按 GEMM 方向排列 E8M0 scale。指定 `--weight-quant 1d` 可复现原有沿 K 每 32 个值量化的测试。2D 权重在计时前准备，单独报告准备耗时。

```bash
DEEPEP_MEGAMOE_W8A8_UDMA_TUNING=1 DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE=1 \
torchrun --standalone --nproc-per-node=8 experiments/megamoe/tests/w8a8/run_training.py \
    --seq 4096 --hidden 3584 --ffn 1792 --topk 8 --expert-per-rank 8 \
    --routing-mode balanced --max-recv-tokens 32768 --routed-scaling-factor 2.5 \
    --shared-expert fused --shared-backward fused --no-save-dispatched-x \
    --topk-weight-dtype fp32 --topk-weight-values full --weight-grad-dtype fp32 --weight-grad-out \
    --save-gmm1-output bf16 --shared-gmm1-save-type bf16 --swiglu-limit 10 --output results/w8a8-bf16-save
```

`--save-gmm1-output` 和 `--shared-gmm1-save-type` 分别选择路由与共享格式，均支持 `bf16`、`mxfp8`、`none`。`--swiglu-limit` 指定统一阈值。`--no-save-dispatched-x` 使用算子重传，叠加 `--framework-rebuild` 使用框架重建。用 `--dispatch-bf16` 验证直接从 BF16 量化两个方向。NPU 路由激活精度对照使用 `cann_ops_nn.clipped_swiglu`。`report.json` 保留各 rank 的逐 bit 结果、原始耗时和汇总。

W8A8 可用 `--microbatches 3` 连做三次前向，再逆序做三次反向。每次等最慢 rank 完成，相邻同向调用间隔 2 ms，前后向切换间隔 10 ms。报告单列权重量化、原生调用 Event、融合 kernel 和包含框架共享专家及重传的完整调用。人工间隔在 Event 之外，权重按本次固定输入预量化。独立采样单 kernel 时，各 rank 完成本地准备工作，在原生前、反向调用前集合，按每轮最慢 rank 汇总。完整 Event 沿用框架实际执行顺序。加 `--timer` 时，复用相同的权重和调用间隔，采最后一次前向及其对应的第一次反向，默认每组三个 microbatch。

Ascend950 设备验证按配置分别记录：

- 构建安装检查基础包与 MegaMoE wheel，以及 MegaMoE 启用时 Timer 开、关两种构建。
- 精度覆盖各路径支持的输入类型、路由分布、接收容量边界和多次调用；W4A8 推理和 W8A8 训练分别验证各自的共享专家路径。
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

#### BF16 和 W8A8 训练核内打点

构建时启用 `DEEPEP_MEGAMOE_TIMER=ON`，由 `deep_ep_experimental.megamoe.timer.bf16.capture.TimerCapture` 单独采集前反向。
W8A8 复用同一采集和解析入口。前向按 Wave 记录 Dispatch、GMM1、SwiGLU、GMM2 和 Combine 的阶段跨度。反向按专家记录 dO Dispatch、重算、dHp、SwiGLUGrad、dW1/dW2、dX 和 Combine，并记录 dP 的归约与回传。`--include-wait` 可显示反向 dHp 的专家 Dispatch 等待。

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

## W8A8 FlexBal on Ascend 950

Use `SymmBuffer(..., mma_type="fp8xfp8", need_grad=True, flexbal=True, max_recv_tokens=...)` on EP groups from 2 to 128. Set `ranks_per_node` to the actual node-local rank count and use the same node-major rank order as W8A8. FlexBal reserves one replica slot per home expert, supports at most 32 home experts per rank, and requires H and F to be multiples of 256. Local BF16 master weights can use the canonical or Megatron routed layout. The planner and in-kernel replica transfers run on each call. The W8A8 Wave consumes E4M3 weights with their E8M0 scales. Backward returns routed parameter gradients to their homes and leaves the shared expert local. Owner reduction follows the requested weight-gradient dtype, with FP32 as the default. Megatron callers receive the gradients in their input layout after reduction. `last_plan.snapshot` materializes the placement, source quotas and physical counts for diagnostics. Public receive counts use logical owner order. `flexbal_proportional=True` enables proportional source quotas.

W8A8 FlexBal requires a registered routed weight snapshot. Rebuild the extension and Python package together. The buffer reserves one layer by default. Set its constructor argument `symmetric_weight_layers=N` for N simultaneously live layers. Use the same layer number on all EP ranks.

```python
prepared = prepare_w8a8_weights(
    w1, w2, weight_quant="2d", sym_buffer=buffer, symmetric_layer=layer_id,
)
# Supply prepared_weights=prepared to fp8_fp4_mega_moe with the original w1 and w2.
```

Both layouts and scales occupy `6 * home * H * F * 33 / 32` bytes per slot. Prepare once per parameter version and retain the slot through the last backward on every rank. Rebuild after the optimizer step. Missing, unregistered or mixed-slot snapshots fail before planning. This removes the standalone local SHMEM publication kernel. Quantization, native shared expert preparation, remote replica transfers and gradient reduction still occur.

In backward, owner AIVs sum ready tiles across expert slots and projections and release the remaining tiles after the dX/dP handshake. The FP32 accumulation order within each tile is fixed.

By default the destination reads registered owner weights directly inside the main kernel. `flexbal_owner_push=True` or `--flexbal-owner-push` selects the experimental in-kernel push of E4M3 data and E8M0 scales. On the P1 EP8 skew route this increased forward time, so the flag defaults to off.

For framework replay, set `save_dispatched_x=False` and provide `dispatch_rebuilder_factory(physical_ids, local_slots)`. The factory returns a no-argument callable for that forward. Framework shared backward uses the existing `shared_backward` callback. For native shared forward, shared backward and source-X replay together, pass `num_shared_experts=1, fuse_shared_and_redispatch=True` and both shared weights.

The following command uses the balanced P1 shape, a fused MXFP8 shared forward, framework shared backward and framework replay. Build with `DEEPEP_MEGAMOE_UDMA=OFF` for MTE. Run on eight local NPUs using the installed wheel.

```bash
torchrun --standalone --nproc-per-node=8 experiments/megamoe/tests/w8a8/run_flexbal_training.py \
  --seq 4096 --hidden 7168 --ffn 2560 --topk 8 --expert-per-rank 8 \
  --routing-mode balanced --max-recv-tokens 32768 --shared-expert fused \
  --shared-precision mxfp8 --shared-backward framework --shared-activation fsdpturbo-clipped \
  --no-save-dispatched-x \
  --framework-rebuild --save-gmm1-output mxfp8 --save-shared-gate-up \
  --topk-weight-dtype bf16 --swiglu-limit 10 --microbatches 3 --loops 4 \
  --warmup 5 --seed 20260825 --output p1-redbox
```

For the frozen skew experiment, add `--routes /path/to/routes.npz --route-key skew`, use `--max-recv-tokens 71168` and specify a separate output directory for each configuration. Run fixed owner, then add `--flexbal --flexbal-proportional` for online source-proportional placement. Add `--flexbal-fixed-owner` to measure fixed placement through the same physical-slot executor. The runner also accepts a single logical routing NPY such as the embedded 48-expert replay. With `--compare-fixed-dw`, precision reports include a per-home comparison to unsplit token-axis MX groups. For full fusion replace `--framework-rebuild --shared-backward framework` with `--fuse-shared-and-redispatch`. The default wire format of this branch is MXFP8. Pass `--dispatch-bf16` to compare BF16-wire runs. Grouped timing takes three forwards followed by three backwards in reverse order. The precision reference reconstructs physical groups independently and sums replica gradients in FP32 at the parameter owner.

For the clipped reference, make the FSDPTurbo package and CANN `cann_ops_nn` importable by each torchrun worker. For example, in an image with the source at `/FSDPTurbo`, add it to `PYTHONPATH` after sourcing CANN. The upstream `swiglu` and `fsdpturbo-clipped` selections use distinct activation implementations. Record this option when comparing outputs across runs.

| Shared backward | X redispatch | Options with shared forward fused and dispatched X saving disabled |
| --- | --- | --- |
| Framework | Framework | `--shared-backward framework --framework-rebuild` |
| Native | Framework | `--shared-backward fused --framework-rebuild` |
| Framework | Native | `--shared-backward framework` |
| Native | Native | `--fuse-shared-and-redispatch` |

Use `--skip performance` for an accuracy-only run, `--skip precision` for timing, and `--timer --microbatches 3 --skip performance` with a Timer-enabled wheel for device traces. The combined per-rank traces are `timer/w8a8_all_ranks_forward_trace.json` and `timer/w8a8_all_ranks_backward_trace.json`. The forward trace includes the ranks' device-planner lanes. Each rank has its own local clock origin.
