<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# MegaMoE

MegaMoE 在 Ascend950 上融合专家路由、两次分组矩阵乘、SwiGLU 和结果归并。各条路径共用 `deep_ep_experimental.megamoe` 包和 `SymmBuffer`，由 `mma_type` 选择计算类型。 构建和多机批量测试脚本位于 [scripts/](scripts/)。

| 路径 | `mma_type` | 公开接口 | 共享专家 |
| --- | --- | --- | --- |
| W4A8 推理 | `"fp8xfp4"` | `fp8_fp4_mega_moe` | 每卡 0～8 个 |
| EP64 A4W4 推理 | `"fp4xfp4"` | `fp4_fp4_mega_moe` | 每卡 1 个 FP8 共享专家 |
| W8A8 推理 | `"fp8xfp8"` | `fp8_fp4_mega_moe` | 不支持 |
| BF16 推理与训练 | `"bf16xbf16"` | `bf16_mega_moe` | 不支持 |

## 1. 输入、输出与公开接口

下文用 `B` 表示每卡输入 token 数，`H` 表示隐藏维度，`I` 表示 SwiGLU 输出宽度（BF16 测试中的 `--ffn`），`K` 表示 TopK。`E` 为全局路由专家数，`L = E / EP` 为每卡路由专家数，`S` 为每卡共享专家数。上述接口均原地写入调用方分配的 BF16 输出 `y[B,H]`，返回 `None`。

### 量化推理接口（W4A8、W8A8）

```python
# 公开调用签名；原位写入 y，返回 None。
def fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=None, shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    recipe=(1, 1, 32), activation="swiglu",
    activation_clamp=None, fast_math=True,
    *, x=None, timer=None,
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
| `shared_l1_weights / shared_l2_weights` | 仅 W4A8 支持。两对共享权重须同时传入，可同为打包 FP4 或原生 FP8 E4M3，scale 均为 E8M0。数量与 buffer 的 S 一致，默认不使用 |
| `cumulative_local_expert_recv_stats` | 可选 int32 `[L]`，在原值上累加专家接收 token 数 |
| `timer` | 可选，仅 W4A8 支持。单独诊断时传入新分配的 `buffer.allocate_timer()` |

`recipe`、`activation` 和 `fast_math` 保持默认值。优化入口的 `activation_clamp` 可为 `None` 或有限的正 FP32 数值。所有张量在 buffer 所在 NPU 上。
量化输入 buffer 是普通 NPU 存储。传入已有的 FP8 数据和 scale 时，`AIV_QUANT` 负责打包到通信区，不会再次量化。

在测试或推理前调用 `w1, w2 = transform_weights_for_mega_moe(raw_w1, raw_w2)`，从原始 ND 权重准备输入。这一步不计入算子耗时。两种量化格式的原始布局如下。

| 权重 | W4A8，uint8，每字节打包两个 FP4 值 | W8A8，FP8 E4M3 | E8M0 scale |
| --- | --- | --- | --- |
| GMM1 | `[L,2I,H/2]` | `[L,2I,H]` | `[L,2I,H/64,2]` |
| GMM2 | `[L,H,I/2]` | `[L,H,I]` | `[L,H,I/64,2]` |

原始 GMM1 权重沿输出维先放 Gate，再放 Up。W4A8 优化入口使用按计算块打包的路由权重和 E8M0 scale，将 Gate 与 Up 按 128 列配对，所有支持的 BS 都沿用这套执行布局。与 GitCode 一致，`keep_planar` 默认为 `True`，准备融合 GMM1 布局时也保留一份 planar 布局。传入 `keep_planar=False` 可只保留执行所需的布局。W8A8 的 FP8 权重保持原布局。

默认准备的路由权重可与 FP4 共享专家一起使用。首次调用会为实际 BS 准备并缓存兼容布局。图捕获前，先用同一组权重和批量范围（BS≤256 或 BS>256）执行一次普通前向。若需在模型加载阶段完成转换，可显式使用 `layout="legacy", legacy_batch_size=BS`。显式 `layout="tiled"` 要求使用优化入口。

请完整保留返回的 `w1` 和 `w2`，并将它们作为不可变权重使用。更新权重或更换设备时，从原始 ND 重新转换。W4A8 共享专家将首维 L 换成 S，并传入 `shared=True`，共享 GMM1 使用 planar 布局。
原生 FP8 共享权重使用 `[S,2I,H]` 和 `[S,H,I]`，通过同一接口从 ND 准备为 NZ。FP4 共享权重继续使用打包维度。

<a name="a8w4-paths"></a>

#### W4A8 优化内核的五项独立判断

在 `mte_optimized` 的 W4A8 前向中，以下五项分别判断。它们不要求 EP64、特定模型名称或固定的每卡专家数。支持的输入范围仍由现有执行计划校验。`mte_legacy`、URMA、W8A8、原生 A4W4 和 BF16 内核的选路保持不变。

| 阶段 | 启用条件与行为 | 边界与回退 |
| --- | --- | --- |
| 分发和归并的回传地址 | 为减少元数据访问，`tag32` 把来源 rank 和 `token_id × K + slot` 放入同一个带标记的 32 位整数。rank 占 7 位，位置占低 16 位。MTE 和 UDMA 共用解码逻辑。 | EP ≤ 128 且每卡缓冲区容量 × K ≤ 65536。按容量判断可覆盖各卡输入长度不同的情况。越界时使用原来的三个字段。两种格式都保留 32 字节步长和独立权重槽。 |
| 共享专家第一次矩阵乘（GMM1） | S > 0 且输入已经是连续的 FP8 E4M3 数据和 E8M0 缩放因子，H 能组成完整的 64 元素组时，直接读取输入，省去工作区复制。 | BF16 输入仍需先量化再整理共享输入。S=0 时跳过共享阶段。 |
| 共享专家第二次矩阵乘（GMM2） | 为避免等待没有写入任务的向量核，GMM2 只等待前 `min(矩阵核数, ceil(B/256) × ceil(I/256))` 个负责激活的向量核（AIV1）。 | 每个共享专家都从同一核编号重新分配任务，等待数无需乘 S。激活前仍要等齐所有 GMM1 生产核。 |
| 共享完成信号 | 每次前向内，GMM1 和共享激活的完成标志一旦就绪就保持有效。每组读取 4 条独立信号，重试从首个未确认的组开始。 | 两处分别按各自的等待数判断。少于 4 条及末尾不足 4 条时逐条读取。未确认的信号不能跳过。 |
| 路由任务切片 | 为减少重复读取全局内存（GM），AIV1 发布本次分发计数后，从片上缓冲区（UB）常驻的累计计数取得专家结束行，按输出容量截断，再划分每波任务。 | 没有接收行时跳过路由任务。仅重放计算时没有本次分发表，继续使用 GM 中保存的专家计数。 |

例如，I=2304、32 个矩阵核时，B 为 129、256、257、513、1024 分别需要等待 9、9、18、27、32 个共享激活写入核。这些是任务分配结果，不代表测得的加速比。

#### Flash EP64 专用调度

对于 DeepSeek V4.1 Flash，64 卡专家并行（EP64）在每卡输入长度相同、1 ≤ B ≤ 1024、H=5120、I=2304、K=6、E 为 384 或 448、S=1 且使用 32 个矩阵核和 64 个向量核时，W4A8 优化入口自动按以下方式调度。

- B ≤ 256 时，启动器选择专用内核。各向量核先完成输入准备、重置和轮次更新，经过本卡同步再分别处理一个目标 rank。计数记录携带位置，减少单独搬运索引。缓冲区容量超过每卡 160 个 token（E384）或 186 个 token（E448）时，每个来源与专家组合可内联 1～4 个位置，两半记录的轮次均需匹配。较小容量可内联 1～2 个位置，若该对端总共匹配不超过 8 条且每专家至多两条，可直接写计数。超出内联范围时仍传输完整索引。
- 257 ≤ B ≤ 1024 时，每个负责路由的向量核处理两个对端，路由与共享专家计算并行。接收端逐项核对计数中的轮次编号，省去独立的输入跨卡握手。输出仍需等齐各对端的完成信号。计数表的宽度由容量决定，同一缓冲区切换 B 时保持不变。
- B ≤ 32 时，跨卡 UDMA 写回将后 32 个对端轮转分配，每卡 6 个专家时轮转 1 位，7 个专家时轮转 2 位。数据、完成通知和队列排空使用同一映射。
- 两次分组矩阵乘按计算块轮转分配给各矩阵核，减少尾块集中在少数核上的情况。
- 在支持 UDMA 的板卡上，自动模式为每个对端申请独立通信队列，归并时按目标 rank 批量写回结果，仍使用 MTE 执行计划和缓冲区布局。设置 `DEEPEP_MEGAMOE_BACKEND=mte` 可保留原有写回方式。弹性共享队列模式不启用此项优化。

[EP64 真机回归脚本](tests/w4a8/flash_ep64_smoke.py)覆盖两种专家数、同一缓冲区切换批量以及小容量缓冲区的路由读取。启动命令见脚本开头。

W4A8 一般在 B > 256 时让路由 GMM2 延后一波，即先计算下一波 GMM1，再处理当前波 GMM2。EP64、H=7168 的兼容内核 `mte_legacy` 将此阈值改为 B ≥ 4096，避免中批量下推迟尾部归并。此改动不影响 `mte_optimized` 的阈值。

对 EP64 Pro（H=7168、I=3072、K=6），B ≤ 256 且没有共享专家时，默认权重准备方式会在两份兼容布局均已就绪时优先复用它们。变长、计算重放、量化前乘权、显式限幅或指定 `layout="tiled"` 时保留原选路。兼容内核在 S=1、E=384、32 个矩阵核且 B ≤ 256 时，每批安排 4 个行分组。

W4A8 的 `SymmBuffer` 支持 `variable_token_counts=True`，允许各 rank 的输入 token 数不同。屏蔽位置使用专家编号 `-1` 和权重 `0`。设置 `route_weight_before_quant=True` 时，在中间激活量化前乘路由权重，适用于 TopK 不超过 8 的 W4A8。前向的 `activation_clamp` 参数用于限制激活范围。

W4A8 和 W8A8 支持 `retain_prepared_plan()` 保留计算图的执行计划和工作区。无共享专家的优化 W4A8 路径在普通完整前向后可调用 `enable_compute_replay()`，让同一 BS 的后续调用重放本地专家计算。重放期间输出缓冲区保持原值。调用 `disable_compute_replay()` 或切换 BS 会清除重放状态；再次启用前需执行一次普通完整前向。保留多个 BS 的图计划会保留各自的工作区。底层本地计算计划通过 `prepare_local_compute(data, scales, counts)` 接收分发后的输入和专家计数，构造时要求 `route_weight_before_quant=False`。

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

填入输入和路由后，依次调用 `buffer.validate_inputs(B)`、`buffer.prepare(B)` 和 `fp8_fp4_mega_moe(...)`。直接传 BF16 激活时，预检和算子调用都传 `x=x_bf16`。各 rank 按相同顺序、相同 B 调用；切换 B 时在计时前集体调用 `prepare(B)`。它会核对各 rank 的 B，确保使用同一握手策略。所有 rank 使用结束后同序调用 `buffer.destroy()`、`group.close()`。完整调用及异常处理见 [example.py](python/deep_ep_experimental/megamoe/example.py)。

W4A8 和 W8A8 推理支持 EP=2～128，E 须能被 EP 整除，每卡最多 128 个路由专家。B=1～65536，H=1024～8192 且为 64 的倍数，I=256～4096 且为 128 的倍数，1≤K≤min(32,E)。默认各 rank 使用相同的 B，W4A8 可选用变长 token。同一缓冲区内的前向与图重放应串行提交。

默认 W4A8 与 W8A8 在 GMM2 后乘路由权重，开启 `route_weight_before_quant` 的 W4A8 及原生 A4W4 在中间量化前乘权。舍入位置不同，验证时要选用匹配的 CPU 参考。兼容入口 `mega_moe(x, ids, weights, w1, w2, buffer, ...)` 返回 `(y, per_call_counts)`。

#### 共享专家策略

下表描述常规 W4A8 路径。满足上文 Flash EP64 条件时，输入准备、路由分工和跨卡握手以上文为准。原生 A4W4 使用[独立内核和通信窗口](#flash-ep64)。

W4A8 路由专家沿用 Prefill 的 Wave 调度。当 S>0 时，共享专家按本次实际 B 选择小 BS 或 Prefill 策略，容量 `num_max_tokens_per_rank` 不参与判断。

| 项目 | B<=256 | B>256 |
| --- | --- | --- |
| 输入 | 双 AIV Quant → AIV 同步 → Route → reset → 共享输入准备 | 双 AIV Quant → reset → 共享输入准备 |
| 本卡全核屏障后 | AIC/AIV0 共享 GMM1，AIV1 count/prefix/Dispatch | AIC/AIV0 共享 GMM1，AIV1 Route/子组及跨卡同步/count/Dispatch |
| 共享 GMM1 | 完整 gate/up 输出 N192 独立任务 | N256 gate/up 配对任务 |
| 共享 GMM2 | N224 | N256 |

常规 W4A8 共享专家使用 CATLASS 后端。优化入口的路由专家以逻辑 N128、物理 N256 的计算块配对处理 gate 和 up。
优化入口为归并保留两个搬运槽，分发根据可用片上空间使用至多六个搬运槽。
小 BS 使用逐槽 epoch/count 就绪协议，每个物理 AIV 本地推进一次 epoch，
输出握手再推进一次；大 BS 使用输入/输出跨卡握手。共享 GMM1 后无需全核屏障。
共享 SwiGLU 在 AIV1 上优先于 Combine，共享 GMM2 按本核路由完成及共享激活就绪推进。
S=0 的 W4A8 小 BS 也使用上述量化完成/count 就绪协议；W8A8 使用输入/输出跨卡握手。

W4A8 路由专家（S=0）的接收容量超过 8 个 Wave 时，Dispatch、量化激活及 GMM 输出使用 8 个循环槽。每个槽在该 Wave 的所有 Combine 发送完成后归还。专家计数、路由映射和通信窗口按原容量分配。量化路径的 tiling ABI 为 224 字节。

除上述 Flash EP64 专用分发外，W4A8 在 B≤256 时使用较小 wave、rail 路由中转和打包 count。
rail 按每8个 rank 一组，EP≤8 或完整8卡分组启用，其余 EP 回退直发路由。
B>256 保留 Prefill 输入协议，所有路径保留输出跨卡同步。

常规量化与 BF16 前向按各自矩阵乘的计算块数确定分组。CATLASS GMM 的布局和同步机制见 [GMM 说明](csrc/kernels/mega_moe/catlass_gmm/README.md)。

<a name="bf16前向与训练"></a>

### BF16 接口

推理和训练调用同一个 `bf16_mega_moe`。`SymmBuffer.need_grad` 决定路由权重的乘法位置和反向语义。BF16 只计算路由专家，`num_shared_experts` 取 0，两个共享权重参数均留空。

```python
# 公开调用签名；原位写入 y，返回 None。
def bf16_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=None, shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    activation="swiglu", activation_clamp=None, fast_math=True,
) -> None: ...
```

| 参数 | 类型、形状与用途 |
| --- | --- |
| `sym_buffer.x` / `y` | 连续 BF16 `[B,H]`。`y` 使用独立存储，调用前 `requires_grad=False`。传给 `y.backward(grad_y)` 的 `grad_y` 也为 BF16 `[B,H]` |
| `sym_buffer.topk_idx` | 连续 int32 `[B,K]`，存放全局专家 ID |
| `sym_buffer.topk_weights` | 连续 BF16 或 FP32 `[B,K]`。每个 TopK slot 对应一个权重 `p`，返回的 `dP` 与 `p` 同类型 |
| `l1_weights` / `l2_weights` | 连续 BF16 张量，成对使用 `[L,2I,H]` / `[L,H,I]` 或 `[L,H,2I]` / `[L,I,H]` |
| `cumulative_local_expert_recv_stats` | 可选的 int32 `[L]`，在原值上累加各本地专家接收的行数 |
| `activation_clamp` | `None` 或 0 表示不截断；正值对 Gate 作上界截断、对 Up 作双侧截断。激活使用 `"swiglu"`，`fast_math=True` |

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

`gmm1_save_type` 决定 Gate/Up 的来源，默认保存 BF16，也可选 `mxfp8` 量化保存或 `none` 在反向重算，见[反向调度](#bf16-反向调度)。dP 在 FP32 中计算并归约，送入 GMM 的 Hp 和 dZ 使用 BF16。SHMEM 窗口由运行时持有，Host Plan 借用该窗口，按输入形状、类型和保存配置复用 tiling 及前向临时 workspace；权重布局在每次调用时确定。Host 和设备使用同一套缓冲区偏移公式。

每张源卡在 SHMEM 中按 token 存一份前向 X，反向在同一区域存一份 dY。专家卡按路由索引取行。
路由索引、前乘所需的 p 和 Combine 回传槽按每卡源 token 数乘以 TopK 分配。 每次反向读取对应前向保存的索引，因此多个 microbatch 可以连续前向后逆序反向。

训练时 `SymmBuffer(..., save_dispatched_x=True)` 默认将专家端 X 和 TopK weight 保存在本次前向的 autograd context 中。行序依次为本地专家、源 EP rank、源内 token/TopK slot。BF16、MXFP8 的 Gate/Up 也按此顺序保存，MXFP8 的 scale 和 clipping 掩码与对应行对齐。

框架自行重建时设置 `save_dispatched_x=False`，并在每次前向前设置 `sym_buffer.dispatch_rebuilder` 为该 microbatch 的无参函数。反向调用该函数取得连续的设备端 UInt8 缓冲。缓冲依次存放 `[max_recv_tokens, H]` BF16 X 和 `[max_recv_tokens]` 原 dtype 的 p，两段分别按 512 字节对齐。异步重建时，回调须让调用流等待生产端事件。每个前向独立记录回调，支持多前向后逆序反向。直接调用原生 Plan 的框架可以在 `plan.forward(..., capture_timer=False, save_dispatched_x=False)` 后将重建张量传入 `backward`。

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

W4A8、A4W4、W8A8 和 BF16 使用同一个 wheel，包含一个 MegaMoE Host 扩展和设备库 `libmegamoe_kernel.so`。常规路径沿用根仓的 SHMEM 运行库，A4W4 依赖 HCCL 拓扑及通信库。先准备 Linux、Ascend950、CANN 9.2.0、Python ≥3.11 及匹配的 Torch/torch_npu 环境，再在该环境中运行：

```bash
git clone https://github.com/Ascend/DeepEP.git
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

各节点使用同一 wheel，并加载相同的 CANN 和 SHMEM 环境。W4A8、A4W4 的批量脚本从控制机启动；BF16 的推理和训练使用同一测试脚本，在每个节点运行 `torchrun`。W8A8 可通过量化接口调用，当前批量脚本固定生成 FP4 权重，没有权重 dtype 开关。`--input bf16` 只切换 W4A8 的激活输入。

### 量化批量测试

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
| `--mode perf\|accuracy\|mixed` | 默认 perf 测性能。accuracy 检查全量输出和专家计数。mixed 在同一进程组内检查 EP64 三种精度按层切换，需 `--no-timer` |
| `--input fp8\|bf16` | 默认 fp8。A4W4 使用 fp8 表示预量化输入，启动器同时准备路由 FP4 和共享 FP8 |
| `--numerics legacy\|deepgemm-a4w4` | 选择默认 W4A8 数值约定或原生 A4W4，后者须配合 `--input fp8 --no-timer` |
| `--verify-flash` | 检查实际 Flash EP64 后端及调度，测性能时额外核对内核名 |
| `--config NAME或路径` | 默认 `deepseek_v4_pro`；可传模型 JSON 路径 |
| `--bs-values 96,4096` | 覆盖 JSON 中 BS 列表；每个 BS 单独启动 |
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

# W4A8 使用 BF16 激活输入，测性能并解析流水。
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --input bf16 --bs-values 96

# EP128：将 HOSTS_FILE 改为包含16个节点的配置。
python experiments/megamoe/scripts/batch_launch.py --hosts-file "$HOSTS_FILE" --ep-size 128
```

#### 模型和共享专家配置

默认模型：H=7168、I=3072（gate+up 总宽6144）、全局384路由专家、TopK=6、S=0。
EP32/64/128 分别每卡12/6/3个路由专家；共享专家不计入384，`num_shared_experts` 表示**每卡**数量。

下列两个 Pro 配置中，只有 `num_shared_experts` 不同，其余模型、BS、seed 和轮次一致：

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

其他量化配置及限制如下。每次用 `--config` 选择一份配置。EP64 的原有回归可选两份 Pro 配置的 B=96、4096，以及 `deepseek_v4_1` 的 B=8192、12288。

| 配置 | H / I / K | E / S | 每卡输入与适用条件 |
| --- | --- | --- | --- |
| `deepseek_v4_1` | 5120 / 2304 / 6 | 384 / 1 | EP64 用 `--bs-values 8192,12288`。配置中的 16384 档仅输入、缩放因子和 BF16 回传就超过 1 GiB 的 MTE 会话上限 |
| `model_1` | 4096 / 1536 / 8 | 352 / 1 | B=4096。在多机入口支持的规模中，仅 EP32 能均分专家 |
| `smoke` | 1024 / 256 / 2 | 8 / 0 | B=1、17、96。使用小规模单机入口，[自动检查](../../docs/ci.md)另行指定 B=32 |

<a name="a8w4-path-checks"></a>

### 非 Flash 的 W4A8 执行路径回归

在仓库根目录执行。主机测试需要 C++17 编译器和 Python 测试依赖。第一条命令编译实际使用的路由编码、共享任务分配、轮询和切片函数，并用模拟记录验证检查程序能拒绝缺失或互相矛盾的分支。

```bash
python -m pytest -q tests/runtime/test_megamoe_flash.py \
  experiments/megamoe/tests/w4a8/test_general_paths.py \
  experiments/megamoe/tests/w4a8/test_timer.py
```

[设备回归脚本](tests/w4a8/general_paths_smoke.py)使用单机 Ascend950，每卡 32 个矩阵核和 64 个向量核。安装本次构建的 wheel，保留默认的 `DEEPEP_MEGAMOE_TIMER=ON`。测试固定使用 MTE，避免自动选择其他通信后端。下面以 2 卡为例，也可将进程数改成 8。

```bash
DEEPEP_MEGAMOE_BACKEND=mte OPENBLAS_NUM_THREADS=1 \
  torchrun --standalone --nproc-per-node=2 experiments/megamoe/tests/w4a8/general_paths_smoke.py
```

六个用例均使用 H=1024。除最后一项外，K=2，容量等于 B。

| B | I | S | 输入 | 核查重点 |
| --- | --- | --- | --- | --- |
| 129 | 768 | 1 | FP8 | 直接读取输入，GMM2 逐条等 3 个写入核 |
| 256 | 1024 | 1 | BF16 | 复制量化后的共享输入，恰好 4 条完成信号 |
| 257 | 768 | 2 | FP8 | 两个共享专家共用 6 个写入核，分组后有 2 条尾部信号 |
| 769 | 2048 | 1 | FP8 | 32 个核全部有任务，仍分组轮询 |
| 17 | 256 | 1 | FP8 | 全部路由集中到一张卡，未接收路由的卡仍执行共享计算 |
| 17 | 256 | 0 | FP8 | K=8、容量 8193，回退到三字段地址。随后重放计算，验证读取 GM 计数且不改写输出 |

每个用例先普通执行，再单独开启设备打点。两次都按全部 token 与 CPU 量化参考结果比较，并检查各本地专家的累计接收数。脚本要求实际后端为 `mte_optimized` 且未选择 Flash EP64。打点调用在每个核的 Wave ID 对齐区末尾写一个分支记录，低 16 位标记实际执行的分支，高 16 位记录矩阵核等待的共享激活写入核数。脚本逐核检查分支和回退，允许没有搬运任务的核跳过路由写入。计时缓冲区总长度不变。关闭打点编译时不记录分支。该脚本不计入 Flash 24 个用例，也不用于测量性能。

<a name="flash-ep64"></a>

### DeepSeek V4.1 Flash EP64 标准回归

[统一入口](scripts/run_flash_ep64.py)复用上面的部署流程。每台机器需要 8 张 Ascend950，共 8 台，每台的 8 个 rank 连续。两份模型配置分别对应[每卡 6 个路由专家](python/deep_ep_experimental/megamoe/configs/deepseek_v4_1_flash_ep64_e6.json)和[每卡 7 个路由专家](python/deep_ep_experimental/megamoe/configs/deepseek_v4_1_flash_ep64_e7.json)。均使用 H=5120、I=2304、TopK=6、1 个 FP8 共享专家、均衡路由和每卡 B=32、64、128、256、512、1024。A8W4 和 A4W4 各 12 个用例，精度和性能复用相同的 24 个规格。

```bash
# 在仓库根目录离线检查 24 个规格，无需机器配置或已安装的 wheel。
python experiments/megamoe/scripts/run_flash_ep64.py --plan

# 在已配置上述环境变量的 Linux 控制机运行。先测全部精度，再测性能。
python experiments/megamoe/scripts/run_flash_ep64.py --hosts-file "$HOSTS_FILE"

# 单独验证原生 FP4，或仅测默认 A8W4 性能。
python experiments/megamoe/scripts/run_flash_ep64.py --hosts-file "$HOSTS_FILE" --precision a4w4 --mode accuracy
python experiments/megamoe/scripts/run_flash_ep64.py --hosts-file "$HOSTS_FILE" --precision a8w4 --mode perf
```

- A8W4 即 W4A8，路由激活为 FP8、权重为 FP4。使用本仓默认的第二次矩阵乘后加权，检查 `mte_optimized` 后端及实际 Flash 分块参数，覆盖 `tag32`。
- A4W4 的两次路由矩阵乘都使用原生 FP4。共享专家独立使用 FP8 激活和权重。为避免二次量化误差，测试从同一份 BF16 输入直接生成两组数据和各自的 E8M0 缩放因子。SwiGLU 的 gate 上限为 10，up 范围为 [-10,10]，路由权重在中间激活量化前相乘。测试检查 `ll_a4w4` 后端。两条路径各自对照对应的 CPU 参考结果。
- 精度模式按 rank 验证所有输出行、各专家接收计数及两次累加结果。A4W4 在混合误差检查之外，对整卡和每个 token 增加 2% 的相对均方根误差上限，每行的绝对误差下限为 `2^-14`，用于避免接近零的参考值放大相对误差。
- 性能模式关闭内部打点，每个规格预热 10 轮，再用 profiler 记录完整融合内核的 30 轮时延，排除外部量化和权重准备。检查实际采集的内核名。每轮先取 64 卡中的最大值，排序后以 `(N-1) × p` 线性插值计算 P50、P95、P99，单位为微秒。保留原有后半段统计字段。
- 所选规格全部完成，且软件版本、安装包、实际后端和报告完整性检查均通过后，写入 `benchmark-runs/flash_ep64_<编号>.json`。单独运行 `--mode perf` 不代表精度通过。运行产物仅保留在本地。

默认 24 个规格逐项运行固定精度的完整前向。[层间切换](#mixed-ll)可单独验证同一进程组内的资源复用和输出一致性。两种测试都直接检查归并后的 BF16 输出，不追加 RMSNorm。

#### 原生 A4W4 接口

构建需要 CANN 的 HCCL 拓扑接口、`hccl` 和 `hccl_fwk` 库。内核通过 HCCL 注册通信窗口，并用两组 CTP 通信通道在主机间回传专家结果，需要匹配的 6 端口和 2 端口网络平面。缺少编译依赖时，安装包可继续提供原有计算路径，A4W4 测试会在运行前报告缺失的能力。

直接调用时，先设置当前 NPU 并初始化 64 卡 HCCL 进程组。用 `SymmBuffer` 指定 `mma_type="fp4xfp4"`、`route_weight_before_quant=True`、`num_shared_experts=1` 和上述模型参数。每卡容量为 1～1024，实际批量在所有 rank 上相同。使用 `transform_weights_for_mega_moe(..., layout="a4w4_nd")` 分别准备路由权重和共享权重，后者还需传 `shared=True`。在已注册的输入视图中原位填入数据，保持视图对象和地址不变。

| 缓冲区 | 数据格式 | 每卡有效形状 |
| --- | --- | --- |
| `x_fp4`、`x_fp4_sf` | uint8 打包 E2M1、E8M0 | `[B,2560]`、`[B,160]` |
| `x`、`x_sf` | FP8 E4M3、E8M0 | `[B,5120]`、`[B,160]` |
| `topk_idx`、`topk_weights` | int32、FP32 | 均为 `[B,6]` |

调用 `buffer.validate_inputs(B)`、`buffer.prepare(B)` 后，在各 rank 按相同顺序执行 `fp4_fp4_mega_moe(y, *routed, buffer, *shared, activation_clamp=10.0)`，结果写入 BF16 张量 `y[B,5120]`。此入口支持即时执行，结束时所有 rank 在销毁 HCCL 进程组前调用 `buffer.destroy()` 并释放输入视图。已注册的通信窗口由进程保留以便后续复用。

<a name="mixed-ll"></a>

#### Flash EP64 混合精度层间切换

当模型相邻层采用不同精度时，用 `SymmBuffer.mixed_ll()` 一次建立三个常驻视图。`ll` 指低时延推理。每层选择一个视图，复用已准备的通信资源和执行计划。一次前向内所有路由专家使用同一种精度。模型规格和集群要求与上述 EP64 A4W4 一致，E384 和 E448 分开创建。

| 视图 | 每卡共享专家 | 输入与权重 | 前向入口 |
| --- | --- | --- | --- |
| `owner.a8w4` | 1 个 FP8 | FP8 输入，FP4 路由权重，保留 Wave 调度与 tag32 | `fp8_fp4_mega_moe` |
| `owner.a4w4` | 1 个 FP8 | 路由 FP4、共享 FP8 双路输入，权重用 `layout="a4w4_nd"` 准备 | `fp4_fp4_mega_moe` |
| `owner.a8w8` | 无 | FP8 输入和路由权重，无共享权重 | `fp8_fp4_mega_moe` |

A8W4 和 A8W8 共用一次 SHMEM 初始化，分别使用独立的对称内存分区。A4W4 保留独立的 HCCL 注册窗口和跨机通道。三个视图共用一条工作流和提交锁，各自保留输入、路由状态和执行计划。`owner.symmetric_buffer_bytes` 包含两块 SHMEM 分区和 HCCL 窗口，不含权重或本地临时工作区。

先设置本机 NPU、`DEEPEP_SHMEM_ENDPOINT` 并初始化 HCCL 进程组。下例的 `layers` 由模型提供。`layer.stage_inputs` 将本层输入、缩放因子、专家编号和权重原位填入视图，`layer.routed` 与 `layer.shared` 持有该层提前转换好的权重，A8W8 使用空元组作为 `layer.shared`。

```python
from deep_ep_experimental.megamoe import SymmBuffer, fp4_fp4_mega_moe, fp8_fp4_mega_moe

owner = SymmBuffer.mixed_ll(
    group, num_experts=384, num_max_tokens_per_rank=1024,
    num_topk=6, hidden=5120, intermediate_hidden=2304, ranks_per_node=8,
)
try:
    for bs in (32, 64, 128, 256, 512, 1024):
        owner.prepare(bs)
    for layer in layers:
        view = getattr(owner, layer.mode)  # "a8w4", "a4w4" or "a8w8"
        layer.stage_inputs(view)
        view.validate_inputs(layer.y.shape[0])  # 调试时集体验证，计时前移出热路径
        forward = fp4_fp4_mega_moe if layer.mode == "a4w4" else fp8_fp4_mega_moe
        forward(layer.y, *layer.routed, view, *layer.shared)
finally:
    owner.destroy()
```

A8W4 默认沿用独立前向的 GMM2 后乘权。如需改为中间量化前乘权，在创建时指定 `a8w4_route_weight_before_quant=True`，并使用对应的参考结果。A4W4 固定量化前乘权，A8W8 固定量化后在归并时乘权。各 rank 必须按相同顺序准备和提交相同精度、相同批量的调用。仅支持串行即时执行。请勿替换已注册视图、并发覆盖输入或单独销毁某个视图。在关闭 HCCL 组前由所有 rank 统一调用 `owner.destroy()`。

```bash
# 离线查看层间切换计划
python experiments/megamoe/scripts/run_flash_ep64.py --mode mixed --plan

# 在 Linux 控制机运行 E384、E448 的八机回归
python experiments/megamoe/scripts/run_flash_ep64.py --mode mixed --hosts-file "$HOSTS_FILE"
```

[设备检查](python/deep_ep_experimental/megamoe/mixed_check.py)先用各精度独立运行六档批量，保存 18 份对照结果。随后在同一进程组中连续提交 A8W4 → A4W4 → A8W8 → A4W4 → A8W4 → A8W8 → A8W4，每组七层之间不插入主机读回。每种专家配置运行 252 次交替前向，六种有向切换各覆盖 36 次。验证 BF16 输出逐位一致、专家接收数量及执行路径，并检查窗口及计划在切换期间保持不变。结果写入 `benchmark-runs/flash_ep64_mixed_<编号>.json`。此检查关注切换一致性，独立的 CPU 参考精度测试仍用 `--mode accuracy`。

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

组件 [tests/](tests/) 下的公共回归覆盖 Python 接口、运行时生命周期、wheel 和跨 rank 计时统计。专项用例分别位于 [tests/w4a8/](tests/w4a8/)、[tests/w4a4/](tests/w4a4/) 和 [tests/bf16/](tests/bf16/)。以下 pytest 命令运行 CPU 回归，不启动 NPU kernel。请使用 Linux、Python 3.11 和匹配的 PyTorch 环境，保留根目录开发依赖指定的 NumPy 版本。在仓库根目录运行：

```bash
python -m pip install -r experiments/megamoe/tests/requirements.txt
python -m pytest experiments/megamoe/tests -q
```

| 设备验证路径 | 精度对照 | 性能和打点 |
| --- | --- | --- |
| W4A8 推理 | 同输入的 CPU Golden，对比全量输出和专家计数，包含配置的共享专家 | profiler 统计前向 kernel 耗时；Timer 单独采集 |
| EP64 A4W4 推理 | 分别量化 FP4 和 FP8 输入，核对路由、共享专家及合并输出 | 完整前向内核，关闭内部 Timer |
| W8A8 推理 | 量化批量脚本只覆盖路由 FP4 权重，W8A8 需使用 FP8 权重单独验证 | 当前量化 Timer 仅支持 W4A8 |
| BF16 推理 | CPU FP64 真值和设备小算子，对比后乘权的 Y 和专家计数 | 连续下发前向，统计稳态耗时 |
| BF16 训练 | CPU FP64 真值和设备小算子，检查 Y、专家计数、dX、dP、dW1、dW2 | 分别测前向、反向和完整前反向，可单独采集训练 Timer |

Ascend950 设备验证按配置分别记录：

- 构建安装检查基础包与 MegaMoE wheel，以及 MegaMoE 启用时 Timer 开、关两种构建。
- 精度覆盖各路径支持的输入类型、路由分布、接收容量边界和多次调用；共享专家用例涵盖 W4A8 和 EP64 A4W4。
- 生命周期检查同一 buffer 切换 B、多流使用、初始化与销毁，以及多机长时间运行。
- 各 EP 规模分别核验。性能对照固定输入、软件版本和计时范围，分别记录各测试入口的性能指标。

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

[用例清单](tests/bf16/cases.json)有 39 个独立用例。`model` 与 `priority` 都选择 Flash、Pro、GLM 各 4 个缩减专家数的模型规格。另有 18 个类型和保存模式用例、6 个 Gather 边界用例、3 个 Kimi K3 SiTU-GLU 激活专项。可从根目录运行 `python experiments/megamoe/tests/bf16/test_mega_moe.py --suite all --list-cases` 核对清单。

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
