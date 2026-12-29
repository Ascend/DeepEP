# LatentMegaMoE Python API

<a id="quantized"></a>

## fp8_fp4_latent_mega_moe

执行量化路由专家的前向推理。函数默认从 `sym_buffer` 读取 TopK 路由，也可启用[融合路由](#fused-router)，将结果写入调用方提供的 `y`，返回 `None`。

| 路由精度 | 状态 | `sym_buffer.mma_type` | GMM1 激活 / 权重 | GMM2 激活 / 权重 |
|---|---|---|---|---|
| A8W4 | 支持 | `"fp8xfp4"` | MXFP8 / MXFP4 | MXFP8 / MXFP4 |
| A4W4 | 支持 | `"fp4xfp4"` | MXFP4 / MXFP4 | MXFP4 / MXFP4 |

**A4W4**　将 `sym_buffer.mma_type` 设为 `"fp4xfp4"`。GMM1 直接使用降维后量化的 MXFP4 输入，GMM2 使用 SwiGLU 后重新量化的 MXFP4 输入。两层均使用打包 FP4 权重和各自的 E8M0 scale。

本接口仅支持推理。上表精度名称只描述路由专家。原始输入和最终输出为 BF16。降维和升维固定采用 A8W8，均须传入 [MXFP8 权重对](#projections)。[共享专家](#shared) 根据两层权重的 dtype 和 scale 独立选择精度。调用方传入完整模型宽度的 `x`，算子在降维前和升维前分别量化激活。

[调用方式](#call) · [必选参数](#required) · [可选参数](#optional) · [返回值](#returns) · [权重布局](#weights) · [共享专家融合](#shared-fusion) · [路由约束](#routes) · [双卡示例](#examples)

<a id="call"></a>

## 调用方式

调用时先写 7 个必选参数，再按需提供可选参数。以下全部使用关键字传参，其中 `x`、`routed_expert_down_proj` 和 `routed_expert_up_proj` 仅限关键字传入。可选参数展示默认值。

```python
from deep_ep_experimental.latent_megamoe import fp8_fp4_latent_mega_moe

fp8_fp4_latent_mega_moe(
    # 必选参数
    y=y,
    x=x,
    l1_weights=l1_weights,
    l2_weights=l2_weights,
    routed_expert_down_proj=down_proj,
    routed_expert_up_proj=up_proj,
    sym_buffer=sym_buffer,
    # 可选参数
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    recipe=(1, 1, 32),
    activation=None,
    activation_clamp=None,
    fast_math=True,
    routed_expert_norm=None,
    rms_norm_eps=None,
    timer=None,
    router_weight=None,
    router_bias=None,
)
```

上例使用无共享专家的配置。若配置了共享专家，必须同时传入两层共享权重。省略 `routed_expert_norm` 会跳过 RMSNorm。

<a id="arguments"></a>

## 参数（Args）

`B` 为当前 rank 的 token 数，`H` 为原始模型宽度，`D` 为降维后的路由宽度。每个 rank 有 `L` 个路由专家，路由专家的中间宽度为 `I`。共享专家数量为 `S`，中间宽度为 `J`，可与 `I` 不同。

所有张量须与 `sym_buffer` 位于同一 NPU。普通输入和输出使用连续张量，量化路由权重和量化共享权重保留准备后的布局。该接口只用于推理，张量不应启用梯度。

<a id="required"></a>

### 必选参数

| 参数 | Python 类型 | 数据类型及形状 | 说明 |
|---|---|---|---|
| `y` | `torch.Tensor` | BF16 `[B, H]` | **输出**。由调用方分配，函数覆盖写入。可用 `torch.empty_like(x)` 创建。不得与输入、权重、路由、统计或计时张量共用存储。 |
| `x` | `torch.Tensor` | BF16 `[B, H]` | **仅限关键字**。原始输入。路由分支先降维，共享专家直接读取原始 H 维输入。 |
| `l1_weights` | `tuple` 或 `WeightHandle` | FP4，逻辑形状 `[L, 2I, D]` | 路由专家第一层权重及 scale。前 I 行为 Gate，后 I 行为 Up。传入准备好的第一层对象，见[权重布局](#weights)。 |
| `l2_weights` | `tuple` 或 `WeightHandle` | FP4，逻辑形状 `[L, D, I]` | 路由专家第二层权重及 scale，将激活结果从 I 维投影回 D 维。与第一层使用相同的量化精度和专家顺序。 |
| `routed_expert_down_proj` | `tuple[torch.Tensor, torch.Tensor]` | E4M3 `[D, H]`，E8M0 `[D, H/64, 2]` | **仅限关键字**。降维的权重与 scale，所有路由专家共用。 |
| `routed_expert_up_proj` | `tuple[torch.Tensor, torch.Tensor]` | E4M3 `[H, D]`，E8M0 `[H, D/64, 2]` | **仅限关键字**。升维的权重与 scale，输入为归并并按需归一化的结果。 |
| `sym_buffer` | `LatentSymmBuffer` | 通信与计算资源 | 指定路由精度、容量和专家配置。默认由调用方填好 `topk_idx[:B]` 和 `topk_weights[:B]`，启用融合路由后由内核覆盖这两段。 |

<a id="optional"></a>

### 可选参数

| 参数 | Python 类型 | 默认值 | 说明 |
|---|---|---|---|
| `shared_l1_weights` | `(weight, scale)` 或 `WeightHandle` | `None` | 共享专家第一层权重，逻辑形状 `[S, 2J, H]`，Gate 在前、Up 在后。参见[共享权重布局](#shared)。 |
| `shared_l2_weights` | `(weight, scale)` 或 `WeightHandle` | `None` | 共享专家第二层权重，逻辑形状 `[S, H, J]`。S 大于 0 时两层须成对提供，S 为 0 时均须为 `None`。 |
| `cumulative_local_expert_recv_stats` | `torch.Tensor` | `None` | **输入输出**。连续 INT32 `[L]`，按本地专家累加来自所有 rank 的有效路由数。只统计本次调用时先清零。使用独立存储。 |
| `recipe` | `tuple[int, int, int]` | `(1, 1, 32)` | 量化分组配置。当前仅接受默认值，每 32 个输入通道共享一个 scale。 |
| `activation` | `str` | `None` | 省略时使用 Buffer 的激活配置。量化推理仅支持 `"swiglu"`。 |
| `activation_clamp` | `float` | `None` | SwiGLU 截断阈值。默认不截断。传入可用 FP32 表示的有限正数 a 时，先计算 `g = min(g, a)` 和 `u = clip(u, -a, a)`，再计算 `silu(g) * u`。A4W4 的 MTE 路径支持此参数。A8W4 在 MTE 上需要优化内核。 |
| `fast_math` | `bool` | `True` | 沿用 MegaMoE 的快速数学运算选项。省略或传 `True` 时使用内核默认算法。当前 Python 层只校验该值，不向内核传递开关。传 `False` 会抛出 `ValueError`，无法切换到高精度模式。路由量化精度由 `sym_buffer.mma_type` 决定。 |
| `router_weight` | `torch.Tensor` | `None` | **仅限关键字**。BF16 `[576, 4352]`。同时提供 `router_bias` 启用融合路由。 |
| `router_bias` | `torch.Tensor` | `None` | **仅限关键字**。FP32 `[576]`，仅用于选择专家。无偏置时传全零张量。 |
| `routed_expert_norm` | `torch.Tensor` | `None` | **仅限关键字**。RMSNorm 逐通道权重 γ，连续 BF16 `[D]`。传入后在 TopK 归并与升维之间执行归一化。不能用标量代替。 |
| `rms_norm_eps` | `float` | `None` | **仅限关键字**。RMSNorm 稳定项 ε，标量。传 `None` 时实际取 `1e-5`。显式值必须有限且大于 0。仅传 ε 不会启用归一化。 |
| `timer` | `torch.Tensor` | `None` | **仅限关键字**。仅用于开启计时构建后的 A8W4 路由诊断，使用 Buffer 分配的专用计时张量。A4W4 必须为 `None`。 |

表中类型表示非空值的类型。默认值为 `None` 的参数也可以显式传入 `None`，但共享权重仍须满足 S 的配对条件。

<a id="returns"></a>

## 返回值（Returns）

`None`。直接读取 `y` 获取 BF16 结果。若传入累计计数张量，从该张量读取更新后的计数。不要将调用结果赋回 `y`。

<a id="semantics"></a>

<a id="projections"></a>

## 升降维投影

两个参数均为 `(weight, scale)`。令 `[N, K_in]` 为投影矩阵形状。权重为 `torch.float8_e4m3fn`，scale 为 `torch.float8_e8m0fnu`。沿输入通道每 32 个元素共用一个 scale，`scale[n, g // 2, g % 2]` 对应第 n 行第 g 组。两者均须位于 x 所在设备，使用连续 ND 布局且关闭梯度。H 和 D 均须是 64 的倍数。

直接传入权重对，无需调用专家权重转换函数。旧版 BF16 单张量会触发 `ValueError`。下面的 `projection_pair` 示例展示如何在推理前准备权重。串联路径也执行 MXFP8 量化和 A8W8 矩阵乘法。

<a id="fused-router"></a>

## Kimi 3.2 融合路由

在上面的调用中加入 `router_weight=gate, router_bias=bias`。两个张量均为连续、冻结的 ND 张量。使用 MTE A4W4 推理、融合投影、固定各卡行数、H=4352、D=2048、E=576、K=16。每次调用支持 1 至 8192 行，超出时所有 rank 按相同顺序分片。更新扩展时一起重编主机库和设备库。

对每一行，内核以 FP32 累加 `x @ gate.T`，计算 `s = sigmoid(logits)`。按 `s + bias` 降序选择 16 个专家，分数相同时优先较小编号。取未加偏置的 `s`，除以所选 16 项的和（下限 1e-20）。不启用额外的路由缩放。每次调用覆盖当前行的 INT32 编号和 FP32 权重，需要保留时请在复用 Buffer 前复制。路由存储不可与输入、输出或彼此重叠。显式传入路由的 `latent_mega_moe` 不接受融合路由参数。

## 计算顺序

1. 默认直接使用 Buffer 中的专家编号和权重，不重新归一化。启用融合路由时，内核在原始 H 维输入上计算 Top16，写入 Buffer 后再进行路由分发。
2. 路由分支把 `x` 动态量化为 MXFP8，与降维权重做 A8W8 矩阵乘法，得到 BF16 的 D 维结果，再按路由精度量化并分发到对应专家。每个专家依次执行第一层矩阵乘法、SwiGLU 和第二层矩阵乘法。A4W4 将降维输出和 SwiGLU 输出分别量化为 MXFP4，作为 GMM1 和 GMM2 的输入。
3. 默认在 GMM2 后对专家输出加权。启用 A8W4 的 `route_weight_before_quant=True` 时，先将权重乘到 SwiGLU 输出，再做第二次量化，归并时不重复加权。源 rank 归并结果，得到 BF16 张量 `z[B, D]`。若传入 γ，按行以 FP32 计算 `z * rsqrt(mean(z²) + ε) * γ`，再转为 BF16。
4. 将归并或归一化后的 BF16 结果动态量化为 MXFP8，与升维权重做 A8W8 矩阵乘法，得到 H 维 BF16 输出。共享专家直接处理原始 `x`，其结果只在升维后相加。最终结果写入 `y`，不额外添加残差。

<a id="weights"></a>

## 权重布局

下表给出**转换前**的 ND 张量形状。每层由 `(weight, scale)` 组成。调用时使用准备后的量化权重对象，不要拆掉布局标记。A8W4 使用句柄时，两层须来自同一组配对权重。

**A4W4 权重**　两层均为连续的 ND `(weight, scale)` 二元组，第一层保持 Gate 在前、Up 在后。准备权重时指定 `layout="mxfp4"`。若已持有满足下表要求的连续 UINT8 权重和 E8M0 scale，也可以直接传入两组张量。A4W4 路由权重不接受 A8W4 的 NZ 或分块权重、权重句柄及逐专家 TensorList。

| 精度 | 第一层 weight | 第二层 weight | 第一层 scale | 第二层 scale |
|---|---|---|---|---|
| A8W4、A4W4 | UINT8 `[L, 2I, D/2]` | UINT8 `[L, D, I/2]` | E8M0 `[L, 2I, D/64, 2]` | E8M0 `[L, D, I/64, 2]` |

A4W4 与 A8W4 的两层权重采用相同的打包方式。每个字节打包两个 FP4 E2M1 值，偶数通道在低四位，奇数通道在高四位。各精度的 scale 均使用 `torch.float8_e8m0fnu`。每个 rank 只持有本地路由专家的权重，升降维矩阵、γ 和共享权重在各 rank 完整复制。

<a id="shared"></a>

### 共享专家精度与权重布局

共享专家使用与 MegaMoE 相同的两层权重参数。设置 `num_shared_experts=S`，无需另传精度开关。S 为 0 时关闭共享分支。S 为 1 至 8 时两层使用同一权重类型。下表列出转换前的形状，S 为 1 时可省略首维。

| 共享计算 | 第一层 weight | 第二层 weight | 两层 scale |
|---|---|---|---|
| A8W8 | E4M3 `[S, 2J, H]` | E4M3 `[S, H, J]` | E8M0 |
| A8W4 | UINT8 `[S, 2J, H/2]` | UINT8 `[S, H, J/2]` | E8M0 |

量化共享专家要求 H 在 1024 至 8192 之间且为 64 的倍数，J 在 256 至 4096 之间且为 128 的倍数。两层 scale 的形状分别为 `[S, 2J, H/64, 2]` 和 `[S, H, J/64, 2]`。将两组 `(weight, scale)` 或两份逐专家列表传给 `transform_weights_for_latent_mega_moe(..., shared=True)`，将返回的两项分别传给 `shared_l1_weights` 和 `shared_l2_weights`。不接受 BF16 共享权重。

共享专家直接读取原始输入 `x[B, H]`，跳过降维、路由、TopK 加权和 RMSNorm。每个共享专家都处理本卡全部 token。

1. 量化共享专家先将 `x` 量化为 MXFP8，再执行 GMM1（H → 2J）、SwiGLU、MXFP8 再量化和 GMM2（J → H）。即使路由使用 A4W4，共享分支的两次激活量化仍使用 MXFP8。
2. 单个专家直接使用其 BF16 输出。多个专家按元素以 FP32 求和，再转回 BF16。
3. 路由结果完成归并、可选 RMSNorm 和升维后，在 H 维加上共享结果（AddShared），得到 `y[B, H]`。

<a id="shared-fusion"></a>

### 共享专家融合与回退

**投影融合和共享 FFN 融合分别判断。** 投影融合时，升维和 AddShared 在主 kernel 内完成。共享 FFN 可以提前独立计算，也可以在同一个主 kernel 内执行。

只有同时满足以下条件，共享 FFN 才会进入主 kernel。调用方无需额外传入融合开关。

| 检查项 | 进入主 kernel 的条件 |
|---|---|
| 路由与后端 | 启用投影融合，A4W4 选中 `mte_mxfp4` 或 A8W4 选中 `mte_optimized` |
| 当前批量 | 两种精度均支持合法正批量，按实际选中的后端判断共享融合能力 |
| 共享专家 | A8W8（两层 E4M3 权重和 E8M0 scale），`S` 为 1 或 2。共享中间维度 J 可与路由中间维度 I 不同 |
| 路由配置 | `variable_token_counts=False` 且 `route_weight_before_quant=False` |

融合时，DownProj 和共享 GMM1 复用原始 H 维输入的 MXFP8 数据及 scale。满足提前 Dispatch 条件时，A4W4 的 AIV1 可以在共享 GMM1 和激活期间发送路由数据，A8W4 的 AIV1 可交错执行共享激活与 Dispatch。两种精度都在输出汇合前启动[共享 GMM2](prefill.md#共享-gmm2-的依赖)。满足分条条件时，后续条带的归并与前一条带的升维重叠。升维写回前完成 AddShared。

对于合法但未满足上述条件的输入，量化共享专家使用独立的 `shared_mx` kernel。若投影也未融合，则在独立升维后执行加法。`S=0` 时跳过整个共享分支和 AddShared。

在前向调用成功返回后读取同一个 Buffer 的状态，下一次调用会更新这些值。

```python
print(sym_buffer.last_launched_backend)
print(sym_buffer.last_projection_fused, sym_buffer.last_shared_fused)
```

| `last_projection_fused` | `last_shared_fused` | 启用共享专家时的实际执行路径 |
|---|---|---|
| `True` | `True` | 共享 FFN、路由、投影和 AddShared 均在主 kernel 内执行 |
| `True` | `False` | 共享 FFN 独立计算，升维和 AddShared 在主 kernel 内执行 |
| `False` | `False` | 共享 FFN 和投影独立计算，升维后相加 |

A8W4 在 B ≤ 256 时保留 CountEpoch 输入同步协议，仍可融合共享 FFN。仅凭 `last_launched_backend == "mte_optimized"` 无法判断共享 FFN 是否已融合。

<a id="routes"></a>

## 路由与执行约束

- **容量**　每个 rank 有 `1 ≤ B ≤ num_max_tokens_per_rank` 个 token，且 `0 < D < H ≤ 131072`。全局专家数 E 等于并行组大小 P 乘以本地专家数 L。每个 token 的路由槽数 K 不超过 E。
- **路由**　`sym_buffer.topk_idx[:B]` 形状为 `[B, K]`，MTE 使用 INT32。有效编号在 `[0, E)`，同一 token 的有效编号不能重复。`sym_buffer.topk_weights[:B]` 为有限的 FP32 `[B, K]`。
- **屏蔽槽位**　仅 A8W4 开启 `variable_token_counts=True` 时允许用 `-1` 屏蔽槽位，对应权重必须为 0。各 rank 按相同顺序调用，默认每卡 B 相同。
- **MTE**　支持 A4W4、A8W4。D 为 64 的倍数，范围为 1024 至 8192。I 为 128 的倍数，范围为 256 至 4096。K 为 1 至 32。H ≤ 8192、B ≤ 65536 且执行完整 MTE 推理前向时，可以融合投影、路由、可选 RMSNorm 和升维加共享输出。通过 `sym_buffer.last_projection_fused` 查看投影融合状态，通过 [`sym_buffer.last_shared_fused`](#shared-fusion) 查看共享 FFN 融合状态。
- **A4W4**　使用 MTE，`route_weight_before_quant=False`、`variable_token_counts=False`，每个 rank 的 B 相同。可通过 `sym_buffer.last_launched_backend == "mte_mxfp4"` 确认两层均使用原生 MXFP4 路径。
- **URMA**　当前限 A8W4，K 不超过 8，使用串联投影路径。无论是否融合，都必须提供升降维权重。

<a id="errors"></a>

## 异常（Raises）

- `TypeError`　Buffer 类型或路由精度不匹配，或路由权重的数据类型与精度配置不一致。
- `ValueError`　输入形状、设备、连续性、存储别名、共享权重配对、激活配置或 ε 不合法。
- `RuntimeError`　设备扩展、通信资源或执行计划无法满足当前调用要求。

<a id="examples"></a>

## A4W4 双卡示例

以下示例使用合成数据。运行前需另行安装包含此接口的 LatentMegaMoE 扩展，并准备两张可用的 Ascend 950 NPU。将下方 Python 代码保存为 `latent_example.py`，在单机选择空闲端口并执行以下命令。切换到 A8W4 时，将最后一个参数改为 `fp8xfp4`。

```bash
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29627
export DEEPEP_MEGAMOE_BACKEND=mte
torchrun --standalone --nproc-per-node=2 latent_example.py fp4xfp4
```

```python
import os
import sys

import torch
import torch_npu

from deep_ep_experimental import latent_megamoe as lm


def projection_pair(gen, n, k):
    a = torch.randn(n, k, generator=gen) / (k ** 0.5)
    q, sf = torch_npu.npu_dynamic_mx_quant(a.bfloat16().npu(), dst_type=torch.float8_e4m3fn, block_size=32)
    return q.contiguous(), sf.view(torch.float8_e8m0fnu).reshape(n, k // 64, 2).contiguous()


def raw_pair(gen, experts, n, q, *, fp8=False):
    # 构造合成权重。实际接入时从检查点读取权重及其配套 scale。
    if fp8:
        w = torch.randn(experts, n, q, generator=gen).to(torch.float8_e4m3fn)
    else:
        w = torch.randint(256, (experts, n, q // 2), generator=gen, dtype=torch.uint8)
    # E8M0 的字节 121 对应 2**(121 - 127)。
    scale = torch.full((experts, n, q // 64, 2), 121, dtype=torch.uint8)
    return w.npu(), scale.npu().view(torch.float8_e8m0fnu)


def run(group, mode):
    rank, ep = group.rank(), group.size()
    assert ep == 2
    b, h, d, i, j, e, k, s = 17, 2048, 1024, 256, 256, 20, 16, 2
    local = e // ep
    common = torch.Generator().manual_seed(17)
    private = torch.Generator().manual_seed(100 + rank)
    x = torch.randn(b, h, generator=private).bfloat16().npu()
    down, up = projection_pair(common, d, h), projection_pair(common, h, d)
    gamma = torch.ones(d, dtype=torch.bfloat16).npu()
    # 路由模式由 mode 决定。这里用两组 E4M3 权重和 E8M0 scale 选择 A8W8 共享专家。
    shared_w1, shared_w2 = lm.transform_weights_for_latent_mega_moe(
        raw_pair(common, s, 2 * j, h, fp8=True),
        raw_pair(common, s, h, j, fp8=True),
        shared=True,
    )
    w1, w2 = lm.transform_weights_for_latent_mega_moe(
        raw_pair(private, local, 2 * i, d),
        raw_pair(private, local, d, i),
        layout="mxfp4" if mode == "fp4xfp4" else "auto",
    )

    def routes(r):
        return (torch.arange(b * k).reshape(b, k) + r) % e

    ids = routes(rank).int().npu()
    prob = torch.full((b, k), 1.0 / k, dtype=torch.float32).npu()
    buf = lm.LatentSymmBuffer(
        group, e, b, k, latent_hidden=d, intermediate_hidden=i,
        num_shared_experts=s, mma_type=mode, ranks_per_node=ep,
    )
    try:
        buf.topk_idx[:b].copy_(ids)
        buf.topk_weights[:b].copy_(prob)
        buf.validate_inputs(b, x=x)
        buf.prepare(b)
        y = torch.empty_like(x)
        stats = torch.zeros(local, dtype=torch.int32, device=x.device)
        result = lm.fp8_fp4_latent_mega_moe(
            y=y,
            x=x,
            l1_weights=w1,
            l2_weights=w2,
            routed_expert_down_proj=down,
            routed_expert_up_proj=up,
            sym_buffer=buf,
            shared_l1_weights=shared_w1,
            shared_l2_weights=shared_w2,
            cumulative_local_expert_recv_stats=stats,
            routed_expert_norm=gamma,
            rms_norm_eps=1e-5,
        )
        assert result is None
        if mode == "fp4xfp4":
            assert buf.last_launched_backend == "mte_mxfp4"
        torch.npu.synchronize()

        all_ids = torch.cat([routes(r).flatten() for r in range(ep)])
        expected = torch.bincount(all_ids, minlength=e)[rank * local : (rank + 1) * local]
        assert y.shape == (b, h) and y.dtype == torch.bfloat16
        assert torch.isfinite(y.cpu().float()).all()
        assert torch.equal(stats.cpu(), expected.int())
        print(rank, mode, tuple(y.shape), stats.cpu().tolist())
        print(rank, buf.last_launched_backend, buf.last_projection_fused, buf.last_shared_fused)
    finally:
        buf.destroy()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fp4xfp4"
    if mode not in {"fp8xfp4", "fp4xfp4"}:
        raise ValueError(mode)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = lm.StoreGroup.from_env(bf16=False)
    try:
        with torch.no_grad():
            run(group, mode)
    finally:
        group.close()
```

每个 rank 的输出为 BF16 `[17, 2048]`，计数张量长度为 10。两个 rank 的接收计数总和应为 `2 × 17 × 16 = 544`。默认示例使用 A4W4 路由且 B=17，在上述 MTE 配置下共享 FFN 也会融合，`last_shared_fused` 为 `True`。
