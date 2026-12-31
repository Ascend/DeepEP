# LatentMegaMoE Python API 设计稿

<a id="quantized"></a>

## fp8_fp4_latent_mega_moe

本文定义量化路由专家的前向推理接口。函数从 `sym_buffer` 读取 TopK 路由，将结果写入调用方提供的 `y`，返回 `None`。

| 路由精度 | 接口设计 | `sym_buffer.mma_type` | GMM1 激活 / 权重 | GMM2 激活 / 权重 |
|---|---|---|---|---|
| A8W4 | 支持 | `"fp8xfp4"` | MXFP8 / MXFP4 | MXFP8 / MXFP4 |
| A4W4 | 支持 | `"fp4xfp4"` | MXFP4 / MXFP4 | MXFP4 / MXFP4 |
| A8W8 | 支持 | `"fp8xfp8"` | MXFP8 / MXFP8 | MXFP8 / MXFP8 |

**实现范围**　本次提交仅定义接口。A4W4 的两层路由矩阵乘法均使用 FP4 激活和 FP4 权重，`"fp4xfp4"` 为预留配置。当前原型可运行 A8W4 和 A8W8，A4W4 实现另行提交。

精度名称只描述路由专家。原始输入、升降维权重、共享专家权重和最终输出均为 BF16。A8W4 调用方传入完整模型宽度的 `x`，算子在降维后量化。

[调用方式](#call) · [必选参数](#required) · [可选参数](#optional) · [返回值](#returns) · [权重布局](#weights) · [路由约束](#routes) · [双卡示例](#examples)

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
)
```

上例使用无共享专家的配置。若配置了共享专家，必须同时传入两层共享权重。省略 `routed_expert_norm` 会跳过 RMSNorm。

<a id="arguments"></a>

## 参数（Args）

`B` 为当前 rank 的 token 数，`H` 为原始模型宽度，`D` 为降维后的路由宽度。每个 rank 有 `L` 个路由专家，路由专家的中间宽度为 `I`。共享专家数量为 `S`，中间宽度为 `J`，可与 `I` 不同。

所有张量须与 `sym_buffer` 位于同一 NPU。普通输入和输出使用连续张量，量化路由权重保留准备后的布局。该接口只用于推理，张量不应启用梯度。

<a id="required"></a>

### 必选参数

| 参数 | Python 类型 | 数据类型及形状 | 说明 |
|---|---|---|---|
| `y` | `torch.Tensor` | BF16 `[B, H]` | **输出**。由调用方分配，函数覆盖写入。可用 `torch.empty_like(x)` 创建。不得与输入、权重、路由、统计或计时张量共用存储。 |
| `x` | `torch.Tensor` | BF16 `[B, H]` | **仅限关键字**。原始输入。路由分支先降维，共享专家直接读取原始 H 维输入。 |
| `l1_weights` | `tuple` 或 `WeightHandle` | FP4 / FP8，逻辑形状 `[L, 2I, D]` | 路由专家第一层权重及 scale。前 I 行为 Gate，后 I 行为 Up。传入准备好的第一层对象，见[权重布局](#weights)。 |
| `l2_weights` | `tuple` 或 `WeightHandle` | FP4 / FP8，逻辑形状 `[L, D, I]` | 路由专家第二层权重及 scale，将激活结果从 I 维投影回 D 维。与第一层使用相同的量化精度和专家顺序。 |
| `routed_expert_down_proj` | `torch.Tensor` | BF16 `[D, H]` | **仅限关键字**。所有路由专家共用的降维矩阵。计算 `x @ routed_expert_down_proj.T`，不含专家维。 |
| `routed_expert_up_proj` | `torch.Tensor` | BF16 `[H, D]` | **仅限关键字**。对归并并按需归一化后的结果做升维，随后在 H 维加上共享分支输出。 |
| `sym_buffer` | `LatentSymmBuffer` | 通信与计算资源 | 指定路由精度、容量和专家配置。调用前填好 `topk_idx[:B]` 和 `topk_weights[:B]`。 |

<a id="optional"></a>

### 可选参数

| 参数 | Python 类型 | 默认值 | 说明 |
|---|---|---|---|
| `shared_l1_weights` | `torch.Tensor` 或 `WeightHandle` | `None` | 共享专家第一层 BF16 权重，形状 `[S, 2J, H]`。S 为 1 时也可用 `[2J, H]`。 |
| `shared_l2_weights` | `torch.Tensor` 或 `WeightHandle` | `None` | 共享专家第二层 BF16 权重，形状 `[S, H, J]`。S 为 1 时也可用 `[H, J]`。S 大于 0 时两层须成对提供，S 为 0 时均须为 `None`。 |
| `cumulative_local_expert_recv_stats` | `torch.Tensor` | `None` | **输入输出**。连续 INT32 `[L]`，按本地专家累加来自所有 rank 的有效路由数。只统计本次调用时先清零。使用独立存储。 |
| `recipe` | `tuple[int, int, int]` | `(1, 1, 32)` | 量化分组配置。当前仅接受默认值，每 32 个输入通道共享一个 scale。 |
| `activation` | `str` | `None` | 省略时使用 Buffer 的激活配置。量化推理仅支持 `"swiglu"`。 |
| `activation_clamp` | `float` | `None` | SwiGLU 截断阈值。默认不截断。传入可用 FP32 表示的有限正数 a 时，先计算 `g = min(g, a)` 和 `u = clip(u, -a, a)`，再计算 `silu(g) * u`。MTE 路由需要支持该参数的优化内核。 |
| `fast_math` | `bool` | `True` | 沿用 MegaMoE 的快速数学运算选项。省略或传 `True` 时使用内核默认算法。当前 Python 层只校验该值，不向内核传递开关。传 `False` 会抛出 `ValueError`，无法切换到高精度模式。路由量化精度由 `sym_buffer.mma_type` 决定。 |
| `routed_expert_norm` | `torch.Tensor` | `None` | **仅限关键字**。RMSNorm 逐通道权重 γ，连续 BF16 `[D]`。传入后在 TopK 归并与升维之间执行归一化。不能用标量代替。 |
| `rms_norm_eps` | `float` | `None` | **仅限关键字**。RMSNorm 稳定项 ε，标量。传 `None` 时实际取 `1e-5`。显式值必须有限且大于 0。仅传 ε 不会启用归一化。 |
| `timer` | `torch.Tensor` | `None` | **仅限关键字**。仅用于开启计时构建后的 A8W4 路由诊断，使用 Buffer 分配的专用计时张量。A8W8 必须为 `None`。 |

表中类型表示非空值的类型。默认值为 `None` 的参数也可以显式传入 `None`，但共享权重仍须满足 S 的配对条件。

<a id="returns"></a>

## 返回值（Returns）

`None`。直接读取 `y` 获取 BF16 结果。若传入累计计数张量，从该张量读取更新后的计数。不要将调用结果赋回 `y`。

<a id="semantics"></a>

## 计算顺序

1. 调用方在原始输入上计算 Router 和 TopK，并将专家编号与权重写入 Buffer。算子不重新归一化路由权重。
2. 路由分支把 `x` 从 H 维降至 D 维，量化后分发到对应专家。每个专家依次执行第一层矩阵乘法、SwiGLU 和第二层矩阵乘法。A4W4 将降维输出和 SwiGLU 输出分别量化为 MXFP4，作为 GMM1 和 GMM2 的输入。
3. 源 rank 按路由权重归并结果，得到 BF16 张量 `z[B, D]`。若传入 γ，按行以 FP32 计算 `z * rsqrt(mean(z²) + ε) * γ`，再转为 BF16。
4. 将路由结果升至 H 维。共享专家直接处理原始 `x`，其结果只在升维后相加。最终结果写入 `y`，不额外添加残差。

<a id="weights"></a>

## 权重布局

下表给出**转换前**的 ND 张量形状。每层由 `(weight, scale)` 组成。调用时使用准备后的量化权重对象，不要拆掉布局标记。使用句柄时，两层须来自同一组配对权重。

| 精度 | 第一层 weight | 第二层 weight | 第一层 scale | 第二层 scale |
|---|---|---|---|---|
| A8W4、A4W4 | UINT8 `[L, 2I, D/2]` | UINT8 `[L, D, I/2]` | E8M0 `[L, 2I, D/64, 2]` | E8M0 `[L, D, I/64, 2]` |
| A8W8 | E4M3 `[L, 2I, D]` | E4M3 `[L, D, I]` | E8M0 `[L, 2I, D/64, 2]` | E8M0 `[L, D, I/64, 2]` |

A4W4 与 A8W4 的两层权重采用相同的打包方式。每个字节打包两个 FP4 E2M1 值，偶数通道在低四位，奇数通道在高四位。A8W8 使用 `torch.float8_e4m3fn`。各精度的 scale 均使用 `torch.float8_e8m0fnu`。每个 rank 只持有本地路由专家的权重，升降维矩阵、γ 和共享权重在各 rank 完整复制。

<a id="routes"></a>

## 路由与执行约束

- **容量**　每个 rank 有 `1 ≤ B ≤ num_max_tokens_per_rank` 个 token，且 `0 < D < H ≤ 131072`。全局专家数 E 等于并行组大小 P 乘以本地专家数 L。每个 token 的路由槽数 K 不超过 E。
- **路由**　`sym_buffer.topk_idx[:B]` 形状为 `[B, K]`，MTE 使用 INT32。有效编号在 `[0, E)`，同一 token 的有效编号不能重复。`sym_buffer.topk_weights[:B]` 为有限的 FP32 `[B, K]`。
- **屏蔽槽位**　仅 A8W4 开启 `variable_token_counts=True` 时允许用 `-1` 屏蔽槽位，对应权重必须为 0。各 rank 按相同顺序调用，默认每卡 B 相同。
- **MTE**　支持 A8W4、A8W8。D 为 64 的倍数，范围为 1024 至 8192。I 为 128 的倍数，范围为 256 至 4096。K 为 1 至 32。H 也为 64 的倍数且执行完整 MTE 前向时，可以融合投影、路由、可选 RMSNorm 和升维加共享输出。可通过 `sym_buffer.last_projection_fused` 查看本次是否融合。
- **URMA**　当前限 A8W4，K 不超过 8，使用串联投影路径。无论是否融合，都必须提供升降维权重。

<a id="errors"></a>

## 异常（Raises）

- `TypeError`　Buffer 类型或路由精度不匹配，或路由权重的数据类型与精度配置不一致。
- `ValueError`　输入形状、设备、连续性、存储别名、共享权重配对、激活配置或 ε 不合法。
- `RuntimeError`　设备扩展、通信资源或执行计划无法满足当前调用要求。

<a id="examples"></a>

## A8W4 双卡示例

以下示例针对 A8W4 原型，使用合成数据。运行前需另行安装包含此接口的 LatentMegaMoE 扩展，并准备两张可用的 Ascend 950 NPU。将下方 Python 代码保存为 `latent_example.py`，在单机选择空闲端口并执行以下命令。切换到 A8W8 时，将最后一个参数改为 `fp8xfp8`。

```bash
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29627
export DEEPEP_MEGAMOE_BACKEND=mte
torchrun --standalone --nproc-per-node=2 latent_example.py fp8xfp4
```

```python
import os
import sys

import torch
import torch_npu  # noqa: F401

from deep_ep_experimental import latent_megamoe as lm


def dense(gen, *shape):
    a = torch.randn(*shape, generator=gen) / (shape[-1] ** 0.5)
    return a.bfloat16().npu()


def raw_pair(gen, mode, experts, n, q):
    # 构造合成权重。实际接入时从检查点读取权重及其配套 scale。
    if mode == "fp8xfp8":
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
    down, up = dense(common, d, h), dense(common, h, d)
    gamma = torch.ones(d, dtype=torch.bfloat16).npu()
    shared_w1 = dense(common, s, 2 * j, h)
    shared_w2 = dense(common, s, h, j)
    w1, w2 = lm.transform_weights_for_latent_mega_moe(
        raw_pair(private, mode, local, 2 * i, d),
        raw_pair(private, mode, local, d, i),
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
        torch.npu.synchronize()

        all_ids = torch.cat([routes(r).flatten() for r in range(ep)])
        expected = torch.bincount(all_ids, minlength=e)[rank * local : (rank + 1) * local]
        assert y.shape == (b, h) and y.dtype == torch.bfloat16
        assert torch.isfinite(y.cpu().float()).all()
        assert torch.equal(stats.cpu(), expected.int())
        print(rank, mode, tuple(y.shape), stats.cpu().tolist(), buf.last_projection_fused)
    finally:
        buf.destroy()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fp8xfp4"
    if mode not in {"fp8xfp8", "fp8xfp4"}:
        raise ValueError(mode)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = lm.StoreGroup.from_env(bf16=False)
    try:
        with torch.no_grad():
            run(group, mode)
    finally:
        group.close()
```

每个 rank 的输出为 BF16 `[17, 2048]`，计数张量长度为 10。两个 rank 的接收计数总和应为 `2 × 17 × 16 = 544`。
