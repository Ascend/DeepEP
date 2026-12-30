# W8A8 训练框架如何接入两种权重布局

**保留框架原有的主权重布局，按原布局接收 dW。** 路由和融合共享专家都可以这样接。框架拿到权重后，无需先把整份 BF16 主权重转成另一种连续布局再做量化。

如果 AllGather 只给了一份 2D MXFP8 矩阵，完整训练仍要为另一方向生成连续 FP8 数据和相应的 scale。框架在 `directional_operands` 里看到的 `transpose(...).contiguous()` 通常就在做这件事。可以交给 DeepEP 准备，也可以由框架直接生成双向操作数。**同一份权重只安排一处负责这项工作。**

| 框架手上有什么 | 建议的接法 | 还要做的工作 |
| --- | --- | --- |
| BF16 / FP32 主权重 | 原样调用 `prepare_w8a8_weights` | 2D 模式按专家做一次块量化，写出两个方向，FP32 源先转 BF16 |
| 一份 32×32 块量化数据和 scale | 复用已有的双向准备函数，或用 `from_block_mx` 补另一方向 | 一次 FP8 转置写入和块 scale 重排，无需重新量化 |
| 已有两个方向的连续 MXFP8 数据和配套 scale | 直接包装两对引用 | 路由无需再转置。融合共享 W1 的 dgrad 还需专用打包 |
| 只沿 K 轴做了 1D 量化 | 两个方向各沿自己的 K 量化 | 单份 1D 结果不能转置出另一方向的量化结果 |

## 1. 先确认参数和梯度的布局

`E` 为本卡路由专家数，`H` 为隐藏维，`F` 为单个专家的中间维。W1 在长度为 `2F` 的维度上先放所有 Gate 列，再放所有 Up 列。这里用矩阵形状定义布局，具体框架的参数名可能不同。

| 参数布局 | W1 和 dW1 | W2 和 dW2 | 单个共享专家的 Gate、Up 各自形状 | 共享 Down |
| --- | --- | --- | --- | --- |
| Canonical | `[E,2F,H]` | `[E,H,F]` | `[Fs,H]` | `[H,Fs]` |
| Megatron | `[E,H,2F]` | `[E,F,H]` | `[H,Fs]` | `[Fs,H]` |

共享专家用自己的 `Fs`，合并 Gate/Up 后增加大小为 1 的专家维。路由和共享可以独立选择布局，各自的 W1、W2 必须匹配。若权重已经按专家连续排列，可以用 `view` 恢复专家维。交错的 Gate/Up、跨专家穿插的分片必须先恢复正确顺序，`reshape` 不能交换矩阵的行列。

**P2 Small 要用 W2 判方向。** 每卡 8 个路由专家，`H=3584, F=1792`。两种 W1 都是 `[8,3584,3584]`，连连续张量的 stride 都可以相同。Canonical 的 W2 是 `[8,3584,1792]`，Megatron 的 W2 是 `[8,1792,3584]`。框架可用模型配置同时核对两张矩阵。

```python
def routed_layout(w1, w2, e, h, f):
    shapes = tuple(w1.shape), tuple(w2.shape)
    if shapes == ((e, 2*f, h), (e, h, f)):
        return "canonical"
    if shapes == ((e, h, 2*f), (e, f, h)):
        return "megatron"
    raise ValueError(f"Unexpected W1/W2 pair {shapes}")
```

## 2. 区分主权重、计算操作数和 dW

传给 `fp8_fp4_mega_moe` 的位置参数 `w1, w2, sw1, sw2` 决定 autograd 的梯度归属和 dW 布局。传入 prepared 后，GEMM 读取的是 prepared 里的量化数据。下表给出共享专用打包前的计算方向，适用于两种主权重布局。

| 计算方向 | W1 数据 | W2 数据 | 与哪种主权重同向 |
| --- | --- | --- | --- |
| 前向 GMM1 / GMM2 | `[E,2F,H]` | `[E,H,F]` | Canonical |
| 反向 dX / dHp | `[E,H,2F]` | `[E,F,H]` | Megatron |

每个方向都是一对连续张量 `(q, scale)`。数据为 E4M3FN，形状 `[E,N,K]`，最后一维是该次 GEMM 的归约维。配套 E8M0 scale 为 `[E,N,K/64,2]`。以 P2 Small 的 W2 为例，前向 scale 是 `[8,3584,28,2]`，反向是 `[8,1792,56,2]`。

`transpose` 本身只产生视图。把这个视图写成连续矩阵时才有数据搬运。以 P2 Small 路由 W1 和 W2 为例，`3 × 8 × 3584 × 1792` 个元素对应 **294 MiB BF16** 或 **147 MiB FP8**。省下预先转置 BF16 的步骤，可以少读、少写各 294 MiB。这里仅算一次全量读写的有效载荷，未计 scale、共享专家、缓存命中或实际耗时。

## 3. 框架持有浮点权重时

示例假定已有 W8A8 训练用的 `buf`，设置 `need_grad=True`、`mma_type="fp8xfp8"`、`num_shared_experts=1`、`shared_precision="mxfp8"`，共享前反向都由算子融合。四个权重都是三维，直接使用第 1 节的任一种布局。输入和 buffer 的完整构造见[框架接入指南](w8a8-training-framework-integration.md)。

```python
import torch
from deep_ep_experimental.megamoe import (
    fp8_fp4_mega_moe, prepare_w8a8_weights, prepare_shared_w8a8_weights,
)

# 每次得到一份可复用的完整权重后准备。保留参数的原始布局。
routed = prepare_w8a8_weights(w1, w2, weight_quant="2d", phase="both")
shared = prepare_shared_w8a8_weights(
    *prepare_w8a8_weights(sw1, sw2, weight_quant="2d", phase="both")
)

# 每个 microbatch 绑定本次路由。y 由算子原位写入。
buf.topk_idx, buf.topk_weights = ids, p
y = torch.empty_like(x, memory_format=torch.contiguous_format)
fp8_fp4_mega_moe(
    y, w1, w2, buf, sw1, sw2, x=x,
    prepared_weights=routed, prepared_shared_weights=shared,
)
```

路由省略 `prepared_weights` 时支持两种连续 BF16 布局，但算子可能在量化前生成连续副本。**共享省略 `prepared_shared_weights` 时只接受连续 Canonical BF16**。共享使用 Megatron 布局时请传上面的共享包。该入口要求融合 MXFP8 共享前反向，不能同时设置框架共享回调。GMM1 激活保存为 BF16 与这里的权重布局无关。

## 4. 框架已做 MXFP8 量化时

以下使用当前版本的内部类型 [`PreparedW8A8Weight`](../python/deep_ep_experimental/megamoe/_w8a8.py#L26)，升级 wheel 时核对该接口。第 3 节的调用保持不变，只替换构造 `routed` 和 `shared` 的部分。

### 4.1 只有一个方向，AllGather 返回紧凑块 scale

若框架已经用 `directional_operands` 对原方向和转置方向分别展开 scale 并生成连续数据，可直接走 4.2。若希望交给 DeepEP 补方向，下面的函数接收一份原方向的 FP8 字节和紧凑的 E8M0 字节。两个输入的 dtype 均为 `torch.uint8`，每个 32×32 块共用一个 scale。

```python
import torch
from deep_ep_experimental.megamoe import prepare_shared_w8a8_weights
from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight

def pack_one_direction(value, tiles, *, reusable_buffer):
    e, n, k = value.shape
    assert n % 64 == k % 64 == 0
    assert value.dtype == tiles.dtype == torch.uint8
    assert tiles.shape == (e, n // 32, k // 32)
    # FSDP 即将复用原存储时，保留独立副本。contiguous() 本身不保证复制。
    data = (value.clone(memory_format=torch.contiguous_format)
            if reusable_buffer else value.contiguous())
    sf = tiles.repeat_interleave(32, dim=1).reshape(e, n, k // 64, 2)
    return PreparedW8A8Weight.from_block_mx(
        data.view(torch.float8_e4m3fn),
        sf.contiguous().view(torch.float8_e8m0fnu),
    )

routed = (
    pack_one_direction(w1_bytes, w1_tiles, reusable_buffer=True),
    pack_one_direction(w2_bytes, w2_tiles, reusable_buffer=True),
)
# sw1 已按参数布局合并 Gate/Up。共享数据和块网格都有大小为 1 的专家维。
shared = prepare_shared_w8a8_weights(
    pack_one_direction(sw1_bytes, sw1_tiles, reusable_buffer=True),
    pack_one_direction(sw2_bytes, sw2_tiles, reusable_buffer=True),
)
```

若已有连续的 E4M3FN 和展开好的 E8M0，且底层存储在消费期间有效，直接调用 `PreparedW8A8Weight.from_block_mx(q, scale)`。该函数保留输入引用，转置 FP8，转置紧凑块网格后沿新行维展开 scale。不能直接转置展开后的四维 scale，也不能仅凭形状把独立的 1D scale 当成 2D 块 scale。

### 4.2 已有两个连续方向

两对数据可以按前向优先排列，也可以按源矩阵优先排列。两张矩阵必须保持同一顺序，数据与自己的 scale 一起移动。DeepEP 会[联合识别 W1 和 W2 并交换引用](../python/deep_ep_experimental/megamoe/_w8a8.py#L67)，无需再做一次转置复制。

```python
from deep_ep_experimental.megamoe import prepare_shared_w8a8_weights
from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight

# 每个 pair 都是 (q, scale)。先在生产流上汇合所有参与写入的流。
ready = weight_stream.record_event()


def wrap(first_pair, second_pair):
    return PreparedW8A8Weight(first_pair, second_pair, weight_stream, ready)


routed = (wrap(w1_src, w1_other), wrap(w2_src, w2_other))
shared = prepare_shared_w8a8_weights(
    wrap(sw1_src, sw1_other), wrap(sw2_src, sw2_other)
)
```

两个槽位必须已经有各自的连续矩阵。只有两份 scale、数据仍共用同一方向时，仍需补一次数据重排。共享 W1 的反向在打包时将 `[H,2Fs]` 的两段重排为上下相接的 `[2H,Fs]`，scale 同步处理。可按权重版本复用这份结果。

## 5. FSDP 适配时需要一起改的地方

| 检查位置 | 框架侧处理 |
| --- | --- |
| 形状校验，例如 `_workspace._validate` | 从输入和模型配置取得 H、F，用 W1/W2 联合判断。固定写成 `E,H,F = down.shape` 会把 Megatron 的 H 和 F 读反。路由与共享分别校验。 |
| 共享 Gate/Up 合并 | 二维 Gate、Up 在 Canonical 下沿 `dim=0` 合并，在 Megatron 下沿 `dim=1` 合并，再 `unsqueeze(0)`。紧凑块 scale 沿相同的矩阵轴拼接。分开的参数在反向对 dW1 先去掉专家维，再沿同一个轴 `chunk(2)`。 |
| 梯度占位，例如 `_plain_inputs` | 自定义 autograd 传占位张量时，形状跟随原始参数，合并的共享权重按合并后的原方向取形状。避免从 `prepared_shared.forward` 反推参数布局，它已固定为前向方向。 |
| 梯度交接 | 常规 autograd 直接接原形状 dW。若用 `weight_grad_out=(dw1,dw2,dsw1,dsw2)` 直写，四个缓冲与对应位置参数同形、同设备、连续、32 B 对齐、互不重叠且不覆盖输入输出，不参与求导。需要原始 FP32 时显式传 `weight_grad_dtype=torch.float32` 并分配 FP32 缓冲。直写覆盖本轮结果，对应参数不再返回 autograd 梯度，由框架负责累加和归约。 |
| 生命周期 | 只在同一层、同一权重版本且底层存储有效时复用。AllGather 缓冲复用前确认准备流已读完，保留所需独立副本。生产事件解决跨流先后关系，无法阻止框架提前覆盖缓冲。优化器更新后重新准备。 |

若 FSDP 在前向结束后释放整权重，可用 `phase="forward"`，并通过本次调用的 `backward_weights_provider` 返回同一权重版本的 `(routed, shared)`。普通反向用 `phase="backward"`。需要重算 Gate/Up 的那一路用 `phase="backward_recompute"`，额外保留前向 W1。详见[分阶段准备接口](../python/deep_ep_experimental/megamoe/api.py#L1391)。

## 6. 如何验证没有多转一次

1. 从同一份非对称权重构造两种布局，固定输入、路由、量化与舍入方式。只在测试构造对照时对主权重做数学转置。用 P2 Small 覆盖方阵 W1，再用 H7168、F2304 覆盖非方阵。
2. 将两个方向各自的 FP8 数据和 scale 按计算顺序逐字节比较。固定同一执行路径后，核对 Y、dX、dP、counts 和四个原始 FP32 dW。仅在对照脚本里把 Megatron dW 转回 Canonical 再比，生产路径直接消费原布局 dW。
3. 分开计量 AllGather 后的权重准备、复用后的前反向和共享打包。查看 profiler 中发生连续复制的张量类型与尺寸。若已有双向连续数据，路由适配层只应包装引用。若只有一份块量化结果，检查同一版本是否重复补方向，以及是否还额外复制过完整 BF16 转置。
4. 覆盖多 microbatch、下一层复用 AllGather 存储、优化器更新和反向重算。可参考[双向顺序、共享打包和单向补齐测试](../tests/w8a8/test_backward_weights_provider.py)及[直写缓冲校验](../python/deep_ep_experimental/megamoe/validation.py#L78)。
