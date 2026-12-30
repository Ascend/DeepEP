# MegaMoE W8A8 训练框架接入

## 从统一分支构建

使用 `feature/megamoe-flexbal`。整网通过设备端 MoonEP rank planner 做 FlexBal 时，在仓库根目录执行

```bash
export DEEPEP_MEGAMOE_LAUNCH_BARRIER=0
DEEPEP_MEGAMOE_BUILD_MODE=flexbal_train bash experiments/megamoe/scripts/build.sh
python -c 'from deep_ep_experimental.megamoe import build_mode; print(build_mode())'
```

200B EP32 采用 [整网式 P50-corr 回放](flexbal-train-ep32-fp32.md)。传入完整 FP32 路由权重，缩放系数 2.5 只应用一次。路由与共享 Gate/Up 都保存 BF16，`activation_clamp=10.0`，四个 dW 通过 FP32 缓冲接收。

使用独立 EP8 placement 接口时选 `w8a8_train`，需要 BF16 训练及推理入口时选 `full`。
这些构建与 [单层预注册版本](flexbal_train.md) 共用 W8A8 前反向代码。保留框架的单槽复用、
`backward_weights_provider`、自动接收容量和梯度精度配置。`flexbal_dev` 用于固定规格验证，
采用注册的 2D 权重快照，支持非零 clamp，支持传入 FP32 路由概率、两路 BF16 GMM1 保存和 FP32 dW。
该模式允许路由 GMM1 改存 MXFP8，共享 GMM1 固定保存 BF16，不支持反向权重回调或 GMM1 重算。

整网建议清除单算子实验遗留的 `DEEPEP_MEGAMOE_FLEXBAL_FWD_*` 和
`DEEPEP_MEGAMOE_FLEXBAL_BWD_*` 覆盖项，包括显式的零值。相同输入与能力条件下由 Host 选择同一策略。
FP32 梯度采用独立的归主与写回策略，不能用 BF16 的传输标志判定它是否启用了优化。
编译模式只决定可用能力，具体的融合条件仍需按下文配置。

框架通过 `SymmBuffer(mma_type="fp8xfp8", need_grad=True)` 选择 W8A8 训练，再调用 `fp8_fp4_mega_moe`。框架已有共享专家的 MXFP8 权重时，通过 `prepared_shared_weights` 传入。

要走「共享专家前反向融合 + 算子内 X 重传」，创建 buffer 时指定 `num_shared_experts=1`、`save_dispatched_x=False`，每次前向传入两份共享权重。框架自量化时可额外传入预量化操作数。`shared_forward`、`shared_backward` 和 `dispatch_rebuilder` 均保留默认值 `None`。

## 共享反向与 X 重传

| 设置 | 实际行为 |
| --- | --- |
| `num_shared_experts=0`（默认） | 只计算路由专家，调用时省略共享权重。 |
| `num_shared_experts=1`，传 `sw1/sw2`，共享前反向回调均为 `None` | 共享专家前向和反向分别融合在对应的 MegaMoE kernel 中。 |
| `num_shared_experts=1`，传 `sw1/sw2`，设置 `buf.shared_backward` | 框架回调计算共享 `dX/dW1/dW2`，算子将共享 `dX` 与路由 `dX` 合并。`shared_forward` 仍可保留 `None`，继续使用融合前向。 |
| `save_dispatched_x=True`（默认） | 反向复用前向保留的专家侧 X。 |
| `save_dispatched_x=False`，`buf.dispatch_rebuilder=None` | 反向 kernel 按本次前向的路由表，从源卡重传 X。 |
| `save_dispatched_x=False`，设置 `buf.dispatch_rebuilder` | 反向调用框架回调，取得已重建的专家侧 X、对应 `p` 和适用的 scale。 |

原生融合的共享 MXFP8 反向沿用此前的默认计算顺序。Gate 和 Up 两段投影连续累加到同一块 FP32 L0C，完整 `K=2F` 只舍入一次 BF16，再与路由 dX 汇合。这一行为与 EP 规模、GMM1 保存类型无关。共享 BF16 投影仍走分段路径。框架接管反向时，算子直接使用回调返回的共享 dX。

训练验证脚本默认用 `merged` 参考校验原生融合的共享 MXFP8 反向。复核早期分别舍入 Gate 和 Up 的结果时，可显式传入 `--shared-dx-reference split`，配合 `--zero-routed-w2` 单独检查共享贡献。这些参数只用于测试。合并路径的 Timer 沿用 `AIC_BW_SHARED_DX_GATE`（`0x4110`），该区间覆盖 Gate 和 Up 两段，分析时按一次完整共享 dX 统计。

`backward_redispatch` 选择重传所用的 `"udma"` 或 `"mte"`。开启重传由 `save_dispatched_x=False` 控制。发布 UDMA 构建的五段训练通信默认走 UDMA。

W8A8 训练默认对所有支持的 hidden size 和 EP 规模开启五段 UDMA 传输调优。`DEEPEP_MEGAMOE_W8A8_UDMA_TUNING` 和 `DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE` 都是运行时开关，只接受 `0` 或 `1`，省略时均为 `1`。前者控制五段调优，关闭后各段仍按接口参数选用 UDMA 或 MTE。MXFP8 数据与 scale 分开存储时，支持联合提交的路径会将两者一起提交。

在五段调优开启时，运行时环境变量 `DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE` 统一控制训练前向 Wave 分组、GET 窗口、反向来源分工和 MXFP8 行包直读。**同一 EP 组的所有 rank 都要使用相同版本的 wheel、调优开关和各阶段传输配置。** 这些设置决定反向发送端的数据布局，混用可能读错数据。切换时整组一起重启，无需重新编译。

| `UDMA_TUNING` | `UDMA_SCHEDULE` | 训练行为 |
| --- | --- | --- |
| `1` | `1` | 默认按工作量和专家尾块选择前向分组与窗口。反向满足单来源条件时扩大 dY 窗口。各阶段分别判断来源分工和行包直读。 |
| `1` | `0` | 保留五段传输调优。前向恢复原固定分组、24 行窗口和暂存拆包，反向恢复原 X、dY 分工、分面布局和 dY 的 64 行窗口。 |
| `0` | `0` 或 `1` | 关闭五段调优及上述调度优化。各阶段仍按接口参数使用 UDMA 或 MTE。 |

如需单独回退本轮调度，在启动训练前设置 `export DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE=0`。表头省略了共同前缀 `DEEPEP_MEGAMOE_W8A8_`。

- 前向在使用全量暂存区时，按 Gate/Up 配对任务预算选择能整分名义专家行数的组宽。合并中间两波能节省 GMM1 或 GMM2 调度轮次时，首尾保留较窄的 Wave，中段结合实际专家尾块确定宽度。每核接收窗口上限为 128 行。Host 按相同上限分配暂存空间，Kernel 复用本地专家计数，无新增跨卡同步。
- 反向在远端 MXFP8 dY、保存 MXFP8 Gate/Up、未使用自定义 Dispatch QP 分工且来源数不超过通信核数时，dY 窗口扩大至 128 行。32 个通信核下，EP64、EP128 保持原有分段。
- X 重传和 dY 分别按本阶段的 UDMA 配置选择逻辑分工。跨节点、每机 rank 数和通信核数均能组成完整八元组时，逐专家 X 按八个来源交换前后两组，预取和续传保持同一映射。多个核服务一个来源时，要求通信核数能被 EP 整除并保留分片编号。以 32 个核为例，EP16 的核 0 和 1 接管来源 4 的两个分片，EP32 的核 0 接管来源 4。EP64、EP128 下 X 的同一核服务多个来源，dY 按 Wave 任务整体换核。自定义 QP 计划、单节点和不满足分组条件的任务保留原分工。物理 QP、行地址、完成通知仍由原机制管理。
- 前向 MXFP8 Dispatch 使用 UDMA、TopK 权重随行传输、全量工作区且不保存 dispatched X 时，直接将行包放在 GMM1 输入区。AIV 提取行尾权重，GMM1 按物理行距读取数据和 scale。保存 dispatched X 或使用循环工作区时保留分面路径。
- 反向 MXFP8 X 重传和 dY 各自选择行包。每个远端 token 一笔 GET，行距为 `align_up(H + H/32, 128)` 字节。重算 Gate/Up、dHp 和 token 轴重量化均按真实 H 计算。热专家 dX 提前写入的范围扣除完整 dY 行包。BF16 传输和未启用 UDMA 的阶段沿用原布局。数据布局由整组共同的配置决定，不随局部专家行数变化。

**行包的显存开销按接收容量估算。** 全量工作区在创建 plan 时按紧凑布局与行包布局中的较大值预留。关闭调度会回退读写路径，前向预留仍在。反向仅在 X 重传使用行包时按新行距分配 X，dY 复用原有的 dX 缓冲区。

以 H3584、TopK8 为例，紧凑布局每行 3696 B，前向含权重的本地行距为 3840 B，反向行距为 3712 B。接收容量为 32768 行时，前向工作区和反向重传 X 分别增加 4.5 MiB 和 0.5 MiB。若 EP32 每卡 4096 个 token、8 个本地路由专家，且未限制接收容量，按 1048576 行上界计算，两项分别增加 144 MiB 和 16 MiB。设置 `max_recv_tokens` 时须覆盖实际路由峰值，避免按平均行数低估偏载。

训练 kernel 还会按通信阶段自动调整分工。以下调度独立于这两个环境变量，设为 `0` 仍可触发。

- W8A8 训练在 EP ≥ 16、每机恰好 8 个 rank、使用完整节点且有 32 个通信核时，按 rank 在每组 4 个物理 QP 内交错分配 owner。以 EP16 的反向 X 重传为例，每个来源有两个核负责，交错后同一来源在对端 8 卡的 16 个负责核中有 4 个使用窄平面 QP。该比例假定 24:8 建链且各核行数均衡。提交和完成确认使用同一 QP。
- 前向 UDMA Dispatch 在 EP ≥ 16、每机 8 rank、完整节点、32 个任务组且当前 Wave 行数为 256 的整数倍时，按 Wave 轮转 GET 的逻辑分工，物理 QP 绑定保持不变。
- 反向 UDMA Combine 在所有支持的 EP 规模下，对超过 256 行的普通专家按 rank 错开 dX 的首发块，交替发送前后半段。命中热专家专用调度的专家继续按原顺序发送。此项不要求每机 8 rank、32 个 AIC 或特定的 Gate/Up 保存模式。

在 `flexbal_train`、`w8a8_train` 和 `full` 中，路由 `gmm1_save_type` 与共享 `shared_gmm1_save_type` 独立配置，可选 `"bf16"`、`"mxfp8"`、`"none"`，均可与算子内 X 重传组合。两路默认保存 BF16，传 Python `None` 也取默认值。要复现旧版的路由压缩保存，请显式传 `gmm1_save_type="mxfp8"`。字符串 `"none"` 对应反向重算，需要可用的前向 W1。原来的 `save_shared_gate_up=False` 仍表示共享重算。W8A8 路由使用 BF16 保存时保留 Wave 调度，直接读取两个原值平面。

调用 `fp8_fp4_mega_moe` 时，`activation_clamp=None` 或 0 关闭截断。正阈值 L 在 SwiGLU 前将 Gate 限制在上界 L、Up 限制在 [-L,L]。反向只有原值严格越界时清零该分量的梯度。BF16 保存原值，MXFP8 保存数据、scale 及开启裁剪时的三个越界位图。精度测试分别指定 `--save-gmm1-output`、`--shared-gmm1-save-type` 和 `--swiglu-limit`，参考路径按对应保存格式计算梯度。

若框架接管共享专家，按以下接口处理每次调用的阈值。

- `buf.shared_forward(x, sw1, sw2, save, limit)` 返回等待函数，调用后取得 `(shared_y, gate_up)`。阈值也支持仅按关键字传参的 `*, limit`。建议将带默认值的阈值参数命名为 `limit`，避免与闭包捕获的其他默认参数混淆。函数内应用传入的 FP32 阈值，传入 0 时关闭截断。保存时返回截断前的 BF16 张量 `[2, M, F_shared]`，不保存时可返回 `None`。仅当关闭截断时可沿用四参数回调。
- `buf.shared_backward(x, sw1, sw2, gate_up, dy, limit)` 返回等待函数，调用后取得 `(dx, dw1, dw2)`。重算时 `gate_up=None`。若选择共享 MXFP8，回调收到已解码的值。开启截断时适配层用 FP32 边界值保留界内梯度，用带符号无穷指示原始越界，回调必须先按 `limit` 截断再做激活。框架回调的格式转换会额外执行张量操作。原生融合路径直接在设备核内保存和解码。

框架接管时，应在对应 microbatch 的前向前设置回调。共享反向回调接收 `(x, sw1, sw2, gate_up, dy, limit)`，返回一个无参等待函数，取出 `(shared_dx, shared_dw1, shared_dw2)`。X 重建回调是无参函数，可返回 `(x_bf16, p)`、`(x_h, scale_h, p)` 或 `(x_h, scale_h, x_token, scale_token, p)`。`dispatch_bf16=True` 时应返回 BF16 原值或带 token 向操作数的五元组。五元组在保存路由 Gate/Up 时允许两项 H 向输入都为 `None`。重建行序按本地专家、源 rank、源 token／TopK slot 排列，`p` 保持前向 dtype。异步回调在交付结果前应把等待事件排到消费流上。

## 路由权重与 `prepared_weights`

如果框架已有 AllGather 后的量化权重，或需要同时支持 Canonical 与 Megatron，先看[两种权重布局接入方案](w8a8-weight-layout-adaptation.md)。其中列出了单向和双向数据所需的转置、共享 Gate/Up 的拼拆轴与 dW 回传方式。

| 输入 | 框架怎么传 | 用途 |
| --- | --- | --- |
| 路由权重位置参数 `w1/w2` | 省略 `prepared_weights` 时传连续 BF16 原权重。使用 `prepared_weights` 时可传 BF16 或 FP32 原权重，也可由框架传同形占位 Tensor 并接管路由 dW。 | 提供 autograd 输入，并确定 dW 的形状和布局。 |
| 路由预量化权重 `prepared_weights` | 传 `prepare_w8a8_weights(w1, w2, weight_quant="2d")` 的结果，或传框架包装好的两份对象。 | 每份对象携带正向和 dgrad 两个布局的 MXFP8 数据与 E8M0 scale，以及准备流和就绪事件。 |
| 共享权重 `sw1/sw2` | 默认传连续 BF16 原权重 `[1, 2F_shared, H]` 和 `[1, H, F_shared]`。传 `prepared_shared_weights` 时也接受 `[1, H, 2F_shared]` 和 `[1, F_shared, H]`，可使用 BF16 或 FP32 原权重或同形占位 Tensor。 | 提供共享权重的 autograd 输入，决定共享 dW 的布局。 |

传入 `prepared_weights=(prep_w1, prep_w2)` 时，路由计算读取这两份 MXFP8 操作数。位置参数对应同一层、同一版本的主权重或同形占位 Tensor。路由和共享可独立选择主权重布局。四个 dW 分别跟随各自的位置参数，包括 `weight_grad_out` 直写缓冲。prepared 中两对数据的存放顺序不决定 dW 的形状。

### 框架用 DeepEP 准备 MXFP8

优化器更新后执行 `prepared = prepare_w8a8_weights(w1, w2, weight_quant="2d")`。其后每个 microbatch 都将原参数 `w1/w2` 与这对 `prepared` 对象一起传给前向，直到下次权重更新。

可直接传连续的标准布局或 Megatron 布局。默认 `phase="both"` 对每个专家做一次块量化，将原方向和转置方向分别写入连续缓冲。转置视图本身不复制数据，写入另一方向的 FP8 值和 scale 时有搬运成本。只准备前向时，Megatron 源矩阵需要转置写入。只准备反向时，标准源矩阵需要转置写入。框架无需先对整份 BF16 权重做 `.transpose(-1, -2).contiguous()`。已有双向量化对时，可跳过这一步，按下文直接包装。

每份对象都有 `forward_pair=(数据, scale)` 和 `dgrad_pair=(数据, scale)`。前向读前者，反向用后者计算 `dX` 和 `dHp`。使用 `gmm1_save_type="none"` 时，反向重算 GMM1 还会读取 `prep_w1.forward_pair`。以标准权重布局为例：

| 对象 | `forward_pair` 的 MXFP8 数据 | `dgrad_pair` 的 MXFP8 数据 |
| --- | --- | --- |
| `prep_w1` | `[E_local, 2F, H]` | `[E_local, H, 2F]` |
| `prep_w2` | `[E_local, H, F]` | `[E_local, F, H]` |

两套数据各自配 E8M0 scale。对任一方向的数据形状 `[E_local, N, K]`，该方向的 scale 布局为 `[E_local, N, K/64, 2]`。这里的 `K` 是该方向 GEMM 的归约维。默认 `weight_quant="2d"` 从 BF16 数值做 `32×32` 块量化，正向和转置方向使用同一份 FP8 数值，scale 随布局重新排列。`"1d"` 分别沿两个方向的归约维量化。

### 框架已有自己量化的 MXFP8

每个权重可按上表交付，也可按 Megatron 源矩阵优先的顺序交付。后一种顺序先放 W1 `[E_local,H,2F]`、W2 `[E_local,F,H]` 各自的量化对，第二个槽放相反方向。每对数据 `[E_local,N,K]` 均为连续 E4M3，随附按其最后一维展开的连续 E8M0 scale `[E_local,N,K/64,2]`。W1、W2 必须采用同一种顺序。算子联合检查两个矩阵，按引用交换完整的 `(q, scale)` 对，保留生产流和就绪事件。即使 H = 2F，也能通过 W2 区分 W1 的方向。

框架只有一个方向的 **32×32 块量化** 结果时，可以在生产流上按下面的方式准备一次，然后在同一权重版本的各 microbatch 间复用。它保留输入矩阵，将 FP8 值转置一次并按块重排 scale。不要把沿单轴独立量化的 1D 数据交给这个入口，1D 的反方向必须单独量化。

```python
from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight

prepared = (
    PreparedW8A8Weight.from_block_mx(w1_q, w1_scale),
    PreparedW8A8Weight.from_block_mx(w2_q, w2_scale),
)
```

当前公开的 `prepare_w8a8_weights` 从浮点权重生成这两套布局。下面的框架自量化示例直接使用版本内的 `PreparedW8A8Weight` 封装已有数据。四对操作数在同一个 `weight_stream` 上准备好后记录 `ready`，MegaMoE 在不同流消费时会等这个事件。每个权重版本包装一次，同版本的 microbatch 可以复用。

示例沿用下节的 `buf`、`x`、`ids`、`p` 和共享权重 `sw1/sw2`，使用标准路由布局，由框架通过 `weight_grad_out` 接管路由 dW。`w1_main_grad` 和 `w2_main_grad` 是框架为两个路由参数提供的同形 FP32 累加缓冲区，在梯度累积开始前清零。

```python
import torch
from deep_ep_experimental.megamoe import fp8_fp4_mega_moe
from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight

# 每个权重版本执行一次。四对 (q, scale) 的写入已提交到 weight_stream。
ready = weight_stream.record_event()
prepared = (
    PreparedW8A8Weight(w1_forward_pair, w1_dgrad_pair, weight_stream, ready),
    PreparedW8A8Weight(w2_forward_pair, w2_dgrad_pair, weight_stream, ready),
)

# 占位 Tensor 有标准形状，每个只占一个 BF16 元素的存储。
# requires_grad 让训练调用保留 autograd 边，即使本次 x/p 均不求导。
def weight_placeholder(forward_pair):
    q, _ = forward_pair
    scalar = torch.empty((), dtype=torch.bfloat16, device=q.device)
    return scalar.expand(q.shape).requires_grad_()


w1 = weight_placeholder(w1_forward_pair)  # [E_local, 2F, H]
w2 = weight_placeholder(w2_forward_pair)  # [E_local, H, F]

# 每个 microbatch 执行以下前反向。两个路由 dW 缓冲各自独立。
buf.topk_idx = ids
buf.topk_weights = p
y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
dw1 = torch.empty(w1.shape, dtype=torch.float32, device=w1.device)
dw2 = torch.empty(w2.shape, dtype=torch.float32, device=w2.device)

fp8_fp4_mega_moe(
    y, w1, w2, buf, sw1, sw2,
    x=x,
    prepared_weights=prepared,
    weight_grad_out=(dw1, dw2),
)

# dy 是上游的 BF16 梯度。在完整训练图里由 loss.backward() 触发该反向。
y.backward(dy)

# 在同一流取出 dW，累加到框架对应路由参数的梯度缓冲。
with torch.no_grad():
    w1_main_grad.add_(dw1)
    w2_main_grad.add_(dw2)
```

有 `prepared_weights` 时，路由前向、dgrad 和 GMM1 重算都读取 MXFP8 数据。`w1/w2` 只提供训练图的输入和权重元数据。当前训练入口要求传入这两个位置参数。显式传了 `weight_grad_out` 后，backward 覆盖写 `dw1/dw2`，并继续沿 autograd 返回 `dX/dP`。框架从缓冲取出 dW，按对应参数交给后续梯度归约和优化器。跨流读取时先等待写入完成。本例共享权重 `sw1/sw2` 传真实 BF16 参数，两项 `weight_grad_out` 只接管路由 dW。

如果框架走普通 autograd 梯度返回，可以省略 `weight_grad_out`，从独立占位叶子的 `.grad` 或 hook 接走 dW，再显式交给对应的模型参数。占位叶子的梯度跟随叶子 dtype。需要原始 FP32 dW 时使用上面的显式输出缓冲。

此示例按当前分支源码整理，框架自量化加占位输入的完整链路尚未在 NPU 联跑。

路由权重支持标准布局 `[E_local, 2F, H]` / `[E_local, H, F]`，也支持 Megatron 布局 `[E_local, H, 2F]` / `[E_local, F, H]`。W1 的输出通道按 Gate、Up 排列，`E_local = E_global / EP`。

## 框架已持有原始 MXFP8 数据和 scale 时

用公开入口 `prepare_quantized_w8a8_weights` 按阶段成组传 W1、W2。框架不需导入私有类型、手设 `forward_row_major` 或记录 DeepEP 的就绪事件。保留原有 BF16 量化入口和已包装操作数接口。

每份参数为连续的 `(data, scale)`，同设备，分别为 `torch.float8_e4m3fn` 和 `torch.float8_e8m0fnu`。逻辑矩阵 `[E,R,C]` 的行向 scale 为 `[E,R,C/64,2]`，列向为 `[E,R/64,C,2]`。H、F 须为 64 的正整数倍，实际执行还需满足算子 shape 约束。F 在各组中分别取该组的中间宽度。

| expert_kind | W1 data | W2 data | forward | backward 或 backward_recompute |
|---|---|---|---|---|
| routed | [E_local,H,2F] | [E_local,F,H] | col_data、col_scale | row_data、row_scale |
| shared | [1,2F,H] | [1,H,F] | row_data、row_scale | col_data、col_scale |

方向表示量化轴，数据维度顺序保持表中所示。即使 H=2F，也不能据方阵形状猜测是否转置。重算时相应组还要传同一参数版本的前向 W1，不用前向 W2。两组可独立选择是否重算。

```python
from deep_ep_experimental.megamoe import fp8_fp4_mega_moe, prepare_quantized_w8a8_weights

def pack(kind, phase, w1, w2):
    def planes(w, column):
        return (w.col_data, w.col_scale) if column else (w.row_data, w.row_scale)

    fwd_column = kind == "routed"
    column = fwd_column if phase == "forward" else not fwd_column
    return prepare_quantized_w8a8_weights(
        planes(w1, column), planes(w2, column), expert_kind=kind, phase=phase,
        forward_w1=planes(w1, fwd_column) if phase == "backward_recompute" else None,
    )

def supply_backward():
    # acquire_backward 由框架实现，返回本层、同版本的反向权重。
    r1, r2, s1, s2 = acquire_backward()
    def phase(save):
        return "backward_recompute" if save == "none" else "backward"
    return (pack("routed", phase(buf.gmm1_save_type), r1, r2),
            pack("shared", phase(buf.shared_gmm1_save_type), s1, s2))

fp8_fp4_mega_moe(
    y, w1, w2, buf, sw1, sw2, x=x,
    prepared_weights=pack("routed", "forward", routed1, routed2),
    prepared_shared_weights=pack("shared", "forward", shared1, shared2),
    backward_weights_provider=supply_backward, weight_grad_dtype=torch.float32,
    weight_grad_out=(dw1, dw2, dsw1, dsw2),
)
```

在实际生产流上调用 `pack`，先让该流看到 AllGather 完成。DeepEP 记录组就绪事件并在消费流等待。框架负责保证参数版本和底层存储在消费期间不被原地覆盖。每个前向图的回调应绑定自己的层和版本。FlexBal 可把未注册的路由平面分阶段放入单槽，物理路径重算会保留该次前向的物理 W1。构造接口的零拷贝不包括后续对称内存暂存和副本搬运。

路由两阶段和共享前向借用输入。共享反向直接从原始列布局把 W1 按 Gate、Up 分组后各转置到最终连续平面，data 为 `[2H,F]`，scale 为 `[2H,F/32]`。W2 按内核要求转置一次。调用方不要提前转置或拼接。旧接口可以直接接收框架已经转置好的布局，两种接口继续并存。

设备回归入口为 [run_quantized_weights.py](../tests/w8a8/run_quantized_weights.py)。安装待测 wheel、配置 HCCL 和 SHMEM 后，用 torchrun 启动 8、16 或 32 个进程并传入 `--routes <冻结路由.npy> --output <报告.json>`，路由形状支持 `[EP,4096,8]` 和 `[EP,8192,8]`。4K/8K 对照保持相同版本、同一批路由和同机条件，每个 kernel 之间保留 2 ms 间隔。同流和跨流分别对比原接口，保留逐 rank 的八项结果、ATen 拷贝形状和完整调用 Event。

## 框架自量化共享专家（已有包装对象）

融合共享前反向使用 `shared_precision="mxfp8"`。共享 W1/W2 与路由权重支持相同的两种顺序，其中 `E_local=1`，`F=F_shared`。每个方向提供 E4M3 数据、E8M0 scale、生产流和就绪事件。`prepare_shared_w8a8_weights` 直接沿用已转置的共享 W1 dgrad 及对应 scale，每个参数版本准备一次。

沿用路由示例中的 `weight_placeholder` 和 `PreparedW8A8Weight`。下面的 `shared_w1_mx` 和 `shared_w2_mx` 是框架包好的两份共享操作数，`dsw1/dsw2` 是分别与 `sw1/sw2` 同形的连续 FP32 输出缓冲。

```python
from deep_ep_experimental.megamoe import prepare_shared_w8a8_weights

prepared_shared = prepare_shared_w8a8_weights(shared_w1_mx, shared_w2_mx)
sw1 = weight_placeholder(shared_w1_mx.forward_pair)
sw2 = weight_placeholder(shared_w2_mx.forward_pair)

fp8_fp4_mega_moe(
    y, w1, w2, buf, sw1, sw2,
    x=x,
    prepared_weights=prepared,
    prepared_shared_weights=prepared_shared,
    weight_grad_out=(dw1, dw2, dsw1, dsw2),
)
```

反向完成后，框架从 `dsw1/dsw2` 取出共享 dW，并按对应参数接入梯度累加、归约和优化器。共享 Gate/Up 重算时复用预量化的正向 W1。`prepared_shared_weights` 用于算子内融合共享，外部共享回调沿用各自的输入契约。

W8A8 训练内置的路由和共享权重均默认按 `32×32` 块量化。激活、激活梯度等操作数仍沿各自 GEMM 的归约维分组。

框架也可以传独立量化的两方向权重。以原始权重 `W[N,K]` 为坐标，前向使用 `1×32` 分组，dgrad 使用 `32×1` 分组。dgrad 的值要按 `W.T[K,N]` 的顺序存放，对应 scale 的形状为 `[E_local, K, N/64, 2]`。这样两个方向都沿各自 GEMM 的 K 维每 32 个元素共用一个 scale，现有接口可以直接消费。只有原始 W 的 `32×1` 结果时，还需从源权重准备前向需要的 `1×32` 结果，或由框架改用 `32×32` 块量化派生两向布局。

## 反向由框架重新提供量化权重

如果框架在前向结束后释放聚合权重，到反向再获取同一版本的权重，可以给每次 `fp8_fp4_mega_moe` 调用传入 `backward_weights_provider`。这时 MegaMoE 不在前向计算图中保存预量化的路由或共享权重及其 scale。省略回调时，原来的调用方式仍然有效，autograd 会保存反向需要的操作数。

回调无参数，每次反向执行时调用一次，返回 `(routed, shared)`。两项分别对应前向的 `prepared_weights` 和 `prepared_shared_weights`，前向没传的那一项填 `None`。框架只给路由专家做预量化时，返回 `((w1_mx, w2_mx), None)`。

| 阶段 | 路由专家 | 融合共享专家 |
| --- | --- | --- |
| 前向 | W1、W2 的 `forward_pair`，可将两个 `dgrad_pair` 均置为 `None` | 可用两个仅有正向布局的权重调用 `prepare_shared_w8a8_weights` |
| 反向 | W1、W2 的 `dgrad_pair`，仅在 `gmm1_save_type="none"` 时还需 W1 的 `forward_pair` | 调用 `prepare_shared_w8a8_weights` 时提供两份 `dgrad_pair`，仅在重算共享 Gate/Up 时还需 W1 的 `forward_pair` |

表中按标准顺序列出了要提供的方向。框架自行构造 `PreparedW8A8Weight` 时，可将当前阶段不使用的方向设为 `None`。按 Megatron 源矩阵优先交付时，两个槽位同时交换，包括空槽位。仅提供一份沿 H 量化的 W1 并不能替代沿 2F 量化的 dgrad 操作数。现有双向权重对象也可以直接传给回调。

如果使用 DeepEP 的 `prepare_w8a8_weights` 打包，可按阶段只分配需要的权重布局，避免先生成两套再丢弃一套。默认 `phase="both"` 保持原有双向打包行为。以下示例中的四个输入是框架在当前阶段提供的真实浮点权重。路由和共享专家分别按各自的 Gate/Up 重算策略选择阶段。

```python
def pack_for_phase(w1, w2, sw1, sw2, *, backward, recompute, recompute_shared):
    def phase(need_w1):
        if not backward:
            return "forward"
        return "backward_recompute" if need_w1 else "backward"

    routed = prepare_w8a8_weights(w1, w2, phase=phase(recompute))
    shared = prepare_w8a8_weights(sw1, sw2, phase=phase(recompute_shared))
    return routed, prepare_shared_w8a8_weights(*shared)
```

在 2D 模式下，反向仍从相同的块量化结果转置 FP8 数据并重排 scale。1D 模式只执行本阶段所需方向的量化。框架已经持有量化数据时，直接按上表交付即可。

下面示例针对框架外层自定义 autograd 函数。每个 microbatch 的 `ctx` 独立持有一个空列表，框架在反向将本次聚合得到的操作数放入列表。内层反向通过 `pop` 取走操作数。示例中的 `acquire_backward_weights` 由框架实现，`ctx.weight_key` 标识层和权重版本。

```python
# 外层 forward，在启用梯度的内层计算图中执行
ctx.weight_key = weight_key
ctx.pending_weights = []
with torch.enable_grad():
    fp8_fp4_mega_moe(
        y, w1, w2, buf, sw1, sw2, x=x,
        prepared_weights=prepared,
        prepared_shared_weights=prepared_shared,
        backward_weights_provider=ctx.pending_weights.pop,
    )
ctx.save_for_backward(y, *grad_inputs)

# 外层 backward，grad_inputs 为需要求导的内层输入
y, *grad_inputs = ctx.saved_tensors
ctx.pending_weights.append(acquire_backward_weights(ctx.weight_key))
try:
    grads = torch.autograd.grad(y, grad_inputs, dy)
finally:
    ctx.pending_weights.clear()
```

也可直接传按需获取权重的无参函数。避免在回调闭包中捕获前向的量化张量，避免多个 microbatch 共用同一个可变权重槽。框架负责保证权重版本一致，并在生产流上记录 `ready`，跨流使用时 MegaMoE 会等待该事件。`weight_grad_out`、X 重传和 Gate/Up 保存策略保持原有语义。

### FlexBal 单槽对称权重安全复用（防 OOM）

`flexbal=True` 时，`SymmBuffer` 默认分配 `symmetric_weight_layers=1` 个对称权重槽位。若直接对多层 MoE 重复写入槽 `0` 而不配合 `backward_weights_provider`，后续层会覆盖仍在等待反向的先前层 `dgrad` 权重。现支持两条互补接入方式安全复用单槽（`symmetric_weight_layers=1`）：

1. **路线 B（推荐：框架已有普通 NPU 显存 `prepared_weights`）—— 零重算量化、自动单槽 D2D 搬运**：
   - 框架侧无需重新调 `prepare_w8a8_weights`，直接把已量化在普通 NPU 显存里的 `prepared_weights`（以及可选的 `prepared_shared_weights`）传入 `fp8_fp4_mega_moe(..., prepared_weights=..., backward_weights_provider=...)`。
   - 前向仅自动将当层 `forward_pair`（单向）纯 D2D `copy_` 进 SHMEM 槽 `0`，不保存任何普通显存权重或 `dgrad_pair` 到 autograd `ctx`；反向先在**持有 `buf._lock` 之前**调用 `backward_weights_provider()` 取回普通显存或已注册的 `dgrad_pair`，若是普通显存则仅将当层 `dgrad_pair`（单向）自动 D2D `copy_` 进槽 `0` 并执行反向。
   - 进阶零暴露优化：若想进一步把这 ~0.1 ms 的 D2D 拷贝完全隐藏在层间 Attention 后面，框架可在异步预取流上调用 `register_w8a8_weights(prepared_weights, sym_buffer=buf, symmetric_layer=slot)`（不依赖主计算流的 `use_caller_stream()` 全局串行，支持单槽与 Attention 重叠或 `symmetric_weight_layers=2` 双槽 Ping-Pong）。
2. **路线 A（由 DeepEP 现场量化入槽）**：
   - 前向调用 `prepare_w8a8_weights(w1, w2, weight_quant="2d", phase="forward", sym_buffer=buf, symmetric_layer=0, shared_weights=...)`，反向在 `backward_weights_provider` 回调内（此时未持 `buf._lock`）调用 `prepare_w8a8_weights(..., phase="backward"|"backward_recompute", sym_buffer=buf, symmetric_layer=0, ...)`。`prepare_w8a8_weights` 同样不再阻塞于无关流，仅等待目标槽位上一轮消费完成事件后覆写。
3. **安全防呆**：
   - 训练态下若传普通 NPU 显存权重却省略 `backward_weights_provider`，或传入已注册单槽权重的快照在反向前被另一层覆盖，都会立即抛出 `ValueError`，防止静默精度损坏；启用 `gmm1_save_type="none"` 重算路由 Gate/Up 时，前向保留物理 `W1` 也不再连带钉住未使用的 `W2` 临时缓冲区。

> 注意：若框架在同一时刻多流并发准备不同层的权重，请配合 `backward_weights_provider` 进行按需覆写，或将 `symmetric_weight_layers` 设为 `2`（Ping-Pong 双槽）并分别传入 `symmetric_layer=0/1`。完整框架侧适配清单、代码示例与验证步骤见 [flexbal-weight-slot-reuse-framework-guide.md](./flexbal-weight-slot-reuse-framework-guide.md)。

## Native 框架调用示例

此例不启用 FlexBal。需要设备端比例规划和分阶段权重注册时，参照 [EP32 整网接入](flexbal-train-ep32-fp32.md)及 [P50 回放](../scripts/p50/worker.py)。下面配置一个本地共享专家，保存路由和共享 Gate/Up，并在反向由算子重传 X。

```python
import torch
from deep_ep_experimental.megamoe import (
    SymmBuffer,
    fp8_fp4_mega_moe,
    prepare_w8a8_weights,
)

# 每个 EP rank 用一致的配置创建 buffer。ep_group 是已初始化的 EP 组。
buf = SymmBuffer(
    ep_group,
    num_experts=E_global,
    num_max_tokens_per_rank=max_tokens_per_rank,
    num_topk=K,
    hidden=H,
    intermediate_hidden=F,
    mma_type="fp8xfp8",
    need_grad=True,
    num_shared_experts=1,
    shared_precision="mxfp8",
    shared_gmm1_save_type="bf16",
    gmm1_save_type="bf16",
    save_dispatched_x=False,
)

# 每个权重版本准备一次。w1/w2 保持为框架原参数。
prepared = prepare_w8a8_weights(w1, w2, weight_quant="2d")

# 每个 microbatch 绑定路由输入和输出。
buf.topk_idx = ids        # 连续 int32 [B, K]，元素为全局专家 ID
buf.topk_weights = p     # 连续 BF16 或 FP32 [B, K]
y = torch.empty((x.shape[0], H), device=x.device, dtype=torch.bfloat16)

fp8_fp4_mega_moe(
    y, w1, w2, buf, sw1, sw2,
    x=x,                 # 连续 BF16 [B, H]
    prepared_weights=prepared,
)
```

- `x` 也可绑定到 `buf.x`，随后省略 `x=`。同一次调用的所有张量都应位于 buffer 所在的 NPU。`y` 使用独立的新输出存储，接口原地写入并返回 `None`。
- `ranks_per_node` 默认是 `8`。不同的等量、按节点连续编号布局可显式传入实际值。`max_recv_tokens` 可省略以使用自动容量，也可按最忙专家卡的接收行数显式指定。
- `cumulative_local_expert_recv_stats` 可选，接收一个 int32 `[E_local]` 张量，并按调用累加专家接收计数。`activation_clamp` 可选，默认无裁剪。`recipe=(1, 1, 32)`、`activation="swiglu"` 和 `fast_math=True` 使用默认值。
- 原生 dW 默认 FP32。框架要直接获取时，在前向传 `weight_grad_out=(dw1, dw2)`，融合共享反向时也可传四项 `(dw1, dw2, dsw1, dsw2)`。每项与对应权重同形、同设备，连续且互不重叠。反向覆盖写这些缓冲，对应参数的 autograd 梯度由框架从缓冲取用。省略 `weight_grad_out` 时，按普通 autograd 路径取梯度，`.grad` 跟随参数 dtype。也可用 `weight_grad_dtype=torch.bfloat16` 显式选择原生 BF16 写回。

## 源码入口

- [SymmBuffer 构造及默认值](https://github.com/xixing-321/DeepEP/blob/1d9941ad94491b54700efcc9b9ead0f09bc214f8/experiments/megamoe/python/deep_ep_experimental/megamoe/api.py#L118)
- [权重准备函数和公开前向签名](https://github.com/xixing-321/DeepEP/blob/1d9941ad94491b54700efcc9b9ead0f09bc214f8/experiments/megamoe/python/deep_ep_experimental/megamoe/api.py#L1192)
- [W8A8 autograd 的共享专家和重传选路](https://github.com/xixing-321/DeepEP/blob/1d9941ad94491b54700efcc9b9ead0f09bc214f8/experiments/megamoe/python/deep_ep_experimental/megamoe/_w8a8.py#L307)
