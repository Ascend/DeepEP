# LatentMegaMoE 量化推理接口

[Python API](docs/python_api.md) · [调用方式](docs/python_api.md#call) · [必选参数](docs/python_api.md#required) · [可选参数](docs/python_api.md#optional) · [双卡示例](docs/python_api.md#examples)

`fp8_fp4_latent_mega_moe` 从 Buffer 读取 TopK 路由。路由分支先降维，再执行专家计算和归并，按需执行 RMSNorm 后升维。共享专家直接使用原始输入，输出在升维后相加。函数将结果写入 `y` 并返回 `None`。

## 精度选择

同一入口通过 `sym_buffer.mma_type` 选择路由精度。升降维固定为 A8W8。两份投影参数均为 `(weight, scale)`，分别使用 E4M3 和 E8M0，沿 K 轴每 32 个元素共用一个 scale。[共享专家](docs/python_api.md#shared) 按两层权重和 scale 独立选择 A8W8 或 A8W4。

| 场景 | `mma_type` | GMM1 | GMM2 |
|---|---|---|---|
| A8W4 | `"fp8xfp4"` | A8W4 | A8W4 |
| A4W4 | `"fp4xfp4"` | A4W4 | A4W4 |

A4W4 使用 MTE。创建 Buffer 时指定 `mma_type="fp4xfp4"`，准备权重时指定 `layout="mxfp4"`。两层权重都需要保留连续 ND 布局，无法直接使用 A8W4 的 NZ 或分块权重。详见[两层张量布局](docs/python_api.md#weights)。

## 最小调用

以下示例假设已准备好路由和两层量化权重，且未配置共享专家。所有必选参数按关键字传入。

```python
from deep_ep_experimental.latent_megamoe import fp8_fp4_latent_mega_moe

fp8_fp4_latent_mega_moe(
    y=y,
    x=x,
    l1_weights=l1_weights,
    l2_weights=l2_weights,
    routed_expert_down_proj=down_proj,
    routed_expert_up_proj=up_proj,
    sym_buffer=sym_buffer,
)
```

配置了共享专家时需成对提供两层共享权重。传入 `routed_expert_norm` 可启用 RMSNorm。完整参数类型、形状及默认值见[参数说明](docs/python_api.md#arguments)。

## 共享专家执行路径

共享专家直接读取原始 H 维输入。启用投影融合、关闭变长 token 和量化前路由加权，且采用 1 或 2 个 A8W8 共享专家时，A4W4 的 `mte_mxfp4` 和 A8W4 的 `mte_optimized` 路径均支持共享 FFN 融合。两条路径都允许共享中间宽度 J 与路由中间宽度 I 不同。其他受支持的组合独立计算共享 FFN。

调用后查看 `sym_buffer.last_shared_fused` 确认共享 FFN 是否进入主 kernel。即使该值为 `False`，只要 `sym_buffer.last_projection_fused` 为 `True`，启用共享专家时仍可在升维阶段完成 AddShared。详见[共享专家融合与回退](docs/python_api.md#shared-fusion)。

## 投影精度

降维和升维只接受冻结的 MXFP8 权重对，[投影格式和示例](docs/python_api.md#projections) 对融合和串联路径均适用。当前仅支持推理。路由精度限 A4W4、A8W4，共享专家支持 A8W8、A8W4。

## 量化精度验证

从仓库根目录执行，使用包含当前 common 模块的安装包。以下示例在两张 Ascend 950 上验证 A4W4。第一条命令可选，可提前在 CPU 上生成每个 rank 的全量标杆。第二条命令会校验并复用已有缓存，缺少时自动生成。

```bash
python experiments/latent_megamoe/tests/latent_golden.py --mode w4a4 --ep-size 2

DEEPEP_MEGAMOE_BACKEND=mte torchrun --standalone --nproc-per-node=2 \
    experiments/latent_megamoe/tests/verify_ep.py --mode w4a4 --check-fusion \
    --output-dir benchmark-runs/latent/w4a4
```

- 两条命令的精度、形状和路由参数应保持一致。`--mode w4a8` 验证 A8W4。添加 `--full-width --batch 5 --local-experts 2 --topk 4` 可验证 H=7168、D=3584、I=3072。
- 默认 `--routing latent` 保留原有合成用例。可选择 `balanced`、`random` 或 `skewed` 复用 MegaMoE 的路由生成逻辑，`random` 包含负路由权重。
- `--golden-dir` 默认为 `benchmark-golden/latent`。缓存键包含参考实现摘要、精度、模型形状、EP、批量、路由、归一化和激活配置。缓存损坏时验证失败，检查并移除对应文件后重新生成。
- 全部 rank 的结果由 rank 0 写入 `--output-dir` 下的 `accuracy.json`，未指定时使用 `benchmark-runs/latent/<运行 ID>`。使用不同的输出目录保留多次运行结果。

### Kimi 尺寸的 EP8 精度回归

使用当前源码构建的 LatentMegaMoE 扩展，在空闲的单机 8 卡 Ascend 950 环境，从仓库根目录执行以下命令。脚本用支持 C++17 和 OpenMP 的 `g++` 编译 CPU 标杆，可通过 `CXX` 指定编译器。

```bash
bash experiments/latent_megamoe/tests/verify_kimi_ep8.sh
```

每个 rank 分别输入 700 和 8192 个 token。两组路由精度 A4W4、A8W4 使用相同的合成输入和 TopK 16 路由，全局 576 个专家，每卡 72 个。H=4352，D=2048，路由和两个 A8W8 共享专家的中间宽度均为 2048，使用 SwiGLU、RMSNorm 和 MXFP8 升降维。

每组检查全量 CPU 标杆、两次专家计数和升降维融合前后的一致性。A4W4 使用 MXFP4 ND 路由权重。两种模式均要求共享 FFN 融合。四份 `accuracy.json` 保存在输出目录的 `w4a4_700`、`w4a4_8192`、`w4a8_700`、`w4a8_8192` 下。可用首个参数指定新的输出目录。任一组失败时脚本返回非零退出码。

输出目录的 `summary.csv` 汇总各组通过的 rank 数、专家计数、共享融合状态、超限 token 数和各 rank 的最大误差。`--diagnose` 将超过最大混合误差限制或包含非有限值的 token 序号写入各 rank 的 `outlier_tokens`。对这些 token 再做独立降维检查，`outliers_with_down_requant_diff` 记录降维后重新量化存在差异的子集。诊断结果不参与标杆生成或验收。

### 对照 Kimi K3.2

[verify_kimi.py](tests/verify_kimi.py) 直接调用 [Kimi 的量化参考函数](https://github.com/goodStudentA/vllm-ascend-k32/blob/68498a762ec2c14ed1933f454f6caf1cacfc16ea/csrc/kernels/kimi_k32_flash/moe/bench_unified_1op_moe.py#L184-L328)。将 `KIMI_ROOT` 指向该提交的本地仓库，使用两张 A5 和已安装的 DeepEP 扩展。

```bash
PYTHONPATH="$KIMI_ROOT/csrc/kernels/kimi_k32_flash/moe:$PYTHONPATH" \
    DEEPEP_MEGAMOE_BACKEND=mte torchrun --standalone --nproc-per-node=2 \
    experiments/latent_megamoe/tests/verify_kimi.py
```

测试使用合成参数和 Kimi 的 H、D、I、J、TopK，专家数缩为 20。每个 rank 独立计算完整参考结果，DeepEP 在两个 rank 间划分专家。检查降维、升维和专家计数，并报告改变路由权重乘法位置前后的相对 RMSE。Kimi 在第二次 MXFP4 量化前加权，DeepEP 的 A4W4 在 GMM2 后加权。因此投影检查通过不能证明两个算子端到端等价。

### 576 专家 Prefill

[EP8 验证和 EP32 启动说明](docs/prefill.md) 覆盖每 rank 160、400、560、8192、16384、32768 个 token。测试在每个 rank 上比较融合和串联实现的全部输出，并独立计算该 rank 应收到的专家计数。

### 验证共享 FFN 融合

以下双卡用例采用 A8W4 路由、两个 A8W8 共享专家和 B=257。共享中间宽度默认与路由中间宽度相同。

```bash
DEEPEP_MEGAMOE_BACKEND=mte torchrun --standalone --nproc-per-node=2 \
    experiments/latent_megamoe/tests/verify_ep.py --mode w4a8 --batch 257 \
    --local-experts 3 --topk 4 --shared-experts 2 --shared-weight-bits 8 \
    --check-shared-fusion --output-dir benchmark-runs/latent/shared-fused
```

`--check-shared-fusion` 包含 `--check-fusion` 的检查，并要求每个 rank 的 `accuracy.json` 记录满足 A8W4 的 `backend == "mte_optimized"` 或 A4W4 的 `backend == "mte_mxfp4"`、`projection_fused == true` 和 `shared_fused == true`。验证 A8W4 在 B=256 的共享融合时，保留 `--check-shared-fusion`，将批量改为 256 并更换输出目录。验证独立共享 FFN 时，使用 `--legacy --check-fusion` 替代 `--check-shared-fusion`，检查 `shared_fused` 为 `false`。

### 单独验证共享专家

安装包含两个算子的扩展后，执行以下命令。测试将两个算子的路由 GMM2 权重清零，使用相同的 H 维输入和两层共享权重，逐元素比对共享结果。覆盖 B=17 和 B=257，以及 MXFP8、MXFP4 两种共享权重。

```bash
DEEPEP_MEGAMOE_BACKEND=mte torchrun --standalone --nproc-per-node=2 \
    experiments/latent_megamoe/tests/verify_shared.py
```

### 量化标杆和验收条件

[mx_dot.py](tests/mx_dot.py) 模拟本组 Ascend 950 MXFP8 输入的累加过程。每 16 个乘积按组内最大指数对齐，保留 19 位有效数字，每 32 项与 FP32 累加器对齐后相加。[mx_dot.cpp](tests/mx_dot.cpp) 为同一算法提供 CPU 并行实现。Combine 按原始 TopK 槽位依次累加，RMSNorm 按 64 路分组、相邻两两求和。缓存键包含两份实现的源码摘要，旧版本缓存不复用。

[latent_golden.py](tests/latent_golden.py) 用 NumPy 独立计算降维、两次激活量化、路由专家、归并、可选 RMSNorm、升维和共享专家相加。两次投影各自对激活做 MXFP8 量化，解码 E4M3 和 E8M0 后做 FP32 矩阵乘法，输出转为 BF16。启用 RMSNorm 时先归一化，再量化升维输入。共享专家直接读取原始输入。量化推理用例默认选择共享 A8W8，可用 `--shared-weight-bits 4/8` 选择共享权重位宽，用 `--shared-experts` 和 `--shared-intermediate` 指定数量与中间宽度。共享权重为 4 或 8 位时，标杆复用 MegaMoE 的两次 MXFP8 激活量化和专家计算。此标杆用于验证量化算子的实现，不能用于衡量相对未量化模型的精度损失。

[verify_ep.py](tests/verify_ep.py) 使用 [Latent 标杆](python/deep_ep_experimental/latent_megamoe/golden.py) 中的 `rank_report()` 汇总结果，`compare()` 与 MegaMoE 采用相同的误差判定规则。每个 rank 独立验收，任一 rank 失败则整组失败。

1. 全量输出形状匹配且数值有限。逐元素绝对误差小于 0.01 时使用绝对误差，否则按原函数使用带分母下限的相对误差。混合误差超过 0.01 的元素占比不得超过 5%，最大混合误差不得超过 0.1。相对 RMSE 仅作统计。
2. 专家接收计数初值为 7。第一次调用的增量必须等于全局路由统计中本 rank 的专家计数，第二次调用后必须严格等于 `7 + 2 * expected_counts`。
3. `--check-fusion` 额外检查投影融合与强制串联的执行状态、计数一致性及相对 RMSE 小于 0.005。该检查不能代替 CPU 标杆验收。
