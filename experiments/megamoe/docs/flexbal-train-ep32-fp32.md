# 200B EP32 FlexBal 训练接入与 P50-corr 验收

**200B 整网和 P50-corr 回放使用 `flexbal_train` + `SymmBuffer`。** 从 [`c3934e0f`](https://github.com/wanhaozhang/DeepEP/commit/c3934e0f476402eaad759479f5263f23f7632853) 起，主测策略为 `fp32_bf16_replay`。路由权重和 dP 保留 FP32，路由及共享专家的 GMM1 均保存 BF16，四份 dW 直写 FP32，SwiGLU clamp 为 10。GMM 计算和反向 X 重传仍使用 MXFP8。

| 要验证的场景 | 构建模式与入口 | 输入和权重准备 |
|---|---|---|
| 200B FlexBal EP32 | `flexbal_train`，[`p50.sh`](../scripts/p50/README.md) | 冻结的 `dev_p50_corr.npy`，设备端比例规划，槽 0 分阶段准备权重 |
| FlexBal 单层预注册对照 | [`flexbal_dev`](flexbal_train.md)，`p50.sh --train-policy single` | 两个方向一次注册，容量 78080、缩放 1，不走多层反向回调 |
| Native P2 Small EP32 | `w8a8_train`，[`run_p2small_ep32.py`](../scripts/run_p2small_ep32.py) | 连续均衡路由，容量 32768，不生成 FlexBal 副本 |
| Native P1 EP64 | `w8a8_train`，[`run_p1_ep64.sh`](../scripts/README-p1-ep64.md) | 保留历史 H7168、F2560、Top8 的均衡形状 |

本分支的两个 Native 脚本与 [`train-w8a8@5948b1c1`](https://github.com/xixing-321/DeepEP/commit/5948b1c1fb75cf8cd7a11c10d11ce6128df649c8) 的默认精度一致。复现 BF16 路由时，P2 Small 传 `--topk-weight-dtype bf16`，P1 在各节点设置 `P1_TOPK_WEIGHT_DTYPE=bf16`。P2 Small 只传 `--topk-weight-values bf16-rounded` 会先舍入再用 FP32 传递。对比性能时固定路由、专家放置和权重准备方式，分别报告 Native 与 FlexBal 的结果。

## 1. 在训练环境构建

从仓库根目录执行。省略构建模式会编译 `full`。先加载目标 CANN 环境，确认当前 Python 已装整网使用的 torch 和 torch_npu。构建脚本会在当前环境安装 wheel。先前训练使用 Python 3.11、CANN 9.2.2，本次 EP8 实验包使用 Python 3.12、CANN 9.2.1，不能将 cp312 包直接交给 cp311 训练环境。

```bash
git branch --show-current
git rev-parse HEAD
export DEEPEP_MEGAMOE_BUILD_MODE=flexbal_train
export DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON
export DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_MEGAMOE_TIMER_DETAIL=OFF
# 以下以 9.2.1 为例，换工具链请改目录。
export DEEPEP_MEGAMOE_OBJECT_CACHE="$HOME/.cache/megamoe/flexbal_train/cann-9.2.1"
PYTHON="$(command -v python)" bash experiments/megamoe/scripts/build.sh
python - <<'PY'
import sys, torch, torch_npu
from deep_ep_experimental.megamoe import build_mode, _C
print(sys.version, torch.__version__, torch_npu.__version__, _C.__file__, build_mode())
assert build_mode() == "flexbal_train" and not _C.timer_enabled and not _C.timer_detail_enabled
PY
```

在每台机器核对 wheel 哈希、导入路径和模式。日常修改保留同一源码路径和 build 目录，重复执行构建命令。对象缓存使用私有绝对路径，切换工具链时隔离目录。更多说明见[增量编译](../README.md#增量编译)。

## 2. 对齐整网调用

| 项目 | 约定 |
|---|---|
| 并行与输入 | 256 卡分成 8 个 EP32 组，每组 4 机 × 8 卡。TP1、PP1、CP8，微批 2、序列 16384，每卡 4096 token |
| 模型 | H3584、F1792、E256、Top8、每卡 8 个主专家、1 个同宽共享专家 |
| 路由 | Device MoonEP、proportional、动态副本。传 `max_recv_tokens=None`，核对自动推导为 37888 行，按分配后容量检查 |
| 权重和激活 | BF16 master，MXFP8 2D 权重。在 `SymmBuffer` 设置 `gmm1_save_type="bf16"` 和 `shared_gmm1_save_type="bf16"`，调用 `fp8_fp4_mega_moe` 时传 `activation_clamp=10.0` |
| 路由权重 | 传给 `op.topk_weights` 的张量保留原始 FP32 精度。框架只乘一次 2.5，若 router 已缩放则直接传入。核对 `dtopk_weights` 也是 FP32 |
| 梯度 | 显式传 `weight_grad_dtype=torch.float32`，`weight_grad_out` 依次给出 routed W1/W2、shared W1/W2 四个 FP32 目标。逐项检查 dtype，框架梯度累积精度不能证明算子 dW 精度 |
| 传输 | 前向 X、Y 和反向 X、dY、dX 五段 UDMA，当前外置共享反向路径的副本 W1ᵀ 用 MTE。共享计算和 X 重传融合，`save_dispatched_x=False` |

**保存和截断。** BF16 保存的是截断前的 Gate、Up。前向对 Gate 限制上界 10，对 Up 限制在 [-10, 10]。反向用保存的原值判断越界，只有严格越界的分量才清零梯度。构建模式不会替框架设置阈值，省略 `activation_clamp` 或传 0 都会关闭截断。

### 2.1 双向预注册和单槽复用分别解决什么问题

这里的权重指专家矩阵 W1（Gate、Up）和 W2（Down）。路由概率 `topk_weights`、已保存的 BF16 Gate/Up 激活和 FP32 梯度输出各自管理。

- **双向**指同一版本权重的两种计算布局。前向 GMM1、GMM2 分别读 W1、W2。反向用 W2ᵀ 算 dHp，用 W1ᵀ 算 dX。每个方向都有两份 MXFP8 数据和两份配套 scale，共 4 个路由权重平面。两方向合计 8 个。共享专家在本卡准备，不计入这 8 个平面。
- **槽**是 FlexBal 对称显存中可供其他 rank 拉取路由专家权重的一段空间。槽号与模型层号可以不同。单层预注册和多层回放都可以只分配一个槽，区别在于槽里的内容何时更新、反向权重由谁提供。

| 模式 | 前向前 | 反向开始时 | 计时影响 |
|---|---|---|---|
| FlexBal 单层预注册 | 采样前执行一次 `phase="both"`，同一个槽内放好 8 个平面 | 直接用预注册的反向布局，要求该槽仍保存本层版本 | 初次准备在采样外 |
| FlexBal 槽 0 分阶段回放 | 每次前向执行 `phase="forward"`，将本层正向 4 个平面写入槽 0 | 调用本次前向绑定的 `backward_weights_provider()`，把同一层、同一版本的反向 4 个平面放回槽 0 | 完整 Event 含两次准备，主核单独统计 |
| Native P1 和 P2 Small 专用脚本 | 采样前在本地准备两个方向，无需为远端副本注册权重 | 计算图保留反向布局，直接复用 | 准备耗时单列在 `weight_quant_ms.prepare_both_directions` |

**两层示例。** 若执行顺序为 F1 → F2 → B2 → B1，槽 0 先后存放第 1 层正向、第 2 层正向、第 2 层反向、第 1 层反向。B1 开始时槽中刚用过的是第 2 层权重。框架要为每次前向分别绑定层和参数版本，确保 B1 的回调取回第 1 层的权重。仅保存槽地址无法恢复已经被覆盖的数据。

### 2.2 让多层安全地共用槽 0

1. 共享一个 `SymmBuffer`，设置 `symmetric_weight_layers=1`。在每层前向用 `prepare_w8a8_weights(w1, w2, sym_buffer=op, symmetric_layer=0, phase="forward", shared_weights=shared)` 准备当前层，结果传入 `prepared_weights`。
2. 在同一次 `fp8_fp4_mega_moe` 调用传入 `backward_weights_provider`。反向时用该层相同版本的参数和 `phase="backward"` 准备权重。[P50 回放](../scripts/p50/worker.py)返回 `(snapshot, None)`，因为 `snapshot` 已包含共享专家操作数。第二项为 `None` 时仍会计算共享专家。
3. 框架若已缓存对应版本的 MXFP8 数据和 scale，可按[槽位复用指南](flexbal-weight-slot-reuse-framework-guide.md)将其从本地显存搬入对称槽，省去再次量化。跨流准备时要等上一次消费结束，再写槽并通知计算流。回调本身不会替框架获取已释放的参数。
4. 每次反向覆盖写入本层 `weight_grad_out`，主梯度累加由框架处理。先用两层逆序反向核对每层的 dX、dP 和四份原始 dW，再扩到全网。

**容量示例。** [槽位分配代码](../python/deep_ep_experimental/megamoe/api.py)按双向容量预留，每槽字节数为 `6 × 本卡主专家数 × H × F × 33 / 32`。200B EP32 每卡 8 个主专家，单向有效数据约 151.59 MiB，一个槽预留 303.19 MiB。若 37 层各占一个槽，仅路由权重对称区就约 10.96 GiB/卡。共用槽 0 后该区只需一个槽。以上均为按布局计算的容量，不含主权重、共享权重、激活、梯度、工作区和框架缓存。

### 2.3 Native 接口也支持分阶段准备权重

在 `train-w8a8@5948b1c1`，P1 和 P2 Small 的 [`run_training.py`](https://github.com/xixing-321/DeepEP/blob/5948b1c1fb75cf8cd7a11c10d11ce6128df649c8/experiments/megamoe/tests/w8a8/run_training.py#L302-L325) 省略 `phase`，默认 `both`。2D MXFP8 共享权重也在采样前准备。框架若要前向后释放权重，可用 [Native 分阶段接口](https://github.com/xixing-321/DeepEP/blob/5948b1c1fb75cf8cd7a11c10d11ce6128df649c8/experiments/megamoe/python/deep_ep_experimental/megamoe/api.py#L1234-L1320)，分别给出正向和反向操作数，无需 FlexBal 对称槽。若 Native 选择不保存 GMM1，反向重算还需正向 W1 和 scale，准备时使用 `phase="backward_recompute"`。本节双 BF16 保存配置无需重算。

## 3. 检查实际选路

正式训练在启动脚本中设置 `DEEPEP_MEGAMOE_LAUNCH_BARRIER=0`，清除历史 `DEEPEP_MEGAMOE_FLEXBAL_FWD_*`、`DEEPEP_MEGAMOE_FLEXBAL_BWD_*`、`DEEPEP_MEGAMOE_FLEXBAL_DISABLE` 等消融覆盖，使用自动流水策略。完成一次对应前反向后，在同一训练进程、下一次调用之前记录以下值。

```python
from deep_ep_experimental.megamoe import _C
print("pipeline", _C.flexbal_pipeline_masks())
print("forward", _C.flexbal_forward_transport_flags())
print("backward", _C.flexbal_backward_transport_flags())
```

以下是 EP32 外置共享反向操作数、非转置 dW 的**预期值**，依据[回放协议](../scripts/p50/protocol.py)和主机选路检查。实际值以对应轮次的设备记录为准。

| 200B EP32 P50 配置 | 前/反流水 mask | 前向 flags | 反向 flags |
|---|---|---:|---:|
| `9ce76a87`，`fp32_bf16_baseline` | 31 / 15 | 14839 | 2494980 |
| `c3934e0f`，`fp32_bf16_replay` | 31 / 15 | 15607 | 2208527 |
| `c3934e0f`，仅将路由 Gate/Up 改为 MXFP8 保存的布局对照 | 31 / 15 | 16119 | 2208527 |
| 当前默认 `fp32_bf16_replay`，允许全来源 dW GET | 31 / 15 | 15607 | 2732815 |

当前 200B 外置共享操作数的 FP32 dW 自动策略在旧版 2208527 上增加 `kOwnerAllPeerGet`（1 << 19）。同机与跨机副本都可通过备用 QP 请求 dW，未满足 GET 条件的块仍由 MTE 处理。该位独立于 `kOwnerDwGet`，保留原 dX 分队、W1ᵀ 和 W2ᵀ 预取策略。旧包的锁与复测方法见 [P50 控制器](../scripts/p50/README.md)。

这些值只用于核对。出现差异先查实际 wheel、环境覆盖、保存布局、权重注册和重算设置，避免强填掩码掩盖错误。

- [前向](../csrc/w8a8/flexbal/forward.cpp)可在非零 clamp 下使用完整流水。BF16 保存不需要 MXFP8 批量量化，故前向标志少了 `kFlexSaveBatch`（512）。不可强开该位。
- [反向](../csrc/w8a8/common/kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp)判断已保存 Gate/Up、外置共享 dY、Xᵀ、dYᵀ 及 scale、非转置 dW 等实际条件。满足时复用 Xᵀ 条带、dW1 提前计算、整行 dX 发送和共享 dX 合并累加。共享量化的耗时仍计入完整 Event。
- [传输策略](../csrc/w8a8/flexbal/flexbal_train_policy.hpp)启用 dP 交接与重叠，FP32 dW 按块累加、复用归主列表，保持 BF16 专用 SUM 关闭。`c3934e0f` 当时没有启用副本 dW GET，当前默认允许用备用 QP 异步归主。其他布局可能选用混合 W1ᵀ 预取和备用 QP 归主，不能要求所有 EP 使用相同标志。

## 4. 复现 EP32 P50-corr

后续性能迭代按 [P50-corr 与 VLM15-S18 双场景交接](https://github.com/wanhaozhang/DeepEP/blob/aea59ebf330a7b6dffdfca85e22b246b723fd190/experiments/megamoe/docs/flexbal-train-ep32-dual-workloads.md) 验证，文档包含冻结输入、共享盘目录和正式基线。

按 [P50 部署说明](../scripts/p50/README.md)将当前控制器和入口同步到 Share。下面的例子分别绑定 `9ce76a87` 和当前版本的完整 commit、tree、wheel SHA 和独立发布目录。若仅对比本次归主改动，基线改用 `fc1a049d`，两边都指定 `fp32_bf16_replay`，仅在旧版配置中设 `candidate.owner_all_peer_get=false`。两份配置均设 `candidate.build_mode="flexbal_train"`、顶层 `timer_detail=false`。镜像需有 `cann_ops_nn` 和 `ninja`，供独立精度参考使用。

固定同序四机和冻结的 `dev_p50_corr.npy`（SHA-256 前缀 `6f80711c`）。[执行脚本](../scripts/p50/worker.py)用冻结路由覆盖生成的专家编号，报告里的 `routing_mode="balanced"` 只描述输入生成步骤。核对 `source_lock.json` 的 `route_sha256` 和各卡的 `plan_digest` 即可确认两次使用相同输入和放置。

当 200B P50 使用 `flexbal_train`、自动流水、设备端规划和自动传输，且未指定其他策略时，控制器默认使用 `fp32_bf16_replay`。命令行 `--train-policy` 优先于站点配置的 `train_policy`。仅指定 `--numeric-profile fp32` 不能保证使用槽 0。下面显式指定策略，控制器据此校验选路，不强制写入内核掩码。

```bash
# 从仓库根目录执行。两个配置均使用绝对路径，NODES 为逗号分隔的四个同序节点。
set -e
: "${BASE_CONFIG:?请指定基线配置}" "${NEW_CONFIG:?请指定候选配置}" "${NODES:?请指定四个节点}"
for mode in probe perf; do
    if [ "$mode" = probe ]; then opts=(--probe --probe-kind perf); else opts=(--perf-only); fi
    P50_CONFIG="$BASE_CONFIG" bash experiments/megamoe/scripts/p50/p50.sh --nodes "$NODES" --model 200b \
        --train-policy fp32_bf16_baseline --production-policy "${opts[@]}"
    P50_CONFIG="$NEW_CONFIG" bash experiments/megamoe/scripts/p50/p50.sh --nodes "$NODES" --model 200b \
        --train-policy fp32_bf16_replay --production-policy "${opts[@]}"
done
```

### 校验与补图

- 在 `perf/raw/report.json` 的 `config` 中检查 `topk_weight_dtype="fp32"`、`topk_weight_values="full"`、`save_gmm1_output="bf16"`、`shared_gmm1_save_type="bf16"`、`weight_grad_dtype="fp32"`、`swiglu_limit=10`、`routed_scaling_factor=2.5`、`weight_provider="slot0"` 和 `max_recv_tokens=37888`。各 rank 的 `registered_weight_phases` 应为 `{"forward": 4, "backward": 4}`。
- 两版同放置时，逐卡比较 Y、counts、dX、dP 和四份原始 dW，共 32 × 8 份输出摘要。另与未拆分专家的参考对比，dW 相对 L2 上限为 2%。上面示例产生一对结果，正式使用 [比较工具](../scripts/p50/compare.py) 评估性能需至少三对独立结果。
- 预热 5 轮、采样 30 轮。独立主核采样中，前向和反向各自执行本卡同步、等待 2 ms、EP 组 barrier 和同流入核对齐。只计目标 kernel 的设备时长。前向、反向分别逐轮取最慢 rank，合计先同轮同 rank 相加再取最大值。报告 P50、P95 和按 864 TFLOP/s/卡计算的 MFU，计入共享专家。
- 完整 Event 关闭启动屏障，包含槽 0 权重准备、provider 和共享外移量化。整网不加 2 ms。主核与完整 Event 的统计分别见 `summary.json`，逐轮数据见 `perf/samples.csv`。

给候选版补图时，使用同一份站点配置、同一提交单独构建的 Timer ON / Detail OFF 包。将 `RUN_ID` 设为已通过且完成设备释放的候选性能场次 ID。控制器继承该场次的模型、策略和节点顺序。

```bash
P50_CONFIG="$NEW_CONFIG" bash experiments/megamoe/scripts/p50/p50.sh \
    --timer-only --reference "$RUN_ID"
```

在补图结果目录的 `timer/` 下查看 `forward_full.html` 和 `backward_full.html`。Perfetto 使用 `forward_full.json.gz` 和 `backward_full.json.gz`。核对 dP、dX quiet、X 重传就绪及 dW 归主的末点时，保留等待事件。

## 5. 已有验证与适用范围

2026-12-22 在单机 EP8 上做了一组 P50-corr 派生输入对照。基线为 `9ce76a87`，候选使用与 `c3934e0f` 一致的算子源码。两版均用 `flexbal_train`、CANN 9.2.1、Timer OFF，固定路由和副本放置。每卡 32 个主专家槽，全组 7 个非空副本槽，每卡接收 32768 行。两版 8 × 8 项输出摘要全部相同。

| EP8 主核 | 基线 P50 | 候选 P50 | 基线 MFU | 候选 MFU |
|---|---:|---:|---:|---:|
| 前向 | 2.3527 ms | 2.3351 ms | 69.88% | 70.41% |
| 反向 | 6.2446 ms | 6.2059 ms | 52.66% | 52.99% |
| 同卡同轮配对 | 8.5953 ms | 8.5406 ms | 57.39% | 57.75% |

本次配对耗时降低 0.64%。EP8 在核内量化共享反向操作数，候选前后向标志实测为 `15607 / 2560516`。EP32 目标配置每卡 8 个主专家，使用外置共享反向操作数并涉及跨机通信。新版 EP32 收益和 256 卡整网的多层权重复用仍需分别验证。

历史策略 `fp32_baseline`、`fp32_replay` 中的 FP32 指 dW。两者都使用 BF16 舍入路由、MXFP8 路由 Gate/Up 保存，与本次双 BF16 保存、完整 FP32 路由的 A/B 分开统计。

旧版 `a86d917` 和 `00bfa0b` 在不同 CPU 节点的 Timer OFF 冷编译分别为 441.47 秒和 372.57 秒，四机无卡导入通过。旧包对称窗口估算为 1120 MiB。更换路由精度、保存类型或容量后，应重新核对当前包的窗口和工作区。上述数据不能用于推算本次收益。
