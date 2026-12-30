# BF16 FlexBal 构建和 EP32 验证

基线为 d03527e，候选为 f97b863。构建与回放命令见 [README](README.md#bf16-快速迭代)。

## 迁移边界

- 参考 xixing-321/DeepEP 的 train-w8a8（cc8990e，特别是 d220ec3），在 staged dHp 消费中复用已确认的就绪计数。保留 borrow 失败后的复查、待提交 FIX 排空和等待打点。
- 参考 feature/megamoe-flexbal-w8a8（838547e）复用边界计算的做法。BF16 已有源卡前缀表，直接将四处按物理槽升序的重复求和改为单次扫描。每轮 n 个槽读取 n 个计数，乱序访问独立求基址。仅按 BF16Plan 写入的逐专家计数解释，保留容量裁剪。
- 保留原有 K3 通信、共享专家、重分发和归主协议。没有把 MXFP8 专用布局、W8A8 的双缓冲或 FP32 归主调度参数直接套到 BF16。
- 从 W8A8 移植设备依赖扫描与对象缓存。拆分前后向入口，保持 full 和 bf16_train 的 BF16 设备编译参数相同。

## 构建

Ascend950，CANN 9.2.1，UDMA ON，前向 schedule 1，Timer OFF，并行度 8。Linux CPU 测试 379 项通过。

| 构建条件 | 耗时 |
|---|---:|
| 原版全量，共享盘空目录 | 943 s |
| 第一版 3a076ae 的 bf16_train，本地盘空目录、空缓存 | 387 s |
| 最终 bf16_train，新目录、四个设备对象缓存命中 | 156 s |
| 最终 full，新目录、复用四个训练对象，编译量化推理 | 155 s |

计时从 pip wheel 开始到安装、导入完成。共享盘和本地盘、并发编译负载不同，无法直接据此归因加速倍数。
最终两种模式的四个训练对象 SHA256 分别相同。保留构建目录时，CMake 无改动检查 megamoe_ext 用时 0.510 s。
仅更新反向私有头时间戳，只有反向对象重新检查，缓存命中并重链设备库用时 2.284 s。前向同样测试为 2.192 s。
这些时间仅覆盖指定 CMake 目标。修改头文件内容需要重编受影响的对象。

## EP32 回放

同四机 32 卡，200B，P50-corr，M4096，H3584，F1792，256 专家，Top8，1 个共享专家，clamp 10，
FP32 路由权重，BF16 激活保存，容量 78080，proportional，33 个副本。计时均为 FlexBal 完整公开接口 Event，
每轮先在本卡配对再取 32 卡最大值。5 次预热，30 次采样，单位 ms。

| 版本 | 前向 P50 | 反向 P50 | 配对 P50 | 配对 P95 | 配对墙钟 P50 |
|---|---:|---:|---:|---:|---:|
| d03527e | 9.06549 | 10.38060 | 19.42494 | 19.67044 | 19.54849 |
| 3a076ae | 9.00366 | 10.38366 | 19.38075 | 19.50764 | 19.50626 |
| f97b863 bf16_train | 8.94435 | 10.36801 | 19.28275 | 19.40347 | 19.40105 |

三版均通过逐 rank 的映射、配额、计数和七类数值检查。最大全局相对 RMS 误差 0.002273，最大缩放误差 0.06122，
门限分别为 0.03 和 0.25。单组配对 P50 下降约 0.73%，差异主要出现在前向，不能据此推断反向收益稳定。
未单独计量主核或估算 MFU。

基线与最终候选的 P50 分配和 32 份逐 rank 误差记录逐项相同。
full 模式的 BF16 EP32 小规模测试覆盖 identity、skew、microbatches、at-bypass 和 above-bypass。首次数值通过后退出期间触发驱动预留保护，复测五项通过且四台正常退出。量化推理未进行设备验证。

## 2026-12-25 Phase 1 迁移与 EP32 4K 同集群验证（`ae34069` → `e5c77c8`）

从 `feature/megamoe-flexbal-w8a8` 增量迁移 6 个独立提交（保留 `api_protocol=6`、`balance_protocol=4`、`compile_device.py` 对象缓存与 EP16/EP128 MoonEP 规划）：

- `7a38b33`：`perf(megamoe): pair native BF16 X and routing weights on EP16 and EP32`
- `a6944f2`：`perf(megamoe): rotate short first-wave BF16 peer bands on EP32`
- `6d225ee`：`perf(megamoe): parallelize exact BF16 EP32 proportional quotas`
- `34b1d81`：`perf(megamoe): reuse immutable BF16 backward peer metadata`
- `258d46b`：`perf(megamoe): defer BF16 EP32 backward GM transfers by peer band`
- `e5c77c8`：`perf(megamoe): rotate native BF16 shared dW tile remainders`

### 构建与 CPU 单测

- Ascend950 / CANN 9.2.1 / Python 3.12.16 / PyTorch 2.10.0+cpu / `torch_npu` 2.10.0.post7 / UDMA ON / forward schedule 1 / Timer OFF。
- 6 个提交逐提交通过 `bf16_train` 与 `full` 双 wheel 构建、仓库外 import 校验（`6/4/1/31/128`）以及 4 个共享训练设备对象（`mega_moe_bf16_forward.o`、`mega_moe_bf16_backward.o`、`mega_moe_balance.o`、`moonep_rank.o`）SHA256 对等检查。
- 固定依赖 Linux CPU 全量 `pytest experiments/megamoe/tests -q -rs`：基线 `ae34069` **381 passed / 0 skipped** → `e5c77c8` **385 passed / 0 skipped**。

### EP32 4K `dev_p50_corr.npy` 同集群对照（`lab12-4/6/7/8`）

同四机 32 卡，200B，M4096，H3584，F1792，256 专家，Top8，1 个共享专家，clamp 10，FP32 路由权重，BF16 激活保存，容量 78080，proportional，33 个副本，5 次预热，30 次采样。
计时为 FlexBal 完整公开接口 Event（每轮同卡配对 F+B 后取 32 卡最大值），BF16 参考峰值为 **432 TFLOP/s/卡**（每卡有效 FLOPs：前向 `1,420,560,433,152`、反向 `2,841,120,866,304`、配对 `4,261,681,299,456`）。两轮均为 **32/32 rank evidence、`status: PASS`、全部 4 节点 exit 0**。

| 版本 | 前向 P50 / P95 (ms) | 反向 P50 / P95 (ms) | 配对 P50 / P95 (ms) | 配对墙钟 P50 (ms) | 配对等效 TF/s / BF16 MFU |
|---|---:|---:|---:|---:|---:|
| `ae34069`（`ae34069-r4`） | 9.17177 / 9.58309 | 10.40161 / 10.46981 | 19.53910 / 20.03026 | 19.67617 | 218.11 / **50.49%** |
| `e5c77c8`（`e5c77c8-r6`） | **8.73258** / 9.14452 | **10.38421** / 10.49786 | **19.10079** / 19.59383 | **19.23260** | **223.12** / **51.65%** |

- 同集群 `e5c77c8` 相对 `ae34069`：
  - **前向 P50**：`-0.43919 ms`（**-4.79%**，MFU `35.85% → 37.66%`，**+1.81 pp**）；
  - **反向 P50**：`-0.01740 ms`（**-0.17%**，MFU `63.23% → 63.33%`，**+0.10 pp**）；
  - **配对 F+B P50**：`-0.43831 ms`（**-2.24%**，MFU `50.49% → 51.65%`，**+1.16 pp**）；
  - 同轮未均衡 ordinary 墙钟中位数：`25.250 ms`（`ae34069`）→ `24.945 ms`（`e5c77c8`）；`e5c77c8` balanced 墙钟 `19.233 ms` 较 ordinary 快 **22.9%**。
- 对比 12-22 历史跨批次记录 `f97b863`（前向 `8.94435 ms` / 反向 `10.36801 ms` / 配对 `19.28275 ms` / `51.16%` MFU）：`e5c77c8` 前向快 `0.21177 ms`（`-2.37%`）、配对快 `0.18196 ms`（`-0.94%`，`+0.49 pp`）。

### EP8 基线 `ae34069` 实测（`lab1-3` / `lab1-6`）

- 精度回归：`ep8-prop`（`max rrmse=2.767e-3`、`max scaled=3.839e-2`）、`ep8-host-staged`（`max rrmse=2.683e-3`、`max scaled=3.327e-2`）、`bf16_lifecycle.py`（8/8 rank PASS）以及 `edge-1-bf16` / `127-none` / `128-mxfp8` 均 PASS。
- 冻结回放 `ep8-synthetic.npy`（M4096，H3584，F1792，Top8，cap 49152，2 replicas，30 loops）：前向 `5.46050 ms` / 反向 `8.57868 ms` / 配对 `14.00811 ms`（**304.2 TF/s / 70.42% MFU @432**），墙钟 `14.09468 ms`。
- Timer ON 单次核内热点（最忙核）：前向 `4.430 ms`（`AIC_GMM1 1.925`、`AIV_DISPATCH 1.890`、`AIV_SWIGLU 1.790`），反向 `8.598 ms`（`AIV_BW_COMBINE 3.905`、`AIV_BW_SWIGLU_GRAD 2.869`、`AIC_BW_DX 2.526`、`AIC_BW_DW1 2.192`、`AIV_BW_COMBINE_WAIT 1.719`）。

### 未覆盖 / 待后续验证项

- `e5c77c8` 的 EP8 / EP16 A/B/B/A 实测、Phase 2a-1（`4e258e2` `tileM=128` dY 行条带，`DY_STRIPE=ON`）EP32 实测、EP32 核内 profiler/Timer 采样以及依赖私有 ATK wheelhouse 的普通 `test_mega_moe.py` 尚未完成。
- Phase 2b 三个新 placement（EP8 v4.2 minimax / EP32 owner-cost / EP32 small-replicas）目前仅完成独立 CPU oracle 与单测（`experiment/bf16-p2-1224 @ 3a2583f`，417 passed），未接入默认 device planner。

## 2026-12-25 Phase 2 运行时开关：EP32 4K 纯主核 profiler 对照与 SKEW_PEER_CUT

单 wheel 多开关实验：`experiment/bf16-p2-switches-1225`（基础 `b03b8a4`）。本提交只包含 **默认关闭** 的 `DEEPEP_MEGAMOE_BF16_SKEW_PEER_CUT=1` 开关（其余 Phase 2 开关见实验分支与最终报告；默认 OFF 行为与 `b03b8a4` 逐位一致）。

### 构建与 CPU 单测

- Ascend950 / CANN 9.2.1 / Python 3.12.16 / torch 2.10.0+cpu / torch_npu 2.10.0.post7 / UDMA ON / forward schedule 1 / Timer OFF。
- `bf16_train` 与 `full` 双 wheel 构建、仓库外 import 协议校验（`6/4/1/31/128`）以及 4 个共享训练设备对象 SHA256 对等。
- Linux CPU 全量 `pytest experiments/megamoe/tests -q -rs`：**0 failed / 0 skipped**；新增 `test_bf16_peer_cut.py` 对 200+ 随机偏斜分布逐 cut/transfer 对比 `FastPeerRowCut32` 与通用 `GetPeerRowCut`。

### EP32 4K `dev_p50_corr.npy`（cap 78080，5+30，lab12-4/5/6/7）

计时口径：`torch_npu.profiler` 采集纯主核 `mega_moe_bf16_forward/backward` `dur`；每轮同 rank 配对 F+B 后取 32 卡最大，再对 30 轮求 P50/P95；BF16 峰值 432 TFLOP/s/卡（有效 FLOPs F `1,420,560,433,152` / B `2,841,120,866,304` / paired `4,261,681,299,456`）。Event 为完整公开接口 Event（同轮同卡配对后取最大）。所有 run `status: PASS`、32/32 rank evidence、224 metrics、4 节点 exit 0。

| 版本 | 纯主核 F P50 (MFU) | 纯主核 B P50 (MFU) | 纯主核 paired P50/P95 (MFU) | Event paired P50 (MFU) | max rrmse / scaled |
|---|---:|---:|---:|---:|---:|
| all-off（`alloffg-r1`） | 5.9629 (55.15%) | 9.8513 (66.76%) | 15.8099 / 15.8403 (62.40%) | 19.6182 (50.28%) | 0.00227 / 0.0612 |
| all-off wheel2（`alloff2g-r1`） | 5.9785 (55.00%) | 9.8682 (66.65%) | 15.8351 / 15.8781 (62.30%) | 19.6869 (50.11%) | 0.00227 / 0.0612 |
| **SKEW_PEER_CUT=1（`skewcutg-r2`）** | **5.9044 (55.69%)** | 9.8589 (66.71%) | **15.7551 / 15.8123 (62.61%)** | **19.1534 (51.51%)** | 0.00227 / 0.0612 |

- 相对 `alloff2g-r1`（同 wheel2）：纯主核 F `-0.0740 ms`（`-1.24%`，MFU `+0.69 pp`），B `-0.0092 ms`（`-0.09%`），paired `-0.0799 ms`（`-0.50%`，`+0.32 pp`）；Event paired `-0.5335 ms`（`-2.71%`，`+1.40 pp`）。
- 相对 `alloffg-r1`（wheel1 同 harness）：纯主核 F `-0.0585 ms`（`-0.98%`），B `+0.0076 ms`（`+0.08%`），paired `-0.0548 ms`（`-0.35%`，`+0.21 pp`）；Event paired `-0.4648 ms`（`-2.37%`，`+1.23 pp`）。
- 相对 `alloff-r1`：纯主核 paired `-0.0670 ms`（`-0.42%`，`+0.26 pp`），Event paired `-0.0577 ms`（`-0.30%`，`+0.15 pp`）。
- 正确性：placement digest/plan status/精度与 all-off 完全相同；32/32 rank 输出张量 hash 与 all-off **逐位一致**（`0/32` rank 不同）。
- 诊断：所有 run 的 `mega_moe_moonep_rank<32>` 设备规划核占 `2.08~2.65 ms/iter`（`mega_moe_balance` 0.32~0.41 ms、`rank_control` 0.07 ms），是前向主核外 2.88 ms 间隙的主因；Event 波动也主要来自该规划核。
- 结论：`DEEPEP_MEGAMOE_BF16_SKEW_PEER_CUT=1` 纯主核与 Event 均为正收益（B 中性），输出逐位一致，建议启用/合入。
