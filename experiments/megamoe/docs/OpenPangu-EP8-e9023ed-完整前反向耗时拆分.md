# OpenPangu EP8 权重条带版完整前反向耗时拆分

本次复核读取 2026-12-01 实验归档的同一份 2.17× 偏斜路由、两批共 12 步、每步八个 rank 的记录。实验为 BF16 训练，保存 Gate/Up，前向调度 1，开启来源比例配额和按 tile 归还梯度。代码为 [e9023ed](https://github.com/WanhaoZhang/DeepEP/commit/e9023ed8f4000d3372059c02de04c0c8513c1cb6)。

## 同轮耗时与 MFU

在同一组 8 张 Ascend 950DT 上，用同一份 OpenPangu 2.0-Pro EP8 BF16 输入对比关闭均衡、已有核内 tile 归还的父版和权重条带版。模型配置为每卡 4,096 token、H=5,120、FFN=1,792、TopK=8、48 个路由专家。关闭均衡的实际卡间 max/mean 为 2.170013×，两个均衡组均为 1.000000×。每组采两批、每批 6 步。

每格为 **P50 毫秒 / MFU**。每步先取八卡最大值，再取 12 步中位数。完整前反向合计用同一卡同一步的前反向墙钟之和，再取八卡最大值及 12 步 P50。有效 FLOPs 按每卡前向 1,803,886,264,320、反向 3,607,772,528,640 计算，单卡 BF16 峰值为 432 TFLOP/s。融合核 MFU 用设备 profiler 核持续时间，完整调用 MFU 用同步墙钟时间。

| 版本 | 融合前向 | 融合反向 | 完整前向 | 完整反向 | 完整前反向 |
|---|---:|---:|---:|---:|---:|
| 关闭均衡 | 9.752 / 42.82% | 20.791 / 40.17% | 9.904 / 42.16% | 25.106 / 33.26% | 34.990 / 35.80% |
| 父版 `6dafd5a`，已有核内 tile 归还 | 4.835 / 86.37% | 11.991 / 69.65% | 8.365 / 49.92% | 15.942 / 52.39% | 24.316 / 51.52% |
| **新版 `e9023ed`** | **4.924 / 84.80%** | **9.991 / 83.59%** | **8.334 / 50.11%** | **13.657 / 61.15%** | **22.079 / 56.74%** |

新版的完整前反向相对父版缩短 9.20%，相对关闭均衡快 1.58×。完整反向从 15.942 ms 降至 13.657 ms，MFU 提高 8.76 个百分点。融合前向增加约 0.090 ms，MFU 由 86.37% 降至 84.80%。单算子完整 MFU 为 56.74%。

正式采样时使用前向调度 1，关闭核内 Timer 捕获。八卡的 `Y`、`dX`、`dP`、`dW1`、`dW2` 及逐 Home 专家的权重梯度均通过 BF16 验收。父版构建补了 `AscendC::CacheMode` 的命名空间限定。阶段耗时和逐样本数据见下文及实验归档。 [P50 与逐卡采样汇总](<D:/megamoe_train/openpangu2-pro-ep8-flexbal/stripe-owner-20261201/summary.json>)

## 原墙钟读数

前向从创建输出 Y 前计时，到调用结束后的 NPU 同步返回。反向从此处调用 y.backward(dY)，到 autograd 返回且 NPU 同步完成。输入构造、建组、清理上一步叶子梯度、步前同步和测试用 Gloo barrier 均在正式墙钟之外。调用内部的一致性确认计入耗时。完整前反向均为每步先取八卡最大值、再取 12 步 P50。墙钟、设备 profiler、带同步的阶段诊断各自采样。

| 项目 | 前向 ms | 反向 ms |
|---|---:|---:|
| 输入校验、首次跨 rank 确认、在线 planner 至返回 | 1.984 | — |
| 将本卡 Home W1/W2 发布到对称内存 | 0.639 | — |
| 按前向物理行序重建 X/p | — | 2.619 |
| MegaMoE 融合核 | 4.924 | 9.991 |
| 以上独立 P50 与完整墙钟的差额 | 0.786 | 1.047 |
| **完整墙钟** | **8.334** | **13.657** |

差额包含未单列阶段、异步重叠、不同采样轮次与各自取最大值和中位数的影响，不能当作某个函数的独占时间。前向融合核内有副本 W1/W2 拉取、Dispatch、GMM1、SwiGLU、保存 Gate/Up、GMM2、Combine。反向融合核内有 dY 路由、激活反传、dW2/dW1/dX/dP、dX 回送和梯度按 tile 归还后执行的 Owner SUM。该路径没有额外的核后整块 Owner SUM。

## 可进一步识别的阶段

- 前向 1.984 ms 从校验输入开始，含 TopK 专家范围、重复专家、路由权重有限性检查，planner 输出缓冲准备，第一次 Gloo 一致性确认，在线规划、生成物理路由和状态回读。独立 profiler 的 planner 设备核 P50 为 0.271 ms。在诊断轮决定外层 1.984 ms 中位数的相同两步和 rank 上，外层区间中 1.754 ms 在被计时的 _rank_plan 之外，0.231 ms 在其调用内。这两个分量使用相同诊断样本。0.271 ms 使用另一轮 profiler 的逐步八卡最大值。
- planner 返回后准备执行缓冲。两次 Home 权重到本卡执行槽的拷贝，设备事件 P50 分别为 W1 0.138 ms、W2 0.070 ms。前向两次 Gloo all-gather 的 worker 事件 P50 分别为 1.036 ms（调用签名）和 1.010 ms（可以发布）。后者与执行槽准备可能重叠。权重发布的诊断墙钟 0.639 ms 包括启动与同步，副本 AIV1/AIV0 从对称内存拉权重属于融合前向。
- 反向先校验 microbatch 顺序和保存状态，Gloo all-gather 的 worker 事件 P50 为 1.054 ms。之后框架执行 X/p 重派发，排序、计数、将收发尺寸回读到 host、四次 HCCL 交换、按物理专家稳定重排并写入打包缓冲，诊断墙钟为 2.619 ms。四次 HCCL 事件的 P50 分别为行数 0.306 ms、物理槽号 0.180 ms、X 1.047 ms、TopK 权重 p 0.038 ms。此处的 1.047 ms 与上表的反向差额数值接近、含义不同。
- 反向还包括 autograd 入口、workspace/梯度张量准备、kernel 启动、切片梯度写回和最终同步。该轮每步清空了叶子 grad，测量没有覆盖跨微批向已有梯度的累加或 optimizer step。

## 同一条 profiler 时间线的连续拆分

下表把相邻事件边界之间的实际经过时间分段，每段只占表中一个位置。每个 profiler 步先选择观测区间最长的 rank，然后选决定 12 步中位数的两条时间线，对其各段取平均，因此每列可以加总。前向的可观测范围是第一次为 Y 调用 empty_like 至中间测量 barrier 的入口，反向从 autograd 执行 BalancedBF16FunctionBackward 的节点入口，到本流最后一个 device kernel 结束。正式墙钟的边界及采样轮次见上表。

| 前向 profiler 区间 | ms | 反向 profiler 区间 | ms |
|---|---:|---|---:|
| 输出分配、校验与准备至首次 Gloo 开始 | 0.548 | autograd 节点入口至 Gloo 开始 | 0.211 |
| 首次 Gloo | 1.010 | 反向 Gloo | 1.081 |
| 首次 Gloo 结束至 planner 开始 | 0.128 | Gloo 结束至 X/p 重建开始 | 0.106 |
| planner 设备核 | 0.172 | X/p 重建开始至融合反向开始，含异步拷贝和启动准备 | 2.679 |
| planner 结束至发布前 Gloo 开始 | 0.321 | 融合反向 | 10.011 |
| 发布前 Gloo | 0.952 | 融合反向结束至流上最后一次设备计算结束 | 0.034 |
| 发布前 Gloo 结束至发布核开始 | 0.134 | | |
| 权重发布核 | 0.489 | | |
| 发布核结束至融合前向开始 | 0.004 | | |
| 融合前向 | 4.927 | | |
| 融合前向结束至同步返回后的 barrier 入口 | 0.066 | | |
| **观测区间** | **8.751** | **观测区间** | **14.121** |

分段表示经过时间。CPU 上的 Gloo 等待期间设备仍可执行拷贝。上表选择对整个区间最慢的 rank，某个子阶段最慢的 rank 可能不同。

项目目录为 [stripe-owner-20261201](<D:/megamoe_train/openpangu2-pro-ep8-flexbal/stripe-owner-20261201>)。[逐步逐卡数据、分段边界及原始 P50](<D:/megamoe_train/openpangu2-pro-ep8-flexbal/stripe-owner-20261201/full-call-breakdown.json>) · [可复核的分析脚本](<D:/megamoe_train/openpangu2-pro-ep8-flexbal/stripe-owner-20261201/full-call-breakdown.py>) · [第一批原始 profiler](<D:/megamoe_train/openpangu2-pro-ep8-flexbal/stripe-owner-20261201/results/first>) · [第二批原始 profiler](<D:/megamoe_train/openpangu2-pro-ep8-flexbal/stripe-owner-20261201/results/second>) · [正式计时代码](https://github.com/WanhaoZhang/DeepEP/blob/e9023ed8f4000d3372059c02de04c0c8513c1cb6/experiments/megamoe/tests/bf16/openpangu_ep8.py#L189-L205)
