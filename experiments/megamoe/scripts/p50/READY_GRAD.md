# EP32 FlexBal 反向流水交接

本次在 `feature/megamoe-flexbal-w8a8` 的 `1714001` 上开发。上一轮对照为 `b4dd0c9`。两者的反向内核相同。此次只交付本地源码、测试用例和打点解析。CPU 回归、编译、精度、NPU 性能与 Timer 采集均待验证。没有修改 Planner、前向调度、注册权重、接收容量或 MFU 公式。

## 复测配置

在这个仓库检出包含本文的提交，按 [部署说明](README.md) 同步新 bundle、提交和树、构建锁及 Share 的 `p50/` 脚本。尤其要同步 `render.py` 和 `viewer.tpl`。编译缓存须包含反向头文件变动，核对 `mega_moe_w8a8_backward.o` 已重建。正式版和打点版需要各自的产物。旧版 wheel 没有这组变化。

本轮选普通 Timer。Windows 执行端使用 `stage_plain.py <本机 deploy.py 路径> <完整 HEAD>` 为同一提交创建一次独立部署。它设置顶层 `timer_detail=false` 和 `prebuilt_only=true`，正式版 OFF/OFF，打点版 ON/OFF。先显式构建，再分开执行 `--probe --probe-kind perf`、`--status`、`--perf-only`。通过收益门槛后执行 `--probe --probe-kind timer`、`--status`、`--timer-only --reference <正式 run_id>`。未指定配置时原部署仍默认 ON/ON。以下通用 Linux 示例只适用于已锁定对应版本的目录，不在旧的 Share 根目录直接运行。

建议先从 `experiments/megamoe` 做无卡检查。带 C++17 编译器的环境会执行五个调度测试程序，若 pytest 显示 skip 请检查编译器环境。

```bash
python -B -m pytest -q tests/w8a8/test_flexbal_schedule.py
python -B -m unittest discover -s scripts/p50 -p 'test_*.py' -b
```

同一帧、同一放置的复测命令如下。只在约定的空闲四机窗口启动设备验收。

```bash
cd /mnt/share/z00956592/pangu200b-ep32/flexbal-benchmark
bash p50.sh --bwd-qp4 --bwd-w1-mte
```

核对实际的 `backward_transport_flags=3`、流水掩码 `31/15` 和 UDMA 掩码 `31`。QP4 保持上轮传输配置。W1 分块交错要求 `--bwd-w1-mte`。省略它时仍可走原异步 UDMA GET，不能据此评估 W1 分块交错。默认 `auto`，沿用 device + proportional。保留 `--pipeline legacy` 回退，回退命令不带这两个传输开关。严格的同传输基线应使用上次提交与相同开关。

## 哪个输入释放哪个任务

新路径要求 kFlexGrad、32 组、EP32、M4096、H3584、F1792、Top8、16 个物理槽、同宽融合共享专家、MXFP8 保存、X Replay、BF16 标准布局 dW 与整行 dX 回传。还需启用已有的 `DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY`。所有核在共享 dY 绑定后计算相同的布局。

| 消费者 | 允许开始的条件 | 生命周期与补算 |
|---|---|---|
| dX | 当前行组的 dGate 与 dUp 两个 Feature 平面都写回。计数达到该行组有效行数 × 7。副本还要所有搬运核的 W1ᵀ 数据和 scale 前缀覆盖本输出列 | 每个 AIC 在自己的任务序列中最多看 8 个位置。FIX 完成后发布列计数并记位。常规路径和预取都跳过已完成块 |
| dW2 | 物理槽至少 1024 行且满足条带条件时，当前 M 条带的 dY 完成 ceil(rows / 128) 个块，当前 N 条带的 Hp 完成 rows 个有效行 | 保持完整 K。dHp 空档已经借出的连续前缀沿原游标交还，按条带提前算出的离散块用位图交还。小专家和不满足条件的槽仍有整槽路径 |
| dW1 | X 的 token 数据与 scale 完整，同一列带 Gate 和 Up 的 token dZ 都写回。计数只加有效行，尾部补零完成后再发布 | 每次轮查最多两个有效槽，探测不占用任务。每个 AIC 按物理槽记位，补齐空洞后恢复连续计算。沿用原 dW 梯度归主发布协议 |
| dP 与收尾 | dP 保留 DZ_DONE 对两半 FP32 乘积的保护 | 只有 dY 已分离且本 AIC 的 dX、dW2 全部完成，才允许推迟整槽等待。最终 dW1 遍历补等 DZ_DONE 和 D_WGRAD_READY，之后才允许发布 DW_DONE |

数据仍使用原来的 `packedY` 内存。前部是有效 BF16 dX，尾部优先容纳全部专家的 MXFP8 dY 和 scale。空间不足时尝试只拆最大槽，剩下的槽保留原有防覆盖检查。W1ᵀ 按 256 行推进，AIV0 先搬两条，等待 dHp 时每次搬一条，每个梯度块后再搬至多两条。没有领到梯度块的核也必须在本槽结束前搬完。W2ᵀ 仍走原路径。

未裁剪路径把 dP 乘积、Hp 和梯度合在一次向量计算中。令 h = SiLU(Gate) × Up，dP 乘积为原始 dHp × h，Hp 为 h × 路由权重。保留 FP32 乘积的两半顺序。双平面 token 量化共用槽位，保留 32 元素分组和 64 行补齐。Hp、Feature 和 Token 发布各自等待对应的写回，不能用任一条带代替整槽 dP 完成。

## 如何判断是否生效

1. 检查 `source_lock.json`、实际传输位、路由与物理计划摘要。保持原精度门限，检查 32 卡全部输出、原归属和共享专家梯度，特别关注 dP、短尾以及多个副本。正式版只用 Timer OFF 5+30。核内图单独采集，不能从打点耗时推算正式收益。
2. 检查 `timer/timer_audit.json` 的 `phases.backward.triggers`。新增 `HP_STRIPE_READY`、`DZ_ROW_READY`、`DZ_TOKEN_READY` 分别统计三种发布。它们是生产者的局部贡献，累积到阈值才表示输入完整。`W1_INTERLEAVED` 统计 `AIV_REPLICA_W1` 中标记为 `0x4278` 的分块搬运，包含最后补齐。该计数只能说明走了分块路径，实际重叠需要看时间线。
3. 结合 `DW2_STRIPE`、`BORROW_DX`、`BORROW_DW1`，对照等待净区间与最后一个 AIC 工作块。看 R29 槽 2、R28 槽 0、R13 槽 5 和 R15 槽 8 时先核对物理放置。跨 rank 各自归零，只在同卡对齐。若空泡缩短而主核不变，再检查 dX Quiet、dP、归主与末端同步。
4. 设备回归优先检查空槽、短行、多副本、小容量回退和重复调用。若单帧 P50 通过，其他负载仍需独立验证。命中开关、打点次数和静态检查均不能代替设备验收。
