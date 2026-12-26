# LatentMegaMoE Prefill

模型输入 H=4352，路由宽度 D=2048，路由中间宽度 I=2048，共享中间宽度 J=2048。全局 576 个路由专家，TopK=16，另有两个复制到每个 rank 的共享专家。路由两层 GMM 默认均为 A4W4，指定 --mode w4a8 时均为 A8W4，共享两层和升降维为 A8W8。激活使用 SwiGLU。输入输出为 BF16。

| EP | 节点 × 每节点进程 | 每 rank 路由专家 | 每 rank BS |
|---|---|---|---|
| 8 | 1 × 8 | 72 | 160、400、560、8192、16384、32768 |
| 32 | 4 × 8 | 18 | 同上 |

## 在 Ascend 950 上运行

每台机器都需要相同的 DeepEP、LatentMegaMoE 扩展、torch_npu 和 SHMEM 环境。先按仓库说明构建并安装，确认进程可访问 8 张卡。以下命令从仓库根目录执行。

```bash
for mode in w4a4 w4a8; do
    EP=8 OUTPUT_DIR="$PWD/benchmark-runs/latent/ep8/$mode" bash experiments/latent_megamoe/tests/run_prefill.sh --mode "$mode"
done
```

EP32 采用连续编号。节点 0 启动 rank 0～7，节点 3 启动 rank 24～31。将示例中的地址替换为节点 0 的可达 IPv4，在四台机器分别将 NODE_RANK 设为 0、1、2、3 后启动。保证两个端口均可用，节点间的 MTE 和 SHMEM 通信已配置。

```bash
export EP=32 NODE_RANK=0 MASTER_ADDR=192.0.2.1
export MASTER_PORT=29500 SHMEM_PORT=29510
export OUTPUT_DIR="$PWD/benchmark-runs/latent/ep32"
bash experiments/latent_megamoe/tests/run_prefill.sh
```

加 `DRY_RUN=1` 可检查启动参数。指定 `--batches 160 8192` 可选择子集。所有节点必须使用相同顺序和分块大小。EP32 的 8192 行工作区估算约 32.7 GB 每 rank，需额外预留权重、中间张量和运行时空间。可用 `--chunk-rows 4096` 降低峰值。

## 批量与校验

测试用例的 BS 均指每 rank 输入行数。按该配置，单次 16384 行的对称缓冲区超过当前 MTE 的 1 GiB 限制。脚本为每个进程复用同一个 Buffer，默认容量最多 8192 行。前四档各调用一次，16384 和 32768 分别调用两次和四次。分块由测试驱动执行，每块重新填充路由，并向同一计数张量累加。单次 kernel 时延不能代表多次调用的端到端批时延。

[verify_prefill.py](../tests/verify_prefill.py) 使用固定种子生成合成权重和输入，按全局槽号轮转分配 576 个专家，每个 token 的 16 个专家互不重复。对每个 BS 执行两条前向路径，检查全部 rank、全部输出元素。rank 0 将报告写入 `$OUTPUT_DIR/<BS>/parity.json`。

- 融合路径要求 A4W4 使用 mte_mxfp4、A8W4 使用 mte_optimized，两者都必须融合投影和共享 FFN。串联对照关闭投影和共享融合。连续两次融合前向的累计计数须等于按全局槽号推导的本地计数的两倍。串联前向单独检查一次。
- 输出须有限。沿用 `verify_ep.py` 的相对 RMSE 判据 `||Y - Yref||₂ / max(||Yref||₂, 1e-20) < 0.005`。两次融合前向的差异也按相同阈值检查，另记录融合与串联逐元素相等情况。旧版基线可加 `--baseline`，允许共享 FFN 独立执行。
- 两条路径复用路由计算，因此还应使用 [verify_ep.py](../tests/verify_ep.py) 做独立 CPU 标杆检查。合成均衡路由不能代表真实业务的专家倾斜。
- `--profile` 需在独占整机上运行，并把 megamoe-perf 的 `queued_profile.py` 所在目录加入 PYTHONPATH。该模式使用 HCCL 拉齐、10 次预热、100 次正式调用，只检查输出有限性和计数，精度字段为空。采集前先单独通过精度验证。

## A4W4 和 A8W4 的共用调度

以下为 Ascend 950 上的 MTE 推理流程。两种路由精度复用同一套调度函数。路由输入量化、权重布局、通信协议和 SwiGLU 的数值计算沿用各自后端。

1. **降维与路由**。DownProj 和共享 GMM1 复用原始 H 维输入的 MXFP8 数据和 E8M0 scale，每 32 个通道共享一个 scale。能直接发送路由且每个工作核的计数数组不超过 2 KiB 时，两个 AIV 先完成本次调用全部输入的量化和同步。随后 AIC 连续计算全部降维 tile，AIV0 接收完整 FIX 输出并量化为路由输入，AIV1 并行发送给定的 TopK 路由元数据。这样无需在第 2048 行等待 AIV1 切换任务，也无需增加 UB 或 GM 缓冲。远端 token 搬运仍须等输入就绪。
   - 两个 MTE 后端在直接路由且融合共享 FFN 时，允许 AIV1 在共享 GMM1 期间推进 Dispatch。跨卡输入握手前需完成降维记录、路由元数据和工作区清零。未融合共享 FFN 时保留原输入同步。
   - 不具备直接并行条件时，融合共享 FFN 的大批量路径仍以 2048 行为一条带，用双 AIV 提前量化下一条带。A8W4 在 B ≤ 256 时沿用 CountEpoch，在降维结果就绪后发布计数。
2. **共享 GMM1 和 Dispatch**。AIC 和 AIV0 以 H、J 计算共享 Gate/Up。提前 Dispatch 路径只由 AIV1 组成输入握手组，每个核组只发起一份握手，并更新两个 AIV 的计数槽。握手完成后，AIV1 建立专家计数表，按既有 wave 顺序预取 token。路由 GMM1 仍逐块检查 Dispatch 就绪标志。输出侧保留全组握手。
   - 通用后端在输入量化前清零路由工作区，复用输入量化后的全核同步，防止无共享 tile 的 AIC 读到上次调用的就绪标志。AIV0 写完本核降维记录后通知配对 AIV1。AIV1 汇合后再向其他 rank 发布就绪。共享激活由 AIV0 等待所有 AIC 的共享 GMM1 完成标志后执行，AIC 收到配对 AIV0 的完成信号后才能复用 UB。工作区现有三组逐核标志依次用于 AIV1 握手、降维就绪和共享 GMM1 完成，后接共享 GMM2 分块计数。
   - 通用后端用独立游标推进发送和消费。满足提前 Dispatch 条件且 B > 2048 时，首轮最多提交当前 wave 加上 `min(60, ceil(B / tileM) × 共享专家数)` 个后续 wave，抵达最后一个专家即停止。其他场景首轮最多提交两个 wave。稳态每轮补一个 wave。消费游标只重算边界，沿用原有的 tile 分配和 GMM2 队列，每段数据只发送一次。
   - 优化后端保留原有本地输入同步和异步共享激活调度。CountEpoch 和不适用直接路由的路径不切换协议。生成计数表的 AIV1 直接复用已发布的状态，其他核仍等待对应的就绪标志。仅在预取路由权重时缓存 topkSlot。
   - 优化后端在 B > 2048 且 Dispatch 至少有四个缓冲槽时，按 4 个 Dispatch 槽和 4 个 Combine 槽重新计算 UB 占用。若超出本次调用的 UB 预算或 256 KiB 上限，仍用原来的事件分区。调整只作用于本次调用的 tiling 副本，后续小批次沿用原配置。
3. **路由 GMM**。满足共享融合及后端流水条件时，按每次调用的本卡行数 B 决定 GMM2 落后 GMM1 的 wave 数。B ≤ 256、257～2048、2049 及以上分别为 0、1、3。四槽队列按顺序消费，最后一个 wave 排空所有剩余项。提前发起权重及 scale 搬运，在使用输入前等待就绪。未满足条件的路径保留原有执行顺序。
4. **共享 GMM2 和归并**。融合共享 FFN 时，两条路由路径都在输出同步前进入[公共尾部调度](../../common/csrc/kernels/mega_moe/common/shared_expert_tail.hpp)，允许共享 GMM2 与其他核尚未完成的 Combine 重叠。AIV 完成本卡汇合和跨 rank 握手后才能读取路由结果。启用 RMSNorm，D 为 128 的倍数且不超过 3584，1 ≤ K ≤ 16，并满足后端分条条件时，两条 AIV 按行分工。A8W4 分条还要求已提前准备路由。D=2048、K=16 时按整行归并，D=3584 时分两段归并后按整行做一次 RMSNorm。按原顺序做 BF16 舍入和 MXFP8 量化。
5. **升维与 AddShared**。每条带启动 UpProj 前同步量化数据、scale 和共享结果。按本核待归并行数和升维 tile 数，每次推进 1～4 行，余量在条带结束时处理。最后一条带使用双缓冲完成共享相加。升降维使用三级 L1 流水。分条时跨条带延续 tile 游标。其他规格见[共享专家融合与回退](python_api.md#shared-fusion)。

直接量化省去归一化后 BF16 矩阵的一次写回和一次读回。每 rank 减少的逻辑读写量为 `4 × BS × D` 字节，D=2048 时 8192 行对应 64 MiB，32768 行四次调用合计 256 MiB。实际 HBM 流量受缓存命中影响。

### 路由 GMM2 如何通知 Combine

A8W4 优化路径与通用路径共用 [Gmm2AivCompletionChannel](../../common/csrc/kernels/mega_moe/common/gmm2_aiv_completion.hpp)。A8W4 保留原来的 slice 调度。GM 序号表示已提交，AIV1 等到 FIX 发出的 FULL 后才能确认写回完成。

A4W4 由 [UseDualUb](../csrc/kernels/latent_schedule.hpp) 按本次调用的实际行数 B 选择路由 GMM2 的写回方式。GMM1 仍由 AIV0 做激活和量化，AIV1 做 Dispatch。

- **1 ≤ B ≤ 256** 时，AIC 通过 FixPipe 将完整的 BF16 输出 tile 直接写入单个 AIV 的 UB，省去路由 GMM2 结果的 GM 暂存和回读。每个 AIC 和配对的两个 AIV 按相同的顺序遍历本核 tile，序号跨专家和 wave 连续递增。偶数交给 AIV0，奇数交给 AIV1。每个 AIV 使用 64–192 KiB 的一块 UB，保留低地址的 Dispatch 状态，元数据从 200 KiB 开始。
- AIV 在原有 UB 使用者完成后发送 READY。AIC 等目标 AIV 的 READY，写入该 tile，再发 FULL。AIV 收到 FULL 后按原路由发送，等 MTE3 完成后才允许下一次写入。若本轮有偶数 tile，AIV0 在该轮 Combine 结束时额外通知 AIC，防止下一轮 GMM1 覆盖仍在发送的数据。没有任务的核无需握手。
- **B > 256** 时，AIV0 留给 GMM1，AIC 把路由 GMM2 结果写入 GM，由 AIV1 读取并发送。较大批量允许 GMM2 延迟多轮，双 AIV 直写会增加两阶段之间的等待。下述异步事件开关只作用于 GM 路径。

GM 路径默认逐 tile 等待 `FIX_S` 后更新 GM 序号。用 CMake 配置 `-DDEEPEP_LATENT_ASYNC_GMM2=ON` 并重新构建 `latent_megamoe_device` 可测试异步通知，切回时显式设置为 `OFF` 并重新构建。此开关不改变共享专家、分层 Combine 或原 MegaMoE 的调度。

1. AIV1 在路由循环前发出一次 EMPTY，允许配对 AIC 发布首个完成事件。
2. 每个 tile 写回后，AIC 在 FIX 队列上等待 EMPTY 并发送 FULL。AIV1 收到 FULL 后归还 EMPTY，再读取该 tile。不同 tile 写入不同的 GM 区域，因此归还事件槽无需等待本次发送结束。
3. 最后一个延迟 wave 排空后，AIC 回收 EMPTY 并执行一次通道级 `FIX_S`。没有分到 tile 的核也要回收初始 EMPTY。

通道级排空和矩阵乘对象的生命周期相互独立。当前通用路由传入空的持久化上下文，每个 problem 结束时，[CatlassMxMatmul 析构函数](../../common/csrc/kernels/mega_moe/catlass_gmm/mega_moe_mx_matmul.hpp) 仍执行 `FIX_S`。该等待落在最后一个 tile 通知之后，不计入逐 tile 的 `GMM2_WAIT_FIX`。

评估时同时检查 AIC 的 `GMM2_WAIT_FIX`、`GMM2_DRAIN`、AIV1 的 `COMBINE_WAIT_GMM2` 和关闭打点时的整算子耗时。逐 tile 的标量等待消失后，FIX 队列仍可能等待 AIV1 归还事件槽。EP8、每卡 8192 token 的 A4W4 实测中，单槽方案使平均耗时增加约 5.7%，因此默认关闭。

### 共享 GMM2 的依赖

| 执行阶段 | MegaMoE 非量化 Combine | Latent A4W4 通用 MTE | Latent A8W4 优化 MTE |
| --- | --- | --- | --- |
| 共享激活 | AIV1 在路由间隙消费共享 tile | AIV0 在路由计算前完成激活 | AIV1 在路由间隙消费共享 tile |
| 共享 GMM2 启动 | 本核路由计算排空后，AIC 等所有共享激活生产者 | 同左，复用共享 GMM1 标志的第二阶段 | 同左，使用独立激活标志 |
| 共享结果写回 | 通用后端由 FIX 写回，优化后端由 AIV1 写回 | FIX 直接写回，AIV1 继续 Combine | AIV1 归还路由 UB 后接收共享 tile，AIC 回收最后的写回许可 |
| 结果消费 | 按 token 组等待共享结果并在归并时相加 | 跨卡握手后归并，再做 RMSNorm、升维和 AddShared | 同左 |

A4W4 的共享 GMM1 标志在每次启动时清零。AIC 完成本核共享 GMM1 后发布 1，AIV0 等所有标志至少为 1，完成本核激活数据和 scale 写回后再把本核标志推进到 2。没有分到 tile 的核也要发布。AIC 读共享激活前等待所有标志至少为 2，配对的 UB 复用信号仅保护本核。输出侧保留 AIV 汇合、跨 rank 握手和升维前的条带同步。

## 条带边界精度回归

以下命令在已安装扩展的两卡环境运行。2049 行覆盖单行尾条带，2051 行覆盖 D=3584 的尾条带。A8W4 的 SwiGLU 除法与原 MegaMoE 保持一致。保留 CPU 标杆的逐元素混合误差检查，同时检查融合与串联输出。

```bash
test_ep=experiments/latent_megamoe/tests/verify_ep.py
args=(--check-shared-fusion --local-experts 3 --topk 4 --shared-experts 2)
for mode in w4a4 w4a8; do
    torchrun --standalone --nproc-per-node=2 "$test_ep" "${args[@]}" --mode "$mode" \
        --batch 2049 --output-dir "benchmark-runs/latent/stripe-$mode"
done
torchrun --standalone --nproc-per-node=2 "$test_ep" "${args[@]}" --mode w4a4 \
    --widths 4352 3584 --batch 2051 --output-dir benchmark-runs/latent/stripe-3584
```

### 复测时确认内核版本

进程启动时，构建目录下的扩展会优先从扩展自身目录加载内核。使用 `verify_prefill.py --profile` 时，每个 rank 都会对照 `/proc/self/maps` 检查实际加载的内核路径，再输出 `MAPPED_KERNEL`、本机 rank、SHA-256 和路径。若出现同名内核冲突，先检查复制到测试机的扩展及其配套内核。计时应使用无打点构建，带打点构建仅用于定位流水变化。
