# FlexBal 训练 · EP32 P50corr

## 200B 和 1T 正式验收

200B P50-corr 以 `flexbal_train` 为主。在 `p50.local.json` 将 `candidate.build_mode` 设为 `flexbal_train`。新跑默认 `--numeric-profile fp32`，使用完整 FP32 路由权重、BF16 路由及共享 GMM1 保存、FP32 四份 dW、clamp 10 和五段 UDMA。镜像需含 `cann_ops_nn` 和 `ninja` 供独立精度参考使用。

| 测试 | `--train-policy` | 容量 | 路由缩放 | 权重准备 | 前向 / 反向调度标志 |
| --- | --- | ---: | ---: | --- | --- |
| 200B 原版 `9ce76a87` 同数值对照 | `fp32_bf16_baseline` | 37888 | 2.5 | Slot 0 分阶段 | 14839 / 2494980 |
| 200B 更新版，默认 | `fp32_bf16_replay` | 37888 | 2.5 | Slot 0 分阶段 | 15607 / 2732815 |
| 200B 更新版单层 | `single` | 78080 | 1 | 前反向预注册 | 15607 / 2732815 |
| 1T 更新版单层 | `single` | 78080 | 1 | 前反向预注册 | 7415 / 3084804 |

Slot 0 回放按整网调用方式执行一层。前向准备 `phase="forward"`，反向通过 `backward_weights_provider` 在同一槽位刷新 `phase="backward"`。容量由算子自动给出，脚本核对实际值。路由缩放只在生成权重时乘一次。调度标志是期望的观测值，脚本不会通过环境变量强制开启这些路径。

新版 200B 和 1T 自动策略在反向增加 `kOwnerAllPeerGet`（位 19），允许符合条件的 FP32 副本梯度从同机和跨机来源通过 UDMA GET 归主。新锁记录 `owner_all_peer_get: true`。用同一控制器对照 `fc1a049d` 等旧 wheel 时，仅在旧版站点配置的 `candidate` 下添加 `"owner_all_peer_get": false`，分别按原值 2208527 和 2560516 校验。这个字段只描述 wheel，不能切换内核策略。旧锁无此字段时沿用旧值，补采 Timer 继承对应 Perf 锁。

以下命令在 `experiments/megamoe/scripts/p50/` 下执行。在相同控制器、镜像和同序节点上依次执行。切换版本时分别绑定对应 commit、tree、wheel 和独立发布目录。可将 `--perf-only` 换为 `--probe --probe-kind perf` 先做无卡探测，去掉 `--perf-only` 即连续执行性能与打点。

```bash
# 原版 9ce76a87
bash p50.sh --model 200b --train-policy fp32_bf16_baseline --production-policy --perf-only
# 更新版
bash p50.sh --model 200b --train-policy fp32_bf16_replay --production-policy --perf-only
# 为当前轮次补图
bash p50.sh --timer-only --reference "$RUN_ID"
# 单层预注册
bash p50.sh --model 200b --train-policy single --production-policy --perf-only
bash p50.sh --model 1t --train-policy single --production-policy --perf-only
```

对 `flexbal_train` 的 200B P50，使用自动流水和 device planner 且无逐项干预时，默认选更新版 Slot 0。也可以用站点配置顶层 `train_policy` 设定，命令行优先。`flexbal_dev` 和 `w8a8_train` 使用单层路径。手动消融请用 `flexbal_train` 或 `w8a8_train` 配合 `--train-policy single`。省略构建模式时，自动构建沿用 `full`。

新 FP32 主核测量时，每轮预热和正式采样的前向、反向分别等待上次本卡工作完成、暂停 2 ms、组内同步，随后在同流设备 barrier 后启动。只统计目标 kernel。Timer 快照使用相同的主机间隔。完整 Event 保留连续调用，包含 Slot 0 的权重准备，排除本次新增的间隔和入核 barrier。比较主核和 Event 时分别列出两种结果。

对原版和候选版使用同一控制端、同一组节点及相同命令，站点配置分别锁定各自的源码和 wheel。站点配置设 `timer_detail=false`。补图从已通过的正式运行继承模型、节点顺序和策略。

机器频繁切换时，可显式指定同柜四节点并加 `--wait-for-idle 300`。控制器先完成本次无设备探测，然后在前台等待，重新验证节点环境和设备空闲后启动。此选项适用于正式性能和补图。

两种模型使用相同的 `dev_p50_corr` 单帧。200B 为 H3584/F1792，1T 为 H7168/F2560。两者每卡 M4096、全局 E256、Top8、一个共享专家。按 864 TFLOP/s/卡计算，理想 F+B 为 4.9325 和 14.0929 ms。

200B 的设备规划在跨节点搬运时允许每个 owner 保留总计最多 256 行的小片段。1T 的该预算为零。独立 CPU 模型按原始 Top8 计算 1T 的分配，再逐槽核对设备结果。此冻结输入的 200B 和 1T 分别有 28 和 33 个副本，峰值接收量分别为 32928 和 32768 行。

每种模型通过 `compare.py` 校验配对。至少传入三组 `--ab 原版目录 候选目录`，每个参数引用一个独立的已通过运行。原版波动由配对中的多个原版结果估计，也可另传 `--aa 原版目录 原版目录` 提供独立对照。各组保持同一输入、物理放置和八项输出。结果记录主核与完整 Event 的 P50/P95 时延变化、原版波动和验收判定。

## 历史诊断选项

反向按块就绪的代码改动、传输开关和验收口径见 [EP32 反向流水交接](READY_GRAD.md)。

在已部署的 Linux Share 目录前台运行。控制端只需要 Python 3.11、Bash 和系统 OpenSSH。使用本人账号，按系统提示完成各节点登录，密码不写入代码或配置。用户离开或需要让机时按 Ctrl+C，控制器只收回本轮带唯一标签的容器。

```bash
bash p50.sh
bash p50.sh --nodes lab1-1,lab1-2,lab1-5,lab1-6
bash p50.sh --probe
bash p50.sh --perf-only
bash p50.sh --timer-only --reference "$RUN_ID"
bash p50.sh --pipeline legacy
bash p50.sh --pipeline optimized
bash p50.sh --planner owner_cost
bash p50.sh --perf-only --bwd-qp4
bash p50.sh --perf-only --bwd-w1-mte
bash p50.sh --bwd-qp4 --bwd-w1-mte
```

每行是一个独立命令。默认 `auto` 使用 `device` 加 proportional，按顺序启动正式版和详细打点版。单次验收用第一条即可。若只需补图，传入已通过且设备释放完整的正式版本运行 ID。补图校验提交、树、协议文件哈希、镜像、同序节点、路由、放置及输出。脚本改过也会拒绝复用。默认不补跑旧版对照。

反向传输开关只适用于 `auto` 或 `optimized`。默认自动调度时由算子选路。手动消融时控制器向容器明确传入 0 或 1，未选择的开关按关闭处理。单独补图时，未指定的开关沿用 `--reference` 中的值，显式指定的值必须与其一致。每卡 `*/raw/report.json` 的 `native.backward_transport_flags` 来自精度阶段的实际反向发射，`transport_samples` 在 Event、主核或 Timer 采样窗口结束后各读取一次最后一次发射。QP4 占位 0，W1 MTE 占位 1，双开值为 3。流水掩码保持 31/15。无卡探测只检查接口和容器设置。

## 如何判断本轮是否有效

1. 所有节点须能写同一个 NFS 目录，数据网卡、地址及镜像通过检查。只从一个机柜选 4 台，每台 8 卡，排除 04。两段作业分别检查设备健康、npu-smi、fuser 和驱动预留。找不到合格节点会返回 75，不在后台轮询。运行中出现外部占用即让机。单次设备容器限时 600 秒，编译和离线解析另计。
2. `--probe` 不映射 NPU，用 CPU 容器加载两份 wheel，校验源码、二进制、冻结输入、辅助函数和四端共享读写。可在设备繁忙时使用。成功只说明环境已准备好。检查期间请保留终端，不要用断开式会话启动。
3. 测试为 V2.3 `dev_p50_corr` 单帧。EP32，每卡 M4096，H3584，F1792，E256，Top8，本地 8 个归属专家及 1 个同宽融合共享专家。接收容量见上表。使用 2D MXFP8、BF16 master、完整 FP32 TopK 权重，路由及共享 GMM1 保存 BF16，四份 dW 直接写回 FP32，UDMA 掩码 31，SwiGLU clamp 10，缩放见上表。冻结路由覆盖输入生成函数的占位 IDs。
4. 每个 rank 在预热前核对同一物理放置的 8 项输出，包括共享专家两个梯度。每个归属专家再与不拆分的 dW1、dW2 比较，相对 L2 上限 2%。CPU 根据实际物理槽重建整张分配矩阵。只比较副本总数不足以通过。
5. 正式版关闭 Timer，完整 Event 和带发射前同步的主核 Profiler 独立采样，各自 5 次预热、30 轮有效样本。每轮先在同卡配对 F+B，再取 32 卡最大，最后计算 P50/P95。每次主核前向和反向先同步本卡，等待 2 ms，再做组内 barrier，包括预热和 Timer。主核排除等待和同步，Event 保留原有完整层边界。每卡峰值 864 TFLOP/s，有效前向 FLOPs 为 `6 × 4096 × 9 × 3584 × 1792`，反向为其两倍。主核和 Event 分别报告，以 P50 为 MFU 分母。
6. Timer 版打开 Detail。精度、Profiler、无插桩及设备入口对照之外，只对一套匹配的 F+B 使用 TimerCapture。校验 32 卡同一放置和全部结果摘要，解析 96 条轨道/卡，拒绝缺卡、缺轨、非法时间和溢出。每卡独立归零。软件提交窗口不能直接解释为链路耗时。
7. 打开 `results/<run_id>/index.html`。完整验收要看到 `status=passed`、正式成绩可用、`timer_rendered=true`、两阶段释放通过。单独 `probe passed`、单独正式版或中途退出都不构成完整验收。主核 80% 对应前向 2.0552 ms、反向 4.1104 ms、配对 6.1656 ms，目标与实测分开记录。

收尾时若日志出现 `WAIT_FOR_DRIVER_TEARDOWN`，该节点曾在同一快照确认本轮容器持有全部 8 卡，此时完整的 32 卡报告已写入且与源码锁和阶段一致。仅当全部卡健康空闲、进程与 fuser 均为空、只剩未映射的 `ns id 0` 预留时，允许一次最多 4 秒的复查。匿名预留不证明归属。新增占用或超时均失败，仍须容器正常退出、四机独立复核全部释放并通过原始结果校验。

## 从报告定位问题

| 文件 | 内容 |
|---|---|
| `source_lock.json` | 算子提交和树、控制端版本、各协议文件哈希、路由与镜像、两份 wheel 和原生库哈希 |
| `accuracy.json`、`perf/raw/checks.json` | 精度摘要与逐 rank 证据。未过精度门限不得计时 |
| `performance.csv`、`perf/samples.csv` | 两种范围的分位数、卡间最大值和最慢卡 |
| `timer/forward.html`、`timer/backward.html` | 默认隐藏等待，可选 rank、核组、专家与 wave，点击事件查看详情 |
| `timer/forward_full.html`、`timer/backward_full.html` | 含等待和父窗口的原始时间线 |
| `timer/activity.json`、`timer/timer_audit.json` | 实际触发次数、同核等待区间并集、已标注净工作和未标注区间 |
| `timer/{forward,backward}.json.gz` | 默认 Perfetto 轨迹。每卡 96 条单层核轨道，已记录的等待保留为原时间轴上的空白 |
| `timer/{forward,backward}_full.json.gz` | 完整 Perfetto 数据，含等待、嵌套区间和主核边界，供诊断 |
| `timer/raw/timer/`、`*/raw/rank_*_profiler.json` | 原始二进制记录和 Profiler。原始数据留 Share |
| `release.json`、`logs/` | 各阶段节点退出、独立释放复查、设备检查和错误日志 |

## MindStudio Insight 导入检查

解压默认的单层 JSON，单独导入一个文件，等解析结束再切换。每卡从 `group_00 AIC` 到 `group_31 AIV1` 共 96 轨，编号规则为 `tid = 3 × group + 1/2/3`，分别对应 AIC、AIV0、AIV1。如果出现裸数字或缺少核组，先检查 JSON 和已完成导入的缓存。

```bash
python check_tracks.py backward.json --db backward_mindstudio_insight_data.db
python check_tracks.py backward.json --rank 29
```

第一条逐轨检查名称、事件数和嵌套深度。第二条在文件旁生成独立的 `backward-R29.json`，保留原始 rank 编号和相对时间。若 JSON 通过而缓存缺轨，关闭该轨迹，备份移走对应的旧缓存，再重新导入 JSON。

## 实现边界

- `auto` 和 `optimized` 都遵守形状、共享专家、注册权重、非环形缓冲和传输约束。该用例要求前反向掩码分别为 31 和 15。掩码指发射选择，条件工作量通过 Timer 事件单独核实。零次表示这次没有记录到该项执行。保留八个注册权重平面，禁止额外的本卡发布 kernel。
- Native 保留上游自适应波宽。注册权重的 FlexBal 前向使用六行组和 24 行 GET 窗口，按完整行组调度 GMM 和激活，副本 FIX 合批，非环形 Combine 最多保留四波，按就绪行组查找。每四个 token 的 32 个接收标记和共享输出都就绪后才允许提前折叠，最终屏障后补齐。
- 反向以 dZ 行组和归约条带为依赖。满足单源、无自定义 QP、MXFP8 等条件才允许放宽至 128 行 dY 窗口。保留完整 K 维和原累加次序。区分 dX 发送、队列退休、1024 行 dP 页、提前归主与协作接管。按依赖选择借用任务，不保证每个条件分支在每一帧都有工作。
- `legacy` 关闭本批流水开关，保留注册槽和上游更新。它与历史代码版本有差异。开发环境可用 `DEEPEP_MEGAMOE_FLEXBAL_DISABLE` 指定逗号分隔的 `produce,fix,combine,fold,shared,grad,dx,dp,owner`。F3 和 F4 共用 combine。预就绪诊断可设 `DEEPEP_MEGAMOE_FLEXBAL_DIAGNOSTIC=inputs|activation|publish`。正式脚本清除消融和诊断设置。
- `owner_cost` 是可选的确定性搜索，按归主峰值、跨节点副本数、副本数及分块浪费排序，无合法改进就保留原放置。CPU 参考在 `owner_cost.py`。不要将其与默认流水同时更换后归因于单一改动。

## 部署与更新候选

已有 Share 部署可以直接运行。仓库只包含代码，`p50.local.json`、原始路由和构建依赖由实验环境提供。不要提交账号配置、路由、wheel、二进制或原始输出。

- 将本目录作为 Share 下的 `p50/`，将其中的 `p50.sh` 复制到上级。根目录放站点配置 `p50.local.json`，控制机可通过 `P50_CONFIG` 指向同配置的本地副本。每台机器使用同一份脚本，控制端会检查入口哈希。修改脚本后同步更新 Share 副本。
- 配置中的 `root`、`account`、`group`、`interface`、`image`、`nodes` 来自站点。每个节点提供 `ssh_host` 和 `data_host`。可选的 `share_host` 用于读写小文件，不能改变 rank 顺序。在添加机柜前先核实 Share 写权限、数据面拓扑和镜像。
- `inputs.directory` 下提供 `routes/dev_p50_corr.npy` 和 `meta/dev_p50_corr.npz`。文件 SHA256、专家计数、Top8 去重、未均衡最大接收行数和物理分配均独立校验。
- `candidate.commit` 和 `candidate.tree` 指向已提交的原生代码。更新算子先在有该提交的主机以 `git bundle create <绝对路径> HEAD` 保存自包含 bundle，再用 `git rev-parse HEAD 'HEAD^{tree}'` 和 `sha256sum` 更新锁。对应的 `candidate.perf_release` 和 `candidate.timer_release` 分别指向根目录下的 `releases/<完整SHA>-perf` 和 `releases/<完整SHA>-timer`。保留历史目录，避免覆盖正在使用的产物。只改测量脚本时保留已有算子锁，单独记录 `controller_commit`。
- `build.bundle`、`build.bundle_sha256` 指向新包及其摘要。`build.base` 和 `build.reference` 分别提供已锁定的编译模板与依赖目录。CPU 构建先校验原模板的 SHA-256，生成脚本时移除旧版发射屏障的编译参数及元数据检查。构建仍校验依赖、Git 树、安装后各原生库及 Timer/Detail。发射屏障由运行时 `DEEPEP_MEGAMOE_LAUNCH_BARRIER` 控制。主核采样和打点自动开启，独立 Event 采样关闭。验收按实际 profiler 事件检查同步次数和顺序。编译临时目录带 `.build-`，成功才原子发布带 `ready` 的目录。复用时逐台检查。
- 统一分支按模式核对 wheel 与安装目录的原生库 SHA-256。`flexbal_train`、`flexbal_dev` 核对 3 份，`w8a8_train` 核对 5 份，`train`、`full` 核对 7 份。多库包中 P50 通过 `_flexbal.api._extension()` 选取实际执行的 FlexBal 扩展，Timer 同时验证该扩展和设备库的哈希。旧的三库证明不能复用到新的多库包，需要重新生成对应的 `native-proof.json`。
- 编译缓存缺失时，脚本会在合格机器上进行无卡构建。要提前准备，可先执行 `bash p50.sh --probe`。与其它用户错峰时，以实际可用的完整四机为准。没有四机时不要降为 EP8/16 后沿用原有结果标签。

### 无卡回归

在 `experiments/megamoe` 目录使用已装好测试依赖的环境执行。

```bash
python -B -m unittest discover -s scripts/p50 -p 'test_*.py' -b
python -B -m pytest -q tests/w8a8 tests/bf16 tests/commbench
```

`FLEXBAL_TEST_META` 可传多个按系统路径分隔符连接的 npz，附加到 C++ 与 NumPy 的 Planner 对照。Timer 的合成二进制只用于协议和可视化回归。真实设备是否执行了新流水、精度如何及 MFU 是否达标必须查看同一次正式验收记录。
### 旧数值协议

- `--train-policy single --numeric-profile legacy --production-policy` 保留旧单层 BF16 舍入路由、MXFP8 路由保存、BF16 共享保存、BF16 dW 和 clamp 0。
- 旧 `fp32_baseline` 和 `fp32_replay` 表示早期 BF16 舍入路由、MXFP8 路由保存、clamp 10 和 FP32 dW 的 Slot 0 实验。仍只接受性能或性能包探测。未标注新版配置的历史报告按原协议读取。
- `compare.py` 允许显式 `fp32_bf16_baseline` 对 `fp32_bf16_replay` 的预期调度差异。两侧仍须通过各自的调度和精度校验，且路由、物理放置、数值、计时、镜像和 256 项输出证据必须一致。不同容量、缩放、权重准备方式和计时协议的结果分开报告。
