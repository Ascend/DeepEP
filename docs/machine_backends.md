# Mesh+PCIe、Mesh+Clos 与 Global Clos

一个安装包包含两个独立实现，共用 `dependencies.lock.json` 固定的 CANN SHMEM。
Mesh+Clos 保留本仓已有的 HT、LL、
实验组件和接口限制。Direct 实现包含 V1 Buffer、V2 ElasticBuffer、
MTE/UDMA、fresh/cached、FP8/BF16、permute/unpermute 以及资源接口。
各实现继续使用自己的 kernel、工作区、QP 调度和 handle，功能范围不互相推导。
Mesh+PCIe（`mesh_pcie`，当前适配 board `0x6c`）使用 Direct 的 MTE kernel，
Global Clos（`global_clos`）使用 Direct 的 UDMA kernel，不复制公共实现或 SHMEM。
Global Clos 自动 rank 调度按需建立 QP0。各 EP 规模的 XOR 映射、通道数和日志核对方法
见[通道复用设计](global_clos_qp_reuse.md)。

V1 的统一入口为 `deep_ep/buffer.py`，V2 的统一入口为
`deep_ep/buffers/elastic.py`。拓扑入口和公共实现目录如下：

```text
deep_ep/backends/
├── mesh_pcie/       # Mesh+PCIe：同机和远端映射检查，选择 MTE
├── mesh_clos/       # Mesh+Clos：域内 Full Mesh，域间 Clos
├── global_clos/     # Global Clos：选择 UDMA
└── direct/         # Mesh+PCIe 与 Global Clos 共用的接口、资源和调度实现
```

“域”表示物理互联域，不是 EP、TP 或 PP 进程组。`direct` 是内部实现名称，
表示按 EP peer 直接组织通信，不表示物理直连，也不是第四种 `machine_type`。
Mesh+PCIe 当前仍要求已适配的四卡 Mesh 产品、同机 EP 和有效的远端内存映射；
名称调整不扩大硬件支持范围。构造时选择一次后端，
后续 dispatch/combine 直接调用对应实现。Python 公开入口统一为 `deep_ep`；
V1 的 `deep_ep.buffers.legacy` 仅保留兼容导入，不存放另一份算子实现。

旧的 `ascend_deepep` 及其 `buffer`、`elastic`、`config`、`event` 等公开子模块
作为兼容入口转发到同一套实现，构造 Buffer 时仍自动选择机型。兼容映射集中在
`ascend_deepep/__init__.py`，旧子模块动态注册，访问导出对象时才加载对应实现，
不再为每个旧路径保留单独的转发文件。兼容入口不包含
另一份原生库，也不恢复已移除的参数。安装时同一 Python 环境只保留一种 DeepEP
发行包；官方 DeepEP 与本仓共享 `deep_ep` 导入名，应使用独立环境。

公开 Config 默认使用 32 AIV。Clos V1 未传 Config 时使用 `set_num_sms` 设置的
当前核数，初始值为 32；V2 fresh dispatch 的默认核数为 32，cached dispatch 和
combine 未指定核数时沿用 handle 中的核数，包括显式 64 核的 handle。
显式核数继续校验；Mesh+Clos 的调度不受这一默认值调整影响。

## 构建

继续使用本仓的[编译安装流程](build.md)，同一 Python 环境需有匹配的 Torch/torch_npu。
Mesh+Clos 和 Direct 共用一份 SHMEM SDK。
构建产物包括 `_C`、`_clos_C` 和各自的 device library；二者加载同一 SDK 的 `libshmem.so`。
`_clos_C` 和 `libdeepep_clos_kernels.so` 保留二进制名称，实际承载 Direct 的 MTE/UDMA
两条路径；源码位于 `csrc/direct/`，构建定义位于 `cmake/Direct.cmake`。
升级目录布局时应使用干净的构建暂存目录。安装会拒绝残留的旧 backend 实现，
避免将两套 Python 模块同时打进 wheel；旧机型参数仍作为输入别名接受，
识别结果、日志和新配置统一使用上表中的拓扑名称。
构建面向 Ascend950，统一使用 64-bit top-k 索引。

## 运行前检查机型

在已安装本项目的 Python 环境中，检查本机参与任务的物理卡号，例如预期全 Clos 的八卡：

```bash
python -u scripts/check_machine.py --physical-devices 0 1 2 3 4 5 6 7 \
    --expect global_clos --json machine_check.json
```

`--expect` 也可设为 `mesh_clos` 或 `mesh_pcie`，仅校验自动识别结果，不强制改变选择。
成功打印 `MACHINE_CHECK_PASSED` 并返回 0；识别失败、机型不符或各卡结果不一致返回非零。
省略 `--expect` 可先查看识别结果。报告记录识别模块的实际路径、SHA 和逐卡证据；
输出文件须不存在。无需编译或加载 native 扩展；代码尚未安装时可加
`--implementation source` 检查当前 checkout，但这不证明已安装包的版本一致。

脚本与 Buffer 共用拓扑分类逻辑，只读取 rootinfo/topo，必要时执行限时 5 秒的 DCMI
管理查询；不导入 Torch，不设置 NPU，不创建 Buffer/SHMEM 会话或分配设备内存。
卡号必须是物理 chip ID，不是 EP rank 或可见设备的逻辑编号。此检查不验证逻辑卡号映射、
链路健康或通信正确性。实际任务应使用相同代码、拓扑文件及物理设备，并通过
`buffer.machine_type` / `buffer.machine_selection` 确认最终选择。多机需每台分别检查。

## 选择后端

在调用方设置当前 NPU 后构造 Buffer。两个类均接受：

```python
buffer = deep_ep.ElasticBuffer(
    group=ep_group,
    num_max_tokens_per_rank=8192,
    hidden=6144,
    num_topk=8,
    explicitly_destroy=True,
    machine_type="auto",  # auto / mesh_clos / global_clos / mesh_pcie
)
print(buffer.machine_type, buffer.machine_selection)
```

公开 `deep_ep.Buffer` / `deep_ep.ElasticBuffer` 的通信引擎由机型决定：

| `machine_type` | 物理拓扑 | 当前通信实现 |
| --- | --- | --- |
| `auto` | 自动识别 | 应用对应拓扑规则 |
| `mesh_clos` | 域内 Full Mesh，域间 Clos | V2 使用 MTE + UDMA |
| `global_clos` | 全局 Clos 互联 | UDMA payload，MTE 元数据/本地搬运 |
| `mesh_pcie` | 域内 Full Mesh，域间 PCIe | MTE，不创建 UDMA QP/Jetty |

`auto` 读取当前物理 device 对应的 `/etc/hccl_rootinfo.json` 及其中引用的 topo 文件。
`TOPO_FILE_DESC` 按 topo 边声明解释；有 Clos 且无 NPU Mesh 的设备选择 `global_clos`。
Mesh+Clos 还需已核对的 Mesh+Clos board 规则（0x03/0x07）。完整四卡 Mesh 域与 board `0x6c`
共同选择 `mesh_pcie`；主机 NIC 的 `d2h` 声明不算 NPU Clos。
缺省文件缺失时按 DCMI board 自动选择：`0x03/0x07` 为 `mesh_clos`，
`0x46/0x48` 为 `global_clos`，`0x6c` 为 `mesh_pcie`。已有文件仍优先按拓扑判断。
板号只决定 DeepEP 后端；后续 SHMEM 根据硬件信息自动生成 RootInfo 并建链，
无需创建 `/etc/hccl_rootinfo.json`，但仍需驱动提供的 topo 文件及相应硬件查询可用。
DCMI 查询超时为 5 秒，不重试。未知 board、缺失端点、文件矛盾或
不完整拓扑报错，要求显式指定，不能仅凭“16 卡”或某一 EID 位推断机型。
`rootinfo_path="/path/to/rootinfo.json"` 可指定文件；显式文件错误不会悄悄回退。
这些信息是拓扑声明，不证明物理连接健康或带宽利用率。

现场无法自动识别且已确认机型时，可显式设置 `machine_type`。显式选择跳过
自动探测，但不修改 SHMEM 自身的拓扑初始化；依赖的驱动/SDK 仍须支持该环境。
传入 EP ProcessGroup/MPI communicator 时，构造阶段先核对全组的后端选择和探测错误，
再进入 SHMEM 初始化。保留 Mesh+Clos 的显式 rank/world_size/MPI 启动方式；没有 EP group 时
不增加框架进程组，调用方须保证全体 rank 选择一致。

后端只在构造时选择一次。全 Clos 按实际 EP group 的 rank 数工作，保留单服务器
16 卡，不加入 `rank // 8` 的分组假设。rank ID 和物理 device ID 不是同一个编号。

**EP 组的主机分布**

传入 EP 组时，各 rank 在核对后端选择的同一次交换中附上本机的 Linux boot ID
（系统本次启动的标识）。所有 ID 相同表示同机，出现多个不同的 ID 表示跨机。
显式指定 `machine_type` 时也会检查主机分布。

- **Mesh+PCIe** 只支持同机。跨机或任一 rank 读不到 boot ID 时，在初始化 SHMEM 前报错。
- **Global Clos** 同机和跨机都用 Direct UDMA。沿用按 EP 规模和通信预算选择的调度。
  若有 rank 读不到 boot ID，省略主机分布信息，调度方式不变。
- **Mesh+Clos** 要求所有 rank 都能读取 boot ID。跨机时仍用 Mesh+Clos。
  V1 `Buffer` 只初始化单域 MTE 资源。V2 [`ElasticBuffer`](elastic.md) 根据各 rank
  所在的主机配置发送队列。

确认跨机后，`buffer.machine_selection` 增加 `cross_host=True` 和 `ranks_per_host`。
主机按首次出现的顺序从 0 编号，`ranks_per_host` 按此顺序记录每台主机的 rank 数。
Mesh+Clos 还用 `rank_hosts` 按 EP rank 顺序记录主机编号。例如 rank 0～3 分别在
A、B、A、A 上，两个字段依次为 `[3, 1]` 和 `(0, 1, 0, 0)`。同机或未传 EP 组时省略这些字段。

**Mesh+Clos V2 的跨机处理**

高吞吐（HT）路径按 `rank // 8` 划分逻辑 Mesh。例如 EP16 的两组分别是 rank 0～7
和 8～15。下面两种排列的 `ranks_per_host` 都是 `[8, 8]`，但组内的主机分布不同。

| EP16 的 rank 排列 | 逻辑 Mesh 的位置 | UDMA 发送队列 |
| --- | --- | --- |
| rank 0～7 在 A，8～15 在 B | 第一组在 A，第二组在 B | 同一发送通道的不同对端可共享队列 |
| 偶数 rank 在 A，奇数 rank 在 B | 两组都跨机 | 每个对端使用独立队列 |

只要一个逻辑 Mesh 跨机，整个会话就关闭对端间的发送队列共享，避免多个核同时写同一队列。
两种排列在构造时都要核对 SHMEM 为每个对端登记的 MTE 访问能力。

- **HT** 同组跨机时，Dispatch 发送特征、Combine 收发专家输出都用第 0 号队列对（QP0）。
  例如 rank 0 发往 rank 1 时，只有第二种排列需要核对该 QP0 是否通往 Clos。
  支持低时延（LL）的会话在首次 HT Dispatch 时核对，其他会话在构造时核对。
- **LL Dispatch** 首次跨机调用时，各 rank 分别建立对端地址表并提交上传到 NPU。
  全组只交换准备状态，全部成功后各自缓存地址表。

显式选择 Clos 的 V1 示例：

```python
config = deep_ep.Config(num_sms=32)
num_bytes = config.get_nvl_buffer_size_hint(
    6144 * 2, ep_group.size(), 8192, num_topk=8, use_fp8_dispatch=False, machine_type="global_clos",
)
buffer = deep_ep.Buffer(
    ep_group, num_nvl_bytes=num_bytes, explicitly_destroy=True,
    machine_type="global_clos",
)
```

Direct V1 和 V2 使用相同的容量计算。V1 指明 dtype 时传 dispatch 的实际行字节数，例如
FP8 用 `hidden`，BF16 用 `2 * hidden`。沿用 V1 三参数调用时，传所有操作中的最大行字节数，
例如 BF16 combine 用 `2 * hidden`。这种调用会为两种传输和可选的 top-k、scale 预留容量。
V2 的 `get_buffer_size_hint(..., machine_type=...)` 同样选择 Buffer 使用的后端。
Global Clos UDMA 的 payload 直接写最终 GM，Mesh+PCIe MTE 保留接收中转区，两者都为 BF16 combine
留出空间。容量查询在本地完成。V2 还可在构造时直接按 shape 计算。
Mesh+Clos 保留其 endpoint/MPI bootstrap；Clos 保留默认 UID 与显式 `shmem_ip_port` 方式。

## 全 Clos 超时配置

在创建 Buffer 前为各 rank 设置相同的环境变量。两个变量均接受正整数，单位为秒。

| 环境变量 | 默认值 | 等待范围 |
|---|---:|---|
| `DEEPEP_NPU_TIMEOUT_SECONDS` | DeepEP 设备轮询 10 秒，SHMEM 设备同步沿用 SDK 设置 | Dispatch/Combine completion flag、FP8 scale ready，以及 SHMEM 集合和本卡软件同步 |
| `DEEPEP_CPU_TIMEOUT_SECONDS` | 120 | Fresh Notify 后，CPU 等待映射到 Host 的接收计数 |

`Buffer` 和 `ElasticBuffer` 的初始化参数 `shmem_init_timeout_secs` 默认 600 秒，
用于 SHMEM 初始化、创建和 bootstrap 控制操作。设备同步超时由上表中的 NPU 环境变量控制。

`DEEPEP_NPU_TIMEOUT_SECONDS` 显式设置时接受 1–4294 秒，DeepEP 和 SHMEM 使用同一阈值，
各自从进入等待时开始计时。SHMEM 在首次成功初始化时锁定进程级阈值，活跃实例存在时
不接受不同的显式配置。变量未设置时，后续 SHMEM 实例继承进程中已锁定的阈值。

设备超时直接打印阶段、rank、`aiv_core_idx`、等待对象、`timeout_s` 和 `elapsed_us`，
随后触发设备异常。Ascend950 的 `elapsed_us` 由系统计数器差值除以 1000 得到。
SHMEM 同步超时通过 `SHMEM_SYNC_TIMEOUT` 打印对应 PE、核、等待阶段及信号值后触发设备异常。
CPU 超时向 stderr 打印第一个未就绪的计数槽位和耗时，随后抛出异常。

CPU 阈值适用于默认 Host polling 路径。`DEEPEP_CLOS_NOTIFY_HOST_POLL=0` 或映射不可用时，
计数回读走同步拷贝，不使用这个阈值。NPU 阈值不覆盖硬件同步指令或 SHMEM 的独立 quiet。
同步超时后，由作业管理器停止失败通信组的所有 worker，并在新进程中重建通信组和 Buffer。

## 全 Clos 精度与带宽测试

Clos 提供以下精度与带宽测试入口：

```bash
python benchmarks/clos/bench_v1_bandwidth.py --ep-size 8 --output clos_v1_ep8
python benchmarks/clos/bench_v1_bandwidth.py --ep-size 8 --aiv 16 --notify-aiv 32 --combine-aiv 8 --reduce-aiv 32 --output clos_v1_split
python benchmarks/clos/bench_v2_bandwidth.py --ep-size 8 --output clos_v2_ep8
```

每个入口默认使用 32 AIV，覆盖 BF16/FP8 × 展开/不展开共 4 组配置，每组先做精度
检查，再测 fresh dispatch、无权重和带权重 cached dispatch、无权重和带权重 combine。
`cached-dispatch` 仅发送 payload 和可选的 scale。`cached-dispatch-weighted` 复用原路由，将权重翻倍后检查接收结果。
报告按实际打包路径统计远端索引和权重字节。通道打包按每行 K 个槽位计算，稀疏发送按有效槽位计算。旧版四项采样仍可用 `--report-only` 重算。
可通过 `--aiv 20` 指定核数；`--dtypes bf16 --expand 0` 可缩小功能组合。
保留 token/hidden/top-k、路由分布、bias、多机和报告重算选项。
V1 和 V2 均可用 `--combine-aiv` 指定 Combine 通信和独立 Notify 的核数，用 `--reduce-aiv` 指定归约核数。
两者默认各自继承当前用例的 `--aiv`。两套脚本中，`--aiv` 控制 SIMT Layout 和 Dispatch 通信，`--notify-aiv` 控制首次 Notify。展开时 Permute 和 Unpermute 默认用 64 核，受设备与构建上限约束。
每次预热、profiler 采样和调用方计时前，先按配置完成 L2 清理，再在已有通信流上执行全 rank 屏障并等待完成。清理和屏障均在计时区间之外。此顺序适用于四种算子。
报表中 `num_channels` 记录首次 Notify 的逻辑通道数，`notify_aiv` 对应每个算子的实际 Notify 核数。重算旧 V1 报表时沿用采集时的核数和同步方式。
通信带宽只用 `comm_us` 作分母，`notify_us` 和 `reduce_us` 单列。V1 的 `combine_with_reduce_us`
为 Unpermute、通信和归约的耗时之和，不含 Notify。用 `--report-only` 重算旧版 V1 融合结果时，
保留 `fused_combine_us`，独立通信和归约耗时显示为 N/A。

全 Clos 的 EP256 和 EP512 使用两档 UDMA peer 调度。Dispatch 和 Combine 根据通信核数自动选择每核的
远端 rank 数，跳过本 rank。每个发送核独占一个 QP，复用同一 Buffer 切换核数时无需重建连接。

| EP | 通信 AIV（偶数） | 每核最多负责的远端 rank | 最后一个发送核负责的远端 rank | 发送 QP 数 |
| --- | --- | --- | --- | --- |
| 256 | 8～30 | 32 | 31 | 8 |
| 256 | 32～64 | 8 | 7 | 32 |
| 512 | 8～30 | 64 | 63 | 8 |
| 512 | 32～64 | 16 | 15 | 32 |

16 核调用仍启动 16 个 AIV，其余 8 个可承担元数据或本地拷贝工作。
初始化只预留[两档发送计划的并集](global_clos_qp_reuse.md)。EP256 的 P32 与 P8 每 rank 共 446 条逻辑通道，
其中 32 条使用 QP0。EP512 的 P64 与 P16 每 rank 共 894 条逻辑通道，其中 64 条使用 QP0。

V2 的 `do_expand=False/True` 共享上述调度。Dispatch 的载荷仍直接写入接收张量。
V1 和 V2 的 peer UDMA 紧凑 Combine 都按 `token_capacity × min(EP, 预留 topk)` 计算回传行数。
V1 使用带 `topk_idx` 的首次 Dispatch 所返回的原始 handle，拆分后的两个 kernel 复用同一份回传偏移表。
容量查询未指定 topk 时，V2 预留 32，V1 为仅提供 rank 掩码的调用按 EP 分区保守预留。

EP512 默认在非图捕获的 fresh Dispatch 和持有完整路由计划的带权 cached Dispatch 中
按通道打包元数据。每核只加载自己负责的 Peer 的 token 列表，同一个输入块的 TopK 索引和
权重由这些 Peer 共用。Ascend950 上，8、16、32 核在带权 TopK8 下均可采用 128 个 token
的双缓冲分块。TopK 较大时根据 UB 余量缩小分块。

打包只传输有效行，发送暂存区仍按每个 Peer 和通道的最大行数预留。fresh 和带权 cached
分时复用 SHMEM 尾部。EP512、每 rank 16384 个 token、H=7168、K=8、int64 索引时，
`ElasticBuffer.get_buffer_size_hint()` 给出的 BF16 和 FP8 容量分别为每 rank 1800 MiB
和 5700 MiB。FP8 估算按最多 128 列 scale 预留。

上述容量已包含打包区。32 个通道的带权 Dispatch 需要 768 MiB 的打包空间，其中索引占
512 MiB，权重占 256 MiB。Handle 不持有这块空间。若手动指定的容量只够容纳接收区，
或打包区与输入重叠，fresh 会在通信流上临时分配张量，带权 cached 的打包路径会在
启动 Notify 前报错。详见[接口说明](api.md)。

带宽测试使用 `--ep-size 256 --aiv 8 16 32` 或 `--ep-size 512 --aiv 8 16 32` 可覆盖两档发送策略及 16 核复用。EP512 默认 32 台、
每台 16 rank。每台 8 rank 时用 `--nnodes 64`，各节点的 `--node-rank` 为 0 到 63。
EP256 默认 16 台、每台 16 rank；每台 8 rank 时用
`--nnodes 32`，各节点的 `--node-rank` 为 0 到 31。EP32 默认两机、每机 16 rank；
每机只有 8 卡时显式设置 `--nnodes 4`。所有节点
使用相同的 `--ep-size`、`--nnodes`、`--master-addr` 和 `--run-id`，分别设置
`--node-rank`。例如两机时在 node0/node1 分别执行以下命令并替换 node-rank：

```bash
python benchmarks/clos/bench_v2_bandwidth.py --ep-size 32 --nnodes 2 --node-rank 0 \
    --master-addr <NODE0_IP> --run-id clos_v2_ep32 --output clos_v2_ep32_node0
```

两个入口共用四个辅助模块：`bandwidth_multinode.py` 负责多机协调与结果收集，
`route_workloads.py` 负责路由生成，`profiling.py` 负责采样执行，
`stage_metrics.py` 负责采样标记、profiler 解析和阶段指标统计。

V1/V2 带宽脚本在每轮预热和 profiling 调用后等待本卡 NPU 执行完成，再提交下一轮，
避免未完成输出和分配持续积压。该 Host 等待位于采样结束标记之外，不计入 kernel
带宽分母；报告通过 `sampling.host_sync_each_iteration=true` 记录此测量方式。
V1 和 V2 的上述五项操作在每轮预热、profiling（含边界保护轮次）和独立 Event 计时前，
先按配置清理 L2，再通过 `stream_barrier` 等待本卡 NPU 并对齐通信组的所有 rank，随后开始计时。
L2 清理与外层同步均在计时区间外。报告通过 `all_rank_sync_each_iteration=true` 标识
这一采样方式，旧报告仍按其原有顺序解析。
SHMEM Host barrier 内部的设备 barrier kernel 仅在采样区间之外排除，原始 profiler 仍保留它。
它减少 rank 间的启动偏差，但不保证 kernel 同时启动；不同对齐条件下的性能需区分比较。

Direct 原生实现集中在 `csrc/direct/`：`bindings/` 提供 Python 注册，`runtime/`
管理 Buffer 和 SHMEM，`ops/` 处理参数、tensor 分配和 kernel 下发，`common/`
存放 host/device 共用定义。设备实现位于 `kernels/`，按 dispatch、combine、notify、
permute、unpermute 分组。`ops/stream_allocator.h` 由 V1/V2 共用，保持分配流与
执行流的生命周期约束。dispatch/combine 中无 `_udma` 后缀的通信 kernel 使用 MTE，
带 `_udma` 后缀的 kernel 使用 UDMA；`ops/launcher.cpp` 按选定引擎下发。

## Mesh+PCIe：四卡 Mesh 与跨域 PCIe

V1 Buffer 和 V2 ElasticBuffer 均支持 `machine_type="mesh_pcie"`。自动识别或显式
指定后固定使用 MTE，无需传入引擎参数。UDMA token 调度会在初始化前集体报错；
当前适配只支持同机 EP ProcessGroup/MPI communicator。

```python
buffer = deep_ep.ElasticBuffer(
    group=ep_group,
    num_max_tokens_per_rank=8192, hidden=6144, num_topk=8,
    machine_type="mesh_pcie", explicitly_destroy=True,
)
assert buffer.transport == "mte"
```

初始化前比较组内 Linux boot ID；缺失或不同则拒绝，不用 hostname 或 rank 编号猜同机。
SHMEM 初始化后、DeepEP 算子启动前，逐 peer 查询 metadata/workspace 的 Runtime 内存范围。
地址仅非空不足以通过：映射必须覆盖整个区间，查询不支持、失败或范围不足均集体报错并
释放本次 native 资源，不回退为盲读。失败路径不执行 DeepEP 的设备 barrier。
这些检查只在构造阶段运行，fresh/cached 热路径、分核及通信同步不变。

此变更需要按原构建流程重新编译安装 native 扩展；旧库缺少查询方法会拒绝初始化。
映射存在不等于物理链路健康或已验证性能。Mesh+PCIe 域内 EP4、跨域 EP8/EP16、多组 EP4 的
NPU 精度与稳定性尚待实机验证；不能将 Mesh+Clos 环境结果视为 Mesh+PCIe 验证通过。

## Global Clos V1 和 V2 的 Notify 与通信核数

UDMA peer 路径的 fresh Dispatch 默认使用 32 个 Notify AIV 和 32 个逻辑通道。
V1 在 `get_dispatch_layout` 和 `dispatch` 分别传入 `config`，V2 在 `dispatch` 传入 `num_sms`。两版默认共用 SIMT Layout。
V2 显式启用融合 Layout/Notify 时，整个融合 kernel 使用 Notify 核数。发送 P/W/Q、visit 和 QP 分配仍按通信核数选择。

```python
recv_x, recv_topk, recv_weights, handle, event = buffer.dispatch(
    x, topk_idx=topk_idx, topk_weights=topk_weights, num_experts=256,
    num_sms=8, notify_num_sms=32, do_expand=True,
)
# handle.num_sms == 8; handle.num_channels == 32
```

`notify_num_sms=None`（省略）在 fresh UDMA peer 调用中取32，在 cached 调用中继承
handle 的 channel 数；显式0在 fresh 调用中跟随 `num_sms`，在 cached 中仍继承 handle。
非零值使用设备支持的8～64之间偶数，所有 rank 必须一致。cached 调用不能改变 channel
布局，纯同步 cached notify 跟随本次调用解析后的 `num_sms`，与逻辑 channel 数独立；
plan 如需重建则按逻辑 channel 数启动。
V1 的 cached Dispatch 通过 `config` 选择通信核数，V2 可显式传入不同的 `num_sms`，省略或传 0 时继承 `handle.num_sms`。
例如首次使用 64 个 Notify 核后，缓存调用可以只用 8 个通信核，保留原来的 64 个逻辑通道。
普通展开和非展开都支持；展开路径统一先完成 unpermute，再提交 combine。
MTE 和 token 调度要求 Notify 与 Dispatch 通信核数一致。

V1 和 V2 的 UDMA peer Dispatch 统一按整个逻辑通道发送，覆盖两版的 BF16、FP8 和 V1 的 FP16。
Fresh 读取本次 Notify 的路由计划，Cached 和带权 Cached 复用 handle 中的计划。发送核按每个 peer 的有效行数
轮转，同一轮批量加载多个 peer 的索引。每个 peer 的 UB 窗口容纳 256 个索引，超出时
按有效行偏移继续加载。一个通道内若只有 20 个命中，即使源 token 横跨 512 行，
该 peer 的索引也只加载一次。每次访问的 WQE 上限和目标行顺序保持不变。
FP8 的一个索引对应一行数据。启用 scale 打包时，先提交 `x`，再按 peer 合并连续的 scale。
单 worker 发送整个 peer，双 worker 各发前半或后半段逻辑 Channel。每个非空区间用一条 WQE，
超过 256 MiB 时按完整行拆分。只有辅助核清零并发布各自的就绪信号。发送核从 UB 前缀中找出
自己负责的非空 Channel，按 `(peer * num_channels + channel) % num_helpers` 计算辅助核编号，
合并多个 peer 对同一辅助核的依赖。没有辅助核时，每个发送核用一次 SIMT 调用收集所负责的全部非空 peer 区间。
空区间跳过数据发送，保留原有的完成标记。未打包时，`x` 和 scale 各用一个 WQE。
启用 scale 打包时，本卡也按通道使用 SIMT 收集 scale。行连续和列连续输入共用同一份路由计划，
按输入 stride 读取，直接写入最终的 `recv_x_scales`。
所有 peer 路径均已移除 `65536 / EP` 的源 token 分块限制。Notify 和 Token 调度沿用原有分块策略。

`combine_num_sms`、`reduce_num_sms` 独立控制 Combine 和 Reduce，V1 默认继承本次调用的 `config` 核数，V2 默认继承
`handle.num_sms`。独立 Notify 更快不代表完整 Dispatch 更快。通信
仍包含 metadata、本卡处理和 handle 构建。需要重新编译安装 Host/kernel 后验证精度。

普通展开路径的本地算子独立控核：`dispatch(..., do_expand=True, permute_num_sms=0)`
和 `combine(..., unpermute_num_sms=0)` 默认使用设备可用的全部 AIV，不继承通信核数。
非零值可指定设备支持的偶数核数（最少2核）；例如通信8核、本地重排32核可以设置
`num_sms=8, permute_num_sms=32`，combine 设置 `combine_num_sms=8, unpermute_num_sms=32`。
逻辑 channel、handle 的通信默认值及 reduce 核数不变。全核不保证双流端到端更快，
需要与计算重叠时可显式限制本地算子核数。
展开 combine 统一先生成连续 unpermute 输出，旧的私有 early-single 和 unpermute pipeline
实验开关会被拒绝。无需 Buffer 的独立接口见 [本地 permute/unpermute](api.md#独立-permute--unpermute)。
单独调用 `Buffer.permute/unpermute` 时，省略 `config` 同样使用全部设备 AIV；显式
`Config(num_aiv=...)` 仍优先。不再用 `Buffer.set_num_sms` 控制这两个本地算子的默认值。

unpermute 对零贡献行直接写正零；单贡献且无 payload 乘权时直接复制原始位模式，
保留负零、NaN payload，不再执行 FP32 转换和加零。带乘权或多贡献行仍按原路由顺序
在 FP32 中累加。独立返回的 FP32 权重值不属于 payload 乘权，不影响单贡献复制条件。

单卡独立算子回归入口，无需构造 Buffer 或初始化通信组：

```bash
python tests/clos/source/check_token_layout.py --device 0
```

检查 BF16/FP16、零/单/多贡献、乘权与独立权重输出、空分区、非对齐及跨 UB 分块的
hidden、负零/NaN 位模式，以及 fresh/cached permute 跨核数复用映射。

带宽入口 `bench_v1_bandwidth.py` 和 `bench_v2_bandwidth.py` 均支持 `--notify-aiv`（默认 32），
可用 `--aiv 8 --notify-aiv 0` 对照跟随通信核数的配置；`--expand 0 1` 验证两种布局。
每个 case 内的 fresh/cached/combine 复用同一 Buffer 和 handle，profiler 分别检查 notify
与通信的实际核数。本参数不改变采样、精度检查或已有多 case 的会话划分。

两个带宽入口默认测试 BF16 和 FP8。V1 还可用 `--dtypes fp16` 验证 FP16，按每元素 2 字节统计。
V1 和 V2 的 FP8 带宽测试默认使用行连续的 FP32 scale，每个 token 的 128 列量化块按顺序存放。
各 rank 的 `result.json` 在 `config.fp8_scale_strides` 记录 Fresh 和 Cached 输入在设备上的实际 stride。
对比历史数据时请核对输入布局。多 Buffer 精度测试同时覆盖行连续和列连续输入。
BF16 和 FP16 精度测试在输入末尾七列分别记录源 token 编号的四个字节、源 rank 的两个字节和
本次输入的偏移量。FP8 测试在量化后分别标记 payload 和 scale，逐字节对照 E4M3
数据并单独校验 scale，检查跨窗口错行、scale 错配和 Cached 复用旧数据。

两版带宽测试在采样前检查带权和不带权的 Combine。测试临时在专家输出的前几列写入
可区分来源的数值，未展开时按 Rank 编码，展开时按全局专家编号编码。CPU 参考值由原始
Top-K 路由独立计算，跳过 `-1`。展开时先模拟每个 Rank 的 Unpermute 和对应计算类型的舍入，
再按 Rank 升序累加。检查完成后恢复输入，`precision.json` 通过
`combine_distinct_contributors` 记录该项检查。

V1 和 V2 带宽脚本在每个配置的五个算子完成 profiler 和调用流计时后，单独对 Fresh Dispatch、
Cached Dispatch、带权 Cached Dispatch 各采样 5 次。命令不变。正常采样关闭设备计时，
诊断阶段沿用原有输入、每轮同步和 L2 刷新设置。诊断会引入额外同步，样本不计入 `summary.csv` 和带宽。

- 在输出目录查看 `dispatch_diagnostics.csv` 或 `report.json` 的 `dispatch_diagnostics`。
  每个算子按所有 Rank × 5 次 × Dispatch AIV 数汇总，包含未参与某项工作的核的零值。
  `mean`、`p95`（升序取第 ⌈0.95 × 样本数⌉ 项）、`max` 分别给出均值、95 分位和最大值。
  `max_rank` 和 `max_aiv` 从 0 开始，`max_sample` 从 1 开始。`wqes`、`metadata_wqes`
  等计数另有 `mean_per_rank_sum`，先在每个 Rank 内跨核求和，再对 Rank 和采样轮次取平均。
- `begin_us` 包含清理完成标记和同步。`list_us`、`topk_us`、`wqe_build_us` 和
  `credit_blocked_us` 分别记录索引列表处理、Top-K 处理、WQE 构建和等待发送额度的累计时间。
  `wait_incoming_us` 含本地核同步，`quiet_us` 和 `sync_us` 分别是随后执行的 Quiet 和全局同步。
  `work_us` 从该核入口计到写出诊断数据前。各项可能重叠，不能直接相加或用来重新计算带宽。
- 每个 Rank 的 `dispatch_diagnostics.json` 保存字段名、每微秒周期数和逐次分核原始数据，
  多机运行时收集到节点 0。`whole_channel` 取设备记录，便于用同一套脚本比较整通道优化前后的 wheel。
  缺少所需计时接口的 wheel 会标记为 `unavailable`。`--report-only` 可以重汇总已有诊断，
  无法补采旧结果中缺少的数据。

两版带宽测试在计时结束后读取三种 Dispatch 的下发配置。每个算子的 `measurement.json`
和 `summary.csv` 用 `whole_channel` 记录是否按整个通道调度 payload。`clos_sender_pipeline_version`
从版本 7 起，所有 peer Dispatch 的该字段均应为 `true`。对比旧版本时，版本 5 的 FP8 和版本 5、6
的 V1 Fresh FP16 应为 `false`，其余 peer 路径应为 `true`。Combine 和无法提供该信息的早期版本留空。

V1/V2 的 Fresh 和带权 Cached Dispatch 在 peer UDMA 通道打包路径上，
每个 peer 只有一个 worker 时，每 8 个连续 Channel 合并发送一次所需的 Top-K 字段。
每个非空组的每个字段各用一条 WQE，尾组按实际行数发送，空组跳过。超出单条 WQE
256 MiB 上限时分段。双 worker 各自合并连续一半的 Notify 通道。紧凑 Combine 的回传计划由 Notify 生成，
Fresh Dispatch 无需分配、发送或回拷 `recv_src_idx`。本卡打包和 SIMT 元数据路径也跳过该字段。
Payload 和 Top-K 保持各自的通道分工。Scale 合并适用于 Fresh、无权 Cached 和带权 Cached。

带权 Cached 从 handle 读取输入专家索引，继续将不属于目标 rank 的权重置零。默认只生成和发送权重，
本卡也跳过接收索引的写入。V2 展开时复用已保存的 Permute 映射。V2 直接向内部接口传递专家总数，
无需为每次 Cached 调用分配专家计数占位张量。Buffer 容量仍需覆盖 Fresh。

三份报告中的 `metadata_tile_tokens` 记录单次 Top-K 打包窗口的 Token 容量，按 8 行对齐。各 rank 不同时为 `mixed`，未打包或旧版未提供时留空。
`measurement.json`、`summary.csv` 和 `dispatch_diagnostics.csv` 的 `metadata_group_size`
表示 Top-K 合并的 Channel 数，单 worker 为 `8`，元数据版本 8 起双 worker 为 `num_channels // 2`。旧版逐通道路径为 `1`，
未打包或旧报告未记录时留空。对 BF16/FP16 常规长度，报告按输入路由逐 rank 校验每次
诊断采样的 `metadata_wqes`。令 `channels` 和 `groups` 分别为对所有远端 peer 求和的非空
通道数和非空组数，紧凑布局下带权 Fresh 应为 `2 * groups`。发送流水版本 9 起，带权 Cached
默认只发送权重，应为 `groups`。`sends_topk_idx` 记录实际是否发送索引。旧版带权 Cached 即使
不返回索引张量，仍向 SHMEM 发送索引，按 `2 * groups` 统计。逻辑带宽分子不随传输字段变化。
`sends_src_idx` 标记实际是否传输源索引。旧版或索引布局的 Fresh 还要加上 `channels` 条 WQE。
紧凑 Fresh 的 `remote_src_idx_bytes` 为 0，官方逻辑带宽分子保持不变。
从发送流水版本 8 起，FP8 的 `measurement.json`、`summary.csv` 和 `dispatch_diagnostics.csv` 用 `packed_scale_workers`
记录每个 peer 合并发送 scale 的 worker 数，逐行发送时为 0，旧版未提供时留空。
`packed_scale_wqes` 单独统计跨卡的打包 scale 请求，已包含在 `metadata_wqes` 内。报告根据路由对
每个 token 的目标 rank 去重，排除本卡，按各 worker 的通道区间逐 rank 校验五次采样。
旧版 FP8 结果保留原始计数，不推算缺失的 scale 指标。`metadata_flushes` 受队列切换和批次容量影响。

`measurement.json` 中的 `metadata_rows_per_put` 按实际发送的最宽字段计算。可能超过单条 PUT 上限时，
脚本按组统计每个远端 peer 的去重行数，分别计算拆分后的 WQE 数量。
Top-K 打包优先在 UB 中容纳整个 Channel，超出容量时分块收集，同一组仍合并发送。
双 worker 的 Payload 继续交错发送。每个 worker 独立打包并提交自己半段的 Top-K，末通道为空时也会提交之前的有效行。
`scale_gather_path` 记录 FP8 打包来源。`helper` 表示由辅助核收集，`sender_batch` 表示发送核将有数据的
peer 合并到一次 SIMT 调用。V1/V2 的 Fresh、Cached 和带权 Cached 共用此路径。
`summary.csv` 和 `dispatch_diagnostics.csv` 的 `scale_gather_impl` 记录实际选用的搬运方式。
Scale 列步长为 1、列数及行步长均为偶数，且输入、SHMEM 打包区和本卡输出的起始地址均按 8 字节对齐时，
`flat_uint2` 在每个 Channel 内展平并按 8 字节搬运，其他布局使用 `scalar`。本卡拷贝复用该选择。
各 rank 的选择不同时汇总为 `mixed`，未打包或旧版未提供时留空。`packed_scale_wqes` 只统计发送请求。
FP8 Scale 在同一物理 SQ 内批量提交，切换 SQ、达到 32 条或完成 Scale 阶段时提交剩余请求。
观察 `metadata_flushes` 可比较提交次数。
本卡 Payload 每次加载至多 256 个有效索引，复用行缓冲之后的空闲 UB。空间不足和 Token 调度保留逐行读取。
`self_us` 覆盖本卡数据处理全过程，包含本卡索引加载。

紧凑 Notify 只保留本地发送通道前缀，省去接收通道前缀的发布和收集。Reduce 从回传计划恢复本卡行偏移。
EP 至少为 128 且路由 TopK 不超过 EP 的四分之一时，带权 Reduce 用 SIMT 并行筛选有效的 `send_head`，
按 Rank 升序累加权重。Payload 累加顺序保持不变。

两版带宽测试在计时结束后读取最后一次 Dispatch 的打包位置。`measurement.json` 和
`summary.csv` 的 `metadata_pack_storage` 字段用 `shmem` 表示复用工作区尾部，
`tensor` 表示使用临时张量。未按通道打包时留空，各 rank 路径不同时汇总为 `mixed`。

## 生命周期

同一进程不能并存 Mesh+Clos 和 Direct SHMEM 会话。初始化/销毁使用共享锁，native 端检查
SDK 初始化状态，禁止覆盖另一后端的 QP/heap 配置。必须在整个 EP group 中按相同顺序
完成操作、`destroy()` 后再重建。handle 不能跨 Buffer 或后端复用；公共 EventHandle
可作为 Clos 的 previous_event/epilogue 依赖，等待语义和原有 stream 顺序保留。

业务代码通过 `deep_ep.Buffer` / `deep_ep.ElasticBuffer` 选择后端。
`benchmarks/clos/` 保留现有命令路径，其带宽入口通过 `deep_ep.backends.global_clos`
使用固定的 Global Clos 后端，不经过公开入口的
自动机型选择；`check_machine.py` 的检查结果不会改变这些脚本的后端。
后端专用测试也可直接导入 `deep_ep.backends.direct`。
导入、CPU 契约检查、编译成功都不等于 NPU 精度或性能验证通过。

### 中断 notify 主机等待、单边释放与重建

Direct 后端（Global Clos 的 V1/V2）提供以下故障恢复接口。

- `abort_host_wait()` 可由另一个 Python 线程调用，仅设置当前 Buffer 的原子取消标志，
  不获取通信操作锁，不执行设备同步。正在轮询映射内存的 notify 计数等待抛出
  `deep_ep.NotifyWaitAborted`；没有取消时仍按原超时规则退出。
- 可中断的是 UDMA fresh dispatch 的 mapped host-count 路径，包括融合 notify。
  cached/fixed-capacity 路径没有这段计数等待；MTE、禁用 host polling 或映射失败后的
  阻塞 `.cpu()` 回读、SDK/设备同步不在可中断范围。取消不会停止 kernel 或撤销 WQE。
- 取消标志持续有效，后续 `dispatch()` 和 `combine()` 会抛出 `deep_ep.NotifyWaitAborted`。
  `barrier()` 仍可用于设备任务能够正常结束时的集合收尾。调用方须停止提交，
  等待正在执行的 Python 调用退出，并确认设备任务能够正常结束后再进行集合销毁。
  **host 取消返回不代表设备已停止；如果某些 rank 未提交后续通信，不能直接假设
  正常销毁会成功。** 设备停止与单边释放的前提见下文。
- `reinitialize()` 在同一组所有 rank 上以相同顺序调用，使用原构造参数先销毁旧对象的
  native 资源，再返回新的同后端 Buffer。必须接收返回值；旧对象保持 destroyed，
  旧 handle、图捕获及 SHMEM-backed Tensor 不能用于新对象。新 UID 使用原初始化流程生成，
  显式 endpoint 配置也保持原值；构造时依赖的环境配置应保持不变。
- `reinitialize()` 不要求 `explicitly_destroy=True`，但保留正常销毁的同步和全员参与要求。
  正常 dispatch/combine 不获取新增的生命周期锁；上层必须先停止提交并 join 所有 host 调用，
  库不自动检测它们是否仍在执行。生命周期锁只防止销毁／重建互相并发。
  销毁失败不会开始新建；新建失败时旧对象保持已销毁。
  不支持成员替换、切换 EP group 或重置失效的设备运行时。

**设备强制停止后的限制：** `abort_host_wait()` 只中断 CPU 轮询，与上层的设备停止、
kernel 强制终止或设备 reset 不同。如果设备 kernel 在 SHMEM 同步过程中被停止，
各 rank 的 barrier 轮次和信号槽可能只完成部分更新。旧实例上的下一次设备 barrier
不具备修复这些状态的能力，可能继续等待或超时；不能把“再做一次全卡同步”作为恢复保证。

设备同步返回错误不等于通信已安全结束；即使本地任务已停止，也不能据此证明远端访问已结束。
SHMEM finalize 内部的 Host control barrier 只协调清理进度，不修复设备侧同步状态。
当旧 EP 有成员失联时，使用默认固定地址 SDK 的存活进程可调用 `buffer.abort_local()`。
故障恢复框架须先停止旧任务提交、join 所有旧 Host 调用，并在旧 SHMEM 域之外确认
本地 kernel 已停止且所有对端（含在途 DMA）都不能再访问此实例。调用线程应切回创建
Buffer 的 ACL 设备上下文，退出图捕获，并停用旧 handle、图及 SHMEM 内存视图。
已完成的 Direct dispatch 输出由 Tensor 独立持有，本地释放后仍可读取。

`abort_local()` 选择本进程内该 Buffer 的 instance ID，调用 SHMEM 单边释放。
它跳过旧域的 Buffer barrier 和集合式内存释放；成功后再次调用可直接返回。
同进程内其他 Buffer 各自持有独立的 SHMEM 实例。SHMEM abort 返回错误后，DeepEP
保留实例编号和外部大页内存，阻止集合式销毁和重建。排除本地故障后可在原对象上重试
`abort_local()`。若 SDK 已成功释放，仅重试剩余的本地内存清理。若 SDK 已移除实例
且仍报告失败，保留错误并由框架重启该进程。动态 metadata 旧 SDK
缺少单边释放接口，调用会在销毁前报错。

新一轮由框架建立可用的 process group，所有新成员共同调用 Buffer 构造函数，
获得新的堆、链路和 handle。`reinitialize()` 用于旧成员均健康的集合式重建。
若进程中还保留其他旧域实例，构造仍会校验组身份和各 rank 的可用实例编号。不要
通过忽略这些校验将替换进程接入旧域。

可在四卡环境运行多实例回归，依次释放两组 rank，并校验存活 Buffer 的 dispatch 和 combine：

```bash
python tests/clos/source/test_multi_buffer.py --api v2 --ep-size 4 --cycles 1 --abort-local
```

```python
from deep_ep import NotifyWaitAborted

# 通信线程：捕获主动取消，与原有超时异常分别处理。
try:
    result = buffer.dispatch(x, topk_idx=topk_idx, num_experts=256)
except NotifyWaitAborted:
    pass  # 通知上层停止流程；此处不代表设备工作已完成。

# 停止线程：只中断当前 Buffer 的 host 计数等待。
buffer.abort_host_wait()

# 独立的正常重建流程：所有 rank 都可用，上层已停止提交并 join 所有 host 调用，
# 已确认既有设备工作正常完成，且没有强制停止 kernel/reset 设备。
# 不要将这行无条件放到上面的异常处理里。
buffer = buffer.reinitialize()
```

远端验证需配套重编 Host 扩展和 kernel，以匹配 permute/unpermute 的导出符号。先验证正常
fresh/cached/combine 与多轮重建，再验证另一线程的取消响应和新旧 handle 隔离；
取消后不得直接宣称故障域可以正常销毁。
