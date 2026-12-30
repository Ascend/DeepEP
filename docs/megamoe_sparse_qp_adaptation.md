# MegaMoE 稀疏按需建链（Sparse On-Demand QP）原理与框架侧适配指南

本文档面向接入 DeepEP / MegaMoE 训练算子（BF16 与 W8A8，含 Pure 与 FlexBal 路径）的训练框架侧（MindSpeed / Megatron / FSDPTurbo 等）及集群部署人员，说明：

1. 大规模 EP（如 EP64 / EP128）下 SHMEM 初始化建链慢的根因与稀疏按需建链原理；
2. 本次 DeepEP + SHMEM 联合改造内容与环境变量控制；
3. **框架侧与部署环境所需配合的适配项**（以及明确无需改动的部分）。

---

## 一、背景与优化原理

### 1.1 问题根因

在改造之前，MegaMoE 训练初始化走全量稠密 UDMA 建链（未调用 `aclshmemx_set_udma_peer_qp_masks`）：

- 纯 Token 路径（BF16 Pure / W8A8 Pure / 非权重 UDMA 模式）对全部 `N - 1` 个对端建立全部 `32` 条 QP（EP64 每卡 `2,016` 条，EP128 每卡 `4,064` 条）；
- 开启 FlexBal 副本权重 UDMA（W8A8 FlexBal 非 `owner_push` 默认开启、BF16 `BalancedBF16Buffer.fast()` 开启）后，QP 数进一步扩展至 `56` 条（EP64 每卡 `3,528` 条，EP128 每卡 `7,112` 条，全域超 `91` 万条有向逻辑通道）。

SHMEM 建链阶段需为每条 `(peer, qp)` 创建并等待 HCOMM Channel 就绪，数千条全稠密连接叠加跨机握手会导致首 step 前初始化耗时达到分钟级甚至触发超时。

### 1.2 稀疏按需建链机制

参考 DeepEP Direct Global Clos 的对称分组与 SHMEM `udma-on-demand-qp0` 能力，本次在 **SHMEM + DeepEP Runtime + MegaMoE 设备核** 三层完成了联合改造：

1. **SHMEM 层（统一发布补丁 `third-party/patches/shmem-udma-port-weighted-qps.patch`）**：
   - 合入 `udma-on-demand-qp0`：支持通过既有两参接口 `aclshmemx_set_udma_peer_qp_masks(masks, count)` 按 peer 省略不必要的 QP0，并保留未建链 QP 的设备侧安全断言（访问未建链 slot 立即报错）。
   - **解除稀疏 mask 与 24:8 端口加权选路（`udma_port_weighted_qps`）的互斥**：先按逻辑 QP ID 分配宽/窄平面（保持 3:1 端口配额并做全网双端路由校验），再按 `peer_qp_masks` 仅创建选中通道。
2. **Host/Device 统一稀疏通信计划（`csrc/runtime/megamoe_udma_plan.hpp`）**：
   - 基于对称异或分组 `d = rank ^ peer`，将每个非自身 peer 固定映射到对称的逻辑 QP 子集，确保全网满足 `masks[a][b] == masks[b][a]` 与共享 Jetty 单生产者独占 SQ 约束。
   - 同机和跨机的非自身 peer 均建立 Token 四元组（4 条 QP，3:1 端口配额）。启用权重 UDMA（56 QP FlexBal，含 BF16 与 W8A8 两条路径的前/反向副本权重拉取及 Owner 梯度回收）时，每个非自身 peer 另建 8 条权重 QP（2 个完整 3:1 四元组，保持 3:1 宽窄比，翻倍副本权重与梯度搬运并发）。本卡不自连，直接走本地搬运。
   - **通道数降幅**（对比原 32 / 56 QP 稠密模式，多机主测 `ranks_per_node=8`）：

| 模式（`DEEPEP_MEGAMOE_UDMA_QP_MODE`） | 每个 peer Token QP（+权重 QP） | EP32 每卡通道<br>（纯 Token / 含权重） | EP64 每卡通道<br>（纯 Token / 含权重） | EP128 每卡通道<br>（纯 Token / 含权重） | 相对稠密通道降幅（纯 Token / 含权重） |
|---|---:|---:|---:|---:|---:|
| `dense`（历史默认） | 32 (+24) | 992 / 1,736 | 2,016 / 3,528 | 4,064 / 7,112 | 0% |
| `on_demand` / `sparse4`（**当前默认**） | 4 (+8) | **124 / 372** | **252 / 756** | **508 / 1,524** | **87.50% / 78.57%** |

> 表中数值按每个 rank 计算。多机连续 8 卡时，所有 `peer != rank` 均保留对称分组：Pure 每卡为 `4 × (N - 1)`，含权重的 FlexBal 每卡为 `12 × (N - 1)`（4 Token + 8 权重，单机 EP8 分别为 28 和 84 条）。一个 peer 的 Token QP 组成 1 个 3 宽 1 窄的四元组，副本权重组成 2 个完整 3 宽 1 窄的四元组（8 条 QP）。不同节点的 peer 可复用相同的逻辑 QP 号。3:1 表示通道数比例，实际字节流量取决于路由和分片。

3. **设备核层（BF16 Pure / BF16 FlexBal / W8A8 Pure / W8A8 FlexBal）**：
   - Forward Dispatch、Forward Combine、Backward dY Dispatch、Backward X Replay、Backward dX Combine 以及 FlexBal 副本权重拉取 / Owner dW GET 全部按对称所有权分工执行，保持原有行布局、量化分组、GEMM 累加与梯度归约顺序不变（`save=bf16` 逐 bit 一致）。

---

## 二、框架侧无需改动的部分

以下接口与行为 **100% 保持向后兼容，框架侧无需修改模型代码或算子调用方式**：

- 公开 Python 类与函数签名：`SymmBuffer`（统一通过 `mma_type` / `need_grad` / `flexbal` / `route_weight_before_gmm2` 控制 BF16 与 W8A8 两条路径的训推一体与均衡切换）、`FlexBalTrain`、`bf16_mega_moe`、`fp8_fp4_mega_moe`、`fp8_fp8_mega_moe`、`mega_moe`、`prepare_*_weights`、`register_w8a8_weights` 等保持兼容；`BalancedBF16Buffer` / `balanced_bf16_mega_moe` / `fast_bf16_mega_moe` 作为临时兼容入口保留（计划在后续正式版本合入前移除）；
- 协议版本与 Autograd 契约不变（统一单 `_C` 扩展 + 单 `libmegamoe_kernel.so`，协议 16，`save_gmm1_output="bf16"`、`shared_gmm1_save_type="bf16"`）；
- `SymmetricWeightArena` 权重注册与生命周期语义不变；
- 稀疏模式开关与 mask 生成完全由 DeepEP Runtime / Session 内部自动完成。

---

## 三、框架侧与部署侧需要配合的适配项

### 3.1 升级并对齐 SHMEM SDK 与 DeepEP Wheel（必须）

- **全集群所有节点**必须统一使用基于本仓最新 `third-party/patches/shmem-udma-port-weighted-qps.patch` 重新构建的 SHMEM SDK 与对应 DeepEP wheel：
  ```bash
  python scripts/build_shmem.py --rebuild
  python scripts/record_shmem_sdk.py --sdk third-party/shmem/install/shmem --check --require-release-patch
  ```
- wheel 内置打包的 `deep_ep/.libs/libshmem.so` 等运行库已包含该补丁；若框架启动脚本显式设置了 `LD_LIBRARY_PATH` 指向外部旧版 SHMEM 库，**必须移除旧路径或同步更新外部 SHMEM SDK**，否则可能因旧版 `aclshmemx_set_udma_peer_qp_masks` 拒绝省略 QP0 或禁用 24:8 端口加权而初始化失败。
- DeepEP 编译期会检查 `ACLSHMEM_HAS_UDMA_ON_DEMAND_QP0` 与 `ACLSHMEM_HAS_UDMA_SPARSE_PORT_WEIGHTED_QPS` 宏，旧版头文件下开启稀疏模式会立即报错提示重建 SDK。

### 3.2 正确传入 EP 通信域与 `ranks_per_node`（必须）

- `group` 使用实际 EP 通信域，按组内 rank 编号。连续编排时，`ranks_per_node` 传该组在一台物理机上连续的 rank 数。每机 8 卡传 `8`，每机 4 卡传 `4`，各节点连续 rank 数必须相同且能整除 EP 大小。交错编排或无法确认连续性时用 `0` 选择通用遍历。
- 该参数参与 peer 遍历、工作分配和权重 QP 映射。无论取值如何，稀疏模式都为同机其他 rank 和跨机 rank 建链。建链表示已具备 UDMA 通道，具体搬运方式仍由各阶段与传输配置决定。
- W8A8 与 BF16 反向 dY 派发和 X 重派发中，本卡数据由全部 32 个 worker 均分，非自身 peer 使用对称映射的四条 Token QP。Owner 回收梯度与前/反向副本权重拉取时，稀疏模式统一使用对应权重双四元组（8 条 QP，保持 3:1 比例；W8A8 同时恢复 W2 合并步长），不再叠加稠密模式的同机 worker 上限。

### 3.3 跨层复用 `SymmBuffer` / SHMEM Session（强烈建议）

- 同一个 EP 通信域内的所有 MoE 层应**共享同一个 `SymmBuffer` / `BalancedBF16Buffer` 实例**，通过 `symmetric_weight_layers` 参数统一注册多层权重，**切勿为每一层 MoE 单独创建或反复销毁/重建 `SymmBuffer`**。
- 重复创建销毁 SHMEM Session 会导致全网串行重复执行多轮建链，直接放大首 step 前初始化耗时。

### 3.4 统一环境变量配置与超时参数（建议核对）

1. **稀疏模式环境变量**（**所有 rank 解析后的配置必须一致**）：
   - `DEEPEP_MEGAMOE_UDMA_QP_MODE`：
     - 未设置或 `on_demand` / `sparse` / `sparse4` / `4`：**默认模式**，每个非自身 peer 有 4 条 Token QP（1 个完整 3:1 quartet，推荐首选）；
     - `dense` / `0`：回退历史全量稠密模式（用于排查定位或 A/B 对比）。
   - `DEEPEP_SHMEM_DENSE_QPS=1`：全局强制回退稠密模式（优先级高于 `DEEPEP_MEGAMOE_UDMA_QP_MODE`）。
   - `DEEPEP_CLOS_QP_MODE` 只控制 Direct Global Clos。MegaMoE 自行选择模式，只有启用 UDMA 且 Token QP 为 32 时才启用稀疏计划。
2. **启动日志核验**：
   - 临时开启 `SHMEM_LOG_LEVEL=INFO` 后，在初始化日志中检查：
     ```text
     Create hcomm channels success, totalChannelNum = <N>, qpNumPerPeer = <32|56>, peerQpMasksEnabled = 1, qp0Channels = <M>, channelMode = Direct, peersWithoutQp0 = <K>
     ```
   - 确认 `peerQpMasksEnabled = 1` 且 `totalChannelNum` 与上表一致即可确认稀疏按需建链已生效。
3. **超时参数对齐**：
   - `SymmBuffer(..., timeout=...)`（默认 `120` 秒）、`SHMEM_UDMA_CONNECT_TIMEOUT_MS`（SDK 默认 `600000` ms）以及框架侧分布式 ProcessGroup 超时应保持一致，确保所有 rank 同时进入 `SymmBuffer` 初始化，避免慢 rank 等待触发假超时。

---

## 四、实机验证记录

在 Ascend950 上使用 1 个融合共享专家、源重派发和 BF16 保存。每个 rank 的输入为 `M=2048, H=7168, F=2048, K=6, home=2`，70% 的 token 从热点专家集合选路。两种建链模式复用相同随机种子、输入、梯度和路由。每步切换热点，比较两步各 rank 的 `y, dx, dp, dw1, dw2, sdw1, sdw2` 原始字节 SHA-256，并检查有限值。

初始化从进程组就绪后的缓冲区构造开始，计至设备同步，取最慢 rank。该时长包括运行时初始化和 SHMEM 建链，不含分布式进程启动。通道数取各 rank 的 SHMEM 建链日志。下表每格依次列出 `dense → on_demand`。

### 4.1 EP8（`ranks_per_node=8`）建链、逐 bit 精度与大 Shape 性能 A/B

| 训练路径 | `udma_qps` | SHMEM 通道数<br>(`dense → on_demand`) | `qp0Channels`<br>(`dense → on_demand`) | 初始化耗时 (max)<br>(`dense → on_demand`) | 8 卡 × 2 步 × 7 项输出/梯度<br>逐 bit 对比（112 项） | 大 Shape 耗时变化<br>（配对核 / wall） |
|---|---:|---:|---:|---:|---|---:|
| BF16 Pure | 32 | 224 → **28** (-87.5%) | 7 → **0** | 4.681 s → **1.324 s** (**3.54×**) | **0 / 112 偏差** | +0.14% / +0.08% |
| BF16 FlexBal (`fast`) | 56 | 392 → **56** (-85.7%) | 7 → **0** | 6.756 s → **1.669 s** (**4.05×**) | **0 / 112 偏差** | **-1.84% / -1.38%** |
| W8A8 Pure | 32 | 224 → **28** (-87.5%) | 7 → **0** | 3.891 s → **1.392 s** (**2.79×**) | **0 / 112 偏差** | +0.88% / +0.00% |
| W8A8 FlexBal | 56 | 392 → **56** (-85.7%) | 7 → **0** | 6.812 s → **1.829 s** (**3.72×**) | **0 / 112 偏差** | +2.21% / +2.20% |

### 4.2 离线单元测试与覆盖说明

- 拓扑与调度回归测试：`tests/runtime/megamoe_udma_plan_test.cpp`（穷举验证 EP8 / 16 / 24 / 32 / 48 / 64 / 96 / 128 × 32/56 QP 的全网对称性、核级双射所有权及 3:1 宽窄通道比例）、`experiments/megamoe/tests/bf16/megamoe_peer_rows_test.cpp`、`experiments/megamoe/tests/w8a8/test_sparse_backward_ranges.py`、`experiments/megamoe/tests/w8a8/dx_rows_test.cpp` 以及既有 268 项 Host/Runtime 离线单测全部通过。
- 注：跨机 EP16 / EP32 / EP64 / EP128 建链耗时与整网 MFU 对比可在整网环境按第三节适配步骤，通过 `DEEPEP_MEGAMOE_UDMA_QP_MODE=dense` 与默认 `on_demand` 一键 A/B 复验。
