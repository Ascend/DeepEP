# PR #74 代码评审讲稿

## 评审目标

PR #74 在 DeepEP MegaMoE 实验目录下增加 EP16 的 INT8 激活、INT4 权重推理路径。调用方显式导入 `deep_ep_experimental.megamoe.int4` 才会使用新接口。实现支持 LiquidQuant G64/G256 权重，提供 eager/grouped 诊断执行和静态 URMA 融合执行。本文按调用顺序讲解运行时、路由、传输、计算、回传、测试和每个变更文件。

建议先强调三条设计约束。

1. **入口隔离**。整数路径有独立的 Python `int4` 模块和 `urma_int4` runtime profile，原 FP8 MegaMoE API 不切换到新 kernel。
2. **格式显式**。权重编码、分组大小、半字节顺序、smooth 标识和 layer 标识由 `IntWeightSpec` 描述，准备阶段验证后才交给 kernel。
3. **静态通信区，设备侧动态调度**。URMA 对称区按最大容量一次分配，实际路由行数、专家结束位置、可读进度和 GMM wave 边界由设备代码处理。

## 一句话看懂调用链

```mermaid
flowchart TD
    A[prepare_int8_int4_weights<br/>校验并转换权重布局]
    B[SymmBuffer.__init__<br/>检查 EP16 配置并建立 urma_int4 session]
    C[SymmBuffer.prepare(bs)<br/>创建 UrmaPlan]
    D[int8_int4_mega_moe<br/>公共前向入口]
    E[int4_urma.forward<br/>preflight 后调用 plan.run]
    F[liquid_route_pack_int8<br/>按路由统计、重排 INT8 行、发布元数据和首批数据]
    G[LiquidGmmActivation<br/>28-block MIX kernel]
    H[route map + 分波 GET<br/>接收就绪的专家行]
    I[FC1 INT8×INT4 → SwiGLU → FC2 INT8×INT4]
    J[逐波 return quant 和进度发布]
    K[LiquidCombineReturn<br/>等贡献到达并按 TopK 顺序规约]
    L[BF16 输出 y]
    A --> B --> C --> D --> E --> F --> G
    G --> H --> I --> J --> K --> L
```

## 函数入口和源码定位

讲解时可以按下表逐行跳转。路径均从仓库根目录写出，函数名对应当前 PR 的实现。

| 顺序 | 文件和函数 | 代码位置 | 作用 |
|---:|---|---|---|
| 1 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_weights.py` — `IntWeightSpec.liquid64()`、`prepare_int8_int4_weights()`、`_pack()` | [`int4_weights.py:38`](../python/deep_ep_experimental/megamoe/int4_weights.py#L38)、[`int4_weights.py:179`](../python/deep_ep_experimental/megamoe/int4_weights.py#L179)、[`int4_weights.py:252`](../python/deep_ep_experimental/megamoe/int4_weights.py#L252) | 声明量化格式，校验 checkpoint 元数据并生成 W1/W2 的设备 tile。 |
| 2 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4.py` — `SymmBuffer.__init__()`、`SymmBuffer.prepare()` | [`int4.py:26`](../python/deep_ep_experimental/megamoe/int4.py#L26)、[`int4.py:101`](../python/deep_ep_experimental/megamoe/int4.py#L101) | 校验 EP16 配置，分配输入/路由张量，建立并缓存 BS 专用 `UrmaPlan`。 |
| 3 | `deep_ep/_runtime.py` — `_MEGAMOE_PROFILES["urma_int4"]`；`experiments/megamoe/csrc/runtime/megamoe_session.cpp` — `options_for()`；`csrc/runtime/session.hpp` — `SessionOptions`；`csrc/runtime/session.cpp` — dedicated QP 初始化 | [`_runtime.py:37`](../../../deep_ep/_runtime.py#L37)、[`megamoe_session.cpp:16`](../csrc/runtime/megamoe_session.cpp#L16)、[`session.hpp:33`](../../../csrc/runtime/session.hpp#L33)、[`session.cpp:242`](../../../csrc/runtime/session.cpp#L242) | 从 opt-in backend 到 SHMEM session，选择 EP16 专用的 UDMA transport 和三条 per-peer QP。 |
| 4 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_native.py` — `_compile()`、`LiquidKernels.__init__()` | [`int4_native.py:23`](../python/deep_ep_experimental/megamoe/int4_native.py#L23)、[`int4_native.py:110`](../python/deep_ep_experimental/megamoe/int4_native.py#L110) | 编译设备代码并绑定 ctypes ABI，后续 host launch 通过这里暴露的函数指针提交。 |
| 5 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_runtime.py` — `check_config()`、`preflight()`、`int8_int4_mega_moe()` | [`int4_runtime.py:42`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L42)、[`int4_runtime.py:177`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L177)、[`int4_runtime.py:276`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L276) | 约束配置和输入，作为公开整数前向入口并分派到 URMA 实现。 |
| 6 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_urma.py` — `forward()`、`UrmaPlan.run()` | [`int4_urma.py:184`](../python/deep_ep_experimental/megamoe/int4_urma.py#L184)、[`int4_urma.py:476`](../python/deep_ep_experimental/megamoe/int4_urma.py#L476) | 预检输入，按当前计划选择短包或融合大批路径，依序提交设备任务。 |
| 7 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_urma.py` — `UrmaPlan.run()`；`experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp` — `liquid_route_pack_int8()`、`LiquidRoutePack<int8_t>()` | [`int4_urma.py:252`](../python/deep_ep_experimental/megamoe/int4_urma.py#L252)、[`exchange.hpp:994`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L994)、[`exchange.hpp:1209`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1209) | 生成 inverse/ends，按专家打包 INT8 行和 scale，并发布首批 route metadata 与可读数据。 |
| 8 | `experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp` — `PostDispatch()`、`SourceReady()`、`WaitSource()`、`PrefetchGroup()`、`PrefetchRows()` | [`exchange.hpp:245`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L245)、[`exchange.hpp:333`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L333)、[`exchange.hpp:349`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L349)、[`exchange.hpp:2631`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2631)、[`exchange.hpp:2680`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2680) | 发布 Push 前缀和 epoch，探测来源是否 ready，再按 wave 需求发起 GET。 |
| 9 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_urma.py` — `UrmaPlan.run()`；`experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp` — `liquid_gmm_activation()`、`LiquidGmmActivation()` | [`int4_urma.py:373`](../python/deep_ep_experimental/megamoe/int4_urma.py#L373)、[`exchange.hpp:2926`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2926)、[`exchange.hpp:3638`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L3638) | 启动 28-block MIX kernel，接收 Map/GET、Cube GMM 和 AIV epilogue 在同一条设备流水中协作。 |
| 10 | `experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp` — `WaveEnd()`、`LoadWeight()`、`ExpandG64()`、`Produce()`、`Consume()`、`RunGmm()`、`StreamGmm()` | [`liquid_gmm.hpp:64`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L64)、[`liquid_gmm.hpp:178`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L178)、[`liquid_gmm.hpp:258`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L258)、[`liquid_gmm.hpp:277`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L277)、[`liquid_gmm.hpp:352`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L352)、[`liquid_gmm.hpp:665`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L665)、[`liquid_gmm.hpp:791`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L791) | 解码并预取权重，管理 UB/L1 ring，按专家或按 wave 发起 GMM。 |
| 11 | `experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp` — `ActivateStripe()`、`ReturnRowsPipelined()` | [`liquid.hpp:443`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp#L443)、[`liquid.hpp:548`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp#L548) | 对 FC1 结果执行 SwiGLU 和中间 INT8 量化，对 FC2 输出执行逐行 return quant。 |
| 12 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_urma.py` — `UrmaPlan.run()`；`experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp` — `liquid_combine_return()`、`LiquidCombineReturn()` | [`int4_urma.py:408`](../python/deep_ep_experimental/megamoe/int4_urma.py#L408)、[`exchange.hpp:1981`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1981)、[`exchange.hpp:2386`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2386) | 逐段发布 FC2 结果，消费本地/远端 slot，按 TopK slot 顺序规约并写 BF16 输出。 |
| 13 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_urma.py` — `_short_packets()`；`experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/short_packets.hpp` — `liquid_short_forward()`；`experiments/megamoe/csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp` — `LiquidShortMix()` | [`int4_urma.py:128`](../python/deep_ep_experimental/megamoe/int4_urma.py#L128)、[`short_packets.hpp:820`](../csrc/kernels/mega_moe_urma/int8_int4/short_packets.hpp#L820)、[`exchange.hpp:2547`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2547) | BS=1～16 的 case3 G64 短包专用路径，避免大批量 GET 设置成本。 |
| 14 | `experiments/megamoe/python/deep_ep_experimental/megamoe/int4_reference.py` — `forward()`；`experiments/megamoe/tests/w4a8/test_liquid256.py` — `test_liquid_forward()` | [`int4_reference.py:59`](../python/deep_ep_experimental/megamoe/int4_reference.py#L59)、[`test_liquid256.py:35`](../tests/w4a8/test_liquid256.py#L35) | 独立 CPU golden 和 UT 对照权重布局、两层整数计算、量化与 TopK 结果。 |

## 从 Python 入口走到设备端

### 1. 权重在前向计时区外准备

**源码文件** [`int4_weights.py`](../python/deep_ep_experimental/megamoe/int4_weights.py)。入口是 `prepare_int8_int4_weights()`，布局转换在 `_pack()`。

调用方先用 `IntWeightSpec.liquid64()` 或 `liquid256()` 描述两层权重，再调用 `prepare_int8_int4_weights()`。FC1 输入逻辑布局为 `[E, 2I, H]`，通道顺序 gate 在前、up 在后。FC2 逻辑布局为 `[E, H, I]`。

`_pack()` 校验 packed INT4、scale、step、offset 和 smooth 的 shape、dtype、设备及范围，处理半字节顺序，并生成 kernel 需要的 tile 布局。G64 的每 64 个 K 值共用一组参数。转换完成后 `Int4Weights` 持有 W1/W2 两个 `Int4Projection`。前向过程中直接消费这组物理布局。

### 2. `SymmBuffer` 只为显式整数调用建立新 session

**源码文件** [`int4.py`](../python/deep_ep_experimental/megamoe/int4.py)、[`int4_runtime.py`](../python/deep_ep_experimental/megamoe/int4_runtime.py)、[`deep_ep/_runtime.py`](../../../deep_ep/_runtime.py)、[`megamoe_session.cpp`](../csrc/runtime/megamoe_session.cpp)、[`session.hpp`](../../../csrc/runtime/session.hpp) 和 [`session.cpp`](../../../csrc/runtime/session.cpp)。

调用方导入 `int4` 后创建 `int4.SymmBuffer(..., schedule="static")`。构造函数先通过 `check_config()` 集体验证所有 rank 的配置一致，再分配 INT8 输入、逐 token scale、TopK expert ID 和路由权重张量。`schedule="static"` 让它构造融合 URMA kernel，并通过 `_MegaRuntime(..., backend="urma_int4")` 创建专用通信 session。

`SymmBuffer.prepare(bs)` 做 BS 范围检查并缓存 `UrmaPlan`。`UrmaPlan.wire` 保存 rank、实际路由槽数 `BS × TopK`、隐藏宽度、本卡专家数和通信容量。固定容量与实际 BS 分开，是为了让设备代码复用一块对称区，也允许多个 BS plan 在同一个 buffer 生命周期内复用。

### 3. 公共前向入口和集体验证

**源码文件** [`int4_runtime.py`](../python/deep_ep_experimental/megamoe/int4_runtime.py) 的 `int8_int4_mega_moe()`，转到 [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py) 的 `forward()` 和 `UrmaPlan.run()`。

调用 `int8_int4_mega_moe(y, weights, buf)`。入口验证 buffer 类型，在锁和 `no_grad` 范围中调用 `int4_urma.forward()`。`forward()` 执行 `preflight()`，检查输入输出张量和路由，处理图捕获 warm-up 的对象生命周期，随后调度 `UrmaPlan.run()`。

普通 `schedule="static"` 路径不会用 Python 将各 rank 的 token 拆成 host list 再进行多次通信。host 侧按计划提交设备任务，route counts、expert ends、dispatch map、GET 和计算流水留在 NPU 上执行。

## 核心前向路径

### 4. RoutePack 生成专家布局，并与输入准备重叠

**源码文件** host 调度在 [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py) 的 `UrmaPlan.run()`，C++ 入口和设备实现分别在 [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp) 的 `liquid_route_pack_int8()` 与 `LiquidRoutePack<int8_t>()`。

`UrmaPlan.run()` 先根据输入 dtype 和计划决定 route/pack 分支。已经是 INT8 的输入不会重新量化。BS=448 的 case3 配置中 `local=24`，`slots=448×8=3584`。G64 下 `StandaloneSlots(24)=16×8=128`，所以此场景进入通用融合分支，不走短包 kernel。

这个 BS 满足 `hybrid` 条件。INT8 输入下 `send_in_pack=True`，`ids` 规范到 int32，route 和 pack 合并到 `liquid_route_pack_int8()`。`LiquidRoutePack<int8_t>` 分片读取 token 的 8 个 route ID，统计专家命中数并构建 inverse/ends。对每个 token 只取一次 INT8 行和现成 scale，再将它写入命中的专家段。route histogram/scan 使用向量计算，MTE 搬入当前 stripe 时可以并行做 route metadata 计算。

每个活动发送核负责一个 peer edge。`PostDispatch()` 发出对应专家的路由元数据、首批有限前缀和 epoch。有限前缀的目的在于尽早提供可开始 FC1 的输入。其余 expert ranges 由接收侧根据自己的计算进度 GET。通信因此是分阶段 Push 加接收端 GET，不是单一全量 Push，也不是所有行一开始都拉取。

### 5. 接收侧 map、GET 与 GMM 使用同一条融合设备流水

**源码文件** host 侧仍在 [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py)，C++ host wrapper `liquid_gmm_activation()` 和设备 kernel `LiquidGmmActivation()` 都在 [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp)。GET helper 也在同一个 `exchange.hpp`。

`UrmaPlan.run()` 在这个分支不再单独启动 `liquid_map()`。它分配接收行缓冲、route map 和 row expert 元数据，然后提交 `liquid_gmm_activation()`。这个 wrapper 根据槽位数量选 `LiquidGmmActivation<2>` 或 `<3>`，均为 28 blocks。BS=448 的 3584 个槽位选择三 bank 实例。

`LiquidGmmActivation()` 的 MIX kernel 按设备子块分工。Cube 执行 INT8×INT4 矩阵计算。AIV0 准备并展开压缩权重。AIV1 处理输入 ready、分段 GET、行 gather、SwiGLU 后量化、回传量化和发布进度。前序 `RoutePack` 已经发布 merged path 的本地 prefix 和 peer metadata，因此 AIV1 的 Map/GET 工作可以并入 MIX kernel。

`GatherRuns()` 按专家连续行段和 source peer 合并搬运。它先 probe 当前 peer 是否 ready，让已就绪源填充多 bank 搬运；如果没有其他源可推进，再对剩余依赖执行 blocking acquire。这样不会让一个慢 peer 自动挡住所有已就绪 peer。输入数据从对称 inbox 搬到本地计算所需的专家顺序，scale 与 INT8 行使用相同映射。

大批量 case3 的接收端从已 Push 的 prefix 开始消费，按后续 FC1 wave 需要的行范围调用 `PrefetchGroup()` 或 `PrefetchRows()`。每段 GET 使用 ready epoch 验证远端字节已发布。QP 是否可分拆由 host wrapper 查询 runtime 当前 UDMA QP 数量，运行时只有实际提供足够 QP 时才启用分队列读。

### 6. G64 解码在 AIV 权重生产与 Cube 计算间流水化

**源码文件** [`liquid_gmm.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp)。`LoadWeight()`、`ExpandG64()`、`Produce()`、`Consume()`、`WaveEnd()`、`RunGmm()` 和 `StreamGmm()` 都可从前面的函数定位表直接跳转。

`liquid_gmm.hpp` 的 `LoadWeight()` 从 GM 读取一段 packed INT4 和它对应的 group 参数，放进同一 UB ring bank。`ExpandG64()` 拆出两个半字节，按 64 个 K 值的 step/offset 恢复为 Cube 入口需要的有符号 INT8 tile。`Produce()` 将展开后的 tile 写入 L1，并占用 ring credit，直到 Cube 两个 K128 operand 都消费完成。

Cube 的 `LoadActivation()` 把激活行块装入 L1。`Consume()` 对一个逻辑 256-wide K tile 发起两个 K128 矩阵乘，并在最终 K 片段完成后发布累加结果。多 bank 输入与输出 ring 让 AIV 可以准备后续 weight tile，Cube 消费当前 tile，双方通过 event/credit 控制重用时机。

`WaveEnd()` 根据真实 expert ends 计算 row-aligned 计算分界。普通路径按接收行数均分并对齐 M tile。特定负载形态会使用单独边界。`RunGmm()` 只负责当前 wave 的 expert/row 范围，wave 完成后就能通知激活和 return epilogue。`StreamGmm()` 是可用时的逐专家流式调度，会在推进 FC1 的同时安排已经 ready 的 FC2 工作。

### 7. SwiGLU、FC2 和 return quant 可以按 wave 接续

**源码文件** SwiGLU 和逐行量化原语在 [`liquid.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp)，wave 协调、Return send 和进度发布在 [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp)。

FC1 INT32 dot 完成后，AIV epilogue 读取 gate/up 通道比例，按 kernel 约定还原并执行 SwiGLU，再对中间激活量化为 INT8 供 FC2 使用。FC2 使用第二层 packed INT4 权重和分组参数，输出仍保留量化所需的 dot、scale 等信息。

在非 `ExpertStream` 分支中，主 kernel 用 `WaveEnd()` 生成四段边界。Cube 和 AIV 以 wave event 通知数据可用。Return quant 对已经完成的 FC2 wave 逐行处理，由 `ReturnRowsPipelined()` 用多 bank 在搬入 dot、执行投影缩放与量化、写出 INT8 及 scale 之间交错。15 个远端 owner 负责相应 peer 方向的 Return send，其他核仍可做量化或协助工作。

每个 wave 的 return 不必等待整个 FC2 任务组都结束。`ReturnPrefix()` 和进度通知描述本轮已经写出的数据范围，Combine 可以按行或专家 prefix 取可用贡献。最终信号依然会收敛并回收通信队列，保证下次 replay 不会读到旧 epoch 或覆盖在途数据。

### 8. Return 和 Combine 的确定性边界

**源码文件** Python 调用位于 [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py)，host wrapper `liquid_combine_return()` 和设备 kernel `LiquidCombineReturn()` 位于 [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp)。

`LiquidCombineReturn()` 同时承担融合 Return 与 Combine。它读取当前 token 的原始 TopK route 和每个 slot 的 packed row 位置，区分本地贡献和远端 return inbox。大批量 merged path 可用 return-row frontier 追踪 peer 已完成到哪个行位置。token 引用的 contribution 可用时就开始规约，不必等所有无关 token 的 return 都完成。

规约仍按每个 token 的 TopK slot 顺序做，FP32 累加后写 BF16。不同 token 可以按 ready 状态采用不同完成先后，但单个 token 内的 8 个贡献不重新排序。这是保持结果确定性的关键。对于只能使用 prefix 通知的分支，先将完整 prefix 部分和保存在 UB/partial 区，远端尾部数据到齐后补齐剩余 slots。

## 每个 PR 文件的职责

PR 中的初始实现和性能报告共 19 个文件。以下按功能分组逐一说明。

### Runtime 和会话隔离

| 文件 | 作用和评审关注点 |
|---|---|
| [`csrc/runtime/session.hpp`](../../../csrc/runtime/session.hpp) | `SessionOptions` 增加 `dedicated_udma_qps`，默认 1。旧调用不传该项时维持一个 QP。只有新整数 backend 显式申请三个队列。 |
| [`csrc/runtime/session.cpp`](../../../csrc/runtime/session.cpp) | dedicated-peer 模式将 UDMA QP 数从硬编码 1 改为读取 `SessionOptions`。其余 UDMA 和 RoCE 初始化分支保持既有逻辑。 |
| [`deep_ep/_runtime.py`](../../../deep_ep/_runtime.py) | 增加 `urma_int4` profile，限制为 EP16，并给整数通信区设置与普通 URMA 路径相应的独立容量/传输属性。 |
| [`experiments/megamoe/csrc/runtime/megamoe_session.cpp`](../csrc/runtime/megamoe_session.cpp) | 将字符串 backend `urma_int4` 映射成专用 session 选项。整数模式设置三条 per-peer UDMA QP，原 `urma` 继续默认一条。 |

### Python API、权重和调度

| 文件 | 作用和评审关注点 |
|---|---|
| [`int4.py`](../python/deep_ep_experimental/megamoe/int4.py) | 整数 API 导出、SymmBuffer 生命周期、shape/config collective check、按 BS 缓存 `UrmaPlan`、timer 分配和 destroy。 |
| [`int4_weights.py`](../python/deep_ep_experimental/megamoe/int4_weights.py) | `IntWeightSpec`、`Int4Projection`、G64/G256 pack/unpack、metadata 检查、smooth 绑定和物理 tile 转换。 |
| [`int4_runtime.py`](../python/deep_ep_experimental/megamoe/int4_runtime.py) | shape/schedule 校验、eager HCCL 诊断路径、输入预检、route/exchange 辅助逻辑以及公共 `int8_int4_mega_moe()` 分派。 |
| [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py) | 计算 symmetric workspace 容量、绑定 C++ ABI、建立 URMA plan、选择 short-packet 与 fused large path、提交 RoutePack/GMM/Return/Combine kernel。 |
| [`int4_native.py`](../python/deep_ep_experimental/megamoe/int4_native.py) | 以 source hash、编译器版本和选项构造 JIT cache key，编译 Bisheng 设备库，并封装量化、GMM、epilogue、grouped 和 reduce launch。 |
| [`int4_compute.py`](../python/deep_ep_experimental/megamoe/int4_compute.py) | CPU/NPU tensor eager 实现，逐专家解码、整数 matmul、SwiGLU、量化和 TopK reduce。便于逻辑 bring-up 和单测，不是静态 URMA 性能热路径。 |
| [`int4_reference.py`](../python/deep_ep_experimental/megamoe/int4_reference.py) | 独立 CPU golden。使用逻辑权重与 wide integer 解码，按原 TopK slot 计算，避免直接复用设备解码器。 |

### AscendC kernel

| 文件 | 作用和评审关注点 |
|---|---|
| [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp) | 通信主实现。包含 Wire 布局、epoch handshake、Push/GET ready protocol、route/pack、Map/Gather/Move、Return/Combine 和融合 `LiquidGmmActivation` host wrapper。 |
| [`liquid.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp) | 量化、INT4 解码、GMM epilogue、SwiGLU、return row quant 和确定性 reduce 的共享设备原语。 |
| [`liquid_gmm.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp) | G64/G256 权重读取与展开、L1/UB ring、Cube operand 消费、wave boundaries、逐专家/分 wave GMM schedule。 |
| [`short_packets.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/short_packets.hpp) | 小 BS 的独立短包 fused kernel。减少小批量 setup 和通用 map/GET 阶段成本，入口是 `liquid_short_forward()`。 |
| [`liquid_trace.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_trace.hpp) | 可选 stage/lane、等待和指令采样记录。常规 build 中 trace macro 展开为空，不进入普通 kernel ABI。 |

### 文档和验证

| 文件 | 作用和评审关注点 |
|---|---|
| [`experiments/megamoe/README.md`](../README.md) | 记录 API、输入输出、权重 layout、EP16 整数路径、调用顺序和配置限制。 |
| [`test_liquid256.py`](../tests/w4a8/test_liquid256.py) | 检查 weight tile 往返、G64/G256 逻辑、nibble 顺序、分组参数溢出、reference 前向、mask 路由和 BS 合法范围。 |
| [`case3-ep16-regression-20261226.md`](../performance/case3-ep16-regression-20261226.md) | 记录 11 个 BS × balanced/P99 的 case3 A/B 回归数据、采样口径、golden 和 1% P50 判定。 |
| [`pr74-code-review-guide.zh.md`](pr74-code-review-guide.zh.md) | 本讲稿，按入口和设备流水串联全部 PR 文件，并提供评审问答与代码注释导航。 |

## 特殊路径选择原因

### 短包为什么独立

当 G64 case3 本地专家数为 24 时，`StandaloneSlots()` 返回 128 个路由槽位。BS=1～16 时 `BS×8≤128`，且命中 `packet_batch_sizes`，Python 调用 `_short_packets()`，设备侧启动 `liquid_short_forward()`。短包通常没有足够工作量摊销大批量建表、GET 队列和多阶段通信协议，独立入口可以把数据交换、专家计算和本地规约放进更紧凑的 kernel。

### 大批量为什么 Push 一小段再 GET

case3 BS=448 对应 3584 个 TopK 槽，远超 128 的 short threshold。全量等待 Push 会让接收侧等待不相关的后续专家数据。当前协议先发布有限 prefix，让计算能起步，接收侧根据 wave 要求拉取剩余专家行。read cuts、热专家检测和 wave row boundaries 分别解决 wire 分段、极端偏斜和 Cube tile 对齐，不能只用一个固定 expert 数解释。

### 为什么还保留两条 GMM schedule

均衡或一般分布下，按实际行数切 wave 可以让多专家并行，并为 SwiGLU/Return 留出逐波启动空间。某些路由分布更适合 `ExpertStream()`，于是 `StreamGmm()` 以专家为单位交错 FC1/FC2。两种 schedule 使用相同的量化格式、输出精度和同步契约，选择由接收行分布驱动。

### 为什么不是所有同步都删除

device ready epoch 只负责证明远端区间已发布。MTE/Vector/Cube ring events 负责本地 UB/L1/Cube buffer 生命周期。Return epoch 负责回传写入完成和共享区复用。这些同步保护不同的数据所有权。优化点是把等待范围缩至当前依赖、把阻塞等待放到可并行工作的源耗尽之后，并让 progress notification 允许早期消费，不是忽略 buffer 生命周期同步。

## UT 和性能数据怎么讲

UT 主要验证逻辑格式和数值合同。`test_liquid_forward` 对权重布局解包、量化计算、两层前向和 TopK 规约进行 reference 对照。其他测试检查 nibble 顺序、G64 参数组映射、offset carry 边界、smooth 输入和 mask route 约束。该文件不代替 NPU kernel 的现场精度与性能验收。

性能报告用 case3、BS=1/4/8/16/32/64/128/256/384/448/512、balanced 与 P99 路由。候选和基线都采集 40 个有效样本，Golden both 通过。按 P50 增幅 1% 的验收线，22 个场景全部通过，最大增幅为 BS448 P99 的 +0.795%。P95 中 BS64 balanced 为 +1.008%，BS128 P99 为 +1.544%，报告标记为尾延迟复测项。

PR 描述还记录了较早的迁移验证范围和整仓 UT 结果。讲解时把“原接口回归”“新增整数路径 golden/UT”“最新 case3 全 BS 性能报告”分开说明，避免把不同样本数或不同批次测试拼成同一个结论。

## 评审问题建议

**问：这次会改变原 FP8 MegaMoE 吗？**

答：正常调用原有 `deep_ep_experimental.megamoe` 不会选择 `int4.SymmBuffer`。新入口显式选择 `urma_int4` profile，SessionOptions 新增字段默认是一个 QP。回归报告再对原路径做了对照。

**问：为什么 Python 还有 eager/grouped 路径？**

答：它们便于功能 bring-up、CPU/NPU 对照和诊断。静态 URMA 性能路径直接提交融合设备 kernel，避免 host 按专家拆分后产生大量动态调度。

**问：为什么 GET 要有 ready epoch？**

答：GET 必须先知道源端相应行段已经写完。epoch 同时区分图 replay/下一轮使用的代次，`WaitSource()` 在 acquire 后补本地 MTE fence，避免读到前轮数据或尚未完成的远端写。

**问：Combine 是否仍确定？**

答：token 的完成先后可以不同，但每个 token 内按 TopK 原始 slot 顺序累加。ready-prefix 只缓存同一 token 的已完成前缀，尾部到齐后再按剩余 slot 顺序收尾。

**问：目前验证到什么程度？**

答：PR 有功能 UT、设备精度和已有性能对照。新增报告扩展了 case3 的 BS 与 balanced/P99 范围。整仓 wheel 安装和双机 EP32 不属于这个 EP16 功能 PR 的已验证范围。

## 代码注释导航

本次在关键代码处增加了解释性注释，评审时可按这些位置从源码跟读。

- `int4.py`：opt-in API 和 backend 选择。
- `int4_urma.py`：static plan、hybrid route-pack、独立 Map 与融合 MIX 的分支、Return/Combine 合并分支。
- `exchange.hpp`：三专家 early prefix、DirectPull 条件、route 与 MTE overlap、ready epoch、Gather probe/acquire、return frontier。
- `liquid_gmm.hpp`：G64 解码、packed codes 与 metadata 同步读取、L1 ring credit、Cube K128 halves 和专家交错计算。
- `liquid.hpp`：ReturnRowsPipelined 四 bank 分别保护 dot-load 与 output-store 生命周期。
- `session.hpp`：新队列数默认值与旧路径兼容关系。
- `int4_compute.py` / `int4_reference.py`：eager/reference 与生产 fused path 的边界、slot 顺序和量化语义。

注释只解释现有控制流和数据所有权，没有改变算子计算、通信顺序、内存布局或调度条件。
