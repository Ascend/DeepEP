# PR #74 代码评审讲稿

## 评审目标

PR #74 在 DeepEP MegaMoE 实验目录下增加 EP16 的 INT8 激活、INT4 权重推理路径。调用方显式导入 `deep_ep_experimental.megamoe.int4` 才会使用新接口。实现支持 LiquidQuant G64/G256 权重，使用静态 URMA 调度，普通调用和图回放都支持。本文按调用顺序讲解运行时、路由、传输、计算、回传、测试和每个变更文件。

建议先强调三条设计约束。

1. **入口隔离**。整数路径有独立的 Python `int4` 模块和 `urma_int4` runtime profile，原 FP8 MegaMoE API 不切换到新 kernel。
2. **格式显式**。权重编码、分组大小、半字节顺序、smooth 标识和 layer 标识由 `IntWeightSpec` 描述，准备阶段验证后才交给 kernel。
3. **静态通信区，设备侧动态调度**。URMA 对称区按最大容量一次分配，实际路由行数、专家结束位置、可读进度和 GMM wave 边界由设备代码处理。

## 一句话看懂调用链

权重准备 [`prepare_int8_int4_weights()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L265) → 创建通信缓冲 [`SymmBuffer.__init__()`](../python/deep_ep_experimental/megamoe/int4.py#L28) → 按 BS 建计划 [`SymmBuffer.prepare()`](../python/deep_ep_experimental/megamoe/int4.py#L113) → 公共入口 [`int8_int4_mega_moe()`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L142) → 预检并调度 [`int4_urma.forward()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L428) / [`UrmaPlan.run()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L172)。

设备端依次完成 [`liquid_route_pack_int8()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1270) 路由打包、[`LiquidGmmActivation()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L3214) 中的 Map/GET 与 FC1、SwiGLU、FC2、逐波回传，最后由 [`LiquidCombineReturn()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2031) 按 TopK slot 顺序规约并写出 BF16。

算子入口 [`int8_int4_mega_moe()`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L142) 的激活输入有两种形式：省略 `x` 时，调用方提前把 INT8 激活写入 `SymmBuffer.x`，并把每 token 的 FP32 scale 写入 `SymmBuffer.x_sf`；传入 `x` 时，`x` 是 BF16，算子会在内部量化成 INT8。每行选中的专家编号（TopK）可以是 int32 或 int64。融合计算统一读取 int32，传入 int64 时先转换编号。每位专家对应的权重是 FP32，输出 `y` 是 BF16。权重是已量化的 INT4 checkpoint 数据，准备函数负责校验并转成 kernel 布局。

## 从 Python 入口走到设备端

### Python 文件的实际调用关系

下面这条链是静态 URMA 整数路径的真实调用顺序。调用方准备好权重和缓冲区后，按 BS 选择计划，再调用公共前向入口。

```text
调用方
  ├─ int4_weights.prepare_int8_int4_weights()
  ├─ int4.SymmBuffer(...)
  ├─ SymmBuffer.prepare(bs)
  └─ int4_runtime.int8_int4_mega_moe(...)
       └─ int4_urma.forward(...)
            └─ UrmaPlan.run(...)
                 ├─ liquid_route_pack_int8(...)
                 ├─ liquid_gmm_activation(...)
                 └─ liquid_combine_return(...)
```

1. **准备权重**
   调用方先调用 [`prepare_int8_int4_weights()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L265)。它内部对 W1/W2 分别调用 [`_pack()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L192)，检查 packed INT4、scale、step、offset 和 smooth，并返回 `Int4Weights`。这一步只在前向计时区外执行，因为它会做一次性的布局转换，前向阶段只读取已经排好的 tile。

2. **创建整数运行环境**
   对于 `schedule="static"`，[`SymmBuffer.__init__()`](../python/deep_ep_experimental/megamoe/int4.py#L28) 依次完成[配置检查](../python/deep_ep_experimental/megamoe/int4.py#L46)、[分配本卡输入](../python/deep_ep_experimental/megamoe/int4.py#L83)、[加载内核](../python/deep_ep_experimental/megamoe/int4.py#L91)、[计算对称窗口容量](../python/deep_ep_experimental/megamoe/int4.py#L93)和[建立通信会话](../python/deep_ep_experimental/megamoe/int4.py#L100)。这些资源可跨批次复用。

3. **按 BS 创建或复用执行计划**
   调用 [`SymmBuffer.prepare(bs)`](../python/deep_ep_experimental/megamoe/int4.py#L113)。它检查所有 rank 的 BS 是否一致，并创建 [`UrmaPlan`](../python/deep_ep_experimental/megamoe/int4_urma.py#L70)。`UrmaPlan` 保存槽位数、通信区偏移、专家布局和 kernel 选择结果。相同 BS 再次执行时直接复用 plan，避免重复计算地址和重新分配 tensor。

4. **进入公共前向函数**
   业务代码调用 [`int8_int4_mega_moe()`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L142)。它首先确认传入的是整数 `SymmBuffer`，然后直接转到 [`int4_urma.forward()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L428)。

5. **前向预检和计划提交**
   [`int4_urma.forward()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L428) 调用 [`preflight()`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L71)，检查 BF16 或 INT8 激活、路由 ID、TopK 权重、输出和权重 metadata。预检通过后调用 [`UrmaPlan.run()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L172)。这一步把错误挡在通信启动之前，避免不同 rank 进入不同分支。

6. **由 `UrmaPlan.run()` 调用设备入口**
   `UrmaPlan.run()` 先根据输入模式选择 `liquid_route_pack()` 或 [`liquid_route_pack_int8()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1270)。然后提交 [`liquid_gmm_activation()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L4086)，由设备侧完成 Map/GET、FC1、SwiGLU 和 FC2。大批量融合路径最后调用 [`liquid_combine_return()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2559)，将 return 和 combine 合并提交。短 BS 若命中阈值，则改调用 [`UrmaPlan._short_packets()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L115)，进入 `short_packets.hpp` 的短包 kernel。

   跟读代码时，在启动命令前加 `DEEPEP_MEGAMOE_RUN_LOG=1 DEEPEP_MEGAMOE_LOG_RANK=0`，即可在标准错误流查看第 0 卡的调度日志。省略 `DEEPEP_MEGAMOE_LOG_RANK` 时输出所有卡。开关在首次为该 BS 创建计划时读取，默认关闭。日志按主机提交顺序记录所选分支和内核名称。ACLGraph 捕获时会运行 Python，回放时直接执行设备任务，逐核耗时请查看 `timer` 打点。

7. **`int4_native.py` 在哪里参与**
   [`int4_native.py`](../python/deep_ep_experimental/megamoe/int4_native.py) 不负责决定业务流程，也不直接处理 token。`UrmaKernels` 在创建时调用它编译或加载 AscendC 动态库，并保存 `liquid_route_pack_int8`、`liquid_gmm_activation` 和 `liquid_combine_return` 的函数指针。`UrmaPlan.run()` 通过 `kernels.lib` 调用这些指针，因此 Python 只负责准备参数和提交 stream，真正的循环、通信、Cube/AIV 协作都在 `exchange.hpp`、`liquid_gmm.hpp` 和 `liquid.hpp` 中执行。

8. **精度测试的参考实现**
   [`int4_reference.py`](../python/deep_ep_experimental/megamoe/int4_reference.py) 是独立 CPU golden，由测试代码直接调用，不会被生产前向自动调用。将解码和累加逻辑单独实现，方便发现设备侧的计算错误。

### 1. 已量化权重在前向计时区外打包

**源码文件** [`int4_weights.py`](../python/deep_ep_experimental/megamoe/int4_weights.py)。入口是 [`prepare_int8_int4_weights()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L265)，布局转换在 [`_pack()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L192)。

这里不是从浮点权重生成或量化 INT4 权重。调用方传入现成的压缩 INT4 权重字节和对应量化参数；LiquidQuant G64 的每个投影输入包含 UINT8 packed INT4、FP32 channel scale、UINT8 step、UINT8 offset，另传 FP32 Smooth 向量。准备函数验证这些数据并转换存储布局，结果供后续前向重复使用。

调用方先用 [`IntWeightSpec.liquid64()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L39) 或 [`IntWeightSpec.liquid256()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L47) 描述两层权重，再调用 [`prepare_int8_int4_weights()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L265)。FC1 输入逻辑布局为 `[E, 2I, H]`，通道顺序 gate 在前、up 在后。FC2 逻辑布局为 `[E, H, I]`。

[`_pack()`](../python/deep_ep_experimental/megamoe/int4_weights.py#L192) 校验 packed INT4、scale、step、offset 和 smooth 的 shape、dtype、设备及范围，处理半字节顺序，并生成 kernel 需要的 tile 布局。G64 的每 64 个 K 值共用一组参数。转换完成后 [`Int4Weights`](../python/deep_ep_experimental/megamoe/int4_weights.py#L141) 持有 W1/W2 两个 [`Int4Projection`](../python/deep_ep_experimental/megamoe/int4_weights.py#L74)。前向过程中直接消费这组物理布局。

### 2. `SymmBuffer` 只为显式整数调用建立新 session

**源码文件** [`int4.py`](../python/deep_ep_experimental/megamoe/int4.py)、[`int4_runtime.py`](../python/deep_ep_experimental/megamoe/int4_runtime.py)、[`deep_ep/_runtime.py`](../../../deep_ep/_runtime.py)、[`megamoe_session.cpp`](../csrc/runtime/megamoe_session.cpp)、[`session.hpp`](../../../csrc/runtime/session.hpp) 和 [`session.cpp`](../../../csrc/runtime/session.cpp)。

调用方导入 `int4` 后创建 [`int4.SymmBuffer`](../python/deep_ep_experimental/megamoe/int4.py#L23)。[`SymmBuffer.__init__()`](../python/deep_ep_experimental/megamoe/int4.py#L28) 先通过 [`check_config()`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L21) 校验本卡配置，再由 [`collective_check()`](../python/deep_ep_experimental/megamoe/validation.py#L28) 汇总错误并核对各卡配置，再分配 INT8 输入、逐 token scale、TopK expert ID 和路由权重张量。在 `schedule="static"` 下，[`UrmaKernels.__init__()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L39) 加载融合内核，[`symmetric_bytes()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L20) 计算窗口容量。所有卡都准备好后，通过 [`_MegaRuntime`](../python/deep_ep_experimental/megamoe/_runtime.py#L9) 传入 `backend="urma_int4"` 创建专用通信 session。profile 在 [`deep_ep/_runtime.py`](../../../deep_ep/_runtime.py#L37) 中声明，[`options_for()`](../csrc/runtime/megamoe_session.cpp#L16) 把 backend 转成 session 选项，`SessionOptions::dedicated_udma_qps` 默认值见 [`session.hpp`](../../../csrc/runtime/session.hpp#L31)，最终由 [`session.cpp`](../../../csrc/runtime/session.cpp#L242) 配置 UDMA QP 数。

[`SymmBuffer.prepare(bs)`](../python/deep_ep_experimental/megamoe/int4.py#L113) 做 BS 范围检查并缓存 [`UrmaPlan`](../python/deep_ep_experimental/megamoe/int4_urma.py#L70)。`UrmaPlan.wire` 保存 rank、实际路由槽数 `BS × TopK`、隐藏宽度、本卡专家数和通信容量。固定容量与实际 BS 分开，是为了让设备代码复用一块对称区，也允许多个 BS plan 在同一个 buffer 生命周期内复用。

### 3. 公共前向入口和集体验证

**源码入口** [`int8_int4_mega_moe()`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L142) 位于 [`int4_runtime.py`](../python/deep_ep_experimental/megamoe/int4_runtime.py)，再转到 [`int4_urma.forward()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L428) 和 [`UrmaPlan.run()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L172)。

调用 [`int8_int4_mega_moe()`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L142)。入口验证 buffer 类型，在锁和 `no_grad` 范围中调用 [`int4_urma.forward()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L428)。`forward()` 执行 [`preflight()`](../python/deep_ep_experimental/megamoe/int4_runtime.py#L71)，检查输入输出张量和路由，处理图捕获 warm-up 的对象生命周期，随后调度 [`UrmaPlan.run()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L172)。

普通 `schedule="static"` 路径不会用 Python 将各 rank 的 token 拆成 host list 再进行多次通信。host 侧按计划提交设备任务，route counts、expert ends、dispatch map、GET 和计算流水留在 NPU 上执行。

## 核心前向路径

### 4. RoutePack 生成专家布局，并与输入准备重叠

**源码文件** host 调度在 [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py) 的 [`UrmaPlan.run()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L172)，C++ 入口和设备实现分别在 [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp) 的 [`liquid_route_pack_int8()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1270) 与 [`LiquidRoutePack<int8_t>()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L989)。

[`UrmaPlan.run()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L172) 先读取每条输入选中的专家编号。专家最多有 640 个，32 位整数就能表示所有编号和表示跳过的 -1。默认的 int32 编号可直接使用。传入 int64 时，先在设备上转成 int32，小批量和大批量就能共用同一种编号格式。BS=448 的 case3 配置中 `local=24`，`slots=448×8=3584`。G64 下 [`StandaloneSlots(24)`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L22) 返回 `16×8=128`，所以此场景进入通用融合分支，不走短包 kernel。

本例满足 `hybrid` 条件，输入已经是 INT8，可以直接使用每行的缩放比例。`send_in_pack=True` 表示一边整理数据一边发送首批输入。计算每行要放的位置和按位置写入输入，都在同一次调用中完成，入口是 [`liquid_route_pack_int8()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1270)。[`LiquidRoutePack<int8_t>`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L989) 分片读取 token 的 8 个 route ID，统计专家命中数并构建 inverse/ends。对每个 token 只取一次 INT8 行和现成 scale，再将它写入命中的专家段。route histogram/scan 使用向量计算，MTE 搬入当前 stripe 时可以并行做 route metadata 计算。

每个活动发送核负责一个 peer edge。[`PostDispatch()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L217) 发出对应专家的路由元数据、首批有限前缀和 epoch。有限前缀的目的在于尽早提供可开始 FC1 的输入。其余 expert ranges 由接收侧根据自己的计算进度 GET。通信因此是分阶段 Push 加接收端 GET，不是单一全量 Push，也不是所有行一开始都拉取。

### 5. 接收侧 map、GET 与 GMM 使用同一条融合设备流水

**源码文件** host 侧在 [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py)，C++ host wrapper [`liquid_gmm_activation()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L4086) 和设备 kernel [`LiquidGmmActivation()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L3214) 都在 [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp)。GET helper 也在同一个 `exchange.hpp`。

[`UrmaPlan.run()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L172) 在这个分支不再单独启动 [`liquid_map()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1680)。它分配接收行缓冲、route map 和 row expert 元数据，然后提交 [`liquid_gmm_activation()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L4086)。这个 wrapper 根据槽位数量选 `LiquidGmmActivation<2>` 或 `<3>`，均为 28 blocks。BS=448 的 3584 个槽位选择三 bank 实例。

[`LiquidGmmActivation()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L3214) 的 MIX kernel 按设备子块分工。Cube 执行 INT8×INT4 矩阵计算。AIV0 准备并展开压缩权重。AIV1 处理输入 ready、分段 GET、行 gather、SwiGLU 后量化、回传量化和发布进度。前序 `RoutePack` 已经发布 merged path 的本地 prefix 和 peer metadata，因此 AIV1 的 Map/GET 工作可以并入 MIX kernel。

[`GatherRuns()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1477) 按专家连续行段和 source peer 合并搬运。它先 probe 当前 peer 是否 ready，让已就绪源填充多 bank 搬运；如果没有其他源可推进，再对剩余依赖执行 blocking acquire。这样不会让一个慢 peer 自动挡住所有已就绪 peer。输入数据从对称 inbox 搬到本地计算所需的专家顺序，scale 与 INT8 行使用相同映射。

大批量 case3 的接收端从已 Push 的 prefix 开始消费，按后续 FC1 wave 需要的行范围调用 [`PrefetchGroup()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2852) 或 [`PrefetchRows()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2912)。每段 GET 使用 ready epoch 验证远端字节已发布。QP 是否可分拆由 host wrapper 查询 runtime 当前 UDMA QP 数量，运行时只有实际提供足够 QP 时才启用分队列读。

### 6. G64 解码在 AIV 权重生产与 Cube 计算间流水化

**源码文件** [`liquid_gmm.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp)。[`LoadWeight()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L283)、[`ExpandG64()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L170)、[`Produce()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L305)、[`Consume()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L396)、[`WaveEnd()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L58)、[`RunGmm()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L931) 和 [`StreamGmm()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L768) 都可直接点击跳转。

[`LoadWeight()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L283) 从 GM 读取一段 packed INT4 和它对应的 group 参数，放进同一 UB ring bank。[`ExpandG64()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L170) 拆出两个半字节，按 64 个 K 值的 step/offset 恢复为 Cube 入口需要的有符号 INT8 tile。[`Produce()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L305) 将展开后的 tile 写入 L1，并占用 ring credit，直到 Cube 两个 K128 operand 都消费完成。

Cube 的 [`LoadActivation()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L379) 把激活行块装入 L1。[`Consume()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L396) 对一个逻辑 256-wide K tile 发起两个 K128 矩阵乘，并在最终 K 片段完成后发布累加结果。多 bank 输入与输出 ring 让 AIV 可以准备后续 weight tile，Cube 消费当前 tile，双方通过 event/credit 控制重用时机。

[`WaveEnd()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L58) 根据真实 expert ends 计算 row-aligned 计算分界。普通路径按接收行数均分并对齐 M tile。特定负载形态会使用单独边界。[`RunGmm()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L931) 只负责当前 wave 的 expert/row 范围，wave 完成后就能通知激活和 return epilogue。[`StreamGmm()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L768) 是可用时的逐专家流式调度，会在推进 FC1 的同时安排已经 ready 的 FC2 工作。

在 [`SymmBuffer.__init__()`](../python/deep_ep_experimental/megamoe/int4.py#L61) 中，`DEEPEP_EP16_FIXPIPE` 默认取 `joint`。case3 每卡至少 60 个 token、专用队列、直接输入 INT8 和 G64 权重同时满足时启用联合优化。设为 `1` 只开启两层 Fixpipe，设为 `0` 恢复原计算顺序。

**启用 Fixpipe 时，矩阵乘的结果如何写回？** 两层矩阵乘都用 INT32 累加。[`UrmaPlan.prepare_fixpipe()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L100) 在预热时通过 [`Int4Projection.fixpipe_scales`](../python/deep_ep_experimental/megamoe/int4_weights.py#L85) 把每列比例打包成设备需要的 64 位格式，所有批量复用。[`IssueColumn()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L625) 在矩阵核写回结果时通过 VDEQF16 乘列比例，按 FP16 存放。行起点沿用原地址，每行有效读写字节数减半。向量核再把该值转为 FP32 并乘行比例。INT4 权重仍由向量核按 G64 解码，额外一次 FP16 舍入会影响数值。

### 7. SwiGLU、FC2 和 return quant 可以按 wave 接续

**源码文件** SwiGLU 和逐行量化原语在 [`liquid.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp)，wave 协调、Return send 和进度发布在 [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp)。

关闭 Fixpipe 时，FC1 INT32 dot 完成后，AIV 通过 [`ActivateStripe()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp#L579) 读取 gate/up 通道比例，按 kernel 约定还原并执行 SwiGLU，再对中间激活量化为 INT8 供 FC2 使用。FC2 使用第二层 packed INT4 权重和分组参数，输出仍保留量化所需的 dot、scale 等信息。

在非 `ExpertStream` 分支中，主 kernel 用 [`WaveEnd()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L58) 生成四段边界。Cube 和 AIV 以 wave event 通知数据可用。Return quant 对已经完成的 FC2 wave 逐行处理，由 [`ReturnRowsPipelined()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp#L441) 用多 bank 在搬入 dot、执行投影缩放与量化、写出 INT8 及 scale 之间交错。15 个远端 owner 负责相应 peer 方向的 Return send，其他核仍可做量化或协助工作。

每个 wave 的 return 不必等待整个 FC2 任务组都结束。[`ReturnPrefix()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1704) 和进度通知描述本轮已经写出的数据范围，Combine 可以按行或专家 prefix 取可用贡献。最终信号依然会收敛并回收通信队列，保证下次 replay 不会读到旧 epoch 或覆盖在途数据。

**联合模式如何省去逐元素加权？** [`ScanMergedStripe()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L745) 在发送输入比例时带上该路由的 FP32 权重。接收端按专家行序存放权重，[`ReturnRowsPipelined()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp#L441) 在第二层结果量化前把权重乘到行比例上。[`CombineRow()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L1965) 在此模式下跳过逐元素乘权重，避免重复加权。

### 8. Return 和 Combine 的确定性边界

**源码文件** Python 调用位于 [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py)，host wrapper [`liquid_combine_return()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2559) 和设备 kernel [`LiquidCombineReturn()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2031) 位于 [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp)。

[`LiquidCombineReturn()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L2031) 同时承担融合 Return 与 Combine。它读取当前 token 的原始 TopK route 和每个 slot 的 packed row 位置，区分本地贡献和远端 return inbox。大批量 merged path 可用 return-row frontier 追踪 peer 已完成到哪个行位置。token 引用的 contribution 可用时就开始规约，不必等所有无关 token 的 return 都完成。

规约仍按每个 token 的 TopK slot 顺序做，FP32 累加后写 BF16。不同 token 可以按 ready 状态采用不同完成先后，但单个 token 内的 8 个贡献不重新排序。这是保持结果确定性的关键。对于只能使用 prefix 通知的分支，先将完整 prefix 部分和保存在 UB/partial 区，远端尾部数据到齐后补齐剩余 slots。

联合模式还会把确认回传完成的工作放到规约等待期间。每个发送核用 `drainPending` 记录自己的发送队列是否已确认。当前缺少可规约数据时，发送核先对自己的队列调用一次 `Quiet`。如果一直有数据可算，就在退出前完成这次确认。接收端仍根据远端的就绪标志取数。

## 每个 PR 文件的职责

以下按功能分组说明 PR 的代码、测试和报告。

### Runtime 和会话隔离

| 文件 | 作用和评审关注点 |
|---|---|
| [`csrc/runtime/session.hpp`](../../../csrc/runtime/session.hpp) | `SessionOptions` 增加 `dedicated_udma_qps`，默认 1。旧调用不传该项时维持一个 QP。只有新整数 backend 显式申请三个队列。 |
| [`csrc/runtime/session.cpp`](../../../csrc/runtime/session.cpp) | dedicated-peer 模式将 UDMA QP 数从硬编码 1 改为读取 `SessionOptions`。其余 UDMA 和 RoCE 初始化分支保持既有逻辑。 |
| [`deep_ep/_runtime.py`](../../../deep_ep/_runtime.py) | 增加 `urma_int4` profile，限制为 EP16，并给整数通信区设置与普通 URMA 路径相应的独立容量/传输属性。 |
| [`experiments/megamoe/csrc/runtime/megamoe_session.cpp`](../csrc/runtime/megamoe_session.cpp) | 将字符串 backend `urma_int4` 映射成专用 session 选项。整数模式设置三条 per-peer UDMA QP，原 `urma` 继续默认一条。 |

### Python API、权重和调度

这一组文件把“调用接口、数据格式、执行计划和设备 kernel”分开。这样做的原因是前向热路径只需要提交已经检查好的 plan 和指针，不需要在每次调用时重新判断权重格式、重新创建通信区或由 Python 拆分专家任务。配置错误在初始化阶段由所有 rank 一起发现，设备阶段只处理确定的布局和同步协议。

| 文件 | 作用和评审关注点 |
|---|---|
| [`int4.py`](../python/deep_ep_experimental/megamoe/int4.py) | 对外提供整数路径的 `SymmBuffer`。它一次性分配 INT8 输入、scale、TopK 路由和对称通信区，并保存通信 runtime。创建时做 shape/config 的 collective check，是为了防止不同 rank 使用不同专家数、TopK 或容量而在设备通信阶段死锁。`prepare(bs)` 按 batch size 缓存 `UrmaPlan`，后续重复执行只复用计划，不在每次前向重新分配资源。 |
| [`int4_weights.py`](../python/deep_ep_experimental/megamoe/int4_weights.py) | 描述调用方提供的 INT4 权重格式，并检查 packed weight、scale、step、offset、smooth 的 shape、dtype 和范围。`_pack()` 把逻辑的 `[E, 2I, H]`/`[E, H, I]` 权重转换为 G64/G256 kernel 需要的 tile 顺序，避免设备侧再做昂贵的布局重排。这里不是重新生成 INT4 权重，而是把已有 checkpoint 格式转换成可直接被 Cube/AIV 读取的物理布局。 |
| [`int4_runtime.py`](../python/deep_ep_experimental/megamoe/int4_runtime.py) | 统一检查输入 dtype、shape、TopK ID、TopK 权重、输出和权重规格，然后由 `int8_int4_mega_moe()` 提交静态 URMA 任务。这样可以在启动通信前尽早报告错误，避免某一张卡已经发送而另一张卡仍在 Python 校验。它还区分 BF16 输入和预量化 INT8 输入，保证设备 kernel 收到的指针和 scale 含义固定。 |
| [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py) | 负责静态 URMA 路径的执行计划。它计算 symmetric workspace 布局，绑定 C++ kernel ABI，并根据 BS、槽位数和 G64 配置选择短包或大批量融合路径。短 BS 使用 short-packet 以减少建表和通信协议开销，大 BS 使用 RoutePack、GET、GMM、Return、Combine 融合流水，避免 Python 按专家拆分任务破坏设备侧重叠。 |
| [`int4_native.py`](../python/deep_ep_experimental/megamoe/int4_native.py) | 负责把 AscendC 源码编译成可调用的设备库，并通过 source hash、编译器版本和编译选项生成 JIT cache key。这样源码没有变化时可以复用已编译库，避免每次启动都重新编译。文件还封装了量化、分组矩阵乘和结果处理 的函数指针，Python 调度层不需要直接处理 ctypes/ABI 细节。 |
| [`int4_reference.py`](../python/deep_ep_experimental/megamoe/int4_reference.py) | 提供独立 CPU golden，使用逻辑权重和宽整数解码，按原始 TopK slot 顺序完成两层计算和规约。它不复用设备端解码函数，是为了避免同一错误同时出现在 kernel 和 golden 中。设备结果必须先通过这个独立参考，再进行性能比较。 |

### AscendC kernel

| 文件 | 作用和评审关注点 |
|---|---|
| [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp) | 通信主实现。包含 Wire 布局、epoch handshake、Push/GET ready protocol、route/pack、Map/Gather/Move、Return/Combine 和融合 `LiquidGmmActivation` host wrapper。 |
| [`liquid.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp) | 提供输入量化、小批量专家计算后的激活和回传量化等设备函数。 |
| [`liquid_gmm.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp) | G64/G256 权重读取与展开、L1/UB ring、Cube operand 消费、wave boundaries、逐专家/分 wave GMM schedule。 |
| [`short_packets.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/short_packets.hpp) | 小 BS 的独立短包 fused kernel。减少小批量 setup 和通用 map/GET 阶段成本，入口是 `liquid_short_forward()`。 |
| [`liquid_trace.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_trace.hpp) | 可选 stage/lane、等待和指令采样记录。常规 build 中 trace macro 展开为空，不进入普通 kernel ABI。 |

### 文档和验证

| 文件 | 作用和评审关注点 |
|---|---|
| [`experiments/megamoe/README.md`](../README.md) | 记录 API、输入输出、权重 layout、EP16 整数路径、调用顺序和配置限制。 |
| [`test_liquid256.py`](../tests/w4a8/test_liquid256.py) | 检查 weight tile 往返、G64/G256 逻辑、nibble 顺序、分组参数溢出、reference 前向、mask 路由和 BS 合法范围。 |
| [`case3-ep16-regression-20261226.md`](../performance/case3-ep16-regression-20261226.md) | 记录 11 个 BS × balanced/P99 的 case3 A/B 回归数据、采样口径、golden 和 1% P50 判定。 |
| [`case3-ep16-cleanup-20261228.md`](../performance/case3-ep16-cleanup-20261228.md) | 对比清理旧路由逻辑前后的耗时和精度，BS=1 只记录数据。 |
| [case3-ep16-static-20261228.md](../performance/case3-ep16-static-20261228.md) | 对比仅保留 static 调度前后的耗时和精度，覆盖普通调用和图回放。 |
| [case3-ep16-fixpipe-20261228.md](../performance/case3-ep16-fixpipe-20261228.md) | 记录 Fixpipe 联合模式在 case3 均衡与 P99 共 156 个场景的精度及性能。 |
| [`pr74-code-review-guide.zh.md`](pr74-code-review-guide.zh.md) | 本讲稿，按入口和设备流水串联全部 PR 文件，并提供评审问答与代码注释导航。 |

## 特殊路径选择原因

### 短包为什么独立

当 G64 case3 本地专家数为 24 时，[`StandaloneSlots()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L22) 返回 128 个路由槽位。BS=1～16 时 `BS×8≤128`，且命中 `packet_batch_sizes`，Python 调用 [`UrmaPlan._short_packets()`](../python/deep_ep_experimental/megamoe/int4_urma.py#L115)，C++ wrapper [`liquid_short_forward()`](../csrc/kernels/mega_moe_urma/int8_int4/short_packets.hpp#L1071) 启动设备端 [`LiquidRouteShortPeerFold()`](../csrc/kernels/mega_moe_urma/int8_int4/short_packets.hpp#L982)。短包通常没有足够工作量摊销大批量建表、GET 队列和多阶段通信协议，独立入口可以把数据交换、专家计算和本地规约放进更紧凑的 kernel。

### 大批量为什么 Push 一小段再 GET

case3 BS=448 对应 3584 个 TopK 槽，远超 128 的 short threshold。全量等待 Push 会让接收侧等待不相关的后续专家数据。当前协议先发布有限 prefix，让计算能起步，接收侧根据 wave 要求拉取剩余专家行。read cuts、热专家检测和 wave row boundaries 分别解决 wire 分段、极端偏斜和 Cube tile 对齐，不能只用一个固定 expert 数解释。

### 为什么还保留两条 GMM schedule

均衡或一般分布下，按实际行数切 wave 可以让多专家并行，并为 SwiGLU/Return 留出逐波启动空间。某些路由分布更适合 [`ExpertStream()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L567)，于是 [`StreamGmm()`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp#L768) 以专家为单位交错 FC1/FC2。两种 schedule 使用相同的量化格式、输出精度和同步契约，选择由接收行分布驱动。

### 为什么不是所有同步都删除

device ready epoch 只负责证明远端区间已发布。MTE/Vector/Cube ring events 负责本地 UB/L1/Cube buffer 生命周期。Return epoch 负责回传写入完成和共享区复用。这些同步保护不同的数据所有权。优化点是把等待范围缩至当前依赖、把阻塞等待放到可并行工作的源耗尽之后，并让 progress notification 允许早期消费，不是忽略 buffer 生命周期同步。

## UT 和性能数据怎么讲

UT 主要验证逻辑格式和数值合同。[`test_liquid_forward()`](../tests/w4a8/test_liquid256.py#L133) 对权重布局解包、量化计算、两层前向和 TopK 规约进行 reference 对照。其他测试检查 nibble 顺序、G64 参数组映射、offset carry 边界、smooth 输入和 mask route 约束。该文件不代替 NPU kernel 的现场精度与性能验收。

12 月 26 日的迁移报告用 case3、BS=1/4/8/16/32/64/128/256/384/448/512、balanced 与 P99 路由。候选和基线都采集 40 个有效样本，Golden both 通过。按 P50 增幅 1% 的验收线，22 个场景全部通过，最大增幅为 BS448 P99 的 +0.795%。P95 中 BS64 balanced 为 +1.008%，BS128 P99 为 +1.544%，报告标记为尾延迟复测项。

12 月 28 日的[清理回归报告](../performance/case3-ep16-cleanup-20261228.md)以 `eb17a7c` 为基线。BS=1 仅供参考，其余 20 个场景的中位耗时增幅均低于 1%。

PR 描述还记录了较早的迁移验证范围和整仓 UT 结果。讲解时把“原接口回归”“新增整数路径 golden/UT”“最新 case3 全 BS 性能报告”分开说明，避免把不同样本数或不同批次测试拼成同一个结论。

## 评审问题建议

**问：这次会改变原 FP8 MegaMoE 吗？**

答：正常调用原有 `deep_ep_experimental.megamoe` 不会选择 `int4.SymmBuffer`。新入口显式选择 `urma_int4` profile，SessionOptions 新增字段默认是一个 QP。回归报告再对原路径做了对照。

**问：static 只能在图模式下运行吗？**

答：普通 Python 前向可以直接调用同一套设备算子。static 表示提前确定工作区和调度方案。图模式在此基础上录制和回放调用。部分小批量场景仍需要分组矩阵乘，例如 case4 的 BS 9～80。它在静态调度内部执行。

**问：为什么 GET 要有 ready epoch？**

答：GET 必须先知道源端相应行段已经写完。epoch 同时区分图 replay/下一轮使用的代次，[`WaitSource()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L359) 在 acquire 后补本地 MTE fence，避免读到前轮数据或尚未完成的远端写。

**问：Combine 是否仍确定？**

答：token 的完成先后可以不同，但每个 token 内按 TopK 原始 slot 顺序累加。ready-prefix 只缓存同一 token 的已完成前缀，尾部到齐后再按剩余 slot 顺序收尾。

**问：目前验证到什么程度？**

答：PR 有功能 UT、设备精度和已有性能对照。新增报告扩展了 case3 的 BS 与 balanced/P99 范围。整仓 wheel 安装和双机 EP32 不属于这个 EP16 功能 PR 的已验证范围。

## 代码注释导航

本次在关键代码处增加了解释性注释，评审时可按这些位置从源码跟读。

- [`int4.py`](../python/deep_ep_experimental/megamoe/int4.py)：opt-in API 和 backend 选择。
- [`int4_urma.py`](../python/deep_ep_experimental/megamoe/int4_urma.py)：static plan、hybrid route-pack、独立 Map 与融合 MIX 的分支、Return/Combine 合并分支。
- [`exchange.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp)：三专家 early prefix、[`DirectPull()`](../csrc/kernels/mega_moe_urma/int8_int4/exchange.hpp#L167) 条件、route 与 MTE overlap、ready epoch、Gather probe/acquire、return frontier。
- [`liquid_gmm.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid_gmm.hpp)：G64 解码、packed codes 与 metadata 同步读取、L1 ring credit、Cube K128 halves 和专家交错计算。
- [`liquid.hpp`](../csrc/kernels/mega_moe_urma/int8_int4/liquid.hpp)：ReturnRowsPipelined 四 bank 分别保护 dot-load 与 output-store 生命周期。
- [`session.hpp`](../../../csrc/runtime/session.hpp)：新队列数默认值与旧路径兼容关系。

注释只解释现有控制流和数据所有权，没有改变算子计算、通信顺序、内存布局或调度条件。
