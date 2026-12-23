# EP16 Dispatch Sanitizer

## 实验方法

使用 EP16、TopK8、BF16 和 shared Smooth INT8。测试 H3840/E384、
H4096/E640 下的 BS1、BS448：BS1 选择 M16/MTE，BS448 选择 M512/URMA。
每个 case 分别执行 memcheck、racecheck、initcheck、synccheck。这里只执行
正确性检查；插桩后的设备耗时不用于性能比较。

SHMEM 必须启用 `-mssanitizer`，使真实共享内存和通信队列登记到工具：

```bash
python scripts/build_shmem.py --sanitizer
export SHMEM_ROOT="$PWD/third-party/shmem/install/shmem"
python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
```

已经存在普通 SHMEM 的 build/install 时，应在停止该 SDK 使用者后追加
`--rebuild`；复用已有 Sanitizer SDK 时追加 `--if-needed`。构建身份中会记录
`sanitizer: true`，不能将普通 SDK 当作 Sanitizer SDK 复用。

测试入口为每个 torchrun rank 启动独立的工具包装进程，设置
`PYTORCH_NO_NPU_MEMORY_CACHING=1` 和 `DEEPEP_JIT_SANITIZER=1`。
后者为 JIT 加入调试信息、`--cce-enable-sanitizer` 和 `--emit-relocs`，
包含 SHMEM 所需的工具报告头，并在加载前原子发布 `kernel.json`。链接重定位确保工具插桩后仍能正确访问
PC 相对的常量表。普通运行不启用这些选项。
BS448 量化向量函数的四个累积寄存器显式展开初始化，避免该 Bisheng 版本在
`-O2` 下保留动态寄存器数组索引并报 `Unsupported Inst must be hoisted`。

```bash
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29671
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29672
torchrun --nproc-per-node=16 --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tests/elastic/test_ep_low_latency.py \
  --num-processes 16 --group-backend hccl --backend rdma \
  --num-tokens 448 --num-max-tokens-per-rank 512 \
  --hidden 4096 --num-experts 640 --num-topk 8 --dtype bf16 --smooth shared \
  --dispatch-only --correctness-repeats 1 --skip-perf-test \
  --sanitizer memcheck --sanitizer-log-dir /tmp/dispatch-san-h4096-bs448-memcheck \
  --output-dir /tmp/dispatch-san-results --run-name h4096-bs448-memcheck
```

其余 case 替换 H/E、BS/M 和工具名，并使用新的日志目录和运行名称。
每个 case 检查常规、零 Smooth 和恢复后的输出。memcheck 按已完成调用登记
真实 workspace 范围，避免旧核心所有权跨调用残留；同次调用内的冲突仍会被检测。
racecheck、initcheck、synccheck 保留跨调用状态。

racecheck 每次 Dispatch 完成设备同步后，逐秒通过 TCPStore 汇总所有 rank 的
工具开始/结束计数。全部 rank 完成当前分析后才进入下一次调用；即使使用 HCCL
协调正确性检查，此处也使用独立 CPU Store。等待上限由
`--sanitizer-analysis-timeout-secs` 指定，默认 300 秒，不延长设备超时。
解析失败或丢记录始终不计为完整覆盖，包括 `--sanitizer-report-only`。
每个 rank 另存 `.console.log`；缓存不足的 `records undetected` 告警只出现在
控制台，也会使覆盖缺失并阻止下一次调用。开始/结束次数仅从工具日志统计，
避免控制台镜像导致重复计数。`--sanitizer-cache-size` 指定每核记录缓存 MB，
默认 100，实际参数记录在 JSON 中；补测曾尝试 256 MB。
当前安装版本对 A5 按 `3×blockDim` 预留记录槽。56 个 AIV 的 256 MB 请求会被
算成 43,008 MB，超过工具的 24,576 MB 总量上限，初始化被拒绝。
注入层 `[ERROR]` 也会立即使记录不可靠并结束等待。完整补测须先解决隔离工具的
记录容量问题；增大缓存参数不能单独保证完整覆盖。

需要逐类判断告警时，可追加 `--sanitizer-report-only` 收集完整诊断。
该选项仍要求工具与正确性 worker 正常结束，JSON 中保留原始告警及检测状态；
它不会把有告警的结果标成 clean。Count 发布与就绪轮询属于协议允许的并发，
应核对读写地址、对应发布者和就绪条件后记录判断，不应仅为消除这类告警加入屏障。
越界、无关地址冲突、未初始化数据和工具记录损坏仍须单独定位。

安装版本 `mssanitizer 26.2.0` 对应源码
`ec8b9896111f569580115f7b435774f31cb3acff` 的 SIMD 记录器边界使用了不同坐标基准，
可能写穿相邻 SIMT 记录头。可对该精确版本构建隔离修复：

```bash
git clone https://github.com/Ascend/mssanitizer.git /tmp/mssanitizer-source
git -C /tmp/mssanitizer-source checkout ec8b9896111f569580115f7b435774f31cb3acff
python scripts/build_mssanitizer_recorder.py \
  --source /tmp/mssanitizer-source \
  --tool-root "$ASCEND_HOME_PATH/tools/mssanitizer" \
  --output /tmp/mssanitizer-recorder-fixed
export PATH="/tmp/mssanitizer-recorder-fixed/mssanitizer/bin:$PATH"
```

该脚本核对安装库 SHA256，只替换隔离副本的 `.dav-c310-vec`；
主程序、其它库、库中其它字节及导出的 vector probe 符号保持不变。
不覆盖系统安装。补丁源自 `Ascend/mssanitizer`，原文件采用 Mulan PSL v2。
更新版本已包含同类边界修正，无需对此脚本通过的版本范围作扩展。

该安装版本的 A5 核间检测会先枚举同地址的私有 UB 事件，再判断不同 AIV 的 UB
没有物理交集，导致分析过慢。可在记录器修复副本上追加隔离的 Host 优化：

```bash
python scripts/build_mssanitizer_racecheck.py \
  --source /tmp/mssanitizer-source \
  --tool-root /tmp/mssanitizer-recorder-fixed/mssanitizer \
  --cann-include "$ASCEND_HOME_PATH/x86_64-linux/include" \
  --output /tmp/mssanitizer-racecheck-fixed
export PATH="/tmp/mssanitizer-racecheck-fixed/mssanitizer/bin:$PATH"
```

脚本核对原 Host 检测库及八个 ABI 头的哈希，并比较九个原工具/候选对照。
仅 A5、纯 AIVEC、核间检查在地址枚举前排除必定无核间冲突的 UB 事件；
核内/同流水 UB、mixed AIV/AICUBE UB、其它芯片和 GM 仍调用原检测函数。
原事件流及向量时钟保留，结果索引恢复后由原工具报告。系统安装和原检测库
不修改；不支持的库或 ABI 会拒绝构建。该优化不屏蔽 Count/packet 的 GM 告警。

需要更大的单核记录缓存时，可在上述隔离副本上调整精确版本的记录总量限制：

```bash
python scripts/build_mssanitizer_capacity.py \
  --tool-root /tmp/mssanitizer-racecheck-fixed/mssanitizer \
  --output /tmp/mssanitizer-capacity-fixed
export PATH="/tmp/mssanitizer-capacity-fixed/mssanitizer/bin:$PATH"
```

脚本要求 Linux x86_64，核对注入库 SHA256，仅将总量比较和对应诊断的两个常量
从 24 GiB 改为 96 GiB，共改变四个字节；记录槽编号、SIMD/SIMT 布局、
单核 1..8192 MB 限制、工具检测逻辑及其余库保持原样。
十二项 CPU 对照执行原库和候选库的实际比较指令，包含总量边界及非法单核缓存。
56 AIV 的 512 MB 记录区为 84 GiB/设备；
运行前应确认设备空闲、HBM 足够容纳记录区和应用 buffer，Host 有足够可用内存。
初始化错误、丢记录及分析未完成仍不计覆盖。完整设备验证结果随运行产物保存。

原生记录初始化在不同 rank 间存在延迟时，可在上述 96 GiB 隔离副本上构建
显式启用的记录头同步工具：

```bash
python scripts/build_mssanitizer_recordgate.py \
  --tool-root /tmp/mssanitizer-capacity-fixed/mssanitizer \
  --output /tmp/mssanitizer-recordgate-fixed
export PATH="/tmp/mssanitizer-recordgate-fixed/mssanitizer/bin:$PATH"
export EP16_RECORD_GATE_ENABLE=1 EP16_RECORD_GATE_TIMEOUT=180
export EP16_RECORD_GATE_ROOT="/tmp/ep16-record-headers-$(date +%s)-$$"
```

仅用于同一主机、共享目录的 16 rank、56-AIV Dispatch 工具检查；每次运行使用
全新的绝对路径，torchrun 将相同路径传给全部 rank。默认不启用同步。
脚本核对精确注入库、原生导出符号和实际 PLT 调用，再执行 11 项 Linux CPU
对照，包括三轮全部 rank 就绪、关闭开关、其它维度、跳过调用、原函数失败、
缺 rank、非法 rank/world size 和旧标记拒绝。构建日志和身份保存到输出目录。

探针完整委托原 Init 和 BlockHeadsH2D；后者成功返回且维度为 56 时，才等待
该轮全部 16 rank 的记录头标记，然后允许实际 kernel 启动。它不读取 C++ 对象
布局，也不删除记录或改变 GM/Count/packet 检测。CLI 会把 injection 放在已有
preload 之前；探针只在显式启用时调整该次 LD_PRELOAD，使两个原生 ABI 优先
解析到自身。每轮记录 Init 进入/返回、记录头函数返回和放行的单调时间戳。
同一 buffer 的轮间分析等待继续保留；这套同步会改变插桩运行的启动时序，
不用于性能采样，也不能凭它将跨机器结果差异认定为根因。

该隔离工具同时修复记录响应的等待计时。实际安装库的 `LocalProcess::Wait`
将参数当作连续空读次数；因此日志中的 `Timeout: 600 seconds` 不代表已经
等待 600 秒。实际库的 CPU 对照中，601 次立即空读只需约 0.011 ms；
每次空读延迟 1 ms 时，总等待约 632 ms。

显式启用后，工具仅在 `KERNEL_RECORD`（1001）的原生 600 秒交互内，
按单调时钟重试原 `Wait`。每次正返回和响应字节完整保留，仍由原交互函数
反序列化、判断响应类型和报告错误；其它交互、等待参数和关闭开关均委托原函数。
默认沿用 600 秒，可用 `EP16_RECORD_RESPONSE_TIMEOUT=1..600` 设置更短上限；
底层一次阻塞读取仍由原通道控制。每次记录实际耗时、尝试数和返回字节数。
构建另执行 6 项 CPU 对照，覆盖延迟响应、包含零字节的大响应、实际截止时间、
关闭开关、其它 packet 和其它等待参数，并验证交互作用域不会泄漏。

### SIMT 记录偏移

H4096/M512 的原生工具 core 显示，第二个 SIMT 记录头提前 64 字节，
覆盖第一段记录尾部。解析器随后将数据字段当作记录数，申请约 25.5 PB 内存，
抛出 `std::bad_alloc`，其它 rank 才出现通信超时。

`scripts/build_mssanitizer_simt_cursor.py` 在隔离副本中替换原
`__sanitizer_report_simt_end`：一次写入内使用局部偏移，完成后写回 GM。
构建先确认指定源码编出的原函数与实际工具逐字节一致，再核对候选入口、
其它 309 个函数和原有指令字节。只更新现有 `.dav-c310-vec` 预留区，
其它工具文件和业务 kernel 保持。构建身份和编译日志保存到输出目录；
设备通过仍须完整检查、全部 rank 精度及零丢记录。

```bash
python scripts/build_mssanitizer_simt_cursor.py \
  --source /tmp/ep16-mssanitizer-installed-source \
  --tool-root /tmp/mssanitizer-recordgate-fixed/mssanitizer \
  --output /tmp/mssanitizer-simt-cursor-fixed \
  --compiler /usr/local/Ascend/cann-9.2.T101/bin/bisheng
```

将新副本的 `mssanitizer/bin` 加入测试 PATH，沿用记录头门禁环境变量。
该修复保留原解析器和全部 GM 记录；不能通过跳过错位记录来计入覆盖。

## 实验结果

每个 rank 保存实际工具及检测库 SHA256、工具日志和 worker 完成标记。
执行覆盖必须满足目标 kernel 的开始与结束次数匹配、worker 正常完成、精度通过；
工具 clean 还要求所有检查无告警。有告警的完整执行须另附人工分类，不能标成 clean。
仅工具返回 0 或日志非空不能作为通过证据。

设备侧修复保留零作为未初始化 epoch，避免首次和回绕时由一个核初始化
另一个 Relay 分片拥有的 mirror-ready 行。各分片从首次发布起拥有自己的行，
无需额外的全核初始化屏障。

## 结论

源码侧的构建、重定位和 readiness 所有权修复，与工具记录器修复共同用于
这四个 Dispatch case 的验收。具体设备测试结果、软件版本、执行命令和
逐 rank 日志应随运行产物保存；CPU 回归不能替代设备工具检查。
