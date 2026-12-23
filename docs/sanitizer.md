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
Sanitizer 下的 EP16 Dispatch 使用已验证离线构建的 `-O3`；该 Bisheng 版本在
`-O2` 编译 BS448 量化向量函数时会报 `Unsupported Inst must be hoisted`。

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
