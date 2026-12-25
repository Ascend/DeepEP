# EP16 Dispatch msSanitizer

本目录和 scripts/build_mssanitizer_*.py 提供对固定 msSanitizer 26.2
版本的显式隔离修复。DeepEP 的普通构建不会自动修改系统安装的工具。

## 构建与执行

准备已加载 CANN 的 Linux 环境。以下路径指向独立目录。
SHMEM 使用 dependencies.lock.json 固定的版本和仓内
third-party/patches/shmem-ep16-udma.patch；按已有构建流程应用该补丁后，
使用 Sanitizer 模式重新构建 SDK，再构建 wheel。

    CMAKE_GENERATOR='Unix Makefiles' python scripts/build_shmem.py \
      --rebuild --allow-local-changes --sanitizer
    export SHMEM_ROOT=$PWD/third-party/shmem/install/shmem
    python -m pip wheel --no-deps --no-build-isolation -w /workspace/san-wheels .

SDK 的 deepep-sdk.json 必须记录 sanitizer=true。普通和检测 SDK 的身份
不能互相复用；SDK 身份、全部头文件和库哈希仍须校验。
已有 SDK 的用户应在退出后再重建，独立检测 SDK 可避免影响普通任务。

安装对应 wheel 后，用 torchrun 为每个 rank 独立启动工具。例子覆盖
H3840/E384、BS1/M16 的 MTE，URMA 使用 BS448/M512。
同样测试 H4096/E640。每个配置分别执行四种工具。

    python -m torch.distributed.run --nproc-per-node 16 \
      --master-addr 127.0.0.1 --master-port 39700 --max-restarts 0 \
      tests/elastic/test_ep_low_latency.py \
      --backend rdma --group-backend tcpstore --num-processes 16 \
      --master-addr 127.0.0.1 --master-port 39700 --shmem-port 39701 \
      --num-bytes 8589934592 --use-1g-huge-pages 0 \
      --hidden 3840 --num-experts 384 --num-topk 8 \
      --dtype bf16 --smooth shared --num-tokens 1 \
      --num-max-tokens-per-rank 16 --route normal --seed 0 \
      --dispatch-only --skip-perf-test --correctness-repeats 1 \
      --sanitizer memcheck --output-dir /workspace/results --run-name memcheck01

sanitizer 可选 memcheck、racecheck、initcheck、synccheck。
入口为每 rank 保存工具日志、控制台、worker 完成标记和工具/内核身份。
默认拒绝诊断不 clean 的结果。分析协议诊断时可显式追加
--sanitizer-report-only，原始诊断和 clean 状态仍完整保留。
记录损坏、丢记录、未正常结束及精度失败始终使验收失败。
入口还会根据完整参数矩阵和正确性重复次数计算目标调用数；
缺少或多出检查均拒绝通过，report-only 也不能覆盖次数不一致。

检测入口自动开启 DEEPEP_JIT_SANITIZER=1、保留调试信息和 ELF 重定位，
并在加载前原子发布 kernel.json。检测 kernel 与普通 kernel 使用独立缓存键。
--deep-ep-package-dir 可显式选择解包 wheel，入口会验证实际导入来源。

memcheck 在全部 rank 完成一次调用后撤销本次真实 workspace 的检测归属，
下一次调用重新登记相同范围；不移动或释放实际通信内存。
其余工具保留跨调用状态。racecheck 在同一 Buffer 进入下一轮前，
等待全部 rank 的原生分析完成。检测耗时不作为性能结果。

## 隔离工具修复

源码固定为 Ascend/mssanitizer 的
ec8b9896111f569580115f7b435774f31cb3acff。
构建脚本对指定工具库哈希和关键 ABI 做校验，遇到其他版本应先重新验证，
不会覆盖原安装目录。每步产物必须是新的目录；下一步使用前一步的
mssanitizer 子目录作为 --tool-root。具体必填路径用各脚本 --help 查看。

建议顺序为 recorder → racecheck → capacity → recordgate → simt_cursor。

- build_mssanitizer_recorder.py 修复 SIMD 记录器边界坐标，保留原记录布局。
- build_mssanitizer_racecheck.py 提前排除原检查器本来会拒绝的跨核私有 UB 对。
  保留 GM、mixed UB 和核内检查，CPU 正负对照验证原检测函数仍被调用。
- build_mssanitizer_capacity.py 将隔离注入库的总记录限额从 24 GiB 调至 96 GiB。
  只改变限额常量，不改记录格式。512 MiB/槽在 168 槽布局中占 84 GiB/设备，
  实际启用前须确认空闲 HBM。
- build_mssanitizer_recordgate.py 协调所有 rank 的原生记录头初始化，
  并对指定 KERNEL_RECORD 响应使用真实单调时间等待。
  启用时设置 EP16_RECORD_GATE_ENABLE=1、共享 EP16_RECORD_GATE_ROOT，
  可分别配置 EP16_RECORD_GATE_TIMEOUT 和 EP16_RECORD_RESPONSE_TIMEOUT。
- build_mssanitizer_simt_cursor.py 修复 SIMT-end 的记录偏移写回，
  保留其它工具函数和检测逻辑。

racecheck 的大配置使用已验证的扩容副本时，可增加
--sanitizer-cache-size 512。原始 24 GiB 限额的工具不能承载该配置；
缓存不足不会计为有效覆盖。

## Scalar 冗余同步记账

build_sync_scalar.py 构建显式启用的 synccheck 修复。工具将 Scalar
读写记录为 PIPE_S_CAL，而对应 wait 使用 PIPE_S。同核、同 block 的
Scalar 活动应消费此前的 Scalar wait。修复仅作用于冗余检查；
原始事件、race 时钟、同步配对和死锁检查继续使用原实现。

仅接受 libascend_san.so SHA256
5c1e45540913d1f430e5d52a364a982b250971cce270d03069a611a965770014
及脚本内固定的关键头文件哈希。构建保留 CANN 的动态库搜索路径，
对原始工具和修复工具各执行十项 CPU 对照，包含实际 native Do 调用。
真实重复 wait、其他流水/核/block 及未配对 wait 必须继续检出。

    python scripts/sanitizer/build_sync_scalar.py \
      --csrc /workspace/mssanitizer-source/csrc \
      --libdir /workspace/isolated-tool/lib64 \
      --securec-include /workspace/securec/include \
      --output /workspace/scalar-fix

将产物 libep16_synccheck_scalar.so 放入新工具副本的 lib64，
在该副本启动器中加入 LD_PRELOAD；保留其它已启用的 preload。
CPU 对照通过不能替代设备验证。工具告警仍须按实际地址和完整调用栈分析，
不以 report-only、退出码 0 或人工分类替代完整的无告警验收。
