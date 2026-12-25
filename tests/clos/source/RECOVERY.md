# Global Clos EP4 恢复测试

在仓库根目录运行。每个测试构建使用干净目录，同时重编 Host 和 kernel，测试结束后恢复普通构建。

## 常规验证

```bash
torchrun --standalone --nproc-per-node=4 tests/clos/source/ep4_fast_recovery.py --smoke
torchrun --standalone --nproc-per-node=4 tests/clos/source/ep4_fast_recovery.py --smoke --api v1
python tests/clos/source/test_multi_buffer.py --api v2 --ep-size 4 --cycles 1 --abort-local
```

前两项使用 HCCL 初始化和独立 Gloo 表决，检查连续两轮复用、重复停止和漏调停止。
最后一项检查单边释放后其他实例仍可通信。

## 取消和完成记录缺口

```bash
CXXFLAGS="${CXXFLAGS:-} -DDEEPEP_TEST_RECOVERY_INJECTION" python -m pip install -v --no-build-isolation --no-deps .
torchrun --standalone --nproc-per-node=4 tests/clos/source/ep4_fast_recovery.py
torchrun --standalone --nproc-per-node=4 tests/clos/source/ep4_fast_recovery.py --api v1
```

在首次读取映射计数时取消轮询，再抑制 rank 0 的一次 dispatch 完成记录。检查后续 barrier
无法覆盖缺口。原对象内重建成功后，检查重复执行 `commit` 被拒绝、旧通信 handle 失效、
另一 Buffer 可用及恢复后的通信精度。
最后再次触发重建，在 rank 0 的 SHMEM 初始化成功后注入建流失败。要求全组报告 rank 0
失败，单边清理新实例后另一 Buffer 仍能通信。设备通信正常结束，本用例不强停 kernel。

## 真实停卡

仅在四张独占、允许重启的测试卡上运行。脚本调用 `stop_device()` 和
`restart_device(rebuild_all_resources=False)`，不注入硬件 UCE。
`--experimental-resume` 假定访问已隔离且资源保留，实验成功不能证明生产平台具备这些保证。

```bash
CXXFLAGS="${CXXFLAGS:-} -DDEEPEP_TEST_STOP_DEVICE" python -m pip install -v --no-build-isolation --no-deps .
python tests/clos/source/ep4_stop_device.py --suite results-ep4 --exclusive-devices --experimental-resume
```

`--suite` 要求使用新目录，自动启动每组进程。V1 和 V2 的 idle 对照均通过后才运行后续阶段。
预期共 8 项复用、15 项重建。检查新实例代次和两组新输入的 fresh、cached、combine 精度，
重建时分配器可能复用原地址。

| 停卡窗口 | 预期 |
|---|---|
| idle、notify_tail、dispatch_tail、combine_tail | 复用 |
| notify_sync、cached_notify、combine_notify、barrier（仅 V2） | 重建 |
| dispatch_quiet、cached_quiet、combine_quiet、dispatch_split | 重建 |

单阶段使用 `torchrun --standalone --nproc-per-node=4 tests/clos/source/ep4_stop_device.py --phase idle --exclusive-devices`。
不指定恢复模式时只检查停卡和探针，结果为 `INCONCLUSIVE`。只有平台已确认隔离和资源保留，
才可为单阶段指定 `--confirm-fenced-and-preserved`。未命中窗口、证据不完整或控制组异常均不计为通过。
