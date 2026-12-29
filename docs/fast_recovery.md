# 快速恢复

> **注意** 当前仅支持 Global Clos 后端的 V1 `ascend_deepep.Buffer` 和 V2 `ascend_deepep.ElasticBuffer`。

收到停止请求后，先取消等待并隔离旧访问，再根据 EP 成员是否变化选择恢复方式。

| 接口 | 调用时机 | 结果 |
| --- | --- | --- |
| `buf.abort_host_wait()` | 每个存活 rank 收到停止请求时，包括空闲 rank | 取消本地 Notify 计数轮询。开启快速恢复时同时冻结 Buffer |
| `buf.resume(control_group=None)` | 同成员恢复时，原 EP 全组调用 | 自动复用或重建通信域，保留原 Python Buffer。成功返回 `True`，失败抛出异常 |
| `buf.abort_local()` | 替换成员或跳过自动恢复时，存活 rank 各自调用 | 单边释放指定实例，旧 Buffer 失效。恢复组须集体创建新 Buffer |

## 启用自动恢复

`enable_fast_recovery` 默认关闭。仅 `resume()` 要求全组在构造时开启该选项。
请按[构建指南](build.md)配套安装 Python 包、Host 扩展、设备 kernel 和锁定版本的 SHMEM。

自动恢复仅支持单提交线程、单通信流的 UDMA peer/rank eager 模式。不支持图捕获与重放、
token 调度、分段发送、流水 combine、计算流 barrier 或直接调用 native 接口。

运行以下 V2 示例前，请在各进程中设置当前 NPU 并创建 `ep_group`。按模型调整容量、hidden 和 TopK。

```python
import ascend_deepep

buf = ascend_deepep.ElasticBuffer(
    group=ep_group, machine_type="global_clos",
    num_max_tokens_per_rank=8192, hidden=6144, num_topk=8,
    enable_fast_recovery=True, explicitly_destroy=True,
)
```

## 停止与隔离

1. 各存活 rank 停止提交新任务，在停止回调中调用 `buf.abort_host_wait()`，再等待旧 Host 调用退出。
   仅在收到停止请求时，将 `ascend_deepep.NotifyWaitAborted` 视为正常取消。
2. 训练程序通过独立于旧 SHMEM 域的控制通道协调各 rank，确认本地任务和远端 DMA 均不会再访问旧实例。
   仅凭 `stop_device()` 返回无法确认隔离完成。若无法确认，保持业务暂停并协调进程重启。

`abort_host_wait()` 只中断 fresh dispatch 的映射计数轮询（含融合 Notify），无法取消设备任务、
已发出的通信、阻塞式回读或首次容量协商。**禁止用旧域的 `barrier()`、`destroy()` 或
`reinitialize()` 探测可用性**，旧同步计数可能已不一致。

## EP 成员不变时恢复

进程、设备、EP 成员及顺序须保持不变，原 EP 组须能用于初始化。平台还须确认原设备上下文、
内存、通信流、SHMEM 实例和 UDMA 链路仍有效。无法确认时，全组跳过 `resume()`。

所有 rank 使用同一健康、空闲的控制组，按相同顺序恢复各 Buffer。

- 原 EP 组为 Gloo 时，可直接调用 `buf.resume()`。
- HCCL 等其他后端须调用 `buf.resume(control_group=ep_cpu_group)`。训练前创建的 CPU 控制组
  须与 EP 成员及顺序一致，支持 CPU `int64` 的 `all_gather`。

| 全组检查结果 | DeepEP 的处理 |
| --- | --- |
| 所有通信阶段连续完成，提交序号和阶段顺序一致 | 复用原通信域 |
| 记录有效，但通信未完成或各 rank 进度不同 | 自动单边释放并重建通信域，无需预先调用 `abort_local()` |
| 记录无效、实例或恢复轮次不一致、漏调停止、容量冲突或手动 Slot 未释放 | 拒绝恢复并抛出异常 |

提交后创建或记录完成事件失败会阻止恢复。若仅等待已记录的事件失败，原调用会抛出异常，
满足上述前提后仍可调用 `resume()`。**成功后继续使用原 `buf`，不要用返回值覆盖它。**

## 替换成员或手动清理

完成隔离后，存活 rank 在原设备上下文、图捕获之外调用 `buf.abort_local()`，无需旧对端参与。
所有存活 rank 确认清理完成后，新 EP 组集体创建新 Buffer。替换进程只参与新组初始化。
若保留其他实例，组身份和实例编号仍须通过一致性校验。

## 恢复结果处理

**全组成功后**，丢弃中断步骤的输出、旧 handle、事件和工作区视图。全组回滚到同一训练步，
重新执行 fresh dispatch，获取供 cached dispatch 和 combine 使用的新 handle。

```python
recv_x, recv_idx, recv_weights, handle, event = buf.dispatch(x, topk_idx=topk_idx, num_experts=256)
```

**任一 rank 报错、超时或结果未知时，全组保持暂停。** 重建失败时旧实例可能已释放，新实例可能仍有在途任务。
不要单独重试 `resume()`。确认相关实例均已隔离、原上下文可用于清理后，才可调用或重试 `buf.abort_local()`。
无法安全清理时，统一重启训练进程。
