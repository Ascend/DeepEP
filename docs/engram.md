# Engram UBMEM 分布式查表（`EngramBuffer`）

`EngramBuffer`（定义于 `deep_ep.buffers.engram`，通过 `deep_ep.__getattr__` 按需懒导出）用于在 Ascend 950 上跨卡查询嵌入表。每个 rank 保存本地分片，可读取同一 Scale-Up 域内的数据。支持 BF16 和 FP8，使用 FP8 时需同时提供缩放因子。

## 调用前提与生命周期约束

- **集合操作顺序**：`EngramBuffer.__init__`、`set_config`、`write`、`barrier` 和 `destroy` 均为集合操作，须由 `group` 内所有 rank 按相同顺序调用；仅 `fetch` 为本卡异步发射（读取同 Scale-Up 域内已写入的远端/本地分片）。
- **同域 MTE 可达前提**：当前锁定的 ACLSHMEM SDK（`5dd4c371`）无公开 Host 侧 MTE 可达性查询接口，`aclshmem_ptr()` 返回地址的访问方式取决于传输方式与物理拓扑。使用方须确保同一 Scale-Up 域内所有 rank 之间具备 UBMEM MTE 直读可达性。
- **与 MoE UDMA Buffer 共存及初始化顺序**：
  - `EngramBuffer` 使用独立 SHMEM `instance_id`（从 127 向下按域内公共空闲位协商并两阶段预留、冲突自动重试），与 `Buffer` / `ElasticBuffer` / `Direct`（从 0 向上分配）互不干扰，支持同进程、同组或不同 `ProcessGroup` 共存。
  - **进程级 UDMA QP 冻结约束**：锁定的 ACLSHMEM 在**首个 SHMEM 实例**初始化完成后即冻结进程级 UDMA QP 配置（涵盖所有 UDMA Buffer，不仅限于自定义 QP），直到进程内最后一个 SHMEM 实例释放才重置。因此，若同进程需要与 UDMA `Buffer` / `ElasticBuffer` 共存，**须先初始化 UDMA Buffer，再创建 `EngramBuffer`**。
  - 初始化完成后，即使销毁 UDMA Buffer 且 `EngramBuffer` 仍存活，**按原 UDMA QP 配置重建** `Session` 或 `Direct` Buffer 会自动复用已冻结配置；若需变更 UDMA QP 配置，须先销毁进程内全部活跃 SHMEM 实例（包括 `EngramBuffer`）。
- **销毁与释放路径**：
  - `explicitly_destroy=True` 与默认 `explicitly_destroy=False` 均支持显式调用 `buf.destroy()` 或 `with EngramBuffer(...) as buf:` 在全组同步释放（多卡场景推荐，确保释放前所有对端查表已完成，且不依赖各 rank 的垃圾回收顺序）。
  - `explicitly_destroy=False` 且未显式调用 `destroy()` 时：单卡接收区随最后一个存活的 hook / 视图张量释放后通过 `aclrtFree` 回收；多卡在所有本地视图与对象释放后通过 `aclshmemx_abort()` 执行本地非阻塞释放（不依赖跨 rank GC 顺序，可复用实例编号与 HBM，但会发出 `ResourceWarning`）。**多卡 GC 本地释放仅为兜底清理路径，调用方须确保 GC 触发前所有对端 rank 已停止读取本卡 UBMEM；正常多卡业务须显式调用集体 `destroy()` 或 `with EngramBuffer(...)`。**
- **索引、空洞与错误输出契约**：合法非负索引须落在当前卡所属 Scale-Up 域 `[domain_start * N_l, (domain_start + num_scaleup_ranks) * N_l)` 内；负索引表示跳过该位置。只读取 `indices >= 0` 对应的结果；负索引位置的 FP8 缩放因子未定义。若存在越界非负索引或 `num_tokens > num_max_tokens`，核函数将分别写入 `ErrorStatus.INVALID_COMM_METADATA`（`4`）或 `ErrorStatus.SQ_CAPACITY_EXCEEDED`（`5`）并跳过非法项（不触发硬件 `trap()`）；**一旦 `get_error_status()` 返回非 `None`，该次 `fetch()` 的全部输出须视为无效并丢弃**（被跳过槽位可能残留旧值或未定义数据）。

## 与上游接口及关联 PR/Issue 的兼容范围

- **与上游 `deepseek-ai/DeepEP-Ascend 1.1.0` 的已验证兼容范围与差异**：
  - **已对齐**：`EngramBuffer.__init__`（含 `num_rdma_storage_size` 兼容别名）、`get_storage_size_hint`、`get_theoretical_config`、`set_config`、`write`、`fetch(indices, num_qps=0, use_tma_aligned_col_major_sf=True)`、`barrier(wait_comm_stream=True, with_cpu_sync=False, sequential=True, context_idx=None)`、`get_comm_stream`、`get_physical_domain_size`、`get_logical_domain_size(allow_hybrid_mode=None)`、`get_error_status`、`get_recoverable_error_status`、`clear_error_status`、`print_memory_usage`、`main_context`、`destroy` 与 `ErrorStatus`（含 `INVALID_COMM_METADATA = 4`）。
  - **已知差异**：本实现全部操作在调用方当前 NPU 流上发射（无独立通信流），`get_comm_stream()` 返回当前设备上的活跃 NPU 流；`barrier()` 始终同步本卡设备与 `group`；`get_error_status()` / `get_recoverable_error_status()` / `clear_error_status()` 读取/清除设备 HBM 状态字前会先同步当前设备（上游为 Host 映射无阻塞读）；仅支持 `num_qps=0`、`use_cpu_rdma_storage=False`、`sl_idx=None`、`num_allocated_qps=0`、`qp_depth=0`、`restrict_rd_atomic=False`；FP8 列主序不添加 CUDA TMA padding。
- **控制面与关联 Issue/PR 说明**：
  - #25 早期需求曾考虑独立运行时以避开 SHMEM 依赖，但独立 UBMEM 建链会触及非公开 `AddressInfo` / `HCOMM` 接口；本实现（#86）改用仓内锁定的公开 ACLSHMEM 控制面 + 公开 AscendCL + AIV MTE2 单边直读数据面，**Engram 路径（`libdeepep_ubmem.so` / `csrc/engram/*`）**不依赖 `AddressInfo`、`libhcomm`、`libhccl` 或 SHMEM 内部 `g_state` 符号（现有 MoE `csrc/runtime/session.cpp` 仍按仓内既有方式读取 `g_state`），并与 #26 收敛为仓内统一的 `EngramBuffer` 实现。
  - 通过公开 `aclrtGetDeviceInfo`（`ACL_DEV_ATTR_SUPER_POD_ID` / `ACL_DEV_ATTR_SUPER_POD_SERVER_ID` / `ACL_DEV_ATTR_DEVICE_FORM_FACTOR`）与 OS `boot_id` 划分 Scale-Up 域，支持单机 1P–8P 与同 UB 平面多机 CLOS（最高 256 卡），以及 1 GiB 大页（`aclshmemx_init_attr_with_buffers`）与 2 MiB 对称回退。

## 接口原型

```python
from deep_ep import EngramBuffer

class EngramBuffer:
    def __init__(
        self,
        group: dist.ProcessGroup,
        num_gpu_bytes: int,
        num_rdma_storage_bytes: int,
        use_cpu_rdma_storage: bool,
        num_allocated_qps: int,
        qp_depth: int,
        restrict_rd_atomic: bool = False,
        allow_hybrid_mode: bool = True,
        sl_idx: Optional[int] = None,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        *,
        use_huge1g_page: bool = True,
    ) -> None: ...

    @staticmethod
    def get_storage_size_hint(
        group: dist.ProcessGroup,
        num_entries_per_layer: List[int],
        hidden: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype = torch.bfloat16,
        num_sf_packs: int = 0,
    ) -> Tuple[int, int]: ...

    @staticmethod
    def get_theoretical_config(
        group: dist.ProcessGroup,
        num_layers: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        num_max_read_requests_per_qp: int = 16,
    ) -> Tuple[int, int, bool]: ...

    def set_config(
        self,
        num_entries_per_layer: List[int],
        hidden: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype = torch.bfloat16,
        num_sf_packs: int = 0,
    ) -> None: ...

    def write(
        self,
        storages: List[torch.Tensor],
        sfs: Optional[List[torch.Tensor]] = None,
    ) -> None: ...

    def fetch(
        self,
        indices: torch.Tensor,
        num_qps: int = 0,
        use_tma_aligned_col_major_sf: bool = True,
    ) -> List[Callable]: ...

    def destroy(self) -> None: ...
```

### 返回值约定

- `get_storage_size_hint(...)` 返回 `(num_gpu_bytes, num_rdma_storage_bytes)`（均按 `2 MiB` 向上对齐）。
- `get_theoretical_config(...)` 返回 `(0, 0, False)`。
- `fetch(indices, num_qps=0, use_tma_aligned_col_major_sf=True)` 要求 `indices` 为连续的 NPU `int32` 张量（形状 `[L, T, E]`），`num_qps` 仅支持 `0`；在当前 NPU 流上异步发射并返回长度为 `L` 的 hook 列表 `hooks`：
  - BF16 模式：`hooks[l]()` 返回 `fetched[l]`（形状 `[T, E * H]`，`bfloat16`）；
  - FP8 模式：`hooks[l]()` 返回 `(fetched[l], fetched_sf[l])`，其中 `fetched_sf[l]` 形状 `[T, E * num_sf_packs]`（`int16`），`use_tma_aligned_col_major_sf=True` 时 stride 为 `(1, T)`，`False` 时为 `(E * num_sf_packs, 1)`。
  - **视图有效期**：`fetched[l]` 复用接收区缓冲，需要保留结果时请在下次 `fetch()`、`set_config()` 或 `destroy()` 前复制；仅读取 `indices >= 0` 对应位置，负索引位置的 FP8 缩放因子未定义。

## 环境变量

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `DEEPEP_ENGRAM_CACHE_DIR` | 运行时与核函数磁盘 JIT 缓存根目录（回退 `DEEPEP_JIT_CACHE_DIR`） | `~/.cache/deep_ep/engram_jit` |
| `DEEPEP_ENGRAM_JIT_DISABLE` | 设为 `1`/`true`/`on` 时禁止运行期编译，仅允许命中缓存（回退 `DEEPEP_JIT_DISABLE`） | 关闭 |
| `DEEPEP_ENGRAM_NUM_VEC_CORES` | 可选覆盖核函数发射的 AIV 核数（`0` 或未设置表示使用设备默认全部 AIV） | `0` |
| `DEEPEP_ENGRAM_DISABLE_PYBIND` | 设为 `1` 时禁用 C++ pybind11 快速发射扩展，回退纯 Python `ctypes` 路径 | 关闭 |
| `DEEPEP_ENGRAM_ASYNC_LAUNCH` | 设为 `0` 时在 pybind11 扩展中使用同步流排空发射，默认走 `OpCommand::RunOpApiV2` 异步任务队列 | 开启 |
| `DEEPEP_SHMEM_ROOT` / `SHMEM_ROOT` | 源码检出（未安装 wheel）按需编译 `libdeepep_ubmem.so` 时的 ACLSHMEM SDK 路径；已安装 wheel 自动使用内置 `.libs/libshmem.so` 与 `libdeepep_ubmem.so` | 仓内 `third-party/shmem/install/shmem` |

## 调用示例

```python
import os
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from deep_ep import EngramBuffer

local_rank = int(os.environ.get("LOCAL_RANK", "0"))
torch.npu.set_device(local_rank)
dist.init_process_group(backend="hccl")
group = dist.group.WORLD

entries_per_layer = [1024, 1536]
hidden = 256
num_sf_packs = 4
entries_per_token = 24
max_tokens = 384

num_gpu_bytes, num_rdma_storage_bytes = EngramBuffer.get_storage_size_hint(
    group, entries_per_layer, hidden, max_tokens, entries_per_token,
    dtype=torch.float8_e4m3fn, num_sf_packs=num_sf_packs,
)
num_qps, qp_depth, restrict_rd_atomic = EngramBuffer.get_theoretical_config(
    group, len(entries_per_layer), max_tokens, entries_per_token,
)
buf = EngramBuffer(
    group, num_gpu_bytes, num_rdma_storage_bytes,
    use_cpu_rdma_storage=False,
    num_allocated_qps=num_qps,
    qp_depth=qp_depth,
    restrict_rd_atomic=restrict_rd_atomic,
    explicitly_destroy=True,
)
buf.set_config(
    entries_per_layer, hidden, max_tokens, entries_per_token,
    dtype=torch.float8_e4m3fn, num_sf_packs=num_sf_packs,
)

world = dist.get_world_size(group)
storages = [
    torch.randn((n, hidden), dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    for n in entries_per_layer
]
sfs = [
    torch.randint(-30000, 30000, (world * n, num_sf_packs), dtype=torch.int16, device="npu")
    for n in entries_per_layer
]
buf.write(storages, sfs)

# 索引须落在当前卡所属 Scale-Up 域 [domain_start * n, (domain_start + num_scaleup_ranks) * n) 内
domain_start = buf.rank_idx - buf.scaleup_rank_idx
indices = torch.stack(
    [
        torch.randint(
            domain_start * n,
            (domain_start + buf.num_scaleup_ranks) * n,
            (6, entries_per_token),
            dtype=torch.int32,
            device="npu",
        )
        for n in entries_per_layer
    ],
    dim=0,
)
hooks = buf.fetch(indices, num_qps=0, use_tma_aligned_col_major_sf=True)
layer0_x, layer0_sf = hooks[0]()

buf.destroy()
dist.destroy_process_group()
```

## 源码与测试

- 原生实现：`csrc/engram/engram_fetch.hpp`、`csrc/engram/ubmem_runtime.cpp`、`csrc/engram/engram_pybind.cpp`（wheel 构建时通过根 `CMakeLists.txt` 预编译 `libdeepep_ubmem.so` 并链接仓内 `libdeepep_instances.so` / `libshmem.so` / `libascendcl.so`，同时安装源码至 `deep_ep/_engram_src/`；含 `torch_npu` C++ 头文件时按需 JIT 编译 pybind11 快速发射扩展并零拷贝复用 UBMEM `num_gpu_bytes` 接收区，纯 CPU 环境自动回退 Python 路径）
- Python 封装与 CPU 标杆：`deep_ep/buffers/engram.py`、`deep_ep/buffers/_ubmem.py`
- Host 单元测试：

```bash
# Host CPU 单元测试
python -m pytest tests/engram tests/runtime/test_native_lifecycle.py -q
```

## 标准性能用例与回归

仓内标准精度与性能基准位于 [benchmarks/engram/](../benchmarks/engram/README.md)，包含 27 个标准 Decode/Prefill 规格（`dsv4_1_standard.json`）与 18 个热点/半满图/跨机/空洞负载规格（`dsv4_1_workloads.json`），支持无 NPU 离线规划、单机 1P/2P/4P/8P 与跨机多节点实测及基线对比：

```bash
# 无 NPU 离线检查 27 个标准用例矩阵
python -I benchmarks/engram/bench_engram.py --plan

# 单机 8 卡精度 + Hot/Cold-L2 性能 + HBM 采集
torchrun --standalone --nproc_per_node=8 benchmarks/engram/bench_engram.py \
    --label Ours --out ./engram_bench_8p

# 离线对比基线与候选结果（输出 Markdown 对比表与 CSV，并核对 SHA-256 逐位一致）
python -I benchmarks/engram/bench_engram.py \
    --compare ./base/summary.json ./cand/summary.json --compare-csv ./compare.csv
```

完整运行方式、多机命令、统计口径与 Ascend 950DT 实测基线数据见 [Engram 基准说明](../benchmarks/engram/README.md)。
