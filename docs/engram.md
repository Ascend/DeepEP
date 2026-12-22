# Engram UBMEM 分布式查表（`EngramBuffer`）

`deep_ep.EngramBuffer`（定义于 `deep_ep.buffers.engram`，通过 `deep_ep.__getattr__` 按需懒导出）面向 Ascend 950（`DAV_3510`）UnifiedBus（UBMEM）Scale-Up 对称内存域，提供 DeepSeek Engram 跨卡分布式嵌入表查表拉取能力，并严格保持与上游 `deepseek-ai/DeepEP-Ascend` 一致的输入输出参数与 hook 返回语义。

## 特性与边界

- **完全对齐上游接口**：`EngramBuffer.__init__`（含 `num_rdma_storage_size` 兼容别名）、`get_storage_size_hint`、`get_theoretical_config`、`set_config`、`write`、`fetch(indices, num_qps=0, use_tma_aligned_col_major_sf=True) -> List[Callable]`、`destroy` 与上游签名逐项一致。
- **SHMEM 控制面 + UBMEM 数据面（零非公开接口）**：控制面复用仓内锁定的公开 ACLSHMEM SDK（独立 `instance_id`、`ACLSHMEMX_INIT_WITH_UNIQUEID`、`ACLSHMEM_DATA_OP_MTE`）与公开 AscendCL API（`libascendcl`），完全不依赖非公开 `AddressInfo`（`TopoAddrInfoGet`）、`libhcomm` 或 `libhccl`；数据面沿用 `bisheng` 编译的 AIV MTE2 单边直读核函数，与 `ElasticBuffer` / `Buffer` / `MegaMoE` 可在同进程以不同 `instance_id` 共存（支持同组或不同 `ProcessGroup`；因锁定版本 ACLSHMEM 在首个实例初始化后冻结进程级 UDMA QP 配置，若同进程同时创建需要自定义 UDMA QP 数的 `ElasticBuffer` / `Buffer`，应先初始化后者再创建 `EngramBuffer`）。
- **拓扑自适应**：通过公开 `aclrtGetDeviceInfo`（`ACL_DEV_ATTR_SUPER_POD_ID` / `ACL_DEV_ATTR_SUPER_POD_SERVER_ID`）与 OS `boot_id` 自动划分本地 Scale-Up 域，支持单机 1P–8P 与同 UB 平面多机 CLOS（最高 256 卡），并支持 1 GiB 大页（`aclshmemx_init_attr_with_buffers`，自动对称回退 2 MiB）。
- **0-ULP 逐位等价**：支持 `torch.bfloat16` 与 `torch.float8_e4m3fn`（配 16-bit Scale Factor），合法非负索引须落在当前卡所属 Scale-Up 域 `[domain_start * N_l, (domain_start + num_scaleup_ranks) * N_l)` 内；负索引（如 `-1`）视为空洞跳过读写，保持输出缓冲原有内容不变。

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
- `fetch(indices, num_qps=0, use_tma_aligned_col_major_sf=True)` 在当前 NPU 流上异步发射并返回长度为 `num_layers` 的 hook 列表 `hooks`（数据视图复用接收缓冲，在下一次 `fetch` 覆写前有效）：
  - BF16 模式：`hooks[l]()` 返回 `fetched[l]`（形状 `[T, E * H]`，`bfloat16`）；
  - FP8 模式：`hooks[l]()` 返回 `(fetched[l], fetched_sf[l])`，其中 `fetched_sf[l]` 形状 `[T, E * num_sf_packs]`（`int16`），`use_tma_aligned_col_major_sf=True` 时 stride 为 `(1, T)`，`False` 时为 `(E * num_sf_packs, 1)`。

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
- Host 单元测试与 NPU 功能/多实例共存验收脚本：

```bash
# Host CPU 单元测试
python -m pytest tests/engram tests/runtime/test_native_lifecycle.py -q

# 离线查看 NPU 验收阶段（无 NPU）
python -I scripts/validate_engram.py --plan

# Ascend 950 NPU 实机验收（1P/2P/4P/8P，含 DT_NEEDED 审计、1G/2M 0-ULP 精度、异组共存与 MoE Session 共存/在线扩缩容）
torchrun --standalone --nproc_per_node=8 scripts/validate_engram.py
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
