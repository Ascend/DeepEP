# Engram 分布式查表基准（`benchmarks/engram`）

本目录维护 Ascend 950DT（`DAV_3510`，支持 28C / 32C / 36C 及切核部署）`deep_ep.EngramBuffer` 的标准精度与性能基准，采用全流式内存标杆设计，**单机（1P/2P/4P/8P）与跨机多节点（2×8P=16P / 4×8P=32P 等）均无需共享文件系统**。

## 1. 标准用例矩阵

| 套件 | 配置文件 | 规格数 | 覆盖范围 |
| --- | --- | ---: | --- |
| `standard`（默认） | [configs/dsv4_1_standard.json](configs/dsv4_1_standard.json) | **27** | 3 组配置（`fp8_col`、`fp8_row`、`bf16`）× 9 档批量：Decode MTP=6（`B=1/16/22/32/48/64`，即 `T=6/96/132/192/288/384`）+ Prefill（`1K / 4K / 16K`）；`L=2`、`entries_per_layer=[524288, 524309]`、`H=256`、`E=24` |
| `workloads` | [configs/dsv4_1_workloads.json](configs/dsv4_1_workloads.json) | **18** | 3 组配置 × 6 类实际推理负载：半满捕获图尾部热点（`pad50`）、`zipf_1.1` 偏斜热点、远端读取（`cross_host_only`，仅在 Scale-Up 域内存在跨机对端时为 100% 跨机读取；单机多卡退回同机其他卡、单卡退回本卡，保证跨机测量请加 `--require-cross-node-scaleup`）、50% 负索引空洞（`holes_50pct`） |

## 2. 运行方式

### 2.1 无 NPU 离线规划（不依赖 Torch/NPU，不写盘）

```bash
python -I benchmarks/engram/bench_engram.py --plan
python -I benchmarks/engram/bench_engram.py --suite workloads --plan
python -m pytest tests/engram/test_engram_benchmark.py -q
```

### 2.2 单机 NPU 实测（1P / 2P / 4P / 8P）

```bash
# 单机 8 卡：先执行全 rank 0-ULP 精度预检，再采集 27 个标准规格的 Hot/Cold-L2 与 HBM
torchrun --standalone --nproc_per_node=8 benchmarks/engram/bench_engram.py \
    --label Ours --out ./engram_bench_8p

# 负载专项（半满图 pad50、Zipf 1.1、跨卡远端读、50% 空洞）
torchrun --standalone --nproc_per_node=8 benchmarks/engram/bench_engram.py \
    --suite workloads --label Ours --out ./engram_workloads_8p

# 950DT 28C / 32C / 36C 及切核 AIV 核数扫描
for vc in 28 32 36 56 64 72; do
    torchrun --standalone --nproc_per_node=8 benchmarks/engram/bench_engram.py \
        --configs fp8_col bf16 --cases decode_mtp6_B1 decode_mtp6_B22 decode_mtp6_B64 prefill_16k \
        --vec-cores "$vc" --label "Ours_aiv${vc}" --out "./engram_sku_aiv${vc}"
done
```

### 2.3 跨机多节点实测（无需 NFS / 共享存储）

```bash
# Node 0（NODE0_IP 替换为节点 0 可达 IP，多网卡环境同步设置 HCCL/GLOO/TP_SOCKET_IFNAME）
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 \
    --master_addr=<NODE0_IP> --master_port=29500 \
    benchmarks/engram/bench_engram.py --require-cross-node-scaleup \
    --label Ours_16p --out ./engram_bench_16p

# Node 1（同时启动）
torchrun --nnodes=2 --node_rank=1 --nproc_per_node=8 \
    --master_addr=<NODE0_IP> --master_port=29500 \
    benchmarks/engram/bench_engram.py --require-cross-node-scaleup \
    --label Ours_16p --out ./engram_bench_16p
```

### 2.4 基线与候选版本回归对比（用于合入前校验性能不劣化或刷新优化数据）

使用同一环境与配置分别跑基线（如 `main` 或官方 `DeepEP-Ascend`）与 PR 分支，再离线对比：

```bash
python -I benchmarks/engram/bench_engram.py \
    --compare ./base/summary.json ./cand/summary.json \
    --compare-csv ./compare.csv --fail-on-regression-pct 5.0
```

`--compare` 自动核对 rank 0 精度输出的 SHA-256 逐位一致性（任何偏差直接返回非零），并输出 Hot/Cold-L2 时延变化率（负值表示时延降低）、加速比、候选版 P50/P95/P99、逻辑带宽与 HBM 差值。

## 3. 统计口径

详细定义见 [性能说明](../../docs/performance.md#engram-分布式查表) 与 [精度说明](../../docs/precision.md#engram-分布式查表)：

- **精度预检**：默认在计时前校验所有 rank 的 `T=0`、`special_all_ranks`（含 `NaN/±Inf/±0/extrema`）、`all_holes`、`holes_50pct`、`pad50`、`zipf_1.1`、`cross_host_only` 及 `Pre16K` 0-ULP 逐字节一致与 FP8 SF stride；传入 `--skip-check` 会记录 `accuracy_checked=false`。
- **Hot-L2**：25 组轮换随机 `indices`（避免重复索引伪造 L2 命中），在 `dist.barrier` 后执行固定对齐前缀（12 次 `8192×8192` FP32 `exp`），5 轮预热 + 20 轮正式采样（Level1 + `PipeUtilization`），按每轮最慢卡（`rank_max`）计算均值及 `(N-1)×p` 线性插值 P50/P95/P99。
- **Cold-L2**：全 rank 对称启用 Level0 profiler，每轮发射前执行 `256 MiB` L2 冲刷与 `dist.barrier` 同步争用，5 轮预热 + 15 轮正式采样，`rank_max_mean_us` 为去掉首尾各 1 个极值的截尾均值（同步保留未截尾均值与 P50/P95/P99）。
- **输出产物**：Rank 0 生成 `summary.json`（含每轮最慢卡耗时、各卡统计值、配置指纹与环境元信息）、`perf.csv`、`ranks.csv`。

## 4. Ascend 950DT 基线实测数据

环境：Ascend 950DT 96 GiB HBM（32C / 64 AIV）、CANN `9.3.0.P257`、PyTorch `2.10.0` + `torch_npu 2.10.0.post7`。基线为官方 `DeepEP-Ascend 1.1.0`（同机独立隔离目录运行），负的变化率表示时延降低。

### 4.1 8P 独立精度预检与 27 个标准性能用例实测（`bench_engram.py`，Ours SHMEM+UBMEM vs Official `DeepEP-Ascend 1.1.0`）

- **精度预检**：27 项独立精度预检全部通过（`entries_per_layer=[65536, 65557]`，3 组配置 × 9 类场景，有效槽位 0-ULP 且 rank 0 SHA-256 逐位一致，0 处不一致）。
- **标准性能用例**：另对 27 项标准性能用例（`entries_per_layer=[524288, 524309]`）测量 Hot-L2 与 Cold-L2 时延：
  - **单卡 HBM 占用（`aclrtGetMemInfo`）**：`fp8_col` `1296.6 → 1066.2 MiB`（**节省 230.4 MiB**），`fp8_row` `1296.7 → 1066.2 MiB`（**节省 230.4 MiB**），`bf16` `1296.6 → 1066.2 MiB`（**节省 230.3 MiB**）。
  - **Hot-L2**：**27/27 全部降低**（`-15.8%`～`-68.7%`，`1.19×`～`3.20×`，`bf16 16K` 达 `1466.17 μs / 274.63 GB/s`、`-63.1%` / `2.71×`）。
  - **Cold-L2**：**27/27 全部降低**（`-22.9%`～`-67.3%`，`1.30×`～`3.06×`，`bf16 16K` 达 `1465.71 μs / 274.72 GB/s`、`-63.1%` / `2.71×`，8 卡极差仅 `3.4 μs`）。

| 用例 Tag | T | Official Hot (μs) | Ours Hot (μs) | Hot 变化 | Official Cold (μs) | Ours Cold (μs) | Cold 变化 | Ours Cold P50/P95/P99 (μs) | Ours Cold GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp8_col_decode_mtp6_B1` | 6 | 14.36 | 4.50 | -68.7% | 14.84 | 4.86 | -67.3% | 5.0 / 5.5 / 5.5 | 15.18 |
| `fp8_col_decode_mtp6_B16` | 96 | 30.22 | 16.61 | -45.0% | 30.72 | 16.96 | -44.8% | 17.0 / 18.0 / 18.6 | 69.57 |
| `fp8_col_decode_mtp6_B22` | 132 | 39.38 | 21.38 | -45.7% | 39.68 | 22.27 | -43.9% | 22.4 / 23.2 / 23.4 | 72.82 |
| `fp8_col_decode_mtp6_B32` | 192 | 53.80 | 28.14 | -47.7% | 54.46 | 27.56 | -49.4% | 27.7 / 28.6 / 29.4 | 85.62 |
| `fp8_col_decode_mtp6_B48` | 288 | 77.71 | 39.24 | -49.5% | 78.27 | 39.51 | -49.5% | 39.3 / 40.4 / 40.5 | 89.58 |
| `fp8_col_decode_mtp6_B64` | 384 | 101.19 | 50.67 | -49.9% | 102.41 | 51.05 | -50.1% | 51.1 / 51.9 / 52.0 | 92.43 |
| `fp8_col_prefill_1k` | 1024 | 258.39 | 128.41 | -50.3% | 263.03 | 129.89 | -50.6% | 129.7 / 135.0 / 135.0 | 96.87 |
| `fp8_col_prefill_4k` | 4096 | 1002.93 | 496.80 | -50.5% | 1029.27 | 498.11 | -51.6% | 498.3 / 499.5 / 500.6 | 101.04 |
| `fp8_col_prefill_16k` | 16384 | 4044.28 | 1972.54 | -51.2% | 4061.39 | 1974.66 | -51.4% | 1974.1 / 1981.1 / 1981.6 | 101.96 |
| `fp8_row_decode_mtp6_B1` | 6 | 6.60 | 5.56 | -15.8% | 7.07 | 5.27 | -25.4% | 5.3 / 5.7 / 5.7 | 13.99 |
| `fp8_row_decode_mtp6_B16` | 96 | 28.54 | 15.66 | -45.1% | 29.50 | 16.12 | -45.4% | 16.2 / 16.9 / 17.2 | 73.17 |
| `fp8_row_decode_mtp6_B22` | 132 | 37.64 | 20.83 | -44.7% | 38.65 | 21.27 | -45.0% | 21.2 / 22.2 / 22.7 | 76.24 |
| `fp8_row_decode_mtp6_B32` | 192 | 52.70 | 27.25 | -48.3% | 53.87 | 27.56 | -48.8% | 27.6 / 28.6 / 28.9 | 85.61 |
| `fp8_row_decode_mtp6_B48` | 288 | 76.68 | 39.41 | -48.6% | 77.96 | 39.65 | -49.1% | 39.6 / 40.2 / 40.3 | 89.25 |
| `fp8_row_decode_mtp6_B64` | 384 | 100.13 | 50.50 | -49.6% | 102.16 | 51.49 | -49.6% | 51.3 / 53.2 / 53.5 | 91.63 |
| `fp8_row_prefill_1k` | 1024 | 257.12 | 128.11 | -50.2% | 262.37 | 129.19 | -50.8% | 129.2 / 130.6 / 130.6 | 97.40 |
| `fp8_row_prefill_4k` | 4096 | 1001.06 | 497.16 | -50.3% | 1027.88 | 498.23 | -51.5% | 497.8 / 502.5 / 503.1 | 101.02 |
| `fp8_row_prefill_16k` | 16384 | 4037.33 | 1971.79 | -51.2% | 4053.74 | 1974.10 | -51.3% | 1974.4 / 1977.5 / 1978.3 | 101.98 |
| `bf16_decode_mtp6_B1` | 6 | 6.40 | 5.06 | -20.9% | 6.27 | 4.83 | -22.9% | 4.9 / 5.5 / 5.6 | 30.50 |
| `bf16_decode_mtp6_B16` | 96 | 26.84 | 12.47 | -53.5% | 27.52 | 12.74 | -53.7% | 12.8 / 15.2 / 18.4 | 185.11 |
| `bf16_decode_mtp6_B22` | 132 | 35.52 | 16.22 | -54.3% | 36.26 | 16.47 | -54.6% | 16.4 / 18.4 / 19.3 | 197.01 |
| `bf16_decode_mtp6_B32` | 192 | 50.23 | 21.01 | -58.2% | 51.10 | 21.57 | -57.8% | 21.6 / 22.9 / 23.6 | 218.73 |
| `bf16_decode_mtp6_B48` | 288 | 73.60 | 30.05 | -59.2% | 74.82 | 30.50 | -59.2% | 30.3 / 33.3 / 33.7 | 232.10 |
| `bf16_decode_mtp6_B64` | 384 | 96.74 | 38.77 | -59.9% | 98.26 | 39.08 | -60.2% | 39.0 / 41.4 / 44.0 | 241.51 |
| `bf16_prefill_1k` | 1024 | 250.56 | 97.12 | -61.2% | 253.97 | 97.87 | -61.5% | 97.5 / 101.8 / 102.8 | 257.12 |
| `bf16_prefill_4k` | 4096 | 992.09 | 370.74 | -62.6% | 999.83 | 370.86 | -62.9% | 370.9 / 374.0 / 374.6 | 271.43 |
| `bf16_prefill_16k` | 16384 | 3970.99 | 1466.17 | -63.1% | 3973.02 | 1465.71 | -63.1% | 1465.4 / 1469.4 / 1469.5 | 274.72 |

### 4.2 1P / 2P / 4P / 8P 跨卡规模汇总（静默独占实测，同口径 27 用例）

| 规模 | Hot-L2 时延变化范围（中位加速） | Cold-L2 时延变化范围（中位加速） | 单卡 HBM 节省（FP8 / BF16） |
| ---: | --- | --- | --- |
| **1P** | `-84.6%` ～ `-21.9%`（中位 `4.01×`，27/27 降低） | `-84.7%` ～ `-19.4%`（中位 `4.01×`，27/27 降低） | `0.0 / 0.0 MiB` |
| **2P** | `-63.6%` ～ `+0.5%`（中位 `1.00×`，大包达链路线速持平） | `-65.0%` ～ `-0.0%`（中位 `1.07×`，27/27 降低） | `+267.2 / +257.0 MiB` |
| **4P** | `-67.3%` ～ `-5.3%`（中位 `1.11×`，27/27 降低） | `-67.7%` ～ `-7.3%`（中位 `1.13×`，27/27 降低） | `+266.2 / +257.4 MiB` |
| **8P** | `-68.7%` ～ `-15.8%`（中位 `2.01×`，27/27 降低） | `-67.3%` ～ `-22.9%`（中位 `2.03×`，27/27 降低） | `+230.4 / +230.3 MiB` |

### 4.3 后续变更合入要求

- **功能特性类 PR**（不以优化 `EngramBuffer` 性能为目的）：合入前对受影响规模跑 `bench_engram.py --compare`，确认 SHA-256 逐位一致且无性能劣化。
- **性能优化类 PR**：合入前使用同一环境与 `dsv4_1_standard.json` / `dsv4_1_workloads.json` 同口径复测基线与 PR，在 PR 描述及本页刷新性能对比数据。
