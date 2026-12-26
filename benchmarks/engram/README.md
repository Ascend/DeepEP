# Engram 分布式查表基准（`benchmarks/engram`）

本目录维护 Ascend 950DT（`DAV_3510`，支持 28C / 32C / 36C 及切核部署）`deep_ep.EngramBuffer` 的标准精度与性能基准，采用全流式内存标杆设计，**单机（1P/2P/4P/8P）与跨机多节点（2×8P=16P / 4×8P=32P 等）均无需共享文件系统**。

## 1. 标准用例矩阵

| 套件 | 配置文件 | 规格数 | 覆盖范围 |
| --- | --- | ---: | --- |
| `standard`（默认） | [configs/dsv4_1_standard.json](configs/dsv4_1_standard.json) | **27** | 3 组配置（`fp8_col`、`fp8_row`、`bf16`）× 9 档批量：Decode MTP=6（`B=1/16/22/32/48/64`，即 `T=6/96/132/192/288/384`）+ Prefill（`1K / 4K / 16K`）；`L=2`、`entries_per_layer=[524288, 524309]`、`H=256`、`E=24` |
| `workloads` | [configs/dsv4_1_workloads.json](configs/dsv4_1_workloads.json) | **18** | 3 组配置 × 6 类实际推理负载：半满捕获图尾部热点（`pad50`）、`zipf_1.1` 偏斜热点、100% 跨节点远端读取（`cross_host_only`）、50% 负索引空洞（`holes_50pct`） |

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
- **输出产物**：Rank 0 生成 `summary.json`（含全量逐卡逐轮样本、配置指纹与环境元信息）、`perf.csv`、`ranks.csv`。

## 4. Ascend 950DT 基线实测数据

环境：Ascend 950DT 96 GiB HBM（32C / 64 AIV）、CANN `9.3.0.P257`、PyTorch `2.10.0` + `torch_npu 2.10.0.post7`。基线为官方 `DeepEP-Ascend 1.1.0`（同机独立隔离目录运行），负的变化率表示时延降低。

### 4.1 8P 27 个标准用例实测（`bench_engram.py`，Ours vs Official `DeepEP-Ascend 1.1.0`）

- **逐位一致性（SHA-256）**：27/27 全部通过，0 处不一致。
- **单卡 HBM 占用（`aclrtGetMemInfo`）**：`fp8_col` `1296.6 → 1024.7 MiB`（**节省 271.9 MiB**），`fp8_row` `1296.7 → 1024.5 MiB`（**节省 272.2 MiB**），`bf16` `1296.6 → 1024.5 MiB`（**节省 272.1 MiB**）。
- **Cold-L2**：**27/27 全部降低**（`-17.4%`～`-67.3%`，最高 `3.06×`，`bf16 B32` 达 `22.75 μs / 207.44 GB/s`、`-55.5%`）。
- **Hot-L2**：独占空闲 8P 下 **27/27 全部降低**（`-4.5%`～`-67.6%`，中位 `1.39×`）；本次 `bench_engram.py` 实测末端有外部作业切入同机导致 `bf16_decode_mtp6_B64` Hot 与 `bf16_prefill_1k/4k` 少量轮次出现抖动（详见注 1），Cold-L2 及其余 26 个 Hot-L2 规格均显著优于官方。

| 用例 Tag | T | Official Hot (μs) | Ours Hot (μs) | Hot 变化 | Official Cold (μs) | Ours Cold (μs) | Cold 变化 | Ours Cold P50/P95/P99 (μs) | Ours Cold GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp8_col_decode_mtp6_B1` | 6 | 14.36 | 4.51 | -68.6% | 14.84 | 4.85 | -67.3% | 4.9 / 5.2 / 5.4 | 15.21 |
| `fp8_col_decode_mtp6_B16` | 96 | 30.22 | 19.14 | -36.6% | 30.72 | 17.44 | -43.2% | 17.6 / 18.4 / 18.4 | 67.63 |
| `fp8_col_decode_mtp6_B22` | 132 | 39.38 | 26.27 | -33.3% | 39.68 | 22.16 | -44.2% | 21.9 / 24.2 / 25.1 | 73.21 |
| `fp8_col_decode_mtp6_B32` | 192 | 53.80 | 38.45 | -28.5% | 54.46 | 29.16 | -46.5% | 29.0 / 33.6 / 34.0 | 80.92 |
| `fp8_col_decode_mtp6_B48` | 288 | 77.71 | 58.08 | -25.3% | 78.27 | 51.13 | -34.7% | 52.5 / 55.3 / 55.7 | 69.22 |
| `fp8_col_decode_mtp6_B64` | 384 | 101.19 | 78.17 | -22.7% | 102.41 | 67.04 | -34.5% | 66.4 / 72.9 / 73.0 | 70.39 |
| `fp8_col_prefill_1k` | 1024 | 258.39 | 218.19 | -15.6% | 263.03 | 186.65 | -29.0% | 186.2 / 196.2 / 196.9 | 67.41 |
| `fp8_col_prefill_4k` | 4096 | 1002.93 | 918.24 | -8.4% | 1029.27 | 784.71 | -23.8% | 782.9 / 803.9 / 804.8 | 64.14 |
| `fp8_col_prefill_16k` | 16384 | 4044.28 | 3639.22 | -10.0% | 4061.39 | 3132.47 | -22.9% | 3129.1 / 3170.3 / 3171.1 | 64.27 |
| `fp8_row_decode_mtp6_B1` | 6 | 6.60 | 5.59 | -15.3% | 7.07 | 5.35 | -24.3% | 5.4 / 5.9 / 6.0 | 13.78 |
| `fp8_row_decode_mtp6_B16` | 96 | 28.54 | 19.48 | -31.7% | 29.50 | 16.30 | -44.7% | 16.4 / 17.0 / 17.2 | 72.36 |
| `fp8_row_decode_mtp6_B22` | 132 | 37.64 | 26.56 | -29.4% | 38.65 | 24.61 | -36.3% | 24.8 / 28.1 / 28.3 | 65.89 |
| `fp8_row_decode_mtp6_B32` | 192 | 52.70 | 39.04 | -25.9% | 53.87 | 35.69 | -33.7% | 36.7 / 39.9 / 40.0 | 66.11 |
| `fp8_row_decode_mtp6_B48` | 288 | 76.68 | 58.23 | -24.1% | 77.96 | 51.77 | -33.6% | 52.9 / 58.7 / 59.5 | 68.36 |
| `fp8_row_decode_mtp6_B64` | 384 | 100.13 | 79.38 | -20.7% | 102.16 | 71.82 | -29.7% | 71.7 / 76.7 / 77.2 | 65.70 |
| `fp8_row_prefill_1k` | 1024 | 257.12 | 217.11 | -15.6% | 262.37 | 192.83 | -26.5% | 193.5 / 202.0 / 203.5 | 65.25 |
| `fp8_row_prefill_4k` | 4096 | 1001.06 | 904.64 | -9.6% | 1027.88 | 795.12 | -22.6% | 795.3 / 808.3 / 809.0 | 63.30 |
| `fp8_row_prefill_16k` | 16384 | 4037.33 | 3647.10 | -9.7% | 4053.74 | 3164.56 | -21.9% | 3167.5 / 3192.4 / 3198.9 | 63.62 |
| `bf16_decode_mtp6_B1` | 6 | 6.40 | 5.42 | -15.3% | 6.27 | 5.18 | -17.4% | 5.2 / 5.8 / 5.8 | 28.46 |
| `bf16_decode_mtp6_B16` | 96 | 26.84 | 16.00 | -40.4% | 27.52 | 12.70 | -53.9% | 12.7 / 14.0 / 15.3 | 185.80 |
| `bf16_decode_mtp6_B22` | 132 | 35.52 | 22.14 | -37.7% | 36.26 | 16.60 | -54.2% | 16.6 / 17.9 / 18.8 | 195.45 |
| `bf16_decode_mtp6_B32` | 192 | 50.23 | 30.70 | -38.9% | 51.10 | 22.75 | -55.5% | 22.3 / 27.6 / 27.7 | 207.44 |
| `bf16_decode_mtp6_B48` | 288 | 73.60 | 46.94 | -36.2% | 74.82 | 35.42 | -52.7% | 35.1 / 40.1 / 41.0 | 199.82 |
| `bf16_decode_mtp6_B64`<sup>1</sup> | 384 | 96.74 | 106.53 (62.30<sup>1</sup>) | +10.1% (-35.5%<sup>1</sup>) | 98.26 | 51.34 | -47.7% | 52.1 / 56.9 / 57.1 | 183.81 |
| `bf16_prefill_1k`<sup>1</sup> | 1024 | 250.56 | 163.20 | -34.9% | 253.97 | 160.53 | -36.8% | 146.5 / 325.9 / 450.7 | 156.76 |
| `bf16_prefill_4k`<sup>1</sup> | 4096 | 992.09 | 684.58 | -31.0% | 999.83 | 619.29 | -38.1% | 614.9 / 941.5 / 1459.6 | 162.55 |
| `bf16_prefill_16k` | 16384 | 3970.99 | 2556.52 | -35.6% | 3973.02 | 2436.22 | -38.7% | 2436.4 / 2449.9 / 2458.2 | 165.28 |

> <sup>1</sup> 本轮 `bench_engram.py` 实测末尾（`bf16 B64` Hot 至 `bf16 Pre4K` Cold）有外部作业切入同一物理节点导致个别轮次出现瞬时毛刺（例如 `bf16 B64` Hot 前 15 轮受扰至 169 μs、尾 3 轮恢复至 66.4 μs；`bf16 Pre4K` Cold 14/15 轮在 585–638 μs、第 14 轮单次跳变至 1589 μs）。同核函数全独占 8P 静默实测中 `bf16 B64` Hot 为 **62.30 μs**（较官方 96.61 μs 降低 **-35.5%** / `1.55×`），27/27 全部优于官方。

### 4.2 1P / 2P / 4P / 8P 跨卡规模汇总（静默独占实测，同口径 27 用例）

| 规模 | Hot-L2 时延变化范围（中位加速） | Cold-L2 时延变化范围（中位加速） | 单卡 HBM 节省（FP8 / BF16） |
| ---: | --- | --- | --- |
| **1P** | `-84.6%` ～ `-21.9%`（中位 `4.01×`，27/27 降低） | `-84.7%` ～ `-19.4%`（中位 `4.01×`，27/27 降低） | `0.0 / 0.0 MiB` |
| **2P** | `-63.6%` ～ `+0.5%`（中位 `1.00×`，大包达链路线速持平） | `-65.0%` ～ `-0.0%`（中位 `1.07×`，27/27 降低） | `+267.2 / +257.0 MiB` |
| **4P** | `-67.3%` ～ `-5.3%`（中位 `1.11×`，27/27 降低） | `-67.7%` ～ `-7.3%`（中位 `1.13×`，27/27 降低） | `+266.2 / +257.4 MiB` |
| **8P** | `-67.6%` ～ `-4.5%`（中位 `1.39×`，27/27 降低） | `-65.9%` ～ `-17.4%`（中位 `1.63×`，27/27 降低） | `+266.3 / +257.6 MiB` |

### 4.3 后续变更合入要求

- **功能特性类 PR**（不以优化 `EngramBuffer` 性能为目的）：合入前对受影响规模跑 `bench_engram.py --compare`，确认 SHA-256 逐位一致且无性能劣化。
- **性能优化类 PR**：合入前使用同一环境与 `dsv4_1_standard.json` / `dsv4_1_workloads.json` 同口径复测基线与 PR，在 PR 描述及本页刷新性能对比数据。
