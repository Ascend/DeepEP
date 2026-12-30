# DS Pro W8A8 FlexBal Training（EP32 `dense`）验证复现指南

> 本文档面向同事复现当前 **DS Pro（及 DS Flash / P1 / H=6144 F=2048 / P2small）W8A8 FlexBal 训练**在 4 节点 EP32（`dense` UDMA 建链）上的**逐 bit 精度校验 + 纯 Kernel / Event 性能基准**。所有环境路径、IP 与网口均已脱敏为占位符，按实际集群替换即可运行。

---

## 1. 验证目标与口径约定

### 1.1 代码分支与配置基线
- **代码仓库/分支**：`feature/megamoe-flexbal`
  - **基线（Base）**：`4d1663ec`
  - **优化版 v1**：`bb7945f8`（同步最优默认参数对齐 `8abc6be5` + 大模型/EP64+/无共享专家泛化优化）
  - **优化版 v2（最新推荐）**：`edda8251`（在 `bb7945f8` 基础上新增：多副本 FP32 Owner `dW` 跨 Tile 4 路双缓冲 UDMA GET 流水 `SumUdmaMultiRun` + 帮扶 AIV1 复用本核空闲 Token QP 将归约并发从 24 扩至 56 QP + 56 路 UDMA 加权瓦片切分 `WeightedOwnerTile` + 解禁 `guestPipe_`/`ShouldShareDw1` 的 `mod 32 == 2` 门槛 + `H=6144 F=2048` 反向 `RunFixed` 静态特化；对单专家瓦片总数 `< 1024` 的小权重模型如 P2small 自动保留 32 路切分避免小包额外开销）
- **关键默认行为**：
  - UDMA 建链默认 `DEEPEP_MEGAMOE_UDMA_QP_MODE=dense`（本次验证全部为 `dense` 场景）；
  - 数值保存红线：**严格保持 BF16 保存基准**（`gmm1_save_type="bf16"`、`shared_gmm1_save_type="bf16"`、`weight_grad_dtype=torch.float32`、`save_dispatched_x=False`）；
  - 权重预处理：路由权重与共享权重全部在计时循环外通过 `prepare_w8a8_weights(..., weight_quant="2d", sym_buffer=buf, symmetric_layer=0)` 提前准备好，不计入单步前向耗时。

### 1.2 测试 Shape 矩阵（EP64→EP32 缩放模型 + P2small 原生 EP32）
DS Pro / DS Flash / P1 实际目标部署为 EP64，本次在 EP32（4 机 × 8 卡）上保持**单卡本地专家数 `home=6`（总专家数 `E = world × home = 192`）**进行等比缩放验证：

| 用例名 | 模型对应 | `seq` | `hidden (H)` | `ffn (F)` | `topK (K)` | `home` (`E`) | `shared` | 路由分布 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `pro_sh1_balanced` | DS Pro（含共享，均衡） | 4096 | 7168 | 3072 | 6 | 6 (192) | 1 | `balanced` |
| `pro_sh1_corr` | DS Pro（含共享，多卡偏斜） | 4096 | 7168 | 3072 | 6 | 6 (192) | 1 | `corr` |
| `pro_sh1_hot` | DS Pro（含共享，极端双卡热点） | 4096 | 7168 | 3072 | 6 | 6 (192) | 1 | `hot` |
| `pro_sh0_corr` | DS Pro（纯路由无共享） | 4096 | 7168 | 3072 | 6 | 6 (192) | 0 | `corr` |
| `m6144_sh1_corr` | 6144×2048 E256（含共享，偏斜） | 4096 | 6144 | 2048 | 8 | 8 (256) | 1 | `corr` |
| `m6144_sh1_balanced` | 6144×2048 E256（含共享，均衡） | 4096 | 6144 | 2048 | 8 | 8 (256) | 1 | `balanced` |
| `flash_sh1_corr` | DS Flash（含共享） | 4096 | 5120 | 2304 | 6 | 6 (192) | 1 | `corr` |
| `p1_sh1_corr` | P1（含共享） | 4096 | 7168 | 2560 | 6 | 6 (192) | 1 | `corr` |
| `p2small_sh1_corr` | P2small 原生 EP32 | 4096 | 3584 | 1792 | 8 | 8 (256) | 1 | `corr` |

- **`balanced` 路由**：确定性轮询分配，全 32 卡每卡均匀分担 `seq × topK` 个 token（DS Pro 每卡 24,576 tok，每专家 4,096 tok），无跨卡副本。
- **`corr` 路由**（多卡分散热点压测）：所有偶数 rank（16 张卡）各自的前 2 个本地专家（共 32 个热点专家）承接 45% 的偏斜路由流量，其余 55% 均匀随机分布。在 `EP32, seq=4096, K=6, home=6` 下：
  - 全卡均值 `24,576 tok/rank`；
  - 偶数卡均值 `~35,617 tok`（2 个热专家各 `~13,318 tok`，4 个冷专家各 `~2,252 tok`）；
  - 奇数卡均值 `~13,535 tok`（最大/最小卡偏斜比约 **2.63×**）。
- **`hot` 路由**（极端 2 卡集中热点压测）：70% 流量集中打向 Rank 0 / Rank 1 共 `2 × home` 个专家，用于极限压测多副本 FP32 Owner 梯度归约。

### 1.3 精度与性能统计口径
- **逐 bit 精度校验**：
  - 抓取单步前反向全部输出张量 `y`、`dx`、`dp`、`dw1`、`dw2`（含共享专家时再加 `dsw1`、`dsw2`）；
  - 全 32 卡收集每个张量原始字节的 **SHA256**，要求 Base 与 Opt（及 `--use-defaults` 默认最优路径）**32 卡 × 全张量 100% 逐 bit 完全一致**。
- **性能双口径**：
  1. **完整 NPU Event 耗时**（`fwd_ms` / `bwd_ms` / `tot_ms`）：`warmup=4, iters=12`，每卡取 12 步中位数，全 32 卡取 `max`（包含 `moonep_rank` 规划、前反向主核及辅助算子/下发同步开销）；
  2. **纯 Kernel 耗时**（`k_fwd_ms` / `k_bwd_ms` / `k_plan_ms`）：使用 `torch_npu.profiler`（`Level0 + PipeUtilization`）跑 3 步解析 `kernel_details.csv`，提取 `mega_moe` 前向主核（`mega_moe_wave_a8w8`）与反向主核（`mega_moe_w8a8_backward`）中位数耗时；多机下开启 `--prof-local-only` 仅采 Node 0（rank 0..7，已覆盖热偶数卡与冷奇数卡）取 8 卡 `max`（其余 24 卡同步跑相同 3 步保持集合通信对齐）。
- **有效算力与 MFU 计算**（对齐仓库 `experiments/megamoe/scripts/run_p2small_ep32.py` 口径，Ascend 950DT 单卡 MXFP8 峰值 **`864 TFLOPS`**）：
  - $\text{FLOPs}_{\text{fwd}} = 6 \cdot S \cdot (K + \text{shared}) \cdot H \cdot F$
  - $\text{FLOPs}_{\text{bwd}} = 12 \cdot S \cdot (K + \text{shared}) \cdot H \cdot F$
  - $\text{TFLOPS} = \frac{\text{FLOPs}}{\text{ms} \times 10^{-3} \times 10^{12}}$，$\text{MFU} = \frac{\text{TFLOPS}}{864} \times 100\%$

---

## 2. 编译环境与构建命令

### 2.1 软件依赖
- **硬件**：4 节点 × 8 卡 Ascend 950DT（EP32，单机 8 卡可用相同脚本直接跑 EP8）；
- **CANN**：编译使用 CANN 9.2.0，运行与 Profiler 采集使用 CANN 9.2.1（含 `tools/profiler/bin`）；
- **Python / PyTorch**：Python 3.12 + 对应版本 `torch` / `torch_npu` + `pybind11`；
- **三方依赖**：`CATLASS_ROOT` 与仓库 pinned SHMEM SDK（`SHMEM_ROOT`，支持 `on-demand QP0 + port-weighted QP`）。

### 2.2 CMake 编译命令（快速验证 W8A8 训练 / 全量编译）
```bash
set -eo pipefail
export ASCEND_HOME_PATH="<CANN_BUILD_HOME>"   # 如 /usr/local/Ascend/cann-9.2.0
source "$ASCEND_HOME_PATH/set_env.sh" >/dev/null

PY="<PYTHON_BIN>"                              # 如 python3.12
TORCH_PREFIX=$("$PY" -c "import torch; print(torch.utils.cmake_prefix_path)")
PYBIND_PREFIX=$("$PY" -c "import pybind11; print(pybind11.get_cmake_dir())")
TORCH_NPU_PREFIX=$("$PY" -c "import torch_npu, os; print(os.path.dirname(torch_npu.__file__))")

SRC="<REPO_ROOT>"
BUILD_DIR="<BUILD_DIR>"

cmake -S "$SRC" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PY" \
  -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" \
  -DCMAKE_PREFIX_PATH="$TORCH_PREFIX;$PYBIND_PREFIX" \
  -DTORCH_NPU_PATH="$TORCH_NPU_PREFIX" \
  -DCATLASS_ROOT="<CATLASS_ROOT>" \
  -DSHMEM_ROOT="<SHMEM_SDK_ROOT>" \
  -DDEEPEP_BUILD_MEGAMOE=ON \
  -DDEEPEP_MEGAMOE_BUILD_MODE=w8a8_train \
  -DDEEPEP_MEGAMOE_UDMA=ON \
  -DDEEPEP_MEGAMOE_TIMER=OFF

# 仅编译 W8A8 训练核与扩展（若验证全量含推理/BF16，将 BUILD_MODE 改为 full 并直接 cmake --build "$BUILD_DIR" -j 12）
cmake --build "$BUILD_DIR" -j 12
```

> 产物打包/安装目录 `<PKG_DIR>` 需包含 `deep_ep/`（含 `.libs/libshmem*.so`）与 `deep_ep_experimental/megamoe/`（含 `_C*.so` 与 `libmegamoe_kernel.so`）。

---

## 3. 复现脚本

### 3.1 验证主脚本 `bench_w8a8_ep32.py`
支持 `--routes corr,balanced` 在**同一次 `SymmBuffer` 建链内连续测试多组路由**（省去重复建链耗时），并支持 `--use-defaults` 验证零手动参数的默认最优路径：

```python
"""W8A8 FlexBal Training verifier: 32-rank bitwise SHA256 + NPU Event & Ascend Profiler pure-kernel MFU."""
import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import tempfile
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import torch_npu


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def make_routes(world: int, home: int, seq: int, topk: int, route_kind: str, rank: int, device):
    num_experts = world * home
    gen = torch.Generator().manual_seed(20261230 + rank * 37)
    if route_kind == "balanced":
        idx = torch.arange(seq * topk, dtype=torch.int64)
        ids = ((idx + rank * home) % num_experts).view(seq, topk).to(torch.int32)
        return ids.to(device=device)
    if route_kind == "corr":
        # Multi-rank dispersed hotspots: 2 hot experts on every even rank
        hot_experts = []
        step = 2 if world >= 2 else 1
        for r in range(0, world, step):
            hot_experts.append(r * home)
            if home > 1:
                hot_experts.append(r * home + 1)
        ids = torch.empty((seq, topk), dtype=torch.int32)
        for row in range(seq):
            if (row * 17 + rank) % 20 < 9:
                perm = torch.randperm(len(hot_experts), generator=gen)[:topk]
                ids[row] = torch.tensor([hot_experts[int(i)] for i in perm], dtype=torch.int32)
            else:
                ids[row] = torch.randperm(num_experts, generator=gen)[:topk].to(torch.int32)
        return ids.to(device=device)
    if route_kind == "hot":
        # Extreme 2-rank hotspot stress test for multi-replica owner FP32 dW reduction
        hot_count = max(topk, min(num_experts, home * 2))
        hot_experts = list(range(hot_count))
        ids = torch.empty((seq, topk), dtype=torch.int32)
        for row in range(seq):
            if row % 10 < 7:
                perm = torch.randperm(len(hot_experts), generator=gen)[:topk]
                ids[row] = torch.tensor([hot_experts[int(i)] for i in perm], dtype=torch.int32)
            else:
                ids[row] = torch.randperm(num_experts, generator=gen)[:topk].to(torch.int32)
        return ids.to(device=device)
    raise ValueError(f"Unsupported route_kind: {route_kind}")


def make_inputs(seq, hidden, ffn, topk, home, shared, rank, device):
    gen = torch.Generator().manual_seed(20260825 + rank)
    x = (torch.randn((seq, hidden), generator=gen) * 0.5).bfloat16().to(device)
    dy = (torch.randn((seq, hidden), generator=gen) * 0.5).bfloat16().to(device)
    p = torch.rand((seq, topk), generator=gen)
    p = (p / p.sum(dim=1, keepdim=True)).to(dtype=torch.float32, device=device)
    w1 = (torch.randn((home, 2 * ffn, hidden), generator=gen) * (hidden ** -0.5)).bfloat16().to(device)
    w2 = (torch.randn((home, hidden, ffn), generator=gen) * (ffn ** -0.5)).bfloat16().to(device)
    sw1 = sw2 = None
    if shared > 0:
        sw1 = (torch.randn((shared, 2 * ffn, hidden), generator=gen) * (hidden ** -0.5)).bfloat16().to(device)
        sw2 = (torch.randn((shared, hidden, ffn), generator=gen) * (ffn ** -0.5)).bfloat16().to(device)
    return x, dy, p, w1, w2, sw1, sw2


def parse_kernel_csv(prof_dir: str):
    csvs = glob.glob(os.path.join(prof_dir, "**", "kernel_details.csv"), recursive=True)
    fwd_us, bwd_us, plan_us = [], [], []
    for path in csvs:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                name = row.get("Name", "") or row.get("Kernel Name", "")
                dur_s = row.get("Duration(us)", "") or row.get("Task Duration(us)", "")
                if not dur_s:
                    continue
                try:
                    dur = float(dur_s)
                except ValueError:
                    continue
                low = name.lower()
                if "mega_moe" in low and ("forward" in low or "a8w8" in low or "wave" in low):
                    fwd_us.append(dur)
                elif "mega_moe" in low and "backward" in low:
                    bwd_us.append(dur)
                elif "moonep" in low or "rank_plan" in low:
                    plan_us.append(dur)
    return {
        "k_fwd_ms": round(float(np.median(fwd_us)) / 1000.0, 3) if fwd_us else 0.0,
        "k_bwd_ms": round(float(np.median(bwd_us)) / 1000.0, 3) if bwd_us else 0.0,
        "k_plan_ms": round(float(np.median(plan_us)) / 1000.0, 3) if plan_us else 0.0,
        "k_counts": (len(fwd_us), len(bwd_us), len(plan_us)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="corr,balanced")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=7168)
    ap.add_argument("--ffn", type=int, default=3072)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--home", type=int, default=6)
    ap.add_argument("--shared", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--prof-local-only", action="store_true")
    ap.add_argument("--use-defaults", action="store_true")
    ap.add_argument("--out", required=True, help="Output JSON path; supports {route} placeholder")
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="gloo", timeout=timedelta(seconds=600))
    if rank == 0:
        print(f"[STAGE] init_pg done world={world} t={time.strftime('%H:%M:%S')}", flush=True)

    from deep_ep_experimental.megamoe import SymmBuffer, fp8_fp4_mega_moe, prepare_w8a8_weights

    num_experts = world * args.home
    udma_kw = dict(
        forward_dispatch="udma", forward_combine="udma",
        backward_redispatch="udma", backward_dispatch="udma", backward_combine="udma",
    )
    dist.barrier()
    t0 = time.perf_counter()
    if rank == 0:
        print(f"[STAGE] SymmBuffer start H={args.hidden} F={args.ffn} K={args.topk} home={args.home} sh={args.shared}", flush=True)
    if args.use_defaults:
        # Optimal defaults (synced with 8abc6be5): zero manual flags needed
        buf = SymmBuffer(
            dist.group.WORLD,
            num_experts, args.seq, args.topk, args.hidden, args.ffn,
            mma_type="fp8xfp8",
            need_grad=True,
            num_shared_experts=args.shared,
            flexbal=True,
        )
    else:
        buf = SymmBuffer(
            dist.group.WORLD,
            num_experts, args.seq, args.topk, args.hidden, args.ffn,
            mma_type="fp8xfp8",
            ranks_per_node=min(world, 8),
            need_grad=True,
            num_shared_experts=args.shared,
            shared_precision="mxfp8" if args.shared > 0 else "bf16",
            shared_weight_quant="2d" if args.shared > 0 else "1d",
            symmetric_weight_layers=1,
            gmm1_save_type="bf16",
            shared_gmm1_save_type="bf16",
            save_dispatched_x=False,
            flexbal=True,
            flexbal_proportional=True,
            fuse_shared_and_redispatch=(args.shared > 0),
            **udma_kw,
        )
    torch.npu.synchronize()
    init_s = time.perf_counter() - t0
    init_all = [None] * world
    dist.all_gather_object(init_all, init_s)
    if rank == 0:
        print(f"[STAGE] SymmBuffer done init_max={max(init_all):.1f}s", flush=True)

    x, dy, p, w1, w2, sw1, sw2 = make_inputs(
        args.seq, args.hidden, args.ffn, args.topk, args.home, args.shared, rank, device
    )
    prep_kw = dict(weight_quant="2d", sym_buffer=buf, symmetric_layer=0)
    if args.shared > 0:
        prep_kw["shared_weights"] = (sw1, sw2)
    prepared = prepare_w8a8_weights(w1, w2, **prep_kw)
    torch.npu.synchronize()

    for route_kind in [r.strip() for r in args.routes.split(",") if r.strip()]:
        ids = make_routes(world, args.home, args.seq, args.topk, route_kind, rank, device)

        def run_one(capture_hash=False):
            z = x.detach().clone().requires_grad_(True)
            pr = p.detach().clone().requires_grad_(True)
            dw1 = torch.empty_like(w1, dtype=torch.float32)
            dw2 = torch.empty_like(w2, dtype=torch.float32)
            if args.shared > 0:
                dsw1 = torch.empty_like(sw1, dtype=torch.float32)
                dsw2 = torch.empty_like(sw2, dtype=torch.float32)
                grad_out = (dw1, dw2, dsw1, dsw2)
            else:
                dsw1 = dsw2 = None
                grad_out = (dw1, dw2)
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e2 = torch.npu.Event(enable_timing=True)
            buf.x, buf.topk_idx, buf.topk_weights = z, ids, pr
            y = torch.empty_like(x)
            e0.record()
            call_kw = dict(
                activation_clamp=10.0,
                prepared_weights=prepared,
                weight_grad_dtype=torch.float32,
                weight_grad_out=grad_out,
            )
            if args.shared > 0:
                call_kw["shared_l1_weights"] = sw1
                call_kw["shared_l2_weights"] = sw2
            fp8_fp4_mega_moe(y, w1, w2, buf, **call_kw)
            e1.record()
            dx, dp = torch.autograd.grad(y, (z, pr), dy)
            e2.record()
            torch.npu.synchronize()
            hashes = None
            if capture_hash:
                tmap = dict(y=y, dx=dx, dp=dp, dw1=dw1, dw2=dw2)
                if args.shared > 0:
                    tmap["dsw1"] = dsw1
                    tmap["dsw2"] = dsw2
                hashes = {k: sha256_tensor(v) for k, v in tmap.items()}
            return float(e0.elapsed_time(e1)), float(e1.elapsed_time(e2)), hashes

        _, _, hashes = run_one(capture_hash=True)
        for _ in range(args.warmup):
            run_one(capture_hash=False)

        fwds, bwds, tots = [], [], []
        dist.barrier()
        for _ in range(args.iters):
            f, b, _ = run_one(capture_hash=False)
            fwds.append(f)
            bwds.append(b)
            tots.append(f + b)

        prof_info = {"k_fwd_ms": 0.0, "k_bwd_ms": 0.0, "k_plan_ms": 0.0, "k_counts": (0, 0, 0)}
        if args.prof:
            do_prof = (not args.prof_local_only) or (rank < 8)
            dist.barrier()
            if do_prof:
                prof_dir = tempfile.mkdtemp(prefix=f"prof_r{rank}_")
                try:
                    exp_cfg = torch_npu.profiler._ExperimentalConfig(
                        profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
                        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    )
                    with torch_npu.profiler.profile(
                        activities=[torch_npu.profiler.ProfilerActivity.NPU],
                        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
                        experimental_config=exp_cfg,
                    ) as prof:
                        for _ in range(3):
                            run_one(capture_hash=False)
                            prof.step()
                    prof_info = parse_kernel_csv(prof_dir)
                finally:
                    shutil.rmtree(prof_dir, ignore_errors=True)
            else:
                for _ in range(3):
                    run_one(capture_hash=False)

        all_hashes = [None] * world
        dist.all_gather_object(all_hashes, hashes)
        all_med = [None] * world
        dist.all_gather_object(all_med, (float(np.median(fwds)), float(np.median(bwds)), float(np.median(tots))))
        all_prof = [None] * world
        dist.all_gather_object(all_prof, prof_info)

        if rank == 0:
            eff_k = args.topk + args.shared
            fwd_flops = 6.0 * args.seq * eff_k * args.hidden * args.ffn
            bwd_flops = 12.0 * args.seq * eff_k * args.hidden * args.ffn
            tot_flops = fwd_flops + bwd_flops
            max_fwd = max(v[0] for v in all_med)
            max_bwd = max(v[1] for v in all_med)
            max_tot = max(v[2] for v in all_med)
            kf_max = max(v["k_fwd_ms"] for v in all_prof)
            kb_max = max(v["k_bwd_ms"] for v in all_prof)
            kp_max = max(v["k_plan_ms"] for v in all_prof)
            kt_max = round(kf_max + kb_max, 3)
            out = dict(
                world=world, route=route_kind, seq=args.seq, hidden=args.hidden, ffn=args.ffn,
                topk=args.topk, home=args.home, shared=args.shared,
                init_s=round(max(init_all), 2),
                fwd_ms=round(max_fwd, 3), bwd_ms=round(max_bwd, 3), tot_ms=round(max_tot, 3),
                ev_tflops=round(tot_flops / (max_tot * 1e-3) / 1e12, 2),
                k_fwd_ms=kf_max, k_bwd_ms=kb_max, k_plan_ms=kp_max, k_tot_ms=kt_max,
                kf_tflops=round(fwd_flops / (kf_max * 1e-3) / 1e12, 2) if kf_max > 0 else 0.0,
                kb_tflops=round(bwd_flops / (kb_max * 1e-3) / 1e12, 2) if kb_max > 0 else 0.0,
                k_tflops=round(tot_flops / (kt_max * 1e-3) / 1e12, 2) if kt_max > 0 else 0.0,
                hashes=all_hashes,
            )
            with open(args.out.replace("{route}", route_kind), "w") as f:
                json.dump(out, f, indent=2)
            print(
                f"RESULT ep{world} {route_kind} H={args.hidden} F={args.ffn} K={args.topk} home={args.home} sh={args.shared} "
                f"init={out['init_s']:.1f}s "
                f"ev=({out['fwd_ms']:.3f}/{out['bwd_ms']:.3f}/{out['tot_ms']:.3f}ms {out['ev_tflops']:.1f}T) "
                f"kern=({out['k_fwd_ms']:.3f}ms {out['kf_tflops']:.1f}T/{out['kf_tflops']/8.64:.1f}% | "
                f"{out['k_bwd_ms']:.3f}ms {out['kb_tflops']:.1f}T/{out['kb_tflops']/8.64:.1f}% | "
                f"tot={out['k_tot_ms']:.3f}ms {out['k_tflops']:.1f}T/{out['k_tflops']/8.64:.1f}%)",
                flush=True,
            )

    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

### 3.2 4 节点 EP32 启动模板 `launch_ep32_dense.sh`
在 4 台节点上分别执行（传入 `NODE_RANK=0..3`、`NODE_DATA_IP=<本机数据面IP>`）：

```bash
#!/usr/bin/env bash
set -eo pipefail

NODE_RANK="${1:?node rank 0..3}"
NODE_DATA_IP="${2:?local data-plane IPv4 for HCCL_IF_IP}"
PKG_DIR="${3:?built package root containing deep_ep & deep_ep_experimental}"
OUT_PREFIX="${4:?output json prefix, e.g. ./out/pro_sh1}"

# 1. CANN 运行环境（建议含 tools/profiler/bin）
export ASCEND_HOME_PATH="<CANN_RUNTIME_HOME>"
source "$ASCEND_HOME_PATH/set_env.sh" >/dev/null
export PATH="$ASCEND_HOME_PATH/tools/profiler/bin:$PATH"

# 2. 通信与超时参数（关键！）
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export RES_OPTIONS="attempts:0"
export HCCL_CONNECT_TIMEOUT=1500
export SHMEM_UDMA_CONNECT_TIMEOUT_MS=1500000
unset HCCL_SOCKET_IFNAME DEEPEP_SHMEM_DENSE_QPS

# 数据面（HCOMM / SHMEM UDMA）与控制面（Gloo TCPStore）网卡分离配置
export HCCL_IF_IP="$NODE_DATA_IP"
export DEEPEP_SHMEM_ENDPOINT="tcp://<RANK0_DATA_IP>:33211"
export MASTER_ADDR="<RANK0_CTRL_IP>"
export MASTER_PORT=30211
export GLOO_SOCKET_IFNAME="<CTRL_NET_IFACE>"
export DEEPEP_MEGAMOE_UDMA_QP_MODE=dense

# 3. 加载待测包
export SHMEM_ROOT="$PKG_DIR/deep_ep"
export PYTHONPATH="$PKG_DIR:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PKG_DIR/deep_ep_experimental/megamoe:$PKG_DIR/deep_ep/.libs:$PKG_DIR/deep_ep:${LD_LIBRARY_PATH:-}"

# 4. 启动 EP32（8 进程/节点，单次 timeout 放宽至 600s）
# 示例：DS Pro sh=1（corr + balanced 复用同一次建链）；如需测默认最优路径可追加 --use-defaults 并 unset DEEPEP_MEGAMOE_UDMA_QP_MODE
timeout -k 15s 600s "<PYTHON_BIN>" -m torch.distributed.run \
  --max-restarts=0 --nnodes=4 --node_rank="$NODE_RANK" --nproc-per-node=8 \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  ./bench_w8a8_ep32.py \
  --routes corr,balanced --seq 4096 --hidden 7168 --ffn 3072 --topk 6 --home 6 --shared 1 \
  --warmup 4 --iters 12 --prof --prof-local-only \
  --out "${OUT_PREFIX}_{route}.json"
```

---

## 4. 复现避坑指南（重要）

1. **多网卡环境控制面与数据面配置**：
   - 若集群中数据面网卡拦截了 Gloo 临时端口，需将 `MASTER_ADDR` / `GLOO_SOCKET_IFNAME` 指向跨节点 TCP 畅通的管理/控制网卡（Gloo 建链正常约 1–2 秒）；
   - 同时**必须**为每个节点显式配置本机数据面 IP `HCCL_IF_IP` 与主节点 `DEEPEP_SHMEM_ENDPOINT=tcp://<RANK0_DATA_IP>:<PORT>`，并 `unset HCCL_SOCKET_IFNAME`，否则跨机 UDMA 建链会找不到正确接口而挂起。
2. **EP32 `dense` 建链耗时与超时阈值**：
   - EP32 `dense` 每卡需创建 `31 × 56 = 1,736` 条 HCOMM UDMA 通道，实测建链自然耗时约 **280–310 秒**；
   - 务必设置 `HCCL_CONNECT_TIMEOUT=1500`、`SHMEM_UDMA_CONNECT_TIMEOUT_MS=1500000` 及外层 `timeout >= 600s`，切勿在 2–3 分钟时误判卡死并提前 kill；
   - 同一 shape 的多组路由（如 `corr` 和 `balanced`）请用 `--routes corr,balanced` 复用同一次 `SymmBuffer` 建链。
3. **Python 环境放本地盘**：
   - 避免 32 进程同时从共享存储冷加载 `torch` / `torch_npu`（冷启可多花 2–3 分钟），建议优先使用各节点本地盘 Python 环境。
4. **Profiler 采集仅开 Node 0**：
   - 使用 `--prof --prof-local-only` 可大幅缩短 `profiler.py` 解析落盘时间，同时全部 32 卡保持步数一致。

---

## 5. 参考实测结果（4 节点 EP32 `dense`，864 TFLOPS 峰值口径）

### 5.1 最新优化版 v2（`edda8251`）vs 基线（`4d1663ec`）

下表为 `feature/megamoe-flexbal` 基线（`4d1663ec`）与 v2 优化版（`edda8251`，全部用例使用 `--use-defaults` 零手动参数跑通）在 4 节点 EP32 `dense` 下的实测参考值，**全量 32 卡 SHA256 逐 bit 一致**：

| 用例 (EP32 `dense`) | 32 卡逐 bit 校验 | 纯 Kernel 前向 (`base → v2`) | 纯 Kernel 反向 (`base → v2`) | 纯 Kernel 合计 (`base → v2`) | 纯 Kernel 合计 MFU (`864T`) | 完整 Event 合计 (`base → v2`) |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **`pro_sh1_balanced`** | **EXACT** | `4.797 → 4.763 ms` (+0.7%) | `9.313 → 9.285 ms` (+0.3%) | `14.110 → 14.048 ms` (+0.4%) | `93.2% → 93.6%` | `14.932 → 14.870 ms` (+0.4%) |
| **`pro_sh1_corr`** | **EXACT** | `4.897 → 4.855 ms` (+0.9%) | `12.388 → 11.789 ms` (**+4.8%**) | `17.285 → 16.644 ms` (**+3.7%**) | `76.1% → 79.0%` | `18.121 → 17.488 ms` (**+3.5%**) |
| **`pro_sh0_corr`** | **EXACT** | `4.930 → 4.937 ms` (-0.1%) | `15.642 → 10.927 ms` (**+30.1%**) | `20.572 → 15.864 ms` (**+22.9%**) | `54.8% → 71.1%` | `21.500 → 16.754 ms` (**+22.1%**) |
| **`m6144_sh1_corr`** | **EXACT** | `3.674 → 3.759 ms` (-2.3%) | `8.748 → 8.175 ms` (**+6.6%**) | `12.422 → 11.934 ms` (**+3.9%**) | `77.8% → 81.0%` | `12.958 → 12.645 ms` (**+2.4%**) |
| **`m6144_sh1_balanced`** | **EXACT** | `3.628 → 3.702 ms` (-2.0%) | `7.024 → 7.057 ms` (-0.5%) | `10.652 → 10.759 ms` (-1.0%) | `90.7% → 89.8%` | `11.402 → 11.565 ms` (-1.4%) |
| **`flash_sh1_corr`** | **EXACT** | `2.728 → 2.672 ms` (**+2.1%**) | `6.531 → 6.342 ms` (**+2.9%**) | `9.259 → 9.014 ms` (**+2.6%**) | `76.1% → 78.2%` | `10.082 → 9.878 ms` (**+2.0%**) |
| **`p1_sh1_corr`** | **EXACT** | `4.082 → 4.039 ms` (**+1.1%**) | `10.234 → 9.879 ms` (**+3.5%**) | `14.316 → 13.918 ms` (**+2.8%**) | `76.6% → 78.8%` | `15.124 → 14.736 ms` (**+2.6%**) |
| **`pro_sh1_hot`** *(56-way 加权 vs 32-way)* | **EXACT** | `6.018 → 5.999 ms` (+0.3%) | `19.083 → 16.728 ms` (**+12.3%**) | `25.101 → 22.727 ms` (**+9.5%**) | `52.4% → 57.9%` | `26.395 → 23.987 ms` (**+9.1%**) |

> **说明**：
> - `pro_sh1_corr` 反向纯 Kernel MFU 从基线/v1 的 **`70.8% / 70.4%`**（`611.6T / 608.5T`）提升至 **`74.4%`**（`642.7T`，**+3.6 ~ +4.0 pp**），总计纯 Kernel MFU 达 **`79.0%`**（`682.8T`）；
> - `p2small_sh1_corr`（`3584×1792`，单专家仅 `588` 瓦片）在 `edda8251` 中通过 `kWeightedOwnerMinTiles = 1024` 门控自动关闭 56 路加权切分、保持原生 32 路切分以避免小权重额外开销（v1 参考值：`kFwd 1.905 ms`、`kBwd 4.440 ms`、`kTot 6.345 ms` / `77.7%` MFU，**32 卡 EXACT**）；
> - 以上全部优化门控均支持 **EP32 / EP64 / EP128**（含 `kFlexRouteSplit`、`kFlexPeerCut`、`ForwardReplicaShortNode`、反向 `dP` 双缓冲预取、`SumUdmaMultiRun` 与 56-QP 加权归约）。

### 5.2 历史里程碑：v1（`bb7945f8`）vs 基线（`4d1663ec`）

| 用例 (EP32 `dense`) | 32 卡逐 bit 校验 | 纯 Kernel 前向 (`base → v1`) | 纯 Kernel 反向 (`base → v1`) | 纯 Kernel 合计 (`base → v1`) | 纯 Kernel 合计 MFU (`864T`) | 完整 Event 合计 (`base → v1`) |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **`pro_sh1_balanced`** | **EXACT** | `4.797 → 4.772 ms` (+0.5%) | `9.313 → 9.296 ms` (+0.2%) | `14.110 → 14.068 ms` (+0.3%) | `93.2% → 93.5%` | `14.932 → 15.052 ms` |
| **`pro_sh1_corr`** | **EXACT** | `4.897 → 4.861 ms` (+0.7%) | `12.388 → 12.450 ms` (-0.5%) | `17.285 → 17.311 ms` (-0.2%) | `76.1% → 76.0%` | `18.121 → 18.005 ms` |
| **`pro_sh0_corr`** | **EXACT** | `4.930 → 4.941 ms` (-0.2%) | `15.642 → 11.066 ms` (**+29.3%**) | `20.572 → 16.007 ms` (**+22.2%**) | `54.8% → 70.4%` | `21.500 → 16.979 ms` |
| **`flash_sh1_corr`** | **EXACT** | `2.728 → 2.651 ms` (**+2.8%**) | `6.531 → 6.434 ms` (**+1.5%**) | `9.259 → 9.085 ms` (**+1.9%**) | `76.1% → 77.6%` | `10.082 → 9.997 ms` |
| **`p1_sh1_corr`** | **EXACT** | `4.082 → 4.021 ms` (**+1.5%**) | `10.234 → 10.187 ms` (+0.5%) | `14.316 → 14.208 ms` (+0.8%) | `76.6% → 77.1%` | `15.124 → 15.006 ms` |
| **`p2small_sh1_corr`** | **EXACT** | `1.905 → 1.905 ms` (+0.0%) | `4.397 → 4.440 ms` (-1.0%) | `6.302 → 6.345 ms` (-0.7%) | `78.3% → 77.7%` | `6.967 → 6.983 ms` |

### 逐 bit 对比命令
将基线与优化版输出的 JSON 分别放入 `res-base/` 与 `res-opt/` 后，运行以下单行脚本核对 32 卡全张量 SHA256 与加速比：

```bash
python3 - <<'PY'
import json, os
labels = [
    "pro_sh1_balanced", "pro_sh1_corr", "pro_sh1_hot", "pro_sh0_corr",
    "m6144_sh1_corr", "m6144_sh1_balanced", "flash_sh1_corr", "p1_sh1_corr", "p2small_sh1_corr",
]
for lab in labels:
    pa, pb = f"res-base/{lab}.json", f"res-opt/{lab}.json"
    if not (os.path.exists(pa) and os.path.exists(pb)):
        continue
    a, b = json.load(open(pa)), json.load(open(pb))
    exact = (a["hashes"] == b["hashes"])
    pct = lambda x, y: (x - y) / x * 100.0 if x > 0 else 0.0
    print(f"{lab:18s} | {'EXACT' if exact else 'DIFF':5s} | "
          f"kFwd {a['k_fwd_ms']:.3f}->{b['k_fwd_ms']:.3f} ({pct(a['k_fwd_ms'], b['k_fwd_ms']):+.1f}%) | "
          f"kBwd {a['k_bwd_ms']:.3f}->{b['k_bwd_ms']:.3f} ({pct(a['k_bwd_ms'], b['k_bwd_ms']):+.1f}%) | "
          f"kTot {a['k_tot_ms']:.3f}->{b['k_tot_ms']:.3f} ({pct(a['k_tot_ms'], b['k_tot_ms']):+.1f}%) | "
          f"MFU {a['k_tflops']/8.64:.1f}%->{b['k_tflops']/8.64:.1f}%")
PY
```
