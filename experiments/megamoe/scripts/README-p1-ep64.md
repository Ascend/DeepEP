# P1 W8A8 EP64 跑分与打点

用 8 台 Ascend 950、每台 8 张卡。脚本固定 P1（1T）均衡输入，每卡 `M4096/H7168/F2560/TopK8`，8 个路由专家加 1 个共享专家，前反向融合共享专家，权重用 2D MXFP8，反向由算子重传 X。此脚本默认使用 mask 31，五段远端通信均用 UDMA。W8A8 训练在支持的双 CLOS 端口组上按端口数分配 QP。可用 `P1_UDMA_MASK` 覆盖，例如传 `12` 可复现前向全 MTE 的基线。

本脚本保留上述 F2560 历史形状。默认使用完整 FP32 路由权重和 FP32 dW，复现 BF16 路由请在各节点统一设置 `P1_TOPK_WEIGHT_DTYPE=bf16`。路由和共享 GMM1 均保存 BF16，默认启用 `DEEPEP_MEGAMOE_W8A8_UDMA_TUNING=1` 和 `DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE=1`。同一 EP 组的所有节点使用相同设置。

## 1. 在节点 0 放好已编译的 wheel

八台都进入对应的 Torch/torch_npu 环境并加载 CANN。源码使用`feature/megamoe-flexbal` 的同一个提交。下面假设源码目录和结果目录在八台可访问的 Share 上。

该入口验证 **Native W8A8**，使用 `_native_C`。运行 `run_p1_ep64.sh build` 默认构建 `w8a8_train`，也可用 `train` 或 `full`。仅含优化版的 `flexbal_train` 和 `flexbal_dev` 缺少独立 Native 模块，脚本会在启动前拒绝。此脚本用 `--skip precision` 采性能和打点并检查启动方式与 Timer 一致性，完整参考精度需要另跑。

需要两份 wheel。性能版编译时 `DEEPEP_MEGAMOE_TIMER=OFF`，打点版用 `DEEPEP_MEGAMOE_TIMER=ON`。两份都开启 `DEEPEP_BUILD_MEGAMOE` 和 `DEEPEP_MEGAMOE_UDMA`，`DEEPEP_MEGAMOE_TIMER_DETAIL=OFF`。两个 wheel 可以同名，脚本按目录区分。已编好这两份就直接执行下方命令。

脚本启动时会取消设置 `DEEPEP_MEGAMOE_LAUNCH_BARRIER`，避免额外的同步影响独立 Event 采样。主核采样和打点使用 `--kernel-benchmark device`，自动开启同流设备同步并在结束后恢复环境，无需专用构建。

先在节点 0 改这五个值，然后整段复制执行。两个 wheel 路径可从各自构建日志的 `[BUILD] Installed:` 查到。

```bash
export DEEPEP_REPO="/mnt/share/你的目录/DeepEP"
export P1_SHARED_DIR="/mnt/share/你的目录/p1-ep64"
export MASTER_ADDR="节点0的通信IPv4"
PERF_WHEEL="/绝对路径/性能版/ascend_deepep-版本.whl"
TIMER_WHEEL="/绝对路径/打点版/ascend_deepep-版本.whl"

export MASTER_PORT=29571 P1_RUN_ID=p1-w8a8-ep64-01
(
  set -euo pipefail
  test -f "$DEEPEP_REPO/experiments/megamoe/scripts/run_p1_ep64.sh"
  test -f "$PERF_WHEEL"
  test -f "$TIMER_WHEEL"
  commit=$(git -C "$DEEPEP_REPO" rev-parse HEAD)
  wheels="$P1_SHARED_DIR/wheels/$commit"
  mkdir -p "$wheels/perf" "$wheels/timer"
  if [[ -f "$wheels/SHA256SUMS" ]]; then
    # 已有发布记录时，确认与本次指定的两个文件一致。
    cmp -s -- "$PERF_WHEEL" "$wheels/perf/$(<"$wheels/perf/wheel.txt")"
    cmp -s -- "$TIMER_WHEEL" "$wheels/timer/$(<"$wheels/timer/wheel.txt")"
  else
    cp -- "$PERF_WHEEL" "$wheels/perf/"
    cp -- "$TIMER_WHEEL" "$wheels/timer/"
    printf '%s\n' "${PERF_WHEEL##*/}" > "$wheels/perf/wheel.txt"
    printf '%s\n' "${TIMER_WHEEL##*/}" > "$wheels/timer/wheel.txt"
    (
      cd "$wheels"
      sha256sum -- "perf/$(<perf/wheel.txt)" "timer/$(<timer/wheel.txt)" > SHA256SUMS.tmp
      mv -- SHA256SUMS.tmp SHA256SUMS
    )
  fi
  (cd "$wheels" && sha256sum -c SHA256SUMS)
  printf 'export DEEPEP_REPO=%q\nexport P1_SHARED_DIR=%q\nexport MASTER_ADDR=%q\nexport MASTER_PORT=%q\nexport P1_RUN_ID=%q\n' \
    "$DEEPEP_REPO" "$P1_SHARED_DIR" "$MASTER_ADDR" "$MASTER_PORT" "$P1_RUN_ID" \
    > "$P1_SHARED_DIR/ep64.env"
)
```

如果构建时已经执行过 `run_p1_ep64.sh build`，上面两个 wheel 路径直接填 Share 的 `wheels/<commit>/perf/` 和 `wheels/<commit>/timer/` 下的文件。

<details>
<summary>只编好一份时，补齐缺的版本</summary>

在跑分专用 Python 环境中执行。缺打点版就用 `ON`，缺性能版就把第一行改为 `TIMER=OFF`。构建结束后，把日志中的新 wheel 路径填回上面的命令。

```bash
TIMER=ON
DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON \
  DEEPEP_MEGAMOE_BUILD_MODE=w8a8_train \
  DEEPEP_MEGAMOE_TIMER="$TIMER" \
  DEEPEP_MEGAMOE_TIMER_DETAIL=OFF \
  bash "$DEEPEP_REPO/experiments/megamoe/scripts/build.sh"
```

</details>

## 2. 八台各启动一次

在每台机器的 Bash 终端执行下面三行。第一行用第 1 步实际的 Share 路径。第二行只在每台改两个值，节点编号依次为 `0` 到 `7`，IP 填本机与其他节点互通的通信 IPv4。节点 0 的 IP 要与 `MASTER_ADDR` 相同。八台使用同一个 `ep64.env`，并在同一时段启动。

```bash
source /mnt/share/你的目录/p1-ep64/ep64.env
NODE_RANK=0 LOCAL_IPV4=本机通信IPv4
bash "$DEEPEP_REPO/experiments/megamoe/scripts/run_p1_ep64.sh" run "$NODE_RANK" "$LOCAL_IPV4"
```

默认占用主节点 TCP 29571–29576。遇到端口冲突，在第 1 步改 `MASTER_PORT`，并换一个新的 `P1_RUN_ID`。两份 wheel 校验一致时会直接复用。

## 3. 看结果

节点 0 显示 `EP64 report and traces` 后，用下面的命令查看性能摘要。

```bash
cat "$P1_SHARED_DIR/runs/$P1_RUN_ID/summary.json"
```

- `summary.json` 记录实际使用的通信 mask，以及前反向和配对的 kernel、完整 Event P50 与 MFU。计时关 Timer，每轮取 64 卡最慢值。
- `perfetto/all_rank_forward_trace.json` 和 `perfetto/all_rank_backward_trace.json` 是默认 rank 0–7 的 Perfetto 图。最慢 rank 的图在 `perfetto-slowest/`，64 卡原始打点在 `capture/timer/`。合并图各 rank 用自己的相对时间起点。
- `node-0/` 到 `node-7/` 下的 `kernel.log`、`event.log`、`capture.log` 是各节点启动日志。打点只采一对前反向，用于看流水和核对输出，正式 P50 取自性能版。
