# MegaMoE 整网 Benchmark

用于在 Ascend 950（EP2–EP128，支持单机与跨机多节点）上压测 **MegaMoE W4A8 / W4A4 整网多层前向负载** 的可配置基准测试工具，支持异构混精度编排、自定义算子插件、显式闲置控制和 `torch_npu.profiler` kernel 时延统计。

## 目录结构

```text
benchmarks/megamoe_network/
├── bench.py                            # CLI 入口、分布式初始化/汇总与异常退出
├── config.py                           # JSON Schema 校验与层计划展开
├── schedule.py                         # 预热、闲置控制、Profiler 采集与解析
├── ops/
│   ├── __init__.py
│   ├── base.py                         # Operator 基类与动态加载
│   ├── megamoe.py                      # W4A8 / W4A4 / MixedLL 封装与权重/路由轮换
│   └── custom.py                       # 自定义算子示例
├── configs/
│   └── ep8_60l_noidle_w4a8.json        # 8 卡 60 层 W4A8 零闲置示例配置
└── README.md
```

## 快速开始

需在 Ascend 950 节点上安装匹配的 CANN、PyTorch、`torch_npu`、NumPy 以及启用 MegaMoE 的 DeepEP wheel（构建见 [experiments/megamoe/scripts/build.sh](../../experiments/megamoe/scripts/build.sh)），并按构建输出设置 SHMEM 的 `LD_LIBRARY_PATH`。

### 单机 8 卡示例

```bash
cd benchmarks/megamoe_network
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:38659

torchrun --standalone --nproc-per-node=8 bench.py \
  --config configs/ep8_60l_noidle_w4a8.json \
  --profile-ranks 0 \
  --out runs/ep8_60l_w4a8
```

### 跨机多节点示例（以 4 机 EP32 为例）

当 `WORLD_SIZE > LOCAL_WORLD_SIZE` 时，脚本自动初始化 HCCL 进程组并传入 `ranks_per_node=LOCAL_WORLD_SIZE`。在每台节点上执行相同命令，仅修改 `NODE_RANK`（`0` / `1` / `2` / `3`）：

```bash
cd benchmarks/megamoe_network
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPEP_SHMEM_ENDPOINT=tcp://<MASTER_IP>:38659

torchrun --nnodes=4 --nproc-per-node=8 --node-rank=$NODE_RANK \
  --master-addr=<MASTER_IP> --master-port=38661 \
  bench.py --config <your_ep32_config.json> --profile-ranks 0 --out runs/ep32_run1
```

跨机需保证各节点代码/配置/环境一致，`DEEPEP_SHMEM_ENDPOINT` 与 `--master-port` 端口不同，`num_experts % WORLD_SIZE == 0`（每卡 1–128 个专家），大规模集群建议用 `--profile-ranks 0`（或每机首卡如 `0,8,16,24`）控制导出耗时。

### CLI 参数

支持通过命令行直接覆盖 JSON 中的 MegaMoE 模型、token 数、轮次和闲置参数（无需反复新建配置文件）：

| 参数 | 说明 |
| --- | --- |
| `--config <path>` | 必填，JSON 配置文件路径 |
| `--out <dir>` | 必填，输出目录（每次须使用新目录，防覆盖） |
| `--profile-ranks <spec>` | 可选，覆盖 `profile.ranks`（`all` 或逗号分隔卡号，如 `0,7`） |
| `--bs <int\|list>` | 覆盖每卡 token 数，如 `256` 或变长 `128,256,192,320,128,256,192,320` |
| `--hidden` / `--intermediate-hidden` | 覆盖 `model.hidden` / `model.intermediate_hidden` |
| `--num-experts` / `--num-topk` / `--num-shared-experts` | 覆盖专家数、TopK 与共享专家数 |
| `--op w4a8\|w4a4` | 覆盖内置 MegaMoE 算子精度 |
| `--layers` / `--rounds` / `--warmup` | 覆盖层数（仅同构 `steps` 模式）、正式轮数与预热轮数 |
| `--routing` / `--weight-sets` / `--routing-sets` | 覆盖路由分布与权重/路由轮换套数（支持 `per_layer`） |
| `--activation-clamp` / `--[no-]route-weight-before-quant` | 覆盖 SwiGLU 限幅与是否量化前乘权 |
| `--idle-us` / `--round-idle-us` | 覆盖内置 MegaMoE 步后闲置 / 整轮闲置（支持逗号分隔数组） |

示例（基于默认配置直接覆盖为 W4A4、`BS=256`、`H=4096` 并加轮末闲置）：

```bash
torchrun --standalone --nproc-per-node=8 bench.py \
  --config configs/ep8_60l_noidle_w4a8.json \
  --op w4a4 --bs 256 --hidden 4096 --intermediate-hidden 1536 \
  --num-experts 64 --num-topk 8 --num-shared-experts 1 \
  --layers 4 --rounds 10 --round-idle-us 200 \
  --profile-ranks 0 --out runs/ep8_w4a4_bs256
```

## 配置说明

配置描述单轮前向结构，由 `warmup` 与 `rounds` 控制循环轮数。支持两种互斥模式：

- **同构模式**：`steps` + `layers`（见 [configs/ep8_60l_noidle_w4a8.json](configs/ep8_60l_noidle_w4a8.json)）。
- **异构模式**：`blocks` 定义层块模板，`network` 按 `[{"block": name, "repeat": N}, ...]` 顺序拼接。

| 范围 | 字段 | 默认值 | 说明 |
| --- | --- | --- | --- |
| 顶层 | `model` | 必填 | `{hidden, intermediate_hidden, num_experts, num_topk, num_shared_experts}`；纯插件可传 `{}` |
| 顶层 | `bs` | 必填 | 每卡 token 数（`1..65536`），传列表支持变长 BS |
| 顶层 | `steps` / `layers` | 二选一 | 同构层步骤与层数 |
| 顶层 | `blocks` / `network` | 二选一 | 异构层模板与重复序列 |
| 顶层 | `warmup` / `rounds` | `3` / 必填 | 预热轮数与正式采集轮数 |
| 顶层 | `routing` | `"balanced"` | `"balanced"` / `"random"` / `"skewed"` |
| 顶层 | `weight_sets` / `routing_sets` | `1` / `1` | 独立权重/路由套数，整数或 `"per_layer"`（避免 L2 Cache 虚高；`routing_sets` 仅在 `random` 路由下生效，`balanced`/`skewed` 自动折算为 `1`） |
| 顶层 | `activation_clamp` / `route_weight_before_quant` | `10.0` / `cap<=1024` | SwiGLU 限幅与是否量化前乘权 |
| 顶层 | `hccl` | 跨机默认 `true` | 是否初始化 HCCL 进程组 |
| 顶层 | `round_idle_us` / `round_sync` | `0` / `"none"` | 轮末强制闲置（μs，可传数组）与对齐方式（`"none"` / `"hccl_barrier"` / `"store_barrier"`） |
| 顶层 | `profile` | `{"ranks": "all"}` | Profiler 采集卡范围及 `aic_metrics`（默认 `"PipeUtilization"`） |
| Step | `name` / `op` | 必填 | 块内唯一名；`"w4a8"` / `"w4a4"` / `"idle"` / `"module:symbol"` |
| Step | `params` | `{}` | 传给自定义算子 `setup` 或函数工厂的参数字典 |
| Step | `repeat` | `1` | 该步骤每层重复调用次数 |
| Step | `idle_us` / `idle_sync` | `0` / `"none"` | 步后强制闲置（μs，可传数组）与对齐方式 |

**校验规则**：启用 `w4a4` 时要求 `H` 256 对齐、`I` 128 对齐、`S` 为 `0..1`；仅启用 `w4a8` 时放宽为 `H` 64 对齐、`I` 128 对齐、`S` 为 `0..8`。

## 接入自定义算子

新建 `.py` 模块（放在当前目录或 `PYTHONPATH`），在 JSON 中用 `"op": "my_ops:MyOp"` + `"params": {...}` 引用即可：

```python
from ops.base import Operator


class MyCustomOp(Operator):
    def setup(self, ctx, params):
        self.factor = float(params.get("factor", 1.0))
        self.buf = ctx.torch.empty_like(ctx.x)

    def run(self, ctx):
        src = ctx.last if ctx.last is not None else ctx.x
        ctx.torch.mul(src, self.factor, out=self.buf)
        ctx.last = self.buf

    def verify(self, ctx):
        if not ctx.torch.isfinite(self.buf).all().item():
            raise RuntimeError(f"Non-finite output in {ctx.step_id} on rank {ctx.rank}")
        return {"finite": True}

    def teardown(self, ctx):
        self.buf = None
```

同时兼容函数工厂写法 `def build(ctx, params): ... return run`。内置示例见 `ops/custom.py`（`projection`、`residual_to_moe`、`ScaledResidualOp`、`HcclAllReduceOp`）。

**接入约束**：① 各卡通信顺序和次数须一致；② 使用其他 NPU 流时返回前须 `current_stream.wait_stream(custom_stream)`；③ 不得替换 `ctx.views` 中已注册的对称张量。

## 闲置控制与结果输出

- `idle_us` 在每步同步完成后通过 Host 混合等待（`sleep` + 尾段自旋）空等指定微秒；`round_idle_us` 只在整轮结束后空等，不破坏单轮内部异步流水。
- 当 `idle_us`、`round_idle_us` 均为 `0` 且无 barrier 时，正式轮次内不插入 `npu.synchronize()`，全速背靠背执行。
- 预热阶段全程关闭闲置等待。

输出目录包含：
- `rank_<r>.started`：防覆盖标记。
- `profiler/rank_<r>/`：原始 Trace 与 `kernel_details*.csv`。
- `summary.json`（rank 0 输出）：含 `paths`（后端与 `ll` 选路）、`verify`、`measure_wall_us`、`profiler_per_rank`、`megamoe_summary.{max_rank_all,min_rank_all,by_round,drift}`（前/后 20% 轮次时延漂移百分比）。

> 排查长跑降频时，可在压测同时轮询 `npu-smi info -t common -i <id>` 观测 `Aicore curFreq(MHZ)`、`NPU Real-time Power(W)` 与 `Temperature(C)`，并与 `megamoe_summary.by_round` 对照。
