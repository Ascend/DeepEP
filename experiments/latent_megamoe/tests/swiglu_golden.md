# LatentMegaMoE CPU Golden + NPU SwiGLU

该标杆只把激活放到设备上。CPU 重新生成输入和权重，执行降维、激活量化、路由与共享专家的 GMM1/GMM2、按 TopK 槽加权合并、RMSNorm、升维与最终相加。唯一的 NPU 数值算子是 `torch_npu.npu_swiglu`，输入为 BF16 的 [gate | up]，返回 BF16。保留 DeepEP 的 TopK 16 后加权语义。

适用范围为 EP8，576 路由专家，2 个 A8W8 共享专家，4352 → 2048 → 4352，路由与各共享专家中间维均为 2048，BS 每 rank 700 和 8192，路由 w4a8（A8W4）和 w4a4（A4W4）。只支持这四组无掩码、无截断用例。每个源 rank 在主机按专家稳定排序并重建本地 token 的全部计算，无需在参考计算中重新分发权重。

## 执行

使用 [小算子精度流程](small_ops.md) 生成的原始 `$out/golden` 与 `$out/fused`。两者必须来自相同版本和固定用例，分别包含原版 CPU 缓存和全量真实融合输出。激活中间数据单独存放，运行全部用例建议预留 40 GiB 以上空间。进入本目录，使用已安装 DeepEP 实验包、torch_npu 和 Ascend 环境的主机。设备阶段选择独占的空闲 8 卡机器。以下示例按每个 CPU 阶段 8 个进程运行，线程数可根据机器资源调整。

```bash
set -eu
root=$(mktemp -d)
echo "$root"
g++ -std=c++17 -O3 -ffp-contract=off -mcpu=native -fopenmp -fPIC -shared mx_dot.cpp -o "$root/mx.so"
export LATENT_GOLDEN_MX_DOT="$root/mx.so" OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=3
for phase in prepare activate finish; do
    pids=()
    for rank in {0..7}; do
        python swiglu_golden.py "$phase" "$root/cases" --rank "$rank" &
        pids+=($!)
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    test "$rc" = 0
done
python score_swiglu.py "$root/cases" "$out/fused" "$out/golden" "$root/results"
```

可以对各阶段都指定相同的 `--mode w4a8 --batch 700` 单独检查某组。评分脚本要求全部 32 份输出。prepare 和 finish 可分用例并行。activate 按 rank 对应本地设备，每次处理至多 4096 行，端到端使用 BF16 位模式传输。脚本核对阶段间摘要、输入配置、路由、完整 token 索引、融合标志、累计接收计数与原始 CPU 缓存。CPU 对照复用解码输入完全相同的 GMM2 行，其他行按 CPU 激活重新计算。必须先逐位复现原 CPU Golden，才接受对照结果。

## 结果

| variant | 路由激活 | 共享激活 |
|---|---|---|
| cpu | CPU | CPU |
| route_only | NPU | CPU |
| shared_only | CPU | NPU |
| hybrid | NPU | NPU |

`summary.csv` 为分组统计，`ranks.csv` 为原 `golden.compare` 的逐 rank 评分，`activations.csv` 统计各分支的 BF16 激活和量化后解码值差异。解码值计数不等同于编码计数。每 rank 混合误差大于 0.01 的元素最多占 5%，最大混合误差不超过 0.1。评分正常完成后，进程退出码由 hybrid 组决定。equal 只统计所有元素逐位相同的 rank。

使用 `python -m unittest test_swiglu_golden` 运行 CPU 单测。该混合标杆与融合算子共用设备激活语义，用于隔离激活误差，保留独立 CPU Golden 作为数学参考。
