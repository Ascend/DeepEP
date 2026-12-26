# LatentMegaMoE EP8 混合精度标杆

本实验只替换激活量化。沿用 `latent_golden.generate` 的输入、权重、路由、CPU 矩阵乘法、SwiGLU、TopK 加权顺序、RMSNorm 和共享专家相加，保留原始 CPU Golden 缓存。路由为 576 专家、TopK 16、A4W4 或 A8W4，隐层 4352 → 2048 → 4352，路由中间维 2048，两个 A8W8 共享专家各 2048。每 rank 处理 700 和 8192 个 token。

## 计算与审计

在独立进程的单次同步计算中临时替换 `mx.round_activation`，结束或抛出异常时恢复。不要在同一进程中并发执行另一套 Golden。每个 rank 单独重建本地源 token 涉及的所有专家，标杆本身无需跨卡通信。被测输出来自 EP8 融合算子。

| 位置 | A4W4 路由 | A8W4 路由 |
|---|---|---|
| 降维输入、升维输入、共享输入、共享 SwiGLU 输出 | MXFP8 | MXFP8 |
| 降维后路由输入、路由 SwiGLU 输出 | MXFP4 | MXFP8 |

将 CPU 上已舍入的 BF16 位模式原样传到 NPU，调用 `npu_dynamic_mx_quant`，每 32 个值共用一个 E8M0 scale。CPU 从设备返回的编码和 scale 解码后继续计算。对同一输入独立计算 CPU 编码和 scale，仅用于统计差异。FP4 每字节的两个半字节分开计数。若结果一致，只能说明这些输入下量化映射一致，无法据此推断融合内核送入量化的值也完全相同。

## 运行

在已配置 DeepEP 实验扩展的空闲 8 卡机器上进入本目录。沿用 [小算子测试](small_ops.md) 中生成的 `$out/golden` 和 `$out/fused`，分别由 `latent_golden.py` 和 `verify_ep.py --capture-dir` 生成。可在小算子流程中完成四组采集后执行下面的命令。使用新的混合标杆目录，避免复用未完成的输出。

```bash
set -eu
export LATENT_GOLDEN_MX_DOT="$out/mx_dot.so"
test -s "$LATENT_GOLDEN_MX_DOT"
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=24 OMP_NUM_THREADS=24
torchrun --standalone --nproc-per-node=8 hybrid_golden.py "$out/hybrid"
python score_hybrid.py "$out/hybrid" "$out/fused" "$out/golden" "$out/hybrid-results"
```

线程数按主机 CPU 资源调整。单独排查可用 `python hybrid_golden.py "$out/hybrid" --rank 0 --mode w4a8 --batch 700`。评分需要全部 32 个文件对。CPU 单测可用 `python -m unittest test_hybrid_golden`，需确保 DeepEP 和实验包位于 Python 搜索路径。

评分依次核对配置、CPU 缓存校验和、全量 token 索引、路由计数、累加计数和融合标志。调用原 `golden.compare`，每 rank 混合误差大于 0.01 的元素不超过 5%，峰值不超过 0.1。输出 `summary.csv`、`ranks.csv` 和 `quantization.csv`。正常完成评分后，退出码 0 表示融合输出对混合标杆全部通过，1 表示存在失败。CPU 对照的结果单独记录。
