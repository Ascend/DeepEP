# LatentMegaMoE 量化推理接口设计

[Python API 设计稿](docs/python_api.md) · [调用方式](docs/python_api.md#call) · [必选参数](docs/python_api.md#required) · [可选参数](docs/python_api.md#optional) · [双卡示例](docs/python_api.md#examples)

`fp8_fp4_latent_mega_moe` 从 Buffer 读取 TopK 路由。路由分支先降维，再执行专家计算和归并，按需执行 RMSNorm 后升维。共享专家直接使用原始输入，输出在升维后相加。函数将结果写入 `y` 并返回 `None`。

## 精度选择

同一入口通过 `sym_buffer.mma_type` 选择路由精度。下表描述接口设计，升降维和共享专家均采用 BF16。

| 场景 | `mma_type` | GMM1 | GMM2 |
|---|---|---|---|
| A8W4 | `"fp8xfp4"` | A8W4 | A8W4 |
| A4W4 | `"fp4xfp4"` | A4W4 | A4W4 |
| A8W8 | `"fp8xfp8"` | A8W8 | A8W8 |

本次提交仅包含设计文档。A4W4 的两层均使用 FP4 激活和 FP4 权重，配置名 `"fp4xfp4"` 预留给后续实现。

## 最小调用

以下示例假设已准备好路由和两层量化权重，且未配置共享专家。所有必选参数按关键字传入。

```python
from deep_ep_experimental.latent_megamoe import fp8_fp4_latent_mega_moe

fp8_fp4_latent_mega_moe(
    y=y,
    x=x,
    l1_weights=l1_weights,
    l2_weights=l2_weights,
    routed_expert_down_proj=down_proj,
    routed_expert_up_proj=up_proj,
    sym_buffer=sym_buffer,
)
```

配置了共享专家时需成对提供两层共享权重。传入 `routed_expert_norm` 可启用 RMSNorm。完整参数类型、形状及默认值见[参数说明](docs/python_api.md#arguments)。
