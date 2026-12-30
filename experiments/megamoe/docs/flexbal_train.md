# MXFP8 FlexBal 单层训练接口

200B 日常迭代和整网使用 [flexbal_train + SymmBuffer](flexbal-train-ep32-fp32.md)，支持分阶段刷新槽 0。本文介绍单层预注册对照。

固定规格单层调试可使用 `DEEPEP_MEGAMOE_BUILD_MODE=flexbal_dev bash experiments/megamoe/scripts/build.sh`。
调用方传入完整 FP32 路由概率，路由和共享 GMM1 保存 BF16，原生 dW 写回 FP32。
需要反向权重回调或 GMM1 重算时，用 `flexbal_train` 或 `w8a8_train` 构建，
沿用 [SymmBuffer 整网接口](w8a8-training-framework-integration.md)。
不指定构建模式时脚本默认 `full`。构建脚本默认开启 UDMA，直接打包时需设置
`DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON`。

## P2 Small 训练示例

```python
import torch
from deep_ep_experimental.megamoe import FlexBalTrain

assert topk_weights.dtype == torch.float32
grads = tuple(torch.empty_like(w, dtype=torch.float32) for w in (w1, w2, sw1, sw2))
layer = FlexBalTrain(group, max_recv_tokens=78080)
try:
    layer.prepare(x, w1, w2, sw1, sw2)
    y = layer(x, topk_idx, topk_weights, activation_clamp=10.0, weight_grad_out=grads)
    y.backward(dy)
finally:
    layer.close()
```

- `group` 是已初始化的 ProcessGroup 或 StoreGroup。各 rank 按同一顺序准备、前向、反向和释放。
  `78080` 是单层预注册对照的接收容量。整网式 200B EP32 回放传 `max_recv_tokens=None`，自动容量为 37888。其他路由需按实际每卡执行行数上界设置容量。
- `x` 为 BF16 `[4096,H]`。全局 256 个路由专家，令 `L=256/EP`。路由专家矩阵为 BF16
  `[L,2F,H]`、`[L,H,F]`，共享权重为 BF16 `[1,2F,H]`、`[1,H,F]`，均为连续张量。
  允许的 `(H,F)` 为 `(3584,1792)` 和 `(7168,2560)`。路由 ID 是 INT32 `[4096,8]`，
  路由概率是同形 FP32，也可显式传 BF16。`FlexBalTrain` 沿用传入的精度。至少一个训练输入需要梯度。
- `prepare` 根据激活和权重形状分配对称窗口，注册 2D MXFP8 权重并保留两个方向的快照。
  同一权重版本下多次前向可以共用一个快照。旧版本全部反向完成后再更新参数，各 rank 一起重新调用
  `prepare`。接口检查 PyTorch 版本号，绕过版本号的写入也必须手动刷新。更换模型维度前先 `close()`。
- 通用接口省略 `activation_clamp` 或传 0 时关闭截断。上例对路由和共享专家统一使用阈值 10，
  Gate 只截上界，Up 截到 [-10,10]。反向将原值严格越界的分量梯度置零。
  构造时可传 `gmm1_save_type="mxfp8"` 压缩路由 Gate/Up。共享 Gate/Up 保持 BF16。
- 前向返回可微输出，也可传入 `out=`。上例反向依次覆盖写入 `grads` 中的 `dw1,dw2,dsw1,dsw2`，
  保留原始 FP32 dW，autograd 不再返回这些权重梯度。若省略 `weight_grad_out`，叶子的 `.grad` 跟随权重精度。
  要让算子直接写回 BF16，可传 `weight_grad_dtype=torch.bfloat16` 或提供四个 BF16 输出缓冲区。
- `flexbal_dev` 固定使用设备端比例规划、融合共享专家、2D MXFP8 权重和反向 X 重传。
  也可直接使用 `SymmBuffer`、`prepare_w8a8_weights(..., weight_quant="2d", shared_weights=(sw1,sw2))`
  和 `fp8_fp4_mega_moe`。
- EP32 200B 的共享专家在反向主核启动前准备 `dY` 特征轴、`X.T` 和 `dY.T` 的 MXFP8
  数据与尺度。三次量化都计入完整反向 Event。路由专家保持自己的 `dY` 量化路径。
- CPU 接口和传输策略检查覆盖 EP2、4、8、16、32、64、128。设备正确性及性能需逐配置验收。
  EP2 和 EP4 保持主专家与副本槽等量，使用 128 位归并掩码。主专家每 32 个一批复用归并队列，
  关闭跨队列协助。EP2 的单卡物理接收上限是 65536 行，前后向采用同一上限。
