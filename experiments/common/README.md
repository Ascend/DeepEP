# MegaMoE 公共实现

- `csrc` 存放原始设备内核、SHMEM 会话、MTE 和 URMA 执行计划、BF16 前反向和公共 pybind 注册函数。
- `CMakeLists.txt` 为两个算子分别编译 Host 对象库和设备入口。普通 MegaMoE 保留原有启动参数和 Unpermute 同步顺序。Latent 专用的启动声明、投影参数、RMSNorm 和分块调度位于 `../latent_megamoe/csrc`，仅 Latent 目标启用。两个扩展分别链接自己的设备动态库，pybind 使用模块局部类型，支持在同一进程加载。
- `python/deep_ep_experimental/common` 提供输入检查、权重布局和激活处理。两个算子将此处的 `moe` 加入各自包的模块搜索路径，并绑定各自的 `_C`。MegaMoE 的调用由 `megamoe.api` 管理，Latent 使用 `_engine.py`。两个包复用 `common.weight_layout` 中的路由权重布局和句柄，保留布局及版本检查。
- `scripts/prepare_jit_headers.py` 负责生成 URMA JIT 的头文件视图。两套算子共用 SDK 快照。
- `experiments/megamoe` 和 `experiments/latent_megamoe` 保留各自的 API 和原生注册入口。Latent 每次都执行 A8W8 降维和升维，路由专家支持 A4W4、A8W4，可在升维前执行 RMSNorm。共享专家使用原始全宽输入，支持 A8W8 和 A8W4。

接口、构建矩阵与验证命令见 [LatentMegaMoE](../latent_megamoe/README.md)。
