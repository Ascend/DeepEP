<!--
Copyright (c) 2026, Lu Lu
-->

# DeepEP编码规范

本指南以 `experiments/` 为核心，供DeepEP贡献者编写和检查实验库代码时使用，覆盖 `experiments/megamoe/` 与 `experiments/ep_gmm_fused/` 的Python封装、C/C++/AscendC实现、构建、测试和文档。

`experiments/` 与仓内其他模块共存：Python接口与`ascend_deepep/`同在`ascend-deepep` wheel中，C++实现与`csrc/`同仓，构建挂接根`CMakeLists.txt`，设备kernel与`csrc/kernels/`并列。本指南的立场是：

- **内外共存的模块，以`experiments/`内的实现为主**：`experiments/`下的算子、绑定、测试和文档是主实现，仓根不复制其算子代码，只通过构建开关把它编入同一wheel。
- **`experiments/`借鉴外部的模块，按对应模块的规范约束**：通信资源（`csrc/runtime/session.*`）、Python基础设施（`ascend_deepep`的`_runtime`/`_native`/`_store`/`_timer`/`_machine`）、JIT（`third-party/deep_jit`）、SHMEM与CatCCOS依赖等，沿用其所在模块的既有约定，不得在`experiments/`内再造一份。

> 本指南的约束对象是DeepEP仓（`experiments/`及其中引用的仓根模块、`docs/`及对外文档中的代码片段）。文中路径如无特殊说明均相对仓库根目录。

---

## 目标、命名总表与硬性约束

### 目标

本指南的核心目标是明确`experiments/`两个实验库的对外接口边界、与仓根共处时的职责划分，以及借用外部模块时的约束。

对外接口边界规则：

- Python公共入口通过`deep_ep_experimental.megamoe`与`deep_ep_experimental.ep_gmm_fused`两个命名空间子包导出，二者并列，共用`deep_ep_experimental`命名空间包。
- C/C++实现分别使用`deepep::megamoe`与`deepep::ep_gmm_fused`命名空间。
- 原生扩展分别注册为`megamoe_ext`（pybind11 `_C`，安装到`deep_ep_experimental/megamoe`）与`deep_ep_ep_gmm_fused`（`TORCH_LIBRARY_FRAGMENT`，安装到`deep_ep_experimental/ep_gmm_fused`）。
- 通信资源与Python基础设施以仓根为主实现：`experiments/`只借用、不重写（详见[目录与模块关系](#目录与模块关系)）。

明确禁止：

- 在`experiments/`内复制仓根`csrc/runtime/session.*`、`ascend_deepep`基础设施或`cmake/`公共逻辑的独立实现。
- 在`experiments/`公共导出中暴露内部对象（内部tiling、内部plan、内部Session布局、内部绑定符号）。
- 用户文档或示例中依赖`experiments/`的内部符号或未文档化环境变量。
- 不通过构建开关（`DEEPEP_BUILD_MEGAMOE`/`DEEPEP_BUILD_EP_GMM_FUSED`）就把实验代码编入默认构建。

### 命名规则总表

下表用于快速检查命名，详细说明见[命名规范](#命名规范)。

| 对象 | 规则 | 允许示例 | 禁止或不推荐示例 |
|---|---|---|---|
| Python实验命名空间包 | `deep_ep_experimental.<实验名>` | `deep_ep_experimental.megamoe`, `deep_ep_experimental.ep_gmm_fused` | 在`ascend_deepep`内新建实验包 |
| Python公共类 | `PascalCase` | `SymmBuffer`, `StoreGroup`, `UdmaConfig` | `symm_buffer` |
| Python公共函数/方法 | `snake_case` | `fp8_fp4_mega_moe`, `bf16_mega_moe`, `alltoallv_gmm`, `gmm_alltoallv` | `Fp8Fp4MegaMoe` |
| Python内部模块 | 下划线前缀`snake_case` | `_bf16.py`, `_autograd.py`, `_tiling.py`, `_build_versions.py` | 无前缀但未在`__all__`导出 |
| Python模块级常量 | 全大写下划线 | `api_protocol`, 协议版本常量 | `apiProtocol` |
| C++命名空间 | `deepep::megamoe` / `deepep::ep_gmm_fused` | `deepep::megamoe::UrmaPlan` | 全局符号或非项目命名空间 |
| C++类/结构体 | `PascalCase` | `Plan`, `BF16Plan`, `UdmaRuntime` | `plan_t` |
| C++函数/变量/文件 | `snake_case` | `create_runtime`, `bindings.cpp` | `CreateRuntime`, `Bindings.cpp` |
| C++头文件保护宏 | 全大写下划线，含实验前缀 | `DEEPEP_EP_GMM_FUSED_*_HPP` | 无前缀或与其他模块冲突 |
| 原生扩展名 | `megamoe_ext` / `deep_ep_ep_gmm_fused` | `OUTPUT_NAME "_C"` | 与`ascend_deepep._C`同名覆盖 |
| 设备库 | `libmegamoe_kernel.so` 等实验专属名 | — | 与`libdeepep_kernels.so`混用 |
| 构建开关 | `DEEPEP_BUILD_<实验名>` | `DEEPEP_BUILD_MEGAMOE`, `DEEPEP_BUILD_EP_GMM_FUSED` | 无开关或使用环境变量开关 |
| 环境变量 | `DEEPEP_*`、`EP_*`、`SHMEM_*`、`ASCEND_*` | 沿用仓根约定 | 无前缀或`DEEPP_*` |
| 版权头 | `Copyright (c) <year>, <owner>` | `Copyright (c) 2026, Lu Lu` | 缺失、占位符或改动既有署名 |
| 文件编码 | UTF-8、LF、末尾换行 | — | UTF-8 BOM、CRLF |

### 硬性约束

#### 内外共存边界约束

- `experiments/`的算子、绑定、测试和文档是主实现；仓根不复制其算子代码。
- 仓根`_C`在`DEEPEP_BUILD_MEGAMOE`开启时编译`experiments/megamoe/csrc/runtime/megamoe_session.cpp`并导出`create_megamoe_runtime`，供`deep_ep_experimental.megamoe`调用。该入口是megamoe借用仓根`_C`的正式通道，不得另开通道。
- `deep_ep_experimental.ep_gmm_fused`借用仓根`_C`的Session接口（`create_udma_runtime`、`udma_unique_id(_size)`、`udma_workspace_address`、`runtime_busy`），借用点必须集中，不得散落调用仓根内部符号。
- 设备kernel：`experiments/`的kernel与`csrc/kernels/`并列；允许include仓根`csrc/kernels/common/`下已提取的共用头，不得把仓根kernel实现复制进`experiments/`。

#### 借用外部模块约束

`experiments/`借用仓根模块时，沿用其所在模块的既有约定：

- `ascend_deepep._runtime`（`Runtime`/`integer`/`warn_unclosed`）、`_native`（`npu_api`/`require_native`）、`_store`（`StoreGroup`）、`_machine`（`board_id`/`physical_device`）、`_timer`（`core_info`/`merge_intervals`/`write_summary`/`validate_event_lane`/`event_family`）：按`ascend_deepep`内部模块规范使用，不修改其公共语义。
- `csrc/runtime/session.*`：通信资源以仓根为主，`experiments/megamoe/csrc/runtime/megamoe_session.*`只是工厂，构造根`Session`并设置`SessionOptions`（`megamoe`/`megamoe_train`/`udma`/`dedicated_peer_qp`），不得复制Session本体。
- `third-party/deep_jit`（`deep_jit::ascend::Kernel/Runtime/Ascend/Config/LazyInit`）：通过仓根`cmake/DeepJIT.cmake`的`deepep_apply_deepjit`接入，不在`experiments/`内另建JIT构建。
- SHMEM：`shmem.h`与`dependencies.lock.json`固定版本为仓根统一管理；`experiments/`不得自行升级或绕过依赖锁。
- CatCCOS/CATLASS：版本由`upstream.json`与`cmake/EpGmmFusedDependencies.cmake`、`scripts/prepare_ep_gmm_fused_dependencies.sh`固定，`experiments/ep_gmm_fused/csrc/catccos_overlay/`是受控overlay（来源为ops-transformer PR#11602），保留原LICENSE，不得改写来源记录。

#### 构建开关约束

- 两个实验库默认不构建：`DEEPEP_BUILD_MEGAMOE`（默认OFF）、`DEEPEP_BUILD_EP_GMM_FUSED`（默认OFF）。
- 开关开启时，根`CMakeLists.txt`才`add_subdirectory(experiments/...)`，并在`setup.py`中把`deep_ep_experimental`对应子包并入wheel。
- 新增实验模块必须在根`CMakeLists.txt`登记开关与子目录，并同步`setup.py`的收包逻辑。
- 设备编译使用Bisheng，kernel变体（32/28核、Panel等）统一在实验库自己的`CMakeLists.txt`中声明，不修改仓根`cmake/device/`。

#### 环境变量约束

环境变量命名沿用仓根约定，见[环境变量](#环境变量)。`experiments/`新增环境变量使用`DEEPEP_*`前缀，并在文档中说明默认值、取值范围、单位和生效时机。

#### 版权与许可约束

- 新增源码文件必须添加版权头，格式沿用仓根：`Copyright (c) <year>, <owner>`，修改时按既有习惯追加`Modified by <name> <year>`。
- `catccos_overlay/`、`third-party/`等受控第三方内容保留原版权与许可证，不改写来源记录。
- 引入依赖源码时保留原版权和许可证信息，并在`third-party/README.md`或`upstream.json`中记录来源。

#### 格式与检查约束

`experiments/`的代码同样运行仓根[`.pre-commit-config.yaml`](../.pre-commit-config.yaml)检查：Python走`.ruff.toml`（E4/E7/E9/F、120列、双引号、LF），C/C++/AscendC走`.clang-format`（Google、120列、4空格、指针左对齐、函数大括号换行）。`third-party/`与`catccos_overlay/`受控内容按既有排除规则处理，不整体跳过基础检查。

### 整体规范

1. 以`experiments/`为核心，但通信资源、Python基础设施和依赖版本以仓根为主。内外共存的模块，`experiments/`实现是主实现；借用外部模块时沿用其规范。

2. 公共接口稳定优先。`deep_ep_experimental.megamoe`与`deep_ep_experimental.ep_gmm_fused`的公共入口、签名和返回结构会被用户代码直接依赖，新增或修改前必须考虑与上游契约的兼容性。

3. 内部实现不得外露。内部tiling、内部plan、内部Session布局和内部绑定符号不出现在公共导出、示例和用户文档中。

4. 三层职责边界清晰。Python层负责参数校验、权重布局转换与backend选择；C++ Host层负责tiling构造、workspace布局与kernel启动；Device层执行token通信与专家计算。

5. 异步语义必须写清楚。方法返回、事件记录、设备执行完成、远端可见和全局同步是不同概念，接口注释、示例和测试必须区分。

6. 借用仓根Session/UdmaRuntime时，遵守其资源生命周期约定：`experiments/`不拥有SHMEM，不自行管理通信流与进程组。

7. 内存与容量要求必须具体。对称工作区、容量、对齐和溢出检查必须说明分配来源、单位、边界和失败处理。

8. 错误必须可诊断。Python层区分`TypeError`/`ValueError`/`RuntimeError`；C++ Host层校验失败抛`std::invalid_argument`并给出关键上下文。

9. Device release路径保持轻量。能在Python/Host入口完成的检查，不在Device热路径中重复兜底。

10. 最小必要抽象。单算子的辅助实现放在邻接目录；只有存在共同调用方和契约时才提取跨算子组件，不为目录完整性建立空模块。

---

## 适用范围

本指南适用于`experiments/megamoe/`与`experiments/ep_gmm_fused/`中的Python代码、C/C++/AscendC代码、绑定、构建脚本、测试和文档，以及这两个实验库借用的仓根模块（`ascend_deepep`基础设施、`csrc/runtime/session.*`、`third-party/deep_jit`、SHMEM、CatCCOS等）的相应约束。

重点约束包括：

- `deep_ep_experimental`命名空间包的组织与公共入口。
- `experiments/`与仓根的模块对照和主从关系。
- Python参数校验、C++ Host校验与Device kernel启动的职责划分。
- 异步/事件语义、HT/LL路径、URMA/MTE路径和fresh/cached的完成条件。
- 对称工作区、容量、对齐和溢出检查。
- 构建开关、依赖固定和wheel收包。
- 错误处理与日志。
- 示例代码、测试和CI风格检查。

---

## 目录与模块关系

### experiments 内部结构

```text
experiments/
├── megamoe/
│   ├── python/deep_ep_experimental/megamoe/   # Python接口：api.py、backend.py、_bf16.py、_autograd.py、weights.py 等
│   ├── csrc/                                  # bindings.cpp、plan.hpp + plan_{quantized,optimized,urma,bf16}.cpp
│   │   ├── forward.cpp / backward.cpp         #   forward.cpp、backward.cpp、kernel_launch.hpp
│   │   ├── runtime/megamoe_session.*          #   Session工厂（借用根 session.hpp）
│   │   ├── jit/mega_moe_jit.*                 #   deep_jit 编译与启动
│   │   └── kernels/                           #   mega_moe/（MTE）、mega_moe_urma/、mega_moe_common/
│   ├── cmake/                                 # Bisheng设备编译 + megamoe_ext Host扩展
│   ├── scripts/                               # build.py、batch_launch.py、prepare_jit_headers.py 等
│   └── tests/                                 # 根级用例 + bf16/、w4a4/、w4a8/ 专项
└── ep_gmm_fused/
    ├── python/deep_ep_experimental/ep_gmm_fused/   # __init__.py、ops.py、runtime.py、routing.py、tiling.py、_tiling.py
    ├── csrc/                                       # extension.cpp（PyInit__C空模块）、tensor_validation.hpp、tiling_validation.hpp
    │   ├── all_to_allv_grouped_mat_mul_udma/ascend950/   # Host+注册、*_device.hpp、udma_runtime.*
    │   ├── grouped_mat_mul_all_to_allv_udma/ascend950/   # Host+注册、*_device.hpp
    │   └── catccos_overlay/                             # 受控CatCCOS overlay，保留原LICENSE
    └── tests/                                         # run.py 入口：accuracy/bench/profile/report
```

### 内外共存模块对照

下表是`experiments/`与仓根共存的模块对照。凡“主实现”列为`experiments`的，新增改动应落在`experiments/`内；列为仓根的，`experiments/`只能借用。

| 模块 | experiments 位置 | 仓根位置 | 主实现 | 关系说明 |
| --- | --- | --- | --- | --- |
| Python公共接口 | `deep_ep_experimental.megamoe` / `.ep_gmm_fused` | `ascend_deepep/` | experiments（接口）/ 仓根（基础设施） | 同wheel并列两包；实验包借用仓根`_runtime`/`_native`/`_store`/`_machine`/`_timer` |
| Python/C++绑定 | `megamoe: csrc/bindings.cpp`（pybind11 `_C`） | `csrc/bindings/module.cpp`（`ascend_deepep._C`） | 各自独立 | 根`_C`在开关开启时注入`megamoe_session.cpp`并导出`create_megamoe_runtime` |
| Python/C++绑定（torch算子） | `ep_gmm_fused: extension.cpp` + `TORCH_LIBRARY_FRAGMENT` | `csrc/bindings/module.cpp`（pybind11） | 各自独立 | 实验用`TORCH_LIBRARY_IMPL(PrivateUse1/Meta)`，经`torch.ops.deep_ep_ep_gmm_fused.*`调用 |
| 通信资源 | `megamoe: runtime/megamoe_session.*` | `csrc/runtime/session.*` | 仓根 | megamoe_session只是工厂，Session本体是仓根的 |
| Device kernel | `csrc/kernels/mega_moe*`、`catccos_overlay` | `csrc/kernels/` | 各自独立 | 允许include仓根`csrc/kernels/common/`已提取的共用头 |
| 构建 | `megamoe/cmake/`、`ep_gmm_fused/csrc/CMakeLists.txt` | `cmake/` | 各自独立 | 复用根`cmake/DeepJIT.cmake`、`cmake/ascend/*.cmake`；开关在根`CMakeLists.txt` |
| 测试 | `megamoe/tests/`、`ep_gmm_fused/tests/` | `tests/` | experiments | 仓根`tests/runtime/`只做CPU打包回归，不跑实验用例 |
| 依赖版本 | `upstream.json`、`_build_versions.py` | `dependencies.lock.json` | 仓根统一 | SHMEM/CatCCOS/CATLASS版本由仓根或受控文件固定 |

### 借用外部模块清单

`experiments/`借用的仓根模块及约束：

- `ascend_deepep._runtime`：`Runtime`（`_MegaRuntime`继承）、`integer`、`warn_unclosed`。只借用，不复制。
- `ascend_deepep._native`：`npu_api`、`require_native`（校验SHMEM库身份）。公共导入不得强制加载原生扩展。
- `ascend_deepep._store`：`StoreGroup`（megamoe的`__init__.py`再导出）。
- `ascend_deepep._machine`：`board_id`、`physical_device`（backend选择）。
- `ascend_deepep._timer`：`core_info`、`merge_intervals`、`write_summary`、`validate_event_lane`、`event_family`（timer/trace解析）。
- `csrc/runtime/session.hpp`：megamoe_session与plan_quantized.cpp include；ep_gmm_fused经根`_C`的`create_udma_runtime`等接口借用workspace。
- `csrc/kernels/common/*.hpp`：`mega_moe_wave_math.hpp`、`mega_moe_peer_rows.hpp`、`timer/ascend_timer_device.hpp`等已提取共用头。
- `third-party/deep_jit`：`deep_jit::ascend::*`，经`cmake/DeepJIT.cmake`的`deepep_apply_deepjit`接入。
- `shmem.h` / SHMEM：`shmemx_get_ffts_config()`等，版本由`dependencies.lock.json`固定。
- `scripts/build_shmem.py`、`build_support.py`：megamoe的`scripts/build.py`复用其`cann_version`/`prepare`/`build_configuration`。

---

## Python代码规范

Python代码遵循PEP 8，以仓根`.ruff.toml`为准：4个空格缩进、120列行宽、双引号、LF换行，目标Python版本3.11，Ruff规则`E4`/`E7`/`E9`/`F`。

### 包与导出

- 实验包统一挂在`deep_ep_experimental`命名空间下：`deep_ep_experimental.megamoe`与`deep_ep_experimental.ep_gmm_fused`，二者平级，不互相依赖。
- 公共入口集中在`api.py`（megamoe：`fp8_fp4_mega_moe`、`fp4_fp4_mega_moe`、`bf16_mega_moe`、`transform_weights_for_mega_moe`）与`ops.py`（ep_gmm_fused：`alltoallv_gmm`、`gmm_alltoallv`及兼容别名）。
- 惰性导出使用`__getattr__`与`_EXPORTS`映射（ep_gmm_fused），公共对象必须进入`__all__`。
- 公共导入路径不得强制加载Torch、torch_npu或原生扩展；普通import成功不表示运行环境、算法或设备验证通过。
- 内部模块使用下划线前缀（`_bf16.py`、`_autograd.py`、`_tiling.py`、`_build_versions.py`），不出现在`__all__`和用户文档中。

### 类型注解与文档字符串

- 公共接口必须使用类型注解（`from __future__ import annotations`），参数和返回值类型明确。
- docstring至少包含：一句话行为说明、参数约束（单位、范围、默认值、允许为`None`的条件）、返回结构、完成语义、前置条件、错误行为。
- 模块级docstring说明模块用途，避免重复代码字面含义。

### 借用仓根Python基础设施

- 使用`ascend_deepep._runtime`/`_native`/`_store`/`_machine`/`_timer`时，直接import其公开符号，不复制实现，不修改其公共语义。
- `_MegaRuntime`继承仓根`Runtime`时，资源生命周期、错误状态和进程组协调行为遵循仓根约定。
- 借用`require_native`校验原生扩展/SHMEM身份；借用`StoreGroup`做rank间协调时，键空间与仓根用法一致。

---

## C/C++/AscendC格式与命名空间

C/C++/AscendC代码以仓根`.clang-format`为准（Google、120列、4空格、指针左对齐、函数大括号换行）。基本要求：

- 缩进4个空格，单行不超过120列，不使用tab。
- 函数名、变量名、文件名使用`snake_case`；类名、结构体名使用`PascalCase`。
- include顺序：本模块头文件在前，随后按依赖关系组织，不强制字母序。

### 命名空间

```cpp
namespace deepep::megamoe {
// megamoe 实现
}  // namespace deepep::megamoe
```

```cpp
namespace deepep::ep_gmm_fused {
// ep_gmm_fused 实现
}  // namespace deepep::ep_gmm_fused
```

- 头文件禁止全局`using namespace`；`.cpp`文件也优先使用完整名称或函数内的局部别名。
- 头文件保护宏使用全大写下划线并带实验前缀，例如`DEEPEP_EP_GMM_FUSED_*_HPP`。

### 绑定与Host层

- megamoe使用pybind11：绑定集中在`csrc/bindings.cpp`（`_C`模块），绑定`Plan`（forward/workspace_tensor/warmup_jit）、`urma_shape_supported`、`buffer_size`、`max_workspace_bytes`、`init_megamoe_jit`。绑定函数沿用`bind_<名称>`风格。
- ep_gmm_fused使用torch自定义算子：`extension.cpp`只提供`PyInit__C`空模块，算子注册由各ascend950 cpp内的`TORCH_LIBRARY_FRAGMENT`与`TORCH_LIBRARY_IMPL(PrivateUse1/Meta)`完成，经`torch.ops.deep_ep_ep_gmm_fused.*`调用。
- Host层负责tiling构造、workspace布局与kernel启动；校验失败抛`std::invalid_argument`，错误信息包含形状、容量、dtype、设备等关键上下文。
- `tiling_validation.hpp`（ep_gmm_fused）是纯host校验，Python侧`_tiling.py`保持镜像版本，两端必须一致。

### Device侧约束

- Device kernel使用Ascend C，放在`experiments/<实验>/csrc/kernels/`或`csrc/<算子>/ascend950/`下。
- Device侧默认不做防御性兜底检查；参数、状态和能力检查在Python/Host入口完成。
- 注释必须说明执行域（AIV/AIC）、依赖的硬件能力（AIV数量、UDMA/URMA）和资源生命周期。
- `catccos_overlay/`是受控overlay，只允许在该目录内修改；新增kernel实现不得绕过overlay直接改动CatCCOS依赖。

---

## 命名规范

### Python命名

- 公共类`PascalCase`：`SymmBuffer`、`StoreGroup`、`UdmaConfig`。
- 公共函数/方法`snake_case`：`fp8_fp4_mega_moe`、`bf16_mega_moe`、`alltoallv_gmm`、`gmm_alltoallv`。
- 协议版本使用模块级常量（megamoe的`api_protocol`），变更时同步检查wheel内`_kernel_src`与JIT编译缓存兼容性。

### C++命名

- 命名空间：`deepep::megamoe`、`deepep::ep_gmm_fused`。
- 类`PascalCase`，函数/变量/文件`snake_case`；绑定入口`bind_<名称>`（megamoe）。
- 原生扩展名与安装路径：megamoe的`_C`安装到`deep_ep_experimental/megamoe`，ep_gmm_fused的`_C`（`EXTENSION_MODULE_NAME=deep_ep_ep_gmm_fused`）安装到`deep_ep_experimental/ep_gmm_fused`，不得与`ascend_deepep._C`混装。

### 环境变量

环境变量命名沿用仓根约定，见[环境变量约束](#环境变量约束)：`DEEPEP_*`（DeepEP特有）、`EP_*`（上游兼容）、`SHMEM_*`（SHMEM）、`ASCEND_*`（昇腾平台）。构建开关（`DEEPEP_BUILD_MEGAMOE`、`DEEPEP_BUILD_EP_GMM_FUSED`）是构建期配置，不属于运行时环境变量。

---

## 构建与打包

### 构建开关

- 根`CMakeLists.txt`定义`DEEPEP_BUILD_MEGAMOE`（默认OFF）与`DEEPEP_BUILD_EP_GMM_FUSED`（默认OFF）。
- 开关开启时`add_subdirectory(experiments/...)`；megamoe还把`megamoe_session.cpp`注入根`_C`并导出`create_megamoe_runtime`。
- `setup.py`按同名开关把`deep_ep_experimental`对应子包并入wheel（package_data含`*.so`、`configs/*.json`、`NOTICE.md`、`upstream.json`）。
- 新增实验模块必须同步登记开关、子目录与收包逻辑。

### 设备与扩展编译

- megamoe：`cmake/Headers.cmake`定位CANN Tensor API头；自带CMakeLists用Bisheng编译32/28核与Panel变体为`libmegamoe_kernel.so`，`pybind11_add_module(megamoe_ext)`输出`_C`。
- ep_gmm_fused：`csrc/CMakeLists.txt`与各`ascend950/CMakeLists.txt`（`add_sources`，dav-3510 ASC标志），引入`cmake/ascend/{ascend,func}.cmake`、`enable_language(ASC AICPU)`。
- 复用仓根`cmake/DeepJIT.cmake`（`deepep_apply_deepjit`）与`cmake/EpGmmFusedDependencies.cmake`，不在实验内另建。

### 依赖固定

- SHMEM版本由仓根`dependencies.lock.json`固定，`experiments/`不得自行升级。
- CatCCOS/CATLASS版本由`upstream.json`、`_build_versions.py`与`cmake/EpGmmFusedDependencies.cmake`固定；megamoe的`catlass_revision`记录在`dependencies.lock.json`。
- 依赖准备脚本（`scripts/prepare_ep_gmm_fused_dependencies.sh`等）校验版本，提交前必须运行。

---

## 错误处理与日志

### Python层

- 参数类型错误抛`TypeError`，取值越界或非法组合抛`ValueError`，状态错误抛`RuntimeError`。
- 公共方法在入口完成参数校验，失败时给出可诊断说明（容量、对齐、AIV数量、backend等）。
- 通信启动失败后，后续调用应明确报错，不能静默继续。
- 错误消息包含API名称和关键上下文，不泄漏密钥、用户数据内容或完整内存dump。

### C++ Host层

- Host校验失败抛`std::invalid_argument`，消息包含形状、容量、dtype、设备等关键信息。
- 绑定层负责把校验失败转换为Python异常，不向Python侧抛其他C++异常。
- ep_gmm_fused的`tensor_validation.hpp`（`CheckNoOverlap`）与`tiling_validation.hpp`在算子入口完成重叠与tiling校验。

### 日志

- 内部日志使用Python标准`logging`，以`logging.getLogger(__name__)`为入口。
- 日志不得泄漏敏感信息；同一失败路径避免重复打印。
- 性能路径中的日志必须可关闭或按级别控制；Device侧调试输出不得进入默认发布路径。

---

## 异步与同步语义

### 必须区分的状态

| 状态 | 含义 |
|---|---|
| 方法返回 | 参数校验通过，任务已提交到运行时或流 |
| 事件记录 | 指定流上的操作已到达事件记录点 |
| 本地完成 | 本地buffer可复用，或本地写入已完成 |
| 设备执行完成 | 设备侧kernel或通信操作已执行完毕 |
| 远端可见 | 远端rank可以观察到数据更新 |
| 全局同步完成 | 指定EP组所有rank达到同步点 |

Python方法返回和向流添加等待都不等于CPU已观察到设备完成。所有rank必须按一致顺序调用通信与显式销毁。

### 事件与流

- 事件为消费流建立数据依赖；跨流使用数据前必须显式等待事件。
- 异步调用返回有效事件，同步调用先建立计算流依赖再返回`event=None`的包装。
- `release_handle=True`清除事件与内部资源，但保留用户传入的`extra_tensors`。
- 借用仓根Session/UdmaRuntime时，workspace的借用与释放遵循其生命周期约定：`experiments/`不拥有SHMEM。

### dispatch/combine完成语义（megamoe）

- fresh调用（`handle=None`）需要读取接收计数或等待Notify完成；cached调用复用handle的路由信息。
- HT（高吞吐）与LL（低时延）使用相同方法，路径选择由shape、选项与容量决定；LL的返回和容量约束与HT不同。
- HT返回的事件跟随传入完成检查和本地输出存储；其他流的消费者必须等待该事件。
- 带CPU同步和已有EP group时LL返回精确R行；否则返回容量行，调用方必须按容量处理。

### 融合算子完成语义（ep_gmm_fused）

- 融合算子（AllToAllV→GMM、GMM→AllToAllV）由Host异步提交到调用方当前NPU流，输出在该流上可用。
- `init_udma_group`/`destroy_udma_group`负责UDMA运行时生命周期，必须在通信前初始化、结束后销毁。
- 跨流使用输出时显式建立event依赖。

### 示例代码要求

示例中如果使用异步接口，必须显式展示完成性操作（等待事件、显式建立流依赖或同步流）。示例不得把“方法返回”描述为“通信完成”，也不得省略资源释放。

---

## 内存与对齐

DeepEP通信路径对容量、对齐、对称工作区和溢出敏感。新增公共结构体、共享状态、通信缓冲区或容量计算逻辑时，应按分配来源和使用场景分别说明要求。

### 对称工作区

- 对称工作区由仓根Session管理，不归调用方设备或进程组所有；`experiments/`借用workspace地址，不拥有SHMEM。
- megamoe：`SymmBuffer`分配输入`x/x_sf/topk_idx`与对称窗口；workspace由`Plan::workspace_tensor`持有；URMA路线用`UrmaLayout`/`BuildUrmaWorkspaceLayout`定义对称区段（`receiveX/returnY/dispatchReady/combineReady/routeInbox`）。
- ep_gmm_fused：`UdmaRuntime::Attach()`借入公共Session的workspace地址并取`shmemx_get_ffts_config()`；workspace布局按`DistRowMajor`计算（`workspaceStages*stageRows*worldSize*k`字节）或按`stages*stageRows*worldSize*n`计算。
- LL路径使用固定8 GiB对称工作区（`num_bytes=8589934592`），其他容量会被拒绝。
- 所有rank以一致顺序执行通信与显式销毁，避免工作区生命周期不一致。

### 容量约束

- 公共接口必须说明容量约束（`num_max_tokens_per_rank`、`expert_alignment`、`num_qps`、`num_compute_units`等）的取值范围和默认行为。
- 容量计算必须检查溢出（例如地址编码或workspace字节数超过`1 << 63`），失败时抛`ValueError`或`std::invalid_argument`。
- 对齐padding内容未定义，不应参与计算。
- 返回的容量行与精确行必须区分并写清楚。

### 对齐与dtype约束

- 公共接口必须说明输入dtype和shape对齐要求，例如`H <= 7168`、BF16要求`H % 16 == 0`、FP8（E4M3FN）要求`H % 128 == 0`并携带FP32 scales。
- 涉及page对齐时使用项目统一常量（如`PAGE_BYTES = 2 << 20`），不硬编码裸数字。
- 新增Device路径的容量、对齐和有效区域必须在kernel注释、tiling结构和测试中保持一致。
- 固定布局结构体必须配合`static_assert(sizeof(...))`、字段offset检查或ABI测试。

---

## 测试与验证

新增代码至少应包含与风险匹配的验证：

- 命名或目录边界变更：增加静态检查或脚本检查。
- 公共接口行为变更：增加单元测试或系统测试，覆盖导出、签名、参数默认值和错误路径。
- 异步语义变更：覆盖事件依赖、fresh/cached、HT/LL、URMA/MTE路径和异常路径。
- 资源/事件变化：覆盖创建、失败、等待和销毁。
- kernel变化：覆盖参数、有效区域、容量边界及数值精度。
- 内存或容量变更：覆盖容量边界、对齐、溢出、分配失败和释放路径。
- 构建变更：覆盖开关开/关两种状态的打包与导入。
- 文档变更：检查中英文首页、链接、锚点、图片和示例命令。

测试组织：

- megamoe：`python -m pytest experiments/megamoe/tests -q`（`tests/conftest.py`把仓根与`experiments/megamoe/python`加入sys.path）；`bf16/`、`w4a4/`、`w4a8/`为专项设备用例，走torchrun独立脚本。
- ep_gmm_fused：`python -m experiments.ep_gmm_fused.tests.run {accuracy,bench,profile,report}`；CPU回归 `pytest tests/runtime/test_ep_gmm_fused_build.py experiments/ep_gmm_fused/tests/test_regressions.py`。
- 仓根`tests/runtime/`只校验含实验库的wheel载荷，不跑实验用例。
- 设备测试记录硬件、软件版本、拓扑、执行命令和计时范围；明确列出未执行的检查。
- 基准先验证精度再测量性能，保留性能基线对比。

测试代码可以使用内部helper，但公共示例和用户文档不得使用内部符号。

---

## 发布前检查清单

提交公共接口、Device路径、构建开关或示例前，至少检查以下项：

- 新增公共Python接口在`deep_ep_experimental.<实验名>`导出，并有对应绑定、文档和测试。
- 新增绑定在`megamoe: csrc/bindings.cpp`（pybind11）或`ep_gmm_fused: TORCH_LIBRARY_FRAGMENT`中注册。
- 新增C++代码使用`deepep::megamoe`或`deepep::ep_gmm_fused`命名空间，无全局`using namespace`。
- 新增Python模块使用snake_case，内部模块使用下划线前缀。
- 新增环境变量使用`DEEPEP_*`，并在文档中说明默认值、范围和生效时机。
- 新增源码文件和文档含版权头，年份与署名正确。
- 借用仓根模块时未复制实现，借用点集中且遵守其生命周期约定。
- 新增实验模块已在根`CMakeLists.txt`登记开关、在`setup.py`登记收包。
- 示例代码只使用公共API，包含完整初始化和资源释放流程。
- 异步接口注释和示例写明事件等待和完成性操作。
- Device release路径不包含非必要兜底检查。
- 容量、对齐和溢出要求已写明边界和失败处理。
- 相关测试、静态检查或等效验证已执行。

提交前按改动文件运行仓库现有检查，例如：

```bash
pre-commit run --show-diff-on-failure --files docs/coding_style.md docs/experiments-call-flow.md
```

创建或更新PR前，在最后一次本地提交后检查该PR的全部文件。下面以`upstream/main`为目标；目标不同则替换相应分支：

```bash
git fetch upstream main
PRE_COMMIT_BASE="$(git merge-base upstream/main HEAD)"
pre-commit run --show-diff-on-failure --from-ref "$PRE_COMMIT_BASE" --to-ref HEAD
```

### 增量提交检查命令

本节命令用于检查本次新增或修改的代码。历史代码中可能存在兼容别名或迁移中的存量用法，不应把全仓命中直接等同于新增代码违规。对普通PR或补丁，优先检查staged diff或review diff。

```bash
# 新增公共导出不得引入内部模块或未发布对象。
git diff --cached -U0 -- experiments \
  | rg '^\+.*from \.[a-zA-Z_]*_(native|runtime|jit|config|machine|store|timer|build_versions|tiling|autograd|bf16)'

# 新增示例和文档不得导入内部模块。
git diff --cached -U0 -- examples docs tests \
  | rg '^\+.*(from \.\.?|import) .*(_native|_runtime|_jit|_machine|_store|_config|_tiling|_autograd|_bf16)'

# 新增环境变量不得使用无前缀名称或 DEEPP_* 拼写。
git diff --cached -U0 -- experiments docs \
  | rg '^\+.*(getenv\("|environ\.get\(")[A-Za-z0-9_]+"' \
  | rg -v '"(DEEPEP_|EP_|SHMEM_|ASCEND_|MASTER_|WORLD_|RANK|LOCAL_RANK|PMI_|TORCHELASTIC_)'

# 新增 C++ 代码不得使用全局 using namespace。
git diff --cached -U0 -- experiments \
  | rg '^\+.*\busing\s+namespace\b'

# 新增绑定入口不得绕开关直接注册。
git diff --cached -U0 -- CMakeLists.txt setup.py \
  | rg '^\+.*(DEEPEP_BUILD_MEGAMOE|DEEPEP_BUILD_EP_GMM_FUSED)'
```

### 自动化检查提示

可将下面内容和本文件一起提供给自动化检查工具作为检查要求：

```text
请按 docs/coding_style.md 检查本次改动，优先关注：
1. 新增公共 Python 接口是否在 deep_ep_experimental.megamoe / .ep_gmm_fused 导出，是否同步绑定、文档和测试。
2. 新增绑定是否在 megamoe 的 csrc/bindings.cpp（pybind11）或 ep_gmm_fused 的 TORCH_LIBRARY_FRAGMENT 中注册。
3. 新增 C++ 代码是否使用 deepep::megamoe 或 deepep::ep_gmm_fused 命名空间，是否存在全局 using namespace。
4. experiments 是否复制了仓根 session/runtime/基础设施实现，而非借用。
5. 新增环境变量是否使用 DEEPEP_* 前缀，是否在文档中说明默认值、范围和生效时机。
6. 新增实验模块是否在根 CMakeLists.txt 登记开关、在 setup.py 登记收包。
7. 示例和用户文档是否只使用公共 API，是否导入内部模块或依赖内部符号。
8. 异步接口和示例是否明确事件等待、fresh/cached、HT/LL、URMA/MTE 等完成性操作。
9. Device release 路径是否新增非必要兜底检查。
10. 容量、对齐和溢出要求是否说明边界和失败处理，借用仓根 workspace 时是否遵守其生命周期约定。
```

---

## 兼容性策略

- 保持与已固定上游DeepEP版本对应的V1/V2接口契约，以及megamoe的`api_protocol`协议版本兼容。
- megamoe的W4A8/W4A4/BF16接口与ep_gmm_fused的融合算子接口一旦发布，不应随意改名、改变参数含义或改变返回结构。
- 借用仓根Session/UdmaRuntime/`_C`接口时，跟随仓根接口演进；仓根接口变更时，`experiments/`在同一PR内适配，不私自分叉。
- CatCCOS/CATLASS/SHMEM依赖版本由受控文件固定，升级必须走依赖准备脚本校验并记录来源。
- 新增代码不得使用deprecated接口；新增示例和文档不得推荐deprecated接口。
- 删除deprecated符号前，确认影响范围并提供迁移说明。
- 修改文档时同步中英文首页的内容，并保持相对链接有效。

---

## 参考

- 架构与源码组织：[architecture.md](architecture.md)
- 开发指南：[development.md](development.md)
- 贡献指南：[CONTRIBUTING.md](../CONTRIBUTING.md)
- experiments 调用链：[experiments-call-flow.md](experiments-call-flow.md)
- MegaMoE 说明：[experiments/megamoe/README.md](../experiments/megamoe/README.md)
- EpGmmFused 说明：[experiments/ep_gmm_fused/README.md](../experiments/ep_gmm_fused/README.md)
- 测试入口：[tests/README.md](../tests/README.md)
