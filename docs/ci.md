# DeepEP CI 部署与门禁

本流水线参考 flash-linear-attention-npu 的评论触发、可信 CI 定义、独立设备执行及结果汇总方式。
在 PR 评论 `/run-npu-ci`，默认在一台 A5 上验证 Direct MTE、Direct UDMA 和 MegaMoE，由 `DeepEP / A5 HT` 汇总结果。
需要验证 Mesh+Clos HT 时，另行评论 `/run-npu-ci auto`。这项可选检查使用专用 runner，排队或失败都不影响默认门禁。

## 自动 CPU 检查

每次 PR、main push 和手动触发在 GitHub-hosted runner 上执行以下检查。

- `DeepEP / Lint`：固定版本的 pre-commit 全仓检查。
- `DeepEP / CPU`：Python 3.11、g++、CPU 版 PyTorch 2.12.0 和非 framework pytest。
- `DeepEP / CI Contract`：独立检查 Python 测试矩阵和报告契约、Node 状态回传逻辑、Bash 语法和工作流配置。

CPU 版 PyTorch 用于运行 CPU tensor 和 runtime mock 测试。NPU package 阶段使用匹配的 Torch/torch_npu
执行安装后的框架检查，设备精度与通信由后续设备检查验证。

## PR 关联 Issue 检查

每次检查先看 **PR 要合入的目标分支** 上是否有 `.github/workflows/ci-contract.yml`。
判断依据是目标分支已有的文件，PR 自己新增或删除该文件不会改变本次要求。

| 目标分支 | `DeepEP / Linked Issue` 的要求 |
| --- | --- |
| 有该文件，且为默认分支（当前为 `main`） | 在描述中使用关闭关键词，或在 **Development** 侧栏关联本仓库 Issue。 |
| 有该文件，且为其他分支 | 请在 **Development** 侧栏关联本仓库 Issue。GitHub 会忽略描述中的关闭关键词。 |
| 没有该文件 | 跳过检查，不写入任何提交状态。 |

需要检查的 PR 至少关联一个本仓库 Issue。描述中可写 `Closes #123`、`Fixes #123` 或 `Resolves #123`，
将 `123` 换成实际编号。仅提及编号、填写不存在的编号或仅关联外仓 Issue 都无法通过。
合入默认分支后，GitHub 会关闭关联的 Issue。详见 [GitHub 的关联规则](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue)。

工作流只执行默认分支上的检查脚本。创建、重开、编辑 PR（包括更换目标分支）、推送提交或结束草稿时自动检查。
GitHub 没有专门触发此工作流的侧栏关联事件。仅在侧栏绑定或解绑后，页面可能仍显示上一次的结果。
有仓库写权限的协作者可通过以下任一方式刷新检查结果。

- 在该 PR 的 **Conversation** 页新发一条评论，内容只写 `/check-issue`，无需填写 PR 编号。
  编辑旧评论、在代码行下评论或在普通 Issue 中评论均不会触发重检。
- 在 **Actions → DeepEP Linked Issue → Run workflow** 选择默认分支，填写 PR 编号并运行。
  即使 PR 要合入其他分支，也在默认分支启动检查。

两种方式都只重新检查当前关联。命令本身不会绑定或解绑 Issue。
评论重检只处理开放 PR。评论者缺少写权限时，Actions 日志会说明跳过原因。
是否通过以 PR 最新提交的 `DeepEP / Linked Issue` 状态为准。若移除最后一个关联后工作流报错，
请在 GitHub 服务恢复后重新检查，确认状态已更新为 `failure`。
GitHub 按提交保存状态。多个开放 PR 共用同一提交时，只有目标分支包含该文件的 PR 参与判定，
这些 PR 都关联本仓库 Issue 后才能通过。查询目标分支失败时会报告错误，请恢复后重检。

管理员先将工作流合入默认分支，手动检查一个目标分支有该文件且已关联 Issue 的开放 PR，确认出现成功状态。
如需强制通过才能合入，在 **Settings → Rules → Rulesets** 中为相应目标分支启用 **Require status checks to pass**，
添加 `DeepEP / Linked Issue` 并选择 **GitHub Actions** 作为来源。仅对有该文件的分支设为必检，
否则 GitHub 会等待一个不会写入的状态。增删该文件后请同步调整规则，并对已打开的 PR 手动重检。

## 单机 NPU runner 的准备

- PR 默认检查和 Nightly 使用 `linux-amd64-a5-4`。DeepEP 需要能自动识别出 `mesh_pcie`，并支持 Direct MTE、Direct UDMA 和 MegaMoE。
- Mesh+Clos HT 检查仅供 PR 按需触发。专用 runner 需要同时带有 `self-hosted`、`linux`、`ascend950`、`deepep-ci` 和 `deepep-auto-ht` 五个标签。
  DeepEP 必须能自动识别出 `mesh_clos`，每张卡至少有 64 个可用 AIV。需要覆盖 rank 去重时，给此作业预留 8 卡。

### 默认作业的容器配置

工作流使用昇腾镜像仓库的 `swr.cn-south-1.myhuaweicloud.com/ascendhub/torch-npu:2.12.0.post3-cann9.2.0-950-ubuntu22.04-py3.12`。
无论是否挂载 `~/deepep-ci/runner.env`，容器都只使用平台通过 `ASCEND_VISIBLE_DEVICES` 分配的卡。
默认使用全部分配的卡。自定义配置中的 `DEEPEP_CI_DEVICES` 填物理卡号，可按 rank 顺序指定其中的 2、4 或 8 张卡。
卡号重复或超出分配范围时，检查会报错。

`linux-amd64-a5-4` 上，分配列表的顺序需与容器逻辑设备号一致。CI 在报告中记录物理卡号，将对应的逻辑号传给 CANN。
例如平台分配 `4,5,6,7` 时，默认使用逻辑号 `0,1,2,3`。若配置 `DEEPEP_CI_DEVICES=6,7`，
EP2 直接使用逻辑号 `2,3`。

作业使用 `~/deepep-ci/runner.env` 中的配置。如果文件不存在，工作流会在容器内生成以下默认配置。

- 使用镜像内的 `python3`、Torch 和 torch_npu。PR 默认检查和未勾选 `daily_cann` 的手动 Nightly
  加载镜像内的 `/usr/local/Ascend/ascend-toolkit/set_env.sh`（CANN 9.2.0）。
- 从 PyPI 安装仓库指定版本的构建和测试依赖。如果镜像没有 Ninja，作业会在临时目录安装 Ninja 1.13.0，
  供 CMake 构建图测试检查设备库输出。
- 使用端口 19090 和 19091，锁文件放在本次作业的临时构建目录下。

定时 Nightly 和勾选 `daily_cann` 的手动 Nightly 会在读取默认或自定义配置后，
加载本次临时安装的 CANN 日包，并检查 SDK、OPP 和 Bisheng 是否都位于本次安装目录内。

作业在容器的 `/tmp` 下构建 SHMEM SDK、安装 wheel 并执行验证。
虚拟环境和测试目录含有指向外部文件的软链接，runner 无法同步这些链接。
工作流只把报告、日志和安装包复制到工作区的独立目录，构建或测试失败时也会收集已生成的结果。

此配置要求平台为作业隔离设备和端口。容器内的锁只对本作业有效。
若多个作业共享设备或端口，需挂载自定义 `runner.env`，预留资源并让所有作业使用同一把宿主机锁。

### Mesh+Clos HT 作业的宿主机配置

维护者需预先配置 runner 服务账号下的 `~/deepep-ci/runner.env`。

在 runner 服务使用的 Python 环境准备：

- Python 3.11、配套 Torch/torch_npu、CANN 9.2.0 和驱动、URMA 及 SHMEM 所需运行时；
- g++（C++17）、CMake、Make/Ninja、Bisheng、Git、flock；
- `requirements-build.txt` 和 `requirements-dev.txt` 中固定版本依赖；
- 可访问 `.gitmodules` 中的 SHMEM、CATLASS 源码仓和 SHMEM 构建所需的依赖源；CANN 安装需包含 MegaMoE 用到的 Tensor API 头文件。

作业使用预装的 CANN 和 Python 环境。取得机器锁后，从可信 CI 检出的源码初始化 SHMEM 子模块，
调用 `scripts/build_shmem.py --rebuild` 构建锁定提交并生成 `deepep-sdk.json`。
作业将校验通过的 SDK 放到 `SHMEM_ROOT`。默认作业从可信 checkout 初始化固定版本的 CATLASS 头文件，
并用启用 MegaMoE 的同一个 wheel 跑两种 Direct 后端和 MegaMoE。Mesh+Clos HT 使用基础 wheel。设备 timer 和 EpGmmFused 均关闭。
离线环境可配置完整 wheelhouse，包含构建、测试依赖及传递依赖。

升级 SHMEM 的 PR 需要先由 runner 维护者在独立、已审核的 checkout 按新锁文件构建 SDK，并将含
`deepep-sdk.json` 的安装目录放到 `$HOME/deepep-ci/shmem-sdks/<SHMEM 完整提交号>`。
仅当 PR 与默认分支的 SHMEM 子模块提交不同时，CI 才使用该目录，不覆盖默认 SDK。
CI 核对子模块提交、锁文件、SDK 清单和 wheel 构建记录，并在加载前检查头文件和库的哈希。
缺少对应 SDK 时环境检查失败。工作流执行默认分支的 CI 脚本，首次启用这套流程须先将 CI 改动合入默认分支。

由 runner 维护者在服务账号下执行 `install -d -m 0700 "$HOME/deepep-ci"`，
然后编辑 `~/deepep-ci/runner.env`。例如账号为 `zzh` 时，配置文件为 `/home/zzh/deepep-ci/runner.env`。
下方示例将 Python 环境、SHMEM SDK、共享锁和可选 wheelhouse 放在同一目录。CANN 使用主机已安装的环境。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 由 CI 构建并更新此目录，提供给 wheel 编译及加载使用。
export SHMEM_ROOT="$HOME/deepep-ci/shmem-sdk"

# 示例使用 runner 账号管理的 deepep-ci Conda 环境。
export DEEPEP_CI_PYTHON="$HOME/deepep-ci/conda/envs/deepep-ci/bin/python"
# Mesh+Clos HT 使用指定的物理卡。这里的两张卡组成 EP2。
export DEEPEP_CI_DEVICES=0,1
export DEEPEP_CI_MASTER_PORT=19090
export DEEPEP_CI_SHMEM_PORT=19091
# 所有本机 DeepEP runner 共用 runner 可写的同一个锁文件。
export DEEPEP_CI_LOCK="$HOME/deepep-ci/machine.lock"
# 可选；配置后 package 验证仅从该目录安装依赖。
# export DEEPEP_CI_WHEELHOUSE="$HOME/deepep-ci/wheelhouse"
```

机器锁覆盖 SHMEM 构建、SDK 更新和后续设备验证。设备数从 `DEEPEP_CI_DEVICES` 推导，支持 EP2/4/8。
Mesh+Clos HT 和容器内的默认作业均使用配置指定的卡，包括 EP2。
仅在宿主机直接运行 `ci/run_a5.sh` 且 `CI_MODE=default`、规模为 EP2 时，
脚本在打包检查完成后通过 `npu-smi` 扫描 Runner 可见的所有 NPU。
只选处于同一 CPU Affinity 且状态为 `OK` 或 `WARNING` 的卡。优先选两张空闲卡，卡对中 `OK` 的卡越多越优先。
如果允许使用忙卡也凑不出符合条件的卡对，作业在选卡阶段立即失败。
如果有卡对但还不能凑齐两张空闲卡，最多等待 5 分钟，每 15 秒重新查询。超时会告警提示可能有并行任务占卡，
按 `OK` 卡数、空闲卡数、温度的顺序选择卡对继续。
同一次作业的设备测试共用选中的卡对，报告记录实际设备 ID 和 EP 规模。
每个设备用例首次失败后最多重试 3 次，每次尝试分别写日志。重试用尽后，作业判为失败。
默认作业遇到精度错误或进程异常退出时，会继续执行其余独立用例。如果最后一次尝试达到脚本的超时上限，
作业会停止后续用例，保存已有结果和日志。Mesh+Clos HT 作业在用尽重试后退出。
任一模式在环境检查或打包失败时都会立即退出。
端口也需预留给 CI，文件锁只约束遵守该锁的进程。
同一 required context 允许这三种规模，必须由管理员维护固定覆盖策略；若要求 EP8，固定预留八卡并保护此配置。

自托管 runner 会以服务账号执行待检 PR 代码，该账号也能修改家目录里的配置。
使用专用账号和可重置的测试节点，隔离生产网络、凭据和私有源码。
有组织 runner group 时，将其限制到默认分支上的 `.github/workflows/npu-ci.yml`。
接收 Nightly CI 作业的 runner group 也需要允许默认分支上的 `.github/workflows/Nightly-CI-v1.0.0_dev-pipeline_deepep.yml`。
公共仓库的设备节点应采用每作业重置的环境，并在部署时验证只有预期的工作流可以访问 runner。
写状态的 prepare/finalize 在 GitHub-hosted runner 上执行，设备 job 只授予 contents read，checkout 不保留 Git 凭据。
作业脚本回收超时、取消或异常退出的子进程。宿主机故障或强制杀死 runner 后，复用设备前检查残留进程。

## 触发方式及执行范围

具有仓库写权限的协作者可在 PR 下单独评论以下任一命令。PR 必须处于打开、非草稿状态，指向默认分支并包含该分支的最新提交。

| PR 评论 | `ci_mode` | 执行范围 |
| --- | --- | --- |
| `/run-npu-ci` | `default` | Mesh+PCIe 的 T32 和 T257、Global Clos 的六组输入规格，以及一次 MegaMoE 检查 |
| `/run-npu-ci auto` | `auto`（可选） | 仅在专用 runner 上验证 Mesh+Clos HT |

评论触发使用默认分支上的工作流。管理员也可在 Actions 的 `DeepEP Single-host NPU CI` 填写 PR 编号手动触发，
`ci_mode` 仅可选 `default` 或 `auto`。在 PR 评论中触发默认检查时，只写 `/run-npu-ci`。

### DeepEP Nightly CI

`Ascend/DeepEP` 每天北京时间 **06:00**（前一天 22:00 UTC）定时触发默认分支的 `default` 冒烟。
GitHub Actions 和 NPU runner 排队可能导致实际开始时间推迟。具有写权限的协作者也可在
**Actions → DeepEP Nightly CI → Run workflow** 选择默认分支手动运行。
定时和手动任务共用串行队列，最多可排队 100 次，队列未满时新任务不会替换正在等待的日冒烟。
两种入口都在 `linux-amd64-a5-4` 上验证 Mesh+PCIe、Global Clos 和 MegaMoE。
Nightly 不运行 `auto`，结果不写入 PR 状态。

定时任务从 [CANN 9.3.0 日包目录](https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/?prefix=version_combo_snapshot/9.3.0/latest/run/x86_64-linux/)
选择同版本的 x86_64 Toolkit 和 950 Ops，依次安装到本次容器的独立目录。
安装器会检查上级目录权限。root 在 `/opt` 下安装，非 root 在用户主目录下安装，`/tmp` 下的构建工作区保持 `0700`。
只跟随 `9.3.0/latest` 更新。若该目录当天尚未更新，本次使用的仍是该目录上一次发布的包。
下载和安装的输出同时写入控制台和诊断包中的 `daily-cann.log`。安装失败时，脚本还会从本次安装新增的
`ascend_install.log` 末尾最多 16 KiB 中提取警告和错误，便于定位失败的子组件。
查询目录和下载每个包各最多尝试 3 次。遇到临时网络错误或文件下载不完整时，依次等待 5 秒、10 秒再试。
重试下载时沿用原 ETag，从头下载当前包，已安装的包不会重复安装。
缺包、版本不一致、下载中对象发生变化或加载了其他路径的 SDK 时，本次运行会失败。
手动运行默认使用镜像内的 CANN，勾选 `daily_cann` 可复现定时运行的流程。

在本次运行的 **Summary → Artifacts** 下载产物。

| 产物名 | 内容与保留时间 |
| --- | --- |
| `ascend-deepep-wheel-<run_id>-<run_attempt>` | 全部检查通过且 wheel 的 SHA-256 与构建记录一致后才生成。解压即可得到 `.whl`，保留时间沿用仓库设置。 |
| `deepep-<run_id>-<run_attempt>-default` | 诊断包，包含已有的报告、日志和构建产物。即使设备检查失败也会尝试上传，保留 7 天。 |

运行页面显示对应的源码提交。重跑时请选择 **Re-run all jobs**，新的 `run_attempt` 会区分同一次运行的不同产物。
若摘要提示缺少 `result.json` 并指向 `daily-cann.log`，请下载本次诊断包，查看其中的下载和安装日志。
若安装已成功，但设备日志在 `torch.npu.set_device()` 报 `E30009`，请核对报错中的组件及其签名。
例如设备拒绝未签名的 `aicpu_hccl.tar.gz` 时，需要由 CANN 发布方提供与设备验签要求匹配的包。

Nightly 用开始打包时的北京时间作为 wheel 构建号，例如
`ascend_deepep-0.1.0.dev5-20261223-cp312-cp312-linux_x86_64.whl`。
其中 `20261223` 是构建日期，版本号仍是 `0.1.0.dev5`。普通 PR 和本地默认构建不加日期。
为避免 pip 跳过同版本的安装，先确认目标 Python 环境已具备运行依赖，
将本次 wheel 归档解压到空目录，再在该目录执行以下命令。这会重新安装 DeepEP，保留已有依赖。

```bash
python -m pip install --force-reinstall --no-deps ./ascend_deepep-*.whl
```

#### 将通过冒烟的日包发布到 OBS

定时运行和手动勾选 `daily_cann` 的运行会先完成 GitHub 归档。通过冒烟的同一份 wheel 先上传到构建桶，
再写入发布桶的 `YYYYMMDD/` 目录，最后更新同级的 `latest/`。日期目录取自 wheel 的构建号，
即使设备检查跨过午夜，目录日期也和文件名一致。

例如 12 月 21 日首次发布 A，12 月 22 日冒烟失败，12 月 23 日成功发布 B。
此时 `20261221/` 保留 A，`20261223/` 和 `latest/` 都存放 B。当天再次发布同名 wheel 时，
只更新当天的同名文件和 `latest/`，不会改动过去日期的归档。

构建桶只需写权限。每次发布都先写入本次 wheel，避免上次发布中断后留下同名但内容不同的文件。
发布桶按文件名和内容摘要跳过已成功的上传。若日期目录已归档但更新 `latest/` 失败，
重传同一份 wheel 时会重写构建桶，发布桶只需补传 `latest/`。两处都匹配时仍会清理 `latest/` 中的旧 DeepEP wheel。
如果 `latest/` 已有构建日期更晚的日包，重传只更新构建桶并按需补传日期归档，不写入或删除 `latest/` 中的文件。
例如 12 月 23 日已发布 B，随后补传 12 月 21 日的 A，`latest/` 仍保留 B。
手动使用镜像内 CANN、在 fork 中运行，或重跑已落后于默认分支的提交时，只保留 GitHub 归档。

向平台申请两对专用访问密钥，安装命令为 `pip install ascend-deepep`。

- 构建桶在 `nightly/deepep/` 下需要 `obs:object:PutObject`。
- 发布桶在 `nightly/ascend-deepep/` 的日期目录和 `latest/` 下需要 `obs:bucket:ListBucket` 和
  `obs:object:PutObject`。只在 `latest/` 下需要 `obs:object:DeleteObject`，用于在新包上传后删除上次发布的旧文件。

| 用途 | 区域 | 对象路径 | GitHub Actions Secrets |
| --- | --- | --- | --- |
| 构建 | `cn-southwest-2` | `obs://ascend-ci-artifacts-staging/pypi/packages/ascend/repos/pypi/nightly/deepep/<wheel 文件名>` | `CI_ARTIFACTS_STAGING_AK`、`CI_ARTIFACTS_STAGING_SK` |
| 按日归档 | `cn-north-4` | `obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/nightly/ascend-deepep/YYYYMMDD/<wheel 文件名>` | `CI_ARTIFACTS_PACKAGES_AK`、`CI_ARTIFACTS_PACKAGES_SK` |
| 最新版本 | `cn-north-4` | `obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/nightly/ascend-deepep/latest/<wheel 文件名>` | 同上 |

在上游仓库 **Settings → Secrets and variables → Actions** 中配置。

1. 若授权路径与上表不同，先在 **Variables** 下设置 `CI_ARTIFACTS_STAGING_DEST` 或 `NIGHTLY_OBS_DEST`，
   填入完整的 `obs://桶名/目录/`，省略文件名。`NIGHTLY_OBS_DEST` 须以 `/latest/` 结尾，脚本自动推导日期目录。
   区域可用 `CI_ARTIFACTS_STAGING_REGION`
   和 `NIGHTLY_OBS_REGION` 覆盖。
2. 在 **Secrets** 下按表中名称分别添加访问密钥 ID（AK）和秘密访问密钥（SK）。
   四项都为空时跳过 OBS。只配置部分密钥时任务报错，两个桶都不会写入。
3. 在 **Run workflow** 勾选 `daily_cann`，检查发布步骤打印的对象路径。
   每个桶遇到临时连接中断或 HTTP 503 等错误时，OBS SDK 最多重试 3 次（含首次共 4 次），不跟随重定向。
   构建桶写入失败时不更新 `latest/`。任一上传最终失败会使任务失败，GitHub 归档仍可下载。

GitHub 和 OBS 保留相同的带日期文件名。新包上传成功后才从 `latest/` 删除其他 DeepEP wheel。
构建和 NPU 测试步骤不接收 OBS 密钥。

### 各模式的测试范围

每次运行仅执行所选模式。两种模式都检查固定的 SHMEM SDK 版本和内容校验和，运行源码单测、wheel 和 sdist 构建、sdist 重建、
隔离安装和安装后回归。所有设备测试从隔离环境加载同一作业构建的 wheel。

| 模式 | 入口与规格 | 通过条件 |
| --- | --- | --- |
| `default` | Mesh+PCIe，MTE，T32 和 T257 | 每种规模分别验证 Dispatch 和 Combine，各覆盖 BF16/FP8、带权重和不带权重 |
| `default` | Global Clos，UDMA，T8192、T16384 分别搭配 H2816、H6144、H7168 | 六组规格分别验证 Dispatch 和 Combine，各覆盖 BF16/FP8、带权重和不带权重 |
| `default` | MegaMoE，W4A8，T32 | 与 CPU Golden 逐 token 比较，核对专家计数及重复调用后的累计计数 |
| `auto` | Mesh+Clos HT，T32 | 自动选中后端，验证 Notify、首次与缓存路由 Dispatch、Combine 和去重结果 |

T 表示每个 rank 的 token 数，H 表示隐藏维度。Mesh+PCIe 和 Mesh+Clos 使用 H7168。
三条通信路径均使用 TopK 6、256 个专家。

### Direct 通信和 MegaMoE

`ci/run_direct.py` 在同一台机器上建立 HCCL 组并执行 AllReduce，随后通过公开 V2 接口分别验证两条路径。

- Direct MTE 传入 `machine_type="auto"`，核对自动识别的机型为 `mesh_pcie`、通信方式为 `mte`，
  识别来源为 `rootinfo` 或 `dcmi_board_rule`。这里的 `auto` 是 V2 接口的参数，该用例属于 `default` 模式。
- Direct UDMA 显式传入 `machine_type="global_clos"`，核对机型为 `global_clos`、通信方式为 `udma`。
  报告中的选择来源必须为 `explicit`。该用例只验证单机软件路径，无法验证真实的跨组 Clos 网络或跨机通信。

每个 rank 把数据发给下一个 rank，从前一个 rank 接收。Dispatch 核对特征、本地专家索引、权重和 FP8 scale。
Global Clos 用例在每行特征的前四列写入 token 编号，每列存一位十六进制数。转换为 FP8 后仍能区分每一行，
例如交换第 0 行和第 544 行会触发精度检查失败。
Combine 先执行 Dispatch，再核对专家输出回传和权重。两条路径都使用非展开布局。每种后端、操作和输入规格的组合各有独立进程和报告。

MegaMoE 在默认作业中执行一次 `smoke` 配置，使用 BF16 输入、每 rank 32 个 token、H1024、I256、
8 个路由专家和 TopK 2。需要单独验证资源和事件生命周期时，可手动为
`scripts/validate_package.py` 指定 `--runtime-ranks`。

### 可选的 Mesh+Clos HT 检查

`tests/elastic/test_dispatch.py` 和 `tests/elastic/test_combine.py` 不指定机型。报告中的后端必须为
`mesh_clos`，来源必须为 RootInfo 或 DCMI 板号识别。EP2、EP4 和 EP8 都验证 server 去重，EP8 另外验证 rank 去重。
作业在打包前用 ACL 查询每张可见卡的可用 AIV 数，按 `core_policy.hpp` 校验 HT 启动条件。
某张卡只有 56 个 AIV 时，环境检查会失败，具体设备号和核数见 `mesh-ht-capacity.log`。默认作业不做这项限制。
Dispatch 测试沿用默认的 1 GiB 大页配置，请为专用 runner 预留相应资源。Combine 测试显式关闭大页。

- 每种去重方式的 Dispatch 覆盖六种路由、两种精度、两种初始权重设置和连续三次调用，每个 rank 检查 72 次。
- Combine 分别以带权重的 BF16、带权重的 FP8 和不带权重的 BF16 Dispatch 作为输入。
  每项覆盖七种路由和三次调用，每个 rank 检查 21 次，并核对 Notify 和 Dispatch。Combine 回传 BF16。

## 状态和产物

指向默认分支的非草稿 PR 就绪、新建、更新、重开或修改时，元数据 workflow 使用默认分支的状态脚本，
仅为当前 head SHA 补写 `default` 的六个分项和 `DeepEP / A5 HT` 中缺少的 pending 状态。
手动触发 `auto` 时只写入三个 Auto 分项和 `DeepEP / Auto HT`，不会覆盖默认检查的结果。

| 模式 | PR 检查名 | 内容 |
| --- | --- | --- |
| `default` | `DeepEP / NPU / Environment and Package` | 默认作业的环境与打包 |
| `default` | `DeepEP / Mesh PCIe / Dispatch`、`DeepEP / Mesh PCIe / Combine` | 每个操作都要通过 T32 和 T257 |
| `default` | `DeepEP / Global Clos / Dispatch`、`DeepEP / Global Clos / Combine` | 每个操作都要通过全部六组 T 和 H 的组合 |
| `default` | `DeepEP / MegaMoE` | 单机 W4A8 精度及专家计数 |
| `default` | `DeepEP / A5 HT` | 默认门禁，汇总上述六个分项 |
| `auto` | `DeepEP / Auto / Environment and Package` | Mesh+Clos HT 环境与打包 |
| `auto` | `DeepEP / Auto / Dispatch`、`DeepEP / Auto / Combine` | 自动识别、路由及实际 EP 规模对应的去重检查 |
| `auto` | `DeepEP / Auto HT` | 可选检查，汇总上述三个 Auto 分项 |

同一 PR 的 `default` 和 `auto` 使用独立并发组。共享宿主机资源的任务通过机器锁串行执行。
需要重跑时，有写权限的成员可重新评论相应命令。只有管理员可以在 Actions 选择 **Re-run all jobs** 重跑 PR 检查。
单独重跑汇总步骤无法复用上一个 attempt 的归档。

prepare 复核请求者的权限并固定 head/base/CI SHA，设备 job 检出精确 head 并验证它包含该 base。
finalize 在 GitHub-hosted runner 上使用可信脚本，以下条件都满足时才将所选模式的汇总检查标为成功。

- 设备 job 和 artifact 下载都成功。
- 所选模式的预期阶段全部成功、顺序正确。汇总任务复核逐 rank 报告、检查数、源码身份、后端、token 数和隐藏维度，
  `default` 还需复核 MegaMoE Golden 结果。
- head/base/CI SHA、run ID、attempt、模式及 PR 编号一致。
- 归档 wheel 的实际 SHA256 与执行报告、package validation 一致。
- 发布前 PR head 和目标分支 commit 均未变化。

旧作业不会给新 commit 写成功。作业中 base 更新会使本次验证失败，更新 PR 后重新触发。
每次运行上传一份诊断归档，名称为 `deepep-<run_id>-<attempt>-default` 或 `deepep-<run_id>-<attempt>-auto`，
包含 result、逐阶段日志、package validation、JUnit XML、wheel/sdist 和所选模式的逐 rank JSON，保留七天。
setup、checkout 或硬取消可能没有 result，这时对应模式的汇总检查保持 pending 或发布 failure。
日志含机器路径和测试信息，请按仓库可见性管理 artifact。定期维护 runner 工作区和临时产物的磁盘空间。

## GitHub 分支保护

1. 通过引导 PR 将 workflow 合入默认分支，确认 `DeepEP / Lint`、`DeepEP / CPU`、`DeepEP / CI Contract` 成功运行。
2. 在目标仓库 **Settings → Rulesets** 创建启用的默认分支规则，勾选 **Require a pull request before merging** 和
   **Require status checks to pass**，将上述三个自动检查设为必过。review 数量、Code Owners 和 bypass 按团队权限配置。
3. 配置好 `linux-amd64-a5-4` 后，用最新默认分支上的测试 PR 发送 `/run-npu-ci`，确认六个分项、默认门禁和默认作业的归档完整。
   将 `DeepEP / A5 HT` 加入必过项，并启用 **Require branches to be up to date before merging**。
4. 在测试 PR 推送新提交，确认 `DeepEP / A5 HT` 回到 pending 且 GitHub 阻止合入。重新触发后检查通过，再验证合入放行。

按 GitHub 展示的实际状态名称配置必过项。设备分项可在 PR 和 Actions Summary 查看。
`DeepEP / Auto HT` 及其三个分项仅供按需验证，不加入必过项。
本版没有 merge_group 触发，不接入 GitHub merge queue；需要 merge queue 时另行实现合并队列提交验证。

## 后续扩展

LL 要求 EP16+，独立接入多机调度后设置单独的 required context；不能用单机检查替代。
EpGmmFused 使用独立的构建开关、依赖和设备精度矩阵。
性能先收集可重复基线，后续独立设置回归阈值，不把当前的正确性检查当作性能门禁。

参考：[GitHub runner 部署](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners)、
[安全边界](https://docs.github.com/en/actions/reference/security/secure-use)、
[分支保护](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)。
