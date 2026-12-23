## 变更说明

- 背景和关联 Issue
- 变更内容和影响范围

<!-- 目标分支有 .github/workflows/ci-contract.yml 时，请关联至少一个本仓库 Issue，否则可删除下方整行。
1. 目标是默认分支时，可将下方 <编号> 替换为实际编号，Closes 也可换成 Fixes 或 Resolves。
2. 所有分支都可在 Development 侧栏关联，非默认分支请用此方式。删除下方整行，由有写权限的协作者评论 /check-issue 重检。 -->
Closes #<编号>

## 验证结果

- CPU 测试命令和结果
- 涉及真机的变更请填写机型、EP 规模、测试命令和结果

## 合入检查

- PR 自动运行 `DeepEP / Lint`、`DeepEP / CPU` 和 `DeepEP / CI Contract`。
- 更新提交后，具有仓库写权限的协作者可评论 `/run-npu-ci`。默认门禁 `DeepEP / A5 HT` 覆盖 Direct MTE 的 T32、T257，Direct UDMA 的六组输入规格，以及一次 MegaMoE 检查。
- 如需在专用 runner 上验证 Mesh+Clos HT，另行评论 `/run-npu-ci auto`。这项可选检查由 `DeepEP / Auto HT` 独立汇总，不影响默认门禁。
- Runner 部署、触发方式和分支保护见 `docs/ci.md`。
