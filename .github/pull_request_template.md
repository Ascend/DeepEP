## 变更说明

- 背景和关联 Issue
- 变更内容和影响范围

## 验证结果

- CPU 测试命令和结果
- 涉及真机的变更请填写机型、EP 规模、测试命令和结果

## 合入检查

- PR 自动运行 `DeepEP / Lint`、`DeepEP / CPU` 和 `DeepEP / CI Contract`。
- 更新提交后，具有仓库写权限的协作者可在本 PR 评论一次 `/run-npu-ci`。
- `DeepEP / A5 HT` 汇总 Direct MTE、Direct UDMA、MegaMoE 和自动识别的 Mesh+Clos HT 检查。
- Runner 部署、触发方式和分支保护见 `docs/ci.md`。
