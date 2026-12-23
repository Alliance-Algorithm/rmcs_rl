@AGENTS.md

## Claude Code 补充

- 全部仓库约定由 `@AGENTS.md` 引入，两者冲突时以 `AGENTS.md` 为准。
- 本地报告、计划、草稿只放 `.claude/`（已忽略），不得提交。
- 任务结束前必须确认以下事项，任一不满足须先修正再交付：
  1. 未获用户明确「确定」前，不执行 commit、push、merge 或创建 PR。
  2. 不新建 §1 允许范围之外的目录或文件（`test/`、`docs/`、`scripts/`、`tmp/`、副本文件等）。
  3. 不改动 `models/`、`model_receipts/` 中的既有文件；回执只用于对齐 PD 等部署参数，不校验 ONNX 哈希。
  4. 改动的参数必须同步到 `config/executor.yaml`（附中文注释）与 `tool/check_policy.py`。
  5. 构建不得引入新 warning；涉及硬件行为时必须注明「未做实机验证」。
  6. 分支名必须使用 `feat/`、`fix/`、`refactor/`、`docs/`、`chore/` 之一，不得使用 `claude/`、`backup/`、`dev/` 等前缀。
