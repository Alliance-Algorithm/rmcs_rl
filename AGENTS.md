# AGENTS.md

本文件约束所有在本仓库工作的 AI agent（Claude Code、Codex、Copilot、Cursor、opencode 等）。
条款优先于 agent 的默认行为；用户当面给出的明确指令优先于本文件。

本仓库是 RMCS 的通用强化学习策略部署包 `rmcs_rl`，只承载：策略桥组件、配套运行时组件、
部署校验工具、已发布的策略模型及其部署回执。车型相关的状态估计、命令生成、执行器控制和
实车配置属于 RMCS 其他包（如 `rmcs_core`、`rmcs_bringup`），不要写进本仓库。

---

## 0. 硬性条款：git 写操作必须人工确认

**未经用户明确回复「确定」（或同义的明确授权），禁止执行：**

- `git commit`（含 `--amend`、`--no-verify`、`--fixup`）
- `git merge` / `git rebase` / `git cherry-pick` / `git reset --hard`
- `git push`（任何分支、标签、`--force` / `--force-with-lease`）
- 创建 PR、合并 PR、关闭 PR、向已存在的 PR 追加提交
- 删除远端分支、删除 stash、改写历史
- 修改仓库设置（分支保护、ruleset、合并方式、webhook）

**只读操作不需要确认**：`git status/log/diff/show/blame/ls-remote/fetch`、`gh api` 的 GET、
读文件、搜索。

执行上述任一写操作前，必须先输出：**将要执行的命令、影响范围、回滚方式**，然后停下来等待。
用户的沉默或者模糊字段都不构成授权；只认明确的「确定 / 可以 / 执行」。

修改工作区文件、构建、跑校验不需要逐次确认，但**改完不得自行提交**。

---

## 1. 目录结构与新增文件

仓库顶层只允许以下条目，**不得新增其他顶层目录或文件**：

| 路径 | 内容 |
|---|---|
| `src/` | 组件源码，按模块分子目录（见下） |
| `tool/` | 部署校验、基准与可视化工具 |
| `config/` | 通用配置参考，仅 `executor.yaml` |
| `models/` | 已发布的 ONNX 策略模型 |
| `model_receipts/` | 与模型一一对应的部署回执 |
| `.github/workflows/` | CI |
| `CMakeLists.txt`、`package.xml`、`plugins.xml` | 构建与插件描述 |
| `README.md`、`AGENTS.md`、`CLAUDE.md`、`LICENSE` | 文档与许可证 |
| `.clang-format`、`.gitignore` | 工程配置 |

`src/` 现有模块：`rl_bridge`（策略桥及其观测、历史、动作、配置）、`policy`（ONNX 模型加载与
推理 worker）、`mirror`（状态镜像）、`simulation`（管道仿真反馈）。新代码优先放进已有模块；
确需新模块时，先向用户说明职责与理由，获准后再建。

`tool/` 现有子目录：`mirror`、`simulation`、`visualization`，以及顶层的 `check_policy.py`、
`install_rl_deps.sh`。新增工具必须是长期维护、会被反复使用的入口，并在 README「工具」一节登记。

**禁止新建**（无论是否会被 `.gitignore` 忽略都不要放进仓库）：

- 测试目录：`test/`、`tests/`、`testing/`、`*_test/`（见 §3）。
- 临时与过程目录：`tmp/`、`temp/`、`scratch/`、`playground/`、`sandbox/`、`debug/`、
  `output/`、`out/`、`logs/`、`reports/`、`backup/`、`old/`、`archive/`、`legacy/`。
- 平行文档或示例目录：`docs/`、`doc/`、`examples/`、`samples/`、`notes/`。说明写进
  `README.md` 或 `config/executor.yaml` 的注释；确需独立文档目录时先征得用户同意。
- 平行脚本目录：`scripts/`、`utils/`、`helpers/`、`misc/`、`common/`。工具一律进 `tool/`。
- 副本文件：`*_old.*`、`*_new.*`、`*_backup.*`、`*_copy.*`、`*.bak`、`*.orig`、
  `foo_v2.cpp` 这类用文件名做版本管理的文件。改就直接改原文件，历史交给 git。
- 一次性产物：调试输出、录制数据（`*.jsonl`、`*.csv`）、截图、`__pycache__`、构建树、
  本地 IDE 配置。

AI 工具自己的报告、计划、草稿、临时脚本放在各自已被忽略的本地目录（`.codex/`、`.claude/`、
`.opencode/` 等），不得提交，也不得用 `git add -f` 绕过 `.gitignore`。

---

## 2. 模型、部署回执与配置

### 2.1 模型放置与命名

模型路径唯一合法形式：

```
models/<车名>/V<代次>_<改动或特色>.onnx
```

- `<车名>`：与 RMCS 车型一致的小写下划线命名，如 `wheel_leg`、`deformable`。
- `V<代次>`：该车型的策略迭代代次，递增。
- `<改动或特色>`：英文小写下划线，说明这一版的来源或特色，如 `mid_17000`、
  `coupled_real2sim_24999`。
- **禁止**无信息后缀：`policy`、`model`、`new`、`test`、`final`、`tmp`、日期戳、`copy` 等。
- **新版本新增文件，不覆盖旧版本**；禁止原地覆盖同一路径来「更新」模型。
- 模型只能放在 `models/<车名>/` 下：不得放 `models/` 根目录，不得建版本子目录。
- 已有模型的路径不得擅自改动；`models/deformable/deformable_*.onnx` 属命名不合规的存量，
  重命名须单独开 PR，并同步所有引用它的配置。

### 2.2 部署回执

- 每个模型必须有 `model_receipts/<车名>/<同名>.deployment.json`，与模型**同一提交**新增。
- `model` 字段必须是仓库相对路径 `models/<车名>/<文件名>.onnx`，与模型实际位置一致。
- `checkpoint` 等溯源字段不得出现本机绝对路径（`/home/...`、`/root/...`、`C:\...`）、
  用户名或主机名；训练侧产物写成 `<训练仓库名>:<仓库内相对路径>`。
- `onnx_sha256` 必须与提交的模型文件一致；回执由训练仓库的导出流程生成，不要手写或
  手改哈希。

### 2.3 配置

- `config/executor.yaml` 是唯一的通用配置参考：覆盖本仓库全部组件的全部参数，**每个参数都
  附中文注释**，说明含义、取值与约束。
- 该文件不绑定具体车型：模型路径写占位形式 `models/<车名>/V<代次>_<说明>.onnx`，接口路径
  使用通用示例，不得引用某台车的实车模型或实车接口。
- 实车配置放在 `rmcs_bringup` 等车型包中，不要在本仓库新建车型配置文件或 `config/` 子目录。
- 新增、删除或修改参数时，必须在同一改动里同步：组件源码、`config/executor.yaml`、
  `tool/check_policy.py`（若涉及观测宽度、频率、元数据等校验规则）。
- `tool/check_policy.py` 与 `src/rl_bridge/observation_builder.hpp` 使用同一套观测宽度和
  缩放规则，改一处必须改另一处。

---

## 3. 构建与验证

- 进入RMCS开发容器，不得在容器外构建或者安装依赖，只用 `build-rmcs --packages-select rmcs_rl`（即 `.script/build-rmcs`）构建；
  **不要**直接调用 `colcon build` 或 `cmake`，不要另建构建树。
- ONNX Runtime 固定 1.20.0，由 CMake 按 SHA-256 校验下载；不要改版本、URL 或哈希。
- **本仓库不设测试目录和测试目标**：不要新建 `tests/`、`test/` 等目录，也不要在
  `CMakeLists.txt` 中加 `enable_testing()`、`add_test()`、`add_executable(*_test ...)`、
  `if(BUILD_TESTING)` 之类的测试块。
- 验证手段：编译无新 warning、`tool/check_policy.py` 契约校验、管道仿真或回放。
- 新增或更换模型后，必须用
  `python3 tool/check_policy.py --config ... --model ... --deployment-receipt ...`
  校验 ONNX 输入输出、元数据与已有部署回执。可选参数 `--receipt` 指定新建检查回执的输出路径。
- 仿真和离线校验不等于实机验证：涉及硬件行为时必须明确说明「未做实机验证」。

---

## 4. 代码风格

- C++23；编译选项 `-O2 -Wall -Wextra -Wpedantic`，不引入新 warning。
- 格式遵循 `.clang-format`（LLVM 基线，列宽 100，缩进 4）；改完对改动文件跑 `clang-format`。
- 组件中不出现车型相关的接口名、常量或分支；车型差异只通过 YAML 参数表达。
- 注释**只写一行**，只写在非显而易见处（协议字段、时序约束、硬件对应关系）；不写改动理由，
  不写多行说明块，不留注释掉的代码。
- 不顺手重排未改动代码，不把无关格式化混进功能提交。
- Python 工具不依赖 ROS，依赖限于 README 中列出的包。

---

## 5. 提交、分支与 PR

### 提交信息

- Conventional Commits，英文：`<type>(<scope>): <summary>`。
- `type`：`feat`、`fix`、`refactor`、`docs`、`chore`、`ci`、`perf`。
- `scope` 使用模块名：`rl_bridge`、`policy`、`mirror`、`pipe_feedback`、`models`、
  `config`、`tool`、`ci` 等。

### 分支模型与命名

分支模型采用 Google 等公司使用的主干开发（[Trunk-Based Development](https://trunkbaseddevelopment.com/)）：

- `main` 是唯一的主干和唯一的长期分支，始终保持可构建、可部署。
- 所有改动从最新 `main` 拉出短命分支，经 PR squash 合并回 `main` 后立即删除。
- 不设 `develop`、`release`、个人分支等其他长期分支；回滚通过 `git revert` 或 tag 完成，
  不靠保留备份分支。

分支命名基于 [Conventional Branch](https://conventional-branch.github.io/)，采用其 `feat/`、`fix/`、
`chore/` 简写，并按 Conventional Commits 的 `type` 补充 `refactor/`、`docs/`；本仓库不使用
`release/`、`hotfix/`（主干开发下发布与紧急修复同样走短命分支）。

格式：`<类型>/<简短描述>`，全小写、短横线分词、不含中文和空格。

| 类型 | 用于 |
|---|---|
| `feat/` | 新功能、新策略接入 |
| `fix/` | 缺陷修复 |
| `refactor/` | 不改变行为的重构 |
| `docs/` | 仅文档 |
| `chore/` | 构建、依赖、工具、CI |

- 示例：`feat/obs-history-order`、`fix/action-delay-wrap`、`docs/agent-guidelines`。
- 只允许上表五种前缀。**禁止**其他任何前缀，包括但不限于：`dev/`、`develop/`、`backup/`、
  `codex/`、`claude/`、`cursor/`、`copilot/`、`ai/`、`wip/`、`tmp/`、`test/`，以及个人名字、
  日期作前缀。AI 工具自动生成的分支名必须改成规范形式后再推送。
- 描述部分禁止 `test`、`tmp`、`wip`、`new`、`misc`、`update` 这类无信息词。
- 一个分支只做一件事；存活超过一周应拆分或基于最新 `main` 重建。
- 远端已有的不合规分支不得继续开发，合并或废弃后删除。

### PR 规范

- 标题遵循 Conventional Commits，与最终 squash 提交信息一致。
- 正文使用正式中文，固定三节：

  ```markdown
  ## 摘要
  一两句话说明这个 PR 解决什么问题、带来什么结果。

  ## 改动内容
  - 按模块列出实际改动。

  ## 验证
  - 列出构建、check_policy、仿真或实机验证的方式与结论；未做实机验证须写明。
  ```

- 正文只陈述最终结果，不出现过程性内容：「第 N 轮」「Step 1/2/3」「v2 修订」「根据上次讨论」、
  防御性语言和不确定等语言、试错记录等。
- 不出现本机环境噪音：绝对路径、用户名、主机名、终端提示符、PID、本地分支名、
  未裁剪的构建日志。
- 一个 PR 只做一件事；模型存量重命名、格式化等必须与功能改动分开。

### main 保护

- 必须走 PR、squash 合并、线性历史、必须通过 CI 检查 `build`、必须基于最新 `main`、
  必须解决所有 review 评论。

---

## 6. 文档维护

- `README.md` 面向使用者：项目介绍、架构、构建、使用与部署流程。参数逐项说明交给
  `config/executor.yaml`，README 只引用，不复制参数表或完整 YAML。
- `AGENTS.md` 只保存长期有效的协作规范，不写运行进度、操作回执、聊天记录或临时待办。
- 文档中不出现本机绝对路径与指向不存在文件的链接。

---

## 7. 禁止事项

- 禁止为了通过校验而放宽断言、跳过检查或删除校验逻辑。
- 禁止修改 `.github/workflows/` 来绕过 CI。
- 禁止对受保护分支 force-push，禁止关闭分支保护来达成合并。
- 禁止在仓库留下临时脚本、调试输出、本机绝对路径、`.onnx` 之外的二进制产物。
- 禁止新增测试目录或测试目标（§3），禁止新增 §1 列出之外的目录。
- 禁止未经确认改动 `models/`、`model_receipts/` 中已有文件的路径或内容。
