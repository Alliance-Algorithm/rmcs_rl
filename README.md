# rmcs_rl

RMCS 强化学习策略部署包。以 RMCS Component 的形式运行，从接口读取观测、组装历史帧，在进程内
运行 ONNX 策略，再把动作写回接口交给车型控制器执行。

## 特性

- **车型无关**：组件中没有车型相关的接口名或常量，观测和动作映射全部由 YAML 描述，多种车型共用同一套代码。
- **模型合同校验**：启动时检查模型输入输出形状、配置指定的 `expected_metadata`、模型声明的
  `policy_hz` 和观测缩放，以及归一化和裁剪参数。部署配置中的观测顺序必须与训练合同一致。
- **异步推理**：推理在独立 worker 线程中运行，观测提交和结果取回均尝试非阻塞加锁；过期、
  复位前或推理失败的动作不会被发布。
- **部署可追溯**：每个模型附带部署回执，记录 PD、动作与观测合同参数，可离线对齐复核。

## 快速开始

### 项目构建

本包位于 RMCS 工作空间的 `rmcs_ws/src/` 下，先保证 `rmcs_executor` 等依赖已正确构建，然后：

```sh
build-rmcs --packages-select rmcs_rl
```

ONNX Runtime 1.20.0 由 CMake 在首次构建时下载并按固定 SHA-256 校验，无需手动安装。
如需在机器人或其他主机上准备 ONNX Runtime 运行库，可使用：

```sh
./tool/install_rl_deps.sh local          # 本机安装
./tool/install_rl_deps.sh remote         # 安装到默认远端主机
```

指定远端主机时，在 `remote` 后传入主机名。

### 组件一览

| 组件 | 用途 |
|---|---|
| `rmcs_rl::RlBridge` | 核心策略桥：读取观测、组装历史、推理并发布动作 |
| `rmcs_rl::StateMirror` | 按 YAML 选择接口，以 ROS 消息发布关节、IMU、向量和诊断快照，供可视化与录制 |
| `rmcs_rl::PipeFeedback` | 管道仿真反馈：通过 stdin/stdout 与外部仿真器逐步交换接口数据 |

典型组合：

- **实车运行**：车型控制器 + `RlBridge`（可再挂 `StateMirror` 观察内部状态）
- **sim2sim 验证**：`PipeFeedback` + 车型控制器 + `RlBridge`，执行器使用 `clock: stepped`，
  由外部仿真器驱动每一步

### 运行

在车型的 executor YAML 中加入组件，并填写对应参数节。全部参数及中文说明见
[`config/executor.yaml`](config/executor.yaml)，可直接复制其中的条目再按车型修改：

```yaml
rmcs_executor:
  ros__parameters:
    update_rate: 1000.0
    components:
      # ...... 车型自身的控制组件
      - rmcs_rl::RlBridge -> rl_bridge

rl_bridge:
  ros__parameters:
    rl_model_path: models/<车名>/V<代次>_<说明>.onnx
    # ......
```

然后按 RMCS 的常规方式启动：

```sh
set-robot <配置名>
launch-rmcs
```

### 接入策略桥

车型控制器与 `RlBridge` 之间只通过接口交互：

1. **提供观测**：控制器把策略需要的状态（关节位置速度、IMU、命令等）以 `double`、
   `Eigen::Vector3d` 或 `std::vector<double>` 接口发布，在 YAML 的 `observations` 中按训练时的
   顺序引用它们。
2. **控制会话**：提供一个 `bool` 使能接口和一个 `std::size_t` 复位计数接口。使能切换或计数变化
   时，桥会清空历史并作废尚未发布的推理结果。
3. **消费动作**：桥把每个动作写到 YAML 指定的接口（缩放、裁剪后的值，另有 `/raw` 原始值），
   并发布 `<rl_base>/valid`、`<rl_base>/healthy`。动作无效时输出 NaN，控制器应据此切换到
   安全回退逻辑。

观测生产者需要在桥之前更新；需要精确控制推理时刻的车型，可以通过帧序号接口由上游显式触发推理。

## 部署新策略

一个新策略从训练到上车的流程如下：

1. **导出**：在训练仓库导出 ONNX，写入元数据（`policy_hz`、历史顺序、归一化、观测缩放等），
   同时生成包含 PD、动作与观测参数的部署回执。
2. **入库**：模型放到 `models/<车名>/V<代次>_<特色>.onnx`，回执放到
   `model_receipts/<车名>/` 下同名的 `.deployment.json`，旧版本保留不覆盖。
3. **离线校验**：

   ```sh
   python3 tool/check_policy.py --config "$CONFIG" --model "$MODEL" \
       --deployment-receipt "$DEPLOYMENT_RECEIPT"
   ```

   将 `CONFIG`、`MODEL` 和 `DEPLOYMENT_RECEIPT` 分别设为车型配置、ONNX 模型和部署回执的路径。
   `--deployment-receipt` 对齐回执中的 PD 参数、动作缩放/限幅、策略频率与观测合同（不校验 ONNX 哈希）；
   可选的 `--receipt` 用于向尚不存在的文件写入检查回执。`--component` 默认是 `rl_bridge`，省略 `--model` 时使用配置中的模型。

   工具还检查频率整除关系、策略频率与模型 `policy_hz` 的一致性、观测宽度与选择、float32 输入输出形状、
   元数据、归一化与裁剪，并运行 256 次 CPU 推理。只依赖 `pyyaml`、`onnx`、`onnxruntime`、`numpy`，无需 ROS。
4. **仿真验证**：用 `PipeFeedback` 接入外部仿真器做 sim2sim 回放。
5. **实车**：在车型配置中切换 `rl_model_path`，先低速、可急停条件下确认行为。

## 项目架构

### 文件排布

- `src/rl_bridge.cpp`：`RlBridge` 组件，负责调度、会话管理与接口注册
- `src/rl_bridge/`：配置解析、观测构建、历史缓冲、动作发布与动作延迟回溯
- `src/policy/`：ONNX 模型加载、元数据校验与后台推理 worker
- `src/mirror/`：`StateMirror` 组件
- `src/simulation/`：`PipeFeedback` 组件
- `tool/`：部署校验、延迟基准与可视化客户端
- `config/executor.yaml`：全部组件的参数参考
- `models/`、`model_receipts/`：已发布的策略模型与部署回执

### 运行流程

```mermaid
flowchart LR
    A["车型控制器<br/>观测接口"] --> B["RlBridge<br/>观测构建 / 历史帧"]
    B -- "提交观测" --> C["PolicyWorker 线程<br/>ONNX Runtime CPU"]
    C -- "推理结果" --> D["RlBridge 动作 partner<br/>有效期 / 代次检查"]
    D --> E["动作接口<br/>valid / healthy"]
    E --> F["车型控制器<br/>执行器控制"]
```

`RlBridge` 拆成两个在执行器中独立排序的组件：

- **主组件**排在观测生产者之后。每个策略周期读取观测，依次做精度舍入、源裁剪、缩放和输出
  裁剪，按历史采样周期推进历史，再尝试将完整历史提交给 worker。锁竞争时跳过本次推理提交，
  仅在成功提交后记录观测序号与动作延迟。
- **动作 partner** 排在动作消费者之前。每个执行器周期取回最新推理结果，检查会话代次、动作年龄、
  worker 健康和数值有限性，合格才发布，否则输出 NaN 与 `valid = false`。

推理本身在 `PolicyWorker` 的独立线程中进行，`try_submit` 和 `try_take` 获取锁失败时直接返回。
会话失效与复位仍通过互斥锁同步。

### 时序与安全设计

- **频率对齐**：执行器、策略与历史频率必须逐级整除，存在 `policy_hz` 元数据时必须与 `policy_rate`
  一致；默认在执行器相位
  `update_count % (update_rate / policy_rate) == 0` 时采样。
- **会话代次**：使能切换、复位、帧序号归零或观测失效都会递增代次，旧代次的推理结果即使稍后
  返回也不会被发布。
- **动作有效期**：动作年龄从观测提交时刻起算，超过 `max_action_age` 即失效，避免推理卡顿时
  沿用陈旧动作。
- **故障闭锁**：推理异常后 `healthy` 置假并闭锁，直到复位计数变化才恢复。
- **上一帧动作**：`previous_action` 观测按历史周期回溯已发布的动作，与训练时的动作反馈语义一致。

## 工具

| 工具 | 用途 |
|---|---|
| `tool/check_policy.py` | 部署前离线校验 YAML、ONNX 与回执参数 |
| `tool/install_rl_deps.sh` | 在本机或远端安装 ONNX Runtime 运行库 |
| `tool/simulation/wheel_leg_latency_bench.cpp` | 测量观测提交到首次取用动作的推理延迟，构建为 `wheel_leg_latency_bench` |
| `tool/mirror/state_mirror_client.py` | `StateMirror` 的只读 Foxglove 客户端与录制回放 |
| `tool/visualization/wheel_leg_telemetry.py` | 旧版轮腿遥测客户端，保留给旧显示端 |

## 已发布模型

| 车型 | 目录 | 说明 |
|---|---|---|
| 轮腿 | `models/wheel_leg/` | V28、V31 系列策略，历史模型在 `model_receipts/wheel_leg/` 中留有对应回执 |
| 变形步兵 | `models/deformable/` | SPS 与 Transformer 系列策略 |

## 参与开发

- 分支、提交、PR 与目录规范见 [`AGENTS.md`](AGENTS.md)，人工与 AI 贡献者同样适用。
- 新增或修改参数时同步更新 `config/executor.yaml` 的中文注释与 `tool/check_policy.py`。
- 提交前确保构建无新 warning，并用 `.clang-format` 格式化改动文件。

## 许可证

[MIT](LICENSE)
