# rl_toilet

基于 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)（Newton / MJWarp 后端）的强化学习项目：
训练一个会「甩盖子」的马桶，通过控制盖子的开合产生反作用力，让马桶跟踪给定的速度指令。

![demo](docs/toilet_v0.1.gif)

*Demo：使用 `toilet_v0.1.usdc` 模型训练的 PPO 策略跟踪速度指令。*

## 任务

注册的任务：`Toilet-Velocity-v0`

| 项目 | 配置 |
| --- | --- |
| Task ID | `Toilet-Velocity-v0` |
| Entry point | `isaaclab.envs:ManagerBasedRLEnv` |
| Env config | `rl_toilet.tasks.velocity.config.toilet.env_cfg:VelocityEnvCfg` |
| RL library | `rsl_rl`（PPO） |

### 机器人

- 资产：`model/toilet/usd/toilet_v0.1.usdc`（模型内部单位 cm，spawn 时 `scale=(0.01, 0.01, 0.01)` 转为 m）。
- 刚体：`ToiletBase`（15 kg）和 `ToiletLid`（10 kg），通过一个绕 Y 轴的旋转关节 `joint` 连接，关节范围 `[-95°, 0°]`。
- 驱动：`ImplicitActuatorCfg(stiffness=200, damping=10)`，关节力矩上限 `50000`，并启用了关节重力补偿（`actuatorgravcomp=True`）。
- 初始状态：底座初始高度 0.4 m，初始关节角 `0°`。

### 动作

单个位置动作 `joint_pos`：`JointPositionActionCfg` 把网络输出线性映射到关节范围。

- `scale = 0.829`，`offset = -0.829`（rad），即 `target = -0.829 + 0.829 * raw_action`。
- 网络输出 `-1 → -95°`，`0 → -47.5°`，`+1 → 0°`。
- 比例缩放后的目标仍会被物理关节限位约束在 `[-95°, 0°]`。

### 速度指令

`UniformVelocityCommandCfg`，每 10 s 重采样一次：

| 分量 | 范围 | 说明 |
| --- | --- | --- |
| `lin_vel_x` | 由 curriculum 从 `(-0.5, 0.5)` 逐步扩到 `(-1.0, 2.5)` m/s | 前进/后退 |
| `lin_vel_y` | `(-0.1, 0.1)` m/s | 横向（设得较小） |
| `ang_vel_z` | `(-0.1, 0.1)` rad/s | 转向 |
| `rel_standing_envs` | `0.05` | 5% 环境保持静止 |

`heading_command=False`，yaw 速度直接采样。

### 观测

`ObservationsCfg` 分为 `policy` 和 `critic` 两组（均拼接为一维向量）：

- **Policy**：IMU 线加速度、IMU 角速度（带高斯噪声）、`projected_gravity`、`base_lin_vel`、`joint_pos_rel`、`joint_vel_rel`（带噪声和 1 拍延迟）、`last_action`、`velocity_commands`。
- **Critic**：除上述状态外，另含 `base_ang_vel`，以及底座（`ToiletBase`）的高度、腾空时间、接触状态与接触力等特权信息（无噪声、无延迟）。

### 奖励

| 名称 | 权重 | 说明 |
| --- | --- | --- |
| `lid_swing` | `0.5` | 鼓励盖子摆动，对关节角速度做 `clamp(max=20)` 防止刷分 |
| `action_rate` | `-0.02` | 动作变化率惩罚，随 curriculum 逐步增大到 `-1.0` |
| `joint_limits` | `-1.0` | 惩罚关节越过软限位，防止一直顶在 `0°` 或 `-95°` |
| `track_lin_vel` | `3.0` | 线速度跟踪，`std=0.7`，指数核 |
| `track_ang_vel` | `1.0` | 角速度跟踪，`std=0.5`，指数核 |
| `joint_acc` | `-1e-4` | 关节加速度惩罚，抑制高频抖动 |
| `base_height` | `-0.5` | 惩罚底座偏离目标高度 `0.33 m`，防止起飞 |
| `alive` | `0.5` | 存活奖励 |

### 课程学习

`VelocityCurriculumCfg` 在训练过程中调整（下面列出的数字是配置中的 upstream iteration，实际在 `common_step_counter >= iteration × 24` 时生效）：

| 参数 | 变化（iteration） |
| --- | --- |
| `commands.base_velocity.ranges.lin_vel_x` | `0`: `(-0.5, 0.5)` → `2500`: `(-1.0, 1.0)` → `5000`: `(-1.0, 1.5)` → `7500`: `(-1.0, 2.5)` |
| `rewards.action_rate.weight` | `3000`: `-0.2` → `4000`: `-0.4` → `5000`: `-0.6` → `6000`: `-0.8` → `7000`: `-1.0` |
| `events.randomize_com.params.com_range` | `500`: `±0.005` → `1000`: `±0.01` → `1500`: `±0.015` |

### 终止条件

- `time_out`：到达 `episode_length_s = 20 s`。
- `fell_over`：底座倾斜超过 `90°`。
- `nan_state`：关节/底座状态或接触力出现非有限值。

### 域随机化

`EventsCfg`：

- startup：底座摩擦系数 `0.7 ~ 1.3`，刚体质量缩放 `±5%`。
- reset：底座位置 `x/y ∈ [-0.5, 0.5]`、关节角偏移 `(-0.2, 0) rad`、关节初速度 `(-3, 3) rad/s`、质心小幅随机化、关节 armature 缩放 `±10%`。
- interval：每 `5 ~ 10 s` 给底座施加 `x/y ∈ [-0.2, 0.2] m/s` 的随机速度扰动（防装死）。

### 仿真

- 后端：Newton + MJWarp（`PhysicsCfg`），`dt = 0.005 s`，`decimation = 4`（控制周期 20 ms），`episode_length_s = 20 s`。
- 并行环境：默认 `4096`，`env_spacing = 4.0 m`。
- 场景：无限平面地面、`/World/skyLight` 穹顶光、接触传感器（`ToiletBase` 与 `ToiletLid`）、IMU（挂载在 `ToiletBase`）。
- 求解器参数：`njmax=1000`、`nconmax=200`、`iterations=100`、`ls_iterations=50`、`integrator="implicitfast"`、`cone="pyramidal"`。

### 训练配置

`VelocityPPORunnerCfg`：

- 网络：actor / critic 均为 MLP `[512, 256, 128]`，ELU 激活，观测归一化。
- 分布：高斯分布，`init_std=1.0`，`std_type="scalar"`。
- PPO：`num_steps_per_env=24`、`num_learning_epochs=5`、`num_mini_batches=4`、`clip_param=0.2`、`entropy_coef=0.005`、`value_loss_coef=1.0`、`max_grad_norm=1.0`、`gamma=0.99`、`lam=0.95`、`desired_kl=0.01`，初始学习率 `1e-3`（`schedule="adaptive"`）。
- 训练：`max_iterations=10000`，`save_interval=250`，`seed=42`，日志输出到 `logs/rsl_rl/toilet_velocity/`。

## 安装

需要 [uv](https://docs.astral.sh/uv/getting-started/installation/)。默认环境使用 Newton 后端，不需要安装 Isaac Sim：

```bash
uv sync
```

`pyproject.toml` 通过 `[tool.uv.sources]` 以 editable 方式引用 `../IsaacLab` 下的 Isaac Lab 源码；如果 Isaac Lab 目录位置变化，请同步修改这些相对路径。

项目转发了 Isaac Lab 的全部 optional extras，按需选择即可。当前任务默认使用 Newton 物理后端和 Newton 可视化后端，一般不需要额外安装 Isaac Sim；如需使用 RTX 渲染或 Rerun 可视化，可以加上对应的 extra：

```bash
# 安装 Isaac Sim 相关的可选依赖
uv run --extra isaacsim isaaclab list_envs

# 使用 Rerun 可视化
uv run --extra rerun isaaclab random_agent --task Toilet-Velocity-v0 --viz rerun
```

## 使用

```bash
# 查看本项目的任务与可用 preset
uv run isaaclab list_envs

# 零动作 / 随机动作运行
uv run isaaclab zero_agent --task Toilet-Velocity-v0 --num_envs 16
uv run isaaclab random_agent --task Toilet-Velocity-v0 --num_envs 16

# 训练（默认 4096 个并行环境，按 VelocityPPORunnerCfg 训练 10000 iterations）
uv run isaaclab train --rl_library rsl_rl --task Toilet-Velocity-v0

# 指定迭代数 / 种子
uv run isaaclab train --rl_library rsl_rl --task Toilet-Velocity-v0 --max_iterations 10000 --seed 42

# 回放最新 checkpoint（从 logs/rsl_rl/toilet_velocity 中选择最新一次 run 的最新模型）
uv run isaaclab play --rl_library rsl_rl --task Toilet-Velocity-v0 --checkpoint latest

# 回放指定 checkpoint
uv run isaaclab play --rl_library rsl_rl --task Toilet-Velocity-v0 \
  --checkpoint logs/rsl_rl/toilet_velocity/<run>/model_9999.pt

# 查看训练曲线
uv run tensorboard --logdir logs/rsl_rl/toilet_velocity
```

也可以直接使用项目虚拟环境中的可执行文件（`.venv/bin/isaaclab`），效果相同。

## 项目结构

```text
.
├── docs/                              # demo 动图等文档素材
├── model/toilet/usd/                  # 马桶 USD 资产
│   ├── toilet_v0.usdc
│   └── toilet_v0.1.usdc
├── src/rl_toilet/
│   ├── assets/                        # 资产路径辅助模块
│   └── tasks/velocity/
│       ├── config/toilet/
│       │   ├── env_cfg.py             # 环境总配置（仿真、场景、物理）
│       │   ├── robot.py               # 马桶 articulation 与执行器
│       │   ├── scene.py               # 地面、传感器、灯光
│       │   ├── __init__.py            # gym 任务注册
│       │   └── agents/rsl_rl_ppo_cfg.py
│       └── mdp/
│           ├── actions.py             # 位置动作
│           ├── commands.py            # 速度指令
│           ├── observations.py        # policy / critic 观测
│           ├── rewards.py             # 奖励项
│           ├── curriculums.py         # 课程学习
│           ├── events.py              # 重置与域随机化
│           └── terminations.py        # 终止条件
├── scripts/                           # 辅助脚本
├── tests/                             # 测试
├── pyproject.toml
└── uv.lock
```

## 资产版本

- `toilet_v0.usdc`：最原始版本。`ToiletBase` 质量 20 kg、质心 `(10, 0, 0) cm`；`ToiletLid` 质量 10 kg、质心 `(30, 0, 8.6) cm`。
- `toilet_v0.1.usdc`：当前 `robot.py` 使用的版本。`ToiletBase` 质量减到 15 kg，质心向上提了一点到 `(10, 0, 2) cm`；`ToiletLid` 不变。

两个模型都以 cm 为内部单位（stage 的 `metersPerUnit=0.01`），spawn 时再统一缩放 0.01。
`ToiletBase` 和 `ToiletLid` 下的 mesh 需要带 `UsdPhysics.CollisionAPI` 与 `UsdPhysics.MeshCollisionAPI(convexHull)`；
重新导出 USD 时容易丢失碰撞 schema，导致马桶直接穿过地面。

## 开发与测试

```bash
# 校验资产碰撞 schema
uv run pytest tests/test_toilet_asset.py

# 代码格式与 lint
uv run pre-commit run --all-files

# 生成编辑器 / Pylance / basedpyright 配置
uv run isaaclab --editor
```

`tests/test_articulation.py`、`tests/test_edit_usd.py` 是修改模型时用的历史脚本，不是 pytest 测试，运行全量 `pytest` 前需要留意。

## 调试备忘

- **盖子完全不动**：检查 `ImplicitActuatorCfg` 的 `stiffness`/`damping`，`stiffness=0` 时位置动作不会产生力矩。
- **动作范围没对齐**：`JointPositionActionCfg.use_default_offset=True` 会用默认关节角覆盖自定义 `offset`，自定义 `offset` 时需设为 `False`。
- **command 恒为 0**：`rel_standing_envs=1.0` 会让所有环境都进入 standing 并被清零；`heading_command=True` 时 `ang_vel_z` 还承担 yaw 速度的裁剪上限，不能设为 `(0, 0)`。
- **奖励符号**：`upright`、`lid_swing` 等返回正值的项权重应为正；`flat_orientation_l2`、`action_rate_l2`、`joint_acc_l2` 等惩罚项权重为负。

## 许可证

本项目使用 BSD-3-Clause 许可证，详见 [LICENSE](LICENSE)。
