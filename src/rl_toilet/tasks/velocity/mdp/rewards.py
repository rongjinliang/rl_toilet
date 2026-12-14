# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation
from isaaclab.utils import math as math_utils
from isaaclab.sensors import ContactSensor

from rl_toilet.tasks.velocity.mdp.observations import zero_non_finite
from rl_toilet.tasks.velocity.config.toilet.robot import TOILET_JOINT_NAMES

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def _command_magnitude(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Upstream's scalar command magnitude ``|v_xy| + |w_z|``."""
    command = env.command_manager.get_command(command_name)
    return torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])

def upright(
    env: ManagerBasedRLEnv, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    projected_gravity_b = mdp.body_projected_gravity_b(env, asset_cfg)
    xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)
    xy_squared = torch.nan_to_num(xy_squared, nan=1.0, posinf=1.0, neginf=1.0)
    return torch.exp(-xy_squared / std**2)

# 注意：单纯奖励 |joint_vel| 会让策略学会在限位之间高频抖动。vmax 的 clamp、joint_acc_l2 和 action_rate_l2 是必要的约束。
# 更稳的探索方式是随机化 reset 时的关节角/角速度，让 episode 一开始盖子就在甩，策略能观察到“甩 → 底座动”的因果。
def lid_swing(env, asset_cfg: SceneEntityCfg, vmax: float = 10.0) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.clamp(joint_vel.abs(), max=vmax).sum(dim=1)

def joint_pos_limits_finite(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    return zero_non_finite(mdp.joint_pos_limits(env=env, asset_cfg=asset_cfg))

def track_linear_velocity(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    command: torch.Tensor = env.command_manager.get_command(command_name)
    actual = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_link_quat_w.torch),
        asset.data.root_link_lin_vel_w.torch
    )
    error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
    return zero_non_finite(torch.exp( -error / std**2))

def track_angular_velocity(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_w.torch[:, 2])
    return zero_non_finite(torch.exp( -error / std**2))

def feet_air_time_windowed(
    env: ManagerBasedRLEnv, threshold_min: float, threshold_max: float,
    command_threshold: float, command_name: str, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name] # type: ignore
    current_air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids] # type: ignore
    in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
    reward = torch.sum(in_range.float(), dim=1)
    reward = reward * (_command_magnitude(env, command_name) > command_threshold).float()
    return reward

def base_height_penalty(env, max_height: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """惩罚底座飞得太高。"""
    asset: Articulation = env.scene[asset_cfg.name]
    z_height = asset.data.root_link_pos_w.torch[:, 2]
    return torch.square(torch.clamp(z_height - max_height, min=0.0))

@configclass
class VelocityRewardsCfg:
    """Define task reward terms and weights."""
    # TODO 可能还得修改

    # 站立 TODO
    # upright = RewardTermCfg(
    #     func=upright,
    #     weight=-2.0,
    #     params={
    #         "std": math.sqrt(0.05),
    #         "asset_cfg": SceneEntityCfg(
    #             name="robot",
    #             body_names="ToiletBase"
    #         )}
    # )

    # 鼓励盖子摆动：对关节速度做 clamp，防止无限加速刷分
    # 这样可以鼓励转动盖子
    lid_swing = RewardTermCfg(
        func=lid_swing,
        weight=0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=TOILET_JOINT_NAMES,
                preserve_order=True,
            ),
            "vmax": 20.0,
        },
    )

    # 动作变化惩罚先调小，否则会压制“甩”
    action_rate = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-0.02
    )

    # 惩罚顶限位，防止一直贴在 0° 或 -95°
    joint_limits = RewardTermCfg(
        func=joint_pos_limits_finite,
        weight=-1.0
    )

    # 跟踪线速度
    track_lin_vel = RewardTermCfg(
        func=track_linear_velocity,
        weight=3.0,
        params={
            "std": 0.7,  # 速度的分布可以散一点，一蹦一蹦的，速度不能集中分布
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # 跟踪角速度
    track_ang_vel = RewardTermCfg(
        func=track_angular_velocity,
        weight=1.0,
        params={
            "std" : 0.5,  # TODO
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
        }
    )

    # 控制“甩”的代价，防止靠乱甩刷速度
    joint_acc = RewardTermCfg(
        func=mdp.joint_acc_l2,
        weight=-1e-4,
    )

    # 腾空时间
    # air_time = RewardTermCfg(
    #     func=feet_air_time_windowed,
    #     weight=5.0,
    #     params={
    #         "threshold_min": 0.05,     # TODO
    #         "threshold_max": 0.3,       # TODO
    #         "command_threshold": 0.01,  # TODO
    #         "command_name": "base_velocity",
    #         "sensor_cfg": SceneEntityCfg(
    #             name="contact_forces",
    #             body_names=["ToiletBase"],
    #             preserve_order=True,
    #         ),
    #     }
    # )

    # 防止起飞
    # height_penalty = RewardTermCfg(
    #     func=base_height_penalty,
    #     weight=-1.0,
    #     params={
    #         "max_height": 1.0,
    #         "asset_cfg": SceneEntityCfg("robot"),
    #     }
    # )

    base_height = RewardTermCfg(
        func=mdp.base_height_l2,
        weight=-0.5,
        params={"target_height": 0.33, "asset_cfg": SceneEntityCfg("robot")},
    )

    # 存活奖励，避免早期靠“秒死”拿 0 分
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.5)

