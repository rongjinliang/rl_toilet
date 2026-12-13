# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.envs import mdp
from isaaclab.utils.noise import UniformNoiseCfg, GaussianNoiseCfg

from rl_toilet.tasks.velocity.config.toilet.robot import TOILET_JOINT_NAMES, TOILET_FOOT_BODY_NAMES

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import ContactSensor

def zero_non_finite(value: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

def foot_height(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, height_sensor_names: tuple[str, ...] = ()
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    heights = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids, 2]
    flat_heights = heights - env.scene.env_origins[:, 2].unsqueeze(-1)
    if not height_sensor_names:
        return flat_heights
    clearances = []
    for index, name in enumerate(height_sensor_names):
        sensor = env.scene[name]
        data = sensor.data
        hit_z = data.ray_hits_w.torch[..., 2]
        valid = torch.isfinite(hit_z)
        clearance = (heights[:, index, None] - hit_z).clamp(min=0.0)
        # A ray inside terrain can hit the underside of a step.
        clearance = torch.where(data.ray_normals_w.torch[..., 2] < 0.0, 0.0, clearance)
        clearance = torch.where(valid, clearance, sensor.cfg.max_distance).amin(dim=-1)
        fallback = flat_heights[:, index].clamp(0.0, sensor.cfg.max_distance)
        clearances.append(torch.where(valid.any(dim=-1), clearance, fallback))
    return torch.stack(clearances, dim=-1)

def foot_height_safe(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, height_sensor_names: tuple[str, ...] = ()
) -> torch.Tensor:
    return zero_non_finite(foot_height(env, asset_cfg, height_sensor_names))

def foot_air_time_safe(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name] # type: ignore
    return zero_non_finite(sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]) # type: ignore

def foot_contact(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name] # type: ignore
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids] # type: ignore
    in_contact = (forces.norm(dim=-1) > 0.0).float()
    return in_contact

def foot_contact_forces_safe(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name] # type: ignore
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids] # type: ignore
    forces = forces.flatten(start_dim=1)
    # 对数压缩 + NaN 保护
    return zero_non_finite(torch.sign(forces) * torch.log1p(forces.abs()))


@configclass
class ObservationsCfg:
    """Define observation groups and terms."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Policy observation terms."""

        imu_accel = ObsTerm(
            func=mdp.imu_lin_acc,
            params={"asset_cfg": SceneEntityCfg("base_imu")},
            noise=GaussianNoiseCfg(std=0.05),
        )
        imu_ang = ObsTerm(
            func=mdp.imu_ang_vel,
            params={"asset_cfg": SceneEntityCfg("base_imu")},
            noise=GaussianNoiseCfg(std=0.05),
        )

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,  # 用相对位置
            params={"asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=TOILET_JOINT_NAMES,
                preserve_order=True
            )},
            noise=UniformNoiseCfg(n_min=-0.001, n_max=0.001),
        )

        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=TOILET_JOINT_NAMES,
                preserve_order=True
            )},
            noise=UniformNoiseCfg(n_min=-0.25, n_max=0.25),
            delay_min_lag=1,  # 关节速度延迟一拍。
            delay_max_lag=1
        )

        actions = ObsTerm(func=mdp.last_action)

        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"}
        )

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.enable_corruption = True
            self.concatenate_terms = True # 把所有项拼成一个 1D 数组

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=TOILET_JOINT_NAMES,
                preserve_order=True,
            ),},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=TOILET_JOINT_NAMES,
                preserve_order=True,
            ),},
        )
        actions = ObsTerm(func=mdp.last_action)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"}
        )
        
        # 足端距离地面的真实高度
        foot_height = ObsTerm(
            func=foot_height_safe,
            params={"asset_cfg": SceneEntityCfg(
                name="robot",
                body_names=TOILET_FOOT_BODY_NAMES,
                preserve_order=True,
            )}
        )
        # 足端腾空时间
        foot_air_time = ObsTerm(
            func=foot_air_time_safe,
            params={"sensor_cfg": SceneEntityCfg(
                name="contact_forces",
                body_names=TOILET_FOOT_BODY_NAMES,
                preserve_order=True,
            )}
        )
        # 足端是否触地
        foot_contact = ObsTerm(
            func=foot_contact,
            params={"sensor_cfg": SceneEntityCfg(
                name="contact_forces",
                body_names=TOILET_FOOT_BODY_NAMES,
                preserve_order=True,
            )}
        )
        # 真实接触力
        foot_contact_forces = ObsTerm(
            func=foot_contact_forces_safe,
            params={"sensor_cfg": SceneEntityCfg(
                name="contact_forces",
                body_names=TOILET_FOOT_BODY_NAMES,
                preserve_order=True,
            )}
        )

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.enable_corruption = False
            self.concatenate_terms = True # 把所有项拼成一个 1D 数组

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
