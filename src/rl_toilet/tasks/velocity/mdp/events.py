# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from isaaclab.utils import configclass

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg

from rl_toilet.tasks.velocity.config.toilet.robot import TOILET_FOOT_BODY_NAMES


@configclass
class EventsCfg:
    """Define reset and other event terms."""

    # 足端摩擦
    foot_friction = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                body_names=TOILET_FOOT_BODY_NAMES,
            ),
            "static_friction_range":  (0.7, 1.3), # TODO
            "dynamic_friction_range": (0.7, 1.3), # TODO
            "restitution_range": (0.0, 0.0), # TODO
            "num_buckets": 64,
        },
    )

    # 质量和惯性
    mass_inertia = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                body_names=["ToiletBase", "ToiletLid"],
            ),
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

    # 随机初始化位置
    reset_base = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.001, 0.001)
            },
            "velocity_range": {}
        },
    )

    # 有随机的初始关节位置和速度可以让马桶探索更多空间
    reset_robot_joints = EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.2, 0.0),   # 相对默认角的偏移
            "velocity_range": (-3.0, 3.0),   # 初速度，让盖子一开始就在甩
        },
    )

    # 质心随机初始化
    randomize_com = EventTermCfg(
        func=mdp.randomize_rigid_body_com,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                body_names=["ToiletBase", "ToiletLid"],
            ),
            "com_range": {
                "x": (-0.003, 0.003),
                "y": (-0.003, 0.003),
                "z": (-0.003, 0.003),
            },
        },
    )

    # 随机化关节内部的转子惯量
    # 不随机化摩擦了
    randomize_armature = EventTermCfg(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot",
                joint_names=[".*"]
            ),
            "armature_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )

    # push 防装死
    push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2)
            }
        },
    )


