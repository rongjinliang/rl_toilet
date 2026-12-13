# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import math

from collections.abc import Sequence

from isaaclab.utils import configclass
import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

def robot_state_is_nan(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_names: Sequence[str] = (),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    data = asset.data
    is_broken  = ~torch.isfinite(data.joint_pos.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.joint_vel.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_pos_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_quat_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_lin_vel_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_ang_vel_w.torch).all(dim=1)

    for name in sensor_names:
        net_forces_w = env.scene.sensors[name].data.net_forces_w.torch
        is_broken |= ~torch.isfinite(net_forces_w).flatten(start_dim=1).all(dim=1)

    return is_broken

@configclass
class TerminationsCfg:
    """Define termination and timeout terms."""

    time_out = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True
    )

    fell_over = TerminationTermCfg(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(90.0)} # 倾斜超过 90 度判定为失败
    )

    nan_state = TerminationTermCfg(
        func=robot_state_is_nan,
        time_out=False,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_names": ("contact_forces",)
        }
    )