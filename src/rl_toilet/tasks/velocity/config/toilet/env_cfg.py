# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

from ... import mdp

from .scene import ToiletSceneCfg
from rl_toilet.tasks.velocity.mdp.observations import ObservationsCfg
from rl_toilet.tasks.velocity.mdp.actions import ActionsCfg
from rl_toilet.tasks.velocity.mdp.commands import CommandsCfg
from rl_toilet.tasks.velocity.mdp.rewards import VelocityRewardsCfg


@configclass
class NoTermsCfg:
    """No reward or curriculum terms until the corresponding lesson adds them."""

@configclass
class EventCfg:
    """Define reset and other event terms."""

    reset = EventTerm(func=mdp.reset, mode="reset")


@configclass
class TerminationsCfg:
    """Define termination and timeout terms."""

    termination = DoneTerm(func=mdp.termination)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

@configclass
class BaseEnvCfg(ManagerBasedRLEnvCfg):
    ngpus: int | None = None
    nnodes: int | None = None
    sim: SimulationCfg = SimulationCfg(
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                # njmax=200,             # 调大，防止接触缺失
                # nconmax=50,            # 调大，防止接触缺失
                # iterations=20,         # 先降低，跑通后再逐步增加
                # ls_iterations=10,      # 先降低，跑通后再逐步增加
                njmax=96,
                nconmax=16,
                iterations=100,
                ls_iterations=50,
                cone="pyramidal",
                impratio=1.0,
                integrator="implicitfast",
                use_mujoco_contacts=False,  # TODO 不知道这玩意的作用
            ),
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2500000),
            default_shape_cfg=NewtonShapeCfg(margin=0.0),
            num_substeps=1,
        )
    )

    scene: ToiletSceneCfg = ToiletSceneCfg(num_envs=4096, env_spacing=2.0)
    observations : ObservationsCfg = ObservationsCfg()  # state
    actions : ActionsCfg = ActionsCfg()                 # action
    commands : CommandsCfg = CommandsCfg()              # command
    rewards : NoTermsCfg = NoTermsCfg()
    # terminations : TerminationsCfg = TerminationsCfg()  # 结束条件: 超时 | 机器人角度超限 | 机器人状态发散
    # events : EventsCfg = EventsCfg()                    # 专门负责重置环境（Reset）| 域随机化（Domain Randomization）
    # curriculum : NoTermsCfg = NoTermsCfg()

    def __post_init__(self) -> None:
        """Set simulation timing, physics, and task parameters."""
        raise NotImplementedError("Configure simulation, scene, and manager terms.")

@configclass
class VelocityEnvCfg(BaseEnvCfg):
    """Configure the manager-based task."""
    rewards: VelocityRewardsCfg = VelocityRewardsCfg()

