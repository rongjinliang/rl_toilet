# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.visualizers import VisualizerCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils import PresetCfg, preset
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

from .scene import ToiletSceneCfg
from rl_toilet.tasks.velocity.mdp.observations import ObservationsCfg
from rl_toilet.tasks.velocity.mdp.actions import ActionsCfg
from rl_toilet.tasks.velocity.mdp.commands import CommandsCfg
from rl_toilet.tasks.velocity.mdp.rewards import VelocityRewardsCfg
from rl_toilet.tasks.velocity.mdp.terminations import TerminationsCfg
from rl_toilet.tasks.velocity.mdp.events import EventsCfg
from rl_toilet.tasks.velocity.mdp.curriculums import VelocityCurriculumCfg

@configclass
class NoTermsCfg:
    """No reward or curriculum terms until the corresponding lesson adds them."""

@configclass
class PhysicsCfg(PresetCfg):
    newton_mjwarp = NewtonCfg(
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
    default = newton_mjwarp

@configclass
class BaseEnvCfg(ManagerBasedRLEnvCfg):
    ngpus: int | None = None
    nnodes: int | None = None

    scene: ToiletSceneCfg = ToiletSceneCfg(num_envs=4096, env_spacing=2.0)
    observations : ObservationsCfg = ObservationsCfg()  # state
    actions : ActionsCfg = ActionsCfg()                 # action
    commands : CommandsCfg = CommandsCfg()              # command
    rewards : NoTermsCfg = NoTermsCfg()
    terminations : TerminationsCfg = TerminationsCfg()  # 结束条件: 超时 | 机器人角度超限 | 机器人状态发散
    events : EventsCfg = EventsCfg()                    # 专门负责重置环境（Reset）| 域随机化（Domain Randomization）
    curriculum : NoTermsCfg = NoTermsCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.use_newton_actuators = True
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material # type: ignore
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.base_imu.update_period = self.sim.dt
        self.sim.physics = PhysicsCfg() # type: ignore
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.8, 0.8, 0.4), lookat=(0.0, 0.0, 0.1))

        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (0.0, 0.0)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        cmd.rel_standing_envs = 1.0

    def play_mode(self):
        super().play_mode()
        self.events.push_robot = None # type: ignore


@configclass
class VelocityEnvCfg(BaseEnvCfg):
    """Configure the manager-based task."""
    rewards: VelocityRewardsCfg = VelocityRewardsCfg()
    curriculum: VelocityCurriculumCfg = VelocityCurriculumCfg()

