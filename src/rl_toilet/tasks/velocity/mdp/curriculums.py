
from typing import TYPE_CHECKING, Any
from collections.abc import Sequence

import isaaclab.envs.mdp as mdp
from isaaclab.utils import configclass
from isaaclab.managers import CurriculumTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


TOILET_STEPS_PER_ITERATION = 24


def staged_value(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    old_value: Any,
    stages: Sequence[tuple[int, Any]]
) -> Any:
    '''
        def override_value(env, env_ids, data, value, num_steps):
            if env.common_step_counter > num_steps:
                return value
            return mdp.modify_term_cfg.NO_CHANGE

        command_object_pose_xrange_adr = CurrTerm(
            func=mdp.modify_term_cfg,
            params={
                "address": "commands.object_pose.ranges.pos_x",  # note: `_manager.cfg` is omitted
                "modify_fn": override_value,
                "modify_params": {"value": (-0.75, -0.25), "num_steps": 12000},
            },
        )
    '''
    value = old_value
    for start_step, stage_value in stages:
        if env.common_step_counter >= start_step:
            value = stage_value
    return mdp.modify_term_cfg.NO_CHANGE if value == old_value else value

# 这玩意在 curriculum 里面是达到一定的 N 时, 更改参数
def _schedule(address: str, *stages: tuple[int, object]) -> CurriculumTermCfg:
    """Step ``address`` through ``(upstream_iteration, value)`` stages after its configured value."""

    steps = [(iteration * TOILET_STEPS_PER_ITERATION, value) for iteration, value in stages]
    return CurriculumTermCfg(
        func=mdp.modify_term_cfg,
        params={
            "address": address,
            "modify_fn": staged_value,
            "modify_params": {
                "stages": steps,
            },
        },
    )

@configclass
class VelocityCurriculumCfg:
    action_rate_weight = _schedule(
        "rewards.action_rate.weight", (3000, -0.2), (4000, -0.4), (5000, -0.6), (6000, -0.8), (7000, -1.0)
    )
    com_range = _schedule(
        "events.randomize_com.params.com_range",
        (500, {axis: (-0.005, 0.005) for axis in "xyz"}),
        (1000, {axis: (-0.01, 0.01) for axis in "xyz"}),
        (1500, {axis: (-0.015, 0.015) for axis in "xyz"}),
    )
    command_lin_vel_x = _schedule(
        "commands.base_velocity.ranges.lin_vel_x",
        (0, (-0.5, 0.5)),       # 刚开始只要求以 ±0.5 速度走
        (5000, (-1.0, 1.0)),    # 后来要求 ±1.0
        (10000, (-1.0, 1.5)),   # 最后要求最高 1.5 冲刺
    )