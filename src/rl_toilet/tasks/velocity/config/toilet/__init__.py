# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

##
# Register Gym environments.
##

def register_task(name, env_cfg, agent_cfg, *, symmetry_agent_cfg=None):
    runners = f"{__name__}.agents.rsl_rl_ppo_cfg"
    kwargs = {
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{__name__}.env_cfg:{env_cfg}",
        "rsl_rl_cfg_entry_point": f"{runners}:{agent_cfg}",
    }
    if symmetry_agent_cfg is not None:
        kwargs["rsl_rl_with_symmetry_cfg_entry_point"] = f"{runners}:{symmetry_agent_cfg}"

    gym.register(
        id=f"Toilet-{name}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=kwargs,
    )

register_task("Velocity", "VelocityEnvCfg", "VelocityPPORunnerCfg")
