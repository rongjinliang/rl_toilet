from isaaclab.utils.configclass import configclass

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import ActionTermCfg

from rl_toilet.tasks.velocity.config.toilet.robot import TOILET_JOINT_NAMES


@configclass
class ActionsCfg:
    """Define action terms for your robot."""

    joint_pos: ActionTermCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=TOILET_JOINT_NAMES,
        preserve_order=True,
        scale=1.0,
        use_default_offset=True # 意味着 AI 输出的动作值，是相对于站立初始姿态的“增量”，而不是绝对角度。这有助于神经网络更容易地学习。
    )