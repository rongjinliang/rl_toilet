
from isaaclab.utils import configclass
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg

@configclass
class CommandsCfg:
    base_velocity = UniformVelocityCommandCfg(
        asset_name="robot",  # 对应你 SceneCfg 里的 robot
        resampling_time_range=(10.0, 10.0), # 每隔 10 秒重新随机生成一次目标速度

        # 速度范围
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 2.5),   # 前进/后退的速度范围 (马桶往前冲)
            lin_vel_y=(-0.1, 0.1),   # 左右平移速度范围 (设小一点，马桶横向挪动很难)
            ang_vel_z=(-0.1, 0.1),   # 原地旋转 (偏航角速度，转向)
            heading=(-3.14, 3.14),   # 朝向目标
        ),

        # True: Agent 会让机器人的朝向对准给定的 target heading
        # 不需要转向就设 heading_command=False
        heading_command=False,  # TODO
        heading_control_stiffness=0.5,
        rel_standing_envs=0.05,       # 不要设 1.0

        debug_vis=True, # 开启可视化，场景里会出现箭头指向目标速度
    )