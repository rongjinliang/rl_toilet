import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_newton.sim.schemas import (
    NewtonArticulationCfg,           # Newton 关节树属性
    MujocoRigidBodyCfg,
    MujocoJointCfg,
)


TOILET_JOINT_NAMES = [
    "joint",
]

INITIAL_JOINT_POS = {
    "joint": 0.0,
}

TOILET_FOOT_BODY_NAMES =[
    "ToiletBase",
]

TOILET_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/lrj/rl_ws/projects/rl_toilet/model/toilet/usd/toilet.usdc",
        scale=(0.01, 0.01, 0.01),
        activate_contact_sensors=True,
        # 使用列表组合多个配置片段
        rigid_props=[
            UsdPhysicsRigidBodyCfg(kinematic_enabled=False), # 通用属性
            MujocoRigidBodyCfg(gravcomp=1.0),   # Mujoco 专属的重力补偿
        ],
        # Newton 后端的关节树属性
        articulation_props=[
            NewtonArticulationCfg(self_collision_enabled=False),  # TODO 要不要关闭自碰撞
        ],
        # Mujoco 专属的关节驱动属性
        joint_drive_props=[
            MujocoJointCfg(actuatorgravcomp=True),  # 启用重力补偿
        ],
        collision_props=None,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.2),         # 机器人出生时的质心高度（离地 20 厘米）
        joint_pos=INITIAL_JOINT_POS, # 初始关节角度
        joint_vel={".*": 0.0},
    ),
    actuators={  # TODO 这个配置对咩 ???
        "lid_motor": ImplicitActuatorCfg(
            joint_names_expr=TOILET_JOINT_NAMES,
            joint_effort_limit=50000.0,
            actuator_effort_limit=1000.0,
            stiffness=0.0,
            damping=100.0,
        ),
    }
)