import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_newton.sim.schemas import (
    NewtonArticulationCfg,           # Newton 关节树属性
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
        usd_path="/home/lrj/rl_ws/projects/rl_toilet/model/toilet/usd/toilet_v0.1.usdc",
        scale=(0.01, 0.01, 0.01),   # 模型里面的单位是 cm, 这里转换成 m
        activate_contact_sensors=True, # 需要用到接触力传感器, 测量底座受到的力
        # 使用列表组合多个配置片段
        rigid_props=[
            UsdPhysicsRigidBodyCfg(kinematic_enabled=False), # 通用属性 kinematic_enabled=True 好像会把机器人锁在原地
            # MujocoRigidBodyCfg(gravcomp=1.0),   # Mujoco 专属的重力补偿, 不要开这个, 不然马桶会飘在空中
        ],
        # Newton 后端的关节树属性
        articulation_props=[
            # 自碰撞好像在多足机器人会用到，防止机器人的脚打交叉
            NewtonArticulationCfg(self_collision_enabled=False),  # TODO 要不要关闭自碰撞
        ],
        # Mujoco 专属的关节驱动属性
        joint_drive_props=[
            MujocoJointCfg(actuatorgravcomp=True),  # 对关节启用重力补偿
        ],
        
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),         # 机器人出生时的质心高度（离地 40 厘米）
        joint_pos=INITIAL_JOINT_POS, # 初始关节角度
        joint_vel={".*": 0.0},
    ),
    actuators={
        "lid_motor": ImplicitActuatorCfg(
            joint_names_expr=TOILET_JOINT_NAMES,
            # 这两个 limit 最好摄制成一样的, 底层引擎会限制两次电机的力
            joint_effort_limit=50000.0,
            actuator_effort_limit=50000.0,
            # 这两玩意一定要加, 不然关节不会动
            stiffness=200.0,  # P
            damping=10.0,     # D
        ),
    }
)