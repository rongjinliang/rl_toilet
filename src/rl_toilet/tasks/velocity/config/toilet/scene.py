import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from rl_toilet.tasks.velocity.config.toilet.robot import TOILET_CFG

@configclass
class ToiletSceneCfg(InteractiveSceneCfg):
    """Define robot assets, ground, lighting, and other scene objects."""

    robot = TOILET_CFG.replace( # type: ignore
        prim_path="{ENV_REGEX_NS}/Robot",
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=RigidBodyMaterialBaseCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/(ToiletBase|ToiletLid)", # TODO 不确定要不要都加上
        # prim_path="{ENV_REGEX_NS}/Robot/Geometry/ToiletBase",
        # filter_prim_paths_expr=["{ENV_REGEX_NS}/ground"], # 只测与地面的接触
        history_length=3,
        track_air_time=True,  # 记录腾空时间
        force_threshold=1.0,  # TODO 接触力阈值 只记录真正的“砸击”
        debug_vis=True, # TODO 可视化传感器挂载位置
    )

    # self_collision = ContactSensorCfg(...)

    base_imu = ImuCfg(
        # 挂载点
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/ToiletBase",
        update_period=0,
        debug_vis=True,  # 可视化IMU位置
        offset=ImuCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0)
        ),
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )