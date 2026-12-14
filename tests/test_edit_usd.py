from isaaclab.app import AppLauncher

'''
这个文件可以用来修改模型的一些属性, 但是要激活 ~/env_isaaclab, 用旧版本的 isaac sim 来改, 当前仓库的虚拟环境没有安装 isaac sim
'''

# 将 headless 改为 False，这样才会弹出 Isaac Sim 的图形界面
app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app

import omni.usd
import time
from pxr import Gf, UsdGeom

def main():
    toilet_usd_path = "/home/lrj/rl_ws/projects/rl_toilet/model/toilet/usd/toilet_v0.1.usdc"
    # toilet_usd_path = "/home/lrj/rl_ws/projects/IsaacLabTutorial/src/isaaclab_tutorial/assets/workshop/microduck_walk.usd"
    print(f"正在加载: {toilet_usd_path}")
    
    # 加载模型
    omni.usd.get_context().open_stage(toilet_usd_path)

    # 降低纹理流预算
    import carb
    carb.settings.get_settings().set("/rtx-transient/resourcemanager/texturestreaming/memoryBudget", 0.3) 

    # 让界面保持运行
    print("模型加载完毕，请查看 Isaac Sim 窗口。按 Ctrl+C 退出。")
    while simulation_app.is_running():
        # update 是让渲染引擎刷新画面的关键
        simulation_app.update()
        time.sleep(0.01)

if __name__ == "__main__":
    main()
    simulation_app.close()