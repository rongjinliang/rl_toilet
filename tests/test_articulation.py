from pxr import Usd, UsdGeom, Gf

file_path = '/home/lrj/rl_ws/projects/rl_toilet/model/toilet/usd/toilet.usdc'
stage = Usd.Stage.Open(file_path)

root_prim = stage.GetDefaultPrim()
if not root_prim:
    raise RuntimeError("No default prim found")

xformable = UsdGeom.Xformable(root_prim)

# 1. 读取已有 xformOp，避免覆盖
existing_ops = list(xformable.GetOrderedXformOps())

# 2. 创建 rotateX(+90°)，用于把 Y-up 几何的机体系转回 Z-up
#    注意：Rhino 导出映射是 (x,y,z)→(x,z,-y)，即绕 X 轴 -90°；
#    要抵消它，在根 Prim 上加 +90° 绕 X
rotate_op = xformable.AddXformOp(
    UsdGeom.XformOp.TypeRotateX,
    UsdGeom.XformOp.PrecisionDouble
)
rotate_op.Set(90.0)

# 3. 决定插入位置：放在已有 rotate 之后、translate 之前最稳妥
#    简化处理：如果已有 op，把 rotate 追加到末尾前，或直接重建顺序
#    这里采用保守策略：translate 在前，rotate 在后，scale 最后
new_order = []
for op in existing_ops:
    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
        new_order.append(op)
new_order.append(rotate_op)
for op in existing_ops:
    if op.GetOpType() not in (UsdGeom.XformOp.TypeTranslate,):
        new_order.append(op)

# 4. 第二个参数传 False，保留父级变换栈
xformable.SetXformOpOrder(new_order, False)

stage.GetRootLayer().Save()
print("机体系旋转已插入并保存。")


root = stage.GetDefaultPrim()
xf = UsdGeom.Xformable(root)
print("XformOp order:", [op.GetOpName() for op in xf.GetOrderedXformOps()])
print("Local transform:\n", xf.GetLocalTransformation())