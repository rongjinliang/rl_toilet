# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collision-schema checks for the toilet asset used by the registered task.

The simulation only creates contacts for prims that carry ``UsdPhysics.CollisionAPI``. An asset
re-export can silently drop those schemas, which makes the toilet fall through the ground, so the
invariant is checked here without launching the simulator.
"""

import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from rl_toilet.tasks.velocity.config.toilet.robot import TOILET_CFG

pytestmark = pytest.mark.unit

TOILET_BODY_PATHS = ("/World/Geometry/ToiletBase", "/World/Geometry/ToiletLid")


def test_rigid_body_meshes_have_enabled_colliders():
    """Every mesh of the toilet's rigid bodies must be a collider with an approximation."""
    usd_path = TOILET_CFG.spawn.usd_path
    assert usd_path is not None
    stage = Usd.Stage.Open(usd_path)
    assert stage is not None

    for body_path in TOILET_BODY_PATHS:
        body = stage.GetPrimAtPath(body_path)
        assert body.IsValid() and body.HasAPI(UsdPhysics.RigidBodyAPI), f"{body_path} is not a rigid body"

        meshes = [prim for prim in Usd.PrimRange(body) if prim.IsA(UsdGeom.Mesh)]
        assert meshes, f"{body_path} has no meshes"

        for mesh in meshes:
            assert mesh.HasAPI(UsdPhysics.CollisionAPI), f"{mesh.GetPath()} is missing CollisionAPI"
            assert UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get(), (
                f"{mesh.GetPath()} collision is disabled"
            )
            assert mesh.HasAPI(UsdPhysics.MeshCollisionAPI), f"{mesh.GetPath()} is missing MeshCollisionAPI"
            assert UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get() is not None, (
                f"{mesh.GetPath()} has no collision approximation"
            )
