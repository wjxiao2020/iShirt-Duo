"""robot_model: collision points from a URDF, and the lift that keeps the gripper clear of the base."""

import struct

import numpy as np
import pytest

from stretch_fold import robot_model as RM

TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5]])


def write_binary_stl(path, tris):
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<3f", 0, 0, 1) + struct.pack("<9f", *np.asarray(t).ravel()) + b"\0\0")


def write_ascii_stl(path, tris):
    lines = ["solid t"]
    for t in tris:
        lines += ["facet normal 0 0 1", "outer loop"] + [f"vertex {x} {y} {z}" for x, y, z in t] + ["endloop", "endfacet"]
    path.write_text("\n".join(lines + ["endsolid t"]))


@pytest.mark.parametrize("writer", [write_binary_stl, write_ascii_stl])
def test_load_stl(tmp_path, writer):
    p = tmp_path / "t.stl"
    writer(p, [TRI])
    assert RM.load_stl(p) == pytest.approx(TRI)


def test_collision_points_apply_origin_and_scale(tmp_path):
    write_binary_stl(tmp_path / "box.stl", [TRI])
    urdf = f"""<robot name="r">
      <link name="base_link"><collision><origin xyz="0 0 0.1" rpy="0 0 0"/>
        <geometry><mesh filename="file://{tmp_path}/box.stl" scale="0.5 0.5 0.5"/></geometry></collision></link>
      <link name="link_gripper_finger"><collision><origin xyz="1 0 0" rpy="0 0 1.5707963"/>
        <geometry><mesh filename="{tmp_path}/box.stl"/></geometry></collision></link>
      <link name="link_head"><visual><geometry><box size="1 1 1"/></geometry></visual></link>
    </robot>"""
    pts = RM.collision_points(urdf)
    assert set(pts) == {"base_link", "link_gripper_finger"}  # link_head has no mesh collision
    assert pts["base_link"][:, 2].max() == pytest.approx(0.1 + 0.25)
    # Rotated 90 deg about z, then moved 1 m along x: (1, 0, 0) -> (1, 1, 0).
    assert pts["link_gripper_finger"][1] == pytest.approx([1.0, 1.0, 0.0], abs=1e-6)
    assert set(RM.collision_points(urdf, links=RM.gripper_link)) == {"link_gripper_finger"}


def test_clear_lift_puts_the_gripper_margin_above_the_base():
    base = np.array([[0, 0, 0.0], [0, 0, 0.171]])
    grip = np.array([[0, -0.15, 0.062], [0, -0.15, 0.30]])  # measured at lift 0.20
    lift, top, drop = RM.clear_lift(base, grip, 0.20, 0.05)
    assert top == pytest.approx(0.171) and drop == pytest.approx(0.138)
    assert lift == pytest.approx(0.359)
    assert lift - drop == pytest.approx(top + 0.05)  # gripper bottom at that lift


def test_real_base_mesh_top():
    """The Stretch base collision mesh (stretch_description): top ~0.17 m above base_link."""
    try:
        path = RM.package_resolver("package://stretch_description/meshes/base_link_collision.STL")
    except Exception:  # noqa: BLE001
        pytest.skip("stretch_description not installed")
    import pathlib
    if not pathlib.Path(path).exists():
        pytest.skip("no base collision mesh")
    assert RM.load_stl(path)[:, 2].max() == pytest.approx(0.171, abs=0.02)
