"""Collision shapes from the robot's URDF (no ROS): how high the base is, and how far the gripper
hangs below the lift, so arm moves near the base can be planned from the robot's own model."""

from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

import numpy as np


def _rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def load_stl(path):
    """Vertices (N, 3) of a binary or ASCII STL file."""
    data = pathlib.Path(path).read_bytes()
    if len(data) >= 84:
        n = int(np.frombuffer(data[80:84], "<u4")[0])
        if len(data) == 84 + 50 * n:  # binary: 50 bytes per triangle (normal, 3 vertices, attribute)
            tri = np.frombuffer(data[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n)
            return tri["v"].reshape(-1, 3).astype(float)
    pts = [line.split()[1:4] for line in data.decode("ascii", "ignore").splitlines() if line.strip().startswith("vertex")]
    return np.array(pts, float).reshape(-1, 3)


def package_resolver(uri):
    """package://pkg/rest -> absolute path (ament index); plain paths and file:// pass through."""
    if uri.startswith("file://"):
        return uri[len("file://"):]
    if not uri.startswith("package://"):
        return uri
    from ament_index_python.packages import get_package_share_directory
    pkg, _, rest = uri[len("package://"):].partition("/")
    return str(pathlib.Path(get_package_share_directory(pkg)) / rest)


def collision_points(urdf_xml, resolve=package_resolver, links=None):
    """{link name: (N, 3) collision-mesh vertices in the link frame} for links with mesh collisions
    (all links, or the names in `links`; a callable `links(name)` selects by name)."""
    out = {}
    for link in ET.fromstring(urdf_xml).iter("link"):
        name = link.get("name")
        if links is not None and not (links(name) if callable(links) else name in links):
            continue
        pts = []
        for col in link.iter("collision"):
            mesh = col.find("geometry/mesh")
            if mesh is None:
                continue
            o = col.find("origin")
            xyz = np.array((o.get("xyz") if o is not None and o.get("xyz") else "0 0 0").split(), float)
            rpy = np.array((o.get("rpy") if o is not None and o.get("rpy") else "0 0 0").split(), float)
            scale = np.array((mesh.get("scale") or "1 1 1").split(), float)
            v = load_stl(resolve(mesh.get("filename"))) * scale
            pts.append(v @ _rpy_to_R(*rpy).T + xyz)
        if pts:
            out[name] = np.vstack(pts)
    return out


def gripper_link(name):
    """The links that hang below the lift with the arm: wrist and gripper."""
    return name.startswith(("link_wrist", "link_gripper"))


def base_footprint(base_pts):
    """Footprint of the base from its collision points (base frame: x forward, y left, origin on
    the wheel axis, the point it turns about): x extent, half width (|y| max), and the radius its
    farthest corner sweeps when it turns in place."""
    xy = np.asarray(base_pts, float)[:, :2]
    return {"x_min": float(xy[:, 0].min()), "x_max": float(xy[:, 0].max()),
            "half_width": float(np.abs(xy[:, 1]).max()), "turn_radius": float(np.linalg.norm(xy, axis=1).max())}


def clear_lift(base_pts, gripper_pts, lift, margin):
    """Lift at which the gripper, in the pose it was measured in, is `margin` above the top of the
    base. base_pts: base collision points in the base frame; gripper_pts: gripper collision points
    in the base frame, measured with the lift at `lift`. The gripper moves rigidly with the lift."""
    base_top = float(np.max(base_pts[:, 2]))
    drop = lift - float(np.min(gripper_pts[:, 2]))  # how far the gripper's lowest point hangs below the lift
    return base_top + margin + drop, base_top, drop


def ext_clear(base_pts, gripper_pts, ext, margin):
    """Arm extension past which clear_lift no longer applies: the gripper, in the pose it was
    measured in (gripper_pts in the base frame with the arm at extension ext; the arm reaches along
    -y), is then `margin` out past the base's side, so a wrist turn there cannot land on the base.
    clear_lift as a function of extension: clear_lift below this, none beyond it."""
    half = float(np.max(np.abs(np.asarray(base_pts, float)[:, 1])))
    return ext + float(np.max(np.asarray(gripper_pts, float)[:, 1])) + half + margin
