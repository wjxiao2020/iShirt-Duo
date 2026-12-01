"""AnchorHere: a robot moved between runs plans from where it is, not from the driver's start pose."""

import math
import types

import numpy as np
import pytest

fold_node = pytest.importorskip("stretch_fold.fold_node")


def _io(x, y, yaw):
    """StretchIO whose base sits at (x, y, yaw) in odom (as after re-parking with the driver running)."""
    io = object.__new__(fold_node.StretchIO)
    io.log = types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
    io.ev = lambda kind, **d: None
    io.plan_frame, io.base_frame, io.origin = "odom", "base_link", None
    q = types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
    tr = types.SimpleNamespace(transform=types.SimpleNamespace(rotation=q, translation=types.SimpleNamespace(x=x, y=y, z=0.0)))
    io.tf = types.SimpleNamespace(lookup_transform=lambda *a, **k: tr)
    return io


def test_moved_robot_plans_from_its_current_pose():
    # Run 20261201-123323: parked ~0.3 m and 41 deg away from where the driver started.
    io = _io(0.25, -0.15, math.radians(41))
    assert io.base_xy_yaw()[2] == pytest.approx(math.radians(41))  # before: Perceive would turn 41 deg back
    assert io.anchor_here()
    assert io.base_xy_yaw() == pytest.approx(np.zeros(3), abs=1e-9)  # no drive, no turn to look at x=0
