"""AnchorHere: a robot moved between runs plans from where it is, not from the driver's start pose."""

import math
import types

import numpy as np
import pytest

pytest.importorskip("rclpy")
import time  # noqa: E402
from stretch_fold.errors import MotionError  # noqa: E402
from stretch_fold.robot_io import StretchIO  # noqa: E402


def _io(x, y, yaw):
    """StretchIO whose base sits at (x, y, yaw) in odom (as after re-parking with the driver running)."""
    io = object.__new__(StretchIO)
    io.log = types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
    io.ev = lambda kind, **d: None
    io.plan_frame, io.base_frame, io.grasp_frame, io.origin = "odom", "base_link", "link_grasp_center", None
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


def test_waits_for_tf_before_anchoring(monkeypatch):
    # Run 20261201-124926: link_grasp_center not in TF yet ~3 s after start-up.
    monkeypatch.setattr(time, "sleep", lambda s: None)
    io = _io(0.0, 0.0, 0.0)
    ok = io.tf.lookup_transform
    misses = {"link_grasp_center": 3}

    def lookup(target, source, *a, **k):
        if misses.get(source, 0) > 0:
            misses[source] -= 1
            raise RuntimeError(f'"{source}" passed to lookupTransform argument source_frame does not exist.')
        return ok(target, source, *a, **k)

    io.tf = types.SimpleNamespace(lookup_transform=lookup)
    io.grasp_frame = "link_grasp_center"
    assert io.anchor_here() and misses["link_grasp_center"] == 0


def test_tf_wait_gives_up_with_a_clear_error(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    io = _io(0.0, 0.0, 0.0)
    io.grasp_frame = "link_grasp_center"
    io.tf = types.SimpleNamespace(lookup_transform=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no frame")))
    with pytest.raises(MotionError, match="no TF"):
        io.wait_for_tf(timeout=0.0)
