"""Smooth carry (traj:=smooth): one synchronized arm + lift + base goal per segment."""

import types

import numpy as np
import pytest

fold_node = pytest.importorskip("stretch_fold.fold_node")
IO = fold_node.StretchIO


def _io(ext=0.30, lift=0.30):
    io = object.__new__(IO)
    io.pitch = fold_node.PITCH_DOWN
    io.lift_range, io.lift_min, io.ext_max = (0.1, 1.09), {}, 0.52
    q = {"wrist_extension": ext, "joint_lift": lift}
    io.joint = lambda name: q[name]
    # gantry: base dx moves x, extension moves -y, lift moves z (from the current pose)
    io.ik = lambda p, pitch=None: (float(p[0]), float(-p[1]), float(p[2]))
    return io


def test_glide_joints_arrive_together():
    io = _io()
    plan = io.glide_plan([0.20, -0.20, 0.40])  # base +0.20, arm -0.10, lift +0.10
    assert len(plan) == 1
    joints, speed, sec, dx = plan[0]
    assert set(joints) == {"translate_mobile_base", "wrist_extension", "joint_lift"}
    assert joints["wrist_extension"] == pytest.approx(0.20) and joints["joint_lift"] == pytest.approx(0.40)
    assert dx == pytest.approx(0.20)
    for name, delta in (("translate_mobile_base", 0.20), ("wrist_extension", 0.10), ("joint_lift", 0.10)):
        assert delta / speed[name] == pytest.approx(sec)  # same time for every joint
    path = np.linalg.norm([0.20, 0.10, 0.10])
    assert path / sec == pytest.approx(IO.CARRY_SPEED)


def test_long_glide_splits_under_the_driver_timeout():
    io = _io()
    plan = io.glide_plan([0.70, -0.30, 0.30])  # base only, 0.70 m
    assert len(plan) >= 2
    assert all(sec <= IO.GLIDE_MAX_S + 1e-9 for _, _, sec, _ in plan)
    assert all(abs(dx) <= IO.BASE_CHUNK + 1e-9 for *_, dx in plan)
    assert sum(dx for *_, dx in plan) == pytest.approx(0.70)
    assert set(plan[0][0]) == {"translate_mobile_base"}  # unmoved joints are left out


def test_glide_out_of_reach_raises():
    with pytest.raises(fold_node.Unreachable):
        _io().glide_plan([0.0, -0.80, 0.30])
