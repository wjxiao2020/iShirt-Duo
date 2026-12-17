"""F6: less dead time: settle on one still sample, base before the arm, 8 mm / one correction, the
grasp-check reference without extra moves, CalibrateReach without the trip to the top."""

import time
import types

import numpy as np
import pytest

pytest.importorskip("rclpy")
from stretch_fold.arm import PITCH_DOWN  # noqa: E402
from stretch_fold.robot_io import StretchIO  # noqa: E402
from stretch_fold.task import FoldTask  # noqa: E402
from test_one_look import _robot  # noqa: E402


def test_settles_on_the_first_still_sample_after_the_result(monkeypatch):
    io = object.__new__(StretchIO)
    io.grip_joint = "joint_gripper_finger_left"
    io._js = types.SimpleNamespace(name=["joint_lift"], position=[0.5], velocity=[0.0])
    io._js_wall, io._odom = time.time() + 1.0, None
    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    assert io.wait_settled(targets={"joint_lift": 0.5}) is True
    assert slept == []


def _traced(io):
    io.move_base_by = lambda d, hold=True: (io.goals.append({"base": d}), setattr(io, "bx", io.bx + d))
    return io


def test_base_drives_first_with_the_arm_pulled_in():
    io = _traced(_robot())
    io.q.update({"joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "wrist_extension": 0.0, "joint_lift": 0.35})
    io.move_to(np.array([0.30, -0.40, 0.10]))
    assert "base" in io.goals[0]
    io = _traced(_robot())
    io.q.update({"joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "wrist_extension": 0.30, "joint_lift": 0.35})
    io.move_to(np.array([0.30, -0.50, 0.10]))
    assert "wrist_extension" in io.goals[0]  # arm already out: as before


def test_move_to_corrects_once_and_only_past_8_mm():
    for err, want in ((0.006, 0), (0.015, 1)):  # the grasp centre ends this far off, every time
        io = _robot()
        io.q.update({"joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "wrist_extension": 0.20, "joint_lift": 0.35})
        look = io.lookup
        io.lookup = lambda t, s, *a, **k: (look(t, s)[0], look(t, s)[1] + ([0, err, 0] if s == io.grasp_frame else 0))
        io.offs = {PITCH_DOWN: np.array([0.0, -0.115, -0.142])}
        passes = []
        io.calibrate = lambda: passes.append(1)  # once per correction
        left = io.move_to(np.array([0.0, -0.40, 0.10]))
        assert len(passes) == want and left == pytest.approx(err, abs=1e-6)


def test_grasp_check_reference_needs_no_extra_moves():
    calls = []
    io = types.SimpleNamespace(capture_gripper_depth=lambda: (np.ones((4, 4)), np.eye(3), np.eye(3), np.zeros(3)),
                               grasp_point=lambda: np.zeros(3),
                               lower_to=lambda *a, **k: calls.append("lower"), gripper=lambda c: calls.append(c))
    t = types.SimpleNamespace(io=io, grasp_check="gripper_pos", grasp_vision="require", rl=None,
                              log=types.SimpleNamespace(warn=lambda *a: None), ev=lambda kind, **d: None)
    t._save_gripper_depth = lambda *a: None
    FoldTask.vision_reference(t, "1/6 sleeve", 0.004)
    assert t._vision_ref is not None and calls == []


def test_calibrate_reach_never_goes_to_the_top():
    io = _robot()
    io.offs = {}
    io.clear_lift = None
    io.measure_base_clear_lift = lambda margin: 0.35
    t = object.__new__(FoldTask)
    t.io, t.pitches, t.base_clearance, t.jaw_roll_on = io, [PITCH_DOWN, -1.05], 0.05, False
    t.ev, t.log = (lambda kind, **d: None), io.log
    assert t.calibrate_reach() is True
    lifts = [g["joint_lift"] for g in io.goals if "joint_lift" in g]
    assert max(lifts) <= io.CLEAR_LIFT_START + 1e-9 and lifts[0] == pytest.approx(io.CLEAR_LIFT_START)
    assert -1.05 in io.offs and PITCH_DOWN in io.offs and io.clear_lift == 0.35
    assert io.q["joint_wrist_pitch"] == PITCH_DOWN and io.pitch == PITCH_DOWN
