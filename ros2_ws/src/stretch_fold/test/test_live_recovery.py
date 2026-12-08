"""Recovering live instead of ending the run: a timed-out wrist goal, a stance correction that
starts too near the cloth, a stance a grasp slide brings into reach (runs 20261208-132150, -132405)."""

import types

import numpy as np
import pytest

from stretch_fold import geometry as G

from test_triangle import _task


# ---- 1. a wrist goal that times out (run 132150: the stow after a short retract)

def _wrist_io(stuck_together):
    """StretchIO with the driver faked at _execute: a goal for several wrist joints times out with
    the pitch left where it was when stuck_together; one joint at a time each goal works."""
    pytest.importorskip("rclpy")
    from stretch_fold.robot_io import StretchIO
    io = object.__new__(StretchIO)
    io.log = types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
    io.events, io.goals = [], []
    io.ev = lambda kind, **d: io.events.append(kind)
    io.fjt = types.SimpleNamespace(wait_for_server=lambda timeout_sec: True)
    io.q = {"joint_wrist_pitch": 0.0, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0}
    io.joint = lambda name: io.q[name]
    io.wait_settled = lambda **kw: True

    def execute(goal):
        j = dict(zip(goal.trajectory.joint_names, goal.trajectory.points[0].positions))
        io.goals.append(j)
        if len(j) > 1 and stuck_together:
            io.q.update({k: v for k, v in j.items() if k != "joint_wrist_pitch"})
            return (False, 6, -4, "Time to execute the current goal point exceeded the default_goal_timeout", 10.0)
        if "joint_wrist_pitch" in j and stuck_together == "always":
            return (False, 6, -4, "Time to execute the current goal point exceeded the default_goal_timeout", 10.0)
        io.q.update(j)
        return (True, 4, 0, "", 1.0)
    io._execute = execute
    return io


def test_a_timed_out_wrist_goal_is_finished_one_joint_at_a_time():
    io = _wrist_io(stuck_together=True)
    io.send({"joint_wrist_pitch": -1.57, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0})
    assert io.q["joint_wrist_pitch"] == pytest.approx(-1.57)
    assert io.goals[1:] == [{"joint_wrist_pitch": pytest.approx(-1.57)}]  # only the joint left off target
    assert "cmd_split" in io.events


def test_a_wrist_joint_that_stays_blocked_still_stops_the_run():
    from stretch_fold.errors import MotionError
    io = _wrist_io(stuck_together="always")
    with pytest.raises(MotionError, match="error_code=-4"):
        io.send({"joint_wrist_pitch": -1.57, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0})


# ---- 2. a stance correction from too near the cloth (run 132405: 30 cm off, never driven)

def test_a_correction_may_start_nearer_the_cloth_than_the_margin_but_not_get_nearer():
    cloud = np.c_[np.linspace(-0.5, 0.5, 101), np.full(101, -0.20)]  # a hem 20 cm out on the arm side
    half, turn, margin = 0.18, 0.30, 0.05  # base side 2 cm from it: inside the margin
    away = (0.25, 0.15)  # along and away from the cloth
    closer = (0.25, -0.01)
    assert G.route_problems(cloud, (0, 0), [], away, half, turn, margin)  # the old check: refused
    assert G.route_problems(cloud, (0, 0), [], away, half, turn, margin, from_start=True) == []
    assert G.route_problems(cloud, (0, 0), [], closer, half, turn, margin, from_start=True)
    far = (0.25, 0.30)  # from well clear of the cloth the margin holds as before
    assert G.route_problems(cloud, (0, 0.10), [], far, half, turn, margin, from_start=True) == []


# ---- 3. a stance whose far grasp a slide brings into reach (run 132405: 1.7 cm past)

def test_a_stance_whose_far_grasp_slides_into_reach_has_no_miss():
    t, _ = _task()
    k, pose = 3, t.side["pose"]  # the right hem corner, from the side stance
    st = t.steps[k]
    d = -G.to_frame(np.array([st["grasp"], G.target_for(st["grasp"], t.folds[st["fold"]])]), pose)[:, 1]
    t.spans = lambda: [(0.0, float(d.max()) - 0.017)]  # the grasp 1.7 cm past the far reach
    assert t.stance_reach_misses(pose, [k]) == []
    t.SLIDE_MAX = 0.01  # a slide too short to reach it: still a miss, past the far reach
    (label, too_far, gap), = t.stance_reach_misses(pose, [k])
    assert too_far and gap == pytest.approx(0.017, abs=1e-6)


def test_the_slide_goes_toward_the_base_whatever_its_heading():
    t, io = _task()
    t.side["done"] = True
    k = 3
    g0 = np.array(t.steps[k]["grasp"], float)
    yaw = np.pi / 2  # base turned: its +y is the plan frame's -x
    io.base_xy_yaw = lambda: np.array([0.0, 0.0, yaw])
    t.step_pitches = lambda g, tgt: (0.0, 0.0) if g[0] <= g0[0] - 0.035 else None
    g = t.slide_into_reach(k, g0)
    assert g is not None and g0[0] - g[0] == pytest.approx(0.04, abs=1e-9) and g[1] == pytest.approx(g0[1])
