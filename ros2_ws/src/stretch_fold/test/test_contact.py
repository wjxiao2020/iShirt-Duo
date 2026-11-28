"""Lift contact handling, touch-down, pinch calibration: robot-independent behaviour without a driver.

The driver is faked at StretchIO._execute (one goal -> ok/status/error_code/error_string/seconds),
with the joint failure patterns seen on the robot (runs 20261124-154843 ... -164135).
"""

import types

import numpy as np
import pytest

fold_node = pytest.importorskip("stretch_fold.fold_node")

CONTACT = (False, 6, 100, "joint_lift contact detected.", 0.02)
OK = (True, 4, 0, "", 1.0)
MODEL_OFF = 0.142  # grasp-centre z = lift - MODEL_OFF (what the URDF said on stretch-se3-3134)


class Lift:
    """Lift joint that stops at `stop` (a bin at the foot of the mast) and reports contact there."""

    def __init__(self, q=0.98, stop=None, dt=0.5):
        self.q, self.stop, self.dt, self.goals = q, stop, dt, []

    def execute(self, goal):
        target = dict(zip(goal.trajectory.joint_names, goal.trajectory.points[0].positions)).get("joint_lift")
        self.goals.append(target)
        if target is None:
            return OK
        if self.stop is not None and target < self.stop - 1e-9:
            self.q = self.stop
            return (False, 6, 100, "joint_lift contact detected.", self.dt)
        self.q = target
        return OK


def _io(lift, responses=None):
    io = object.__new__(fold_node.StretchIO)
    io.log = types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
    io.events = []
    io.ev = lambda kind, **d: io.events.append(kind)
    io.fjt = types.SimpleNamespace(wait_for_server=lambda timeout_sec: True)
    io.lift_range = (0.1, 1.09)
    io.joint = lambda name: lift.q
    io.grasp_point = lambda: np.array([0.0, -0.3, lift.q - MODEL_OFF])
    io.wait_settled = lambda **kw: True
    io.work_pose = lambda: setattr(lift, "q", 0.98)
    if responses is None:
        io._execute = lift.execute
    else:
        it = iter(responses)
        io._execute = lambda goal: (lift.goals.append(goal), next(it))[1]
    return io


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(fold_node.time, "sleep", lambda s: None)


def test_contact_joint_parses_driver_message():
    assert fold_node.contact_joint(100, "joint_lift contact detected.") == "joint_lift"
    assert fold_node.contact_joint(100, "wrist_extension contact detected.") == "wrist_extension"
    assert fold_node.contact_joint(-4, "Time to execute ... exceeded") is None


def test_stale_flag_on_raise_is_resent():
    # 155633: the first raise of a run failed in 0.02 s with the lift unmoved; the re-send worked.
    lift = Lift(q=0.142)
    io = _io(lift, [CONTACT, CONTACT, OK])
    io.send({"joint_lift": 0.98})
    assert len(lift.goals) == 3 and io.events.count("contact_retry") == 2


def test_stale_flag_on_raise_gives_up_after_retries():
    lift = Lift(q=0.142)
    io = _io(lift, [CONTACT] * 10)
    with pytest.raises(fold_node.Contact) as e:
        io.send({"joint_lift": 0.98})
    assert e.value.joint == "joint_lift"
    assert len(lift.goals) == 1 + fold_node.StretchIO.CONTACT_RETRIES_UP


def test_real_contact_going_down_raises_without_retry():
    # 154843: lowering to the grasp, the lift moved for 0.49 s and stopped on the bin/carpet.
    lift = Lift(q=0.24, stop=0.158, dt=0.49)
    io = _io(lift)
    with pytest.raises(fold_node.Contact):
        io.send({"joint_lift": 0.142})
    assert len(lift.goals) == 1


def test_instant_contact_going_down_retries_once():
    lift = Lift(q=0.158)
    io = _io(lift, [CONTACT] * 5)
    with pytest.raises(fold_node.Contact):
        io.send({"joint_lift": 0.142})
    assert len(lift.goals) == 1 + fold_node.StretchIO.CONTACT_RETRIES_DOWN


def test_timeout_is_not_a_contact():
    io = _io(Lift(), [(False, 6, -4, "exceeded the default_goal_timeout", 10.0)])
    with pytest.raises(fold_node.MotionError) as e:
        io.send({"joint_lift": 0.5})
    assert not isinstance(e.value, fold_node.Contact)


def test_grasp_descent_stops_on_contact_instead_of_failing():
    lift = Lift(q=0.24, stop=0.158)
    io = _io(lift)
    assert io.lower_to(0.0, allow_contact=True) == "contact"
    assert lift.q == pytest.approx(0.158)
    with pytest.raises(fold_node.Contact):
        _io(Lift(q=0.24, stop=0.158)).lower_to(0.0)


def test_lower_to_stops_at_lift_limit():
    lift = Lift(q=0.24)
    io = _io(lift)
    io.lift_range = (0.160, 1.09)
    assert io.lower_to(0.0) == "limit"
    assert lift.q == pytest.approx(0.160)
    assert lift.goals == [pytest.approx(0.160)]  # no repeated goals at the limit


def test_touch_down_finds_the_bin_and_raises_lift_limit():
    # stretch-se3-3134 with the bin on: model floor at lift 0.142, arm stops at ~0.158.
    lift = Lift(stop=0.158)
    io = _io(lift)
    r = io.touch_down(floor_z=0.0)
    assert r["contact"] and r["stop"] == "contact"
    assert r["model_lift"] == pytest.approx(0.142)
    assert r["lift"] == pytest.approx(0.158)
    assert r["z"] == pytest.approx(0.016)
    assert io.lift_range[0] == pytest.approx(0.160)
    assert lift.q == pytest.approx(0.98)  # back in the work pose


def test_touch_down_stop_above_start_height():
    lift = Lift(stop=0.25)  # something tall under the arm: stops on the first (fast) move
    io = _io(lift)
    r = io.touch_down(floor_z=0.0)
    assert r["contact"] and r["lift"] == pytest.approx(0.25) and r["steps"] == 0


def test_touch_down_without_a_stop_keeps_limits():
    io = _io(Lift())
    r = io.touch_down(floor_z=0.0)
    assert not r["contact"] and io.lift_range == (0.1, 1.09)
    assert r["lift"] == pytest.approx(0.142 - 0.04)


GRID = ((-0.8, 0.8), (-1.2, 0.0), 0.003)


def _pinch_task(pinch_reading=-0.2839, fail=None, margin=0.005, reach_y=-0.62):
    """FoldTask stand-in for CalibratePinch: a 50 x 60 cm shirt body from y -0.40 (hem) to -1.00;
    the arm reaches out to y = reach_y."""
    bev = np.zeros((400, 534), bool)
    bev[67:267, 183:350] = True  # rows y -1.0 .. -0.4, cols x -0.25 .. +0.25
    calls = []

    def lower_to(z, **kw):
        calls.append(("lower_to", round(z, 4)))
        if fail and ("gripper", True) in calls:  # fail the lift with the cloth pinched
            raise fold_node.Contact("goal ended status=6 error_code=100", "wrist_extension")
        return "reached"

    io = types.SimpleNamespace(
        hold_heading=lambda: None, move_to=lambda p, **kw: calls.append(("move_to", tuple(np.round(p, 3)))),
        lower_to=lower_to, gripper=lambda closed: calls.append(("gripper", closed)),
        gripper_pos=lambda: pinch_reading,
        reachable=lambda p, margin=0.0: p[1] >= reach_y - margin)
    t = types.SimpleNamespace(
        pinch_calibration=True, grasp_check="gripper_pos", grip_empty=-0.2936, bev0=bev, grid=GRID,
        pinch_inset=0.04, pinch_margin_frac=0.5, pinch_min_delta=0.002, grasp_held_margin=margin,
        table_z=0.0, reach_z_min=0.018, layer_t=0.002, grasp_dz=-0.004, grasp_check_lift=0.03, io=io,
        view=types.SimpleNamespace(step="", grasp=None, place=None),
        log=types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None), events=[], calls=calls)
    t.ev = lambda kind, **d: t.events.append((kind, d))
    t.grasp_z = lambda n: fold_node.FoldTask.grasp_z(t, n)
    t.pinch_point = lambda: fold_node.FoldTask.pinch_point(t)
    return t


def test_pinch_point_is_deep_inside_the_cloth_and_reachable():
    t = _pinch_task()
    xy = fold_node.FoldTask.pinch_point(t)
    assert xy[1] >= -0.62 + 0.02  # within reach, with the 2 cm margin
    assert -0.25 + 0.04 <= xy[0] <= 0.25 - 0.04 and xy[1] <= -0.40 - 0.04  # >= 4 cm inside the outline
    t.io.reachable = lambda p, margin=0.0: False
    assert fold_node.FoldTask.pinch_point(t) is None


def test_self_pinch_sets_margin_from_the_cloth():
    t = _pinch_task(pinch_reading=-0.2839)  # one layer of the white tee (run 160314)
    fold_node.FoldTask.calibrate_pinch(t)
    assert t.grasp_held_margin == pytest.approx(0.5 * 0.0097)
    # pinch at the touch-down height, lift 3 cm to read, lay it back, open, back to hover
    assert [c for c in t.calls if c[0] == "lower_to"] == [("lower_to", 0.018), ("lower_to", 0.048),
                                                           ("lower_to", 0.022), ("lower_to", 0.1)]
    assert [c for c in t.calls if c[0] == "gripper"] == [("gripper", True), ("gripper", False)]
    t.io.gripper_pos = lambda: -0.2839  # a later grasp reading the same now counts as held
    assert fold_node.FoldTask.holding(t) is True


def test_self_pinch_reading_like_empty_keeps_param_margin():
    t = _pinch_task(pinch_reading=-0.2932)
    fold_node.FoldTask.calibrate_pinch(t)
    assert t.grasp_held_margin == 0.005 and t.events[-1][1]["source"].startswith("param")


def test_self_pinch_motion_failure_opens_gripper_and_keeps_going():
    t = _pinch_task(fail=True)
    assert fold_node.FoldTask.calibrate_pinch(t) is True
    assert t.grasp_held_margin == 0.005
    assert ("gripper", False) in t.calls  # never left closed on the shirt


def test_grasp_height_never_below_touch_down():
    t = types.SimpleNamespace(table_z=0.0, layer_t=0.002, grasp_dz=-0.004, reach_z_min=None)
    assert fold_node.FoldTask.grasp_z(t, 1) == pytest.approx(0.0)
    t.reach_z_min = 0.018
    assert fold_node.FoldTask.grasp_z(t, 1) == pytest.approx(0.018)
    assert fold_node.FoldTask.grasp_z(t, 12) == pytest.approx(0.022)  # thick stack: model wins
