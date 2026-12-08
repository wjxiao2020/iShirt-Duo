"""F1: the jaws close across the edge on every step: close_dir from the plan, the wrist roll that
gives it at each stance heading, and when the roll is sent (before the descent, 0 for looks)."""

import math
import types

import numpy as np
import pytest

from stretch_fold import geometry as G

W, H, COLLAR_Y = 0.50, 0.55, -0.20


def landmarks():
    hem_y = COLLAR_Y - H
    return {"hem_left": [-W / 2, hem_y], "hem_right": [W / 2, hem_y],
            "shoulder_left": [-W / 2 + 0.03, COLLAR_Y], "shoulder_right": [W / 2 - 0.03, COLLAR_Y],
            "armpit_left": [-W / 2, COLLAR_Y - 0.16], "armpit_right": [W / 2, COLLAR_Y - 0.16],
            "sleeve_left_end": [-W / 2 - 0.16, COLLAR_Y - 0.09], "sleeve_right_end": [W / 2 + 0.16, COLLAR_Y - 0.09]}


def _edge(k):
    """Unit tangent of the cloth edge at step k's anchor (the flat shirt above)."""
    hem = np.array([1.0, 0.0])
    if k in (0, 1):  # the cuff runs across the sleeve, from its top to its underside
        return np.array([0.0, 1.0])
    if k in (2, 3, 4):  # corners: the bisector of hem and side; the tip lies on the hem
        return hem
    return np.array([0.0, 1.0])  # 6/6: the left side edge


def test_every_step_closes_across_its_edge():
    steps, folds = G.plan_triangle(landmarks())
    assert all("close_dir" in st for st in steps)
    for k, st in enumerate(steps):
        cd = np.asarray(st["close_dir"], float)
        assert np.linalg.norm(cd) == pytest.approx(1.0)
        if k in (2, 3):  # hem corners: 45 deg to the hem and to the side, pointing into the cloth
            assert abs(cd @ _edge(k)) == pytest.approx(math.sqrt(0.5), abs=1e-6)
            assert cd[1] > 0 and (cd[0] > 0) == (k == 2)
        else:
            assert abs(cd @ _edge(k)) < 0.15, st["label"]  # sleeves: along the sleeve axis


def test_close_dir_turns_with_the_model():
    pytest.importorskip("rclpy")
    from stretch_fold.task import FoldTask
    t = object.__new__(FoldTask)
    t.landmarks = landmarks()
    t.steps, t.folds = G.plan_triangle(t.landmarks)
    t.flat_pts, t.grid, t.out = np.zeros((1, 2)), ((-0.8, 0.8), (-1.2, 0.0), 0.01), None
    before = [np.asarray(st["close_dir"], float) for st in t.steps]
    a = math.radians(90)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    t.transform_model(lambda xy: xy @ R.T + [0.3, -0.1])
    for b, st in zip(before, t.steps):
        assert st["close_dir"] == pytest.approx(R @ b, abs=1e-9)


pytest.importorskip("rclpy")
from stretch_fold.arm import PITCH_DOWN  # noqa: E402
from stretch_fold.robot_io import StretchIO  # noqa: E402


def _io(yaw=0.0, jaw0=0.3, sign=-1.0):
    io = object.__new__(StretchIO)
    io.jaw0, io.roll_sign, io.roll, io.pitch = jaw0, sign, 0.0, PITCH_DOWN
    io.base_xy_yaw = lambda: np.array([0.0, 0.0, yaw])
    io.log = types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
    io.ev = lambda kind, **d: None
    io.sent = []
    io.send = lambda joints, **kw: io.sent.append(dict(joints))
    return io


def _jaws(io, r, yaw):
    """Plan-frame jaw direction for roll r with the base at yaw."""
    a = io.jaw0 + io.roll_sign * r + yaw
    return np.array([math.cos(a), math.sin(a)])


# Base headings: the front stance (parked), beyond the hem (G.bottom_stance: driving along -x) and
# the shirt's side (G.side_stance: driving along +y).
HEADINGS = {"front": 0.0, "bottom": math.pi, "side": math.pi / 2}


@pytest.mark.parametrize("stance", sorted(HEADINGS))
def test_roll_puts_the_jaws_along_close_dir_at_every_stance(stance):
    yaw = HEADINGS[stance]
    steps, _ = G.plan_triangle(landmarks())
    for jaw0, sign in ((0.0, 1.0), (0.3, -1.0), (-1.4, 1.0)):
        io = _io(yaw, jaw0, sign)
        for st in steps:
            r = io.jaw_roll(st["close_dir"])
            assert -math.pi / 2 < r <= math.pi / 2 + 1e-12
            cross = float(np.cross(_jaws(io, r, yaw), st["close_dir"]))
            assert abs(cross) < 1e-9, (stance, st["label"])  # parallel (either way round)


def test_unmeasured_roll_stays_zero():
    io = _io(jaw0=None)
    assert io.jaw_roll(np.array([0.0, 1.0])) == 0.0
    assert io.roll_jaws(np.array([0.0, 1.0])) == 0.0 and io.sent == []


def test_forward_pitch_limits_the_roll():
    io = _io(jaw0=0.0, sign=1.0)
    io.pitch = -1.05
    r = io.roll_jaws(np.array([0.0, 1.0]))  # 90 deg wanted
    assert abs(r) == pytest.approx(io.jaw_roll_max_forward)
    assert io.sent == [{"joint_wrist_roll": pytest.approx(r)}] and io.roll == pytest.approx(r)


def test_wrist_goals_carry_the_roll():
    io = _io()
    io.roll = 0.7
    io.offs = {}
    io.calibrate = lambda: io.offs.__setitem__(io.pitch, np.zeros(3))
    io.turn_wrist(PITCH_DOWN)
    assert io.sent[-1]["joint_wrist_roll"] == 0.7


class Fingers:
    """TF stand-in for measure_jaw: fingers 4 cm either side of the grasp centre, turned by the roll."""

    def __init__(self, io, jaw0, sign, wobble=0.0):
        self.io, self.jaw0, self.sign, self.wobble = io, jaw0, sign, wobble

    def lookup(self, target, source, **kw):
        a = self.jaw0 + self.sign * self.io.roll
        c = np.array([0.0, -0.4, 0.2]) + self.wobble * np.array([math.sin(self.io.roll), 0.0, 0.0])
        d = 0.04 * np.array([math.cos(a), math.sin(a), 0.0])
        return np.eye(3), {"link_gripper_fingertip_left": c - d, "link_gripper_fingertip_right": c + d}.get(source, c)


def _measure(jaw0, sign, wobble=0.0):
    io = _io(jaw0=None)
    io.base_frame, io.grasp_frame = "base_link", "link_grasp_center"
    io.send = lambda joints, **kw: io.sent.append(dict(joints))
    io.lookup = Fingers(io, jaw0, sign, wobble).lookup
    return io, io.measure_jaw()


def test_start_up_check_measures_the_jaws_and_the_roll_sign():
    io, a0 = _measure(0.2, -1.0)
    assert a0 == pytest.approx(0.2) and io.roll_sign == -1.0 and io.roll == 0.0
    assert [g["joint_wrist_roll"] for g in io.sent] == pytest.approx([0.0, math.pi / 2, -math.pi / 2, 0.0])


def test_start_up_check_keeps_roll_zero_when_the_grasp_centre_moves():
    io, a0 = _measure(0.2, 1.0, wobble=0.02)
    assert a0 is None and io.jaw0 is None
    assert io.jaw_roll(np.array([0.0, 1.0])) == 0.0


def test_roll_is_sent_at_hover_before_the_descent_and_reset_for_looks():
    from stretch_fold.task import FoldTask
    from test_reach import _task
    t = _task(pitches=(PITCH_DOWN,))
    log = t.io.log
    t.io.lower_to = lambda z, **kw: (log.append(("lower", z)), t.io.p.__setitem__(2, z))[1] or "reached"
    FoldTask.pick_place(t, np.array([0.0, -0.30]), np.array([0.0, -0.45]), "1/6 sleeve",
                        close_dir=np.array([0.0, 1.0]))
    i_roll = [i for i, e in enumerate(log) if e[0] == "roll"]
    z_grasp = t.grasp_z(1)
    i_down = [i for i, e in enumerate(log) if e[0] == "lower" and e[1] == pytest.approx(z_grasp)]
    assert i_roll and i_down and i_roll[0] < i_down[0] < log.index(("grip", True))
    assert log[i_roll[0]][1] == pytest.approx([0.0, 1.0])
    # Looks turn it back to 0 (and say so: later wrist goals send self.roll).
    io = _io()
    io.roll, io.look_lift, io.look_yaw, io.clear_lift = 0.8, 0.2, 1.57, 0.35
    q = {"joint_lift": 0.3}
    io.joint = lambda n: q.get(n, 0.0)
    io._raise_clear = lambda z=0.98: None
    io.move_base_to_x = lambda x: None
    io.calibrate = lambda: None
    io.aim_head(0.0, -1.57, -1.0)
    assert io.sent[0]["joint_wrist_roll"] == 0.0 and io.roll == 0.0
    io.roll = 0.8
    io.after_look()
    assert io.sent[-1]["joint_wrist_roll"] == 0.0 and io.roll == 0.0
