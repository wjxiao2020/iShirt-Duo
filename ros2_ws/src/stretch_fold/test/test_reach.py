"""Wrist pitch per step: pointing down where it reaches, reach_pitch beyond, and a wrist turn in the
air for a fold deeper than one pitch's band. Fake arm, no driver."""

import types

import numpy as np
import pytest

pytest.importorskip("rclpy")
from stretch_fold.arm import PITCH_DOWN  # noqa: E402
from stretch_fold.errors import MotionError, Unreachable  # noqa: E402
from stretch_fold.task import FoldTask  # noqa: E402

DOWN, FWD = PITCH_DOWN, -1.05
# Grasp-centre reach out from the base centre (-y), as measured on stretch-se3-3134.
BANDS = {DOWN: (0.115, 0.635), FWD: (0.248, 0.768)}
RISE = 0.122  # grasp centre rises this much going from pointing down to FWD at the same lift


class Arm:
    """Gantry stand-in: the grasp centre moves where it is sent; reach is the pitch's y band."""

    def __init__(self):
        self.p, self.pitch, self.log = np.array([0.0, -0.3, 0.3]), DOWN, []

    def reachable(self, p, pitch=None, margin=0.0):
        lo, hi = BANDS[self.pitch if pitch is None else pitch]
        return lo - margin <= -p[1] <= hi + margin

    def set_pitch(self, pitch):
        if pitch != self.pitch:
            self.p[2] = 0.98
            self.turn_wrist(pitch)

    def turn_wrist(self, pitch):
        self.p[2] += RISE if pitch == FWD else -RISE
        self.log.append(("turn", pitch, float(self.p[2])))
        self.pitch = pitch

    def move_to(self, p, **kw):
        if not self.reachable(p, margin=0.01):
            raise Unreachable(f"{p} at pitch {self.pitch}")
        self.p = np.asarray(p, float).copy()
        self.log.append(("move", self.pitch, float(p[1])))
        return 0.0

    def lower_to(self, z, **kw):
        self.p[2] = z
        return "reached"

    def glide_to(self, p):
        self.move_to(p)

    def grasp_point(self):
        return self.p.copy()

    def base_xy_yaw(self):
        return np.zeros(3)

    def hold_heading(self):
        pass

    def gripper(self, closed):
        self.log.append(("grip", closed))

    def roll_jaws(self, close_dir):
        self.log.append(("roll", close_dir))
        return 0.0


def _task(pitches=(DOWN, FWD)):
    io = Arm()
    t = types.SimpleNamespace(
        io=io, pitches=list(pitches), table_z=0.015, hover_floor=0.06, layer_t=0.002, grasp_dz=0.0, overshoot=0.02,
        place_height=0.025, lift_frac=0.55, pickup_lift=0.02, lay_height_ratio=0.3, grasp_check="none", grid=(None, None, 0.005),
        executed=[], t0=0.0, log=types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None), events=[],
        PITCH_TURN_Z=FoldTask.PITCH_TURN_Z, PLACE_SHORT_MAX=FoldTask.PLACE_SHORT_MAX,
        REACH_STEP=FoldTask.REACH_STEP)
    t.ev = lambda kind, **d: t.events.append((kind, d))
    t._cloud = lambda: np.zeros((0, 2))
    t.record_gripper_frame = lambda *a: None
    t.vision_reference = lambda *a: None
    t.base_keepout = lambda: 0.0
    for name in ("_reaches", "_out", "pitch_for", "step_pitches", "grasp_z", "place_goal"):
        setattr(t, name, getattr(FoldTask, name).__get__(t))
    return t


@pytest.mark.parametrize("grasp_y, place_y, want", [
    (-0.30, -0.30, (DOWN, DOWN)),  # hem corner: wrist down
    (-0.72, -0.72, (FWD, FWD)),  # shoulder past the wrist-down reach
    (-0.25, -0.75, (FWD, FWD)),  # hem up to the shoulders, inside the forward band
    (-0.20, -0.75, (DOWN, FWD)),  # hem up to the shoulders: deeper than one band
    (-0.75, -0.20, (FWD, DOWN)),  # top down to the hem
    (-0.82, -0.82, None),  # past every pitch
])
def test_step_pitches(grasp_y, place_y, want):
    assert _task().step_pitches(np.array([0.0, grasp_y]), np.array([0.1, place_y])) == want


def test_reach_pitch_off_keeps_wrist_down_only():
    assert _task(pitches=(DOWN,)).step_pitches(np.array([0.0, -0.72]), np.array([0.1, -0.72])) is None


def test_fold_across_the_shirt_turns_the_wrist_in_the_air():
    t = _task()
    FoldTask.pick_place(t, np.array([0.0, -0.20]), np.array([0.0, -0.75]), "7/7 hem up")
    turns = [e for e in t.io.log if e[0] == "turn"]
    assert len(turns) == 1 and turns[0][1] == FWD
    # Turned with the gripper well above the surface, before any move that needs the forward pitch.
    assert turns[0][2] >= t.table_z + t.PITCH_TURN_Z
    i_turn = t.io.log.index(turns[0])
    assert all(e[1] == DOWN for e in t.io.log[:i_turn] if e[0] == "move")
    assert all(e[1] == FWD for e in t.io.log[i_turn:] if e[0] == "move")
    assert t.io.log[-1] == ("grip", False)


def test_step_within_one_band_never_turns_mid_carry():
    t = _task()
    t.io.pitch = FWD
    FoldTask.pick_place(t, np.array([0.0, -0.30]), np.array([0.25, -0.30]), "5/7 hem corner")
    turns = [e for e in t.io.log if e[0] == "turn"]
    assert turns == [("turn", DOWN, pytest.approx(0.98 - RISE))]  # set_pitch at the top, before the grasp
    assert t.io.log.index(turns[0]) < t.io.log.index(("grip", True))


def test_overshoot_past_reach_places_at_the_limit_without_dropping():
    """Run 141120: the target was in reach, the 2 cm overshoot past it was not; the glide raised
    mid-carry and the gripper opened in the air. Now the place stops at the reach limit."""
    t = _task(pitches=(DOWN,))
    hi = BANDS[DOWN][1]
    FoldTask.pick_place(t, np.array([0.0, -0.40]), np.array([0.0, -(hi - 0.005)]), "1/8 sleeve")
    moves = [e for e in t.io.log if e[0] == "move"]
    assert all(-y <= hi + 1e-9 for _, _, y in moves)
    assert -moves[-1][2] >= hi - t.REACH_STEP  # as far as it reaches, not short
    assert any(k == "place_clipped" for k, _ in t.events)
    assert t.io.log[-1] == ("grip", False)


def test_place_far_past_reach_refuses_before_grasping():
    t = _task(pitches=(DOWN,))
    t.step_pitches = lambda g, p: (DOWN, DOWN)  # planned with a stale base pose
    hi = BANDS[DOWN][1]
    with pytest.raises(Unreachable):
        FoldTask.pick_place(t, np.array([0.0, -0.40]), np.array([0.0, -(hi + 0.10)]), "4/8 far corner")
    assert ("grip", True) not in t.io.log


def test_failed_carry_lowers_before_letting_go():
    t = _task(pitches=(DOWN,))
    moves = []

    def stall(p, **kw):
        moves.append(p)
        if len(moves) > 1:
            raise MotionError("base stalled")
        t.io.p = np.asarray(p, float).copy()
    t.io.move_to = stall
    with pytest.raises(MotionError):
        FoldTask.pick_place(t, np.array([0.0, -0.30]), np.array([0.0, -0.50]), "1/8 sleeve")
    assert t.io.log[-1] == ("grip", False)
    assert t.io.p[2] == pytest.approx(t.table_z + t.place_height)  # put down, then released


def _gantry(off_y=-0.115, off_z=-0.142, ext=0.30, lift=0.40):
    """StretchIO with the gantry model at one wrist pitch (base frame = plan frame, no TF)."""
    from stretch_fold.robot_io import StretchIO
    io = object.__new__(StretchIO)
    io.pitch, io.offs, io.ext_max, io.lift_range = DOWN, {DOWN: np.array([0.0, off_y, off_z])}, 0.52, (0.1, 1.09)
    io._base_frame = lambda p: np.asarray(p, float)
    io.base_xy_yaw = lambda: np.zeros(3)
    q = {"wrist_extension": ext, "joint_lift": lift}
    io.joint = lambda name: q[name]
    io.sent = []
    io.send = lambda joints, **kw: io.sent.append(joints)
    return io


def test_one_margin_for_planning_and_the_retract_zone_is_out():
    from stretch_fold.arm import EXT_MIN, REACH_MARGIN
    io = _gantry()
    near, far = 0.115 + EXT_MIN + REACH_MARGIN, 0.115 + 0.52 - REACH_MARGIN
    assert io.reachable(np.array([0.0, -(near + 0.001), 0.004]))
    assert not io.reachable(np.array([0.0, -(near - 0.001), 0.004]))
    assert not io.reachable(np.array([0.0, -0.177, 0.004]))  # step 6/6's place point: ext 0.062
    assert io.reachable(np.array([0.0, -(far - 0.001), 0.004]))
    assert not io.reachable(np.array([0.0, -(far + 0.001), 0.004]))


def test_reach_is_tested_at_the_grasp_height_against_the_lift_limit():
    # A forward pitch raises the grasp centre ~12 cm: with the lift at its low limit it may not get
    # down to the floor at all, though 3 cm up it would.
    io = _gantry(off_z=-0.07)
    assert io.reachable(np.array([0.0, -0.40, 0.03]))
    assert not io.reachable(np.array([0.0, -0.40, 0.004]))
    t = _task(pitches=(DOWN,))
    t.io = io
    assert not t._reaches(np.array([0.0, -0.40]), DOWN)  # FoldTask asks at grasp height


def test_moves_past_the_limits_raise_instead_of_clipping():
    io = _gantry()
    with pytest.raises(Unreachable):  # 5 mm past full extension (it used to clip within 1 cm)
        io.move_to(np.array([0.0, -(0.115 + 0.525), 0.30]))
    with pytest.raises(Unreachable):  # inside the retract-contact zone
        io.move_to(np.array([0.0, -(0.115 + 0.02), 0.30]))
    with pytest.raises(Unreachable):
        io.glide_plan(np.array([0.0, -(0.115 + 0.525), 0.30]))
    assert io.sent == []


def test_place_goal_stays_off_the_base():
    # F4: a flap laid nearer the base than its side + base_cloth_clearance lands against it.
    t = _task(pitches=(DOWN,))
    t.base_keepout = lambda: 0.26
    goal = t.place_goal(np.array([0.0, -0.40]), np.array([0.0, -0.27]), np.array([0.0, -0.25]), DOWN, 0.03)
    assert goal is not None and -goal[1] >= 0.26 - 1e-9
    assert t.place_goal(np.array([0.0, -0.40]), np.array([0.0, -0.18]), np.array([0.0, -0.16]), DOWN, 0.03) is None
    assert not t._reaches(np.array([0.0, -0.20]), DOWN) and t._reaches(np.array([0.0, -0.30]), DOWN)
