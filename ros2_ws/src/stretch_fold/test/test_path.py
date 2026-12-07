"""traj:=path: a pick-place as a few multi-point goals, no stop-and-settle between moves. Fake gantry, no driver."""

import types

import numpy as np
import pytest

fold_node = pytest.importorskip("stretch_fold.fold_node")
SIO, FT = fold_node.StretchIO, fold_node.FoldTask
OFF_Y, OFF_Z = 0.10, -0.30  # fake gantry: ext = -y - OFF_Y, lift = z - OFF_Z, base move = x - base x


class Gantry:
    """The StretchIO path methods on a gantry whose grasp centre lands exactly where it is sent."""

    ARM_MIN, ext_max, lift_range = SIO.ARM_MIN, 0.52, (0.0, 1.1)
    GLIDE_MAX_S, BASE_CHUNK, PATH_MIN_SPEED, PATH_MIN_S = SIO.GLIDE_MAX_S, SIO.BASE_CHUNK, SIO.PATH_MIN_SPEED, SIO.PATH_MIN_S
    CARRY_SPEED, SLOW_SPEED, SLOW_ZONE = SIO.CARRY_SPEED, SIO.SLOW_SPEED, SIO.SLOW_ZONE
    STALE_CONTACT_S, CONTACT_RETRY_JOINTS, BASE_KEEP_M = SIO.STALE_CONTACT_S, SIO.CONTACT_RETRY_JOINTS, SIO.BASE_KEEP_M
    path_plan, send_path, follow = SIO.path_plan, SIO.send_path, SIO.follow

    def __init__(self):
        self.bx, self.q = 0.0, {"wrist_extension": 0.2, "joint_lift": 0.2}
        self.pitch, self.goals, self.log_, self.events, self.fail = fold_node.PITCH_DOWN, [], [], [], []
        self.log = types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
        self.ev = lambda kind, **d: self.events.append((kind, d))
        self.fjt = types.SimpleNamespace(wait_for_server=lambda timeout_sec: True)

    def ik(self, p, pitch=None):
        return p[0] - self.bx, -p[1] - OFF_Y, p[2] - OFF_Z

    def joint(self, name):
        return self.q[name]

    _joint_now = joint

    def lift_lo(self, pitch=None):
        return self.lift_range[0]

    def base_speed(self):
        return 0.08

    def grasp_point(self):
        return np.array([self.bx, -(self.q["wrist_extension"] + OFF_Y), self.q["joint_lift"] + OFF_Z])

    def base_xy_yaw(self):
        return np.array([self.bx, 0.0, 0.0])

    def _execute(self, goal):
        names = goal.trajectory.joint_names
        self.goals.append(goal)
        for i, pt in enumerate(goal.trajectory.points):
            for n, v in zip(names, pt.positions):
                if n == "translate_mobile_base":
                    self.bx += v
                else:
                    self.q[n] = v
            if self.fail and self.fail[0][0] == len(self.goals) and self.fail[0][1] == i:
                _, _, code, err, *status = self.fail.pop(0)
                return False, (status or [4])[0], code, err, 1.0
        return True, 4, 0, "", 1.0

    # What the path pick-place calls besides follow
    def set_pitch(self, pitch):
        self.log_.append(("pitch", pitch))

    def set_roll(self, roll):
        self.log_.append(("roll", roll))

    def hold_heading(self):
        self.log_.append(("heading",))

    def move_to(self, p, **kw):
        self.log_.append(("move_to", np.round(p, 3).tolist()))
        dx, ext, lift = self.ik(p)
        self.bx, self.q["wrist_extension"], self.q["joint_lift"] = self.bx + dx, ext, lift

    def lower_to(self, z, **kw):
        self.log_.append(("lower_to", z))
        self.q["joint_lift"] = z - OFF_Z
        return "reached"

    def gripper(self, closed, settle=True):
        self.log_.append(("grip", closed, settle))


def test_a_carry_is_one_goal_whose_joints_finish_together():
    io = Gantry()
    start = io.grasp_point()
    plan = io.path_plan([(start + [0.30, -0.10, 0.08], 0.08), (start + [0.60, -0.20, 0.0], 0.08)])
    assert all(sec <= io.GLIDE_MAX_S + 1e-9 for _, _, sec in plan)
    assert all(abs(j["translate_mobile_base"]) <= io.BASE_CHUNK + 1e-9 for j, _, _ in plan)
    assert sum(j["translate_mobile_base"] for j, _, _ in plan) == pytest.approx(0.60)  # base moves are relative
    prev = {"wrist_extension": 0.2, "joint_lift": 0.2}
    for joints, speed, sec in plan:
        for k in ("wrist_extension", "joint_lift"):
            d = abs(joints[k] - prev[k])
            if d / sec >= io.PATH_MIN_SPEED:
                assert speed[k] * sec == pytest.approx(d)  # each joint's speed is its share: all end together
            prev[k] = joints[k]
        assert speed["translate_mobile_base"] * sec == pytest.approx(abs(joints["translate_mobile_base"]))
        assert speed["translate_mobile_base"] <= io.base_speed() + 1e-9
    io.send_path(plan)
    assert len(io.goals) == 1 and len(io.goals[0].trajectory.points) == len(plan)
    assert io.grasp_point() == pytest.approx(start + [0.60, -0.20, 0.0])
    t = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in io.goals[0].trajectory.points]
    assert all(b > a for a, b in zip(t, t[1:]))


def test_a_path_with_no_base_move_leaves_the_base_out():
    io = Gantry()
    plan = io.path_plan([(io.grasp_point() + [0.0, -0.05, -0.1], 0.12)])
    assert all("translate_mobile_base" not in j for j, _, _ in plan)


def test_a_path_point_out_of_reach_fails_before_moving():
    io = Gantry()
    with pytest.raises(fold_node.Unreachable):
        io.follow([(io.grasp_point() + [0.0, -0.1, 0.0], 0.1), (np.array([0.0, -0.9, 0.2]), 0.1)])
    assert not io.goals


def _task():
    io = Gantry()
    t = types.SimpleNamespace(io=io, executed=[], t0=0.0, events=[], height_ratio=0.3, lay_height_ratio=0.3,
                              collar_first=False, pickup_lift=0.03, log=io.log,
                              APPROACH_SPEED=FT.APPROACH_SPEED, HOVER_TOL=FT.HOVER_TOL,
                              _path_cut_short=FT._path_cut_short)
    t.ev = lambda kind, **d: t.events.append((kind, d))
    t.vision_reference = t.record_gripper_frame = lambda *a: None
    return t, io


def _pick_place(t, z_grasp=0.02, place_z=0.04, hover=0.075):
    return FT._pick_place_path(t, "2/6 sleeve", "step", np.array([0.05, -0.40]), np.array([0.25, -0.40]),
                               np.array([0.27, -0.40]), fold_node.PITCH_DOWN, z_grasp, place_z, hover)


def test_a_pick_place_is_four_goals_and_no_settle_waits():
    t, io = _task()
    assert _pick_place(t) is True
    # approach, descent, carry + place, up to hover: four goals, the rest of the step is the gripper.
    assert len(io.goals) == 4
    assert [e for e in io.log_ if e[0] in ("move_to", "lower_to")] == []  # landed on target: no corrections
    assert [e for e in io.log_ if e[0] == "grip"] == [("grip", True, False), ("grip", False, False)]
    assert io.grasp_point() == pytest.approx([0.27, -0.40, 0.075], abs=1e-4)  # + the base keep-alive (BASE_KEEP_M)
    approach = io.goals[0].trajectory
    assert len(approach.points) >= 2  # up to hover, then across: never toward the cloth off target
    carry = io.goals[2].trajectory
    lift = carry.joint_names.index("joint_lift")
    zs = [p.positions[lift] + OFF_Z for p in carry.points]
    assert max(zs) > 0.04 + 0.02 and zs[-1] == pytest.approx(0.04)  # up over the fold line, down onto the goal


def test_touching_down_early_on_the_descent_is_the_grasp():
    t, io = _task()
    io.fail = [(2, 1, fold_node.CONTACT_ERROR, "joint_lift contact detected")]
    assert _pick_place(t) is True
    assert ("touchdown_contact" in [k for k, _ in t.events])
    assert dict(t.events)["at_grasp"]["descent"] == "contact"


def test_an_approach_that_lands_off_is_corrected_at_hover():
    t, io = _task()
    real_ik = io.ik
    io.ik = lambda p, pitch=None: (lambda d: (d[0] + 0.01, d[1], d[2]))(real_ik(p))  # base overshoots 1 cm
    ran = []
    io.move_to = lambda p, **kw: ran.append(np.round(p, 3).tolist())
    _pick_place(t)
    assert ran and ran[0] == [0.05, -0.4, 0.075]


def test_a_carry_that_fails_puts_the_cloth_down_before_letting_go():
    t, io = _task()
    io.fail = [(3, 0, fold_node.CONTACT_ERROR, "wrist_extension contact detected")]
    with pytest.raises(fold_node.Contact):
        _pick_place(t)
    grips = [e for e in io.log_ if e[0] in ("lower_to", "grip")]
    assert grips[-2][0] == "lower_to" and grips[-1] == ("grip", False, False)


def test_every_point_of_a_base_path_moves_the_base():
    # stretch_driver drops a base value of 0 from a point and then aborts the goal (KeyError in its
    # feedback): runs 20261207-170459 / -170841 lost the carry's straight-down last point that way.
    io = Gantry()
    start = io.grasp_point()
    plan = io.path_plan([(start + [0.12, 0.0, 0.03], 0.08), (start + [0.24, 0.0, 0.0], 0.08),
                         (start + [0.24, 0.0, -0.03], 0.02)])
    assert all(not np.isclose(j["translate_mobile_base"], 0.0, rtol=1e-5, atol=1e-8) for j, _, _ in plan)
    assert all(abs(j["translate_mobile_base"]) < 0.005 for j, _, _ in plan[-1:])  # inside the driver's "reached"
    assert sum(j["translate_mobile_base"] for j, _, _ in plan) == pytest.approx(0.24, abs=1e-4)


def test_a_carry_the_driver_aborts_is_finished_closed_loop_and_counts():
    t, io = _task()
    io.fail = [(3, 2, 0, "", 6)]  # status 6, error_code 0: what the driver's abort looks like
    assert _pick_place(t) is True
    assert "path_cut_short" in [k for k, _ in t.events]
    moves = [e for e in io.log_ if e[0] in ("move_to", "lower_to", "grip")]
    assert moves[-3:] == [("move_to", [0.27, -0.4, 0.05]), ("lower_to", 0.04), ("grip", False, False)]
    assert dict(t.events)["release"]["goal_err_cm"] == pytest.approx(0.0, abs=0.01)


def test_a_descent_the_driver_aborts_still_reaches_the_grasp():
    t, io = _task()
    io.fail = [(2, 0, 0, "", 6)]
    assert _pick_place(t) is True
    assert ("lower_to", 0.02) in io.log_


def test_a_turned_grip_is_set_before_the_approach():
    t, io = _task()
    FT._pick_place_path(t, "6/6 last", "step", np.array([0.05, -0.40]), np.array([0.25, -0.40]),
                        np.array([0.27, -0.40]), fold_node.PITCH_DOWN, 0.02, 0.04, 0.075, roll=1.5708)
    assert io.log_[:2] == [("pitch", fold_node.PITCH_DOWN), ("roll", 1.5708)]
