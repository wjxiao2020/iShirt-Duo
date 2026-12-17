"""F5: one look per step (Verify looks from the next step's look pose; that frame is its pre-grasp
look; FinalInspect reuses the last one) and no wasted lift trips around a pick-place and its look."""

import types

import numpy as np
import pytest

pytest.importorskip("rclpy")
from stretch_fold import geometry as G  # noqa: E402
from stretch_fold.arm import PITCH_DOWN  # noqa: E402
from stretch_fold.robot_io import StretchIO  # noqa: E402
from stretch_fold.task import FoldTask  # noqa: E402
from test_triangle import GX, GY, RES, _task  # noqa: E402


def _looking_task():
    t, io = _task()
    t.folds_done, t.side = [], None
    t.attempts, t.grasp_failures, t.skipped_steps, t.grasp_miss_m = {}, [], set(), 0.03
    t.view = type("V", (), {})()
    t.log_rows, t.t0, t._save, t.n_obs = [], 0.0, lambda: None, 0
    t.look_from = lambda bx: (bx, -1.5, -0.9)
    seen = []

    def observe(purpose, looks=None, next_look=False):
        seen.append({"purpose": purpose, "looks": looks, "next_look": next_look})
        t.last_look_bx = float(looks[0][0]) if looks else float(t.looks[0][0])
        t.look_base = np.asarray(io.base_xy_yaw(), float)
        return G.raster(t._cloud(), GX, GY, RES)
    t.observe = observe
    t.step_pitches = lambda g, tgt: (PITCH_DOWN, PITCH_DOWN)
    t.pick_place = lambda *a, **k: True
    return t, io, seen


def test_one_look_per_step_verify_is_the_next_pre_grasp_look():
    t, io, seen = _looking_task()
    t.do_step(0)
    assert seen == []  # the first grasp uses Perceive's look
    t.verify(0)
    assert len(seen) == 1 and seen[0]["purpose"] == "verify"
    gx1 = float(t.steps[1]["grasp"][0])
    assert seen[0]["looks"][0][0] == pytest.approx(gx1)  # from the second sleeve's look pose
    t.do_step(1)
    assert len(seen) == 1  # no separate pre-grasp look: Verify's frame, taken from here
    t.verify(1)
    assert len(seen) == 2 and seen[1]["next_look"]  # Reposition follows: it stows the arm itself
    io.move_base_by(0.10)  # the base moved since the look: then the pre-grasp look runs
    t.folds_done = [0]
    t.obs_folds = 1
    t.attempts = {}
    t.do_step(1)
    assert len(seen) == 3 and seen[2]["purpose"] == "pre_grasp"


def test_verify_corrects_base_slip_before_scoring_the_fold():
    # Runs 20261208-124827..134645: the sleeve was laid where planned, then the 0.4 m drive to the
    # next look slipped 6-9 cm along the base's x. Verify scored the slip (IoU 0.73-0.81), and the
    # model stayed off until the next grasp. Now Verify lines the model up with its look first.
    t, io, seen = _looking_task()
    events = []
    t.ev = lambda kind, **d: events.append((kind, d))
    t.realigned_folds = 0
    t.do_step(0)
    slip = np.array([-0.06, 0.0])  # the shirt seen 6 cm behind along the drive (+x)
    t.observe = lambda purpose, looks=None, next_look=False: G.raster(t._cloud() + slip, GX, GY, RES)
    before = t._cloud().mean(0)
    t.verify(0)
    assert t._cloud().mean(0) - before == pytest.approx(slip, abs=0.01)  # the model followed the shirt
    kinds = [k for k, _ in events]
    assert "base_slip" in kinds
    d = dict(events)["base_slip"]
    assert d["along_cm"] == pytest.approx(-6.0, abs=1.0) and abs(d["across_cm"]) < 1.0
    v = dict(events)["verify"]
    assert v["observed_iou"] > 0.95 > v["observed_iou_unaligned"]  # the fold is scored, not the slip
    assert t.realigned_folds == len(t.folds_done)  # the next grasp needs no second registration


def test_verify_without_slip_reports_none():
    t, io, seen = _looking_task()
    events = []
    t.ev = lambda kind, **d: events.append((kind, d))
    t.realigned_folds = 0
    t.do_step(0)
    t.verify(0)
    assert "base_slip" not in [k for k, _ in events]
    assert dict(events)["verify"]["observed_iou"] > 0.95


def test_final_inspect_reuses_the_last_verify_frame():
    t, io, seen = _looking_task()
    t.folds_done = list(range(len(t.folds)))
    last = len(t.steps) - 1
    t.verify(last)
    assert len(seen) == 1
    t.verify(last, final=True)
    assert len(seen) == 1 and t.log_rows[-1]["step"] == t.steps[last]["label"]
    io.move_base_by(0.10)
    t.verify(last, final=True)
    assert len(seen) == 2 and seen[1]["purpose"] == "final"


# ---- lift goals around one pick-place and its look, on a fake robot

OFFS = {"down": np.array([0.0, -0.115, -0.142]), "out": np.array([0.0, -0.25, -0.02])}


def _robot():
    io = object.__new__(StretchIO)
    io.plan_frame, io.base_frame, io.grasp_frame = "odom", "base_link", "link_grasp_center"
    io.table_z, io.ext_max, io.lift_range = 0.0, 0.52, (0.1, 1.09)
    io.pitch, io.roll, io.offs, io.jaw0 = PITCH_DOWN, 0.0, {PITCH_DOWN: OFFS["down"].copy()}, None  # CalibrateReach
    io.clear_lift = io.base_clear_lift = 0.35
    io.ext_past_base, io.look_lift, io.look_yaw = 0.10, 0.20, 1.57
    io.grip_joint, io.grip_open, io.grip_closed = "joint_gripper_finger_left", 0.5, -0.3
    io.log = types.SimpleNamespace(info=lambda *a, **k: None, warn=lambda *a, **k: None)
    io.ev = lambda kind, **d: None
    q = {"wrist_extension": 0.0, "joint_lift": 0.20, "joint_wrist_pitch": 0.0, "joint_wrist_yaw": 1.57,
         "joint_wrist_roll": 0.0, "joint_head_pan": -1.5, "joint_head_tilt": -0.9, "joint_gripper_finger_left": 0.5}
    io.q, io.bx, io.goals = q, 0.0, []

    def send(joints, **kw):
        io.goals.append(dict(joints))
        for k, v in joints.items():
            if k == "translate_mobile_base":
                io.bx += v
            else:
                q[k] = v
    io.send = send
    io.joint = lambda name: q[name]

    def lookup(target, source, *a, **k):
        if source == io.base_frame:
            return np.eye(3), np.array([io.bx, 0.0, 0.0])
        off = OFFS["down" if abs(q["joint_wrist_pitch"] - PITCH_DOWN) < 0.05 else "out"]
        return np.eye(3), np.array([io.bx, 0.0, 0.0]) + off + [0.0, -q["wrist_extension"], q["joint_lift"]]
    io.lookup = lookup
    io.move_base_by = lambda d, hold=True: setattr(io, "bx", io.bx + d)
    io.move_base_to_x = lambda x: setattr(io, "bx", x)
    io.hold_heading = lambda *a, **k: None
    io.wait_settled = lambda **kw: True
    return io


def _lift_trace(goals, q0):
    lifts = [g["joint_lift"] for g in goals if "joint_lift" in g]
    signs = [np.sign(b - a) for a, b in zip([q0] + lifts[:-1], lifts) if abs(b - a) > 1e-4]
    return lifts, sum(1 for a, b in zip(signs[:-1], signs[1:]) if a != b)


def test_a_pick_place_and_its_look_take_few_lift_goals():
    io = _robot()
    io.after_look()  # from the look pose: wrist down out past the base, at the look height
    assert io.q["wrist_extension"] >= io.ext_past_base and max(g.get("joint_lift", 0) for g in io.goals) < 0.25
    t = object.__new__(FoldTask)
    t.io, t.table_z, t.hover_floor, t.layer_t, t.grasp_dz = io, 0.0, 0.06, 0.002, 0.0
    t.overshoot, t.place_height, t.lift_frac, t.pickup_lift, t.lay_height_ratio = 0.02, 0.025, 0.55, 0.02, 0.3
    t.grasp_check, t.grid, t.executed, t.t0, t.rl, t.pitches = "none", (GX, GY, RES), [], 0.0, None, [PITCH_DOWN]
    t.log = io.log
    t.ev = lambda kind, **d: None
    t._cloud = lambda: np.zeros((0, 2))
    t.base_keepout = lambda: 0.26
    io.goals = []
    q0 = io.q["joint_lift"]
    t.pick_place(np.array([0.0, -0.40]), np.array([0.0, -0.55]), "1/6 sleeve", close_dir=np.array([1.0, 0.0]))
    io.aim_head(0.0, -1.5, -0.9)  # Verify's look ...
    io.after_look()  # ... and back to grasping
    lifts, reversals = _lift_trace(io.goals, q0)
    assert len(lifts) <= 6, lifts
    assert reversals <= 3, lifts
    assert max(lifts) < io.clear_lift  # no trip up to clear_lift with the arm out past the base
    # The look pose: arm in, wrist up and out of view, at the look height.
    i_head = max(i for i, g in enumerate(io.goals) if "joint_head_pan" in g and "joint_wrist_pitch" not in g)
    before = {}
    for g in io.goals[:i_head]:
        before.update(g)
    assert before["wrist_extension"] == 0.0 and before["joint_wrist_pitch"] == 0.0 and before["joint_wrist_yaw"] == 1.57
    # Retract and turn out of view in separate goals (run 144617).
    assert not any("wrist_extension" in g and g.get("joint_wrist_yaw") == 1.57 for g in io.goals)


def test_arm_pulled_in_still_goes_up_to_clear_lift_for_a_look():
    io = _robot()
    io.q.update({"wrist_extension": 0.02, "joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "joint_lift": 0.30})
    io.aim_head(0.0, -1.5, -0.9)
    assert io.goals[0] == {"joint_lift": 0.35}
