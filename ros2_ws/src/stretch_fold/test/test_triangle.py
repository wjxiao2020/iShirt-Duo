"""fold_style:=triangle: the eight-step plan, the side stance and model registration (no ROS)."""

import numpy as np
import pytest

from stretch_fold import geometry as G

RES = 0.003
GX, GY = (-0.8, 0.8), (-1.2, 0.0)
W, H = 0.50, 0.55  # body width, hem to shoulders
COLLAR_Y = -0.20  # collar edge toward the robot


def shirt_pts():
    """Plan-frame points of a flat tee laid collar toward the robot (robot at y = 0)."""
    xs, ys = np.arange(*GX, RES), np.arange(*GY, RES)
    X, Y = np.meshgrid(xs, ys)
    hem_y = COLLAR_Y - H
    body = (np.abs(X) <= W / 2) & (Y <= COLLAR_Y) & (Y >= hem_y)
    # Short sleeves: 0.16 m out from each side, 0.14 m deep, next to the shoulders.
    sleeves = (np.abs(X) > W / 2) & (np.abs(X) <= W / 2 + 0.16) & (Y <= COLLAR_Y - 0.02) & (Y >= COLLAR_Y - 0.16)
    m = body | sleeves
    return np.c_[X[m], Y[m]], m


def landmarks():
    hem_y = COLLAR_Y - H
    return {"hem_left": [-W / 2, hem_y], "hem_right": [W / 2, hem_y],
            "shoulder_left": [-W / 2 + 0.03, COLLAR_Y], "shoulder_right": [W / 2 - 0.03, COLLAR_Y],
            "armpit_left": [-W / 2, COLLAR_Y - 0.16], "armpit_right": [W / 2, COLLAR_Y - 0.16],
            "sleeve_left_top": [-W / 2 - 0.16, COLLAR_Y - 0.02], "sleeve_right_top": [W / 2 + 0.16, COLLAR_Y - 0.02],
            "sleeve_left_end": [-W / 2 - 0.16, COLLAR_Y - 0.09], "sleeve_right_end": [W / 2 + 0.16, COLLAR_Y - 0.09]}


def test_axes_point_from_hem_to_shoulders():
    c, u, v, w, h = G.shirt_axes(landmarks())
    assert u == pytest.approx([1, 0]) and v == pytest.approx([0, 1])
    assert w == pytest.approx(W) and h == pytest.approx(H)


def test_plan_has_six_steps_front_then_side():
    steps, folds = G.plan_triangle(landmarks())
    assert len(steps) == 6 and len(folds) == 6
    assert [s["stance"] for s in steps] == ["front"] * 2 + ["side"] * 4
    assert steps[0]["grasp"][0] < 0 < steps[1]["grasp"][0]  # left sleeve first


def test_sleeves_grip_the_middle_of_the_cuff_and_land_on_the_body():
    L = landmarks()
    steps, folds = G.plan_triangle(L)
    for k, name in ((0, "left"), (1, "right")):
        g = steps[k]["grasp"]
        assert np.linalg.norm(g - np.asarray(L[f"sleeve_{name}_end"])) == pytest.approx(0.015, abs=1e-6)
        t = G.target_for(g, folds[steps[k]["fold"]])
        assert abs(t[0]) < W / 2  # the cuff lands inside the body's side


def test_hem_corners_meet_on_the_centre_line_half_the_width_up():
    steps, folds = G.plan_triangle(landmarks())
    hem_y = COLLAR_Y - H
    for k in (2, 3):
        t = G.target_for(steps[k]["grasp"], folds[steps[k]["fold"]])
        assert t[0] == pytest.approx(0.0, abs=0.025)
        assert t[1] - hem_y == pytest.approx(W / 2, abs=0.025)


def test_tip_goes_3_cm_past_the_collar():
    steps, folds = G.plan_triangle(landmarks())
    tip_line = folds[steps[4]["fold"]]
    tip = G.target_for(np.array([0.0, COLLAR_Y - H]), tip_line)  # the tip itself, at the hem centre
    assert tip == pytest.approx([0.0, COLLAR_Y + 0.03], abs=1e-6)
    grasp = G.target_for(steps[4]["grasp"], tip_line)
    assert grasp[1] > COLLAR_Y  # the grasp lands past the collar too


def test_last_fold_is_left_edge_onto_right_edge_and_the_fold_ends_small():
    steps, folds = G.plan_triangle(landmarks())
    g = steps[5]["grasp"]
    t = G.target_for(g, folds[steps[5]["fold"]])
    assert g[0] == pytest.approx(-W / 2 + 0.015) and t[0] == pytest.approx(W / 2 - 0.015)
    assert t[1] == pytest.approx(g[1])
    f = 0.5 * (H + 0.03)
    assert g[1] - (COLLAR_Y - H) == pytest.approx(0.5 * (f + H))  # half way up what is left
    pts, _ = shirt_pts()
    out = G.apply_folds(pts, folds)
    w, h = np.ptp(out[:, 0]), np.ptp(out[:, 1])
    assert w == pytest.approx(W / 2, abs=0.04)  # folded in half across
    assert h == pytest.approx(H / 2, abs=0.04)  # bottom half folded up


def test_side_stance_is_left_of_the_shirt_heading_along_it():
    steps, folds = G.plan_triangle(landmarks())
    pts, _ = shirt_pts()
    cloud = G.apply_folds(pts, folds[:2])
    sp = G.side_stance(cloud, np.array([1.0, 0.0]), 0.25)
    x, y, yaw = sp["pose"]
    assert x == pytest.approx(cloud[:, 0].min() - 0.25, abs=1e-6)
    assert yaw == pytest.approx(np.pi / 2)
    assert sp["turn"] == pytest.approx((x, 0.0))
    # In the side frame the whole shirt is on the arm side (y < 0), 0.25 m and more out.
    local = G.to_frame(cloud, sp["pose"])
    assert -local[:, 1].max() == pytest.approx(0.25, abs=1e-6)
    assert -local[:, 1].min() == pytest.approx(sp["far"], abs=1e-6)


def test_register_recovers_an_odometry_error():
    pts, m = shirt_pts()
    obs = G.raster(G.apply_rigid(pts, pts.mean(0), 0.04, -0.03, np.radians(3)), GX, GY, RES)
    reg = G.register(pts, obs, GX, GY, RES)
    assert reg["dx"] == pytest.approx(0.04, abs=0.006) and reg["dy"] == pytest.approx(-0.03, abs=0.006)
    assert np.degrees(reg["dyaw"]) == pytest.approx(3, abs=1.01)
    assert reg["iou_after"] > reg["iou_before"] + 0.2


def test_raster_matches_the_birdseye_grid_size():
    # The real grid: 1.6 m / 0.003 m. birdseye() uses np.arange (534 cells); raster() must too.
    gx, gy, res = (-0.8, 0.8), (-1.2, 0.0), 0.003
    shape = (len(np.arange(*gy, res)), len(np.arange(*gx, res)))
    assert G.raster(np.zeros((1, 2)), gx, gy, res).shape == shape == (400, 534)
    pts, _ = shirt_pts()
    obs = G.raster(G.apply_rigid(pts, pts.mean(0), 0.02, 0.0, 0.0), gx, gy, res)
    assert G.register(pts, obs, gx, gy, res)["dx"] == pytest.approx(0.02, abs=0.006)


pytest.importorskip("rclpy")
from stretch_fold.arm import PITCH_DOWN  # noqa: E402
from stretch_fold.looks import shirt_problems  # noqa: E402
from stretch_fold.task import FoldTask  # noqa: E402


class Base:
    """Fake base in the plan frame: move_base_to_x / rotate_base / move_base_by as the real ones."""

    def __init__(self, slip=0.0, gyro=None):
        self.x = self.y = self.yaw = 0.0
        self.oyaw = 0.0  # odometry's heading: counts the commanded turn, slip included
        self.ox = self.oy = 0.0  # odometry's position: integrated along its own heading, as on the robot
        self.slip, self.gyro = slip, gyro  # gyro: None (no IMU) or the gyro's scale (1.0 = rad)
        self.imu_sign, self.imu_on = None, gyro is not None
        self.calls, self.anchored = [], None

    def base_xy_yaw(self):
        if self.anchored is None:
            return np.array([self.ox, self.oy, self.oyaw])
        return np.r_[G.to_frame(np.array([[self.ox, self.oy]]), self.anchored)[0], self.oyaw - self.anchored[2]]

    def imu_yaw(self):
        return None if not self.imu_on else self.gyro * self.yaw

    def move_base_to_x(self, x):
        self.calls.append(("to_x", x))
        self.move_base_by((x - self.base_xy_yaw()[0]) / np.cos(self.oyaw - (self.anchored or (0, 0, 0))[2]), log=False)

    def rotate_base(self, a):
        self.calls.append(("rotate", a))
        self.yaw += a * (1.0 - self.slip)
        self.oyaw += a

    def move_base_by(self, d, hold=True, log=True):
        if log:
            self.calls.append(("by", d, hold))
        self.x += d * np.cos(self.yaw)
        self.y += d * np.sin(self.yaw)
        self.ox += d * np.cos(self.oyaw)
        self.oy += d * np.sin(self.oyaw)

    def reanchor(self):
        self.anchored = (self.ox, self.oy, self.oyaw)


def _task(slip=0.0, gyro=None):
    io = Base(slip, gyro)
    io.raised = []
    io._raise_clear = lambda z=0.98: io.raised.append(z)
    io.send = lambda joints, **kw: io.calls.append(("send", tuple(joints)))
    io.base_footprint = lambda: None  # no URDF: base_half_width / base_turn_radius parameters
    t = object.__new__(FoldTask)
    t.io, t.grid = io, (GX, GY, RES)
    t.log = type("L", (), {"info": lambda *a: None, "warn": lambda *a: None, "error": lambda *a: None})()
    t.ev = lambda kind, **d: None
    # Base side 0.17 + clearance 0.02 and turn radius 0.25 + 0.02: the old fixed gaps these
    # reposition tests were written for (the real defaults refuse this 0.20 m collar layout,
    # test_rectangle.test_real_clearance_refuses_a_collar_at_0_20).
    t.out, t.side_standoff, t.base_turn_radius, t._base_half_width_param = None, 0.25, 0.25, 0.17
    t.base_cloth_clearance = 0.02
    t.far_stance = "side"
    t.landmarks = landmarks()
    t.steps, t.folds = G.plan_triangle(t.landmarks)
    t.flat_pts, _ = shirt_pts()
    t.folds_done = [0, 1]
    cloud = t._cloud()
    t.side = G.side_stance(cloud, np.array([1.0, 0.0]), 0.25)
    t.observe = lambda purpose, **kw: G.raster(t._cloud(), GX, GY, RES)  # camera sees the model exactly
    t.last_obs = None
    t.obs_folds = t.realigned_folds = 0
    t.looks = [(0.0, -1.57, -1.0)]  # the front look, from where the robot parked
    t.front_ty, t.table_z, t.layer_t, t.grasp_dz = -0.52, 0.0, 0.002, 0.0
    t.pitches, io.offs, io.ext_max, io.lift_range = [PITCH_DOWN], {PITCH_DOWN: [0.0, -0.12, -0.2]}, 0.75, (0.1, 1.09)
    return t, io


def test_reposition_backs_up_turns_and_drives_alongside():
    t, io = _task()
    before = G.apply_folds(t.flat_pts, [t.folds[i] for i in t.folds_done])
    assert t.reposition() is True
    kinds = [c[0] for c in io.calls if c[0] != "send"]
    assert kinds[:2] == ["by", "rotate"] and kinds[2] == "by"  # back along the heading, turn, drive
    assert io.calls[[c[0] for c in io.calls].index("rotate")][1] == pytest.approx(np.pi / 2)
    assert (io.x, io.y) == pytest.approx(t.side["pose"][:2], abs=1e-6)
    # The model now lives in the new frame: the shirt is on the arm side, 0.25 m out and more.
    after = t._cloud()
    assert -after[:, 1].max() == pytest.approx(0.25, abs=0.01)
    assert np.ptp(after[:, 0]) == pytest.approx(np.ptp(before[:, 1]), abs=0.01)  # its length runs along the base
    assert t.side["done"]


def test_reposition_refuses_when_cloth_blocks_the_turn():
    t, io = _task()
    t.base_turn_radius = 0.60
    assert t.reposition() is False
    assert not [c for c in io.calls if c[0] in ("to_x", "rotate", "by")]


def test_collar_first_checks():
    L = {k: np.array(v) for k, v in landmarks().items()}
    L["collar_center"] = np.array([0.0, COLLAR_Y - 0.03])
    assert shirt_problems(L, collar_first=True) == []
    assert "hem is not nearer" in shirt_problems(L, collar_first=False)[0]
    flat = dict(L, hem_right=L["hem_left"] + [0.01, 0])  # collapsed hem (run 133209)
    assert "hem 1 cm wide" in shirt_problems(flat, collar_first=True)[0]


def test_reposition_on_the_floor_lifts_only_to_clear_lift_not_the_top():
    t, io = _task()
    io.clear_lift = 0.35  # set by the floor looks (base_clear_lift)
    assert t.reposition() is True
    assert io.raised and max(io.raised) == pytest.approx(0.35)
    t, io = _task()
    io.clear_lift = None  # a table: the top of the mast, as before
    assert t.reposition() is True
    assert io.raised[0] == pytest.approx(0.98)


def test_turns_close_on_the_gyro_when_the_wheels_slip():
    # Run 20261207-161739: odometry had the turns to 0.2 deg, the next look found the shirt 8 deg off.
    t, io = _task(slip=0.05, gyro=1.0)
    t.heading_reset()
    t.turn_to(np.pi / 2)
    assert io.imu_sign == 1.0
    assert io.yaw == pytest.approx(np.pi / 2, abs=0.01)  # the real heading, not odometry's
    t, io = _task(slip=0.05, gyro=None)  # no IMU: odometry, as before (4.5 deg short for real)
    t.heading_reset()
    t.turn_to(np.pi / 2)
    assert io.oyaw == pytest.approx(np.pi / 2, abs=0.01) and io.yaw < np.pi / 2 - 0.07


def test_a_gyro_that_disagrees_with_odometry_is_switched_off():
    t, io = _task(slip=0.0, gyro=180 / np.pi)  # degrees, not radians
    t.heading_reset()
    t.turn_to(np.pi / 2)
    assert io.imu_on is False and io.yaw == pytest.approx(np.pi / 2, abs=0.01)


def test_reposition_hands_the_model_over_at_the_real_heading():
    t, io = _task(slip=0.05, gyro=1.0)
    assert t.reposition() is True
    assert io.yaw == pytest.approx(t.side["pose"][2], abs=0.01)


def test_a_stance_too_far_out_for_its_steps_is_flagged():
    t, io = _task()
    ks = [k for k, st in enumerate(t.steps) if st.get("stance") == "side"]
    pose = t.side["pose"]
    assert t.stance_out_of_reach(pose, ks) == ""
    far = t.stance_out_of_reach((pose[0] - 0.8, pose[1], pose[2]), ks)  # 0.8 m farther from the shirt
    assert far  # labels of the steps the arm no longer reaches


def test_side_stance_search_stops_before_its_steps_go_out_of_reach():
    # Run 20261207-161739: every near standoff failed a clearance check; the search stood 0.63 m
    # off and the tip was 0.98 m out. Now it stops (no drive) once the steps leave the arm's span.
    t, io = _task()
    for k in (4, 5):
        t.steps[k]["stance"] = "side2"
    t.skipped_steps, t.side2_done = set(), False
    t.side_clearance = lambda cloud, clearance=None: ["cloth in the way"]
    assert t.reposition_side() is False
    assert not [c for c in io.calls if c[0] in ("to_x", "rotate", "by")]


def _run_124827_step6():
    """Run 20261208-124827 at Reposition2: its measured reach, base and step 6 (left edge onto the
    right edge), and the side stance it rejected at the minimum standoff (0.2615 m)."""
    t, io = _task()
    t._base_half_width_param, t.base_cloth_clearance = 0.18149720132350923, 0.08
    t.pitches = [PITCH_DOWN, -1.05]
    io.ext_max = 0.52
    io.offs = {PITCH_DOWN: [-0.04516319365455118, -0.12146794439800257, -0.1298187421818453],
               -1.05: [-0.03901061188496066, -0.2571378026258898, -0.10625299757951517]}
    t.steps[5]["grasp"] = np.array([0.26843695629666237, -0.7982012892246425])
    t.folds[t.steps[5]["fold"]] = (np.array([0.038181623744868776, -0.31334694838456806]),
                                   np.array([0.0366452051673261, -1.313345768092849]),
                                   np.array([0.28343693859228625, -0.7982243355033057]))
    pose = (-0.4538228414791394, -0.6553861896362249, 1.5692599076128797)
    return t, io, pose


def test_run_124827_step6_misses_by_a_point_too_near_the_base():
    t, io, pose = _run_124827_step6()
    # A 1 cm grasp slide toward the base (CheckReach does it) moves the place point 1 cm away from it.
    assert t.stance_reach_misses(pose, [5]) == []
    t.SLIDE_MAX = 0.0  # without the slide: the miss, and what standing farther out does
    [(label, too_far, gap)] = t.stance_reach_misses(pose, [5])
    assert label.startswith("6/6") and not too_far
    assert gap == pytest.approx(0.001, abs=0.0005)  # the place point 1 mm inside base_keepout
    assert "too near the base" in t.reach_miss_text([(label, too_far, gap)])
    out = lambda dx: t.stance_reach_misses((pose[0] - dx, pose[1], pose[2]), [5])
    assert out(0.02) == []  # 2 cm farther out (0.28 m) reaches both points
    [(_, too_far, _)] = out(0.04)  # 4 cm out the grasp is past the pitched wrist's reach
    assert too_far


def test_side_stance_search_steps_out_past_a_point_too_near_the_base():
    # Run 20261208-124827: the nearest standoff left step 6's place point 1 mm inside base_keepout and
    # the search gave up there; the next standoff out reached it.
    t, io = _task()
    for k in (4, 5):
        t.steps[k]["stance"] = "side2"
    t.skipped_steps, t.side2_done = set(), False
    t.side_clearance = lambda cloud, clearance=None: []
    first = t.side_standoff_min()
    t.stance_reach_misses = lambda pose, ks: (
        [("6/6 edge", False, 0.001)] if abs(t.side["standoff"] - first) < 1e-9 else [])
    moved = []
    t._move_to_stance = lambda sp: moved.append(sp["standoff"]) or True
    assert t.reposition_side() is True
    assert moved == [pytest.approx(first + t.STANDOFF_STEP)]


def test_side_stance_search_stops_at_a_point_past_the_far_reach():
    t, io = _task()
    for k in (4, 5):
        t.steps[k]["stance"] = "side2"
    t.skipped_steps, t.side2_done = set(), False
    t.side_clearance = lambda cloud, clearance=None: []
    tried = []
    t.stance_reach_misses = lambda pose, ks: tried.append(pose) or [("6/6 edge", True, 0.02)]
    t._move_to_stance = lambda sp: pytest.fail("drove to an unreachable stance")
    assert t.reposition_side() is False
    assert len(tried) == 1  # farther out cannot bring a far point nearer


def test_reposition_keeps_clear_of_a_sleeve_that_did_not_fold():
    t, io = _task()
    model_x = t.side["pose"][0]
    # The camera still sees the whole flat shirt: the left sleeve stayed out (missed grasp).
    t.last_obs = G.raster(t.flat_pts, GX, GY, RES)
    assert t.reposition() is True
    assert t.side["pose"][0] < model_x - 0.10  # the drive line moved out past the sleeve
    sleeve_x = t.flat_pts[:, 0].min()
    assert -0.25 - io.x == pytest.approx(0.25 + (0.25 + 0.16) - 0.25, abs=0.01) or io.x <= sleeve_x - 0.25 + 1e-6


def test_side_stance_moves_in_to_reach_a_wide_shirt():
    pts, _ = shirt_pts()
    _, folds = G.plan_triangle(landmarks())
    cloud = G.apply_folds(pts, folds[:2])  # ~0.50 m wide once the sleeves are in
    sp = G.side_stance(cloud, np.array([1.0, 0.0]), 0.25, max_far=0.72, min_standoff=0.21)
    assert sp["far"] == pytest.approx(0.72, abs=1e-6) and sp["standoff"] < 0.25
    sp = G.side_stance(cloud, np.array([1.0, 0.0]), 0.25, max_far=0.60, min_standoff=0.21)
    assert sp["standoff"] == pytest.approx(0.21)  # never closer than the base allows


def test_second_sleeve_grasp_follows_the_shirt_after_the_first_fold():
    # Run 141120: the right sleeve's grasp, planned from the first look, landed a few cm off its
    # corner. Before grasping after a fold, the model is lined up with a fresh look.
    t, io = _task()
    t.folds_done, t.side = [0], None
    t.obs_folds = t.realigned_folds = 0
    t.attempts, t.grasp_failures, t.skipped_steps, t.grasp_miss_m = {}, [], set(), 0.03
    t.view = type("V", (), {})()
    planned = np.array(t.steps[1]["grasp"], float)
    shift = np.array([-0.035, 0.02])  # base slip / tug: the shirt now sits 3.5 cm to -x, 2 cm to +y
    t.observe = lambda purpose, looks=None: G.raster(t._cloud() + shift, GX, GY, RES)
    t.look_from = lambda bx: (bx, 0.0, -0.9)
    seen = []
    t.step_pitches = lambda g, tgt: (PITCH_DOWN, PITCH_DOWN)
    t.pick_place = lambda grasp, tgt, label, low=False, **kw: seen.append(np.asarray(grasp))
    assert t.do_step(1) is True
    assert seen[0] == pytest.approx(planned + shift, abs=0.025)  # corner grasps go EDGE_INSET (2 cm) inside
    assert t.realigned_folds == 1
    # Step 1 completed fold 1. Verify has already looked since (obs_folds): realign on that look,
    # without another one.
    assert t.folds_done == [0, 1]
    t.obs_folds = 2
    t.observe = lambda purpose, looks=None: (_ for _ in ()).throw(AssertionError("no second look"))
    t.steps[2]["stance"] = "front"
    t.last_look_bx = float(t.steps[2]["grasp"][0])  # that look was taken from about there
    assert t.do_step(2) is True and t.realigned_folds == 2


def test_reposition_lines_the_model_up_with_the_last_look_before_planning_the_move():
    # Run 142757: the sleeve folds had pushed the shirt 7 cm away; the stale model's near edge
    # set the drive line and the far hem corner ended 0.86 m out. Realign first, then plan.
    t, io = _task()
    shift = np.array([0.06, 0.0])  # shirt pushed +x, away from the side stance at -x
    t.last_obs = G.raster(t._cloud() + shift, GX, GY, RES)
    t.obs_folds = len(t.folds_done)
    planned_x = G.side_stance(t._cloud(), np.array([1.0, 0.0]), 0.25)["pose"][0]
    assert t.reposition() is True
    assert t.side["reanchor_pose"][0] == pytest.approx(planned_x + 0.06, abs=0.012)


def test_far_side_grasp_slides_toward_the_robot_into_reach():
    t, _ = _task()
    t.side["done"] = True
    k = 3  # 4/8 Right hem corner, from the side stance
    g0 = np.array(t.steps[k]["grasp"], float)
    t.step_pitches = lambda g, tgt: (PITCH_DOWN,) * 2 if -min(g[1], tgt[1]) <= -g0[1] - 0.035 else None
    g = t.slide_into_reach(k, g0)
    assert g is not None and g[1] - g0[1] == pytest.approx(0.04, abs=1e-9) and g[0] == g0[0]
    t.step_pitches = lambda g, tgt: None
    assert t.slide_into_reach(k, g0) is None
    t.steps[0]["stance"] = "front"
    assert t.slide_into_reach(0, t.steps[0]["grasp"]) is None  # sleeves never slide


def test_a_grasp_far_along_the_base_gets_a_look_from_there():
    # Run 143933: the second sleeve was 0.4 m along from the look; the drive after the look put
    # the grasp beside the sleeve. Look from the grasp's base x instead, aimed back at the shirt.
    t, io = _task()
    t.folds_done, t.side = [0], None
    t.attempts, t.grasp_failures, t.skipped_steps, t.grasp_miss_m = {}, [], set(), 0.03
    t.view = type("V", (), {})()
    t.last_look_bx, t.obs_folds = 0.0, 1
    t.last_obs = G.raster(t._cloud(), GX, GY, RES)
    io.base_frame = "base_link"
    io.lookup = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no tf"))
    looks = []
    t.observe = lambda purpose, looks_=None, **kw: (looks.append(kw.get("looks")), G.raster(t._cloud(), GX, GY, RES))[1]
    t.step_pitches = lambda g, tgt: (PITCH_DOWN, PITCH_DOWN)
    t.pick_place = lambda *a, **k: True
    gx = float(t.steps[1]["grasp"][0])
    assert abs(gx) > t.LOOK_FROM_GRASP_M
    assert t.do_step(1) is True
    assert looks and looks[0][0][0] == pytest.approx(gx)  # looked from the grasp's base x
    bx, pan, tilt = looks[0][0]
    assert -np.pi < pan < 0 and -1.45 <= tilt < 0  # toward the arm side, down at the floor


def test_near_polyline_masks_the_gripper_only():
    near = G.near_polyline(np.array([[0.0, -0.10], [0.15, -0.12]]), GX, GY, RES, 0.07)
    m = G.raster(np.array([[0.07, -0.11], [0.0, -0.40]]), GX, GY, RES)
    kept = m & ~near
    assert kept.sum() == 1 and G.mask_points(kept, GX, GY, RES)[0][1] == pytest.approx(-0.40, abs=RES)


def test_hem_corners_are_required():
    steps, _ = G.plan_triangle(landmarks())
    assert [k for k, st in enumerate(steps) if st.get("required")] == [2, 3]


def test_a_blocked_stance_steps_out_while_its_steps_stay_in_reach():
    # Run 20261207-164208 refused the move over 1 cm on its one try. Now it stands a little farther out.
    t, io = _task()
    t.skipped_steps = set()
    t.realigned_folds = len(t.folds_done)
    first = t.away_stance(t._cloud())["standoff"]
    t.side_clearance = lambda cloud, clearance=None: [] if t.side["standoff"] >= first + 0.039 else ["cloth 0.07 m from the base's side"]
    assert t.reposition() is True
    assert t.side["standoff"] == pytest.approx(first + 0.04)


def test_a_blocked_stance_does_not_step_out_past_its_steps_reach():
    t, io = _task()
    t.skipped_steps = set()
    t.realigned_folds = len(t.folds_done)
    t.side_clearance = lambda cloud, clearance=None: ["cloth in the way"]
    seen = []
    t.ev = lambda kind, **d: seen.append((kind, d))
    assert t.reposition() is False
    assert not [c for c in io.calls if c[0] in ("to_x", "rotate", "by")]
    d = [d for k, d in seen if k == "reposition_start"][-1]
    assert "out of reach" in d["rejected"][-1] and d["standoff"] < t.STANDOFF_MAX


def test_a_stance_is_sized_by_the_folds_done_there_not_the_whole_shirt():
    # Run 20261207-164208: the shirt's far edge (0.96 m out) pulled the hem stance in to its minimum
    # standoff, though the hem folds done from there were much nearer.
    pts, _ = shirt_pts()
    u = np.array([1.0, 0.0])
    near = pts[:, 0].min()
    reach = np.array([[near + 0.05, pts[:, 1].mean()], [near + 0.20, pts[:, 1].mean()]])
    whole = G.side_stance(pts, u, 0.30, max_far=0.60, min_standoff=0.21)
    own = G.side_stance(pts, u, 0.30, max_far=0.60, min_standoff=0.21, reach_pts=reach)
    assert whole["standoff"] == pytest.approx(0.21)  # the old rule: as close as the base allows
    assert own["standoff"] == pytest.approx(0.30)  # the folds there are in reach at the standoff asked for


def test_stance_points_are_the_steps_still_to_do_there():
    t, io = _task()
    ks = [k for k, st in enumerate(t.steps) if st.get("stance") == "side"]
    t.skipped_steps = {ks[0]}
    assert len(t.stance_points("side")) == 2 * (len(ks) - 1)


def test_a_route_under_the_clearance_stops_with_one_message():
    # F4: base_cloth_clearance is a gate, not an aim: no stance whose route keeps it, no drive.
    t, io = _task()
    t.skipped_steps = set()
    t.realigned_folds = len(t.folds_done)
    errors = []
    t.log.error = lambda msg: errors.append(msg)
    t.side_clearance = lambda cloud, clearance=None: [] if (clearance is not None and clearance <= 0.03) \
        else ["cloth 0.03 m from the base's side"]
    assert t.reposition() is False
    assert not [c for c in io.calls if c[0] in ("to_x", "rotate", "by")]
    assert len(errors) == 1 and "clear the floor around the shirt" in errors[0]


def test_a_stance_too_close_to_the_cloth_is_refused():
    t, io = _task()
    t.base_cloth_clearance = 0.08
    t.side = G.side_stance(t._cloud(), np.array([1.0, 0.0]), 0.20)  # base side 3 cm off the cloth
    assert any("standoff" in p for p in t.side_clearance(t._cloud()))
    t.far_stance, t.bottom_route = "bottom", "auto"
    t.side = t.away_stance(t._cloud(), standoff=0.20)
    assert any("standoff" in p for p in t.side_clearance(t._cloud()))


CLOSE = round(0.02 / RES)  # cloth_close_m's default, in cells


def test_a_small_separate_blob_is_not_the_shirt():
    # Runs 20261207-164945 to 165538: a red strip 10 cm from the base, 24 cells against the
    # shirt's ~40000, stopped every run as "cloth under the base".
    bev = np.zeros((200, 200), bool)
    bev[20:180, 30:150] = True  # the shirt
    bev[100:120, 160:180] = True  # a piece of it 3 cm apart (a gap in white cloth): bridged, kept
    bev[5:8, 190:193] = True  # tape
    m, dropped = G.cloth_components(bev, CLOSE)
    assert m[100:120, 160:180].all() and m[20:180, 30:150].all() and not m[5:8, 190:193].any()
    assert len(dropped) == 1 and dropped[0][1] == pytest.approx((6, 191), abs=1)  # the tape, as (row, col)


def test_a_folded_stack_full_of_gaps_comes_back_whole():
    # Run 20261208-130659, step 6: white cloth read as floor, the stack came out in strips; the
    # grasp snapped 8 cm off the real edge into the nearest wide-enough piece.
    stack = np.zeros((200, 200), bool)
    stack[40:160, 40:160] = True
    seen = stack.copy()
    seen[60:140, 50:150] = False  # the bright middle missed: an open-ended gap...
    seen[60:140, 150:153] = False  # ...that reaches the edge, so filling alone would not close it
    seen[[70, 90, 110, 130], 50:150] = True  # with a few strips of print across it
    m, dropped = G.cloth_components(seen, CLOSE)
    assert dropped == [] and m[40:160, 40:160].all() and not m[:35].any()


def test_cloth_far_from_the_shirt_is_dropped_however_big():
    # Run 20261208-132928: a 67 cm2 patch 45 cm off the shirt (3% of it, kept by the old 2% rule)
    # put the side stance 50 cm out, and steps 5-6 were 20-43 cm past reach.
    bev = np.zeros((400, 400), bool)
    bev[100:300, 150:330] = True  # the shirt
    bev[360:390, 0:40] = True  # the patch, 45 cm away
    m, dropped = G.cloth_components(bev, CLOSE)
    assert m[100:300, 150:330].all() and not m[360:390, 0:40].any() and len(dropped) == 1


def test_a_shirt_past_reach_is_driven_to_by_the_shortfall():
    # Run 20261207-165137: the sleeves 0.86 m out, the arm reaching 0.78: the plan stopped.
    t, io = _task()
    t.approach = True
    t.realigned_folds = len(t.folds_done)
    assert t.approach_shirt() is None  # in reach where it lies
    reach = max(hi for _, hi in t.spans())
    front = [st for st in t.steps if st.get("stance") not in ("side", "side2")]
    far0 = max(-p[1] for st in front for p in (st["grasp"], G.target_for(st["grasp"], t.folds[st["fold"]])))
    t.transform_model(lambda xy: xy + [0.0, -(reach - far0) - 0.10])  # laid 10 cm past reach
    seen = []
    t.ev = lambda kind, **d: seen.append((kind, d))
    assert t.approach_shirt() is True
    d = dict(seen)["approach"]
    assert d["shortfall"] == pytest.approx(0.10)
    assert "reposition_reached" in dict(seen)


def test_a_shirt_past_reach_with_cloth_in_the_way_stops():
    t, io = _task()
    t.approach = True
    ends = [io.ext_max - io.offs[pt][1] for pt in t.pitches if pt in io.offs]
    near = -t.flat_pts[:, 1].max()
    t.transform_model(lambda xy: xy + [0.0, -max(ends)])  # well past reach
    t.flat_pts = np.vstack([t.flat_pts, [[0.0, -near]]])  # cloth left where the shirt's edge was: on the way
    assert t.approach_shirt() is False
    assert not [c for c in io.calls if c[0] in ("to_x", "rotate", "by")]


def test_stance_moves_take_position_from_odometry_and_heading_from_the_gyro():
    # Run 20261207-171307: the camera agreed with odometry's x to 2 cm, where the wheels' travel
    # integrated along the gyro heading was 41 cm off. The gyro only turns the heading.
    t, io = _task(slip=0.08, gyro=1.0)
    t.heading_reset()
    t.turn_to(np.pi / 2)
    t.dr_drive(0.5)
    b = t.dr_pose()
    assert b[:2] == pytest.approx(io.base_xy_yaw()[:2])
    assert b[2] == pytest.approx(io.yaw, abs=0.01)  # the real heading ...
    assert abs(io.oyaw - io.yaw) > 0.05  # ... which odometry's is not


def test_registration_finds_a_model_30_cm_and_15_deg_off():
    pts, _ = shirt_pts()
    obs = G.raster(G.apply_rigid(pts, pts.mean(0), 0.30, -0.05, np.radians(15)), GX, GY, RES)
    reg = G.register(pts, obs, GX, GY, RES, max_shift=0.35, max_rot_deg=20)
    assert (reg["dx"], reg["dy"]) == pytest.approx((0.30, -0.05), abs=0.006)
    assert np.degrees(reg["dyaw"]) == pytest.approx(15, abs=0.6) and not reg["at_edge"]
    narrow = G.register(pts, obs, GX, GY, RES)  # the +-10 cm / +-8 deg pre-grasp window
    assert narrow["at_edge"]


def test_realign_on_the_search_edge_searches_wider_instead_of_giving_up():
    t, io = _task()
    t.folds_done = []
    world = G.apply_rigid(t.flat_pts, t.flat_pts.mean(0), 0.30, -0.05, np.radians(15))
    seen = []
    t.ev = lambda kind, **d: seen.append(kind)
    reg = t.realign(G.raster(world, GX, GY, RES), "pre-grasp")  # default: +-10 cm, +-8 deg
    assert "realign_wide" in seen and not reg["at_edge"]
    assert G.iou(G.raster(t._cloud(), GX, GY, RES), G.raster(world, GX, GY, RES)) > 0.9


def _camera(io, world):
    """Head camera of the fake base: the real shirt (world frame) as seen from the base's true pose,
    drawn in the plan frame where the base believes it is."""
    def observe(purpose="", looks=None, **kw):
        p = G.to_frame(world, (io.x, io.y, io.yaw))
        b = io.base_xy_yaw()
        c, s = np.cos(b[2]), np.sin(b[2])
        return G.raster(p @ np.array([[c, s], [-s, c]]) + b[:2], GX, GY, RES)
    return observe


def test_a_stance_move_that_drifts_is_finished_on_the_shirt():
    # Run 20261207-171307: turns ended 7 and 14 deg off and a 1.25 m leg ran 14 cm past the hem; one
    # look at the end only moved the model onto the shirt, the base stayed where it was.
    t, io = _task(slip=0.08, gyro=None)  # no gyro: every turn ends 8% short and the robot cannot tell
    world = t._cloud().copy()
    t.observe = _camera(io, world)
    events = []
    t.ev = lambda kind, **d: events.append((kind, d))
    t.save_plan = t._save = lambda *a, **k: None
    assert t.reposition() is True
    planned = np.asarray(t.side["pose"], float)  # the stance as planned, in the frame the move started in
    errs = [d for k, d in events if k == "stance_error"]
    assert errs[0]["off_cm"] > 3.0  # dead reckoning alone arrives off the stance
    assert np.hypot(io.x - planned[0], io.y - planned[1]) < 0.04  # really on it now
    assert abs((io.yaw - planned[2] + np.pi) % (2 * np.pi) - np.pi) < np.radians(4)
    # And the model the next grasps use sits on the real shirt.
    assert G.iou(G.raster(t._cloud(), GX, GY, RES), t.observe()) > 0.85


def test_first_grasp_moves_out_toward_the_cuff():
    # Run 20261208-124827: step 1 grasped 1.9 cm in from its cuff point, too far in (operator).
    t, io = _task()
    end = np.array([-0.45873170731707313, -0.5028292682926832])  # sleeve end (anchor)
    arm, sh = np.array([-0.341, -0.63]), np.array([-0.332, -0.411])
    d = 0.5 * (arm + sh) - end
    st = {"label": "1/6 Left sleeve over", "anchor": end, "close_dir": d / np.linalg.norm(d)}
    chosen = np.array([-0.44, -0.504])  # after the edge snap
    t.first_grasp_out = 0.01
    g = t.first_grasp_outward(st, chosen)
    assert np.linalg.norm(g - chosen) == pytest.approx(0.01, abs=1e-6)
    assert np.linalg.norm(g - end) < np.linalg.norm(chosen - end) - 0.009  # 1 cm nearer the cuff
    t.first_grasp_out = 0.05  # never past 5 mm short of the cuff point
    g = t.first_grasp_outward(st, chosen)
    assert float((end - g) @ (-st["close_dir"])) == pytest.approx(0.005, abs=1e-6)
    t.first_grasp_out = 0.0
    assert t.first_grasp_outward(st, chosen) is chosen


def test_before_any_fold_the_outline_keeps_its_inward_corners():
    # The flat shirt's shoulders and armpits are inward corners; bridging gaps rounded them off and
    # moved the landmarks up to 3 cm (run 20261208-132928), so the Perceive look is not closed.
    pts, m = shirt_pts()
    kept, dropped = G.cloth_components(m, 0)
    assert dropped == [] and (kept == m).all()
    closed, _ = G.cloth_components(m, CLOSE)
    assert (closed & ~m).any()  # what closing would have added: the armpit corners
