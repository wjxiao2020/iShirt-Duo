"""fold_style:=rectangle: the five-step plan and its side stance (no ROS)."""

import numpy as np
import pytest

from stretch_fold import geometry as G
from test_triangle import COLLAR_Y, H, W, landmarks, shirt_pts


def test_plan_has_five_steps_right_sleeve_first_then_side():
    steps, folds = G.plan_rectangle(landmarks())
    assert len(steps) == 5 and len(folds) == 4
    assert [s["stance"] for s in steps] == ["front"] * 2 + ["side"] * 3
    assert steps[0]["grasp"][0] > 0 > steps[1]["grasp"][0]  # right (+x) sleeve first


def test_sleeves_grasp_the_cuff_inset_and_land_on_the_body():
    """Cuff middle, inset toward the armpit; folded over the side line, so the whole sleeve is on the body."""
    steps, folds = G.plan_rectangle(landmarks(), inset=0.03)
    L = landmarks()
    pts, _ = shirt_pts()
    for k, side in ((0, "right"), (1, "left")):
        end, arm = np.array(L[f"sleeve_{side}_end"]), np.array(L[f"armpit_{side}"])
        g = steps[k]["grasp"]
        assert np.linalg.norm(g - end) == pytest.approx(0.03)
        assert np.linalg.norm(arm - g) < np.linalg.norm(arm - end)  # moved in toward the armpit
        a, b, _ = folds[steps[k]["fold"]]
        assert a == pytest.approx(arm) and (b - a) == pytest.approx([0, 1])  # side line, along the shirt
        t = G.target_for(g, folds[steps[k]["fold"]])
        assert abs(t[0]) < W / 2  # placed on the body
    out = G.apply_folds(pts, folds[:2])
    assert np.abs(out[:, 0]).max() == pytest.approx(W / 2, abs=0.01)  # no sleeve left outside the body


def test_inset_never_passes_the_armpit():
    L = landmarks()
    L["sleeve_right_end"] = [W / 2 + 0.02, COLLAR_Y - 0.09]  # a stub sleeve, 2 cm out
    steps, _ = G.plan_rectangle(L, inset=0.05)
    assert steps[0]["grasp"][0] > W / 2  # still on the sleeve


def test_left_half_goes_onto_the_right_half():
    steps, folds = G.plan_rectangle(landmarks(), inset=0.015)
    L = landmarks()
    sh = G.target_for(steps[2]["grasp"], folds[steps[2]["fold"]])
    hem = G.target_for(steps[3]["grasp"], folds[steps[3]["fold"]])
    assert sh == pytest.approx(np.array(L["shoulder_right"]) + [-0.015, -0.015], abs=0.005)
    assert hem == pytest.approx([W / 2 - 0.015, COLLAR_Y - H + 0.015], abs=0.005)
    assert steps[2]["fold"] == steps[3]["fold"]  # one fold, two pinches


def test_collar_goes_down_to_the_hem():
    steps, folds = G.plan_rectangle(landmarks())
    g = steps[4]["grasp"]
    t = G.target_for(g, folds[steps[4]["fold"]])
    assert g[0] == pytest.approx(W / 4) and t[0] == pytest.approx(W / 4)
    assert g[1] > COLLAR_Y - H / 2 > t[1] >= COLLAR_Y - H  # from the top half onto the bottom half


def test_fold_ends_a_half_by_half_rectangle():
    _, folds = G.plan_rectangle(landmarks())
    pts, _ = shirt_pts()
    out = G.apply_folds(pts, folds)
    assert np.ptp(out[:, 0]) == pytest.approx(W / 2, abs=0.02)
    assert np.ptp(out[:, 1]) == pytest.approx(H / 2, abs=0.03)
    assert out[:, 0].min() == pytest.approx(0.0, abs=0.01)  # on the right half
    # Rectangular: the bounding box is almost all cloth.
    res = 0.005
    cells = {(int(x // res), int(y // res)) for x, y in out}
    assert len(cells) * res * res / (np.ptp(out[:, 0]) * np.ptp(out[:, 1])) > 0.9


def test_half_fold_is_required():
    steps, _ = G.plan_rectangle(landmarks())
    assert [k for k, st in enumerate(steps) if st.get("required")] == [2, 3]


def test_side_steps_reach_straight_out_from_the_side_stance():
    """From the shirt's -x side, steps 3-4 grasp near (wrist down) and place across the shirt."""
    steps, folds = G.plan_rectangle(landmarks())
    pts, _ = shirt_pts()
    cloud = G.apply_folds(pts, folds[:2])
    sp = G.side_stance(cloud, np.array([1.0, 0.0]), 0.25, max_far=0.75, min_standoff=0.21)
    for k in (2, 3):
        g, t = steps[k]["grasp"], G.target_for(steps[k]["grasp"], folds[steps[k]["fold"]])
        out = -G.to_frame(np.array([g, t]), sp["pose"])[:, 1]  # distance out on the arm side
        assert 0.12 <= out[0] <= 0.40 and out[0] < out[1] <= 0.77


# ---- stances and wheel clearance (FoldTask, no ROS node)

def _rect_task(ext_max=0.75, clearance=0.08):
    import test_triangle as T
    t, io = T._task()
    t.fold_style, t.collar_first, t.max_steps = "rectangle", True, 8
    t.steps, t.folds = G.plan_rectangle(t.landmarks)
    t.base_cloth_clearance = clearance
    t._base_half_width_param = 0.18
    io.ext_max = ext_max
    io.ik = lambda p, pitch=None: (p[0] - io.x, -0.12 - p[1], p[2] + 0.2)  # gantry: base x, extension, lift
    io.lift_lo = lambda pitch=None: 0.0
    io.lift_range = (0.0, 1.1)
    io.reachable = lambda p, margin=0.0, pitch=None: -margin <= io.ik(p)[1] <= io.ext_max + margin
    t.reach_z_min = {}
    return t, io


def test_every_step_from_the_front_when_in_reach():
    t, io = _rect_task(ext_max=0.75)  # reaches 0.12-0.87 m out: the whole test shirt
    t.choose_stances()
    assert [s["stance"] for s in t.steps] == ["front"] * 5


def test_half_fold_moves_to_the_side_together_when_the_hem_is_out_of_reach():
    t, io = _rect_task(ext_max=0.55)  # reaches 0.12-0.67 m out: shoulders yes, hem (0.75) no
    t.choose_stances()
    assert [s["stance"] for s in t.steps] == ["front", "front", "side", "side", "side"]


def test_real_clearance_refuses_a_collar_at_0_20():
    """A collar 0.20 m out leaves 2 cm between the base's side (0.18) and the cloth: under the
    8 cm aimed for, but clear of it, so it drives on with a tight_clearance warning. Only a shirt
    under the base's path stops the run."""
    t, io = _rect_task(ext_max=0.75)
    t.choose_stances()
    errors, seen = [], []
    t.log.error = lambda msg: errors.append(msg)
    t.ev = lambda kind, **d: seen.append(kind)
    io.base_xy_yaw = lambda: (0.0, 0.0, 0.0)
    io.base_footprint = lambda: {"x_min": -0.29, "x_max": 0.06, "half_width": 0.18, "turn_radius": 0.34}
    assert t.front_clearance_ok() is True and "tight_clearance" in seen
    t.flat_pts = t.flat_pts + [0.0, 0.05]  # 5 cm toward the robot: 3 cm under the base
    assert t.front_clearance_ok() is False
    assert "move the shirt 4 cm away from the robot" in errors[-1]


# ---- far_stance:=bottom: steps out of reach from the front are folded from beyond the hem

def _bottom_task(ext_max=0.55):
    t, io = _rect_task(ext_max=ext_max)
    t.far_stance = "bottom"
    t.bottom_route = "auto"
    io.base_xy_yaw = lambda: (0.0, 0.0, 0.0)
    io.base_footprint = lambda: {"x_min": -0.29, "x_max": 0.06, "half_width": 0.18, "turn_radius": 0.34}
    io.offs = {}
    return t, io


def test_bottom_splits_the_half_fold_shoulder_here_hem_from_the_hem():
    t, io = _bottom_task(ext_max=0.55)  # shoulders in reach, hem (0.75) not
    t.choose_stances()
    assert [s["stance"] for s in t.steps] == ["front"] * 3 + ["side"] * 2


def test_bottom_stance_faces_the_hem_and_routes_around_the_shirt():
    steps, folds = G.plan_rectangle(landmarks())
    pts, _ = shirt_pts()
    shift = np.array([0.0, -0.07])  # placed with the front clearance (test_real_clearance_refuses_a_collar_at_0_20)
    cloud = G.apply_folds(pts, folds[:2]) + shift
    steps = [{**st, "grasp": st["grasp"] + shift} for st in steps]
    folds = [tuple(np.asarray(p_) + shift for p_ in f) for f in folds]
    _, _, v, _, _ = G.shirt_axes(landmarks())
    sp = G.bottom_stance(cloud, v, 0.26, base_xy=(0.0, 0.0), turn_clear=0.42)
    hem_y = cloud[:, 1].min()
    assert sp["pose"][1] == pytest.approx(hem_y - 0.26) and abs(abs(sp["pose"][2]) - np.pi) < 1e-6
    for k in (3, 4):  # hem corner and collar: on the arm side (-y of the base), hem corner near
        g, tg = steps[k]["grasp"], G.target_for(steps[k]["grasp"], folds[steps[k]["fold"]])
        out = -G.to_frame(np.array([g, tg]), sp["pose"])[:, 1]
        assert (out > 0.2).all()
    assert -G.to_frame(np.array([steps[3]["grasp"]]), sp["pose"])[0, 1] < 0.35
    (x1, y1), (x2, y2) = sp["route"]
    assert y1 == 0.0 and x1 == x2 and y2 == pytest.approx(sp["pose"][1])
    assert G.route_problems(cloud, (0.0, 0.0), sp["route"], sp["pose"][:2], 0.18, 0.42, 0.08) == []


def test_route_problems_sees_cloth_in_the_way():
    cloud = np.array([[0.5, -0.1]])
    p = G.route_problems(cloud, (0.0, 0.0), [(1.0, 0.0)], (1.0, -1.0), 0.18, 0.42, 0.08)
    assert any(s.startswith("leg 1") for s in p)


def test_bottom_route_goes_around_the_other_end_when_the_near_one_is_blocked():
    t, io = _bottom_task()
    pts, _ = shirt_pts()
    cloud = pts + [0.0, -0.07]
    _, _, v, _, _ = G.shirt_axes(t.landmarks)
    t.side = G.bottom_stance(cloud, v, 0.26, base_xy=(0.0, 0.0), turn_clear=0.42)
    near_x = t.side["route"][0][0]
    blocker = np.array([[near_x - 0.1 * np.sign(near_x), -0.05]])  # cloth on the drive line toward the near end
    assert t.side_clearance(np.vstack([cloud, blocker])) == []
    assert np.sign(t.side["route"][0][0]) == -np.sign(near_x)


def test_flap_depth_says_which_side_of_the_fold_line():
    from stretch_fold import fold_node
    fold = (np.array([0.1, 0.0]), np.array([0.1, 1.0]), np.array([0.2, 0.5]))  # flap at x > 0.1
    assert fold_node.FoldTask.flap_depth([0.15, 0.3], fold) == pytest.approx(0.05)
    assert fold_node.FoldTask.flap_depth([0.105, 0.3], fold) < fold_node.FoldTask.FLAP_MIN  # the bad snap (< 1 cm)
    assert fold_node.FoldTask.flap_depth([0.114, 0.3], fold) > fold_node.FoldTask.FLAP_MIN  # run 131505 second sleeve
    assert fold_node.FoldTask.flap_depth([0.0, 0.3], fold) < 0


def test_centre_on_moves_a_model_that_is_far_off_onto_the_seen_cloth():
    """Run 20261202-132333: after the drive to the hem the model sat 11 cm off, past realign's search."""
    import test_triangle as T
    t, io = T._task()
    t.folds_done = []
    t._save = lambda: None
    seen = G.raster(t._cloud() + [0.0, -0.20], T.GX, T.GY, T.RES)
    d = t.centre_on(seen, "test")
    assert d == pytest.approx([0.0, -0.20], abs=0.02)
    assert G.iou(G.raster(t._cloud(), T.GX, T.GY, T.RES), seen) > 0.8


def test_bottom_route_runs_its_last_leg_along_a_tilted_hem_at_the_standoff():
    """Run 20261207-164208: the shirt lay 5 degrees off square. The second turn point sat at the
    stance's y, so the last leg (driven along the stance heading) ran 6 cm closer to the hem than the
    standoff, and the clearance check, which measured the diagonal, refused it by 1 cm."""
    pts, _ = shirt_pts()
    _, folds = G.plan_rectangle(landmarks())
    a = np.radians(5.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    cloud = (G.apply_folds(pts, folds[:2]) - [0.0, COLLAR_Y]) @ R.T + [0.0, COLLAR_Y - 0.10]  # 3 cm more room: the tilt brings a shoulder toward the robot
    v = R @ np.array([0.0, 1.0])
    sp = G.bottom_stance(cloud, v, 0.26, base_xy=(0.0, 0.0), turn_clear=0.42)
    (x1, y1), (x2, y2) = sp["route"]
    px, py, yaw = sp["pose"]
    h = np.array([np.cos(yaw), np.sin(yaw)])
    leg = np.array([px - x2, py - y2])
    assert abs(leg[0] * h[1] - leg[1] * h[0]) < 1e-9  # the last leg runs along the stance heading
    assert G.route_problems(cloud, (0.0, 0.0), sp["route"], (px, py), 0.18, 0.42, 0.08) == []
    # Every point of the driven last leg stays the standoff off the hem.
    for s in np.linspace(0, 1, 21):
        p = np.array([x2, y2]) + s * leg
        assert float(np.min((cloud - p) @ (R @ np.array([0.0, 1.0])))) == pytest.approx(0.26, abs=1e-6)
