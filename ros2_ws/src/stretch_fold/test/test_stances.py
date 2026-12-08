"""Stances, routes and the base's clearance from the cloth (FoldTask without a ROS node)."""

import numpy as np
import pytest

from stretch_fold import geometry as G
from stretch_fold.task import FoldTask
from test_triangle import COLLAR_Y, landmarks, shirt_pts


def _stance_task(ext_max=0.75, clearance=0.08):
    import test_triangle as T
    t, io = T._task()
    t.max_steps = 8
    t.base_cloth_clearance = clearance
    t._base_half_width_param = 0.18
    io.ext_max = ext_max
    io.ik = lambda p, pitch=None: (p[0] - io.x, -0.12 - p[1], p[2] + 0.2)  # gantry: base x, extension, lift
    io.lift_lo = lambda pitch=None: 0.0
    io.lift_range = (0.0, 1.1)
    io.reachable = lambda p, margin=0.0, pitch=None: -margin <= io.ik(p)[1] <= io.ext_max + margin
    return t, io


def test_real_clearance_refuses_a_collar_at_0_20():
    """F4: base_cloth_clearance is a gate. A collar 0.20 m out leaves 2 cm between the base's side
    (0.18) and the cloth: the plan stops with how far to move the shirt."""
    t, io = _stance_task(ext_max=0.75)
    errors = []
    t.log.error = lambda msg: errors.append(msg)
    io.base_xy_yaw = lambda: (0.0, 0.0, 0.0)
    io.base_footprint = lambda: {"x_min": -0.29, "x_max": 0.06, "half_width": 0.18, "turn_radius": 0.34}
    assert t.front_clearance_ok() is False
    assert "2 cm from the base's side" in errors[-1] and "move the shirt 7 cm away from the robot" in errors[-1]
    assert "past the arm's reach" not in errors[-1]
    t.flat_pts = t.flat_pts + [0.0, -0.065]  # moved as asked
    assert t.front_clearance_ok() is True


def test_front_clearance_says_when_moving_away_puts_the_sleeves_past_reach():
    t, io = _stance_task(ext_max=0.25)  # reaches 0.34 m out; the sleeve place points are 0.35 m out
    errors = []
    t.log.error = lambda msg: errors.append(msg)
    io.base_xy_yaw = lambda: (0.0, 0.0, 0.0)
    io.base_footprint = lambda: {"x_min": -0.29, "x_max": 0.06, "half_width": 0.18, "turn_radius": 0.34}
    assert t.front_clearance_ok() is False
    assert "past the arm's reach" in errors[-1]


def test_side_standoff_default_keeps_the_clearance():
    import inspect
    from stretch_fold import fold_node
    src = inspect.getsource(fold_node.FoldNode.__init__)
    standoff = float(src.split('dp("side_standoff", ')[1].split(")")[0])
    clearance = float(src.split('dp("base_cloth_clearance", ')[1].split(")")[0])
    half_width = 0.1815  # stretch-se3-3134's URDF base (RM.base_footprint)
    assert standoff >= half_width + clearance


# ---- far_stance:=bottom: steps out of reach from the front are folded from beyond the hem

def _bottom_task(ext_max=0.55):
    t, io = _stance_task(ext_max=ext_max)
    t.far_stance = "bottom"
    t.bottom_route = "auto"
    io.base_xy_yaw = lambda: (0.0, 0.0, 0.0)
    io.base_footprint = lambda: {"x_min": -0.29, "x_max": 0.06, "half_width": 0.18, "turn_radius": 0.34}
    io.offs = {}
    return t, io


def test_bottom_stance_faces_the_hem_and_routes_around_the_shirt():
    steps, folds = G.plan_triangle(landmarks())
    pts, _ = shirt_pts()
    shift = np.array([0.0, -0.07])  # placed with the front clearance (test_real_clearance_refuses_a_collar_at_0_20)
    cloud = G.apply_folds(pts, folds[:2]) + shift
    steps = [{**st, "grasp": st["grasp"] + shift} for st in steps]
    folds = [tuple(np.asarray(p_) + shift for p_ in f) for f in folds]
    _, _, v, _, _ = G.shirt_axes(landmarks())
    sp = G.bottom_stance(cloud, v, 0.26, base_xy=(0.0, 0.0), turn_clear=0.42)
    hem_y = cloud[:, 1].min()
    assert sp["pose"][1] == pytest.approx(hem_y - 0.26) and abs(abs(sp["pose"][2]) - np.pi) < 1e-6
    for k in (3, 4):  # far hem corner and tip: on the arm side (-y of the base), hem corner near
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
    fold = (np.array([0.1, 0.0]), np.array([0.1, 1.0]), np.array([0.2, 0.5]))  # flap at x > 0.1
    assert FoldTask.flap_depth([0.15, 0.3], fold) == pytest.approx(0.05)
    assert FoldTask.flap_depth([0.105, 0.3], fold) < FoldTask.FLAP_MIN  # the bad snap (< 1 cm)
    assert FoldTask.flap_depth([0.114, 0.3], fold) > FoldTask.FLAP_MIN  # run 131505 second sleeve
    assert FoldTask.flap_depth([0.0, 0.3], fold) < 0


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
    _, folds = G.plan_triangle(landmarks())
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
