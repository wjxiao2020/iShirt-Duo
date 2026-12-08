"""Triangle plan: sleeves fold over parallel lines at the side seams; the last fold grasps the
middle of the side as seen (no ROS)."""

import numpy as np
import pytest

from stretch_fold import geometry as G

RES = 0.003
GRID = ((-0.8, 0.8), (-1.2, 0.0), RES)
W, H = 0.50, 0.55
COLLAR_Y = -0.20


def landmarks(sh_in=0.03):
    hem_y = COLLAR_Y - H
    return {"hem_left": [-W / 2, hem_y], "hem_right": [W / 2, hem_y],
            "shoulder_left": [-W / 2 + sh_in, COLLAR_Y], "shoulder_right": [W / 2 - sh_in, COLLAR_Y],
            "armpit_left": [-W / 2, COLLAR_Y - 0.16], "armpit_right": [W / 2, COLLAR_Y - 0.16],
            "sleeve_left_end": [-W / 2 - 0.16, COLLAR_Y - 0.09], "sleeve_right_end": [W / 2 + 0.16, COLLAR_Y - 0.09]}


def shirt_pts():
    xs, ys = np.arange(*GRID[0], RES), np.arange(*GRID[1], RES)
    X, Y = np.meshgrid(xs, ys)
    body = (np.abs(X) <= W / 2) & (Y <= COLLAR_Y) & (Y >= COLLAR_Y - H)
    sleeves = (np.abs(X) > W / 2) & (np.abs(X) <= W / 2 + 0.16) & (Y <= COLLAR_Y - 0.02) & (Y >= COLLAR_Y - 0.16)
    m = body | sleeves
    return np.c_[X[m], Y[m]]


def test_sleeve_fold_lines_are_parallel_to_the_centre_line_at_the_side_seams():
    steps, folds = G.plan_triangle(landmarks(sh_in=0.06))  # shoulders well in: the old lines slanted
    _, u, v, _, _ = G.shirt_axes(landmarks())
    for k, sx in ((0, -W / 2), (1, W / 2)):
        a, b, _ = folds[steps[k]["fold"]]
        d = (b - a) / np.linalg.norm(b - a)
        assert abs(d @ u) < 1e-9  # along v
        assert a[0] == pytest.approx(sx) and b[0] == pytest.approx(sx)


def test_sleeve_grasp_is_in_from_the_cuff_across_its_edge_and_lands_on_the_body():
    L = landmarks()
    steps, folds = G.plan_triangle(L)
    for k, name, sgn in ((0, "left", 1.0), (1, "right", -1.0)):
        g, end = steps[k]["grasp"], np.asarray(L[f"sleeve_{name}_end"])
        assert g - end == pytest.approx([sgn * 0.015, 0.0])
        assert steps[k]["close_dir"] == pytest.approx([sgn, 0.0])
        t = G.target_for(g, folds[steps[k]["fold"]])
        assert abs(t[0]) < W / 2 and t[1] == pytest.approx(g[1])


def test_only_the_sleeves_move_in_the_sleeve_folds():
    pts = shirt_pts()
    steps, folds = G.plan_triangle(landmarks())
    out = G.apply_folds(pts, folds[:2])
    body = np.abs(pts[:, 0]) <= W / 2
    assert out[body] == pytest.approx(pts[body])  # no body cloth on a flap side
    assert np.abs(out[:, 0]).max() <= W / 2 + 1e-9  # both sleeves now inside the sides


def test_the_last_step_grasps_the_middle_of_the_side_as_seen():
    steps, folds = G.plan_triangle(landmarks())
    assert steps[5].get("edge_mid") and not any(s.get("edge_mid") for s in steps[:5])
    fold = folds[steps[5]["fold"]]
    stack = G.apply_folds(shirt_pts(), folds[:5])
    for shift in (0.0, 0.05):  # the stack where the model puts it, then slid 5 cm up the line
        obs = G.raster(stack + [0.0, shift], *GRID)
        anchor, grasp = G.edge_middle(obs, GRID, fold)
        y = stack[stack[:, 0] < 0][:, 1] + shift
        assert anchor[1] == pytest.approx(0.5 * (np.percentile(y, 1) + np.percentile(y, 99)), abs=0.01)
        assert anchor[0] == pytest.approx(stack[:, 0].min(), abs=0.01)  # on the left edge
        assert grasp == pytest.approx(anchor + [0.015, 0.0])


def test_edge_middle_gives_up_on_too_little_cloth():
    steps, folds = G.plan_triangle(landmarks())
    obs = G.raster(np.array([[-0.1, -0.5]]), *GRID)
    assert G.edge_middle(obs, GRID, folds[5]) is None
