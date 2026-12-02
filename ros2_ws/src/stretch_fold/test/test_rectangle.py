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


def test_left_half_goes_onto_the_right_half():
    steps, folds = G.plan_rectangle(landmarks())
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
