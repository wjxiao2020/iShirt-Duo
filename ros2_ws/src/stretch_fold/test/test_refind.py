"""Re-finding a step on the folded cloth as it looks (refind.py), not as the fold model predicts it."""

import numpy as np
import pytest

from stretch_fold import geometry as G
from stretch_fold import refind as RF
from test_triangle import GX, GY, RES, landmarks, shirt_pts

GRID = (GX, GY, RES)


def _off(fold, shift, deg):
    """The fold as the cloth really took it: its line turned deg about its middle and shifted along its normal."""
    a, b, s = (np.asarray(p, float) for p in fold)
    m, th = 0.5 * (a + b), np.radians(deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    d = b - a
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    return (m + (a - m) @ R.T + shift * n, m + (b - m) @ R.T + shift * n, s)


def _state(k, real):
    flat, _ = shirt_pts()
    steps, folds = G.plan_triangle(landmarks())
    done = [steps[j]["fold"] for j in range(k)]
    pred = G.raster(G.apply_folds(flat, [folds[i] for i in done]), *GRID)
    obs = G.raster(G.apply_folds(flat, [real.get(i, folds[i]) for i in done]), *GRID)
    return steps[k], folds[steps[k]["fold"]], pred, obs


def _nearest_corner(mask, p):
    c = RF.outline(mask, GRID)
    k, _ = RF.corners(c)
    return float(np.min(np.linalg.norm(c[k] - p, axis=1)))


def test_a_fold_that_went_as_planned_changes_nothing():
    st, fold, pred, obs = _state(4, {})
    r, _ = RF.refind(st["anchor"], st["grasp"], fold, pred, obs, GRID)
    assert r["anchor_moved"] < 0.003 and abs(r["turn_deg"]) < 1.0
    assert np.allclose(r["grasp"], st["grasp"], atol=0.004)


def test_the_hem_tip_is_found_where_the_corners_really_landed():
    # Run 20261207-171307: after the hem corners the model was 4 cm off the triangle's tip.
    steps, folds = G.plan_triangle(landmarks())
    real = {2: _off(folds[2], 0.025, 4.0), 3: _off(folds[3], -0.02, -3.0)}
    st, fold, pred, obs = _state(4, real)
    model_err = _nearest_corner(obs, np.asarray(st["anchor"]))
    r, info = RF.refind(st["anchor"], st["grasp"], fold, pred, obs, GRID)
    assert model_err > 0.02
    assert _nearest_corner(obs, r["anchor"]) < 0.01
    assert r["how"] == "corner"
    # The fold still lays the anchor on its target, and the grasp keeps its inset from the anchor.
    assert G.target_for(r["anchor"], r["fold"]) == pytest.approx(r["target"], abs=1e-6)
    assert np.linalg.norm(r["grasp"] - r["anchor"]) == pytest.approx(np.linalg.norm(st["grasp"] - st["anchor"]), abs=1e-6)


def test_a_left_edge_off_the_model_is_found_on_the_real_edge():
    steps, folds = G.plan_triangle(landmarks())
    real = {4: _off(folds[4], 0.03, 0.0)}  # the tip went 3 cm short: the left edge is shorter
    st, fold, pred, obs = _state(5, real)
    r, _ = RF.refind(st["anchor"], st["grasp"], fold, pred, obs, GRID)
    edge = RF.outline(obs, GRID)
    assert float(np.min(np.linalg.norm(edge - r["anchor"], axis=1))) < 0.01


def test_a_shape_nothing_like_the_model_keeps_the_model_step():
    st, fold, pred, _ = _state(4, {})
    blob = np.zeros_like(pred)
    blob[100:140, 200:240] = True  # a wad of cloth somewhere else
    r, info = RF.refind(st["anchor"], st["grasp"], fold, pred, blob, GRID)
    assert r is None and info["why"]


pytest.importorskip("rclpy")
from stretch_fold.arm import PITCH_DOWN  # noqa: E402


def test_do_step_grasps_the_re_found_tip():
    from test_triangle import _task
    t, io = _task()
    t.refind_on, t._refound, t.n_obs, t._save = True, {}, 0, lambda: None
    t.folds_done = [0, 1, 2, 3]
    real = {2: _off(t.folds[2], 0.025, 4.0), 3: _off(t.folds[3], -0.02, -3.0)}
    flat = t.flat_pts

    def observe(purpose, looks=None, **kw):
        t.n_obs += 1
        return G.raster(G.apply_folds(flat, [real.get(i, t.folds[i]) for i in t.folds_done]), *GRID)

    t.observe = observe
    t.obs_folds = t.realigned_folds = 0
    t.attempts, t.grasp_failures, t.skipped_steps, t.grasp_miss_m = {}, [], set(), 0.03
    t.view = type("V", (), {})()
    t.realign = lambda obs, why, **kw: None  # the rigid fit is tested elsewhere
    events, seen = [], []
    t.ev = lambda kind, **d: events.append((kind, d))
    t.step_pitches = lambda g, tgt: (PITCH_DOWN, PITCH_DOWN)
    t.pick_place = lambda grasp, tgt, label, low=False, **kw: seen.append(np.asarray(grasp))
    planned = np.asarray(t.steps[4]["grasp"], float)
    before = observe("reference")  # the cloth before this step folds it
    t.n_obs = 0
    assert t.do_step(4) is True
    ev = dict(events)["refind"]
    assert ev["applied"] and ev["how"] == "corner" and ev["anchor_cm"] > 2.0
    assert _nearest_corner(before, np.asarray(t.steps[4]["anchor"])) < 0.01
    assert np.linalg.norm(seen[0] - planned) > 0.01  # it did not grasp where the model said
