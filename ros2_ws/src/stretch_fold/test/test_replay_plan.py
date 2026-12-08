"""replay's plan check: the current planner on a recorded Perceive look (here a synthetic one)."""

import numpy as np

from stretch_fold import geometry as G
from stretch_fold import perception as P
from stretch_fold import replay as RP

GRID = (P.GRID_X, P.GRID_Y, P.GRID_RES)


def _shirt():
    """A flat tee, collar toward the robot 0.32 m out (the synthetic one of test_triangle)."""
    import importlib
    T = importlib.import_module("test_triangle")
    pts, _ = T.shirt_pts()
    return G.raster(pts + [0.0, -0.12], *GRID)


def test_a_flat_shirt_plans_with_a_roll_for_every_step():
    p = RP.replay_plan([], {1: (_shirt(), "perceive")})
    assert p["plans"] and p["assumed"] == ["wrist-down gantry offset"]
    assert len(p["steps"]) == 6
    assert all(-90 < s["roll_deg"] <= 90 for s in p["steps"])
    assert all(s["close_vs_fold_normal_deg"] < 1e-6 for s in p["steps"][2:])  # corners, tip, edge
    assert all(s["in_reach"] is not False for s in p["steps"])
    assert p["stance"]["problems"] == []


def test_a_strip_of_tape_by_the_base_only_plans_once_dropped():
    # Runs 20261207-164945 / 165538: a red strip 10 cm from the base stopped the plan as cloth under it.
    bev = _shirt()
    tape = G.raster(np.array([[x, -0.20] for x in np.arange(-0.10, -0.04, 0.003)]), *GRID)
    p = RP.replay_plan([], {1: (bev | tape, "perceive")})
    assert not p["plans"] and any("move the shirt" in w for w in p["why"])
    kept, dropped = G.cloth_components(bev | tape, round(0.02 / GRID[2]))
    assert dropped and RP.replay_plan([], {1: (kept, "perceive")})["plans"]


def test_folded_sleeves_stay_inside_the_sides_so_only_the_shirt_itself_can_be_too_near():
    # With the sleeves folded over the armpit-shoulder line, they slanted in toward the collar (the
    # robot's side), and a shirt 0.30 m out was stopped before the first fold: the drive around
    # the shirt would pass the folded sleeves too close. Folded parallel to the centre line at the
    # side seams, they lie inside the body and come no nearer the robot than it, so that shirt
    # plans, and a shirt really too near is stopped by the front clearance before anything moves.
    import importlib
    T = importlib.import_module("test_triangle")
    pts, _ = T.shirt_pts()
    p = RP.replay_plan([], {1: (G.raster(pts + [0.0, -0.10], *GRID), "perceive")})
    assert p["plans"], p["why"]
    p = RP.replay_plan([], {1: (G.raster(pts + [0.0, -0.05], *GRID), "perceive")})
    assert not p["plans"] and any("move the shirt" in w for w in p["why"])
