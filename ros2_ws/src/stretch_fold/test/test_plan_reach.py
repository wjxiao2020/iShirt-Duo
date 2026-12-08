"""Plan stops before the first fold when a later step is out of reach (run 131535)."""

import types

import pytest

pytest.importorskip("rclpy")
from stretch_fold.arm import PITCH_DOWN  # noqa: E402
from stretch_fold.task import FoldTask  # noqa: E402


def _task(far_y):
    fold = ([0.0, -0.6], [0.0, -0.9], [0.1, -0.7])
    steps = [{"label": "near", "grasp": [0.1, -0.5], "fold": 0}, {"label": "far", "grasp": [0.1, far_y], "fold": 0}]
    errors, events = [], []
    t = types.SimpleNamespace(
        steps=steps, folds=[fold], pitches=[PITCH_DOWN, -1.05], table_z=0.0, layer_t=0.002, grasp_dz=0.0,
        io=types.SimpleNamespace(ext_max=0.52, offs={-1.05: [0.0, -0.256, -0.1]}, lift_range=(0.1, 1.09)),
        log=types.SimpleNamespace(error=errors.append, warn=errors.append),
        ev=lambda kind, **d: events.append((kind, d)))
    t.check_reach = lambda k: -steps[k]["grasp"][1] <= 0.776
    t.reach_planned = t.check_reach
    t.side, t.skipped_steps = None, set()
    t.base_keepout = lambda: 0.26
    t.later_side_step = lambda k: FoldTask.later_side_step(t, k)
    for name in ("spans", "grasp_z"):
        setattr(t, name, getattr(FoldTask, name).__get__(t))
    return t, errors, events


def test_far_side_step_only_warns_before_the_move():
    # The first folds are done from the front; a side-stance step is checked again after Reposition.
    t, errors, events = _task(-0.86)
    t.steps[1]["stance"], t.side = "side", {"pose": [0.0, 0.0, 0.0]}
    assert FoldTask.plan_in_reach(t) is True
    assert [k for k, _ in events] == ["plan_side_reach_warning"]


def test_far_front_step_still_fails_with_a_side_stance_planned():
    t, _, _ = _task(-0.86)
    t.steps.append({"label": "side", "grasp": [0.1, -0.5], "fold": 0, "stance": "side"})
    t.side = {"pose": [0.0, 0.0, 0.0]}
    assert FoldTask.plan_in_reach(t) is False


def test_far_step_fails_the_plan_with_how_far_to_move():
    t, errors, events = _task(-0.86)
    assert FoldTask.plan_in_reach(t) is False
    # The arm reaches 0.746 m: 3 cm inside full extension (0.52 + 0.256).
    assert "far" in errors[0] and "0.14 m toward the robot" in errors[0]
    assert events[0][1]["reach_m"] == pytest.approx(0.746)


def test_all_in_reach_passes():
    t, errors, _ = _task(-0.70)
    assert FoldTask.plan_in_reach(t) is True and not errors
