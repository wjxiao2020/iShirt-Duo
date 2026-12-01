"""Plan stops before the first fold when a later step is out of reach (run 131535)."""

import types

import pytest

fold_node = pytest.importorskip("stretch_fold.fold_node")
G = fold_node.G


def _task(far_y, skip=False):
    fold = ([0.0, -0.6], [0.0, -0.9], [0.1, -0.7])
    steps = [{"label": "near", "grasp": [0.1, -0.5], "fold": 0}, {"label": "far", "grasp": [0.1, far_y], "fold": 0}]
    errors, events = [], []
    t = types.SimpleNamespace(
        steps=steps, folds=[fold], skip_unreachable=skip, pitches=[fold_node.PITCH_DOWN, -1.05],
        io=types.SimpleNamespace(ext_max=0.52, offs={-1.05: [0.0, -0.256, -0.1]}),
        log=types.SimpleNamespace(error=errors.append, warn=errors.append),
        ev=lambda kind, **d: events.append((kind, d)))
    t.check_reach = lambda k: -steps[k]["grasp"][1] <= 0.776
    t.reach_planned = t.check_reach
    return t, errors, events


def test_far_step_fails_the_plan_with_how_far_to_move():
    t, errors, events = _task(-0.86)
    assert fold_node.FoldTask.plan_in_reach(t) is False
    assert "far" in errors[0] and "0.11 m toward the robot" in errors[0]
    assert events[0][1]["reach_m"] == pytest.approx(0.776)


def test_skip_unreachable_lets_the_plan_through():
    t, _, _ = _task(-0.86, skip=True)
    assert fold_node.FoldTask.plan_in_reach(t) is True


def test_all_in_reach_passes():
    t, errors, _ = _task(-0.70)
    assert fold_node.FoldTask.plan_in_reach(t) is True and not errors
