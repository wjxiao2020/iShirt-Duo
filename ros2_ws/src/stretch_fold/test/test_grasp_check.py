"""Post-lift grasp check: finger position vs the empty-close position measured at start-up."""

import types

import pytest

fold_node = pytest.importorskip("stretch_fold.fold_node")


def _task(finger, empty=-0.243, margin=0.05, mode="gripper_pos"):
    log = types.SimpleNamespace(info=lambda *a: None)
    io = types.SimpleNamespace(gripper=lambda closed: None, gripper_pos=lambda: finger)
    return types.SimpleNamespace(grasp_check=mode, grip_empty=empty, grasp_held_margin=margin, io=io, log=log,
                                 ev=lambda kind, **d: None, pinch_calibration=False, margin_calibrated=False,
                                 pinch_min_delta=0.002, grasp_vision="none")


def test_cloth_between_fingers_counts_as_held():
    assert fold_node.FoldTask.holding(_task(finger=-0.063)) is True  # value seen in the ROS sim run


def test_fingers_at_empty_close_count_as_empty():
    assert fold_node.FoldTask.holding(_task(finger=-0.240)) is False


def test_check_off_or_uncalibrated_gives_no_verdict():
    assert fold_node.FoldTask.holding(_task(finger=-0.063, mode="none")) is None
    assert fold_node.FoldTask.holding(_task(finger=-0.063, empty=None)) is None


def test_record_mode_still_checks():
    assert fold_node.FoldTask.holding(_task(finger=-0.240, mode="record")) is False
    assert fold_node.FoldTask.holding(_task(finger=-0.063, mode="record")) is True


def test_gripper_frame_recorded_at_the_closed_pinch(tmp_path):
    """Raw D405 depth + pose saved before any lift (data for a no-lift grasp check)."""
    import json as _json
    import types as _types
    import numpy as _np
    fn = pytest.importorskip("stretch_fold.fold_node")
    t = object.__new__(fn.FoldTask)
    t.rl, t.grasp_vision, events = _types.SimpleNamespace(dir=tmp_path), "require", []
    t.ev = lambda kind, **d: events.append((kind, d))
    depth = _np.full((4, 6), 0.20)
    t.io = _types.SimpleNamespace(capture_gripper_depth=lambda timeout=3.0: (depth, _np.eye(3), _np.eye(3), _np.zeros(3)),
                                  grasp_point=lambda: _np.array([0.1, -0.4, 0.01]))
    t.record_gripper_frame("3/8 Left hem corner", "closed")
    meta = _json.loads((tmp_path / "captures" / "grip001_closed.json").read_text())
    assert meta["step"] == "3/8 Left hem corner" and meta["grasp"] == pytest.approx([0.1, -0.4, 0.01])
    assert (tmp_path / "captures" / "grip001_closed_depth.png").exists()
    t.io.capture_gripper_depth = lambda timeout=3.0: (_ for _ in ()).throw(fn.MotionError("no camera"))
    t.record_gripper_frame("4/8", "closed")  # never raises
    assert "error" in events[-1][1]
