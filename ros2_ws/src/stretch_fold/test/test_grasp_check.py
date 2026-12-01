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
