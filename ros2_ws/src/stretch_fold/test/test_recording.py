"""Run recording and offline replay.

The replay test renders a synthetic overhead camera image (and depth) of a flat shirt on the floor,
records it the way the fold node does, and checks that replay recovers the recorded landmarks and
grasp margins.
"""

import json
import sys

import cv2
import numpy as np
import pytest

from stretch_fold import perception as P
from stretch_fold import runlog as RL

FLOOR_Z = 0.0
SHIRT_POSE = {"center": (0.03, -0.42), "yaw": 0.12, "scale": 0.97}
NAMES = ("hem_left", "hem_right", "armpit_right", "sleeve_right_low", "sleeve_right_high", "shoulder_right",
         "collar_right", "collar_center", "collar_left", "shoulder_left", "sleeve_left_high", "sleeve_left_low",
         "armpit_left")


def _shirt_polygon(center, yaw, scale):
    """P.SHIRT_OUTLINE laid on the floor, collar toward the robot (+y), turned by yaw. Landmark names
    follow the detector: left/right as for a shirt laid hem toward the robot, turned 180 degrees."""
    o = P.SHIRT_OUTLINE * scale * [1.0, -1.0]  # canonical: hem toward the robot (+y)
    o = o - [0.0, 0.5 * (o[:, 1].min() + o[:, 1].max())]
    c, s_ = np.cos(yaw + np.pi), np.sin(yaw + np.pi)
    return o @ np.array([[c, -s_], [s_, c]]).T + np.asarray(center)


def _true_landmarks(poly):
    L = dict(zip(NAMES, poly))
    for side in ("left", "right"):
        L[f"sleeve_{side}_end"] = 0.5 * (L[f"sleeve_{side}_high"] + L[f"sleeve_{side}_low"])
    return L


def _overhead_image(poly, height=1.0, w=640, h=480, f=300.0):
    """Red shirt on a white floor seen by a camera looking straight down (pinhole, no noise), and
    the aligned depth (metres)."""
    bev = np.zeros((len(np.arange(*P.GRID_Y, P.GRID_RES)), len(np.arange(*P.GRID_X, P.GRID_RES))), np.uint8)
    px = np.round((poly - [P.GRID_X[0], P.GRID_Y[0]]) / P.GRID_RES).astype(np.int32)
    cv2.fillPoly(bev, [px], 1)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    R = np.diag([1.0, -1.0, -1.0])  # optical frame: z down, x along world x, y along world -y
    t = np.array([0.0, -0.42, FLOOR_Z + height])
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T @ R.T
    xy = t[:2] + rays[..., :2] * ((FLOOR_Z - t[2]) / rays[..., 2])[..., None]
    col = np.floor((xy[..., 0] - P.GRID_X[0]) / P.GRID_RES).astype(int)
    row = np.floor((xy[..., 1] - P.GRID_Y[0]) / P.GRID_RES).astype(int)
    ok = (row >= 0) & (row < bev.shape[0]) & (col >= 0) & (col < bev.shape[1])
    on = np.zeros((h, w), bool)
    on[ok] = bev[row[ok], col[ok]].astype(bool)
    img = np.full((h, w, 3), 235, np.uint8)
    img[on] = (205, 55, 45)
    depth = np.full((h, w), height)
    depth[:40], depth[-40:], depth[:, :40], depth[:, -40:] = np.nan, np.nan, np.nan, np.nan  # floor ends in view
    return img, depth, K, R, t


@pytest.fixture
def recorded_run(tmp_path):
    """A one-observation run recorded with RunLog, plus the true landmarks of its shirt."""
    poly = _shirt_polygon(**SHIRT_POSE)
    img, depth, K, R, t = _overhead_image(poly)
    rl = RL.RunLog(tmp_path / "run")
    rl.start(params={"grasp_check": "none"}, meta={"shirt": "synthetic"})
    rl.capture(img, K, R, t, depth=depth, obs=1, look=0, purpose="perceive", table_z=FLOOR_Z)
    recorded = _true_landmarks(poly)
    rl.event("perceive", obs=1, landmarks=recorded, mask_cells=0)
    rl.event("gripper_calibration", empty=-0.243, margin=0.05)
    rl.event("grasp_check", step="1/7 Left sleeve in", finger=-0.063, empty=-0.243, margin=0.05, held=True)
    rl.event("grasp_check", step="7/7 Hem up", finger=-0.244, empty=-0.243, margin=0.05, held=False)
    rl.event("at_grasp", step="1/7", planned=[0.1, -0.5, 0.75], measured=[0.102, -0.499, 0.758], base=[0, 0, 0])
    rl.finish({"status": "SUCCESS"})
    rl.close()
    (tmp_path / "run" / "plan.json").write_text(json.dumps({"landmarks": RL._jsonable(recorded)}))
    return tmp_path / "run", recorded


def test_run_record_has_params_outcome_and_events(recorded_run):
    run, _ = recorded_run
    doc = json.loads((run / "run.json").read_text())
    assert doc["params"] == {"grasp_check": "none"} and doc["meta"] == {"shirt": "synthetic"}
    assert doc["outcome"]["status"] == "SUCCESS" and doc["label"]["success"] is None
    kinds = [e["kind"] for e in RL.read_events(run)]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end" and "capture" in kinds


def test_capture_round_trips_image_and_camera_pose(recorded_run):
    run, _ = recorded_run
    (cap,) = RL.read_captures(run)
    assert cap["rgb"].shape == (480, 640, 3) and cap["obs"] == 1 and cap["purpose"] == "perceive"
    np.testing.assert_allclose(cap["R"], np.diag([1.0, -1.0, -1.0]))
    np.testing.assert_allclose(cap["t"], [0.0, -0.42, FLOOR_Z + 1.0])
    assert cap["depth_m"].shape == (480, 640) and np.nanmax(np.abs(cap["depth_m"] - 1.0)) < 1e-3
    assert np.isnan(cap["depth_m"][0, 0])


def test_replay_recovers_recorded_landmarks_from_saved_images(recorded_run):
    from stretch_fold.replay import replay

    run, _ = recorded_run
    r = replay(run)
    (obs,) = r["perception"]["observations"]
    assert "error" not in obs
    assert obs["landmark_change_max_cm"] < 3.0  # same detector, clean image: within a couple of cm
    assert (run / "replay.json").exists()


def test_replay_suggests_grasp_margin_and_counts_changed_decisions(recorded_run):
    from stretch_fold.replay import replay

    run, _ = recorded_run
    g = replay(run, margin=0.25)["grasp"]
    assert g["suggested_margin"] == pytest.approx(0.09, abs=1e-3)  # halfway from -0.243 to -0.063
    assert g["with_margin"]["decisions_changed"] == 1  # the held -0.063 reading would read as empty


def test_label_run_stores_the_human_judgement(recorded_run, monkeypatch):
    run, _ = recorded_run
    monkeypatch.setattr(sys, "argv", ["label_run", str(run), "--success", "no", "--notes", "hem missed"])
    RL.label_main()
    label = json.loads((run / "run.json").read_text())["label"]
    assert label["success"] is False and label["notes"] == "hem missed"
