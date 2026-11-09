"""Run recording, offline replay and sim seeding from a recorded run.

The replay test renders a synthetic overhead camera image of the sim shirt, records it the way
the fold node does, and checks that replay recovers the recorded landmarks and grasp margins.
"""

import json
import sys

import numpy as np
import pytest

from stretch_fold import runlog as RL
from stretch_fold import use_fold_lib

use_fold_lib()
from fold import perception as P  # noqa: E402
from fold.cloth import tshirt  # noqa: E402
from fold.fixer import oracle_bev  # noqa: E402
from fold.runs import shirt_pose_from_landmarks  # noqa: E402

TABLE_Z = 0.74
SHIRT_POSE = {"center": (0.03, -0.38), "yaw": 0.12, "scale": 0.97}


def _true_landmarks(shirt):
    return {k: shirt.verts[i, :2] for k, i in shirt.landmarks.items()}


def _overhead_image(shirt, height=1.0, w=640, h=480, f=300.0):
    """Red shirt on a white table seen by a camera looking straight down (pinhole, no noise)."""
    bev = oracle_bev(shirt.verts[:, :2], shirt.tris,
                     (len(np.arange(*P.GRID_Y, P.GRID_RES)), len(np.arange(*P.GRID_X, P.GRID_RES))))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    R = np.diag([1.0, -1.0, -1.0])  # optical frame: z down, x along world x, y along world -y
    t = np.array([0.0, -0.42, TABLE_Z + height])
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T @ R.T
    xy = t[:2] + rays[..., :2] * ((TABLE_Z - t[2]) / rays[..., 2])[..., None]
    col = np.floor((xy[..., 0] - P.GRID_X[0]) / P.GRID_RES).astype(int)
    row = np.floor((xy[..., 1] - P.GRID_Y[0]) / P.GRID_RES).astype(int)
    ok = (row >= 0) & (row < bev.shape[0]) & (col >= 0) & (col < bev.shape[1])
    on = np.zeros((h, w), bool)
    on[ok] = bev[row[ok], col[ok]]
    img = np.full((h, w, 3), 235, np.uint8)
    img[on] = (205, 55, 45)
    return img, K, R, t


@pytest.fixture
def recorded_run(tmp_path):
    """A one-observation run recorded with RunLog, plus the true landmarks of its shirt."""
    shirt = tshirt("shirt", **SHIRT_POSE)
    img, K, R, t = _overhead_image(shirt)
    rl = RL.RunLog(tmp_path / "run")
    rl.start(params={"traj": "flat"}, meta={"shirt": "synthetic"})
    rl.capture(img, K, R, t, obs=1, look=0, purpose="perceive", table_z=TABLE_Z)
    truth = _true_landmarks(shirt)
    recorded = {k: v for k, v in truth.items()}
    recorded["sleeve_left_end"] = 0.5 * (truth["sleeve_left_high"] + truth["sleeve_left_low"])
    recorded["sleeve_right_end"] = 0.5 * (truth["sleeve_right_high"] + truth["sleeve_right_low"])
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
    assert doc["params"] == {"traj": "flat"} and doc["meta"] == {"shirt": "synthetic"}
    assert doc["outcome"]["status"] == "SUCCESS" and doc["label"]["success"] is None
    kinds = [e["kind"] for e in RL.read_events(run)]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end" and "capture" in kinds


def test_capture_round_trips_image_and_camera_pose(recorded_run):
    run, _ = recorded_run
    (cap,) = RL.read_captures(run)
    assert cap["rgb"].shape == (480, 640, 3) and cap["obs"] == 1 and cap["purpose"] == "perceive"
    np.testing.assert_allclose(cap["R"], np.diag([1.0, -1.0, -1.0]))
    np.testing.assert_allclose(cap["t"], [0.0, -0.42, TABLE_Z + 1.0])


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


def test_shirt_pose_fit_recovers_the_placement_of_a_known_shirt():
    pose = shirt_pose_from_landmarks(_true_landmarks(tshirt("shirt", **SHIRT_POSE)))
    assert pose["center"] == pytest.approx(SHIRT_POSE["center"], abs=1e-6)
    assert pose["yaw"] == pytest.approx(SHIRT_POSE["yaw"], abs=1e-6)
    assert pose["scale"] == pytest.approx(SHIRT_POSE["scale"], abs=1e-6)
    assert pose["rms_cm"] < 1e-3
