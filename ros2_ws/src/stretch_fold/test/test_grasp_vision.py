"""Gripper-camera grasp check on synthetic depth: camera looking straight down at the fingertips."""

import numpy as np
import pytest

from stretch_fold import grasp_vision as GV

H, W, F = 270, 480, 250.0  # D405 depth profile 480x270 used by d405_basic.launch.py
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])  # optical z (forward) = down
CAM_Z = 0.20  # camera height above the floor
GRASP = np.array([0.0, 0.0, 0.065])  # grasp centre after the 5 cm lift (touch-down 1.5 cm + 5 cm)


def _scene(tent=True, fingers=True, noise=0.001, seed=0):
    """Depth image: floor at z = 0; fingers (z 0.055) within 1 cm of the grasp centre; with `tent`,
    cloth hanging at z 0.03 in a ring 1-2.5 cm around it."""
    v, u = np.mgrid[0:H, 0:W].astype(float)
    ray_x, ray_y = (u - K[0, 2]) / F, (v - K[1, 2]) / F  # per metre of depth
    depth = np.full((H, W), CAM_Z)
    for z_obj, r0, r1, on in ((0.03, 0.01, 0.025, tent), (0.055, 0.0, 0.01, fingers)):
        d = CAM_Z - z_obj
        r = np.hypot(ray_x * d, ray_y * d)
        depth[on & (r >= r0) & (r < r1)] = d
    return depth + np.random.default_rng(seed).normal(0, noise, depth.shape)


def test_cloth_hanging_from_the_fingertips_is_seen():
    r = GV.tent_area(_scene(tent=True), K, R, np.array([0, 0, CAM_Z]), GRASP)
    assert r["area_cm2"] == pytest.approx(np.pi * (2.5 ** 2 - 1.0 ** 2), rel=0.15)
    assert r["surface_z"] == pytest.approx(0.0, abs=0.003)


def test_empty_gripper_over_flat_cloth_sees_nothing_hanging():
    r = GV.tent_area(_scene(tent=False), K, R, np.array([0, 0, CAM_Z]), GRASP)
    assert r["area_cm2"] < 0.1  # floor and fingers only


def test_arm_model_offset_does_not_matter():
    # The URDF puts the camera and the grasp centre 1.6 cm too low together (same rigid gripper).
    off = np.array([0, 0, -0.016])
    r = GV.tent_area(_scene(tent=True), K, R, np.array([0, 0, CAM_Z]) + off, GRASP + off)
    assert r["area_cm2"] > 10


def test_no_depth_gives_no_verdict():
    assert GV.tent_area(np.full((H, W), np.nan), K, R, np.array([0, 0, CAM_Z]), GRASP) is None


def test_debug_image_marks_hanging_cloth():
    depth = _scene(tent=True)
    r = GV.tent_area(depth, K, R, np.array([0, 0, CAM_Z]), GRASP)
    img = GV.debug_image(depth, r)
    assert img.shape == (H, W, 3) and (img == (0, 0, 255)).all(axis=2).sum() == r["n_band"]
