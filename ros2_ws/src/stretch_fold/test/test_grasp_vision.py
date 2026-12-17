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


# ---- hidden_area: the lifted frame against an empty-gripper reference from the same height

LIFT_GRASP = np.array([0.0, 0.0, 0.10])  # grasp centre 10 cm over the floor, camera 10 cm above it


def _lifted(cloth=False, holes=False, layer=0.0, cam_z=CAM_Z, seed=0):
    """Fingers (8 cm from the camera, within 1.2 cm of the grasp) on fixed pixels; floor at z = `layer`
    (flat cloth on it). cloth: a pinch bunched 1-4 cm around and just below the fingers (12 cm out);
    holes: that cloth gives no reading at all (too close for the D405)."""
    v, u = np.mgrid[0:H, 0:W].astype(float)
    rx, ry = (u - K[0, 2]) / F, (v - K[1, 2]) / F
    depth = np.full((H, W), cam_z - layer)
    for d, r0, r1, on, is_cloth in ((0.12, 0.012, 0.04, cloth, True), (0.08, 0.0, 0.012, True, False)):
        r = np.hypot(rx * d, ry * d)  # depth from the camera: the fingers ride with it
        m = on & (r >= r0) & (r < r1)
        depth[m] = np.nan if (holes and is_cloth) else d
    return depth + np.random.default_rng(seed).normal(0, 0.001, depth.shape)


def _hidden(depth, ref=None):
    return GV.hidden_area(_lifted(seed=1) if ref is None else ref, depth, K, R, np.array([0, 0, CAM_Z]), LIFT_GRASP)


def test_empty_lift_hides_nothing():
    r = _hidden(_lifted(seed=2))
    assert r["area_cm2"] < 1.0 and r["looked_cm2"] > 50  # fingers cancel against the reference


def test_cloth_bunched_at_the_fingers_hides_the_surface():
    r = _hidden(_lifted(cloth=True, seed=2))
    assert r["area_cm2"] > 20


def test_cloth_with_no_depth_reading_still_counts():
    """Run 20261202-115356: the held sleeve was mostly holes in the depth image."""
    r = _hidden(_lifted(cloth=True, holes=True, seed=2))
    assert r["area_cm2"] > 20 and r["n_no_reading"] > 0
    assert GV.tent_area(_lifted(cloth=True, holes=True, seed=2), K, R, np.array([0, 0, CAM_Z]), LIFT_GRASP)["area_cm2"] < 1.0


def test_flat_cloth_layer_and_a_lift_a_few_mm_off_do_not_count():
    assert _hidden(_lifted(layer=0.008, seed=2))["area_cm2"] < 1.0  # a flap laid flat under the gripper
    assert _hidden(_lifted(cam_z=CAM_Z - 0.006, seed=2))["area_cm2"] < 1.0  # stopped 6 mm lower


def test_no_surface_in_the_reference_gives_no_verdict():
    assert _hidden(_lifted(seed=2), ref=np.full((H, W), np.nan)) is None


def _frame(cam_z, fingers, cloth=False, seed=0):
    """Gripper-camera depth with the fingers closed (a disk under the camera) or open (two blobs
    either side), 8 cm from the camera; cloth: a pinch bunched 1.2-4 cm around them, 12 cm out."""
    v, u = np.mgrid[0:H, 0:W].astype(float)
    rx, ry = (u - K[0, 2]) / F, (v - K[1, 2]) / F
    depth = np.full((H, W), cam_z)
    if cloth:
        r = np.hypot(rx * 0.12, ry * 0.12)
        depth[(r >= 0.012) & (r < 0.04)] = 0.12
    d = 0.08
    m = np.hypot(rx * d, ry * d) < 0.012 if fingers == "closed" else \
        (np.abs(np.abs(rx * d) - 0.03) < 0.008) & (np.abs(ry * d) < 0.008)
    depth[m] = d
    return depth + np.random.default_rng(seed).normal(0, 0.001, depth.shape)


def test_open_reference_at_hover_needs_the_closed_finger_pixels_left_out():
    # F6: the reference is taken at hover (4 cm lower), open, with no extra close/open. The closed
    # fingers then cover pixels that saw the surface in it; CalibrateGripper's finger mask
    # (closed vs open, in the air) leaves them out.
    ref, t0, g0 = _frame(CAM_Z - 0.04, "open"), np.array([0, 0, CAM_Z - 0.04]), np.array([0.0, 0.0, 0.06])
    near = lambda d: ~np.isfinite(d) | (d < 0.10)
    fingers = near(_frame(1.0, "closed")) & ~near(_frame(1.0, "open"))
    empty = _frame(CAM_Z, "closed", seed=2)
    assert GV.hidden_area(ref, empty, K, R, t0, g0)["area_cm2"] > 5.0  # the fingers alone would read as cloth
    assert GV.hidden_area(ref, empty, K, R, t0, g0, exclude=fingers)["area_cm2"] < 1.0
    held = _frame(CAM_Z, "closed", cloth=True, seed=2)
    assert GV.hidden_area(ref, held, K, R, t0, g0, exclude=fingers)["area_cm2"] > 20
