"""edge_check: find the real cloth edge in a gripper-camera colour frame and move the grasp to it."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from stretch_fold import edge_check as EC  # noqa: E402

W, H = 424, 240  # d405_basic.launch.py colour profile
K = np.array([[215.0, 0, W / 2], [0, 215.0, H / 2], [0, 0, 1]])
CAM_Z = 0.23  # m: the camera at hover, grasp centre 6 cm above the floor
# Looking straight down: camera x = plan x, camera y = -plan y, camera z = -plan z (columns: camera axes in plan).
R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
CLOTH, FLOOR = (215, 205, 185), (110, 112, 120)


def render(inside, cam_xy=(0.0, 0.0), seed=0, cloth=CLOTH, floor=FLOOR, fingers=False):
    """Colour frame of the floor (z = 0) seen from (cam_xy, CAM_Z); inside(x, y) -> bool: cloth."""
    t = np.array([cam_xy[0], cam_xy[1], CAM_Z])
    v, u = np.mgrid[0:H, 0:W]
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    d = np.stack([x, y, np.ones_like(x)], -1) @ R.T  # ray directions in the plan frame
    s = -t[2] / d[..., 2]
    px, py = t[0] + s * d[..., 0], t[1] + s * d[..., 1]
    m = inside(px, py)
    img = np.where(m[..., None], np.array(cloth, float), np.array(floor, float))
    img += np.random.default_rng(seed).normal(0, 6, img.shape)
    if fingers:  # two dark finger pads either side of the grasp, in the image
        img[90:150, 150:175] = 30
        img[90:150, 250:275] = 30
    return np.clip(img, 0, 255).astype(np.uint8), t


def prior_edge_at(x0):
    """The head camera's (wrong) cloth: x < x0. Signed distance, positive inside."""
    return lambda xy: x0 - np.asarray(xy)[:, 0]


def test_grasp_moves_to_the_real_edge_the_head_camera_missed_by_3_cm():
    # Real edge at x = +0.015; the head camera put it at x = -0.015 and the grasp 2 cm inside that.
    rgb, t = render(lambda x, y: x < 0.015)
    res = EC.check(rgb, K, R, t, 0.0, prior_edge_at(-0.015), grasp=(-0.035, 0.0), anchor=(-0.015, 0.0),
                   inset=0.008, max_move=0.08)
    assert res["ok"], res["reason"]
    assert res["edge_cm"] == pytest.approx(5.0, abs=0.4)  # measured: 5 cm in from the real edge
    assert res["grasp"][0] == pytest.approx(0.015 - 0.008, abs=0.003)
    assert res["edge_after_cm"] == pytest.approx(0.8, abs=0.25)
    assert res["applied"] and res["accuracy"] > 4


def test_a_corner_grasp_goes_in_from_both_edges():
    rgb, t = render(lambda x, y: (x < 0.012) & (y < 0.010))
    res = EC.check(rgb, K, R, t, 0.0, lambda xy: np.minimum(0.0 - xy[:, 0], 0.0 - xy[:, 1]),
                   grasp=(-0.01, -0.01), anchor=(0.0, 0.0), inset=0.008)
    assert res["ok"], res["reason"]
    assert res["grasp"] == pytest.approx([0.012 - 0.008, 0.010 - 0.008], abs=0.003)


def test_too_big_a_correction_is_not_trusted():
    rgb, t = render(lambda x, y: x < 0.06)
    res = EC.check(rgb, K, R, t, 0.0, prior_edge_at(0.0), grasp=(-0.02, 0.0), anchor=(0.0, 0.0),
                   inset=0.008, max_move=0.03)
    assert not res["ok"] and np.allclose(res["grasp"], [-0.02, 0.0])
    assert res["edge_cm"] == pytest.approx(8.0, abs=0.4)  # still measured and logged


def test_cloth_the_colour_of_the_floor_keeps_the_grasp():
    rgb, t = render(lambda x, y: x < 0.0, cloth=(120, 118, 122))
    res = EC.check(rgb, K, R, t, 0.0, prior_edge_at(0.0), grasp=(-0.02, 0.0), anchor=(0.0, 0.0))
    assert not res["ok"] and "alike" in res["reason"] and np.allclose(res["grasp"], [-0.02, 0.0])


def test_a_grasp_that_must_stay_on_the_flap_is_kept_on_it():
    rgb, t = render(lambda x, y: x < 0.015)
    on_flap = lambda xy: xy[0] < 0.0  # pretend the flap ends at x = 0: the edge point is off it
    res = EC.check(rgb, K, R, t, 0.0, prior_edge_at(-0.015), grasp=(-0.035, 0.0), anchor=(-0.015, 0.0),
                   flap_ok=on_flap)
    assert not res["ok"]


def test_dark_fingers_in_view_do_not_become_an_edge_when_masked_by_depth():
    rgb, t = render(lambda x, y: x < 0.015, fingers=True)
    # Depth frame from the same camera: the finger pads 12 cm away, the floor at CAM_Z.
    depth = np.full((H, W), CAM_Z)
    depth[90:150, 150:175] = depth[90:150, 250:275] = 0.12
    res = EC.check(rgb, K, R, t, 0.0, prior_edge_at(-0.015), grasp=(-0.035, 0.0), anchor=(-0.015, 0.0),
                   inset=0.008, max_move=0.08, depth=(depth, K, R, t))
    assert res["ok"], res["reason"]
    assert res["grasp"][0] == pytest.approx(0.007, abs=0.003)


def test_debug_image_draws():
    rgb, t = render(lambda x, y: x < 0.015)
    res = EC.check(rgb, K, R, t, 0.0, prior_edge_at(-0.015), grasp=(-0.035, 0.0), anchor=(-0.015, 0.0), max_move=0.08)
    img = EC.debug_image(rgb, K, R, t, 0.0, res, (-0.015, 0.0))
    assert img.shape == rgb.shape and (img != cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)).any()
