"""Depth-gated colour segmentation (segment_table_depth) and camera re-levelling, on a synthetic
square of pale cloth lying on a surface with a differently coloured floor around it."""
import math

import cv2
import numpy as np
import pytest

from stretch_fold import geometry as G
from stretch_fold import use_fold_lib

use_fold_lib()
from fold import perception as P  # noqa: E402

TZ = 0.55  # short table
TABLE_X, TABLE_Y = (-0.30, 0.30), (-0.70, -0.08)  # small table top: the floor shows all around it
WHITE, TEAL_FLOOR = (232, 232, 226), (40, 140, 140)


def render(towel_c=(0.02, -0.38), towel_deg=6.0, towel_rgb=(200, 186, 160), side=0.32, shade=0.08, seed=0):
    """Head-camera RGB + aligned depth of a towel on a small white table above a coloured floor."""
    rng = np.random.default_rng(seed)
    W, H, f = 640, 360, 455.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    cam, look = np.array([0.0, -0.05, 1.30]), np.array([0.0, -0.40, TZ])
    zc = (look - cam) / np.linalg.norm(look - cam)
    xc = np.cross(zc, [0, 0, 1.0])
    xc /= np.linalg.norm(xc)
    R = np.c_[xc, np.cross(zc, xc), zc]  # optical -> planning frame
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - W / 2) / f, (v - H / 2) / f, np.ones(u.shape)], -1) @ R.T

    def hit(z):
        s = (z - cam[2]) / rays[..., 2]
        return cam + s[..., None] * rays, s

    p_t, s_t = hit(TZ)
    on = (s_t > 0) & (p_t[..., 0] > TABLE_X[0]) & (p_t[..., 0] < TABLE_X[1]) & \
         (p_t[..., 1] > TABLE_Y[0]) & (p_t[..., 1] < TABLE_Y[1])
    p_f, s_f = hit(0.0)
    pts, depth = np.where(on[..., None], p_t, p_f), np.where(on, s_t, s_f)  # s = depth along optical z
    rgb = np.empty((H, W, 3))
    rgb[:] = TEAL_FLOOR
    rgb[on] = WHITE
    towel = np.zeros_like(on)
    if towel_rgb is not None:
        a = math.radians(towel_deg)
        d = pts[..., :2] - np.asarray(towel_c)
        loc = np.stack([math.cos(a) * d[..., 0] + math.sin(a) * d[..., 1],
                        -math.sin(a) * d[..., 0] + math.cos(a) * d[..., 1]], -1)
        towel = on & (np.abs(loc) < side / 2).all(-1)
        rgb[towel] = towel_rgb
    rgb = rgb * ((1 - shade) + shade * u / W)[..., None] + rng.normal(0, 3, rgb.shape)
    depth = depth - 0.003 * towel + rng.normal(0, 0.004, depth.shape)
    truth = cv2.boxPoints((tuple(towel_c), (side, side), towel_deg))
    return np.clip(rgb, 0, 255).astype(np.uint8), depth, K, R, cam


def corners(mask, K, R, t):
    """Area (m^2) and the four corners (plan frame) of the largest segmented blob's minimum-area rectangle."""
    bev, _ = G.birdseye(mask, K, R, t, TZ, P.GRID_X, P.GRID_Y, P.GRID_RES)
    cnts, _ = cv2.findContours(bev.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = [c for c in cnts if cv2.contourArea(c) * P.GRID_RES ** 2 > 0.01]
    if not cnts:
        raise RuntimeError("no cloth found")
    c = max(cnts, key=cv2.contourArea)
    xy = P.grid_to_xy(c.reshape(-1, 2)).astype(np.float32)
    return {"_area_m2": float(cv2.contourArea(c) * P.GRID_RES ** 2)}, cv2.boxPoints(cv2.minAreaRect(xy)).astype(float)


def worst_corner_err(cs, truth):
    return max(min(np.linalg.norm(truth - c, axis=1)) for c in cs)


@pytest.mark.parametrize("name,kw", [
    ("beige", {}),
    ("grey", {"towel_rgb": (175, 175, 172), "towel_deg": -10}),
    ("light grey at the near edge", {"towel_rgb": (205, 205, 200), "towel_c": (0.0, -0.25), "towel_deg": 3}),
    ("light grey, strong lighting gradient", {"towel_rgb": (205, 205, 200), "shade": 0.25}),
    ("lavender", {"towel_rgb": (205, 190, 222), "towel_deg": 12}),
    ("light lavender", {"towel_rgb": (222, 212, 235)}),
])
def test_table_depth_finds_pale_towel_on_small_table(name, kw):
    rgb, depth, K, R, t = render(**kw)
    truth = cv2.boxPoints((tuple(kw.get("towel_c", (0.02, -0.38))), (0.32, 0.32), kw.get("towel_deg", 6.0)))
    det, cs = corners(P.segment_table_depth(rgb, depth, K, R, t, TZ), K, R, t)
    assert worst_corner_err(cs, truth) < 0.02, name
    assert 0.08 < det["_area_m2"] < 0.11, name


def test_table_depth_empty_table_finds_nothing():
    rgb, depth, K, R, t = render(towel_rgb=None)
    m = P.segment_table_depth(rgb, depth, K, R, t, TZ)
    with pytest.raises(RuntimeError):
        corners(m, K, R, t)


def test_view_render_projects_points_onto_the_cloth():
    """The Fold view draws plan-frame points where they are in the live image."""
    from stretch_fold import view as V
    rgb, depth, K, R, t = render(towel_deg=8.0)
    m = P.segment_table_depth(rgb, depth, K, R, t, TZ)
    det, cs = corners(m, K, R, t)
    st = V.ViewState()
    st.table_z, st.status = TZ, "test"
    st.landmarks = {f"corner_{i}": c for i, c in enumerate(cs)}
    st.step, st.grasp, st.place = "1/1 test", cs.mean(0), cs[0]
    out = V.render(rgb, K, R, t, st, rotate=False, width=rgb.shape[1])
    assert out.shape == rgb.shape
    uv, ok = V.project(np.c_[cs, np.full(4, TZ)], K, R, t)
    assert ok.all()
    for u, v in np.round(uv).astype(int):  # every projected corner lies on the segmented towel (±3 px)
        assert m[max(0, v - 3):v + 4, max(0, u - 3):u + 4].any()


@pytest.mark.parametrize("err_deg", [1.0, -1.5, 2.5])
def test_level_camera_removes_head_tilt_error(err_deg):
    """A ~1-2 deg head-calibration tilt moves the towel 2-5 cm; re-levelling on the known
    surface height brings the corners back to < 1 cm."""
    rgb, depth, K, R_true, t = render(towel_deg=8.0, towel_rgb=(205, 190, 222))
    truth = cv2.boxPoints(((0.02, -0.38), (0.32, 0.32), 8.0))
    fwd = R_true[:, 2]
    R_bad = P._axis_rot(np.cross([fwd[0], fwd[1], 0.0], [0, 0, 1.0]), math.radians(err_deg)) @ R_true
    dbg = {}
    m = P.segment_table_depth(rgb, depth, K, R_bad, t, TZ, debug=dbg)
    _, cs_bad = corners(m, K, R_bad, t)
    R_fix, deg = P.level_camera(depth, K, R_bad, t, dbg["table"] & ~m, TZ)
    _, cs_fix = corners(m, K, R_fix, t)
    assert abs(deg + err_deg) < 0.1
    assert worst_corner_err(cs_bad, truth) > 0.015
    assert worst_corner_err(cs_fix, truth) < 0.01
