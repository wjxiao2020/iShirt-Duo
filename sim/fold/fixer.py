"""Inspect-and-fix: compare what the camera sees after a fold with what the fold should
have produced, and plan one corrective pick-and-place.

Everything works in the perception bird's-eye grid (metres, robot frame), so the same code
runs on the real robot: the "ideal" mask comes from the *perceived* flat shirt reflected
across the planned fold lines, not from simulator ground truth.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import perception as P
from .metrics import reflect

PX = P.GRID_RES


def mask_xy(bev):
    r, c = np.nonzero(bev)
    return P.grid_to_xy(np.c_[c, r])


def rasterize_xy(xy, shape):
    """Point set (metres) -> grid mask, closed to fill gaps left by reflection resampling."""
    col = np.round((xy[:, 0] - P.GRID_X[0]) / PX).astype(int)
    row = np.round((xy[:, 1] - P.GRID_Y[0]) / PX).astype(int)
    ok = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    out = np.zeros(shape, np.uint8)
    out[row[ok], col[ok]] = 1
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)


def ideal_masks(bev0, folds):
    """bev0: perceived flat-shirt mask. folds: list of (p0, p1, flap_side_point).
    Returns the ideal mask after each fold, in order."""
    xy = mask_xy(bev0)
    out = []
    for a, b, s in folds:
        xy = reflect(xy, a, b, s)
        out.append(rasterize_xy(xy, bev0.shape))
    return out


def oracle_bev(cloth_xy, tris, shape):
    """Ground-truth silhouette on the perception grid (for fast benchmark runs)."""
    img = Image.new("1", (shape[1], shape[0]), 0)
    dr = ImageDraw.Draw(img)
    px = np.c_[(cloth_xy[:, 0] - P.GRID_X[0]) / PX, (cloth_xy[:, 1] - P.GRID_Y[0]) / PX]
    for t in tris:
        dr.polygon([tuple(px[i]) for i in t], fill=1)
    return np.array(img, bool)


def _side(p, a, b, s):
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    return np.sign((np.asarray(p) - a) @ n) == np.sign((np.asarray(s) - a) @ n)


def plan_fix(obs, ideal, lines, min_area=12e-4, min_depth=0.025, inset=0.015):
    """One corrective move, or None if the fold is good enough.

    obs, ideal: bool grids. lines: fold lines of the step just done, [(p0, p1, flap_point)].
    Excess = cloth seen where the ideal has none (more than 1 cm outside it). Its farthest
    point from the ideal is grasped (`inset` in from the cloth edge). If it lies on a
    flap side it is flap material that did not fold -> fold it across that line again;
    otherwise the stack slid -> drag it back into the ideal footprint.
    """
    tol = int(round(0.01 / PX))
    ideal_d = cv2.dilate(ideal.astype(np.uint8), np.ones((2 * tol + 1,) * 2, np.uint8)).astype(bool)
    excess = (obs & ~ideal_d).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(excess, connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = stats[k, cv2.CC_STAT_AREA] * PX * PX
    if area < min_area:
        return None
    # Distance (and direction) from each pixel to the nearest ideal pixel.
    dist, idx = cv2.distanceTransformWithLabels((~ideal).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    comp = lab == k
    r, c = np.unravel_index(np.argmax(np.where(comp, dist, -1)), dist.shape)
    depth = float(dist[r, c]) * PX
    if depth < min_depth:
        return None
    # Nearest ideal pixel to the chosen one: each ideal (zero) pixel has its own label.
    zr, zc = np.nonzero(ideal)
    lut = np.full(idx.max() + 1, -1)
    lut[idx[zr, zc]] = np.arange(len(zr))
    j = lut[idx[r, c]]
    if j < 0:
        return None
    near = P.grid_to_xy(np.array([[zc[j], zr[j]]]))[0]
    p = P.grid_to_xy(np.array([[c, r]]))[0]
    u = (near - p) / max(np.linalg.norm(near - p), 1e-6)
    pick = p + inset * u
    for a, b, s in lines:
        if _side(pick, a, b, s):
            target = reflect(pick[None], a, b, pick)[0]
            mode = "refold"
            break
    else:
        target = pick + (depth + 0.01) * u
        mode = "drag"
    return {"pick": pick, "target": target, "mode": mode, "excess_cm2": round(area * 1e4, 1),
            "depth_cm": round(depth * 100, 1)}
