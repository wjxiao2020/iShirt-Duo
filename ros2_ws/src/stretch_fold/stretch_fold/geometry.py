"""ROS-free geometry for the fold node: camera->table projection, fold plan, layer model.

All coordinates are in the planning frame (`odom` by default): z up, table top at z=table_z.
"""

from __future__ import annotations

import numpy as np


def quat_to_R(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def birdseye(mask, K, R, t, table_z, grid_x, grid_y, res):
    """Sample an image mask onto a table-plane grid using a pinhole model.

    K: 3x3 intrinsics (camera_info.k). R, t: optical-frame pose in the planning frame
    (optical frame: x right, y down, z forward). Returns (grid mask, seen mask), rows = y.
    """
    xs = np.arange(grid_x[0], grid_x[1], res)
    ys = np.arange(grid_y[0], grid_y[1], res)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X, Y, np.full_like(X, table_z + 0.002)], -1).reshape(-1, 3)
    pc = (P - t) @ R  # == R.T @ (P - t), row-wise
    z = pc[:, 2]
    zs = np.maximum(z, 1e-6)
    u = K[0, 0] * pc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * pc[:, 1] / zs + K[1, 2]
    h, w = mask.shape
    ok = (z > 0.05) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    out = np.zeros(len(P), bool)
    out[ok] = mask[v[ok].astype(int), u[ok].astype(int)]
    return out.reshape(X.shape), ok.reshape(X.shape)


def mask_points(bev, grid_x, grid_y, res):
    r, c = np.nonzero(bev)
    return np.c_[grid_x[0] + c * res, grid_y[0] + r * res]


def reflect(xy, a, b, side_point):
    """Reflect the points of xy lying on side_point's side of line a-b across it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    s = np.sign((np.asarray(side_point) - a) @ n)
    xy = np.array(xy, float)
    dist = (xy - a) @ n
    flap = np.sign(dist) == s
    xy[flap] -= 2 * dist[flap, None] * n
    return xy


def plan_from_landmarks(L):
    """Standard one-arm t-shirt fold (same as sim/stage3_shirt_fold.py, returning points).

    Returns (steps, folds). steps: list of dicts {label, grasp (xy), fold (index)}.
    folds: list of (a, b, flap_point): line a-b, flap = side of flap_point.
    """
    L = {k: np.asarray(v, float) for k, v in L.items()}
    W = L["hem_right"][0] - L["hem_left"][0]
    cx = 0.5 * (L["hem_left"][0] + L["hem_right"][0])
    hem_y = 0.5 * (L["hem_left"][1] + L["hem_right"][1])
    sh_y = 0.5 * (L["shoulder_left"][1] + L["shoulder_right"][1])
    up = np.array([0.0, np.sign(sh_y - hem_y)])
    third = W / 6.0
    sleeve_l = 0.5 * (L["sleeve_left_high"] + L["sleeve_left_low"])
    sleeve_r = 0.5 * (L["sleeve_right_high"] + L["sleeve_right_low"])
    hem_mid = np.array([cx, hem_y]) + 0.01 * up
    sh_l = L["shoulder_left"] + np.array([0.02, 0]) - 0.03 * up
    sh_r = L["shoulder_right"] + np.array([-0.02, 0]) - 0.03 * up
    hem_l = L["hem_left"] + np.array([0.01, 0]) + 0.01 * up
    hem_r = L["hem_right"] + np.array([-0.01, 0]) + 0.01 * up
    folds = [
        (L["armpit_left"], L["shoulder_left"], sleeve_l),
        (L["armpit_right"], L["shoulder_right"], sleeve_r),
        (np.array([cx - third, hem_y]), np.array([cx - third, sh_y]), hem_l),
        (np.array([cx + third, hem_y]), np.array([cx + third, sh_y]), hem_r),
        (np.array([cx - 1, 0.5 * (hem_y + sh_y)]), np.array([cx + 1, 0.5 * (hem_y + sh_y)]), hem_mid),
    ]
    steps = [
        {"label": "1/7 Left sleeve in", "grasp": sleeve_l, "fold": 0},
        {"label": "2/7 Right sleeve in", "grasp": sleeve_r, "fold": 1},
        {"label": "3/7 Left side: hem corner", "grasp": hem_l, "fold": 2},
        {"label": "4/7 Left side: shoulder", "grasp": sh_l, "fold": 2},
        {"label": "5/7 Right side: hem corner", "grasp": hem_r, "fold": 3},
        {"label": "6/7 Right side: shoulder", "grasp": sh_r, "fold": 3},
        {"label": "7/7 Hem up to shoulders", "grasp": hem_mid, "fold": 4},
    ]
    return steps, folds


def plan_towel(L, inset=0.015):
    """Square towel folded into quarters with one arm: left half over right, then far half
    toward the robot. L: near_left, near_right, far_left, far_right (near = robot side).

    Same (steps, folds) format as plan_from_landmarks. Both fold lines are mid-lines of the
    towel, so the second one still bisects the doubled right half after the first fold.
    """
    L = {k: np.asarray(v, float) for k, v in L.items()}
    nl, nr, fl, fr = L["near_left"], L["near_right"], L["far_left"], L["far_right"]
    c = 0.25 * (nl + nr + fl + fr)
    toward = lambda p, q: p + inset * (q - p) / max(np.linalg.norm(q - p), 1e-9)
    near_mid, far_mid = 0.5 * (nl + nr), 0.5 * (fl + fr)
    left_mid, right_mid = 0.5 * (nl + fl), 0.5 * (nr + fr)
    folds = [
        (near_mid, far_mid, left_mid),   # vertical mid-line; the left half is the flap
        (left_mid, right_mid, far_mid),  # horizontal mid-line; the far half is the flap
    ]
    # After fold 0 the cloth is the right half, doubled: its far edge runs far_mid -> far_right.
    far_right_q = 0.5 * (far_mid + right_mid)  # centre of the far-right quarter
    steps = [
        {"label": "1/4 Left half over: near-left corner", "grasp": toward(nl, c), "fold": 0},
        {"label": "2/4 Left half over: far-left corner", "grasp": toward(fl, c), "fold": 0},
        {"label": "3/4 Far half down: far-right corner", "grasp": toward(fr, far_right_q), "fold": 1},
        {"label": "4/4 Far half down: far crease end", "grasp": toward(far_mid, far_right_q), "fold": 1},
    ]
    return steps, folds


def target_for(grasp_xy, fold):
    a, b, _ = fold
    return reflect(np.asarray(grasp_xy)[None], a, b, grasp_xy)[0]


def apply_folds(pts, folds):
    for a, b, f in folds:
        pts = reflect(pts, a, b, f)
    return pts


def layers_at(pts, p, cell_area, r=0.015):
    """Number of cloth layers at p, given the (folded) cloud of flat-mask pixel centres."""
    n = np.count_nonzero(np.linalg.norm(pts - np.asarray(p)[:2], axis=1) < r)
    return int(round(n * cell_area / (np.pi * r * r)))


def raster(pts, grid_x, grid_y, res):
    """Point cloud (N,2) -> bool grid with the same layout as birdseye()."""
    nx = int(round((grid_x[1] - grid_x[0]) / res))
    ny = int(round((grid_y[1] - grid_y[0]) / res))
    g = np.zeros((ny, nx), bool)
    c = np.round((pts[:, 0] - grid_x[0]) / res).astype(int)
    r = np.round((pts[:, 1] - grid_y[0]) / res).astype(int)
    ok = (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
    g[r[ok], c[ok]] = True
    return g


def iou(a, b):
    u = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / u) if u else 0.0
