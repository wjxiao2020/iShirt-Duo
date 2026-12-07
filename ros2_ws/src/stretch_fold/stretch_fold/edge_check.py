"""Find the cloth's real edge under the gripper and move a grasp to a set distance in from it.

The head camera sees the cloth from ~1.3 m up: at that range its cloth edge is good to a couple of
cm, which is why the grasps stood 1.5-2 cm in from the edge (a 1 cm inset missed a cuff, run
20261202-122652). The arm itself lands within ~1 mm of where it is sent (56 grasps up to run
20261207-161031: median 0.12 cm, max 1.7 cm), so the error is in where the edge was thought to be.
The gripper camera (D405), at hover ~0.23 m above the floor, sees ~1 mm a pixel.

Its depth cannot tell a 2-3 mm shirt from the floor (the floor reads 1.5-3 cm high with ~1 cm of
scatter), so the cloth is found by colour: the head camera's cloth mask labels the pixels well
inside the cloth and well outside it, a Gaussian colour model is fit to each, and every pixel is
classified. The grasp then goes to the point `inset` in from that edge nearest the step's anchor
(the edge or corner point the plan wants to pick up), at most `max_move` from where it was.

Pure numpy / OpenCV, no ROS: FoldTask.edge_correct feeds it the gripper frames.
"""

from __future__ import annotations

import numpy as np

CELL = 0.002  # m: local grid around the grasp
HALF = 0.12  # m: half-size of the local grid (wide enough to hold floor when the edge is a few cm off)
PRIOR_MARGIN = 0.02  # m: the head mask labels cloth this far inside its edge, floor this far outside
MIN_SAMPLES = 150  # pixels per class to fit a colour model
MIN_SEPARATION = 4.0  # cloth and floor colour means at least this many pooled standard deviations apart
MIN_PRIOR_AGREE = 0.8  # ... and the pixels the head camera has deep inside the cloth mostly found as cloth
REFITS = 3  # colour models refit from their own classification (the head camera's edge can be 2-3 cm off)
OCCLUDER_HEIGHT = 0.02  # m above the surface: depth points higher than this are the fingers, not the floor


def project(P, K, R, t):
    """Plan-frame points (N,3) -> pixel (u, v) and depth along the optical axis. (R, t): camera to plan."""
    c = (np.asarray(P, float) - t) @ R  # = R^T (p - t), row-wise
    z = c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * c[:, 0] / z + K[0, 2]
        v = K[1, 1] * c[:, 1] / z + K[1, 2]
    return u, v, z


def occluded_pixels(depth, Kd, Rd, td, K, R, t, shape, surface_z, step=2, grow=6):
    """Colour-image pixels hidden by something above the surface (the fingers), from the depth frame."""
    import cv2
    mask = np.zeros(shape[:2], np.uint8)
    if depth is None:
        return mask.astype(bool)
    d = np.asarray(depth, float)[::step, ::step]
    vv, uu = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    ok = np.isfinite(d) & (d > 0)
    if not ok.any():
        return mask.astype(bool)
    z = d[ok]
    x = (uu[ok] - Kd[0, 2]) / Kd[0, 0] * z
    y = (vv[ok] - Kd[1, 2]) / Kd[1, 1] * z
    P = np.c_[x, y, z] @ np.asarray(Rd).T + td
    P = P[P[:, 2] > surface_z + OCCLUDER_HEIGHT]
    if len(P):
        u, v, zc = project(P, K, R, t)
        ok = (zc > 0) & (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
        mask[v[ok].astype(int), u[ok].astype(int)] = 1
    if grow:
        mask = cv2.dilate(mask, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    return mask.astype(bool)


def _fit(x):
    mu = x.mean(0)
    cov = np.cov(x.T) + np.eye(x.shape[1]) * 4.0  # Lab units: keep a flat colour from collapsing
    return mu, cov


def _loglik(m, y):
    mu, cov = m
    inv = np.linalg.inv(cov)
    return -0.5 * (np.einsum("ij,jk,ik->i", y - mu, inv, y - mu) + np.linalg.slogdet(cov)[1])


def separation(mc, mf):
    """Mahalanobis distance between the two colour means under the pooled covariance."""
    d = mc[0] - mf[0]
    return float(np.sqrt(d @ np.linalg.inv(0.5 * (mc[1] + mf[1])) @ d))


def check(rgb, K, R, t, surface_z, prior_inside, grasp, anchor=None, inset=0.008, max_move=0.03,
          depth=None, flap_ok=None):
    """Measure the real edge around `grasp` in the gripper camera's colour frame and correct it.

    rgb, K, (R, t): colour image, intrinsics, camera pose in the plan frame. prior_inside(xy) ->
    signed distance (m) of plan points from the head camera's cloth edge, positive inside.
    depth: (depth_m, Kd, Rd, td) of the gripper depth camera, to mask the fingers; or None.
    anchor: the edge / corner point the step picks up (None: the nearest edge to the grasp).
    flap_ok(xy) -> bool: a corrected grasp must still be on the flap.

    Returns a dict: ok, reason, applied, grasp (the corrected grasp, or the given one),
    edge_cm (how far in from the real edge the given grasp was; negative: off the cloth),
    edge_after_cm, moved_cm, accuracy, n_cloth, n_floor, and the local mask for the debug image.
    """
    import cv2
    grasp = np.asarray(grasp, float)[:2]
    out = {"ok": False, "applied": False, "grasp": grasp, "given": grasp, "edge_cm": None, "edge_after_cm": None,
           "moved_cm": 0.0, "accuracy": None, "n_cloth": 0, "n_floor": 0}
    n = int(round(2 * HALF / CELL)) + 1
    off = (np.arange(n) - (n - 1) / 2) * CELL
    gx, gy = np.meshgrid(grasp[0] + off, grasp[1] + off)  # rows: y, cols: x
    xy = np.c_[gx.ravel(), gy.ravel()]
    u, v, zc = project(np.c_[xy, np.full(len(xy), surface_z)], K, R, t)
    h, w = rgb.shape[:2]
    vis = (zc > 0) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    ui, vi = np.clip(np.round(u), 0, w - 1).astype(int), np.clip(np.round(v), 0, h - 1).astype(int)
    if depth is not None:
        hid = occluded_pixels(*depth, K, R, t, rgb.shape, surface_z)
        vis &= ~hid[vi, ui]
    if vis.sum() < 2 * MIN_SAMPLES:
        out["reason"] = "too little of the surface in view"
        return out
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    col = lab[vi * w + ui]
    sd = np.asarray(prior_inside(xy), float)
    cloth_s, floor_s = vis & (sd > PRIOR_MARGIN), vis & (sd < -PRIOR_MARGIN)
    out["n_cloth"], out["n_floor"] = int(cloth_s.sum()), int(floor_s.sum())
    if min(out["n_cloth"], out["n_floor"]) < MIN_SAMPLES:
        out["reason"] = "the view does not hold both cloth and floor"
        return out
    # Seed the colour models from the head camera's labels, then refit each from what it now
    # classifies: where the head camera's edge is a few cm off, its "floor" band holds cloth.
    mc, mf = _fit(col[cloth_s]), _fit(col[floor_s])
    for _ in range(REFITS):
        is_cloth = (_loglik(mc, col) > _loglik(mf, col)) & vis
        if min(is_cloth.sum(), (vis & ~is_cloth).sum()) < MIN_SAMPLES:
            break
        mc, mf = _fit(col[is_cloth]), _fit(col[vis & ~is_cloth])
    is_cloth = (_loglik(mc, col) > _loglik(mf, col)) & vis
    sep = separation(mc, mf)
    agree = float(is_cloth[cloth_s].mean())
    out["accuracy"] = round(sep, 2)  # colour separation (pooled standard deviations)
    out["prior_agree"] = round(agree, 3)
    if sep < MIN_SEPARATION:
        out["reason"] = f"cloth and floor colours too alike (separation {sep:.1f})"
        return out
    if agree < MIN_PRIOR_AGREE:
        out["reason"] = f"the colour split disagrees with the head camera ({100 * agree:.0f}% of its cloth found as cloth)"
        return out
    cloth = is_cloth.reshape(n, n).astype(np.uint8)
    # Clean up speckle, keep the blob the grasp is on (or nearest to it).
    cloth = cv2.morphologyEx(cloth, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cloth = cv2.morphologyEx(cloth, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k, lbl = cv2.connectedComponents(cloth)
    c0 = (n - 1) // 2
    if k > 2:
        pts = np.argwhere(lbl > 0)
        near = pts[np.argmin(np.hypot(pts[:, 0] - c0, pts[:, 1] - c0))]
        cloth = (lbl == lbl[near[0], near[1]]).astype(np.uint8)
    vis2 = vis.reshape(n, n)
    out["mask"], out["visible"] = cloth.astype(bool), vis2
    # Signed distance to the real edge, positive inside the cloth. Only floor that is seen counts
    # as outside, so the fingers' shadow in the view is not an edge; the view's border is kept
    # away from by `border` below (past it the edge is unknown).
    floor = (vis2 & (cloth == 0)).astype(np.uint8)
    din = cv2.distanceTransform(1 - floor, cv2.DIST_L2, 5) * CELL  # to the nearest seen floor
    dout = cv2.distanceTransform(1 - cloth, cv2.DIST_L2, 5) * CELL  # to the nearest cloth
    # Cell centre to cell centre: the edge itself lies half a cell short of the nearest other class.
    sdist = np.where(cloth > 0, din - CELL / 2, -(dout - CELL / 2))
    if vis2[c0, c0]:
        out["edge_cm"] = round(100 * float(sdist[c0, c0]), 2)
    # Where to go: along the plan's own direction from the grasp to its anchor (out to the cuff, a
    # hem corner diagonally, ...), the farthest point still `inset` in from the real edge, staying
    # near that line. From a grasp off the cloth the same rule finds the cloth's near inset edge.
    # Without an anchor: the nearest point on the inset line.
    border = cv2.distanceTransform(vis2.astype(np.uint8), cv2.DIST_L2, 5) * CELL
    gyx = np.stack(np.meshgrid(grasp[0] + off, grasp[1] + off), -1)  # cell centres (x, y)
    rel = gyx - grasp
    ok = (cloth > 0) & (sdist >= inset - 1e-6) & (border > inset + 0.01) & (np.hypot(rel[..., 0], rel[..., 1]) <= max_move)
    o = None if anchor is None else np.asarray(anchor, float)[:2] - grasp
    if o is not None and np.linalg.norm(o) > 1e-3:
        o = o / np.linalg.norm(o)
        along = rel @ o
        score = along - 1.5 * np.abs(rel @ np.array([-o[1], o[0]]))  # stay near the grasp-anchor line
    else:
        score = -np.abs(sdist - inset) / CELL - np.hypot(rel[..., 0], rel[..., 1])
    if flap_ok is not None:
        r_, c_ = np.nonzero(ok)
        for rr, cc in zip(r_, c_):
            if not flap_ok(gyx[rr, cc]):
                ok[rr, cc] = False
    if not ok.any():
        out["reason"] = f"no point {100 * inset:.1f} cm in from the edge within {100 * max_move:.0f} cm in view (or on the flap)"
        return out
    best = np.unravel_index(np.argmax(np.where(ok, score, -np.inf)), ok.shape)
    p = gyx[best]
    if sdist[best] > inset + 2 * CELL:
        # The inset line is not reached inside max_move: the real edge is farther than that.
        out["reason"] = f"the real edge is more than {100 * max_move:.0f} cm away (moving would be a guess)"
        return out
    out.update(ok=True, reason=None, grasp=p, moved_cm=round(100 * float(np.linalg.norm(p - grasp)), 2),
               edge_after_cm=round(100 * float(sdist[best]), 2))
    out["applied"] = out["moved_cm"] > 0.2
    return out


def debug_image(rgb, K, R, t, surface_z, res, anchor=None):
    """The gripper frame with the found cloth edge (green), the given grasp (red), the corrected
    one (blue) and the anchor (yellow) drawn on it."""
    import cv2
    img = cv2.cvtColor(np.ascontiguousarray(rgb, np.uint8), cv2.COLOR_RGB2BGR).copy()
    g0 = np.asarray(res.get("given", res["grasp"]), float)

    def px(p):
        u, v, z = project(np.r_[np.asarray(p, float)[:2], surface_z][None], K, R, t)
        return (int(round(u[0])), int(round(v[0]))) if z[0] > 0 and np.isfinite(u[0]) else None

    m = res.get("mask")
    if m is not None:
        n = m.shape[0]
        off = (np.arange(n) - (n - 1) / 2) * CELL
        edge = m.astype(np.uint8) - cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8))
        r, c = np.nonzero(edge)
        for rr, cc in zip(r, c):
            q = px((g0[0] + off[cc], g0[1] + off[rr]))
            if q is not None and 0 <= q[0] < img.shape[1] and 0 <= q[1] < img.shape[0]:
                img[q[1], q[0]] = (0, 255, 0)
    for p, colour in ((anchor, (0, 255, 255)), (g0, (0, 0, 255)), (res["grasp"], (255, 0, 0))):
        if p is None:
            continue
        q = px(p)
        if q is not None:
            cv2.circle(img, q, 4, colour, -1)
    return img
