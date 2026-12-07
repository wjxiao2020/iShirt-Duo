"""Re-find a fold step's points on the cloth as it looks now.

The fold model predicts the folded shape by reflecting the flat shirt across each planned fold line,
and realign can only shift and turn that prediction as a whole. Real cloth bunches, corners stop
short and each fold lands a little off, so the prediction drifts from the real shape fold by fold
(run 20261207-171307: model vs camera IoU 0.94 after the sleeves, 0.60 after the hem corners, the hem
tip grasped 4 cm off, the shirt dragged into a wad).

Here the prediction is only a guide to where to look. Both outlines (predicted, observed) are traced
and matched point by point: corners to corners where both have one, other outline points to the
observed outline along their normal. That gives a displacement at every matched outline point; any
plan point (grasp, the anchor it picks up, the target it goes to, a fold line's ends) moves by the
inverse-distance-weighted displacement of the matches around it. The step's fold line is then the
perpendicular bisector of the moved anchor and target, so the fold still lays the anchor on the target.

Pure numpy/cv2 on the plan grid (birdseye layout: row = y, col = x)."""

import math

import cv2
import numpy as np

STEP = 0.01  # m between resampled outline points
CORNER_WIN = 0.04  # m of outline either side of a point for its turning angle
CORNER_MIN_DEG = 35.0  # turning angle for a corner
RADIUS = 0.08  # m: farthest a predicted outline point may match an observed one
NEAR = 0.025  # m: an anchor this close to a predicted corner is that corner


def outline(mask, grid):
    """Largest outer contour of a plan-grid mask as plan-frame points, resampled every STEP m,
    counter-clockwise in plan xy. None if the mask is empty."""
    gx, gy, res = grid
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
    xy = np.c_[gx[0] + c[:, 0] * res, gy[0] + c[:, 1] * res]
    if len(xy) < 8:
        return None
    seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    total = s[-1]
    n = max(8, int(total / STEP))
    t = np.linspace(0.0, total, n, endpoint=False)
    closed = np.vstack([xy, xy[:1]])
    out = np.c_[np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])]
    # Counter-clockwise (positive shoelace area) so the outward normal is the tangent turned right.
    area = 0.5 * np.sum(out[:, 0] * np.roll(out[:, 1], -1) - np.roll(out[:, 0], -1) * out[:, 1])
    return out if area > 0 else out[::-1]


def normals(c):
    """Outward unit normals of a counter-clockwise closed outline."""
    t = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return np.c_[t[:, 1], -t[:, 0]]


def turning(c, win=CORNER_WIN):
    """Signed turning angle (deg) at each outline point over +-win of outline: + convex, - concave."""
    k = max(1, int(round(win / STEP)))
    a = c - np.roll(c, k, axis=0)
    b = np.roll(c, -k, axis=0) - c
    ang = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
    return np.degrees(ang)


def corners(c, min_deg=CORNER_MIN_DEG):
    """Indices of corners: local maxima of |turning| above min_deg."""
    th = turning(c)
    k = max(1, int(round(CORNER_WIN / STEP)))
    idx = []
    for i in np.flatnonzero(np.abs(th) >= min_deg):
        nb = np.abs(th[[(i + j) % len(c) for j in range(-k, k + 1)]])
        if np.abs(th[i]) >= nb.max():
            idx.append(int(i))
    return np.array(idx, int), th


def correspond(pred_mask, obs_mask, grid, radius=RADIUS):
    """Matched outline points: (P (N,2) predicted, Q (N,2) observed, w (N,) weights, info).
    Corners match corners (mutual nearest, same convex/concave sense, within radius); every other
    predicted outline point matches the observed outline along its normal (the observed point
    within radius that is most nearly straight out or in from it)."""
    pc, oc = outline(pred_mask, grid), outline(obs_mask, grid)
    if pc is None or oc is None:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), {"corners": 0, "matched": 0, "points": 0}
    pk, pth = corners(pc)
    ok_, oth = corners(oc)
    P, Q, w = [], [], []
    corner_pairs = []
    if len(pk) and len(ok_):
        d = np.linalg.norm(pc[pk][:, None] - oc[ok_][None], axis=2)
        for i, pi in enumerate(pk):
            j = int(np.argmin(d[i]))
            if d[i, j] <= radius and int(np.argmin(d[:, j])) == i and np.sign(pth[pi]) == np.sign(oth[ok_[j]]):
                corner_pairs.append((int(pi), int(ok_[j])))
    nrm = normals(pc)
    near_corner = np.zeros(len(pc), bool)
    k = max(1, int(round(CORNER_WIN / STEP)))
    for pi, _ in corner_pairs:
        near_corner[[(pi + j) % len(pc) for j in range(-k, k + 1)]] = True
    for i, p in enumerate(pc):
        if near_corner[i]:
            continue
        d = oc - p
        along = d @ nrm[i]
        lateral = d @ np.r_[-nrm[i, 1], nrm[i, 0]]
        close = np.hypot(along, lateral) <= radius
        if not close.any():
            continue
        cost = np.where(close, along ** 2 + 9.0 * lateral ** 2, np.inf)
        j = int(np.argmin(cost))
        if abs(lateral[j]) > 0.5 * max(abs(along[j]), STEP):  # not along the normal: no clean match
            continue
        P.append(p), Q.append(oc[j]), w.append(1.0)
    for pi, oj in corner_pairs:
        P.append(pc[pi]), Q.append(oc[oj]), w.append(4.0)  # a corner pins its neighbourhood
    info = {"corners": len(corner_pairs), "matched": len(P), "points": len(pc),
            "pred_corners": pc[pk].tolist() if len(pk) else [], "corner_pairs": [(pc[a].tolist(), oc[b].tolist())
                                                                                  for a, b in corner_pairs]}
    return np.array(P).reshape(-1, 2), np.array(Q).reshape(-1, 2), np.array(w), info


def warp(xy, P, Q, w, power=2.0, reach=0.30):
    """Move points by the inverse-distance-weighted displacement (Q - P) of matches within reach.
    Returns (moved (N,2), support (N,)): support is the weight that was available (0: not moved)."""
    xy = np.atleast_2d(np.asarray(xy, float))
    if not len(P):
        return xy.copy(), np.zeros(len(xy))
    D = Q - P
    out, sup = xy.copy(), np.zeros(len(xy))
    for i, p in enumerate(xy):
        d = np.linalg.norm(P - p, axis=1)
        m = d <= reach
        if not m.any():
            continue
        wi = w[m] / np.maximum(d[m], STEP) ** power
        out[i] = p + (wi[:, None] * D[m]).sum(0) / wi.sum()
        sup[i] = float(wi.sum() * STEP ** power)
    return out, sup


def refind(anchor, grasp, fold, pred_mask, obs_mask, grid, radius=RADIUS, max_turn_deg=20.0):
    """A step re-found on the observed cloth. anchor: the outline point the step picks up; grasp:
    where it pinches (a little in from the anchor); fold: (a, b, side_point). Returns a dict with
    anchor, grasp, target and fold (moved) and why, or None with a reason when the match is too thin
    to trust (then keep the model's step)."""
    anchor, grasp = np.asarray(anchor, float), np.asarray(grasp, float)
    a, b, _ = (np.asarray(p, float) for p in fold)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    target = anchor - 2.0 * ((anchor - a) @ n) * n  # anchor reflected across the fold line
    P, Q, w, info = correspond(pred_mask, obs_mask, grid, radius)
    if info["matched"] < 0.3 * max(info["points"], 1):
        return None, {"why": "outlines too different", **info}
    # The anchor: its matched corner if it is a corner, else the warp.
    anchor2 = None
    for pc_, oc_ in info["corner_pairs"]:
        if np.linalg.norm(np.asarray(pc_) - anchor) <= NEAR:
            anchor2 = np.asarray(oc_) + (anchor - np.asarray(pc_))
            break
    how = "corner"
    if anchor2 is None:
        how = "outline"
        (anchor2,), (s,) = warp(anchor[None], P, Q, w)
        if s <= 0:
            return None, {"why": "no outline match near the anchor", **info}
    (target2, a2, b2), _ = warp(np.vstack([target, a, b]), P, Q, w)
    if np.linalg.norm(anchor2 - anchor) > radius or np.linalg.norm(target2 - target) > radius:
        return None, {"why": "moved further than the match radius", **info}
    span = target2 - anchor2
    if np.linalg.norm(span) < 0.02:
        return None, {"why": "anchor and target meet", **info}
    # Fold line: the perpendicular bisector of anchor and target (the fold lays one on the other),
    # spanning where the warped ends of the old line project onto it.
    n2 = span / np.linalg.norm(span)
    d2 = np.array([-n2[1], n2[0]])
    if d2 @ d < 0:
        d2 = -d2
    turn = math.degrees(math.atan2(d[0] * d2[1] - d[1] * d2[0], d @ d2))
    if abs(turn) > max_turn_deg:
        return None, {"why": f"fold line would turn {turn:.0f} deg", **info}
    mid = 0.5 * (anchor2 + target2)
    a3, b3 = mid + ((a2 - mid) @ d2) * d2, mid + ((b2 - mid) @ d2) * d2
    if np.linalg.norm(b3 - a3) < 0.02:
        a3, b3 = mid - 0.05 * d2, mid + 0.05 * d2
    cs, sn = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    off = grasp - anchor
    grasp2 = anchor2 + np.array([cs * off[0] - sn * off[1], sn * off[0] + cs * off[1]])
    return {"anchor": anchor2, "grasp": grasp2, "target": target2, "fold": (a3, b3, anchor2),
            "how": how, "turn_deg": turn, "anchor_moved": float(np.linalg.norm(anchor2 - anchor)),
            "target_moved": float(np.linalg.norm(target2 - target))}, info
