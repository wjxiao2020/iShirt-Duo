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


def cloth_components(bev, close_cells):
    """The shirt in a bird's-eye mask: gaps up to 2 x close_cells bridged (a morphological close;
    0: none), holes filled, then only the largest piece. Returns (mask, dropped): dropped lists the other
    pieces as (cells, (row, col) centroid).
    Bright white cloth reads as floor in patches: the folded stack of run 20261208-130659 came out
    as three pieces full of gaps, and the grasp snapped 8 cm into it off the real edge; closed and
    filled, the snap moved it 1 cm. Anything still apart is not the shirt: a strip of red tape by
    the base (runs 20261207-164945 to 165538), something 45 cm off at the edge of the view that
    put the side stance 50 cm out (run 20261208-132928)."""
    import cv2
    from scipy import ndimage
    b = np.asarray(bev).astype(np.uint8)
    if close_cells > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_cells + 1, 2 * close_cells + 1))
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k)
    b = ndimage.binary_fill_holes(b).astype(np.uint8)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 2:
        return b.astype(bool), []
    keep = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    dropped = [(int(st[i, cv2.CC_STAT_AREA]), (float(cen[i, 1]), float(cen[i, 0]))) for i in range(1, n) if i != keep]
    return lbl == keep, dropped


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
    """Point cloud (N,2) -> bool grid with the same layout as birdseye() (np.arange cell counts:
    1.6 m / 0.003 m is 534 cells there, not round() = 533; run 141711 crashed comparing the two)."""
    nx = len(np.arange(grid_x[0], grid_x[1], res))
    ny = len(np.arange(grid_y[0], grid_y[1], res))
    g = np.zeros((ny, nx), bool)
    c = np.round((pts[:, 0] - grid_x[0]) / res).astype(int)
    r = np.round((pts[:, 1] - grid_y[0]) / res).astype(int)
    ok = (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
    g[r[ok], c[ok]] = True
    return g


def near_polyline(pts, grid_x, grid_y, res, r):
    """Bool grid (birdseye layout): cells within r of the polyline through pts (N,2)."""
    xs, ys = np.arange(grid_x[0], grid_x[1], res), np.arange(grid_y[0], grid_y[1], res)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X, Y], -1)
    pts = np.asarray(pts, float).reshape(-1, 2)
    d = np.full(X.shape, np.inf)
    segs = list(zip(pts[:-1], pts[1:])) if len(pts) > 1 else [(pts[0], pts[0])]
    for a, b in segs:
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(P - (a + t[..., None] * ab), axis=-1))
    return d < r


def iou(a, b):
    u = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / u) if u else 0.0


# ---- triangle fold (fold_style:=triangle): collar toward the robot, sleeves from the front,
# the rest from the shirt's side

def shirt_axes(L):
    """Shirt frame from landmarks: (hem centre, u across the hem toward +x of the plan frame,
    v from the hem toward the shoulders, hem width W, hem-to-shoulder length H)."""
    L = {k: np.asarray(v, float) for k, v in L.items()}
    hl, hr = L["hem_left"], L["hem_right"]
    c = 0.5 * (hl + hr)
    W = float(np.linalg.norm(hr - hl))
    u = (hr - hl) / max(W, 1e-9)
    if u[0] < 0:
        u = -u
    v = np.array([-u[1], u[0]])
    sh = 0.5 * (L["shoulder_left"] + L["shoulder_right"])
    if (sh - c) @ v < 0:
        v = -v
    return c, u, v, W, float((sh - c) @ v)


def plan_triangle(L, inset=0.015, overshoot=0.03):
    """Fold in six pick-places :

    1-2. Each sleeve: the middle of the cuff edge, `inset` in toward the body, over a line
         parallel to the centre line at that side's seam (the outer of armpit and hem corner), so
         both sleeves lie flat along the sides and the two folds are parallel. (The armpit-shoulder
         line, used before, slants in toward the collar, so the sleeves went over at an angle.)
    3-4. Each hem corner up and in at 45 degrees to the centre line, half the hem width above
         the hem: the two flaps make a triangle with its tip at the hem centre.
    5.   The tip up to `overshoot` past the shoulder line (the collar), so it lies on top of the
         collar, not tucked under it.
    6.   The middle of the left edge all the way over onto the right edge (fold line: the centre
         line). "edge_mid": before grasping, the grasp is put at the middle of the side as seen
         (edge_middle), not where the model expects it.

    Steps carry "stance": "front" (sleeves, from where the robot parks) or "side" (the rest,
    after FoldTask.reposition has moved the robot to the shirt's -x side), and "close_dir": the unit
    vector (plan frame) the jaws close along, across the edge at the anchor (StretchIO.jaw_roll).
    Closing along the edge instead pinches a fold of cloth, or nothing, between the finger pads."""
    P = {k: np.asarray(v, float) for k, v in L.items()}
    c, u, v, W, H = shirt_axes(P)
    at = lambda s, t: c + s * u + t * v
    unit = lambda d: np.asarray(d, float) / max(float(np.linalg.norm(d)), 1e-9)
    # Sleeve "left/right" by plan-frame x (the perceived names flip with the shirt's orientation).
    sides = []
    for name in ("left", "right"):
        end = P.get(f"sleeve_{name}_end", P.get(f"sleeve_{name}_high", P.get(f"sleeve_{name}_top")))
        sides.append((end, P[f"armpit_{name}"], P[f"hem_{name}"]))
    sides.sort(key=lambda s: s[0][0])
    folds, steps = [], []
    for i, (end, arm, hem) in enumerate(sides):
        # The side seam, across the shirt (u) from the centre line: the outer of armpit and hem
        # corner, so the fold line runs along the body's side and no body cloth is on the flap side.
        s_end = float((end - c) @ u)
        side = 1.0 if s_end > 0 else -1.0
        s_line = side * max(side * float((arm - c) @ u), side * float((hem - c) @ u))
        a, b = at(s_line, 0.0), at(s_line, 1.0)  # parallel to the centre line
        # In from the cuff straight across toward the fold line (across the cuff edge), at most half way.
        n = abs(s_line - s_end)
        d = -side * u
        grasp = end + min(inset, 0.5 * n) * d
        folds.append((a, b, end))
        steps.append({"label": f"{i + 1}/6 {'Left' if i == 0 else 'Right'} sleeve over", "grasp": grasp,
                      "anchor": end, "fold": i, "stance": "front", "close_dir": unit(d)})
    h = 0.5 * W  # 45 degrees: the corners meet half the hem width above the hem
    f = 0.5 * (H + overshoot)  # the tip (at the hem centre) lands at 2 f = H + overshoot
    mid = 0.5 * (f + H)  # half way up what is left after step 5
    folds += [
        (at(0, 0), at(-h, h), at(-0.5 * W, 0)),
        (at(0, 0), at(h, h), at(0.5 * W, 0)),
        (at(-1, f), at(1, f), at(0, 0)),
        (at(0, 0), at(0, 1), at(-0.5 * W, mid)),
    ]
    # (label, grasp, fold, anchor: the edge / corner point picked up, close_dir: a corner closes
    # along its bisector, into the cloth; an edge across itself)
    side = [
        ("3/6 Left hem corner to the centre", at(-0.5 * W + inset, inset), 2, at(-0.5 * W, 0), unit(u + v)),
        ("4/6 Right hem corner to the centre", at(0.5 * W - inset, inset), 3, at(0.5 * W, 0), unit(-u + v)),
        ("5/6 Hem tip up past the collar", at(0, inset), 4, at(0, 0), v),
        ("6/6 Left edge over onto the right edge", at(-0.5 * W + inset, mid), 5, at(-0.5 * W, mid), u),
    ]
    # Steps 3-4 make the triangle every later fold is laid on: without one of them the rest folds a
    # half-made shape, so they are never skipped, the fold stops instead.
    steps += [{"label": lab, "grasp": g, "anchor": a, "fold": f_, "stance": "side", "close_dir": cd,
               **({"required": True} if f_ in (2, 3) else {}), **({"edge_mid": True} if f_ == 5 else {})}
              for lab, g, f_, a, cd in side]
    return steps, folds


def edge_middle(obs, grid, fold, inset=0.015, band=0.015, min_pts=50):
    """The middle of the flap's outer edge in a look: the cloth on the flap side of the fold line
    (fold = (a, b, flap side point)), its extent along the line (robust ends), and at half way the
    edge farthest out from the line. Returns (anchor on the edge, grasp `inset` in from it toward the
    line) or None when too little cloth is seen there. Step 6 grasps here: the folded stack's side
    is not where the model puts it (the hem corners and tip bunch and slide), and a grasp off the
    middle swings the flap over crooked."""
    a, b, sp = (np.asarray(p, float) for p in fold)
    d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
    n = np.array([-d[1], d[0]])
    if (sp - a) @ n < 0:
        n = -n
    P = mask_points(obs, *grid)
    if not len(P):
        return None
    out, along = (P - a) @ n, (P - a) @ d
    flap = out > 0
    if flap.sum() < min_pts:
        return None
    lo, hi = np.percentile(along[flap], [1, 99])
    mid = 0.5 * (lo + hi)
    near = flap & (np.abs(along - mid) < band)
    if near.sum() < 5:
        return None
    e = float(np.percentile(out[near], 98))  # the edge, robust to a speck
    if e < 2 * inset:
        return None
    anchor = a + mid * d + e * n
    return anchor, anchor - inset * n


# ---- stances: where the base stands for the steps out of reach from where it parked, and the
# route there


def to_frame(xy, pose):
    """Plan-frame points -> the frame of a base at pose (x, y, yaw): p' = Rz(-yaw) (p - (x, y))."""
    x0, y0, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.asarray(xy, float) - np.array([x0, y0])
    return d @ np.array([[c, -s], [s, c]])


def side_stance(cloud, u, standoff, max_far=None, min_standoff=None, reach_pts=None):
    """Where the base goes to fold from the shirt's -x side, arm toward the shirt.

    cloud: plan-frame points of the (partly folded) shirt; u: shirt's across-hem axis (+x).
    The base drives along v (perpendicular to u) at `standoff` from the nearest cloth.
    Returns dict: pose (x, y, yaw) of the side stance, turn (x, y): where it turns, on the
    current drive line y = 0, arm (unit vector toward the shirt), near/far (cloth distances
    from the new drive line). max_far: how far out the arm reaches; the standoff shrinks (not below
    min_standoff) to bring reach_pts (the grasp and place points of the folds done from there)
    within it, or without them the cloth's far edge."""
    a = np.asarray(u, float) / np.linalg.norm(u)
    h = np.array([-a[1], a[0]])  # heading with the arm side (-y of the base) toward +a
    proj_a, proj_h = cloud @ a, cloud @ h
    near, far = float(proj_a.min()), float(proj_a.max())
    # Only what the arm must reach from here counts: the rest of the shirt may lie past it
    # (run 20261207-164208: the whole shirt's far edge, 0.96 m, pulled the base in to its minimum).
    need = far if reach_pts is None or not len(reach_pts) else float((np.asarray(reach_pts, float) @ a).max())
    if max_far is not None and need - near + standoff > max_far:
        standoff = max(min_standoff if min_standoff is not None else 0.0, max_far - (need - near))
    perp = near - standoff
    along = float(0.5 * (proj_h.min() + proj_h.max()))
    pose_xy = perp * a + along * h
    if abs(h[1]) < 0.5:
        raise ValueError(f"shirt axis {np.round(a, 2)} too far from the plan-frame x axis to drive around it")
    turn = pose_xy - (pose_xy[1] / h[1]) * h  # where the new drive line crosses the current one (y = 0)
    return {"pose": (float(pose_xy[0]), float(pose_xy[1]), float(np.arctan2(h[1], h[0]))),
            "turn": (float(turn[0]), float(turn[1])), "arm": a, "near": standoff, "far": far - perp, "standoff": standoff}


def bottom_stance(cloud, v, standoff, base_xy=(0.0, 0.0), turn_clear=0.42, max_far=None, min_standoff=None,
                  reach_pts=None):
    """Where the base goes to fold from beyond the hem (the end of the shirt away from the robot),
    arm toward the shirt, and the route there: the front stance's drive line runs along the
    collar, so the base drives along it past one end of the shirt, turns to drive down past the
    hem, and turns again to drive along the hem.

    cloud: plan-frame points of the (partly folded) shirt; v: shirt axis from the hem toward the
    collar (about +y: the collar faces the robot). standoff: base centre to the nearest cloth (the
    hem). turn_clear: how far each turn point stays from the cloth (turn radius + clearance).
    Returns the side_stance dict (pose, arm, near, far, standoff) plus kind "bottom", route (the
    two turn points) and headings (the heading driven after each turn)."""
    a = np.asarray(v, float) / np.linalg.norm(v)
    h = np.array([-a[1], a[0]])  # heading with the arm side (-y of the base) toward +a
    proj_a, proj_h = cloud @ a, cloud @ h
    near, far = float(proj_a.min()), float(proj_a.max())
    # Only what the arm must reach from here counts: the rest of the shirt may lie past it
    # (run 20261207-164208: the whole shirt's far edge, 0.96 m, pulled the base in to its minimum).
    need = far if reach_pts is None or not len(reach_pts) else float((np.asarray(reach_pts, float) @ a).max())
    if max_far is not None and need - near + standoff > max_far:
        standoff = max(min_standoff if min_standoff is not None else 0.0, max_far - (need - near))
    perp = near - standoff
    pose_xy = perp * a + float(0.5 * (proj_h.min() + proj_h.max())) * h
    if abs(h[0]) < 0.5:
        raise ValueError(f"shirt axis {np.round(a, 2)} too far from the plan-frame y axis to drive around its hem")
    bx, by = (float(c) for c in base_xy[:2])

    def corner(x):
        # The second turn point on the stance's own drive line (through the pose along h), where
        # it crosses x: the base drives the last leg along h, parallel to the hem at the standoff.
        # At (x, pose y) instead, a shirt lying 5 degrees off square put that leg 6 cm closer to
        # the shirt than the standoff (run 20261207-164208, 0.71 m leg).
        return pose_xy + ((x - pose_xy[0]) / h[0]) * h

    # Around either end of the shirt; shortest first (the caller takes the first clear one).
    routes = sorted((abs(x - bx) + abs(float(corner(x)[1]) - by) + float(np.linalg.norm(pose_xy - corner(x))),
                     [(x, by), (x, float(corner(x)[1]))])
                    for x in (float(cloud[:, 0].max()) + turn_clear, float(cloud[:, 0].min()) - turn_clear))
    travel, route = routes[0]
    down = float(np.arctan2(np.sign(pose_xy[1] - by) or -1.0, 0.0))  # driving from the collar line to the hem line
    return {"kind": "bottom", "pose": (float(pose_xy[0]), float(pose_xy[1]), float(np.arctan2(h[1], h[0]))),
            "turn": route[0], "route": route, "headings": [down, float(np.arctan2(h[1], h[0]))], "arm": a,
            "near": standoff, "far": far - perp, "standoff": standoff, "travel": travel,
            "routes": [r for _, r in routes]}


def route_problems(cloud, start, route, end, half_width, turn_clear, clearance, from_start=False):
    """Cloth in the way of a base route: start -> each turn point in `route` -> end, driving in
    straight lines (base half_width + clearance off the cloth), turning in place at each turn
    point (turn_clear off the cloth). List of str, empty when the way is clear.
    from_start: a base already nearer the cloth than clearance may still drive where it never
    gets nearer than it is at start (a correction away from the cloth)."""
    pts = [np.asarray(p, float)[:2] for p in [start, *route, end]]
    problems = []
    if from_start and len(cloud):
        clearance = min(clearance, float(np.min(np.linalg.norm(cloud - pts[0], axis=1))) - half_width)
    for i, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
        d = q - p
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            continue
        t = np.clip((cloud - p) @ d / L**2, 0.0, 1.0)
        gap = float(np.min(np.linalg.norm(cloud - (p + t[:, None] * d), axis=1))) - half_width
        if gap < clearance - 1e-3:
            problems.append(f"leg {i + 1}: cloth {gap:.2f} m from the base's side (needs {clearance:.2f})")
    for i, p in enumerate(pts[1:-1]):
        dist = float(np.min(np.linalg.norm(cloud - p, axis=1)))
        if dist < turn_clear:
            problems.append(f"turn {i + 1}: cloth {dist:.2f} m from the turn point (needs {turn_clear:.2f})")
    return problems


def _shift_scores(pts, ob, grid_x, grid_y, res, n):
    """IoU of the points rastered at res and shifted by every whole number of cells in [-n, n] on x
    and y, against ob (the observed mask at res): the same score as iou(raster(pts + shift), ob),
    for all shifts at once. Returns (shift offsets in cells (k, 2) as (dx, dy), scores (k,))."""
    ny, nx = ob.shape
    c = np.round((pts[:, 0] - grid_x[0]) / res).astype(int) + n
    r = np.round((pts[:, 1] - grid_y[0]) / res).astype(int) + n
    keep = (r >= 0) & (r < ny + 2 * n) & (c >= 0) & (c < nx + 2 * n)
    cells = np.zeros((ny + 2 * n, nx + 2 * n), bool)  # padded: a shift may bring a point onto the grid
    cells[r[keep], c[keep]] = True
    r, c = np.nonzero(cells)
    r, c = r - n, c - n
    k = np.arange(-n, n + 1)
    dx, dy = (a.ravel() for a in np.meshgrid(k, k))
    R, C = r[:, None] + dy[None, :], c[:, None] + dx[None, :]
    ok = (R >= 0) & (R < ny) & (C >= 0) & (C < nx)
    inter = np.count_nonzero(ob[np.where(ok, R, 0), np.where(ok, C, 0)] & ok, axis=0)
    union = ok.sum(0) + np.count_nonzero(ob) - inter
    return np.c_[dx, dy], np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def _rot(pts, c0, dyaw):
    cs, sn = np.cos(dyaw), np.sin(dyaw)
    return (pts - c0) @ np.array([[cs, sn], [-sn, cs]]) + c0


def register(pred, obs, grid_x, grid_y, res, max_shift=0.10, max_rot_deg=8.0):
    """Rigid 2D correction (x, y, yaw about the predicted centroid) that best overlays the
    predicted cloth points on the observed mask (IoU). Returns dict c0 (rotation centre), dx, dy,
    dyaw, iou_before, iou_after and at_edge (the best is on the search window's edge: the true
    correction may lie past it); apply it with apply_rigid.

    Coarse to fine: every turn (2 deg) and shift (2 cm) in the window on a 2 cm grid, then around
    the best at 1 cm / 0.5 deg, then the shift (and the turn +-0.5 deg) at full resolution. Each shift sweep scores all
    shifts at once (_shift_scores). The exhaustive 1 cm / 1 deg search took 4-7 s of CPU a call."""
    full = np.asarray(pred, float)
    c0 = full.mean(0)
    sub = full[:: len(full) // 6000 + 1] if len(full) > 6000 else full
    masks = {}

    def ob_at(rc):
        if rc not in masks:
            masks[rc] = obs if rc == res else raster(mask_points(obs, grid_x, grid_y, res), grid_x, grid_y, rc)
        return masks[rc]

    def best_shift(pts, base, rc, half):
        """Best (dx, dy, score) of pts + base + whole-cell shifts within +-half (m) at cell size rc."""
        n = max(1, int(np.ceil(half / rc - 1e-9)))
        offs, sc = _shift_scores(pts + base, ob_at(rc), grid_x, grid_y, rc, n)
        i = int(np.argmax(sc))
        return base[0] + offs[i, 0] * rc, base[1] + offs[i, 1] * rc, float(sc[i])

    # 1. Coarse: the whole window.
    rc1 = max(res, 0.02)
    best = (0.0, 0.0, 0.0, -1.0)
    for deg in np.arange(-max_rot_deg, max_rot_deg + 1e-9, 2.0):
        dx, dy, sc = best_shift(_rot(sub, c0, np.radians(deg)), np.zeros(2), rc1, max_shift)
        if sc > best[3]:
            best = (dx, dy, float(deg), sc)
    # 2. Around it at 1 cm / 0.5 deg (the turn stays inside the window).
    rc2 = max(res, 0.01)
    dx0, dy0, deg0, _ = best
    best = (dx0, dy0, deg0, -1.0)
    for deg in np.arange(deg0 - 2.0, deg0 + 2.0 + 1e-9, 0.5):
        if abs(deg) > max_rot_deg + 1e-9:
            continue
        dx, dy, sc = best_shift(_rot(sub, c0, np.radians(deg)), np.array([dx0, dy0]), rc2, rc1 + rc2)
        if sc > best[3]:
            best = (dx, dy, float(deg), sc)
    # 3. The shift at full resolution, all points, at that turn and the ones either side of it.
    dx0, dy0, deg0, _ = best
    best = (dx0, dy0, deg0, -1.0)
    for deg in (deg0, deg0 - 0.5, deg0 + 0.5):
        if abs(deg) > max_rot_deg + 1e-9:
            continue
        dx, dy, sc = best_shift(_rot(full, c0, np.radians(deg)), np.array([dx0, dy0]), res, rc2)
        if sc > best[3]:
            best = (dx, dy, float(deg), sc)
    dx, dy, deg, sc = best
    dyaw = float(np.radians(deg))
    edge = max(abs(dx), abs(dy)) > max_shift - 0.5 * rc1 or abs(deg) > max_rot_deg - 0.5
    return {"c0": c0, "dx": float(dx), "dy": float(dy), "dyaw": dyaw,
            "iou_before": iou(raster(full, grid_x, grid_y, res), obs), "iou_after": sc, "at_edge": bool(edge),
            "max_shift": max_shift, "max_rot_deg": max_rot_deg}


def apply_rigid(xy, c0, dx, dy, dyaw):
    """Apply register()'s correction (rotation dyaw about c0, then shift) to plan-frame points."""
    cs, sn = np.cos(dyaw), np.sin(dyaw)
    return (np.asarray(xy, float) - c0) @ np.array([[cs, sn], [-sn, cs]]) + c0 + [dx, dy]
