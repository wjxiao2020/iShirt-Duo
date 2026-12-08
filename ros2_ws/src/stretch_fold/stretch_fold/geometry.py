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


def cloth_components(bev, min_frac):
    """The cloth in a bird's-eye mask: its connected pieces at least min_frac of the largest one.
    Returns (mask, dropped): dropped lists the other pieces as (cells, (row, col) centroid). A small
    blob that is not the floor's colour (a strip of red tape 10 cm from the base, runs
    20261207-164945 to 165538) is not the shirt, and planning around it as cloth stopped the run."""
    import cv2
    b = np.asarray(bev).astype(np.uint8)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 2:
        return np.asarray(bev, bool), []
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= min_frac * areas.max()) + 1
    dropped = [(int(st[i, cv2.CC_STAT_AREA]), (float(cen[i, 1]), float(cen[i, 0]))) for i in range(1, n) if i not in keep]
    return np.isin(lbl, keep), dropped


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
    """Fold in six pick-places (same (steps, folds) format as plan_from_landmarks):

    1-2. Each sleeve: the middle of the cuff edge, `inset` in toward the body, over the
         armpit-shoulder line.
    3-4. Each hem corner up and in at 45 degrees to the centre line, half the hem width above
         the hem: the two flaps make a triangle with its tip at the hem centre.
    5.   The tip up so the point gripped (`inset` in from it) lands `overshoot` past the top of
         the collar (the collar_center landmark, or the shoulder line if it is lower), so the
         tip lies on top of the collar, not tucked under it.
    6.   The middle of the left edge all the way over onto the right edge (fold line: the centre
         line).

    Steps carry "stance": "front" (sleeves, from where the robot parks) or "side" (the rest,
    after FoldTask.reposition has moved the robot to the shirt's -x side)."""
    P = {k: np.asarray(v, float) for k, v in L.items()}
    c, u, v, W, H = shirt_axes(P)
    at = lambda s, t: c + s * u + t * v
    # Sleeve "left/right" by plan-frame x (the perceived names flip with the shirt's orientation).
    sides = []
    for name in ("left", "right"):
        end = P.get(f"sleeve_{name}_end", P.get(f"sleeve_{name}_high", P.get(f"sleeve_{name}_top")))
        sides.append((end, P[f"armpit_{name}"], P[f"shoulder_{name}"]))
    sides.sort(key=lambda s: s[0][0])
    folds, steps = [], []
    for i, (end, arm, sh) in enumerate(sides):
        # In from the cuff toward the middle of the fold line, at most half way there.
        d = 0.5 * (arm + sh) - end
        n = float(np.linalg.norm(d))
        grasp = end + min(inset, 0.5 * n) * d / max(n, 1e-9)
        folds.append((arm, sh, end))
        steps.append({"label": f"{i + 1}/6 {'Left' if i == 0 else 'Right'} sleeve over", "grasp": grasp,
                      "anchor": end, "fold": i, "stance": "front"})
    h = 0.5 * W  # 45 degrees: the corners meet half the hem width above the hem
    # The collar's top edge stands ~3 cm above the shoulder line: a tip aimed 3 cm past the shoulders
    # landed at the collar, and the gripped point (inset in from the tip) below it (run 20261208).
    top = max(H, float((P["collar_center"] - c) @ v)) if "collar_center" in P else H
    f = 0.5 * (top + overshoot + inset)  # the grasp (inset up from the tip) lands at 2 f - inset = top + overshoot
    mid = 0.5 * (f + H)  # half way up what is left after step 5
    folds += [
        (at(0, 0), at(-h, h), at(-0.5 * W, 0)),
        (at(0, 0), at(h, h), at(0.5 * W, 0)),
        (at(-1, f), at(1, f), at(0, 0)),
        (at(0, 0), at(0, 1), at(-0.5 * W, mid)),
    ]
    # (label, grasp, fold, anchor: the edge / corner point picked up; the gripper camera moves the
    # grasp to edge_inset from the real edge nearest it, FoldTask.edge_correct)
    side = [
        ("3/6 Left hem corner to the centre", at(-0.5 * W + inset, inset), 2, at(-0.5 * W, 0)),
        ("4/6 Right hem corner to the centre", at(0.5 * W - inset, inset), 3, at(0.5 * W, 0)),
        ("5/6 Hem tip up past the collar", at(0, inset), 4, at(0, 0)),
        ("6/6 Left edge over onto the right edge", at(-0.5 * W + inset, mid), 5, at(-0.5 * W, mid)),
    ]
    # Steps 3-4 make the triangle every later fold is laid on: without one of them the rest folds a
    # half-made shape, so they are never skipped (skip_unreachable), the fold stops instead.
    steps += [{"label": lab, "grasp": g, "anchor": a, "fold": f_, "stance": "side",
               **({"required": True} if f_ in (2, 3) else {})} for lab, g, f_, a in side]
    return steps, folds


# ---- rectangle fold (fold_style:=rectangle): same lay-out and stances as the triangle fold,
# but folded into a W/2 x H/2 rectangle

def plan_rectangle(L, inset=0.03):
    """Fold in five pick-places (same (steps, folds) format as plan_from_landmarks):

    1-2. Right sleeve in, then left: the middle of the cuff, `inset` in along the sleeve, over the
         body's side line (through the armpit, along the shirt), so the whole sleeve lands on the
         body. (The cuff's shoulder-side corner over the armpit-shoulder line folded the sleeve
         onto itself, run 20261202-111505; a grasp on the outline itself missed the cloth.)
    3-4. Left half onto the right half, about the centre line: the left shoulder onto the right
         shoulder, then the left hem corner onto the right hem corner.
    5.   Collar down to the hem (fold line half way up).

    "Left" / "right" are by plan-frame x: right = +x, toward the robot's front. Sleeves are done
    from where the robot parks ("front": collar toward the robot, sleeves near it, carried along
    the base); right first leaves the base at the -x end, where Reposition goes. Steps 3-5 are
    done from the shirt's -x side ("side"): there the left half is the near half, so steps 3-4
    reach out straight across the shirt (near grasp, wrist down; place at the far edge), and the
    last fold is carried along the base."""
    P = {k: np.asarray(v, float) for k, v in L.items()}
    c, u, v, W, H = shirt_axes(P)
    at = lambda s, t: c + s * u + t * v
    uv = lambda p: np.array([(p - c) @ u, (p - c) @ v])
    sides = []
    for name in ("left", "right"):
        end = P.get(f"sleeve_{name}_end", P.get(f"sleeve_{name}_high", P.get(f"sleeve_{name}_top")))
        sides.append((end, P[f"armpit_{name}"], P[f"shoulder_{name}"]))
    sides.sort(key=lambda s: s[0][0])  # [left (-x), right (+x)]
    (end_l, arm_l, sh_l), (end_r, arm_r, sh_r) = sides

    def cuff_grasp(end, arm):
        d = arm - end
        return end + min(inset, 0.5 * float(np.linalg.norm(d))) * d / max(float(np.linalg.norm(d)), 1e-9)

    folds = [
        (arm_r, arm_r + v, end_r),  # side line through the armpit, along the shirt; the sleeve is the flap
        (arm_l, arm_l + v, end_l),
        (at(0, 0), at(0, 1), at(-0.5 * W, 0.5 * H)),  # centre line, left half is the flap
        (at(-1, 0.5 * H), at(1, 0.5 * H), at(0, H)),  # half way up, the top is the flap
    ]
    # Top edge of the folded half at a quarter of the width: the shoulder line out to the
    # shoulder, then the sleeve fold line down to the armpit.
    s_sh, s_arm = uv(sh_r), uv(arm_r)
    q = 0.25 * W
    if q <= s_sh[0] or s_arm[0] <= s_sh[0]:
        top_q = s_sh[1]
    else:
        f = min(1.0, (q - s_sh[0]) / (s_arm[0] - s_sh[0]))
        top_q = s_sh[1] + f * (s_arm[1] - s_sh[1])
    steps = [
        {"label": "1/5 Right sleeve in", "grasp": cuff_grasp(end_r, arm_r), "anchor": end_r, "fold": 0, "stance": "front"},
        {"label": "2/5 Left sleeve in", "grasp": cuff_grasp(end_l, arm_l), "anchor": end_l, "fold": 1, "stance": "front"},
        # Steps 3-4 fold the half every later fold is laid on: never skipped (see plan_triangle).
        {"label": "3/5 Left shoulder onto the right shoulder", "grasp": sh_l + inset * u - inset * v, "anchor": sh_l,
         "fold": 2, "stance": "side", "required": True},
        {"label": "4/5 Left hem corner onto the right hem corner", "grasp": at(-0.5 * W + inset, inset),
         "anchor": at(-0.5 * W, 0), "fold": 2, "stance": "side", "required": True},
        {"label": "5/5 Collar down to the hem", "grasp": at(q, max(0.5 * H + inset, top_q - 2 * inset)),
         "anchor": at(q, top_q), "fold": 3, "stance": "side"},
    ]
    return steps, folds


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


def route_problems(cloud, start, route, end, half_width, turn_clear, clearance):
    """Cloth in the way of a base route: start -> each turn point in `route` -> end, driving in
    straight lines (base half_width + clearance off the cloth), turning in place at each turn
    point (turn_clear off the cloth). List of str, empty when the way is clear."""
    pts = [np.asarray(p, float)[:2] for p in [start, *route, end]]
    problems = []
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


def register(pred, obs, grid_x, grid_y, res, max_shift=0.10, max_rot_deg=8.0):
    """Rigid 2D correction (x, y, yaw about the predicted centroid) that best overlays the
    predicted cloth points on the observed mask (IoU). Returns dict c0 (rotation centre), dx, dy,
    dyaw, iou_before, iou_after; apply it with apply_rigid."""
    full = np.asarray(pred, float)
    c0 = full.mean(0)
    pred = full[:: len(full) // 6000 + 1] if len(full) > 6000 else full  # coarse search only

    def score(pts, r, ob):
        return iou(raster(pts, grid_x, grid_y, r), ob)

    f = max(1, int(round(0.01 / res)))
    rc = res * f
    ob_c = raster(mask_points(obs, grid_x, grid_y, res), grid_x, grid_y, rc)
    best = (0.0, 0.0, 0.0, -1.0)
    for dyaw in np.radians(np.arange(-max_rot_deg, max_rot_deg + 0.1, 1.0)):
        cs, sn = np.cos(dyaw), np.sin(dyaw)
        rot = (pred - c0) @ np.array([[cs, sn], [-sn, cs]]) + c0
        for dx in np.arange(-max_shift, max_shift + 1e-9, 0.01):
            for dy in np.arange(-max_shift, max_shift + 1e-9, 0.01):
                s = score(rot + [dx, dy], rc, ob_c)
                if s > best[3]:
                    best = (dx, dy, dyaw, s)
    dx0, dy0, dyaw, _ = best
    cs, sn = np.cos(dyaw), np.sin(dyaw)
    rot = (full - c0) @ np.array([[cs, sn], [-sn, cs]]) + c0
    fine = (dx0, dy0, -1.0)
    for dx in np.arange(dx0 - 0.01, dx0 + 0.0101, res):
        for dy in np.arange(dy0 - 0.01, dy0 + 0.0101, res):
            s = score(rot + [dx, dy], res, obs)
            if s > fine[2]:
                fine = (dx, dy, s)
    return {"c0": c0, "dx": float(fine[0]), "dy": float(fine[1]), "dyaw": float(dyaw),
            "iou_before": score(full, res, obs), "iou_after": float(fine[2])}


def apply_rigid(xy, c0, dx, dy, dyaw):
    """Apply register()'s correction (rotation dyaw about c0, then shift) to plan-frame points."""
    cs, sn = np.cos(dyaw), np.sin(dyaw)
    return (np.asarray(xy, float) - c0) @ np.array([[cs, sn], [-sn, cs]]) + c0 + [dx, dy]
