"""Classical t-shirt landmark detection, as the real-robot pipeline would do it.

1. Capture RGB from one or more calibrated cameras (sim: MuJoCo camera pose + fovy;
   real robot: RealSense intrinsics + TF from camera to base_link).
2. Segment the shirt by colour (saturated shirt vs. neutral table).
3. Project each view's mask onto the table plane and fuse -> bird's-eye mask in metres,
   in the robot frame. Fusing views covers what one view misses (FOV, arm occlusion).
4. Landmarks from the silhouette: convexity defects -> armpits + collar; contour
   extremes -> sleeve ends, hem corners, shoulders.

Segmentation: "saturation" (fast; needs a colourful shirt), "table" (any shirt colour that
differs from a single-colour table: model the table's colour, keep what does not match) or
"reference" (anything that changed since the same looks at the empty table: works on any
background, including a mat, and the robot's own body cancels out).
Orientation: any rotation; the silhouette is matched against a t-shirt template at the four
principal-axis candidates, so the collar side is found even when the hem faces away.
"""

from __future__ import annotations

import cv2
import numpy as np  # mujoco is imported only where the sim renders (not needed on the robot)

from .scene import TABLE_DEPTH, TABLE_HALF_X, TABLE_NEAR_Y, TABLE_Z

GRID_RES = 0.003  # m per bird's-eye pixel
GRID_X = (-0.8, 0.8)
GRID_Y = (-1.2, 0.0)  # arm side; 1.2 m so a cloth placed too far shows its true size (then fails the reach check)


def render(m, d, cam_name, h=360, w=640):
    import mujoco

    cam = m.camera(cam_name).id
    r = mujoco.Renderer(m, h, w)
    r.update_scene(d, cam)
    img = r.render()
    r.close()
    K = {"pos": d.cam_xpos[cam].copy(), "R": d.cam_xmat[cam].reshape(3, 3).copy(), "fovy": float(m.cam_fovy[cam]), "h": h, "w": w}
    return img, K


def segment(img):
    """Shirt = strongly saturated pixels. Table (white), floor (grey) and robot (black) are not."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = (hsv[..., 1] > 90) & (hsv[..., 2] > 60)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask.astype(bool)


def pixel_heights(depth, K, R, t):
    """Per-pixel height (planning-frame z, m) from a depth image aligned to the colour image.
    depth: metres (0/nan = no reading). R, t: optical frame -> planning frame. nan where no depth."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = np.where(np.isfinite(depth) & (depth > 0.05), depth, np.nan)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    return pc @ np.asarray(R, float)[2] + float(t[2])


def segment_table_depth(rgb, depth, K, R, t, table_z, band=(-0.015, 0.05), ring_px=25, min_dist=5.0,
                        light_w=1.0, otsu_max_range=1.8, work_xy=None, debug=None):
    """Cloth on a table of unknown size, for pale cloth (grey/beige) where saturation fails.

    1. Depth gate: keep pixels within `band` of the table top. The floor behind a small table,
       chairs and walls are rejected however they are coloured.
    2. The table is the largest such region (holes closed: cloth with missing depth stays in).
    3. Table colour = median CIELAB over a ring along that region's border (bare table: the
       cloth sits inside it). Cloth = on-table pixels far from that colour; lightness counts,
       so grey/beige on a white table separates. Same colour as the table cannot -> use a mat.
    debug: dict to fill with intermediate masks/values for logging.
    """
    hgt = pixel_heights(depth, K, R, t)
    # The band widens with range: D435i depth noise grows with distance (~1-2 % of range), so a
    # fixed band breaks a far surface (the floor at 1.5-3 m) into fragments.
    with np.errstate(invalid="ignore"):
        rng_ = np.nan_to_num(depth, nan=0.0)
        on = (hgt > table_z + band[0] - 0.015 * rng_) & (hgt < table_z + band[1] + 0.01 * rng_)
    on8 = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    on8 = cv2.morphologyEx(on8, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(on8, 8)
    if n < 2:
        raise RuntimeError("no table surface in the depth image")
    table = (lab_cc == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    table = cv2.morphologyEx(table, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    inner = cv2.erode(table, np.ones((2 * ring_px + 1, 2 * ring_px + 1), np.uint8))
    ring = table.astype(bool) & ~inner.astype(bool) & on
    if ring.sum() < 500:
        raise RuntimeError("table region too small to sample its colour")
    lab = _lab(rgb)
    ref = np.median(lab[ring], axis=0)
    dist = np.sqrt((light_w * (lab[..., 0] - ref[0])) ** 2 + (lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
    # Threshold: Otsu's split of the colour distances over the table (towel vs bare table),
    # never below min_dist (sensor noise / lighting gradients) unless the ring itself is quiet.
    dr = dist[ring]
    noise = float(np.median(dr) + 6 * np.median(np.abs(dr - np.median(dr))))
    # Otsu over the nearby surface only: bright clutter far away (a chair base 2 m off) would
    # otherwise set the split and hide low-contrast cloth (grey shirt on dark carpet).
    # Only pixels whose depth really is on the surface (not the closed holes: the robot's own
    # white markers sit over the floor in the image), and nearby.
    near = table.astype(bool) & on & (np.nan_to_num(depth, nan=99.0) < otsu_max_range)
    if work_xy is not None:  # ... and inside the work area in front of the arm (plan-frame xy box)
        v_, u_ = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
        z_ = np.nan_to_num(depth, nan=0.0)
        pc_ = np.stack([(u_ - K[0, 2]) / K[0, 0] * z_, (v_ - K[1, 2]) / K[1, 1] * z_, z_], -1) @ np.asarray(R, float).T + t
        (x0, x1), (y0, y1) = work_xy
        near &= (pc_[..., 0] > x0) & (pc_[..., 0] < x1) & (pc_[..., 1] > y0) & (pc_[..., 1] < y1)
    dt = np.clip(dist[near if near.sum() > 2000 else table.astype(bool)], 0, 63.75)
    otsu, _ = cv2.threshold((dt * 4).astype(np.uint8)[:, None], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(min(min_dist, noise), float(otsu) / 4)
    mask = (table.astype(bool) & (dist > thr)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if debug is not None:
        debug.update(table=table.astype(bool), ring=ring, table_lab=ref.tolist(), thr=thr,
                     table_px=int(table.sum()), cloth_px=int(mask.sum()))
    return mask.astype(bool)


def _axis_rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K_ = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K_ + (1 - np.cos(ang)) * K_ @ K_


def level_camera(depth, K, R, t, surface, z_true, max_deg=3.0, iters=3):
    """Correct a small camera tilt error from a surface of known height (e.g. the floor, z=0).

    The head camera's calibrated pose is ~1 deg off on the real robot: the floor reconstructs
    2-5 cm low and cloth projected onto it lands a few cm toward the robot. Rotating the pose
    about the camera centre (around the horizontal axis across the view) until the depth points
    of `surface` (bool image mask) sit at z_true removes most of it. Returns (R_corrected, deg).
    """
    h, w = depth.shape
    v, u = np.nonzero(surface & np.isfinite(depth) & (depth > 0.05))
    if len(u) < 500:
        return R, 0.0
    if len(u) > 20000:
        sel = np.random.default_rng(0).choice(len(u), 20000, replace=False)
        u, v = u[sel], v[sel]
    z = depth[v, u]
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    t = np.asarray(t, float)
    Rc, total = np.asarray(R, float), 0.0
    for _ in range(iters):
        P = pc @ Rc.T + t
        hz = P[:, 2]
        keep = np.abs(hz - np.median(hz)) < 0.05
        c = np.median(P[keep], axis=0)
        vh = np.array([c[0] - t[0], c[1] - t[1], 0.0])
        if np.linalg.norm(vh) < 0.1:
            break
        axis = np.cross(vh, [0.0, 0.0, 1.0])
        # dz/dang of c rotated about the camera centre, by finite difference
        d = 1e-3
        cz = (t + _axis_rot(axis, d) @ (c - t))[2]
        slope = (cz - c[2]) / d
        if abs(slope) < 1e-6:
            break
        ang = (z_true - c[2]) / slope
        ang = float(np.clip(ang, -np.radians(max_deg) - total, np.radians(max_deg) - total))
        Rc = _axis_rot(axis, ang) @ Rc
        total += ang
        if abs(ang) < np.radians(0.02):
            break
    return Rc, float(np.degrees(total))


def draw_segmentation(rgb, mask, debug):
    """Colour image with the table region (blue tint), colour-sample ring (yellow) and cloth (red)."""
    img = rgb.copy()
    tb, rg = debug.get("table"), debug.get("ring")
    if tb is not None:
        img[tb] = (0.7 * img[tb] + 0.3 * np.array([60, 120, 255])).astype(np.uint8)
    if rg is not None:
        img[rg] = (255, 220, 0)
    img[mask] = (0.4 * img[mask] + 0.6 * np.array([255, 30, 30])).astype(np.uint8)
    return img


def _project(K, z=TABLE_Z):
    """Table-plane grid -> pixel coordinates in camera K (pinhole, MuJoCo/OpenGL axes)."""
    xs = np.arange(GRID_X[0], GRID_X[1], GRID_RES)
    ys = np.arange(GRID_Y[0], GRID_Y[1], GRID_RES)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X, Y, np.full_like(X, z + 0.002)], -1).reshape(-1, 3)
    pc = (P - K["pos"]) @ K["R"]  # camera frame: x right, y up, looking along -z
    depth = -pc[:, 2]
    f = (K["h"] / 2) / np.tan(np.radians(K["fovy"]) / 2)
    u = K["w"] / 2 + f * pc[:, 0] / np.maximum(depth, 1e-6)
    v = K["h"] / 2 - f * pc[:, 1] / np.maximum(depth, 1e-6)
    ok = (depth > 0.05) & (u >= 0) & (u < K["w"] - 1) & (v >= 0) & (v < K["h"] - 1)
    return u, v, ok, X.shape


def birdseye(mask, K, z=TABLE_Z):
    """Sample an image mask onto a table-plane grid. Returns (grid mask, seen-by-camera mask)."""
    u, v, ok, shape = _project(K, z)
    out = np.zeros(len(u), bool)
    out[ok] = mask[v[ok].astype(int), u[ok].astype(int)]
    return out.reshape(shape), ok.reshape(shape)


def birdseye_rgb(img, K, z=TABLE_Z):
    """Sample image colours onto the table-plane grid. Returns (H x W x 3 uint8, seen mask)."""
    u, v, ok, shape = _project(K, z)
    out = np.zeros((len(u), 3), np.uint8)
    out[ok] = img[v[ok].astype(int), u[ok].astype(int)]
    return out.reshape(shape + (3,)), ok.reshape(shape)


def table_region(inset=0.02):
    xs = np.arange(GRID_X[0], GRID_X[1], GRID_RES)
    ys = np.arange(GRID_Y[0], GRID_Y[1], GRID_RES)
    X, Y = np.meshgrid(xs, ys)
    return ((np.abs(X) < TABLE_HALF_X - inset) & (Y < TABLE_NEAR_Y - inset)
            & (Y > TABLE_NEAR_Y - TABLE_DEPTH + inset))


def segment_table(rgb_bev, seen, min_dist=14.0, light_w=1.0):
    """Shirt = table-plane cells whose colour is far from the table's colour (CIELAB).

    The table colour is the median over all visible table cells (the shirt covers well under
    half of them). Lightness counts fully: a grey shirt on a white table differs only in
    lightness. A shirt the same colour as the table (white on white) cannot be separated ->
    use a contrasting mat.
    """
    region = seen & table_region()
    lab = _lab(rgb_bev)
    ref = np.median(lab[region], axis=0)
    dist = np.sqrt((light_w * (lab[..., 0] - ref[0])) ** 2 + (lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
    mad = np.median(np.abs(dist[region] - np.median(dist[region])))
    thr = max(min_dist, np.median(dist[region]) + 8 * mad)
    mask = (region & (dist > thr)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask.astype(bool)


def _lab(rgb_bev):
    lab = cv2.cvtColor(rgb_bev[None].reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(rgb_bev.shape).astype(float)
    lab[..., 0] *= 100 / 255  # OpenCV 8-bit L is 0..255
    return lab


def segment_reference(rgb_bev, seen, ref, min_dist=14.0):
    """Shirt = table-plane cells whose colour changed since the empty-table reference look.
    ref: (rgb_bev, seen) from the same camera pose with nothing on the table. Each cell is
    compared with the closest colour in a 3x3 reference neighbourhood, which tolerates a
    one-cell (3 mm) registration error between the two looks."""
    ref_rgb, ref_seen = ref
    region = seen & ref_seen & table_region()
    lab, rl = _lab(rgb_bev), _lab(ref_rgb)
    best = np.full(lab.shape[:2], np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sh = np.roll(np.roll(rl, dy, 0), dx, 1)
            best = np.minimum(best, np.linalg.norm(lab - sh, axis=-1))
    d = best[region]
    mad = np.median(np.abs(d - np.median(d)))
    thr = max(min_dist, np.median(d) + 8 * mad)
    mask = (region & (best > thr)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask.astype(bool)


def grid_to_xy(px):
    """(col,row) bird's-eye pixel -> world xy."""
    px = np.asarray(px, float)
    return np.c_[GRID_X[0] + px[..., 0] * GRID_RES, GRID_Y[0] + px[..., 1] * GRID_RES]


_TEMPLATE = {}


def _template_mask(area, size):
    """Canonical t-shirt silhouette (hem toward +y, sleeves along x), scaled to `area` m^2 and
    centred on its centroid in a size x size grid at GRID_RES."""
    key = (round(area, 4), size)
    if key not in _TEMPLATE:
        from .cloth import tshirt
        sh = tshirt("template", center=(0.0, 0.0))
        xy = sh.verts[:, :2]
        a = xy[sh.tris]
        tri_area = 0.5 * np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1])
                                - (a[:, 2, 0] - a[:, 0, 0]) * (a[:, 1, 1] - a[:, 0, 1]))
        cen = (a.mean(1) * tri_area[:, None]).sum(0) / tri_area.sum()
        k = np.sqrt(area / tri_area.sum())
        img = np.zeros((size, size), np.uint8)
        px = ((xy - cen) * k / GRID_RES + size / 2).astype(np.int32)
        cv2.fillPoly(img, list(px[sh.tris]), 1)
        _TEMPLATE[key] = img.astype(bool)
    return _TEMPLATE[key]


def _rot(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def _best_orientation(pts_w, ctr, area, theta0, size=300, expect=None, tol=np.radians(40)):
    """Of the four principal-axis orientations, the one whose canonical silhouette best
    overlaps the t-shirt template. Returns (theta, IoU).

    expect (rad): known lay-out orientation (e.g. 0 = hem toward the robot). Only candidates
    within `tol` of it are tried, plus 5-degree steps around it: on a noisy, low-contrast mask
    the principal axis and the free four-way choice flip the shirt around."""
    T = _template_mask(area, size)
    best = (theta0, -1.0)
    cands = [theta0 + k * np.pi / 2 for k in range(4)]
    if expect is not None:
        wrap = lambda a: abs((a + np.pi) % (2 * np.pi) - np.pi)
        cands = [c for c in cands if wrap(c - expect) < tol] + [expect + np.radians(d) for d in range(-25, 26, 5)]
    for th in cands:
        q = ((pts_w - ctr) @ _rot(-th).T / GRID_RES + size / 2).astype(np.int32)
        img = np.zeros((size, size), np.uint8)
        cv2.fillPoly(img, [q], 1)
        m = img.astype(bool)
        iou = (m & T).sum() / max(1, (m | T).sum())
        if iou > best[1]:
            best = (th, float(iou))
    return best


def landmarks_from_mask(bev, expect_angle_deg=None):
    """bev: bool grid (rows = y, cols = x). Returns (dict landmark name -> world xy, contour).

    The silhouette is rotated into a canonical frame (sleeves along x, hem toward +y): the
    principal axis from image moments gives four candidate orientations and the one that
    best matches a t-shirt template wins. Landmarks are found there, then rotated back.
    """
    m8 = bev.astype(np.uint8) * 255
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise RuntimeError("no shirt found")
    # The shirt is the blob that looks most like a shirt (not merely the largest: shadows or
    # robot parts can survive segmentation), judged by its best template overlap.
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    cnts = [c for c in cnts[:4] if cv2.contourArea(c) * GRID_RES ** 2 > 0.01]  # > 100 cm^2
    if not cnts:
        raise RuntimeError("no shirt found")
    best = None
    for c in cnts:
        mo = cv2.moments(c)
        theta0 = 0.5 * np.arctan2(2 * mo["mu11"], mo["mu20"] - mo["mu02"])  # principal axis (grid frame)
        ctr = grid_to_xy(np.array([[mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]]))[0]
        pts_w = grid_to_xy(c[:, 0, :])
        theta, fit = _best_orientation(pts_w, ctr, mo["m00"] * GRID_RES ** 2, theta0,
                                       expect=None if expect_angle_deg is None else np.radians(expect_angle_deg))
        if best is None or fit > best[0]:
            best = (fit, c, ctr, pts_w, theta)
    fit, c, ctr, pts_w, theta = best
    theta = (theta + np.pi) % (2 * np.pi) - np.pi
    Rm = _rot(-theta)
    pts = (pts_w - ctr) @ Rm.T + ctr  # canonical frame
    # Re-rasterise the canonical contour for the convexity-defect step.
    cc = np.round((pts - np.array([GRID_X[0], GRID_Y[0]])) / GRID_RES).astype(np.int32)[:, None, :]
    det = _landmarks_canonical(cc, pts)
    back = {k: (v - ctr) @ Rm + ctr for k, v in det.items()}
    back["_angle_deg"] = float(np.degrees(theta))
    back["_template_iou"] = fit
    return back, c


def _shoulder_corner(pts, x_sleeve, x_collar, x_armpit=None, bin_w=0.01, min_bins=8):
    """Shoulder (canonical frame, collar toward -y): the corner on the collar-side edge where the
    sleeve's steep top edge meets the shallow shoulder line, found as the break of the best
    two-line fit to that edge between the sleeve's top corner and its highest point on the way
    to the collar. It does not need a collar notch: a flat-laid tee often shows none (run 142633:
    a smooth dome, and the old "highest, a bit outward" rule bunched both shoulders by the
    collar, 16 cm apart for a 55 cm hem). The corner is kept on the body: no farther out than the
    armpit (x_armpit), else a sleeve laid straight out (no clear corner) puts it on the sleeve.
    None if the edge is too short to fit."""
    sgn = 1.0 if x_collar > x_sleeve else -1.0
    u = sgn * (pts[:, 0] - x_sleeve)  # distance from the sleeve corner toward the collar
    span = sgn * (x_collar - x_sleeve) - 0.02
    if span < min_bins * bin_w:
        return None
    edges = np.arange(0.0, span, bin_w)
    prof = []
    for e in edges:
        sel = (u >= e) & (u < e + bin_w)
        if sel.any():
            prof.append((e + 0.5 * bin_w, float(pts[sel, 1].min())))
    if len(prof) < min_bins:
        return None
    xs, ys = np.array(prof).T
    xs, ys = xs[: int(np.argmin(ys)) + 1], ys[: int(np.argmin(ys)) + 1]  # up to the highest point
    if len(xs) < min_bins:
        return None

    def sse(a, b):
        if len(a) < 2:
            return 0.0
        r = b - np.polyval(np.polyfit(a, b, 1), a)
        return float(r @ r)
    lo = 0.0 if x_armpit is None else sgn * (x_armpit - x_sleeve)
    ks = [i for i in range(2, len(xs) - 2) if xs[i] >= lo]
    if not ks:
        return None
    k = min(ks, key=lambda i: sse(xs[: i + 1], ys[: i + 1]) + sse(xs[i:], ys[i:]))
    sel = np.abs(u - xs[k]) <= 0.5 * bin_w
    return pts[sel][np.argmin(pts[sel, 1])]


def _landmarks_canonical(c, pts):
    x, y = pts[:, 0], pts[:, 1]
    cx = 0.5 * (x.min() + x.max())

    # Convexity defects: deepest ones are the armpits (left/right) and the collar (far side).
    hull = cv2.convexHull(c, returnPoints=False)
    defects = cv2.convexityDefects(c, hull)
    # OpenCV 4 returns defects as (N, 1, 4), OpenCV 5 as (N, 4); reshape handles both.
    cand = [] if defects is None else sorted(defects.reshape(-1, 4), key=lambda r: -r[3])[:6]
    dpts = [(pts[f], r[3] / 256.0 * GRID_RES) for r in cand for f in [r[2]]]
    # Collar: central defect on the far side (most negative y = farthest from the robot).
    collar = min((p for p, depth in dpts if abs(p[0] - cx) < 0.08), key=lambda p: p[1], default=None)
    side = [(p, depth) for p, depth in dpts if abs(p[0] - cx) >= 0.08]
    armpit_l = max(((p, dep) for p, dep in side if p[0] < cx), key=lambda t: t[1], default=(None, 0))[0]
    armpit_r = max(((p, dep) for p, dep in side if p[0] > cx), key=lambda t: t[1], default=(None, 0))[0]

    # Sleeve ends: mean of contour points within 3 cm of the left/right extremes.
    sl = pts[x < x.min() + 0.03].mean(0)
    sr = pts[x > x.max() - 0.03].mean(0)
    # Hem corners: near edge (max y), extreme in x.
    hem_l = pts[np.argmax(y + 0.3 * (cx - x))]
    hem_r = pts[np.argmax(y + 0.3 * (x - cx))]
    # Shoulders: far-side points between the sleeve and the collar, preferring the outer side.
    col_x = collar[0] if collar is not None else cx
    lm = (x > sl[0] + 0.06) & (x < col_x - 0.06)
    rm = (x < sr[0] - 0.06) & (x > col_x + 0.06)
    out = {"hem_left": hem_l, "hem_right": hem_r, "sleeve_left_end": sl, "sleeve_right_end": sr}
    # Sleeve top corners (end edge, shoulder side): the contour point within 8 cm of each sleeve
    # end that is farthest out and up (toward the collar, -y) at 45 degrees.
    near_l, near_r = x < sl[0] + 0.08, x > sr[0] - 0.08
    out["sleeve_left_top"] = pts[near_l][np.argmax(-x[near_l] - y[near_l])]
    out["sleeve_right_top"] = pts[near_r][np.argmax(x[near_r] - y[near_r])]
    # No contour between a sleeve and the collar (a bad mask or collar): leave that shoulder out,
    # the caller rejects the set as incomplete.
    if lm.any():
        sh = _shoulder_corner(pts, out["sleeve_left_top"][0], col_x, None if armpit_l is None else armpit_l[0])
        out["shoulder_left"] = sh if sh is not None else pts[lm][np.argmax(-pts[lm, 1] - 0.25 * (pts[lm, 0] - col_x))]
    if rm.any():
        sh = _shoulder_corner(pts, out["sleeve_right_top"][0], col_x, None if armpit_r is None else armpit_r[0])
        out["shoulder_right"] = sh if sh is not None else pts[rm][np.argmax(-pts[rm, 1] + 0.25 * (pts[rm, 0] - col_x))]
    if armpit_l is not None:
        out["armpit_left"] = armpit_l
    if armpit_r is not None:
        out["armpit_right"] = armpit_r
    if collar is not None:
        out["collar_center"] = collar
    return out


def towel_corners_from_mask(bev):
    """Square/rectangular towel: the minimum-area rectangle around the largest blob.

    Returns ({near_left, near_right, far_left, far_right: world xy, _angle_deg, _area_m2}, contour).
    "near" = robot side (larger y), "left" = smaller x.
    """
    m8 = bev.astype(np.uint8) * 255
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = [c for c in cnts if cv2.contourArea(c) * GRID_RES ** 2 > 0.01]  # > 100 cm^2
    if not cnts:
        raise RuntimeError("no towel found")
    c = max(cnts, key=cv2.contourArea)
    pts_w = grid_to_xy(c.reshape(-1, 2))
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts_w.astype(np.float32))
    box = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(float)
    near = box[np.argsort(-box[:, 1])[:2]]
    far = box[np.argsort(-box[:, 1])[2:]]
    near, far = near[np.argsort(near[:, 0])], far[np.argsort(far[:, 0])]
    det = {"near_left": near[0], "near_right": near[1], "far_left": far[0], "far_right": far[1],
           "_angle_deg": float(ang), "_area_m2": float(cv2.contourArea(c) * GRID_RES ** 2),
           "_fill": float(cv2.contourArea(c) * GRID_RES ** 2 / max(w * h, 1e-9))}
    return det, c


def as_plan_landmarks(det):
    """Map detected names onto the names the fold planner expects."""
    L = dict(det)
    L["sleeve_left_high"] = L["sleeve_left_low"] = det["sleeve_left_end"]
    L["sleeve_right_high"] = L["sleeve_right_low"] = det["sleeve_right_end"]
    return L


def draw(bev, det, contour=None, scale=2, pad=0.06):
    """Bird's-eye overlay, robot side at the top (same orientation as the top-down camera)."""
    flip = bev[::-1, :]  # row 0 = largest y = robot side
    ys, xs = np.nonzero(flip)
    p = int(pad / GRID_RES)
    r0, r1 = max(0, ys.min() - p), min(flip.shape[0], ys.max() + p)
    c0, c1 = max(0, xs.min() - p), min(flip.shape[1], xs.max() + p)
    crop = flip[r0:r1, c0:c1]
    img = np.full(crop.shape + (3,), 245, np.uint8)
    img[crop] = (235, 120, 110)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    def to_px(xy):
        col = (xy[0] - GRID_X[0]) / GRID_RES - c0
        row = (GRID_Y[1] - xy[1]) / GRID_RES - r0
        return int(col * scale), int(row * scale)

    if contour is not None:
        pts = grid_to_xy(contour[:, 0, :])
        cv2.polylines(img, [np.array([to_px(q) for q in pts], np.int32)], True, (60, 60, 60), 1)
    for k, q in det.items():
        if k.startswith("_"):
            continue
        u, v = to_px(q)
        cv2.circle(img, (u, v), 6, (20, 60, 200), -1)
        cv2.putText(img, k.replace("_", " "), (u + 8, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


HEAD_LOOKS = [(0.62, -2.3, -0.72), (-0.62, -0.85, -0.72)]  # (base_x, head_pan, head_tilt)


def head_look(m, d, bot, base_x, pan, tilt=-0.75):
    """Step the base aside, lower + stow the arm out of the view, aim the head, grab RGB."""
    bot.move_joints(1.0, lift=0.98, arm=0.0, wrist_pitch=-1.57, wrist_yaw=0.0)
    bot.move_joints(2.5, base_x=base_x)
    bot.move_joints(1.2, wrist_pitch=0.0, wrist_yaw=1.57 if base_x > 0 else -1.2, lift=0.80,
                    head_pan=pan, head_tilt=tilt)
    bot.settle(1.0)
    return render(m, d, "d435i_camera_rgb")


def segment_view(img, K, method="saturation", ref=None):
    if method == "saturation":
        return birdseye(segment(img), K)[0]
    if method == "table":
        return segment_table(*birdseye_rgb(img, K))
    if method == "reference":
        return segment_reference(*birdseye_rgb(img, K), ref)
    raise ValueError(method)


def capture_reference(m, d, bot, looks=HEAD_LOOKS):
    """Empty-table looks for method="reference": one (rgb_bev, seen) per look."""
    out = [birdseye_rgb(*head_look(m, d, bot, *look)) for look in looks]
    bot.move_joints(1.2, lift=0.98, wrist_pitch=-1.57, wrist_yaw=0.0, head_pan=-1.57, head_tilt=-0.9)
    return out


def look_bev(m, d, bot, looks=HEAD_LOOKS, method="saturation", refs=None):
    """Two looks from either end of the table, fused in the table plane -> bird's-eye mask."""
    bev = None
    for i, look in enumerate(looks):
        img, K = head_look(m, d, bot, *look)
        b = segment_view(img, K, method, refs[i] if refs else None)
        bev = b if bev is None else (bev | b)
    # Return the arm to a working pose over the table.
    bot.move_joints(1.2, lift=0.98, wrist_pitch=-1.57, wrist_yaw=0.0, head_pan=-1.57, head_tilt=-0.9)
    return bev


def detect_with_head(m, d, bot, looks=HEAD_LOOKS, method="saturation", refs=None):
    bev = look_bev(m, d, bot, looks, method, refs)
    det, contour = landmarks_from_mask(bev)
    return det, bev, contour
