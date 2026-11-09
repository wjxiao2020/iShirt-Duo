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
GRID_Y = (-0.9, 0.0)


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


def _best_orientation(pts_w, ctr, area, theta0, size=300):
    """Of the four principal-axis orientations, the one whose canonical silhouette best
    overlaps the t-shirt template. Returns (theta, IoU)."""
    T = _template_mask(area, size)
    best = (theta0, -1.0)
    for k in range(4):
        th = theta0 + k * np.pi / 2
        q = ((pts_w - ctr) @ _rot(-th).T / GRID_RES + size / 2).astype(np.int32)
        img = np.zeros((size, size), np.uint8)
        cv2.fillPoly(img, [q], 1)
        m = img.astype(bool)
        iou = (m & T).sum() / max(1, (m | T).sum())
        if iou > best[1]:
            best = (th, float(iou))
    return best


def landmarks_from_mask(bev):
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
        theta, fit = _best_orientation(pts_w, ctr, mo["m00"] * GRID_RES ** 2, theta0)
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


def _landmarks_canonical(c, pts):
    x, y = pts[:, 0], pts[:, 1]
    cx = 0.5 * (x.min() + x.max())

    # Convexity defects: deepest ones are the armpits (left/right) and the collar (far side).
    hull = cv2.convexHull(c, returnPoints=False)
    defects = cv2.convexityDefects(c, hull)
    cand = [] if defects is None else sorted(defects[:, 0, :], key=lambda r: -r[3])[:6]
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
    sh_l = pts[lm][np.argmax(-pts[lm, 1] - 0.25 * (pts[lm, 0] - col_x))]
    sh_r = pts[rm][np.argmax(-pts[rm, 1] + 0.25 * (pts[rm, 0] - col_x))]
    out = {"hem_left": hem_l, "hem_right": hem_r, "shoulder_left": sh_l, "shoulder_right": sh_r,
           "sleeve_left_end": sl, "sleeve_right_end": sr}
    if armpit_l is not None:
        out["armpit_left"] = armpit_l
    if armpit_r is not None:
        out["armpit_right"] = armpit_r
    if collar is not None:
        out["collar_center"] = collar
    return out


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
