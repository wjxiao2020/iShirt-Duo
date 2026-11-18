"""Measure the table from one head-camera depth image: top height and the edge facing the robot.

Lets the robot work at a table it has never seen (e.g. at a demo) instead of relying on a
hard-coded `table_z`. Pure numpy, no ROS: the fold node passes in a depth image, the camera
intrinsics K and the camera pose (R, t) in the planning frame (z up), the same inputs
`geometry.birdseye` takes.

Method:
1. Back-project the depth image to 3D points in the planning frame.
2. RANSAC for the plane with the most points among *near-horizontal* planes at table height
   (`z_range` excludes the floor and the robot's head). A least-squares refit on the inliers
   gives the height and tilt.
3. Near edge: in the robot's base frame the table lies on the arm side (-y). For each 2 cm
   slice along x, the table point closest to the robot is an edge sample; a robust line fit
   through them gives the edge's distance and its angle to the base's drive axis. A sample
   only counts if, 1.5 cm further toward the robot, the camera sees something well below the
   table (the floor). Where the table merely runs out of view (image border) or disappears
   behind the robot's own arm, that check fails and the sample is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TableEstimate:
    z: float  # table top height, planning frame (m)
    tilt_deg: float  # angle between the fitted plane's normal and vertical
    rms_mm: float  # plane-fit residual over the inliers
    n_inliers: int
    edge_y: float | None = None  # near edge, base frame: y where it crosses the base's x axis (m, <0 = arm side)
    edge_angle_deg: float | None = None  # near edge direction vs. the base's drive axis (+ = counter-clockwise)
    edge_span: float | None = None  # length of edge actually seen (m)
    edge_rms_mm: float | None = None

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def depth_to_points(depth, K, R, t, stride=2, max_range=3.0):
    """Depth image (H x W, metres along the optical axis; 0/nan = no reading) -> planning-frame
    points (N x 3) and their pixel coordinates (N x 2, u v). ROS optical frame convention:
    x right, y down, z forward; R, t map camera -> planning frame."""
    depth = np.asarray(depth, float)
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0.05) & (z < max_range)
    u, v, z = u[ok], v[ok], z[ok]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    pts = np.c_[x, y, z] @ np.asarray(R, float).T + np.asarray(t, float)
    return pts, np.c_[u, v]


def fit_table_plane(pts, z_range=(0.3, 1.2), max_tilt_deg=8.0, tol=0.008, iters=300, max_points=20000, seed=0):
    """RANSAC for the best-supported near-horizontal plane with height in z_range.
    Returns (inlier mask over pts, unit normal with +z, point on plane) or None."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero((pts[:, 2] > z_range[0]) & (pts[:, 2] < z_range[1]))
    if len(cand) < 50:
        return None
    if len(cand) > max_points:
        cand = rng.choice(cand, max_points, replace=False)
    P = pts[cand]
    cos_max = np.cos(np.radians(max_tilt_deg))
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if abs(n[2]) < cos_max:
            continue
        cnt = int((np.abs((P - a) @ n) < tol).sum())
        if cnt > best_n:
            best, best_n = (n, a), cnt
    if best is None:
        return None
    # Least-squares refit (twice: the first refit can shift which points count as inliers).
    n, p0 = best
    for _ in range(2):
        inl = np.abs((P - p0) @ n) < tol
        Q = P[inl]
        p0 = Q.mean(axis=0)
        n = np.linalg.svd(Q - p0, full_matrices=False)[2][-1]
        n = n if n[2] > 0 else -n
    mask = np.abs((pts - p0) @ n) < tol
    mask &= (pts[:, 2] > z_range[0]) & (pts[:, 2] < z_range[1])
    return mask, n, p0


def drop_off_beyond(pts, depth, K, R, t, direction, table_z, step=0.015, drop=0.05):
    """For each table point: does the camera see something well *below* the table `step` metres
    further along `direction` (planning frame, unit xy)? True at a real table edge (the floor
    shows past it); False where the table only stops being visible, i.e. at the image border
    or behind something nearer the camera (the robot's own arm)."""
    depth = np.asarray(depth, float)
    h, w = depth.shape[:2]
    probe = pts + step * np.r_[direction, 0.0]
    cam = (probe - np.asarray(t, float)) @ np.asarray(R, float)  # planning -> optical frame
    ok = cam[:, 2] > 0.05
    u = np.round(K[0, 0] * cam[:, 0] / np.where(ok, cam[:, 2], 1) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * cam[:, 1] / np.where(ok, cam[:, 2], 1) + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.zeros(len(pts), bool)
    i = np.flatnonzero(ok)
    z = depth[v[i], u[i]]
    seen = np.isfinite(z) & (z > 0.05)
    i, z = i[seen], z[seen]
    ray = np.c_[(u[i] - K[0, 2]) / K[0, 0], (v[i] - K[1, 2]) / K[1, 1], np.ones(len(i))] * z[:, None]
    hit = ray @ np.asarray(R, float).T + np.asarray(t, float)
    out[i] = hit[:, 2] < table_z - drop
    return out


def fit_near_edge(xy_base, is_edge, bin_w=0.02, min_bins=5, min_span=0.15, tol=0.01):
    """Edge of the table nearest the robot, from table points in the base frame (table at -y).
    `is_edge` marks points with a verified drop-off on the robot side (see drop_off_beyond).
    Returns (edge_y at x=0, angle_deg, span, rms) or None if too little edge is visible."""
    x, y = xy_base[:, 0], xy_base[:, 1]
    bins = np.floor(x / bin_w).astype(int)
    samples = []
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        if len(idx) < 3:
            continue
        i = idx[np.argmax(y[idx])]  # closest to the robot
        if is_edge[i]:
            samples.append((x[i], y[i]))
    if len(samples) < min_bins:
        return None
    S = np.array(samples)
    keep = np.ones(len(S), bool)
    for _ in range(3):  # line fit with outlier rejection (occlusions make spurious samples)
        if keep.sum() < min_bins:
            return None
        a, b = np.polyfit(S[keep, 0], S[keep, 1], 1)
        res = S[:, 1] - (a * S[:, 0] + b)
        new = np.abs(res) < max(tol, 2.5 * np.std(res[keep]))
        if (new == keep).all():
            break
        keep = new
    span = float(np.ptp(S[keep, 0]))
    if keep.sum() < min_bins or span < min_span:
        return None
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    return float(b), float(np.degrees(np.arctan(a))), span, rms


def estimate_table(depth, K, R, t, base_xy_yaw=(0.0, 0.0, 0.0), stride=2, **fit_kw) -> TableEstimate | None:
    """Table height (planning frame) and near edge (base frame) from one depth image."""
    pts, uv = depth_to_points(depth, K, R, t, stride=stride)
    fit = fit_table_plane(pts, **fit_kw)
    if fit is None:
        return None
    mask, n, p0 = fit
    Q = pts[mask]
    est = TableEstimate(
        z=float(Q[:, 2].mean()),
        tilt_deg=float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))),
        rms_mm=float(1000 * np.sqrt(np.mean(((Q - p0) @ n) ** 2))),
        n_inliers=int(mask.sum()),
    )
    bx, by, yaw = base_xy_yaw
    c, s = np.cos(yaw), np.sin(yaw)
    d = Q[:, :2] - np.array([bx, by])
    xy_base = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
    toward_robot = np.array([-s, c])  # the base's +y axis in the planning frame
    is_edge = drop_off_beyond(Q, depth, K, R, t, toward_robot, est.z)
    edge = fit_near_edge(xy_base, is_edge)
    if edge is not None:
        est.edge_y, est.edge_angle_deg, est.edge_span, est.edge_rms_mm = edge[0], edge[1], edge[2], 1000 * edge[3]
    return est


def check(est: TableEstimate | None, z_limits=(0.45, 1.0), max_tilt_deg=3.0, min_inliers=2000) -> list[str]:
    """Reasons not to trust the estimate (empty list = plausible)."""
    if est is None:
        return ["no horizontal surface found at table height"]
    problems = []
    if not z_limits[0] <= est.z <= z_limits[1]:
        problems.append(f"table height {est.z:.3f} m outside {z_limits}")
    if est.tilt_deg > max_tilt_deg:
        problems.append(f"table tilted {est.tilt_deg:.1f} deg (> {max_tilt_deg}); camera calibration or TF is off")
    if est.n_inliers < min_inliers:
        problems.append(f"only {est.n_inliers} table points (< {min_inliers}); is the table in view?")
    return problems
