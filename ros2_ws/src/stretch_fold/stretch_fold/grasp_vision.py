"""Gripper-camera grasp check: is cloth hanging from the fingertips? (numpy only; no ROS)

hidden_area (used by the fold node): compare the lifted frame with one taken just before the
grasp, at the same height with the gripper closed and empty. Cloth in the pinch hides the surface
under the gripper (reads nearer, or gives no reading: the D405 sees nothing closer than ~7 cm);
the fingers are on the same pixels in both frames. On 2026-12-02 (run 20261202-115356) every held
sleeve showed up as cloth bunched at the fingers and holes in the depth, not as a tent below them.

tent_area (older, no reference frame):

After the post-grasp lift, a held pinch pulls a tent of cloth up from the surface to the
fingertips. Seen by the gripper's depth camera (D405, looking along the fingers), that cloth is
surface lying *between* the floor/table and the fingertips, right around them. With nothing held,
everything near the fingertips is either the flat surface (and the flat cloth on it) or the
fingers themselves. So: back-project the depth image to the plan frame (z up), estimate the
surface height from the lowest points around the gripper, and measure the area of points that lie
in a band above the surface and below the fingertips, within `radius` of the grasp centre.

Heights are taken relative to the surface seen in the same image, so an error in the arm's model
(the URDF puts the camera and the grasp centre on the same rigid gripper) does not shift the band.
"""

from __future__ import annotations

import numpy as np


def tent_area(depth, K, R, t, grasp_xyz, radius=0.05, floor_radius=0.12, floor_clear=0.012,
              finger_clear=0.015, min_points=50):
    """Area (cm^2) of surface hanging between the surface and the fingertips near grasp_xyz.

    depth: (H, W) metres, NaN = no reading. K: 3x3 intrinsics. R, t: optical frame -> plan frame
    (x right, y down, z forward). grasp_xyz: grasp centre in the plan frame (z up).
    floor_clear: points this far above the surface still count as lying on it (cloth layers,
    depth noise). finger_clear: points this close below the grasp centre are the fingers.
    Returns None if the image has too few points around the gripper to tell.
    """
    g = np.asarray(grasp_xyz, float)
    ok = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(ok)
    if len(v) < min_points:
        return None
    z = depth[v, u]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pc = np.c_[(u - cx) * z / fx, (v - cy) * z / fy, z]
    P = pc @ np.asarray(R, float).T + np.asarray(t, float)
    r = np.hypot(P[:, 0] - g[0], P[:, 1] - g[1])
    around = r <= floor_radius
    if around.sum() < min_points:
        return None
    surface = float(np.percentile(P[around, 2], 10))  # lowest points around the gripper: the floor/table
    lo, hi = surface + floor_clear, g[2] - finger_clear
    band = (r <= radius) & (P[:, 2] > lo) & (P[:, 2] < hi)
    area = float(np.sum((z[band] / fx) * (z[band] / fy)))  # each pixel's footprint at its depth
    return {"area_cm2": area * 1e4, "surface_z": surface, "band": [lo, hi], "grasp_above_surface": float(g[2] - surface),
            "n_band": int(band.sum()), "n_around": int(around.sum()), "mask": (v[band], u[band])}


def _points(depth, K, R, t):
    """Pixel rows, cols, depth and plan-frame points (z up) of every valid pixel."""
    ok = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(ok)
    z = depth[v, u]
    pc = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]
    return v, u, z, pc @ np.asarray(R, float).T + np.asarray(t, float)


def hidden_area(ref, depth, K, R, t, grasp_xyz, radius=0.06, ring=0.12, finger_clear=0.015, nearer=0.02,
                min_points=200, exclude=None):
    """Area (cm^2) of the surface under the gripper that something now hides, compared with `ref`:
    the same camera, gripper empty, over the same spot, just before the grasp went down.

    The camera rides on the gripper, so the fingers sit on the same pixels in both frames and
    cancel out; with `ref` taken open (at hover), `exclude` (bool image) masks the pixels the
    closed fingers cover, which see the surface in `ref`. What a held pinch adds is cloth between the fingertips and the surface, close to
    the camera: those pixels read nearer than in `ref`, or (too close for the D405, or a ragged
    cloth edge) give no reading at all. Both count as hidden. With nothing held the surface under
    the gripper reads as it did in `ref`.

    ref, depth: (H, W) metres, NaN/0 = no reading. K, R, t: intrinsics and the camera pose (optical
    -> plan frame, z up) of `ref`. grasp_xyz: grasp centre in the plan frame when `ref` was taken.
    Looked at: pixels whose `ref` point lies on the surface (not the fingers: more than
    finger_clear below the grasp centre) within `radius` (horizontal) of the grasp centre.
    nearer: how much nearer than `ref` a pixel must read to count (layers of flat cloth, depth
    noise). Depth is first rescaled by the median ratio over the surface `radius`..`ring` out,
    so a lift that stopped a few mm off still compares like with like.
    Returns None if `ref` has too few surface points near the grasp to tell.
    """
    g = np.asarray(grasp_xyz, float)
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    v, u, z0, P = _points(ref, K, R, t)
    surf = P[:, 2] < g[2] - finger_clear
    if exclude is not None:
        surf &= ~np.asarray(exclude, bool)[v, u]
    r = np.hypot(P[:, 0] - g[0], P[:, 1] - g[1])
    look, outer = surf & (r <= radius), surf & (r > radius) & (r <= ring)
    if look.sum() < min_points:
        return None
    d_out = depth[v[outer], u[outer]]
    ratio = d_out / z0[outer]
    ratio = ratio[np.isfinite(ratio)]
    scale = float(np.median(ratio)) if len(ratio) >= min_points else 1.0
    d = depth[v[look], u[look]]
    with np.errstate(invalid="ignore"):
        hidden = ~np.isfinite(d) | (d < scale * z0[look] - nearer)
    zr = z0[look]
    px = (zr / K[0, 0]) * (zr / K[1, 1])  # each pixel's footprint at its ref depth
    area, total = float(px[hidden].sum()), float(px.sum())
    return {"area_cm2": area * 1e4, "frac": area / total, "looked_cm2": total * 1e4, "scale": scale,
            "n_hidden": int(hidden.sum()), "n_no_reading": int((~np.isfinite(d)).sum()), "n_looked": int(look.sum()),
            "mask": (v[look][hidden], u[look][hidden])}


def debug_image(depth, result, near=0.05, far=0.45):
    """BGR image for the run directory: depth as grey (near = bright), hanging-cloth pixels red."""
    d = np.nan_to_num(depth, nan=far)
    grey = (255 * (1 - (np.clip(d, near, far) - near) / (far - near))).astype(np.uint8)
    img = np.repeat(grey[:, :, None], 3, axis=2)
    if result is not None:
        v, u = result["mask"]
        img[v, u] = (0, 0, 255)
    return img
