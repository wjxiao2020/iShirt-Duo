"""Gripper-camera grasp check: is cloth hanging from the fingertips? (numpy only; no ROS)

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


def debug_image(depth, result, near=0.05, far=0.45):
    """BGR image for the run directory: depth as grey (near = bright), hanging-cloth pixels red."""
    d = np.nan_to_num(depth, nan=far)
    grey = (255 * (1 - (np.clip(d, near, far) - near) / (far - near))).astype(np.uint8)
    img = np.repeat(grey[:, :, None], 3, axis=2)
    if result is not None:
        v, u = result["mask"]
        img[v, u] = (0, 0, 255)
    return img
