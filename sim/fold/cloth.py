"""Procedural cloth meshes: a square towel and a single-layer t-shirt silhouette.

The shirt is the flat outline a camera would see, triangulated into a few hundred
vertices. Landmark vertices (sleeve tips, shoulders, armpits, hem corners, collar)
are recorded so planning code can use the same names the perception pipeline will
output on the real robot.
"""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path
from scipy.spatial import Delaunay

from .scene import TABLE_Z, Cloth


def square(name="towel", size=0.30, n=13, center=(0.0, -0.40), z=TABLE_Z + 0.006, **kw) -> Cloth:
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs, xs)
    verts = np.c_[X.ravel() + center[0], Y.ravel() + center[1], np.full(X.size, z)]
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            tris += [(a, b, d), (a, d, c)]
    # Row 0 is at the smallest y, i.e. farthest from the robot (the arm reaches toward -y).
    corners = {"far_left": 0, "far_right": n - 1, "near_left": n * (n - 1), "near_right": n * n - 1}
    return Cloth(name=name, verts=verts, tris=np.array(tris), landmarks=corners, **kw)


def tshirt_outline(scale=1.0) -> dict[str, np.ndarray]:
    """Flat t-shirt landmarks in shirt frame: x across the chest, y from hem (0) up to shoulders.

    Proportions are roughly a child's / small adult shirt so the whole thing fits inside
    Stretch's ~0.5 m reach band when laid with the hem toward the robot.
    """
    W, L = 0.36, 0.44  # body width, hem-to-shoulder length
    p = {
        "hem_left": (-W / 2, 0.0),
        "hem_right": (W / 2, 0.0),
        "armpit_right": (W / 2, L - 0.15),
        "sleeve_right_low": (W / 2 + 0.11, L - 0.17),
        "sleeve_right_high": (W / 2 + 0.15, L - 0.07),
        "shoulder_right": (W / 2 - 0.02, L),
        "collar_right": (0.065, L + 0.005),
        "collar_center": (0.0, L - 0.045),
        "collar_left": (-0.065, L + 0.005),
        "shoulder_left": (-W / 2 + 0.02, L),
        "sleeve_left_high": (-W / 2 - 0.15, L - 0.07),
        "sleeve_left_low": (-W / 2 - 0.11, L - 0.17),
        "armpit_left": (-W / 2, L - 0.15),
    }
    return {k: np.array(v) * scale for k, v in p.items()}


def tshirt(name="shirt", h=0.028, center=(0.0, -0.40), z=TABLE_Z + 0.006, yaw=0.0, scale=1.0, **kw) -> Cloth:
    """Triangulate the outline. Shirt frame origin = middle of the hem/shoulder span.

    Laid so the hem faces the robot (+y side of the table) and sleeves run along x,
    the direction the base can drive.
    """
    lm = tshirt_outline(scale)
    order = list(lm.keys())
    poly = np.array([lm[k] for k in order])
    # Densify the boundary so edges are ~h long, remembering where each landmark lands.
    boundary, lm_idx = [], {}
    for i, k in enumerate(order):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        lm_idx[k] = len(boundary)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / h)))
        boundary += [a + (b - a) * t for t in np.arange(n) / n]
    boundary = np.array(boundary)
    # Interior points on a jittered-free triangular lattice, kept away from the boundary.
    path = Path(poly)
    xs = np.arange(poly[:, 0].min(), poly[:, 0].max() + h, h)
    ys = np.arange(poly[:, 1].min(), poly[:, 1].max() + h, h * np.sqrt(3) / 2)
    interior = []
    for r, y in enumerate(ys):
        for x in xs + (h / 2 if r % 2 else 0):
            q = np.array([x, y])
            if path.contains_point(q) and np.min(np.linalg.norm(boundary - q, axis=1)) > 0.6 * h:
                interior.append(q)
    pts = np.vstack([boundary, np.array(interior)])
    tri = Delaunay(pts).simplices
    cent = pts[tri].mean(axis=1)
    tri = tri[path.contains_points(cent)]
    # Drop slivers from the concave collar / armpits.
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    u, v = b - a, c - a
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    tri = tri[area > 0.05 * h * h]
    used = np.unique(tri)
    remap = -np.ones(len(pts), int)
    remap[used] = np.arange(len(used))
    pts, tri = pts[used], remap[tri]
    lm_idx = {k: int(remap[v]) for k, v in lm_idx.items()}
    # Shirt frame -> world: centre the shirt, rotate, hem toward +y (robot side).
    pts = pts - np.array([0.0, (poly[:, 1].min() + poly[:, 1].max()) / 2])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    flip = np.array([[1, 0], [0, -1]])  # shirt +y (toward collar) -> world -y (away from robot)
    xy = pts @ (R @ flip).T + np.array(center)
    verts = np.c_[xy, np.full(len(xy), z)]
    # Fix triangle winding after the reflection so normals face up.
    tri = tri[:, [0, 2, 1]]
    kw.setdefault("rgba", "0.85 0.25 0.2 1")
    kw.setdefault("mass", 0.12)
    return Cloth(name=name, verts=verts, tris=tri, landmarks=lm_idx, **kw)
