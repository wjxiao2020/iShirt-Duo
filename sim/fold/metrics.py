"""Fold quality metrics computed from simulated vertex positions.

- footprint IoU: overlap of the top-down silhouette with a goal silhouette (what papers
  such as Hoque et al. 2022 / Cloth Funnels report; also what the real robot can measure
  from a camera image).
- vertex error: mean distance of every vertex to where an ideal fold would put it
  (sim-only; needs ground-truth cloth state).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

RES = 0.002  # m per pixel
ORIGIN = np.array([-0.8, -1.0])
SHAPE = (800, 800)  # covers x in [-0.8, 0.8], y in [-1.0, 0.6]


def footprint(xy: np.ndarray, tris: np.ndarray) -> np.ndarray:
    img = Image.new("1", SHAPE, 0)
    dr = ImageDraw.Draw(img)
    px = (xy - ORIGIN) / RES
    for t in tris:
        dr.polygon([tuple(px[i]) for i in t], fill=1)
    return np.array(img, bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def area(mask: np.ndarray) -> float:
    return float(mask.sum() * RES * RES)


def reflect(xy: np.ndarray, p0, p1, side_point) -> np.ndarray:
    """Reflect the points on `side_point`'s side of line p0->p1 across that line."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-u[1], u[0]])
    s = np.sign((np.asarray(side_point) - p0) @ n)
    dist = (xy - p0) @ n
    out = xy.copy()
    moving = np.sign(dist) == s
    out[moving] -= 2 * dist[moving, None] * n
    return out


def mean_vertex_error(xy: np.ndarray, ideal_xy: np.ndarray) -> float:
    return float(np.linalg.norm(xy - ideal_xy, axis=1).mean())
