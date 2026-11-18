"""Live "Fold view": the head-camera image with what the fold node knows drawn on top.

Pure numpy + cv2 (no ROS) so it can be rendered offline from a saved capture. The fold node
publishes render() output on /stretch_fold/view; `ros2 run stretch_fold viewer` shows it.

Everything the node knows lives in the plan frame (table-plane xy at the measured table_z),
so it is projected into each live frame with that frame's camera pose: landmarks stay on the
cloth as the head and base move, and are drawn only when in view.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

# BGR
RED, GREEN, ORANGE, YELLOW, CYAN, WHITE, GREY = (40, 40, 230), (60, 200, 60), (0, 140, 255), (0, 220, 255), \
    (230, 200, 0), (255, 255, 255), (150, 150, 150)
TOWEL_ORDER = ("near_left", "near_right", "far_right", "far_left")


def project(pts_plan, K, R, t):
    """Plan-frame points (N x 3) -> pixel (N x 2) and in-front mask. R, t: optical -> plan frame."""
    P = np.atleast_2d(np.asarray(pts_plan, float))
    pc = (P - np.asarray(t, float)) @ np.asarray(R, float)  # == R.T @ (P - t)
    z = pc[:, 2]
    ok = z > 0.05
    zs = np.where(ok, z, 1.0)
    uv = np.c_[K[0, 0] * pc[:, 0] / zs + K[0, 2], K[1, 1] * pc[:, 1] / zs + K[1, 2]]
    return uv, ok


class ViewState:
    """What to draw; the fold node updates it from its events (thread-safe enough: whole-value writes)."""

    def __init__(self):
        self.table_z = None
        self.table_info = ""
        self.landmarks: dict = {}
        self.step = ""
        self.grasp = None
        self.place = None
        self.fold_line = None  # (a_xy, b_xy)
        self.status = "starting"
        self.error = ""
        self.last_check = ""
        self.seg_thumb = None  # BGR thumbnail of the last segmentation
        self.t0 = time.time()


def _pt(img, uv, color, r=7, label=None, labels=None):
    """Dot at uv; the label is queued in `labels` (drawn upright after the image is rotated)."""
    h, w = img.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return False
    cv2.circle(img, (u, v), r + 2, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, (u, v), r, color, -1, cv2.LINE_AA)
    if label and labels is not None:
        labels.append((label, u, v, r, color))
    return True


def _text(img, s, org, color=WHITE, scale=0.6, thick=1):
    # Drop shadow at the same thickness: in OpenCV 5 a thicker stroke also widens the glyph
    # advance, so a thick black outline would not line up with the text drawn over it.
    x, y = org
    for dx, dy in ((1, 1), (2, 2), (-1, 1), (1, -1)):
        cv2.putText(img, s, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick + 1, cv2.LINE_AA)


def render(rgb, K, R, t, st: ViewState, rotate=True, width=720):
    """RGB camera image -> annotated BGR image (upright on Stretch, whose D435i is mounted sideways)."""
    img = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    H0 = img.shape[0]
    labels = []
    z = st.table_z
    if z is not None:
        P = lambda xy: np.r_[np.asarray(xy, float)[:2], z]
        L = st.landmarks or {}
        # Towel outline / landmarks
        if all(k in L for k in TOWEL_ORDER):
            uv, ok = project([P(L[k]) for k in TOWEL_ORDER], K, R, t)
            if ok.all():
                cv2.polylines(img, [np.round(uv).astype(np.int32)], True, RED, 3, cv2.LINE_AA)
        for k, xy in L.items():
            uv, ok = project([P(xy)], K, R, t)
            if ok[0]:
                _pt(img, uv[0], RED, 6, k.replace("_", " "), labels)
        # Current fold line (long segment through a-b, clipped by the image)
        if st.fold_line is not None:
            a, b = (np.asarray(v, float)[:2] for v in st.fold_line)
            d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            seg = [P(a - 0.6 * d), P(b + 0.6 * d)]
            uv, ok = project(seg, K, R, t)
            if ok.all():
                cv2.line(img, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), YELLOW, 2, cv2.LINE_AA)
        # Grasp -> place
        g = p = None
        if st.grasp is not None:
            uv, ok = project([P(st.grasp)], K, R, t)
            g = uv[0] if ok[0] else None
        if st.place is not None:
            uv, ok = project([P(st.place)], K, R, t)
            p = uv[0] if ok[0] else None
        if g is not None and p is not None:
            cv2.arrowedLine(img, tuple(np.round(g).astype(int)), tuple(np.round(p).astype(int)), ORANGE, 3,
                            cv2.LINE_AA, tipLength=0.04)
        if g is not None:
            _pt(img, g, GREEN, 10, "grasp", labels)
        if p is not None:
            _pt(img, p, ORANGE, 10, "place", labels)
    if rotate:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    s = width / img.shape[1]
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for text, u, v, r, color in labels:  # upright labels at the rotated, scaled positions
        x, y = ((H0 - 1 - v), u) if rotate else (u, v)
        _text(img, text, (int(x * s) + 8, int(y * s) - 8), color, 0.5)
    # Segmentation thumbnail (top right)
    if st.seg_thumb is not None:
        th = st.seg_thumb
        tw = int(img.shape[1] * 0.32)
        th = cv2.resize(th, (tw, int(th.shape[0] * tw / th.shape[1])), interpolation=cv2.INTER_AREA)
        if th.shape[0] < img.shape[0] - 10:
            img[8:8 + th.shape[0], -8 - tw:-8] = th
            cv2.rectangle(img, (img.shape[1] - 8 - tw, 8), (img.shape[1] - 8, 8 + th.shape[0]), WHITE, 1)
            _text(img, "last segmentation", (img.shape[1] - 6 - tw, 24 + th.shape[0]), WHITE, 0.45)
    # Status bar (bottom)
    lines = [(f"[{time.time() - st.t0:5.0f}s] {st.status}", WHITE)]
    if st.step:
        lines.append((st.step, GREEN))
    if st.table_info:
        lines.append((st.table_info, CYAN))
    if st.last_check:
        lines.append((st.last_check, YELLOW))
    if st.error:
        lines.append((st.error[:90], RED))
    bar_h = 26 * len(lines) + 10
    overlay = img.copy()
    cv2.rectangle(overlay, (0, img.shape[0] - bar_h), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    for i, (s_, c) in enumerate(lines):
        _text(img, s_, (10, img.shape[0] - bar_h + 26 * (i + 1)), c, 0.6)
    return img
