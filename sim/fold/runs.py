"""Recorded runs (real robot or ROS sim) as simulator inputs.

A run directory is what the ROS fold node writes (stretch_fold.runlog): run.json, events.jsonl,
plan.json, captures/. This module only needs plan.json's detected landmarks, so it works
without ROS installed.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

# Landmarks the detector reports that are also exact template vertices. Sleeve ends are left
# out: the detector reports one point per sleeve, the template has two (high/low).
FIT_LANDMARKS = ("hem_left", "hem_right", "shoulder_left", "shoulder_right",
                 "armpit_left", "armpit_right", "collar_center")


def load_run_landmarks(run_dir) -> dict[str, np.ndarray]:
    """Landmarks the fold node detected at the start of a run (plan frame at the start, metres).
    From the first accepted "perceive" event: plan.json holds the landmarks at the end of the
    run, which after a Reposition (fold_style:=triangle) are in the side-stance frame."""
    run = pathlib.Path(run_dir)
    ev = run / "events.jsonl"
    if ev.exists():
        for line in ev.read_text().splitlines():
            if '"perceive"' in line:
                e = json.loads(line)
                if e.get("kind") == "perceive" and e.get("landmarks"):
                    return {k: np.asarray(v, float) for k, v in e["landmarks"].items()}
    plan = json.loads((run / "plan.json").read_text())
    return {k: np.asarray(v, float) for k, v in plan["landmarks"].items()}


def _template_landmarks() -> dict[str, np.ndarray]:
    from .cloth import tshirt

    t = tshirt("template", center=(0.0, 0.0), yaw=0.0, scale=1.0)
    return {k: t.verts[i, :2].copy() for k, i in t.landmarks.items()}


def shirt_pose_from_landmarks(L: dict) -> dict:
    """Fit the sim shirt's placement (centre, yaw, scale) to detected landmarks.

    tshirt(center=C, yaw=th, scale=s) places every template point q (shirt at the origin, yaw 0,
    scale 1) at s * R(th) @ q + C, so this is a 2-D similarity fit (Umeyama 1991) over the
    landmarks both have. Returns {"center", "yaw", "scale", "rms_cm", "n"}.
    """
    tmpl = _template_landmarks()
    names = [k for k in FIT_LANDMARKS if k in L and k in tmpl]
    if len(names) < 3:
        raise ValueError(f"need at least 3 of {FIT_LANDMARKS}, got {names}")
    q = np.array([tmpl[k] for k in names])
    p = np.array([np.asarray(L[k], float)[:2] for k in names])
    mq, mp = q.mean(0), p.mean(0)
    qc, pc = q - mq, p - mp
    U, S, Vt = np.linalg.svd(pc.T @ qc / len(names))
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = float(np.trace(np.diag(S) @ D) / (qc ** 2).sum(1).mean())
    center = mp - scale * R @ mq
    rms = float(np.sqrt(((scale * qc @ R.T - pc) ** 2).sum(1).mean()))
    return {"center": (float(center[0]), float(center[1])), "yaw": float(np.arctan2(R[1, 0], R[0, 0])),
            "scale": scale, "rms_cm": round(100 * rms, 2), "n": len(names)}


def shirt_kw_from_run(run_dir) -> dict:
    """tshirt(**kw) arguments that lay the sim shirt where the run's robot saw its shirt."""
    pose = shirt_pose_from_landmarks(load_run_landmarks(run_dir))
    return {"center": pose["center"], "yaw": pose["yaw"], "scale": pose["scale"]}
