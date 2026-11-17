"""Shared setup: build a scene, create the robot controller and (optionally) a recorder."""

from __future__ import annotations

import os
import time

import mujoco

from .record import Recorder
from .robot import Stretch
from .scene import ROOT, build_scene

OUT = ROOT / "sim" / "out"


def make(cloth=None, objects_xml="", video: str | None = None, cone="pyramidal", solver="CG", **rec_kw):
    m = build_scene(cloth=cloth, objects_xml=objects_xml)
    m.opt.solver = {"CG": mujoco.mjtSolver.mjSOL_CG, "Newton": mujoco.mjtSolver.mjSOL_NEWTON}[solver]
    if cone == "pyramidal":
        m.opt.cone, m.opt.impratio = mujoco.mjtCone.mjCONE_PYRAMIDAL, 1.0
    d = mujoco.MjData(m)
    rec = None
    if video and not os.environ.get("FOLD_VIEW"):
        rec = Recorder(m, d, OUT / video, **rec_kw)
    on_step = rec
    if os.environ.get("FOLD_VIEW"):
        on_step = _viewer_hook(m, d)
    bot = Stretch(m, d, on_step=on_step)
    return m, d, bot, rec


def _viewer_hook(m, d):
    """Live MuJoCo viewer (macOS: run under `mjpython`). Paced to at most real time."""
    import mujoco.viewer

    v = mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
    v.cam.lookat[:] = (0.0, -0.36, 0.80)
    v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.75, 200.0, -32.0
    every = max(1, round((1 / 60) / m.opt.timestep))
    state = {"n": 0, "wall": time.time(), "sim": d.time}

    def hook():
        state["n"] += 1
        if state["n"] % every:
            return
        if not v.is_running():
            raise SystemExit("viewer closed")
        ahead = (d.time - state["sim"]) - (time.time() - state["wall"])
        if ahead > 0:
            time.sleep(ahead)
        v.sync()

    return hook


def say(rec, text):
    print(f"  - {text}", flush=True)
    if rec is not None:
        rec.caption = text
