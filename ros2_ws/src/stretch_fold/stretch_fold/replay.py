"""Replay a recorded fold run (real robot or ROS sim) offline, without the robot or ROS.

    ros2 run stretch_fold replay <run_dir> [--margin M]
    (or: PYTHONPATH=ros2_ws/src/stretch_fold python3 -m stretch_fold.replay <run_dir>)

1. Perception: re-runs the current segmentation + table projection + landmark code on every
   saved camera capture (with the camera model and pose saved beside it) and compares the
   result with what the node detected during the run. On sim runs it also scores against the
   true shirt. Use it as a regression test whenever perception code changes.
2. Grasp check: the empty-close calibration and every post-lift finger reading, a suggested
   held/empty margin, and how many decisions a different --margin would change.
3. Motion: planned vs measured grasp position, release error, failed or slow commands.

Writes <run_dir>/replay.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from stretch_fold import geometry as G
from stretch_fold import runlog as RL
from stretch_fold import use_fold_lib

use_fold_lib()
from fold import perception as P  # noqa: E402

GRID = (P.GRID_X, P.GRID_Y, P.GRID_RES)


def _stats(v):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "mean": round(float(v.mean()), 3), "max": round(float(v.max()), 3),
            "min": round(float(v.min()), 3)}


def observation_masks(captures, table_z_default=0.74):
    """{obs index: (bird's-eye mask, purpose)} rebuilt from the saved captures."""
    out = {}
    for c in captures:
        z = float(c.get("table_z", table_z_default))
        b, _ = G.birdseye(P.segment(c["rgb"]), c["K"], c["R"], c["t"], z, *GRID)
        prev = out.get(c["obs"])
        out[c["obs"]] = ((prev[0] | b) if prev else b, c.get("purpose", ""))
    return out


def _truth_landmarks(run):
    """Sim runs only: true landmark positions at the start (shirt.json + cloth_00.npy)."""
    sj, c0 = run / "shirt.json", run / "cloth_00.npy"
    if not (sj.exists() and c0.exists()):
        return None
    lm, xyz0 = json.loads(sj.read_text())["landmarks"], np.load(c0)
    truth = {k: xyz0[i, :2] for k, i in lm.items()}
    for side in ("left", "right"):
        if f"sleeve_{side}_high" in truth:
            truth[f"sleeve_{side}_end"] = 0.5 * (truth[f"sleeve_{side}_high"] + truth[f"sleeve_{side}_low"])
    return truth


def _lm_err_cm(a, b):
    common = [k for k in a if k in b and not (k.endswith("_high") or k.endswith("_low"))]
    return {k: round(100 * float(np.linalg.norm(np.asarray(a[k])[:2] - np.asarray(b[k])[:2])), 2) for k in common}


def replay_perception(run, captures, events):
    masks = observation_masks(captures)
    recorded = {e["obs"]: e for e in events if e["kind"] == "perceive"}
    truth = _truth_landmarks(run)
    per_obs = []
    for obs, (bev, purpose) in sorted(masks.items()):
        row = {"obs": obs, "purpose": purpose, "mask_cells": int(bev.sum())}
        if obs in recorded:
            rec = recorded[obs]
            row["recorded_mask_cells"] = rec.get("mask_cells")
            try:
                det, _ = P.landmarks_from_mask(bev)
                now = P.as_plan_landmarks({k: v for k, v in det.items() if not k.startswith("_")})
                d = _lm_err_cm(now, rec["landmarks"])
                row["landmark_change_cm"] = d
                row["landmark_change_max_cm"] = max(d.values()) if d else None
                if truth:
                    e_now, e_rec = _lm_err_cm(now, truth), _lm_err_cm(rec["landmarks"], truth)
                    row["err_vs_truth_mean_cm"] = {"now": round(float(np.mean(list(e_now.values()))), 2),
                                                   "recorded": round(float(np.mean(list(e_rec.values()))), 2)}
            except Exception as e:  # noqa: BLE001  (a regression that breaks detection is a result too)
                row["error"] = f"{type(e).__name__}: {e}"
        per_obs.append(row)
    return {"observations": per_obs, "n_captures": len(captures)}


def replay_grasp(events, margin=None):
    cal = [e["empty"] for e in events if e["kind"] == "gripper_calibration"]
    checks = [e for e in events if e["kind"] == "grasp_check"]
    out = {"empty_close": cal, "checks": [{"step": c.get("step"), "finger": c["finger"], "held": c["held"]} for c in checks]}
    if not checks:
        return out
    empty = cal[-1] if cal else checks[0]["empty"]
    held = [c["finger"] for c in checks if c["held"]]
    not_held = [c["finger"] for c in checks if not c["held"]]
    out["held_readings"], out["empty_readings"] = _stats(held), _stats(not_held)
    if held:
        # Midway between the empty close and the lowest reading that held cloth.
        out["suggested_margin"] = round(0.5 * (min(held) - empty), 3)
    if margin is not None:
        flips = [c for c in checks if (c["finger"] > empty + margin) != c["held"]]
        out["with_margin"] = {"margin": margin, "decisions_changed": len(flips),
                              "changed_steps": [c.get("step") for c in flips]}
    return out


def replay_motion(events):
    at = [e for e in events if e["kind"] == "at_grasp"]
    xy = [100 * float(np.linalg.norm(np.subtract(e["measured"][:2], e["planned"][:2]))) for e in at]
    z = [100 * float(e["measured"][2] - e["planned"][2]) for e in at]
    rel = [e.get("goal_err_cm") for e in events if e["kind"] == "release"]
    cmds = [e for e in events if e["kind"] == "cmd"]
    bad = [e for e in cmds if e.get("error_code", 0) != 0]
    return {"grasp_xy_err_cm": _stats(xy), "grasp_z_err_cm": _stats(z), "release_goal_err_cm": _stats(rel),
            "commands": len(cmds), "failed_commands": len(bad),
            "command_time_s": round(sum(e.get("dt", 0.0) for e in cmds), 1),
            "slowest_command_s": max((e.get("dt", 0.0) for e in cmds), default=None)}


def replay(run_dir, margin=None) -> dict:
    run = pathlib.Path(run_dir)
    events, captures = RL.read_events(run), RL.read_captures(run)
    meta = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
    out = {"run_id": meta.get("run_id", run.name), "git": meta.get("git", {}), "outcome": meta.get("outcome"),
           "label": meta.get("label"), "perception": replay_perception(run, captures, events),
           "grasp": replay_grasp(events, margin), "motion": replay_motion(events)}
    (run / "replay.json").write_text(json.dumps(RL._jsonable(out), indent=1))
    return out


def _summary(r):
    lines = [f"run {r['run_id']}  outcome={((r.get('outcome') or {}).get('status'))}  "
             f"label={((r.get('label') or {}).get('success'))}"]
    for o in r["perception"]["observations"]:
        s = f"  obs {o['obs']:2d} {o['purpose']:<8s} mask {o['mask_cells']:6d} cells"
        if "landmark_change_max_cm" in o:
            s += f"  landmarks moved by up to {o['landmark_change_max_cm']} cm vs the run"
        if "err_vs_truth_mean_cm" in o:
            s += f"  (vs truth: now {o['err_vs_truth_mean_cm']['now']} cm, run {o['err_vs_truth_mean_cm']['recorded']} cm)"
        if "error" in o:
            s += f"  ERROR {o['error']}"
        lines.append(s)
    g = r["grasp"]
    lines.append(f"  gripper: empty close {g.get('empty_close')}, held {g.get('held_readings')}, "
                 f"empty {g.get('empty_readings')}, suggested margin {g.get('suggested_margin')}")
    if "with_margin" in g:
        lines.append(f"  margin {g['with_margin']['margin']}: {g['with_margin']['decisions_changed']} decision(s) change")
    m = r["motion"]
    lines.append(f"  motion: grasp xy err {m['grasp_xy_err_cm']}, z err {m['grasp_z_err_cm']}, "
                 f"{m['commands']} commands ({m['failed_commands']} failed, {m['command_time_s']} s)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Replay a recorded fold run offline")
    ap.add_argument("run_dir")
    ap.add_argument("--margin", type=float, default=None, help="re-evaluate grasp checks with this held margin")
    a = ap.parse_args()
    print(_summary(replay(a.run_dir, a.margin)))


if __name__ == "__main__":
    main()
