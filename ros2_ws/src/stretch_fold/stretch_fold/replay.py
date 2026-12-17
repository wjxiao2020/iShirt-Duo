"""Replay a recorded fold run offline, without the robot or ROS.

    ros2 run stretch_fold replay <run_dir> [--margin M]
    (or: PYTHONPATH=ros2_ws/src/stretch_fold python3 -m stretch_fold.replay <run_dir>)

1. Perception: re-runs the current floor segmentation + projection + landmark code on every
   saved camera capture (with its depth, camera model and pose saved beside it) and compares the
   result with what the node detected during the run. Use it as a regression test whenever
   perception code changes.
2. Grasp check: the empty-close calibration and every post-lift finger reading, a suggested
   held/empty margin, and how many decisions a different --margin would change.
3. Motion: planned vs measured grasp position, release error, failed or slow commands.
4. Plan: the current planner (FoldTask.plan, today's defaults) on the landmarks
   re-detected from the Perceive look: does it plan, does every step have a jaw roll across its
   edge, is every grasp and place point inside the reach band and off the base, and do the stances
   keep the clearance. The base is where it parked (an approach drive toward a shirt past reach
   is applied to the model as the robot's re-anchor would); the gantry offsets are the run's own
   (wrist_pitch / gantry_offset events), the wrist-down one assumed when an older run did not log it.

Writes <run_dir>/replay.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from stretch_fold import config
from stretch_fold import geometry as G
from stretch_fold import perception as P
from stretch_fold import runlog as RL
from stretch_fold.arm import PITCH_DOWN, ArmMixin
from stretch_fold.looks import shirt_problems

GRID = (P.GRID_X, P.GRID_Y, P.GRID_RES)


def _stats(v):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "mean": round(float(v.mean()), 3), "max": round(float(v.max()), 3),
            "min": round(float(v.min()), 3)}


def observation_masks(captures, surface_z_default=0.0, cloth_close_m=None):
    """{obs index: (bird's-eye mask, purpose)} rebuilt from the saved captures, as observe() builds
    them on the robot (the arm mask aside: the wrist's pose is not saved), small separate blobs
    closed, filled and cut to the largest piece (cloth_close_m, default today's). Captures without a depth image cannot be segmented
    and are left out."""
    close_m = config.defaults()["cloth_close_m"] if cloth_close_m is None else cloth_close_m
    close_cells = int(round(close_m / GRID[2]))
    out = {}
    for c in captures:
        if c.get("depth_m") is None:
            continue
        z = float(c.get("table_z", surface_z_default))
        m, R, _, _ = P.segment_floor(c["rgb"], c["depth_m"], c["K"], c["R"], c["t"], z,
                                     look_x=float((c.get("look_cmd") or [0.0])[0]))
        b, _ = G.birdseye(m, c["K"], R, c["t"], z, *GRID)
        prev = out.get(c["obs"])
        out[c["obs"]] = ((prev[0] | b) if prev else b, c.get("purpose", ""))
    # Gaps bridged after the first fold only (looks.observe): the Perceive look is of the flat shirt.
    return {k: (G.cloth_components(b, 0 if p == "perceive" else close_cells)[0], p) for k, (b, p) in out.items()}


def _lm_err_cm(a, b):
    common = [k for k in a if k in b and not (k.endswith("_high") or k.endswith("_low"))]
    return {k: round(100 * float(np.linalg.norm(np.asarray(a[k])[:2] - np.asarray(b[k])[:2])), 2) for k in common}


def replay_perception(run, captures, events, masks=None):
    masks = observation_masks(captures) if masks is None else masks
    recorded = {e["obs"]: e for e in events if e["kind"] == "perceive"}
    per_obs = []
    for obs, (bev, purpose) in sorted(masks.items()):
        row = {"obs": obs, "purpose": purpose, "mask_cells": int(bev.sum())}
        if obs in recorded:
            rec = recorded[obs]
            row["recorded_mask_cells"] = rec.get("mask_cells")
            try:
                det, _ = P.landmarks_from_mask(bev, expect_angle_deg=180.0)
                now = P.as_plan_landmarks({k: v for k, v in det.items() if not k.startswith("_")})
                d = _lm_err_cm(now, rec["landmarks"])
                row["landmark_change_cm"] = d
                row["landmark_change_max_cm"] = max(d.values()) if d else None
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


DOWN_OFF = [0.0, -0.115, -0.142]  # stretch-se3-3134's gantry offset pointing down (not logged before robot-clean)

FOOTPRINT = {"x_min": -0.29, "x_max": 0.06, "half_width": 0.1815, "turn_radius": 0.34}  # its URDF base_link


class _Arm(ArmMixin):
    """The gantry model with the base parked at the plan-frame origin, heading 0."""

    def __init__(self, offs, cfg):
        self.offs, self.ext_max, self.lift_range = offs, cfg["arm_extension_max"], tuple(cfg["lift_range"])
        self.pitch, self.table_z, self.clear_lift = PITCH_DOWN, cfg["table_z"], None
        self.jaw0, self.roll_sign = 0.0, 1.0

    def _base_frame(self, p):
        return np.asarray(p, float)

    def base_xy_yaw(self):
        return np.zeros(3)

    def base_footprint(self):
        return FOOTPRINT


def replay_plan(events, masks):
    """The current planner on the run's Perceive look (see the module docstring, 4)."""
    from stretch_fold.task import FoldTask
    cfg = config.defaults()
    offs, assumed = {}, []
    for e in events:
        if e["kind"] in ("wrist_pitch", "reach_offset", "gantry_offset") and e.get("off") is not None:
            offs[float(e["pitch"])] = np.asarray(e["off"], float)
    if PITCH_DOWN not in offs:
        offs[PITCH_DOWN], assumed = np.asarray(DOWN_OFF, float), ["wrist-down gantry offset"]
    perceive = [b for _, (b, purpose) in sorted(masks.items()) if purpose == "perceive"]
    if not perceive:
        return {"plans": None, "why": ["no Perceive look with depth"]}
    bev = perceive[0]
    det, _ = P.landmarks_from_mask(bev, expect_angle_deg=180.0)
    need = ("hem_left", "hem_right", "armpit_left", "armpit_right", "shoulder_left", "shoulder_right",
            "sleeve_left_end", "sleeve_right_end")
    problems = [f"missing {k}" for k in need if k not in det]
    if not problems:
        problems = shirt_problems(det, collar_first=True)
    if det.get("_template_iou", 0) < cfg["shirt_min_iou"]:
        problems.append(f"template fit {det.get('_template_iou', 0):.2f}")
    if problems:
        return {"plans": False, "why": problems, "assumed": assumed}
    t = object.__new__(FoldTask)
    t.io = _Arm(offs, cfg)
    t.table_z, t.layer_t, t.grasp_dz, t.max_steps = cfg["table_z"], cfg["layer_thickness"], cfg["grasp_dz"], cfg["max_steps"]
    t.side_standoff, t.base_turn_radius, t._base_half_width_param = cfg["side_standoff"], cfg["base_turn_radius"], cfg["base_half_width"]
    t.far_stance, t.bottom_route = cfg["far_stance"], cfg["bottom_route"]
    t.base_cloth_clearance, t.base_cloth_margin, t.approach = cfg["base_cloth_clearance"], cfg["base_cloth_margin"], cfg["approach"]
    moved = []

    def drive(sp):  # approach_shirt's drive: the plan frame re-anchors at the end pose
        moved.append(round(float(np.hypot(*sp["pose"][:2])), 3))
        t.transform_model(lambda xy: G.to_frame(xy, sp["pose"]))
    t._move_to_stance = drive
    t.pitches = [pt for pt in [PITCH_DOWN] + ([cfg["reach_pitch"]] if abs(cfg["reach_pitch"] - PITCH_DOWN) > 0.05 else [])
                 if pt in offs]  # the pitches the run measured
    t.grid, t.out, t.rl, t.folds_done, t.skipped_steps, t.side = GRID, None, None, [], set(), None
    t.landmarks = P.as_plan_landmarks({k: v for k, v in det.items() if not k.startswith("_")})
    t.flat_pts = G.mask_points(bev, *GRID)
    said = []
    t.log = type("L", (), {"info": lambda *a: None, "warn": lambda _, m: said.append(m),
                           "error": lambda _, m: said.append(m)})()
    t.ev = lambda kind, **d: None
    ok = t.plan()
    steps = []
    for k, st in enumerate(t.steps):
        fold = t.folds[st["fold"]]
        d = np.asarray(fold[1], float) - np.asarray(fold[0], float)
        normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        cd = np.asarray(st["close_dir"], float)
        yaw = t.side["pose"][2] if st.get("stance") in ("side", "side2") and t.side else 0.0
        tgt = G.target_for(st["grasp"], fold)
        if st.get("stance") == "side2":
            reach = None  # planned only from the shirt's side, after Reposition2
        elif st.get("stance") == "side":
            reach = bool(t.reach_planned(k, quiet=True))
        else:
            reach = t.step_pitches(st["grasp"], tgt) is not None
        steps.append({"step": st["label"], "stance": st.get("stance"), "roll_deg": round(np.degrees(t.io.jaw_roll(cd, yaw)), 1),
                      "close_vs_fold_normal_deg": round(float(np.degrees(np.arccos(min(1.0, abs(cd @ normal))))), 1),
                      "in_reach": reach})
    stance = None
    if t.side is not None:
        cloud = t.side.get("cloud_front", t._cloud())
        stance = {"kind": t.side.get("kind", "side"), "standoff": round(float(t.side["standoff"]), 3),
                  "problems": t.side_clearance(cloud)}
    return {"plans": bool(ok), "why": said, "assumed": assumed, "approach_m": moved[0] if moved else None,
            "steps": steps, "stance": stance}


def replay(run_dir, margin=None) -> dict:
    run = pathlib.Path(run_dir)
    events, captures = RL.read_events(run), RL.read_captures(run)
    meta = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
    masks = observation_masks(captures)
    try:
        plan = replay_plan(events, masks)
    except Exception as e:  # noqa: BLE001  (a planner that crashes on old data is a result too)
        plan = {"plans": None, "why": [f"{type(e).__name__}: {e}"]}
    out = {"run_id": meta.get("run_id", run.name), "git": meta.get("git", {}), "outcome": meta.get("outcome"),
           "label": meta.get("label"), "perception": replay_perception(run, captures, events, masks),
           "grasp": replay_grasp(events, margin), "motion": replay_motion(events), "plan": plan}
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
    p = r.get("plan") or {}
    lines.append(f"  plan now: {'PLANS' if p.get('plans') else 'does not plan'}"
                 + (f" after driving {100 * p['approach_m']:.0f} cm toward the shirt" if p.get("approach_m") else "")
                 + (f" (assumed: {', '.join(p['assumed'])})" if p.get("assumed") else ""))
    for why in p.get("why", []):
        lines.append(f"    {why}")
    for s in p.get("steps", []):
        lines.append(f"    {s['step']:<40s} {s['stance']:<6s} roll {s['roll_deg']:+6.1f} deg, "
                     f"{s['close_vs_fold_normal_deg']:4.1f} deg off the fold normal, "
                     + {True: "in reach", False: "OUT OF REACH", None: "checked after Reposition2"}[s["in_reach"]])
    if p.get("stance"):
        st = p["stance"]
        lines.append(f"    {st['kind']} stance: standoff {st['standoff']:.3f} m"
                     + (", " + "; ".join(st["problems"]) if st["problems"] else ", clear"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Replay a recorded fold run offline")
    ap.add_argument("run_dir")
    ap.add_argument("--margin", type=float, default=None, help="re-evaluate grasp checks with this held margin")
    a = ap.parse_args()
    print(_summary(replay(a.run_dir, a.margin)))


if __name__ == "__main__":
    main()
