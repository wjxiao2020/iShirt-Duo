"""Score a ROS sim fold run against the ideal fold (sim only: uses ground-truth cloth dumps).

Pairs the k-th executed pick-place in plan.json with the sim driver's k-th gripper-release dump
(cloth_XX.npy), builds the ideal by reflecting the true flat shirt across the node's fold lines
(same as sim/stage3_shirt_fold.py), and reports per-step and final footprint IoU.

Frames: the cloth dumps are in the sim world (= odom). plan.json is in the plan frame at the end
of the run, which after a Reposition (fold_style:=triangle) is anchored at the side stance; the
"reanchor" events give each plan frame's origin in odom, so the fold lines go back through the last
one and the detected landmarks (first "perceive" event) through the first.

    ros2 run stretch_fold sim_eval [run_dir]      (default sim/out/ros/latest)
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

from stretch_fold import geometry as G
from stretch_fold import use_fold_lib

ROOT = use_fold_lib()
from fold import metrics  # noqa: E402


def to_odom(xy, origin):
    """Plan-frame points -> odom, for a plan frame whose origin is the base pose (x, y, yaw) in odom
    (the inverse of geometry.to_frame)."""
    if origin is None:
        return np.asarray(xy, float)
    x0, y0, yaw = origin
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(xy, float) @ np.array([[c, s], [-s, c]]) + np.array([x0, y0])


def _events(run):
    p = run / "events.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def evaluate(run: pathlib.Path) -> dict:
    plan = json.loads((run / "plan.json").read_text())
    events = _events(run)
    anchors = [e["origin_in_odom"] for e in events if e.get("kind") == "reanchor"]
    start, end = (anchors[0], anchors[-1]) if anchors else (None, None)
    tris = np.load(run / "tris.npy")
    xy0 = np.load(run / "cloth_00.npy")[:, :2]
    folds = [tuple(to_odom(np.array(p, float)[None], end)[0] for p in fold) for fold in plan["folds"]]
    steps = plan["steps"]
    flat_area = metrics.area(metrics.footprint(xy0, tris))
    # Ideal after each fold, applied in plan order.
    ideal, ideals = xy0.copy(), []
    for a, b, f in folds:
        ideal = G.reflect(ideal, a, b, f)
        ideals.append(ideal.copy())
    label_to_step = {s["label"]: i for i, s in enumerate(steps)}
    rows, done = [], set()
    skip = plan.get("gripper_calibration_releases", 0)  # openings before the first pick-place
    for k, ex in enumerate(plan["executed"], start=1 + skip):
        f = run / f"cloth_{k:02d}.npy"
        if not f.exists():
            rows.append({"step": ex["label"], "note": "no release dump"})
            continue
        xy = np.load(f)[:, :2]
        row = {"step": ex["label"], "kind": ex["kind"],
               "area_frac_of_flat": round(metrics.area(metrics.footprint(xy, tris)) / flat_area, 3)}
        i = label_to_step.get(ex["label"])
        if i is not None:
            fi = steps[i]["fold"]
            if all(s["fold"] != fi for s in steps[i + 1:]):
                done.add(fi)
        if done:
            ref = ideals[max(done)] if done == set(range(max(done) + 1)) else None
            if ref is not None:
                row["iou_vs_ideal"] = round(metrics.iou(metrics.footprint(xy, tris), metrics.footprint(ref, tris)), 3)
        rows.append(row)
    final = {}
    last = sorted(run.glob("cloth_*.npy"))[-1]
    xy = np.load(last)[:, :2]
    if done:
        ref = ideals[max(done)]
        final = {"final_iou_vs_ideal": round(metrics.iou(metrics.footprint(xy, tris), metrics.footprint(ref, tris)), 3),
                 "folds_completed": len(done), "final_mean_vertex_err_cm": round(100 * metrics.mean_vertex_error(xy, ref), 2)}
    # Perception error: detected landmarks (plan.json) vs the true landmark vertices at t=1 s.
    lm_true = json.loads((run / "shirt.json").read_text())["landmarks"]
    xyz0 = np.load(run / "cloth_00.npy")
    truth = {k: xyz0[i, :2] for k, i in lm_true.items()}
    for side in ("left", "right"):  # the detector reports one sleeve-end point per sleeve
        if f"sleeve_{side}_high" in truth:
            truth[f"sleeve_{side}_end"] = 0.5 * (truth[f"sleeve_{side}_high"] + truth[f"sleeve_{side}_low"])
    perceived = next((e["landmarks"] for e in events if e.get("kind") == "perceive" and e.get("landmarks")), None)
    lm, origin = (perceived, start) if perceived else (plan.get("landmarks", {}), end)
    det = {k: to_odom(np.array(v, float)[None], origin)[0] for k, v in lm.items()
           if not (k.endswith("_high") or k.endswith("_low"))}
    err = {k: round(100 * float(np.linalg.norm(np.array(v) - truth[k])), 2) for k, v in det.items() if k in truth}
    if err:
        final["landmark_err_cm"] = err
        final["landmark_err_mean_cm"] = round(float(np.mean(list(err.values()))), 2)
    out = {**final, "steps": rows, "verify": plan.get("verify", []), "wall_s": plan.get("wall_s")}
    (run / "eval.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    run = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sim" / "out" / "ros" / "latest"
    print(json.dumps(evaluate(run), indent=1))


if __name__ == "__main__":
    main()
