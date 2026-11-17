"""Stress-test the towel corner fold across start positions for a given cloth contact setting.

Run:  pixi run python sim/robustness_stage2.py --solref "0.004 1" --tag stiff
"""

import argparse
import json

import numpy as np

from fold import metrics
from fold.cloth import square
from fold.primitives import ClothHandle, pick_place
from fold.sim import OUT, make


def trial(center, solref, dt, bend=30.0):
    towel = square(size=0.30, n=13, center=center, solref=solref, bend_young=bend)
    m, d, bot, _ = make(cloth=towel)
    m.opt.timestep = dt
    cloth = ClothHandle(m, d, towel)
    bot.settle(1.0)
    xy0 = cloth.xy
    a, b = cloth.landmark("near_left"), cloth.landmark("far_right")
    ideal = metrics.reflect(xy0, cloth.landmark("far_left")[:2], cloth.landmark("near_right")[:2], a[:2])
    peak = 0.0
    def watch():
        nonlocal peak
        peak = max(peak, float(np.abs(cloth.xyz[:, 2] - 0.75).max()))
    bot.on_step = watch
    err = pick_place(bot, cloth, towel.landmarks["near_left"], b[:2], lift_frac=0.45)
    bot.settle(1.5)
    iou = metrics.iou(metrics.footprint(cloth.xy, towel.tris), metrics.footprint(ideal, towel.tris))
    return {"center": center, "iou": round(iou, 3), "corner_err_cm": round(100 * err, 1),
            "peak_dev_cm": round(100 * peak, 1), "exploded": bool(peak > 0.6 or iou < 0.3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solref", default="0.004 1")
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--bend", type=float, default=30.0)
    ap.add_argument("--tag", default="x")
    a = ap.parse_args()
    centers = [(0.0, -0.40), (0.03, -0.41), (-0.04, -0.39), (0.06, -0.42), (-0.02, -0.38)]
    res = [trial(c, a.solref, a.dt, a.bend) for c in centers]
    for r in res:
        print(a.tag, r, flush=True)
    summary = {"solref": a.solref, "dt": a.dt, "bend": a.bend, "explosions": sum(r["exploded"] for r in res), "n": len(res),
               "mean_iou_ok": round(float(np.mean([r["iou"] for r in res if not r["exploded"]] or [0])), 3), "trials": res}
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "trials"}), flush=True)
    (OUT / f"robust_stage2_{a.tag}.json").write_text(json.dumps(summary, indent=2))
