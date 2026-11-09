"""Stage 2: drag one cloth point across a fold line (diagonal towel fold).

Run:  pixi run python sim/stage2_cloth_point.py
"""

import json

import numpy as np

from fold import metrics
from fold.cloth import square
from fold.primitives import ClothHandle, pick_place
from fold.sim import OUT, make, say


def main():
    towel = square(size=0.30, n=13, center=(0.0, -0.40))
    m, d, bot, rec = make(cloth=towel, video="stage2_cloth_point.mp4")
    cloth = ClothHandle(m, d, towel)
    s = lambda t: say(rec, t)

    s("Stage 2: fold a towel corner across the diagonal")
    bot.settle(1.0)
    xy0 = cloth.xy
    a, b = cloth.landmark("near_left"), cloth.landmark("far_right")
    # Fold line = the other diagonal. Ideal result: the near-left half reflected over it.
    l0, l1 = cloth.landmark("far_left")[:2], cloth.landmark("near_right")[:2]
    ideal = metrics.reflect(xy0, l0, l1, a[:2])
    goal_mask = metrics.footprint(ideal, towel.tris)

    err = pick_place(bot, cloth, towel.landmarks["near_left"], b[:2], lift_frac=0.45, say=s, label="Corner fold")
    s("Let the cloth settle")
    bot.settle(1.5)

    xy = cloth.xy
    mask = metrics.footprint(xy, towel.tris)
    res = {
        "corner_to_target_cm": round(100 * err, 2),
        "footprint_iou_vs_ideal": round(metrics.iou(mask, goal_mask), 3),
        "mean_vertex_error_cm": round(100 * metrics.mean_vertex_error(xy, ideal), 2),
        "area_ratio_final_vs_flat": round(metrics.area(mask) / metrics.area(metrics.footprint(xy0, towel.tris)), 3),
        "max_cloth_height_cm": round(100 * (cloth.xyz[:, 2].max() - cloth.xyz[:, 2].min()), 2),
        "sim_time_s": round(d.time, 1),
    }
    s(f"Done: corner {res['corner_to_target_cm']:.1f} cm from target, IoU vs ideal fold {res['footprint_iou_vs_ideal']:.2f}")
    if rec:
        rec.hold(2.0)
        rec.snapshot(OUT / "stage2_final.png")
        rec.snapshot(OUT / "stage2_final_top.png", camera=rec.top)
        rec.close()
    print(json.dumps(res, indent=2))
    (OUT / "stage2_result.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
