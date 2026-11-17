"""Stage 2c: LeRobot-style edge grasp, then fold the towel in half.

How the LeRobot bimanual OpenArm holds a shirt (huggingface.co/spaces/lerobot/robot-folding,
Level 1 video): wide claw jaws come straight down, straddle the cloth edge (one jaw on the
table just past the edge, one on the cloth), slide closed to gather the edge, and two hands
hold one edge ~30 cm apart so it stays straight while it is laid over the fold line.

Stretch has one arm, so a long jaw stands in for the second hand: `--jaw` sets the rubber pad
length along the edge (stock SG3 pad = 0.04 m). The pinch itself is the emulated, gated,
friction-limited pinch in fold/pinch.py.

One fold with video:
    pixi run python sim/stage2_towel_edge_fold.py --jaw 0.24 --video
Compare jaw lengths (and the magic-grasp baseline) -> sim/out/towel_edge_fold/:
    pixi run python sim/stage2_towel_edge_fold.py --sweep --overshoot -0.01 --reps 6
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fold import metrics
from fold.cloth import square
from fold.pinch import PinchGrasp, edge_fold
from fold.primitives import ClothHandle, pick_place
from fold.sim import OUT, make, say

SIZE, CENTER = 0.30, np.array([0.0, -0.40])
# edge name -> (edge midpoint, outward normal, fold line p0, p1)
EDGES = {
    "left": (CENTER + [-SIZE / 2, 0], (-1, 0), CENTER + [0, -SIZE / 2], CENTER + [0, SIZE / 2]),
    "near": (CENTER + [0, SIZE / 2], (0, 1), CENTER + [-SIZE / 2, 0], CENTER + [SIZE / 2, 0]),
}


def trial(jaw=0.04, edge="left", grip=5.0, mu=0.8, mode="pinch", video=False, mass=0.13, overshoot=-0.01, shift=(0.0, 0.0)):
    shift = np.asarray(shift, float)  # move towel + targets together (placement robustness)
    towel = square(size=SIZE, n=13, center=tuple(CENTER + shift), mass=mass)
    tag = f"{edge}_{mode}" + (f"_jaw{100 * jaw:g}cm" if mode == "pinch" else "")
    m, d, bot, rec = make(cloth=towel, video=f"towel_edge_fold_{tag}.mp4" if video else None)
    cloth = ClothHandle(m, d, towel)
    s = (lambda t: say(rec, t)) if video else (lambda t: None)
    mid, out, p0, p1 = EDGES[edge]
    mid, p0, p1 = mid + shift, p0 + shift, p1 + shift
    bot.settle(1.0)
    xy0 = cloth.xy
    ideal = metrics.reflect(xy0, p0, p1, mid)
    goal_mask = metrics.footprint(ideal, towel.tris)
    res = dict(edge=edge, mode=mode, jaw_m=jaw if mode == "pinch" else None, grip_N=grip, mu=mu, overshoot_m=overshoot, shift_m=shift.tolist())
    if mode == "pinch":
        pg = PinchGrasp(bot, cloth, grip_force=grip, mu=mu, jaw_len=jaw)
        s(f"Edge fold, {edge} edge, jaw {100 * pg.jaw_len:.0f} cm, grip {grip:g} N")
        pinched, held = edge_fold(bot, pg, mid, out, p0, p1, overshoot=overshoot, say=s)
        res.update(pinched=pinched, held_through_carry=held,
                   verts_pinched=max((e.detail.get("verts", 0) for e in pg.events if e.kind == "pinch"), default=0),
                   slips=sum(e.kind == "slip" for e in pg.events), peak_load_N=round(pg.peak_load, 2),
                   events=[(round(e.t, 3), e.kind, e.detail) for e in pg.events])
    else:  # Sean's magic grasp on the edge-midpoint vertex, gravity-fold arc
        s(f"Edge fold, {edge} edge, magic grasp (baseline)")
        v = cloth.nearest(mid)
        goal = metrics.reflect(cloth.xyz[[v], :2], p0, p1, mid)[0]
        pick_place(bot, cloth, v, goal, say=s, label="Fold", traj="gfold", height_ratio=0.8)
        res.update(pinched=True, held_through_carry=True)
    bot.settle(1.5)
    xy = cloth.xy
    res.update(
        iou_vs_ideal=round(metrics.iou(metrics.footprint(xy, towel.tris), goal_mask), 3),
        mean_vertex_error_cm=round(100 * metrics.mean_vertex_error(xy, ideal), 2),
        # how straight the folded-over edge lies: spread of the moved edge's vertices about their line
        edge_spread_cm=_edge_spread(xy, towel, edge),
    )
    s(f"Done: IoU vs ideal half-fold {res['iou_vs_ideal']:.2f}, vertex error {res['mean_vertex_error_cm']:.1f} cm")
    if rec:
        rec.hold(1.5)
        rec.snapshot(OUT / f"towel_edge_fold_{tag}_top.png", camera=rec.top)
        rec.close()
    return res


def _edge_spread(xy, towel, edge):
    n = int(round(np.sqrt(len(towel.verts))))
    idx = np.arange(n) * n if edge == "left" else np.arange(n * (n - 1), n * n)  # column 0 / last row
    P = xy[idx]
    c = P - P.mean(0)
    _, _, vt = np.linalg.svd(c)
    return round(100 * float(np.abs(c @ vt[1]).max()), 2)


SHIFTS = [(0.0, 0.0), (0.012, 0.0), (-0.012, 0.01), (0.005, -0.012), (-0.006, -0.006), (0.0, 0.012)]


def _kw(kw):
    return trial(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jaw", type=float, default=0.24, help="jaw length along the edge [m] (stock SG3 pad 0.04)")
    ap.add_argument("--edge", default="left", choices=list(EDGES))
    ap.add_argument("--grip", type=float, default=5.0)
    ap.add_argument("--mu", type=float, default=0.8)
    ap.add_argument("--mode", default="pinch", choices=["pinch", "magic"])
    ap.add_argument("--overshoot", type=float, default=-0.01, help="place the edge this far past its mirror point [m]")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--jaws", nargs="+", type=float, default=[0.04, 0.08, 0.12, 0.16, 0.24])
    ap.add_argument("--reps", type=int, default=1, help="repeat each config with the towel shifted by ~1 cm")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if not a.sweep:
        print(json.dumps(trial(a.jaw, a.edge, a.grip, a.mu, a.mode, video=a.video, overshoot=a.overshoot), indent=2))
        return
    shifts = SHIFTS[:a.reps]
    grid = [dict(jaw=j, edge=a.edge, grip=a.grip, mu=a.mu, overshoot=a.overshoot, shift=sh) for j in a.jaws for sh in shifts]
    grid += [dict(edge=a.edge, mode="magic", shift=sh) for sh in shifts]
    outdir = OUT / "towel_edge_fold"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for r in ex.map(_kw, grid):
            rows.append(r)
            name = f"jaw {100 * r['jaw_m']:>3.0f} cm" if r["mode"] == "pinch" else "magic grasp"
            print(f"{name:>12} {str(r['shift_m']):>14}  pinched={r['pinched']!s:5} held={r['held_through_carry']!s:5} "
                  f"verts={r.get('verts_pinched', '-')!s:>2}  IoU={r['iou_vs_ideal']:.3f}  "
                  f"vert_err={r['mean_vertex_error_cm']:.2f} cm  edge_spread={r['edge_spread_cm']:.2f} cm", flush=True)
    (outdir / f"sweep_{a.edge}_os{a.overshoot:g}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("\nmean over placements (+/- std):")
    for name in dict.fromkeys(_name(r) for r in rows):
        g = [r for r in rows if _name(r) == name]
        cols = {k: np.array([r[k] for r in g], float) for k in ("iou_vs_ideal", "mean_vertex_error_cm", "edge_spread_cm")}
        held = sum(r["held_through_carry"] for r in g)
        print(f"{name:>12}  held {held}/{len(g)}  IoU {cols['iou_vs_ideal'].mean():.3f}+/-{cols['iou_vs_ideal'].std():.3f}  "
              f"vert_err {cols['mean_vertex_error_cm'].mean():.2f}+/-{cols['mean_vertex_error_cm'].std():.2f} cm  "
              f"edge_spread {cols['edge_spread_cm'].mean():.2f}+/-{cols['edge_spread_cm'].std():.2f} cm")


def _name(r):
    return f"jaw {100 * r['jaw_m']:>3.0f} cm" if r["mode"] == "pinch" else "magic grasp"


if __name__ == "__main__":
    main()
