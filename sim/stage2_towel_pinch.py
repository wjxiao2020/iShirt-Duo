"""Stage 2b: pinch a flat towel with the Stretch SG3 fingertips, lift it and hold it.

Uses the emulated pinch in fold/pinch.py (gated on cloth between the closed pads,
friction-limited slip) instead of the magic grasp used by stage 2.

One trial (video in sim/out/):
    pixi run python sim/stage2_towel_pinch.py --where corner --grip 5 --video
Sweep pinch locations x grip forces (JSONL + summary table in sim/out/towel_pinch/):
    pixi run python sim/stage2_towel_pinch.py --sweep

--where:  corner    gripper centred on the near-left corner, fingers straddle it
          edge      centred on the left edge, half way along it
          edge_in   2 cm inside the left edge (both pads on the towel)
          interior  towel centre (both pads on the towel, closing bunches a fold)
          miss      6 cm outside the left edge (should never pinch)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fold.cloth import square
from fold.pinch import PinchGrasp, pinch_and_lift
from fold.primitives import ClothHandle
from fold.sim import OUT, make, say

SIZE, CENTER = 0.30, (0.0, -0.40)
WHERE = {
    "corner": (-SIZE / 2, CENTER[1] + SIZE / 2),
    "edge": (-SIZE / 2, CENTER[1]),
    "edge_in": (-SIZE / 2 + 0.02, CENTER[1]),
    "interior": CENTER,
    "miss": (-SIZE / 2 - 0.06, CENTER[1]),
}


def trial(where="corner", grip=5.0, mu=0.8, shake=0.0, video=False, mass=0.13, lift_h=0.15, seed_dx=0.0):
    towel = square(size=SIZE, n=13, center=CENTER, mass=mass)
    vname = f"towel_pinch_{where}_g{grip:g}.mp4" if video else None
    m, d, bot, rec = make(cloth=towel, video=vname)
    cloth = ClothHandle(m, d, towel)
    pg = PinchGrasp(bot, cloth, grip_force=grip, mu=mu)
    s = (lambda t: say(rec, t)) if video else (lambda t: None)
    s(f"Towel pinch: {where}, grip {grip:g} N, mu {mu:g} (hold limit {pg.capacity:.1f} N)")
    bot.settle(1.0)
    xy = np.array(WHERE[where]) + np.array([seed_dx, 0.0])
    res = pinch_and_lift(bot, pg, xy, lift_h=lift_h, shake=shake, say=s)
    res.update(where=where, grip_N=grip, mu=mu, shake_m=shake, towel_mass_kg=mass)
    verdict = "HELD" if res["held_at_end"] else ("dropped" if res["pinched"] else "missed")
    s(f"Result: {verdict}, {100 * res['frac_lifted_end']:.0f}% of towel lifted, peak load {res['peak_load_N']:.2f} N")
    if rec:
        rec.hold(1.5)
        rec.snapshot(OUT / f"towel_pinch_{where}_g{grip:g}.png")
        rec.close()
    return res


def _trial_kw(kw):
    return trial(**kw)


def sweep(args):
    outdir = OUT / "towel_pinch"
    outdir.mkdir(parents=True, exist_ok=True)
    grids = [dict(where=w, grip=g, mu=args.mu, shake=args.shake) for w in args.wheres for g in args.grips]
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for kw, r in zip(grids, ex.map(_trial_kw, grids)):
            rows.append(r)
            print(f"{kw['where']:>9} grip {kw['grip']:>4g} N  pinched={r['pinched']!s:5} held={r['held_at_end']!s:5} "
                  f"lifted={r['frac_lifted_end']:.2f} peak={r['peak_load_N']:.2f}/{r['capacity_N']:.2f} N", flush=True)
    path = outdir / f"sweep_shake{args.shake:g}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--where", default="corner", choices=list(WHERE))
    ap.add_argument("--grip", type=float, default=5.0, help="squeeze force at the pads [N]")
    ap.add_argument("--mu", type=float, default=0.8, help="towel-on-rubber friction")
    ap.add_argument("--shake", type=float, default=0.0, help="sideways shake amplitude after the hold [m]")
    ap.add_argument("--mass", type=float, default=0.13)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--wheres", nargs="+", default=list(WHERE))
    ap.add_argument("--grips", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0, 5.0])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.sweep:
        sweep(args)
        return
    res = trial(args.where, args.grip, args.mu, args.shake, video=args.video, mass=args.mass)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    sys.exit(main())
