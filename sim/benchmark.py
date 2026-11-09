"""Repeated stage 3 trials with a randomized shirt, to compare fold strategies fairly.

Every configuration gets the SAME list of randomized shirts (common random numbers): trial i
uses seed i whatever the configuration, so a difference between configurations is not
just a luckier set of shirts.

Run:  pixi run python sim/benchmark.py --tag baseline --trials 12 --workers 4
      pixi run python sim/benchmark.py --tag fix --inspect oracle
      pixi run python sim/benchmark.py --summary           # table of everything run so far
"""

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from fold.sim import OUT

BENCH = OUT / "bench"
COLORS = ["0.85 0.25 0.2 1", "0.15 0.3 0.85 1", "0.2 0.7 0.3 1", "0.9 0.6 0.1 1", "0.6 0.2 0.7 1"]


def shirt_for(seed):
    r = np.random.default_rng(1000 + seed)
    return {
        "center": (float(r.uniform(-0.03, 0.03)), float(r.uniform(-0.42, -0.38))),
        "yaw": float(np.radians(r.uniform(-8, 8))),
        "scale": float(r.uniform(0.95, 1.04)),
        "friction": float(r.uniform(0.5, 0.9)),
        "rgba": COLORS[seed % len(COLORS)],
    }


def _run(job):
    seed, cfg = job
    os.environ.setdefault("MPLCONFIGDIR", os.environ.get("TMPDIR", "/tmp"))
    import stage3_shirt_fold as S3

    t0 = time.time()
    try:
        res = S3.main(video=False, write_outputs=False, shirt_kw=shirt_for(seed), **cfg)
        res["steps"] = [{k: v for k, v in e.items() if k in ("step", "iou_vs_ideal", "grasp_to_target_cm", "mode",
                                                                    "stack_shift_cm", "flap_err_cm")}
                        for e in res.get("steps", [])]
    except Exception as e:  # a crash counts as a failed trial, not a lost one
        res = {"error": repr(e), "final_iou_vs_ideal": 0.0}
    res["seed"], res["wall_s"] = seed, round(time.time() - t0, 1)
    return res


def run(tag, trials, workers, cfg, start=0):
    BENCH.mkdir(parents=True, exist_ok=True)
    path = BENCH / f"{tag}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["seed"] for l in path.read_text().splitlines() if l.strip()}
    jobs = [(i, cfg) for i in range(start, start + trials) if i not in done]
    print(f"{tag}: {len(jobs)} trials to run ({len(done)} already done) with {workers} workers, cfg={cfg}", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool, open(path, "a") as f:
        for res in pool.imap_unordered(_run, jobs):
            res["cfg"] = cfg
            f.write(json.dumps(res) + "\n")
            f.flush()
            print(f"  seed {res['seed']}: IoU {res['final_iou_vs_ideal']:.3f}"
                  f"{'  ERROR ' + res['error'] if 'error' in res else ''}  ({res['wall_s']:.0f} s)", flush=True)
    summary()


def summary():
    rows = []
    for p in sorted(BENCH.glob("*.jsonl")):
        rs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        iou = np.array([r["final_iou_vs_ideal"] for r in rs])
        bad = sum(1 for r in rs if "error" in r or r.get("exploded"))
        step = {}
        for r in rs:
            for k, v in r.get("step_iou", {}).items():
                step.setdefault(k.split(" ", 1)[1] if " " in k else k, []).append(v)
        rows.append((p.stem, len(rs), iou.mean(), iou.std(ddof=1) / np.sqrt(len(iou)) if len(iou) > 1 else 0,
                     iou.min() if len(iou) else 0, bad,
                     np.mean([r.get("n_fixes", 0) for r in rs]),
                     np.mean([r.get("sim_time_s", 0) for r in rs]), {k: np.mean(v) for k, v in step.items()}))
    print(f"\n{'config':28s} {'n':>3s} {'IoU':>6s} {'±se':>5s} {'min':>5s} {'bad':>3s} {'fixes':>5s} {'sim s':>6s}  per-step IoU")
    for t, n, mu, se, mn, bad, nf, st, step in rows:
        ps = " ".join(f"{v:.2f}" for v in step.values())
        print(f"{t:28s} {n:3d} {mu:6.3f} {se:5.3f} {mn:5.2f} {bad:3d} {nf:5.1f} {st:6.0f}  {ps}")
    return rows


def paired(tag_a, tag_b):
    """Mean IoU difference b - a over the seeds both ran (same shirts), with its standard error."""
    load = lambda t: {json.loads(l)["seed"]: json.loads(l)["final_iou_vs_ideal"]
                      for l in (BENCH / f"{t}.jsonl").read_text().splitlines() if l.strip()}
    a, b = load(tag_a), load(tag_b)
    common = sorted(set(a) & set(b))
    dif = np.array([b[s] - a[s] for s in common])
    se = dif.std(ddof=1) / np.sqrt(len(dif)) if len(dif) > 1 else float("nan")
    print(f"{tag_b} - {tag_a}: {dif.mean():+.3f} ± {se:.3f} (n={len(dif)}, z={dif.mean() / se:+.1f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--perceive", action="store_true", help="plan from head-camera detection (slower, realistic)")
    ap.add_argument("--variant", default="baseline")
    ap.add_argument("--targets", default="current")
    ap.add_argument("--inspect", default="none")
    ap.add_argument("--max-fixes", type=int, default=2)
    ap.add_argument("--lift-frac", type=float, default=0.55)
    ap.add_argument("--frame", default="robot")
    ap.add_argument("--all-layers", action="store_true")
    ap.add_argument("--fix-after", default="sleeve_right,side_left,side_right,half")
    ap.add_argument("--table-friction", type=float, default=None, help="tabletop friction (default 0.6; rubber mat ~1.2)")
    ap.add_argument("--traj", default="flat", choices=["flat", "gfold", "rpath"])
    ap.add_argument("--height-ratio", type=float, default=1.0)
    ap.add_argument("--carry-time", type=float, default=4.0)
    ap.add_argument("--bar-on", default="", help="fold lines that use the bar, e.g. side_left,side_right")
    ap.add_argument("--bar-width", type=float, default=0.0, help="wide bar fingertips of this length (m)")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--paired", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    if a.summary:
        summary()
    elif a.paired:
        paired(*a.paired)
    else:
        cfg = {"perceive": a.perceive, "variant": a.variant, "targets": a.targets, "inspect": a.inspect,
               "max_fixes": a.max_fixes, "lift_frac": a.lift_frac, "frame": a.frame,
               "all_layers": a.all_layers, "fix_after": tuple(a.fix_after.split(","))}
        if a.traj != "flat":
            cfg.update(traj=a.traj, height_ratio=a.height_ratio, carry_time=a.carry_time)
        if a.bar_width:
            cfg["bar_width"] = a.bar_width
            if a.bar_on:
                cfg["bar_on"] = tuple(a.bar_on.split(","))
        if a.table_friction is not None:
            cfg["table_friction"] = a.table_friction
        run(a.tag, a.trials, a.workers, cfg, a.start)
