"""Factorial robustness sweep for the three real-robot pinch aids (fingertip x approach x surface).

Each cell is run over a grid of perturbations (press force, friction scale, pinch position,
close/rise timing). Results append to res_aids.jsonl; tags already present are skipped, so the
sweep is resumable.  Usage:  python3 sweep_aids.py PLAN [--procs 3]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "res_aids.jsonl")

KP = 600.0
# 20 cm / n=14 cloth: same mesh spacing (1.5 cm) as the 30 cm/n=21 project cloth, 4x cheaper
BASE = {"strategy": "b", "size": 0.2, "n": 14, "t_settle": 0.6, "t_hold": 2.0,
        "pad_solimp": "0.99 0.9999 0.001", "wrist_kp": KP, "press_force": 100, "wrist_range": 0.12}
BASE30 = dict(BASE, size=0.3, n=21)
TIPS = ["box", "round", "nail_grip"]
APPROACHES = ["b", "c"]
SURFACES = ["table", "mat"]
PRESS = [10, 20, 30, 50]          # nominal N = wrist_kp * press_depth
MUS = [0.7, 1.0, 1.3]             # scales every friction coeff (cloth 0.49/0.7/0.91)
POSITIONS = ["interior", "edge"]


def make(tip, appr, surf, F, mu, pos, r=1.0, base=BASE, extra=None, prefix=""):
    depth = F / KP
    cfg = dict(base, strategy=appr, pad_tip=tip, surface=surf, press_depth=round(depth, 5),
               close_rise=round(r * depth, 5), mu_scale=mu, pinch_mode=pos)
    if extra:
        cfg.update(extra)
    tag = f"{prefix}{tip}|{appr}|{surf}|F{F}|mu{mu}|{pos}|r{r}"
    if extra:
        tag += "|" + ",".join(f"{k}={v}" for k, v in sorted(extra.items()))
    meta = dict(tip=tip, approach=appr, surface=surf, F=F, mu=mu, pos=pos, r=r)
    return tag, cfg, meta


def plan(name):
    jobs = []
    cells = [(t, a, s) for t in TIPS for a in APPROACHES for s in SURFACES]
    if name == "main":  # perturbation-major order so partial results cover every cell
        for F in PRESS:
            for mu in MUS:
                for pos in POSITIONS:
                    for t, a, s in cells:
                        jobs.append(make(t, a, s, F, mu, pos))
    elif name == "timing":  # rise during close: r = close_rise / press_depth
        for r in (0.5, 1.5):
            for pos in POSITIONS:
                for t, a, s in cells:
                    jobs.append(make(t, a, s, 30, 1.0, pos, r=r))
    elif name == "pilot":
        jobs = [make("box", "c", "table", 30, 1.0, "interior", prefix="pilot:"),
                make("nail_grip", "b", "mat", 30, 1.0, "edge", prefix="pilot:"),
                make("round", "b", "table", 30, 1.0, "interior", prefix="pilot:")]
    elif name == "verify":  # deterministic re-run of every hold recorded before the tunnelling metric
        with open(OUT) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        have = {r["tag"] for r in rows}
        for r in rows:
            if r.get("held") and "held_clean" not in r and not r["tag"].startswith(("tv:", "pilot:")) \
                    and "tv:" + r["tag"] not in have:
                jobs.append(("tv:" + r["tag"], r["cfg"], r["meta"]))
    elif name.startswith("custom:"):  # custom:<json list of [tip,appr,surf,F,mu,pos,r,extra,prefix]>
        for row in json.loads(name[7:]):
            t, a, s, F, mu, pos, r, extra, prefix = row
            base = BASE30 if prefix.startswith("30cm") else BASE
            jobs.append(make(t, a, s, F, mu, pos, r=r, base=base, extra=extra or None, prefix=prefix))
    else:
        raise SystemExit(f"unknown plan {name}")
    return jobs


def work(job):
    tag, cfg, meta = job
    import pinch
    try:
        res = pinch.run(cfg)
    except Exception as e:  # engine errors count as failures, not crashes
        res = dict(cfg=cfg, ok=False, held=False, fail=repr(e))
    res["tag"], res["meta"] = tag, meta
    return res


def main():
    name = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 3
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {json.loads(l)["tag"] for l in f if l.strip()}
    jobs = [j for j in plan(name) if j[0] not in done]
    print(f"{name}: {len(jobs)} jobs to run ({len(done)} tags already done)", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for i, res in enumerate(pool.imap_unordered(work, jobs)):
            with open(OUT, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"[{i + 1}/{len(jobs)}] {res['tag']} held={res.get('held')} "
                  f"frac={res.get('frac_hold', 0):.2f} F={res.get('press_N')} wall={res.get('wall_s')}", flush=True)


if __name__ == "__main__":
    main()
