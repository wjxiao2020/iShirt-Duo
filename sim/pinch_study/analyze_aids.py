"""Aggregate res_aids.jsonl: hold rate (Wilson 95% CI) and mean lifted fraction per cell and per factor."""
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0, c - h), min(1, c + h))


CLEAN = {}  # tag -> held_clean (from the run itself or its deterministic "tv:" re-run)


def load(prefix=""):
    rows = []
    with open(os.path.join(HERE, "res_aids.jsonl")) as f:
        allr = [json.loads(l) for l in f if l.strip()]
    for r in allr:
        if "held_clean" in r:
            CLEAN[r["tag"][3:] if r["tag"].startswith("tv:") else r["tag"]] = r["held_clean"]
    for r in allr:
        if r["tag"].startswith(prefix) and ":" not in r["tag"][len(prefix):].split("|")[0]:
            rows.append(r)
    return rows


def table(rows, keys, label=None):
    g = collections.defaultdict(list)
    for r in rows:
        g[tuple(r["meta"][k] for k in keys)].append(r)
    out = []
    for k in sorted(g, key=lambda x: tuple(str(v) for v in x)):
        rs = g[k]
        n = len(rs)
        h = sum(bool(r.get("held")) for r in rs)
        lo, hi = wilson(h, n)
        fr = sum(r.get("frac_hold", 0) or 0 for r in rs) / n
        frh = [r.get("frac_hold", 0) for r in rs if r.get("held")]
        frh = sum(frh) / len(frh) if frh else float("nan")
        div = sum(not r.get("ok", True) for r in rs)
        cl = sum(bool(r.get("held")) and bool(CLEAN.get(r["tag"])) for r in rs)
        out.append((k, h, n, lo, hi, fr, frh, div, cl))
    print(f"\n| {' | '.join(keys)} | held/n | hold rate [95% CI] | no-tunnel holds | mean frac lifted | frac when held | diverged |")
    print("|" + "---|" * (len(keys) + 6))
    for k, h, n, lo, hi, fr, frh, div, cl in out:
        print(f"| {' | '.join(str(v) for v in k)} | {h}/{n} | {h / n:.2f} [{lo:.2f}-{hi:.2f}] | {cl}/{n} | {fr:.2f} | {frh:.2f} | {div} |")
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "main"
    rows = load()
    if which == "main":
        rows = [r for r in rows if r["meta"]["r"] == 1.0]
    elif which == "timing":
        rows = [r for r in rows if r["meta"]["F"] == 30 and r["meta"]["mu"] == 1.0]
    print(f"{len(rows)} runs")
    table(rows, ["tip", "approach", "surface"])
    for f in ["tip", "approach", "surface", "F", "mu", "pos", "r"]:
        table(rows, [f])
    for extra in (["tip", "approach", "surface", "pos"], ["tip", "approach", "surface", "F"], ["tip", "approach", "surface", "mu"]):
        if which == "full":
            table(rows, extra)
