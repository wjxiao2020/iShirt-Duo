"""Where a recorded run's time went, from its events.jsonl (no ROS).

    ros2 run stretch_fold run_stats <run_dir> [<run_dir> ...] [--json]
    (or: PYTHONPATH=ros2_ws/src/stretch_fold python3 -m stretch_fold.run_stats <run_dir>)

Per run: duration and result; pick-places; head looks (captures) per pick-place and by purpose;
lift goals and lift reversals (the commanded lift changing direction), per pick-place too; dead
time between driver goals (from one goal's result to the next goal: settling, re-sends, short
computations; gaps over LONG_GAP_S are counted apart as perception / registration / planning);
time per behaviour-tree node; retries (step retries, stale-contact re-sends, grasp failures,
timeouts). Baseline: 20261207-171307 (586 s for six folds).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

LONG_GAP_S = 3.0  # s: a gap between goals longer than this is work (a look, registration), not dead time

LIFT_EPS = 0.002  # m: lift moves smaller than this are not a direction


def load(path):
    p = pathlib.Path(path)
    p = p / "events.jsonl" if p.is_dir() else p
    events = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:  # a run killed mid-write
                pass
    return events


def lift_reversals(lifts, q0=None):
    """Direction changes in a sequence of lift targets (moves under LIFT_EPS ignored)."""
    seq = ([q0] if q0 is not None else []) + list(lifts)
    signs = [1 if b > a else -1 for a, b in zip(seq[:-1], seq[1:]) if abs(b - a) >= LIFT_EPS]
    return sum(1 for a, b in zip(signs[:-1], signs[1:]) if a != b)


def stats(events):
    cmds = [e for e in events if e.get("kind") == "cmd"]
    end = next((e for e in events if e.get("kind") == "run_end"), None)
    duration = float(end["t"] if end else (events[-1]["t"] if events else 0.0))
    picks = [e for e in events if e.get("kind") == "pick_place"]
    caps = [e for e in events if e.get("kind") == "capture"]
    by_purpose = collections.Counter(e.get("purpose", "?") for e in caps)
    after_perceive = sum(n for p, n in by_purpose.items() if p != "perceive")

    # Dead time: from each goal's result to the next goal's start (cmd t is logged at the result).
    gaps = []
    for a, b in zip(cmds[:-1], cmds[1:]):
        gaps.append(max(0.0, (b["t"] - float(b.get("dt") or 0.0)) - a["t"]))
    short = [g for g in gaps if g <= LONG_GAP_S]
    in_goals = sum(float(e.get("dt") or 0.0) for e in cmds)

    lifts = [(e["t"], float(e["joints"]["joint_lift"])) for e in cmds if "joint_lift" in e.get("joints", {})]
    per_pick = []
    bounds = [e["t"] for e in picks] + [duration + 1.0]
    for i, pk in enumerate(picks):
        seg = [z for t, z in lifts if bounds[i] <= t < bounds[i + 1]]
        per_pick.append({"step": pk.get("step"), "lift_goals": len(seg), "lift_reversals": lift_reversals(seg),
                         "looks": sum(1 for c in caps if bounds[i] <= c["t"] < bounds[i + 1])})

    nodes = collections.defaultdict(float)
    started = {}
    for e in events:
        if e.get("kind") != "bt":
            continue
        if e.get("phase") == "start":
            started[e["node"]] = e["t"]
        elif e["node"] in started:
            nodes[e["node"]] += e["t"] - started.pop(e["node"])

    kinds = collections.Counter(e.get("kind") for e in events)
    return {
        "duration_s": round(duration, 1),
        "status": end.get("status") if end else None,
        "pick_places": len(picks),
        "looks": len(caps),
        "looks_by_purpose": dict(by_purpose),
        "looks_per_pick_place": round(after_perceive / len(picks), 2) if picks else None,
        "goals": len(cmds),
        "in_goals_s": round(in_goals, 1),
        "dead_s": round(sum(short), 1),
        "dead_per_goal_s": round(sum(short) / len(short), 2) if short else None,
        "long_gaps_s": round(sum(g for g in gaps if g > LONG_GAP_S), 1),
        "lift_goals": len(lifts),
        "lift_reversals": lift_reversals([z for _, z in lifts]),
        "per_pick_place": per_pick,
        "node_s": {k: round(v, 1) for k, v in sorted(nodes.items(), key=lambda kv: -kv[1])},
        "retries": {"step": kinds.get("retry", 0), "contact": kinds.get("contact_retry", 0),
                    "grasp_failures": kinds.get("grasp_failure", 0),
                    "timeouts": kinds.get("base_timeout", 0) + kinds.get("glide_timeout", 0)},
    }


def report(name, s):
    lines = [f"{name}: {s['duration_s']:.0f} s, {s['status'] or 'no run_end'}, {s['pick_places']} pick-places",
             f"  looks {s['looks']} ({', '.join(f'{k} {v}' for k, v in s['looks_by_purpose'].items())}), "
             f"{s['looks_per_pick_place']} per pick-place after Perceive",
             f"  goals {s['goals']}: {s['in_goals_s']:.0f} s moving, dead time {s['dead_s']:.0f} s "
             f"({s['dead_per_goal_s']} s a goal), {s['long_gaps_s']:.0f} s in gaps over {LONG_GAP_S:.0f} s",
             f"  lift goals {s['lift_goals']}, reversals {s['lift_reversals']}",
             "  retries: " + ", ".join(f"{k} {v}" for k, v in s["retries"].items())]
    for p in s["per_pick_place"]:
        lines.append(f"    {p['step']}: {p['lift_goals']} lift goals, {p['lift_reversals']} reversals, {p['looks']} looks")
    lines.append("  time per node: " + ", ".join(f"{k} {v:.0f}" for k, v in list(s["node_s"].items())[:8]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="run directories (or events.jsonl files)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of the summary")
    a = ap.parse_args(argv)
    out = {}
    for r in a.runs:
        name = pathlib.Path(r).resolve().name
        name = pathlib.Path(r).resolve().parent.name if name == "events.jsonl" else name
        out[name] = stats(load(r))
    if a.json:
        print(json.dumps(out, indent=1))
    else:
        print("\n\n".join(report(n, s) for n, s in out.items()))


if __name__ == "__main__":
    main()
