"""run_stats: looks, lift goals and reversals, dead time from a synthetic events.jsonl."""

import json

import pytest

from stretch_fold import run_stats as RS


def _events():
    cmd = lambda t, dt, **j: {"t": t, "kind": "cmd", "joints": j, "dt": dt}
    return [
        {"t": 0.0, "kind": "run_start"},
        {"t": 1.0, "kind": "capture", "purpose": "perceive"},
        {"t": 10.0, "kind": "pick_place", "step": "1/6"},
        cmd(11.0, 1.0, joint_lift=0.30),  # starts at 10.0: no dead time before it
        cmd(12.5, 1.0, joint_lift=0.15),  # 0.5 s dead
        cmd(14.0, 1.0, joint_lift=0.25),  # 0.5 s dead
        cmd(25.0, 1.0, joint_lift=0.20),  # 10 s gap: a look, not dead time
        {"t": 20.0, "kind": "capture", "purpose": "verify"},
        {"t": 30.0, "kind": "pick_place", "step": "2/6"},
        cmd(31.0, 0.5, wrist_extension=0.2),
        {"t": 32.0, "kind": "retry", "step": "2/6"},
        {"t": 40.0, "kind": "run_end", "status": "SUCCESS"},
    ]


def test_counts(tmp_path):
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in _events()) + "\n{\"t\": 41")
    s = RS.stats(RS.load(tmp_path))
    assert s["duration_s"] == 40.0 and s["status"] == "SUCCESS" and s["pick_places"] == 2
    assert s["looks"] == 2 and s["looks_per_pick_place"] == 0.5
    assert s["lift_goals"] == 4 and s["lift_reversals"] == 2  # 0.30 down 0.15 up 0.25 down 0.20
    assert s["dead_s"] == pytest.approx(1.0) and s["long_gaps_s"] == pytest.approx(10.0 + 5.5)
    assert s["per_pick_place"][0] == {"step": "1/6", "lift_goals": 4, "lift_reversals": 2, "looks": 1}
    assert s["retries"]["step"] == 1


def test_small_moves_are_not_reversals():
    assert RS.lift_reversals([0.20, 0.201, 0.30]) == 0
    assert RS.lift_reversals([0.20, 0.30, 0.25, 0.35]) == 2
