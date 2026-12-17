"""Run recording: everything a fold run did, in a form the replay tool and the sim can reuse.

One directory per run:
    run.json        what was run (git commit, every node parameter, operator notes), when,
                    the outcome, and a label filled in afterwards (label_run)
    events.jsonl    one JSON object per line: commands, grasp checks, pick-places, verifies,
                    behaviour-tree steps; each has t (s since start) and kind
    captures/       every camera image the node used (capNNN.png) with its camera model and
                    pose at the image stamp (capNNN.json), so perception can be re-run exactly
    plan.json       written by the node (landmarks, plan, executed steps)
    bag/            optional rosbag2 recording (started by the launch file, not here)

Plain Python (numpy + cv2 only) so the replay tool runs without ROS.
"""

from __future__ import annotations

import datetime as _dt
import json
import pathlib
import socket
import subprocess
import threading
import time

import numpy as np

SCHEMA = 1


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    return x


def git_info(root) -> dict:
    """Commit and dirty state of the repo at `root` (only if `root` is that repo's top level)."""
    root = pathlib.Path(root)
    try:
        run = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True,
                                        timeout=5).stdout.strip()
        top = run("rev-parse", "--show-toplevel")
        if not top or pathlib.Path(top).resolve() != root.resolve():
            return {}
        return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except Exception:  # noqa: BLE001  (no git on the machine is fine)
        return {}


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


class RunLog:
    """Thread-safe writer for one run directory (the fold node calls it from worker threads)."""

    def __init__(self, out_dir):
        """Starts a fresh record in out_dir (a new directory per run: recording.new_run_dir)."""
        self.dir = pathlib.Path(out_dir)
        cap = self.dir / "captures"
        cap.mkdir(parents=True, exist_ok=True)
        for f in list(cap.glob("cap*.png")) + list(cap.glob("cap*.json")):
            f.unlink()
        self.t0 = time.time()
        self._lock = threading.Lock()
        self._n_cap = 0
        self._events = open(self.dir / "events.jsonl", "w", buffering=1)

    # ---- run.json
    def _read(self) -> dict:
        p = self.dir / "run.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def _write(self, doc):
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(_jsonable(doc), indent=1))
        tmp.replace(self.dir / "run.json")

    def start(self, params: dict, meta: dict | None = None, repo_root=None):
        doc = {"schema": SCHEMA, "run_id": self.dir.name, "started": now_iso(), "host": socket.gethostname(),
               "git": git_info(repo_root) if repo_root else {}, "meta": meta or {}, "params": params,
               "outcome": None, "label": {"success": None, "notes": ""}}
        with self._lock:
            self._write(doc)
        self.event("run_start")

    def finish(self, outcome: dict):
        with self._lock:
            doc = self._read()
            doc["ended"] = now_iso()
            doc["wall_s"] = round(time.time() - self.t0, 1)
            doc["outcome"] = outcome
            self._write(doc)
        self.event("run_end", **outcome)

    def update(self, **fields):
        with self._lock:
            doc = self._read()
            doc.update(fields)
            self._write(doc)

    # ---- events.jsonl
    def event(self, kind: str, **data):
        rec = {"t": round(time.time() - self.t0, 3), "kind": kind, **_jsonable(data)}
        with self._lock:
            self._events.write(json.dumps(rec) + "\n")

    # ---- captures/
    def capture(self, rgb, K, R, t, depth=None, **info) -> str:
        """Save one camera image with its intrinsics K and pose (R, t: camera -> plan frame).
        depth (metres, aligned to rgb, optional) is saved as capNNN_depth.png (uint16 mm, 0 = none)
        so depth-based segmentation can be re-run offline."""
        import cv2

        with self._lock:
            self._n_cap += 1
            name = f"cap{self._n_cap:03d}"
        cv2.imwrite(str(self.dir / "captures" / f"{name}.png"), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
        if depth is not None:
            mm = np.nan_to_num(np.asarray(depth, float) * 1000.0, nan=0.0)
            cv2.imwrite(str(self.dir / "captures" / f"{name}_depth.png"), np.clip(mm, 0, 65535).astype(np.uint16))
            info["depth"] = f"{name}_depth.png"
        meta = {"K": K, "R": R, "t": t, "shape": list(np.asarray(rgb).shape), **info}
        (self.dir / "captures" / f"{name}.json").write_text(json.dumps(_jsonable(meta)))
        self.event("capture", name=name, **{k: v for k, v in info.items() if k in ("obs", "look", "purpose")})
        return name

    def close(self):
        with self._lock:
            self._events.close()


# ---- reading a run back (replay, tests)
def read_events(run_dir) -> list[dict]:
    p = pathlib.Path(run_dir) / "events.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def read_captures(run_dir) -> list[dict]:
    """[{name, rgb, K, R, t, obs, look, purpose, depth_m (if saved), ...}] in capture order."""
    import cv2

    out = []
    for js in sorted((pathlib.Path(run_dir) / "captures").glob("cap*.json")):
        meta = json.loads(js.read_text())
        bgr = cv2.imread(str(js.with_suffix(".png")))
        rec = {"name": js.stem, "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
               **{k: np.asarray(v, float) if k in ("K", "R", "t") else v for k, v in meta.items()}}
        if meta.get("depth"):  # uint16 mm, 0 = no reading -> metres, nan
            mm = cv2.imread(str(js.parent / meta["depth"]), cv2.IMREAD_UNCHANGED)
            rec["depth_m"] = None if mm is None else np.where(mm > 0, mm * 0.001, np.nan)
        out.append(rec)
    return out


def label_main():
    """ros2 run stretch_fold label_run <run_dir> --success yes|no [--notes ...] [--photo PATH]

    Record the human judgement of a run in its run.json (the pre-registered success label)."""
    import argparse
    import shutil

    ap = argparse.ArgumentParser(description="Label a recorded fold run")
    ap.add_argument("run_dir")
    ap.add_argument("--success", choices=["yes", "no"], required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--photo", default=None, help="overhead photo of the result; copied into the run directory")
    a = ap.parse_args()
    run = pathlib.Path(a.run_dir)
    p = run / "run.json"
    if not p.exists():
        raise SystemExit(f"{p} not found")
    doc = json.loads(p.read_text())
    label = {"success": a.success == "yes", "notes": a.notes, "labelled": now_iso()}
    if a.photo:
        dst = run / ("result_photo" + pathlib.Path(a.photo).suffix.lower())
        shutil.copyfile(a.photo, dst)
        label["photo"] = dst.name
    doc["label"] = label
    p.write_text(json.dumps(doc, indent=1))
    print(f"labelled {run.name}: success={label['success']}")
