"""Push recorded runs to the repo's `robot-runs` branch, so they can be reviewed off the robot.

    ros2 run stretch_fold push_runs                 # every run in ~/stretch_fold_runs not pushed yet
    ros2 run stretch_fold push_runs <run_dir> ...   # just these

fold_robot.launch.py runs this after every fold (push_runs:=false to skip). Runs go to their own
orphan branch, `robot-runs`, checked out as a git worktree at ~/.stretch_fold_runs_git, so pushing
them never touches or conflicts with the code branches. Each run is copied to runs/<run name>/
without bag/ (rosbags are large; the node already saves every image it used in captures/), and
files over MAX_FILE_MB are skipped (GitHub rejects files over 100 MB). A failed push (no network,
no credentials) is reported and retried by the next call; it never fails the fold run.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys

BRANCH = "robot-runs"
WORKTREE = pathlib.Path(os.environ.get("STRETCH_FOLD_RUNS_GIT", "~/.stretch_fold_runs_git")).expanduser()
MAX_FILE_MB = 50
SKIP_DIRS = {"bag"}


def git(*args, cwd, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=120)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip() or r.stdout.strip()}")
    return r


def repo_top() -> pathlib.Path:
    from stretch_fold import repo_root
    return pathlib.Path(git("rev-parse", "--show-toplevel", cwd=repo_root()).stdout.strip())


def ensure_worktree(repo: pathlib.Path) -> pathlib.Path:
    if (WORKTREE / ".git").exists():
        return WORKTREE
    git("worktree", "prune", cwd=repo)
    remote = git("ls-remote", "--heads", "origin", BRANCH, cwd=repo, check=False).stdout.strip()
    if remote:
        git("fetch", "origin", f"{BRANCH}:{BRANCH}", cwd=repo, check=False)
        git("worktree", "add", str(WORKTREE), BRANCH, cwd=repo)
    elif git("rev-parse", "--verify", "--quiet", BRANCH, cwd=repo, check=False).returncode == 0:
        git("worktree", "add", str(WORKTREE), BRANCH, cwd=repo)
    else:  # first run anywhere: an orphan branch holding only runs/ (works on git < 2.42, no --orphan)
        git("worktree", "add", "--detach", str(WORKTREE), cwd=repo)
        git("checkout", "--orphan", BRANCH, cwd=WORKTREE)
        git("rm", "-rf", "--quiet", ".", cwd=WORKTREE, check=False)
        (WORKTREE / "runs").mkdir(exist_ok=True)
        (WORKTREE / "runs" / ".gitkeep").touch()
        git("add", "runs/.gitkeep", cwd=WORKTREE)
        git("commit", "-m", "Start robot-runs: recorded fold runs (see stretch_fold/push_runs.py)", cwd=WORKTREE)
    return WORKTREE


def copy_run(src: pathlib.Path, dst: pathlib.Path) -> list[str]:
    skipped = []
    for f in src.rglob("*"):
        rel = f.relative_to(src)
        if not f.is_file() or rel.parts[0] in SKIP_DIRS:
            continue
        if f.stat().st_size > MAX_FILE_MB * 1e6:
            skipped.append(f"{rel} ({f.stat().st_size / 1e6:.0f} MB)")
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / rel)
    return skipped


def summary(run: pathlib.Path) -> str:
    import json
    try:
        r = json.loads((run / "run.json").read_text())
        res = r.get("outcome") or {}
        meta = r.get("meta") or {}
        bits = [res.get("status"), meta.get("shirt"), meta.get("notes")]
        return " | ".join(str(b) for b in bits if b)
    except Exception:  # noqa: BLE001
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run directories (default: all new ones in --runs-dir)")
    ap.add_argument("--runs-dir", default="~/stretch_fold_runs")
    ap.add_argument("--no-push", action="store_true", help="commit only")
    args = ap.parse_args(argv)
    try:
        repo = repo_top()
        wt = ensure_worktree(repo)
        dest_root = wt / "runs"
        dest_root.mkdir(exist_ok=True)
        if args.runs:
            runs = [pathlib.Path(r).expanduser().resolve() for r in args.runs]
        else:
            base = pathlib.Path(args.runs_dir).expanduser()
            runs = sorted(p for p in base.iterdir() if p.is_dir() and not (dest_root / p.name).exists()) if base.is_dir() else []
        added = []
        for run in runs:
            if not run.is_dir():
                print(f"[push_runs] not a directory: {run}")
                continue
            skipped = copy_run(run, dest_root / run.name)
            for s in skipped:
                print(f"[push_runs] {run.name}: skipped {s} (over {MAX_FILE_MB} MB)")
            added.append(run)
        if added:
            git("add", "runs", cwd=wt)
            if git("diff", "--cached", "--quiet", cwd=wt, check=False).returncode != 0:
                title = (f"Run {added[0].name}: {summary(added[0])}" if len(added) == 1
                         else f"{len(added)} runs: {added[0].name} .. {added[-1].name}")
                git("commit", "-m", title.rstrip(": "), cwd=wt)
        if args.no_push:
            print(f"[push_runs] committed {len(added)} run(s) to {BRANCH} (not pushed)")
            return 0
        if git("ls-remote", "--heads", "origin", BRANCH, cwd=wt, check=False).stdout.strip():
            git("pull", "--rebase", "origin", BRANCH, cwd=wt)  # another robot account may have pushed
        git("push", "-u", "origin", BRANCH, cwd=wt)
        print(f"[push_runs] pushed {len(added)} new run(s) to origin/{BRANCH}")
        return 0
    except Exception as e:  # noqa: BLE001  (never fail the fold run over this)
        print(f"[push_runs] NOT pushed: {e}\n[push_runs] runs are still in ~/stretch_fold_runs; "
              "rerun `ros2 run stretch_fold push_runs` once git can reach GitHub", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
