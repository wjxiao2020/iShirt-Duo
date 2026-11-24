# iShirt-Duo: agent notes

Setup, sim and robot launch commands are in [README.md](README.md).

## On the robot: every run goes to git

The team reviews real-robot runs off the robot, from the `robot-runs` branch, and nobody else can reach the
robot between lab sessions. You are on the robot when `~/stretch_fold_runs/` exists (only
`fold_robot.launch.py` writes there).

1. **Session start.** A SessionStart hook (`.claude/settings.json`) runs `push_runs` and prints its result.
   Read that output: `pushed N new run(s)` is green; `NOT pushed` means fix it now (step 3), before any robot work.
2. **After every fold run**, the launch prints a `[push_runs]` line. Confirm it says `pushed`. Push a run again
   after editing its `run.json` (outcome, notes): `ros2 run stretch_fold push_runs ~/stretch_fold_runs/<run>`.
3. **When a push fails**, the cause is almost always git credentials or network. Check
   `git -C ~/.stretch_fold_runs_git push origin robot-runs` directly, fix it with the humans in the room
   (they hold the token), then rerun `ros2 run stretch_fold push_runs` with no arguments; it picks up every
   run not yet on the branch.
4. **Before the session ends**, every directory in `~/stretch_fold_runs/` has a matching `runs/<name>/` on
   `origin/robot-runs`:
   `git -C ~/.stretch_fold_runs_git fetch -q origin && git -C ~/.stretch_fold_runs_git ls-tree --name-only origin/robot-runs runs/`.
   Say plainly which runs, if any, are still unpushed.

`bag/` rosbags stay on the robot by design (too large for git); everything else in a run is pushed.
Code changes made on the robot go to a code branch through the normal commit flow, never to `robot-runs`.
