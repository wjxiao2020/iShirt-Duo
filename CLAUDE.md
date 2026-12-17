# iShirt-Duo: agent notes

Setup and robot launch commands are in [README.md](README.md), the lab-session checklist in [RUNBOOK.md](RUNBOOK.md).

## Module map (`ros2_ws/src/stretch_fold/stretch_fold/`)

| Module | What it holds |
|---|---|
| `fold_node.py` | The node and its entry point: declares the parameters, builds the tree, records the run |
| `config.py` | `FoldConfig`: every parameter, its default and which ones the launch file takes |
| `tree.py` | `Job` (a blocking behaviour in a worker thread) and the behaviour tree |
| `robot_io.py` | `StretchIO` = `DriverMixin` + `ArmMixin` + `CameraMixin`, wired to the topics |
| `driver.py` | Goals, settling, driver state, TF / plan frame, gripper and base moves, base gyro |
| `arm.py` | Gantry moves of the grasp centre at a wrist pitch, glides, guarded descents, the reach model, wrist roll |
| `cameras.py` | Head looks and captures, gripper-camera depth |
| `errors.py` | `MotionError`, `Unreachable`, `Contact`, `GraspMiss` |
| `task.py` | `FoldTask` = the mixins below, its state, plan and run record |
| `looks.py` | observe (floor mask), the front look, perceive (landmarks), which look a step needs |
| `reach.py` | Wrist pitch per step, the reach spans, the plan's reach check, CheckReach, CalibrateReach |
| `stance.py` | Approach, base-to-cloth clearance, Reposition and its route |
| `heading.py` | Gyro turns and dead reckoning (odometry position, gyro heading) for stance moves |
| `registration.py` | Lining the fold model up with a look |
| `steps.py` | One pick-place step and Verify |
| `grasp_check.py` | The post-lift grasp check |
| `geometry.py`, `perception.py`, `refind.py`, `grasp_vision.py`, `robot_model.py` | ROS-free planning, perception and models |
| `runlog.py`, `recording.py`, `push_runs.py`, `replay.py`, `run_stats.py`, `view.py`, `viewer.py` | Run records and offline tools |

Only `driver.py`, `cameras.py`, `robot_io.py`, `fold_node.py` and `viewer.py` import ROS; the behaviour modules don't, so the
task tests run without a robot. Tests (`ros2_ws/src/stretch_fold/test`) import from the defining modules.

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
