# robot-clean: remaining work

F1-F6, the cleanups, the docs and offline verification 1-4 are done (`331c3cb`..`9bed3ac`, one commit each,
each with its unit tests). What is left needs the robot.

Tests (182, ~12 s):

```bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest src/stretch_fold/test -q -p no:cacheprovider
```

Off the robot they run in a `ros:humble-ros-base` container with `python3-pytest python3-opencv python3-scipy
ros-humble-py-trees-ros ros-humble-cv-bridge ros-humble-tf2-ros ros-humble-control-msgs ros-humble-nav-msgs`.

## Done, offline

| Item | Commit | Result |
|---|---|---|
| F1 jaws across the edge | `331c3cb` | `close_dir` per step; wrist roll at hover; start-up jaw check in CalibrateReach; ±20° limit at the forward pitch |
| F2 pose after stance moves | `87597d7` | Odometry position + gyro heading; IMU integrated across gaps; registration ~6x faster (0.1 s), wide re-run on the search edge, ±20° after base moves |
| F3 one reach model | `e789796` | 3 cm margin, `EXT_MIN` 0.045, reach at grasp height, no clipping in moves |
| F4 clearance hard | `8f625cc`, `f85fbbc` | Front, stance and route clearance stop with one message; `base_keepout` for grasp/place points; `side_standoff` 0.28 |
| F5 one look per step | `c71d32b` | Verify looks from the next grasp's pose; FinalInspect reuses it; 5 lift goals per step on a fake robot (from ~12) |
| F6 dead time | `2ac9c71` | One still sample; base before arm; 8 mm / 1 correction; grasp-check reference at hover; CalibrateReach without the top |
| Cleanups | `4b97929`, `c98684d` | pyflakes-clean; `config.FoldConfig` |
| Docs | `9bed3ac` | RUNBOOK, README, CLAUDE.md module map |
| Verification 2 (smoke) | — | `fold_node` with `ROS_DOMAIN_ID=77`, no robot: 64 params declared, tree PositionMode … RetryFinalInspect |
| Verification 3 | `83d5bbe` | `run_stats`; baseline 20261207-171307: 586 s, 2.5 looks / pick-place, 0.63 s dead / goal, 12-20 lift goals / step |
| Verification 4 | `f85fbbc` | `replay` plan check: every 12-07 run with a Perceive look plans, cable-blob runs 164945 / 165538 included (after a 5 / 9 cm approach); rolls in (−90°, 90°]; all points in reach and off the base; stance clear |

## Robot session (verification 5)

Only with the humans present, hand on the run-stop. Never switch branches in the live `~/Desktop/iShirt-Duo` checkout:
use the `~/Desktop/iShirt-Duo-clean` worktree and its own overlay. Targets: ≤ 300 s, 1 look per step, the edge between
the finger pads in the gripper-camera images on all six steps, no CheckReach or Reposition aborts. Confirm each
`[push_runs]` line says pushed, and check `ls-tree origin/robot-runs runs/` at the end (CLAUDE.md). Afterwards run
`run_stats` on the new runs against the baseline.

New motion nobody has seen on the robot yet. Watch these first, one at a time:

1. **CalibrateReach**: the wrist turns down at lift 0.50 (`CLEAR_LIFT_START`), not at the top, from wherever the
   arm starts. Then the jaw check: roll 0, +90°, −90°, 0. Read the `wrist roll:` log line: the jaw angle at roll 0
   and the roll sign. If it says the check failed, the fold runs with roll 0, as before.
2. **after_look** (after every look on the floor): wrist out (yaw 0) at the look height, arm out to `ext_past_base`,
   wrist down there, grasp centre ~6 cm over the floor beside the base. The yaw-0 swing happens over the base top at
   the look pose's height. Check it clears the lift carriage and the base.
3. **aim_head after a release**: up to the look height, wrist up (pitch 0, yaw 0), pull in, then yaw out of view.
   Retract and yaw are separate goals (run 144617).
4. **Rolled grasps**: the hem corners at ±45°, the tip at 90° from beyond the hem. A forward-pitch grasp is held to ±20°.
5. **Grasp check (only if turned on)**: CalibrateGripper now also takes closed and open gripper-camera frames in the
   air for the finger mask (`finger_pixels` event). Check that the held/empty decisions still match the
   gripper-camera images.

## Left open

- **12-04 runs don't perceive with today's code** (template fit 0.14-0.47 against 0.77-0.81 during those runs;
  masks a fifth the size). This was already true at `1dd6cf1`, before this work. They are `fold_style:=rectangle`
  runs of a cream tee, so the floor segmentation has likely changed since then. 20261204-120004 also crashes in
  `perception` (`cv2.convexityDefects`: self-intersecting contour). Worth a look before trusting replay on old runs.
- **F3 "slide the base along its drive axis"**: the base drives along its x and the arm reaches along its −y, so a
  base slide can't bring a point back into the extension band. do_step re-checks reach after the realign and snap
  and slides the *grasp* toward the base (`slide_into_reach`); nothing else was added.
- **F2 "registration in a worker thread"**: it already ran in the behaviour tree's worker thread. The IMU gaps came
  from the GIL held through the slow search; the fix is the faster search plus integrating across gaps.
- **Glides don't send the wrist roll**: they don't command the wrist at all, so the roll set at hover holds.
