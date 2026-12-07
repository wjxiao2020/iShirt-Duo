# robot-clean: remaining work

The branch so far (`fc49185`..`711b374`) contains:

- the driver-state gate;
- the floor-triangle-only cleanup, with the sim removed;
- the split of `fold_node.py` into modules.

Behaviour is unchanged from `main` (a62fdca). The problems listed below are still open.

Each item below is meant to be **one commit with its own unit test**. Run the tests before every commit:

```bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest src/stretch_fold/test -q -p no:cacheprovider
```

(The pytest anyio plugin crashes on this machine, hence the two flags.)

## What the run logs show (baseline run `20261207-171307`, ~586 s for 6 folds)

- **Time spent on looks.** Head looks take 28% of the run time. There are two looks per step, each 15–18 s:
  - Verify looks from x=0;
  - then a pre-grasp look is taken at the grasp's x.
- **Dead time and slow registration.**
  - About 0.6 s of dead time follows each of the ~1,900 goals.
  - Registration takes 4–7 s of CPU each time, about 50 s per run.
- **Lift trips.** There are about 14 lift commands per step: 0.19 → 0.343 → 0.20 → 0.343 between folds.
- **The 90° grasp.** `joint_wrist_yaw`/`roll` are hard-coded to 0, so the jaw direction follows the base heading. After the drive around the shirt, the hem grasps close *along* the edge.
- **Pose after stance moves.** Gyro dead reckoning leaves the model 10–43 cm off. The pre-grasp realign is capped at ±8°.
- **Reach margins are inconsistent.**
  - The margin is +2 cm in planning, +1 cm in the check and −1 cm at execution.
  - Clipping happens silently.
  - Reach is tested 3 cm above the real grasp height.
  - The retract-contact zone below an extension of ~4.5 cm is not modelled.
- **Clearance is only advisory.** `base_cloth_clearance` only warns, so stances sit at the minimum standoff of 0.2615 m.

## F1. Jaws close across the edge on every step  (`geometry.py`, `arm.py`, `steps.py`, `cameras.py`)

**Plan side.** `plan_triangle` gives each step a `close_dir`: a unit vector in the plan frame along which the jaws close, normal to the edge at the anchor.

| Step | `close_dir` |
|---|---|
| Sleeves (1–2) | Along the sleeve axis `0.5*(armpit+shoulder) - cuff` |
| Hem corners (3–4) | The corner bisector, ±u + v (into the cloth) |
| Tip (5) | v |
| Left edge (6) | u |

**Turn the jaws with `joint_wrist_roll`, not yaw.**

- With the wrist pointing down, the roll axis is vertical through the grasp centre, so the gantry offsets don't change.
- Add `ArmMixin.roll` as state. Every wrist goal that sends a literal `joint_wrist_roll: 0.0` sends `self.roll` instead. These are in `arm.py`: `move_to`, `turn_wrist`, `work_pose`, and the glide goals.
- `jaw_roll(close_dir)` converts `close_dir` to the base frame, applies the roll-0 jaw angle and the roll sign (both measured, see below), and wraps the result to (−90°, 90°]. The jaws are symmetric.

**Start-up check (in `calibrate`/`work_pose`).**

- Roll to 0 and ±90°.
- Read the finger frames from TF. This gives the jaw direction at roll 0 and the roll sign.
- Read the grasp centre. If it moves more than 5 mm, warn and keep roll 0: there's no yaw fallback yet.

**Forward pitch (`reach_pitch` −1.05) hazard.**

- At this pitch the gripper axis is 30° off vertical.
- Rolled 90°, one open fingertip sits about `spread*sin(30°)` ≈ 5 cm lower than the other. It touches the floor first, and the guarded descent stops there.
- Limit |roll| at a forward pitch to a parameter (e.g. `jaw_roll_max_forward` = 20°) and log the shortfall. A full roll is allowed only with the wrist pointing down. The other option is to have reach prefer pitch-down for steps needing a large roll.

**When to set it.**

- Set the roll at hover in `pick_place`, before the descent.
- Hold it through the carry and the release.
- Reset it to 0 (and `self.roll = 0`) in the look moves: `cameras.py` `aim_head`/`after_look`, and `stance.py:368`.

**Test.** For each triangle step at the front, bottom and side stance headings, `close_dir` must be across the edge and the roll must be inside (−90°, 90°]. Use a fake IO to assert that the roll is sent before the descent and reset before looks.

## F2. Base pose after stance moves  (`heading.py`, `stance.py`, `driver.py`, `registration.py`)

This builds on a62fdca (look after long legs, measure the stance on arrival) and `refind.py`. Don't duplicate them.

- Dead reckoning uses odometry for translation and the gyro only for the heading change. The camera agreed with odometry x to within 2 cm, while gyro dead reckoning was 41 cm off.
- Integrate the IMU with the real dt instead of dropping gaps over 0.2 s.
- Run registration in a worker thread, so the executor keeps serving the IMU.
- After any base move, register with ±20°. The pre-grasp realign stays at ±8°, but a result on the search edge triggers a wider re-run instead of being rejected.
- Make registration coarse-to-fine: a half-resolution sweep, then a local refine. Target: < 1 s, down from 4–7 s.
- Test: a synthetic model offset of 30 cm / 15° is recovered, and a result on the search edge leads to a wider re-run.

## F3. One reach model  (`reach.py`, `arm.py`)

- Use a single margin, 3 cm inside the limits, for planning, CheckReach and execution.
- Set the minimum extension to 0.045 m (the retract-contact zone). Place points like step 6/6's 0.177 m are then planned out.
- Test reach at the real grasp height and pitch, including the lift's low limit.
- `move_to`/`glide_plan` raise `Unreachable` instead of clipping (today they clip after a ±1 cm tolerance).
- Re-check reach after the realign and snap. If the point has left the band, slide the base along its drive axis before PickPlace, not inside it.
- Tests: the existing `test_reach.py`/`test_plan_reach.py` cases, a clip → raise case, and a minimum-extension case.

## F4. Clearance as a hard constraint  (`stance.py`, `perception.py`)

- `blob_min_frac` 0.02 (the cable blob that caused the "move the shirt 17 cm away" errors) is already on main. Confirm it is in `perception.segment_floor`.
- Stance choice requires `base_cloth_clearance` (0.08 m) along the whole route and at the side and bottom stances. This includes base drives during carries. If reach then fails, step out within the reach budget; failing that, stop with one actionable message.
- The `side_standoff` default must be ≥ `side_standoff_min`.
- Place goals stay at least half the base width + the clearance away from the base centre.
- Tests: the spurious blob, standoff selection, and a place goal near the base.

## F5. One look per step, no wasted lift trips  (`steps.py`, `cameras.py`, `arm.py`, `tree.py`)

- Verify looks **from the next step's look pose** (it drives there first), and that frame becomes the next pre-grasp look. The separate pre-grasp look runs only if the base has moved since.
  - `test_second_sleeve`'s fake currently documents the double look; update it.
- FinalInspect reuses the last Verify frame.
- `after_look` doesn't turn the wrist down when the next action is a look.
- After the release, go straight from the place height to the look height, with no hover.
- Fold `pickup_lift` into the first glide segment.
- Turn the wrist down at look height once the arm is extended past the base, instead of raising to `clear_lift`. `RM.clear_lift` becomes a function of extension.
- Test: count looks and lift reversals with a fake IO for one triangle step. Target: 1 look and ≤ 6 lift goals.

## F6. Less dead time  (`driver.py`, `arm.py`, `grasp_check.py`)

- Settle on the goal result plus one still sample, instead of 3 × 0.1 s. Keep the re-send when a goal ends off target.
- Drive the base *before* extending the arm, so the base runs at 0.15 m/s instead of 0.08.
- `move_to` tolerance: from 3–4 mm to 8 mm, with ≤ 1 correction. The head camera is only good to about 2 cm.
- Grasp check: take the empty-gripper reference at hover with the gripper open, with no extra close/open (~5 s per grasp).
- Chunked lift: set `clear_lift` before the first raise. CalibrateReach should drop from 7.5 s to about 3 s.

## Small cleanups

- Lint carried over from main:
  - `arm.py` `glide_to` has an f-string without placeholders;
  - `stance.py` has unused `yaw`/`io`/`res` locals;
  - `heading.py` may have an unused `geometry as G` import.
- `geometry.py` still has a stale "rectangle fold" section comment, and `plan_triangle` comments mention `edge_correct` and `skip_unreachable`, which are both gone.
- Plan item, not done: one `FoldConfig` dataclass for the robot defaults, declared as ROS params in a loop. Today the defaults are on `FoldNode.declare_parameter` and the launch keeps a `TUNABLE` list.

## Docs

- RUNBOOK: the new defaults, the collar toward the robot, no edge check.
- CLAUDE.md: add the module map (it's in the `711b374` commit message).

## Verification

1. Unit tests pass at every commit (command above).
2. Smoke test: start `fold_node` with `ROS_DOMAIN_ID=77` and no robot. It should declare the params and build the tree: PositionMode, AnchorHere, CalibrateGripper, CalibrateReach, RetryPerceive, Plan, ExpandPlan, Folds, RetryFinalInspect.
3. `stretch_fold/run_stats.py` (new): reads `events.jsonl` and reports per run:
   - duration;
   - looks per step;
   - lift reversals;
   - dead time;
   - retries.

   Baseline: `20261207-171307`.
4. Offline: `ros2 run stretch_fold replay <run>` on the 12-04 and 12-07 runs. Check that:
   - the cable-blob runs 164945 and 165538 now plan;
   - every step has a jaw roll across its edge;
   - no planned point is outside the reach band or inside the clearance.
5. On the robot, only with the humans present, hand on the run-stop:
   - Never switch branches in the live `~/Desktop/iShirt-Duo` checkout. Use the `~/Desktop/iShirt-Duo-clean` worktree and its own overlay.
   - Targets: ≤ 300 s, 1 look per step, the edge between the finger pads in the gripper-camera images on all six steps, and no CheckReach or Reposition aborts.
   - Confirm that each `[push_runs]` line says pushed. At the end of the session, check `ls-tree origin/robot-runs runs/` (see CLAUDE.md).
