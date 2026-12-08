# Floor fold runbook

Triangle fold of a shirt on the floor with the real Stretch. Top to bottom; note every failure in section 7.

## 1. Preflight
- [ ] **Battery charged**, or charger plugged in SUPPLY mode with the cable clear of the base's path.
      Low battery shows up as lift timeouts and run-stop trips on every move.
- [ ] Someone holds the run-stop all session.
- [ ] Floor clear: ~1 m out on the arm side, 0.7 m along the base each way, and the way around the shirt: ~0.7 m past
      its end ahead of the robot and ~0.6 m beyond its hem (after the sleeves the robot drives forward past the
      shirt, down past it and along its hem). No cables there: the robot's trail behind it, so it goes round the front.
- [ ] Shirt flat, face up, **collar toward the robot**, sleeves out flat. Nearest edge **at least ~8 cm clear of the
      base's side** (`base_cloth_clearance`, a hard limit: the robot stops before moving and says how far to move it),
      hem as close as that allows. Too far out is fine: the robot drives toward it, just enough.

## 2. Code (branch `robot-clean`, in its own worktree)
Never switch branches in the live `~/Desktop/iShirt-Duo` checkout: `robot-clean` lives in the worktree
`~/Desktop/iShirt-Duo-clean`, with its own build. Use a fresh terminal (not one that sourced another workspace).
```bash
git -C ~/Desktop/iShirt-Duo fetch origin
git -C ~/Desktop/iShirt-Duo worktree add ~/Desktop/iShirt-Duo-clean robot-clean   # first time only
cd ~/Desktop/iShirt-Duo-clean && git pull && git log -1 --oneline
cd ros2_ws && rosdep install --from-paths src --ignore-src -y --skip-keys "stretch_description"
colcon build --symlink-install && source install/setup.bash
ros2 pkg prefix stretch_fold          # must print .../iShirt-Duo-clean/ros2_ws/install/stretch_fold
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest src/stretch_fold/test -q -p no:cacheprovider   # all pass, ~15 s
```

## 3. Robot checks (once per power-on, before the driver)
```bash
stretch_system_check.py    # no red in Actuators or Battery; red/yellow battery = charge first
stretch_robot_home.py      # "robot in use": stretch_free_robot_process.py, then home again
```

## 4. Driver and camera (separate terminals that stay open; `source ~/Desktop/iShirt-Duo-clean/ros2_ws/install/setup.bash` in each)
```bash
ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True   # terminal 1
ros2 launch stretch_core d435i_high_resolution.launch.py                                   # terminal 2
```
Don't start the gripper camera; the fold launch does that.

## 5. Fold (terminal 3, sourced as above, hand on the run-stop)
```bash
ros2 launch stretch_fold fold_robot.launch.py shirt:="white tee" surface:="lab floor" operator:=sean notes:="..."
```
Order (the triangle fold, six steps): left sleeve over, right sleeve over, from where it parks; then `Reposition`
(drives forward past the shirt, turns, down past it, turns again along the hem, looking on the way and on arrival;
hand on the run-stop), and from beyond the hem: left and right hem corners up to the centre (the bottom becomes a
triangle; both required), the tip up to 3 cm past the collar, then the left edge all the way onto the right. Steps
the arm does not reach from beyond the hem move on to the shirt's side first (`Reposition2`).
Sleeves are gripped at the middle of the cuff. "Left" = the end toward the robot's back.

The defaults are the floor setup (`config.FoldConfig`), so pass nothing else. What to expect from them:
- **Start-up** (`CalibrateReach`): the wrist turns down at ~0.5 m lift, rolls to +-90° and back (the jaw check), then
  pitches forward and back. Keep hands off the gripper.
- **Jaws across the edge**: before each grasp the wrist rolls so the fingers close across the cloth's edge (sleeve
  axis, hem-corner bisector, ...). A failed jaw check at start-up logs a warning and grasps with roll 0, as before.
- **One look per step**: Verify looks from where the next grasp is and that look is reused for it. After a release
  the arm goes straight up to the look height; after a look the wrist turns down just past the base's side, ~6 cm
  over the floor. Keep feet clear of the base's arm side.
- **Base slip**: plain drives on carpet slip (6-9 cm on the 0.4 m drive after the first sleeve, runs 12-08). Verify
  lines the shirt model up with its look and logs `the shirt is N cm behind/ahead of where the robot thought (base
  slip ...)`; the fold score is taken after that. Slip of more than ~10 cm is worth noting in the run's label.
- **Clearance is a hard limit**: if the base would pass the cloth closer than 8 cm (where it drives for the sleeves,
  on the drive around the shirt, at the stance beyond the hem) the run stops before moving, with what to move.
- **No grasp check, no edge check**: grasps go where the head camera's model of the shirt puts them. For the
  post-lift check add `grasp_check:=gripper_pos grasp_vision:=require` (a few seconds a grasp; the launch starts the gripper camera).

After the run:
- It ends with a `[push_runs]` line: `pushed` is good. `NOT pushed` means the run is safe on the robot; push it in section 6.
- Label every run, failures too:
  `ros2 run stretch_fold label_run ~/stretch_fold_runs/<run> --success no --notes "..."`

## 6. Wrap up
```bash
git config --global credential.helper 'cache --timeout=3600'
ros2 run stretch_fold push_runs
git -C ~/.stretch_fold_runs_git fetch -q origin && git -C ~/.stretch_fold_runs_git ls-tree --name-only origin/robot-runs runs/
stretch_robot_stow.py && git credential-cache exit
```
Every folder in `~/stretch_fold_runs` should be listed. Then power off and plug the charger in.

Where a run's time went (looks per step, lift goals, dead time): `ros2 run stretch_fold run_stats ~/stretch_fold_runs/<run>`.
What the current code would plan on a recorded run: `ros2 run stretch_fold replay ~/stretch_fold_runs/<run>`.

## 7. When something goes wrong
| Symptom | Fix |
|---|---|
| Run-stop trips on every move / `joint_lift` timeouts (`error_code=-4`) | Low battery. Charge or use SUPPLY mode; recheck with `stretch_system_check.py`. |
| Waits forever at `PositionMode` | Driver down: check and restart terminal 1. |
| "the robot is not homed" / "the runstop is on" | Run `stretch_robot_home.py` / release the run-stop, then rerun. |
| `Perceive` rejects the shirt | Check `segment_obs*.jpg` (red = cloth). Smooth the shirt so the arm does not hide its collar, rerun. |
| "out of reach ... move the shirt N cm toward the robot" | Move it that much and rerun (the half fold, steps 3-4, is never skipped). |
| "the shirt is N cm from the base's side ... move the shirt M cm away" | Move it that much and rerun. If it adds "past the arm's reach", fold the sleeves a little nearer the body. |
| "the drive around the shirt would pass the folded shirt closer than 8 cm" | Move the shirt ~3 cm away from the robot, or clear the floor past its ends. |
| `Reposition`: "no stance ... keeps the base 8 cm off the cloth" | Clear the floor around the shirt (or lay it nearer the robot); the message lists what blocked each try. |
| "wrist roll check failed" at start-up | The fold runs with the jaws unrolled. Note it; check the wrist roll joint (`stretch_system_check.py`). |
| A wrist roll looks wrong or unsafe | Run-stop, then rerun with `jaw_roll:=false` (roll 0, the jaws close along the base heading as on `main`). |
| Pinches carpet or misses the cloth | `grasp_dz` in 3 mm steps (lower = bite deeper). |
| First sleeve grasped too far in / too near its cuff edge | `first_grasp_out` (default `0.01` m toward the cuff, step 1 only): raise / lower it in 5 mm steps. |
| Flaps bunch / drag | `lay_height_ratio:=0.2` / `0.5`. |
| Run-stop pressed mid-fold | Release, Ctrl-C the fold, rerun. |

Failure log (one line each: step, what you saw, what fixed it):
```
```
