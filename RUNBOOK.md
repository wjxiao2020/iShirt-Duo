# Floor fold runbook

Triangle fold of a shirt on the floor with the real Stretch. Top to bottom; note every failure in section 7.

## 1. Preflight
- [ ] **Battery charged**, or charger plugged in SUPPLY mode with the cable clear of the base's path.
      Low battery shows up as lift timeouts and run-stop trips on every move.
- [ ] Someone holds the run-stop all session.
- [ ] Floor clear: ~1 m out on the arm side, 0.7 m along the base each way, ~0.6 m past the shirt's left end
      (the robot drives there after the sleeves).
- [ ] Shirt flat, face up, **collar toward the robot**, sleeves out flat. Nearest edge **at least ~8 cm clear of the
      base's side** (`base_cloth_clearance`; the robot stops and says how far to move it), hem as close as that allows.

## 2. Code
```bash
git clone https://github.com/wjxiao2020/iShirt-Duo.git ~/iShirt-Duo   # or: git -C ~/iShirt-Duo pull
cd ~/iShirt-Duo && git checkout main && git log -1 --oneline
cd ros2_ws && rosdep install --from-paths src --ignore-src -y --skip-keys "stretch_simulation stretch_description"
colcon build --symlink-install && source install/setup.bash
ros2 pkg prefix stretch_fold          # must print .../iShirt-Duo/ros2_ws/install/stretch_fold
```

## 3. Robot checks (once per power-on, before the driver)
```bash
stretch_system_check.py    # no red in Actuators or Battery; red/yellow battery = charge first
stretch_robot_home.py      # "robot in use": stretch_free_robot_process.py, then home again
```

## 4. Driver and camera (separate terminals that stay open; `source ~/iShirt-Duo/ros2_ws/install/setup.bash` in each)
```bash
ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True   # terminal 1
ros2 launch stretch_core d435i_high_resolution.launch.py                                   # terminal 2
```
Don't start the gripper camera; the fold launch does that.

## 5. Fold (terminal 3, hand on the run-stop)
```bash
ros2 launch stretch_fold fold_robot.launch.py shirt:="white tee" surface:="lab floor" operator:=sean notes:="..."
```
Order (`fold_style:=triangle`, the default, six steps): left sleeve over, right sleeve over, from where it parks; then
`Reposition` (backs up past the shirt's left end, turns 90°, drives alongside it; hand on the run-stop), a new
look, and four folds from the side: left and right hem corners up to the centre (the bottom becomes a
triangle; both required), the tip up to 3 cm past the collar, then the left edge all the way onto the right.
Sleeves are gripped at the middle of the cuff.
"Left" = the end toward the robot's back. The rectangle fold (sleeves in, left half onto the right, collar
to hem) is `fold_style:=rectangle`. The defaults are the floor setup, so pass nothing else.
- Ends with a `[push_runs]` line: `pushed` is good. `NOT pushed` means the run is safe on the robot; push it in section 6.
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

## 7. When something goes wrong
| Symptom | Fix |
|---|---|
| Run-stop trips on every move / `joint_lift` timeouts (`error_code=-4`) | Low battery. Charge or use SUPPLY mode; recheck with `stretch_system_check.py`. |
| Waits forever at `PositionMode` | Driver down: check and restart terminal 1. |
| `Perceive` rejects the shirt | Check `segment_obs*.jpg` (red = cloth). Smooth the shirt so the arm does not hide its collar, rerun. |
| "out of reach ... move the shirt N cm toward the robot" | Move it that much and rerun (the half fold, steps 3-4, is never skipped). |
| `Reposition`: "not enough room" / cloth in the way | Move the shirt ~5 cm further out, or clear past its left end. |
| Pinches carpet or misses the cloth | `grasp_dz` in 3 mm steps (lower = bite deeper). |
| Flaps bunch / drag | `lay_height_ratio:=0.2` / `0.5`. |
| Run-stop pressed mid-fold | Release, Ctrl-C the fold, rerun. |

Failure log (one line each: step, what you saw, what fixed it):
```
```
