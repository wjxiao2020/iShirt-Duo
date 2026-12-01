# Floor fold runbook

Fold a shirt on the floor with the real Stretch, from a fresh clone, by hand. Follow it top to
bottom. When a step fails, write it in the failure log (section 9) before you fix it.

## 1. Preflight (10 min)

- [ ] Battery charged. A low battery sags under load: lift goals time out and the run-stop trips on every
      move (runs 144742-144947, 2026-12-01). For a long session, plug the charger in SUPPLY mode and route
      the cable away from the base's path (it snags when the base moves); otherwise unplug it.
- [ ] One person keeps the run-stop button in reach all session. Press it to freeze the motors, press again to release.
- [ ] Floor clear on the arm side: about 1 m out from the arm side and 0.7 m along the base each way,
      plus ~0.6 m beyond the shirt's left end (the robot drives there after the sleeves).
- [ ] Shirt flat, face up, collar toward the robot, collar edge ~0.20 m out from the base centre, sleeves
      flat out to the sides. Classic fold (`fold_style:=classic`): hem toward the robot instead, hem ~0.20 m out.
      A colour that contrasts with the floor helps segmentation.

```
            base drives along this axis
        <-----------[ Stretch ]----------->
                        |  arm side
   0.12 m  ............ | ............   reach band starts (wrist down)
   0.20 m  ......  [ hem ======= ]  ...  hem here, just clear of the base
                   [   shirt     ]
   0.77 m  ......  [ shoulders   ]  ...  max reach (wrist pitched forward)
```

## 2. Power on and log in (5 min)

- [ ] Power switch on; wait about a minute for the robot to boot.
- [ ] Open a terminal on the robot (monitor, or SSH from a laptop on the same network):

```bash
ssh <user>@<robot-hostname-or-ip>     # skip if you are at the robot's own monitor
tmux new -s fold                      # if SSH drops: tmux attach -t fold
```

tmux keys: `Ctrl-b c` new window, `Ctrl-b n` next window, `Ctrl-b d` detach.
The Fold view window only appears on the robot's own monitor, not over SSH.

## 3. Get the code and build (15 min)

Clone into a fresh folder so you never touch a teammate's checkout.

- [ ] Look for an existing checkout first:

```bash
ls -d ~/iShirt-Duo && git -C ~/iShirt-Duo status -sb
grep -n "iShirt\|ros2_ws" ~/.bashrc     # does .bashrc source someone else's workspace?
```

If `~/iShirt-Duo` exists with changes, it is someone else's work: leave it and use the folder below.
If `.bashrc` sources another `ros2_ws`, that's fine as long as you source yours last.

- [ ] Clone (or, if `~/sean-fold` exists already, `git -C ~/sean-fold pull`):

```bash
git clone https://github.com/wjxiao2020/iShirt-Duo.git ~/sean-fold
cd ~/sean-fold && git checkout fold-v2 && git log -1 --oneline   # triangle fold branch; main = classic fold
```

- [ ] Install dependencies and build. Success: `Summary: 1 package finished` (`rosdep` may ask for the sudo password).

```bash
cd ~/sean-fold/ros2_ws
rosdep install --from-paths src --ignore-src -y --skip-keys "stretch_simulation stretch_description"
colcon build --symlink-install
source install/setup.bash
```

- [ ] Check ROS uses this checkout. Success: it prints `/home/<user>/sean-fold/ros2_ws/install/stretch_fold`.

```bash
ros2 pkg prefix stretch_fold
```

## 4. Robot checks (5 min)

Once per power-on, before starting the driver (the driver takes exclusive control of the robot).

- [ ] System check. Success: no red lines in Actuators or Battery. Fix anything red before you go on;
      a red or yellow battery line means charge first (or charger in SUPPLY mode), not "try one run".

```bash
stretch_system_check.py
```

- [ ] Home the robot. Success: every joint moves to its end stops and comes back (~30 s).

```bash
stretch_robot_home.py
```

Fails with "robot in use" or a busy port? Something still holds the robot (a gamepad teleop, an old
driver): run `stretch_free_robot_process.py`, then home again.

## 5. Bring up driver and camera (5 min)

Two tmux windows that stay open all session.

- [ ] Window 1: robot driver. Success: keeps running, no red errors.

```bash
source ~/sean-fold/ros2_ws/install/setup.bash
ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True
```

- [ ] Window 2: head camera. Success: keeps running. Don't start the gripper camera: the fold launch does that.

```bash
source ~/sean-fold/ros2_ws/install/setup.bash
ros2 launch stretch_core d435i_high_resolution.launch.py
```

- [ ] Window 3: check both are up. Success: a steady image rate and one joint-state message.

```bash
source ~/sean-fold/ros2_ws/install/setup.bash
ros2 topic hz /camera/color/image_raw        # Ctrl-C after a few lines
ros2 topic echo --once /stretch/joint_states | head -5
```

## 6. Fold (10 min per run)

Window 3. One launch = one run, recorded to `~/stretch_fold_runs/<timestamp>/`.

- [ ] Run the fold, hand on the run-stop:

```bash
ros2 launch stretch_fold fold_robot.launch.py shirt:="white tee" surface:="lab floor" operator:=sean notes:="runbook run 1"
```

The defaults are the floor setup and the triangle fold: `fold_style:=triangle table_source:=param
table_z:=0.0 look_mode:=front align_base:=false grasp_dz:=0.0 touch_down:=never traj:=smooth
grasp_check:=none lay_height_ratio:=0.3 front_look_lift:=0.20 cloth:=shirt`. Pass any of them only to
change it.

The triangle fold: sleeves over from where the robot parks, then `Reposition` (the robot backs up past
the shirt's left end, turns 90 degrees and drives alongside it; hand on the run-stop), a new look, and
six folds from the side: hem corners to the centre, tip to the collar, letter fold, bottom to top. Flaps
still bunching: lower `lay_height_ratio:=0.2`; flaps dragging the shirt: raise it to `0.5`.

Stages print in order: `PositionMode`, `CalibrateGripper`, `MeasureTable` (uses the param on the
floor), `CalibrateReach`, `TouchDown` (skipped), `Perceive`, `Plan`, then one block per fold step. Success: the
launch ends with the run status, then a `[push_runs]` line.

Variants: towel `cloth:=towel`; the arm hides the cloth nearest the robot in the first look: `front_look_lift:=0.15` (default 0.20; raise it if the arm touches anything on the way down); thick carpet `table_z:=0.015`; steps out of reach `skip_unreachable:=true` (the triangle fold's hem
corners, steps 3-4, are never skipped: every later fold is laid on them, so the run stops and says how
far to move the shirt). The carry after a grasp is one smooth glide (`traj:=smooth`); if it misbehaves, go back to the staged carry with `traj:=flat`. Grasps are checked and logged but never abort the fold (`grasp_check:=record`); `grasp_check:=gripper_pos` makes a miss re-perceive and retry.

- [ ] Read the push line. `[push_runs] pushed`: done. `NOT pushed`: expected on a fresh clone without
      GitHub credentials. The run is safe on the robot; note it and keep going (section 7 pushes it).
- [ ] Label the run (failed runs too; they're the useful ones):

```bash
ls -t ~/stretch_fold_runs | head -1        # newest run
ros2 run stretch_fold label_run ~/stretch_fold_runs/<run> --success no --notes "stopped at Perceive: ..."
```

## 7. Wrap up (10 min)

- [ ] Push every run (needs a GitHub token; enter it as the password). Success: every folder in
      `~/stretch_fold_runs` is listed under `runs/`.

```bash
git config --global credential.helper 'cache --timeout=3600'   # token stays in memory, not on disk
ros2 run stretch_fold push_runs
git -C ~/.stretch_fold_runs_git fetch -q origin && git -C ~/.stretch_fold_runs_git ls-tree --name-only origin/robot-runs runs/
```

- [ ] Ctrl-C windows 2 and 1, then stow, forget the token, power off, plug the charger back in:

```bash
stretch_robot_stow.py
git credential-cache exit
```

## 8. When something goes wrong

| Symptom | First fix |
|---|---|
| Run-stop pressed mid-fold | Release it, Ctrl-C the fold window, run the fold again. If the driver complains, restart window 1. |
| `stretch_robot_home.py`: robot in use | `stretch_free_robot_process.py`, then home again. |
| Fold launch waits forever at `PositionMode` | Driver not running or crashed: check window 1, restart it. |
| `Perceive` fails or finds no shirt | Check `segment_obs*.jpg` in the run folder (red = cloth). Use a shirt that contrasts with the floor, smooth it, move it inside the reach band. |
| `CheckReach` / `Plan` fails, "out of reach" | Shirt too far out: move it closer (collar ~0.20 m out) or add `skip_unreachable:=true`. |
| "... out of reach and the later folds depend on it: stopping. move the shirt N cm toward the robot" | Move the shirt that far toward the robot and run again. |
| Run-stop trips on every move, or `joint_lift` goals time out (`error_code=-4`) at `CalibrateReach` | Low battery (voltage sags under load). Charge, or plug the charger in SUPPLY mode, then `stretch_system_check.py` until the battery line is green. |
| `Reposition` fails, "not enough room" | Cloth too close to the robot's path: move the shirt ~5 cm further out, or clear the floor at its left end. |
| Gripper pinches carpet or misses the cloth | Adjust `grasp_dz` in 3 mm steps: lower to bite deeper, higher if it drags the floor. |
| `joint_lift contact detected` | Something under the arm: clear the floor under the retracted gripper and re-run. |
| Base drives or turns before the first look | Should not happen since `AnchorHere`: check the `anchor:` log line; restart window 1 (driver) as a fallback. |
| Camera window errors or no images | Ctrl-C window 2 and relaunch; replug the head camera USB if it repeats. |

## 9. Failure log

One line per failure: step, what you saw, what fixed it. Fold it back into this file after the lab.

```
3.3 rosdep: asked for sudo password, ran with it, ok
```

## 10. Only after a failure you can't fix: Claude Code

```bash
curl -fsSL https://claude.ai/install.sh | bash
cd ~/sean-fold && claude          # login prints a URL: open it on your laptop
```

Paste the failure log as the first message. Before leaving the robot, `/logout` inside Claude.
