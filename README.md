# iShirt Duo

A Hello Robot Stretch 3 (SE3, DW3 wrist, SG3 gripper) folds a t-shirt on the floor.

| Path | What it is |
|---|---|
| `ros2_ws/src/stretch_fold/` | The ROS 2 package: the fold node, its launch file and the run tools |
| [RUNBOOK.md](RUNBOOK.md) | The lab-session checklist: preflight, launch, wrap-up, what to do when something fails |

## Set up (on the robot, once)

The robot runs Ubuntu with Hello Robot's stretch_ros2 already installed.

```bash
git clone https://github.com/wjxiao2020/iShirt-Duo.git ~/iShirt-Duo
cd ~/iShirt-Duo/ros2_ws
# Installs what our package needs (e.g. py_trees_ros). stretch_description comes from the robot's own stretch_ros2.
rosdep install --from-paths src --ignore-src -y --skip-keys "stretch_description"
colcon build --symlink-install
source install/setup.bash   # in every terminal below
python3 -m pytest src/stretch_fold/test -q   # unit tests, no robot needed (~25 s)
```

**New user account on the robot?** Run Hello Robot's `stretch_install/stretch_new_user_install.sh`
first. If its workspace step stops at `rosdep install` with "Cannot locate rosdep definition for
[python-transforms3d-pip]" (the key was removed upstream), the rest of that script never ran: build
`~/ament_ws` yourself (`colcon build --symlink-install --packages-up-to stretch_core stretch_description
stretch_calibration realsense2_camera`), run `stretch_urdf_ros_update.py -y`,
`ros2 run stretch_calibration update_uncalibrated_urdf` and `update_with_most_recent_calibration`,
`pip3 install --user pyquaternion`, and add `source ~/ament_ws/install/setup.bash` to `~/.bashrc`.
`stretch_system_check.py` should then pass Actuators and Battery.

## Fold

```bash
stretch_robot_home.py   # once after power-on
ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True   # 1: driver
ros2 launch stretch_core d435i_high_resolution.launch.py                                   # 2: head camera
ros2 launch stretch_fold fold_robot.launch.py shirt:="white tee" surface:="lab floor" operator:=<name>   # 3
```

Lay the shirt flat, face up, **collar toward the robot**, sleeves out, on the arm side. Its nearest edge
should be at least ~8 cm clear of the base's side. Keep floor clear past the shirt's ends: after the
sleeves the robot drives around the shirt to fold the rest from beyond its hem.

`broadcast_odom_tf:=True` is required: the node plans in the `odom` frame, re-anchored where the robot
stands when the fold starts, so re-parking between runs needs no driver restart. Quit any
gamepad/teleop program first; only one process can drive the robot.

**The fold** (`geometry.plan_triangle`, six pick-places): both sleeves over from where the robot parks;
then `Reposition` (drive around the shirt to beyond its hem) and from there both hem corners up to the
centre, the tip up past the collar, and the left edge onto the right.

**Defaults.** The node's own parameter defaults (`stretch_fold/config.py`, `FoldConfig`) are this floor
setup; the launch file passes only the run notes. Override a tunable field on the launch line, e.g.
`grasp_check:=gripper_pos grasp_vision:=require` for the post-lift grasp check (gripper camera, a few
seconds a grasp; this launch then also starts the D405, or add `gripper_camera:=false` if you run it
yourself).

**Perception.** One head look from the parking spot. The aligned depth keeps the pixels on the floor;
those whose colour differs from the bare floor are cloth, and the camera pose is re-levelled on the
floor's depth. Each look saves `segment_obs*_look*.jpg` (blue: floor, yellow: colour sample, red:
cloth). A dark, matte floor under a light shirt works best.

**Reach.** With the wrist pointing down the gripper reaches 0.12–0.64 m from the base centre; steps
beyond that pitch the wrist forward (`reach_pitch:=-1.05`: 0.25–0.77 m). `Plan` stops the run before
the first fold, and says how far to move the shirt, when a step is out of reach. A shirt laid a little
past reach is driven to (`approach`).

## Runs

Every run is recorded to `~/stretch_fold_runs/<timestamp>/` (run.json, events.jsonl, captures,
plan.json, images; `bag/` stays on the robot) and pushed to the `robot-runs` branch when it ends
(see [CLAUDE.md](CLAUDE.md)). Afterwards:

```bash
ros2 run stretch_fold label_run <run_dir> --success yes --notes "..."
ros2 run stretch_fold push_runs <run_dir>   # re-push after labelling
ros2 run stretch_fold replay <run_dir>      # re-run perception on the saved images, grasp and motion stats
```

## Other branches

| Branch | What it holds |
|---|---|
| `robot-runs` | Every recorded robot run (see Runs above) |
| `archive/fold-experiments-and-sim` | Earlier work the final fold doesn't use: the other fold styles (rectangle, classic, towel in quarters, the table setup), the MuJoCo simulation (`sim/`, `fold_sim.launch.py`), research notes and videos |
