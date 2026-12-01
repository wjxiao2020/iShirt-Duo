# iShirt Duo

Teaching a Hello Robot Stretch 3 to fold cloth.

| Folder | What it is |
|---|---|
| `sim/` | MuJoCo experiments without ROS (`sim/fold/` is the shared perception and fold-geometry library) |
| `ros2_ws/src/stretch_fold/` | The ROS 2 fold node. The same node runs in sim and on the real robot |
| `research/` | Notes on grippers and cloth-folding methods |
| `patches/` | Small fixes applied to the two third-party repos below |
| `videos/` | Recorded sim demos |

## Setup (Apple Silicon Mac, one time)

ROS 2 runs natively on the Mac through [pixi](https://pixi.sh): [pixi.toml](pixi.toml) lists every package, including ROS 2 itself, and
[pixi.lock](pixi.lock) pins their exact versions.

**1. Install pixi**, then open a new terminal:

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

**2. Clone the repo and the two third-party repos, then apply our patches.** The third-party
repos aren't in git. **The folder path must not contain spaces**, because ROS build tools break
on them. The default `iShirt-Duo` name is fine. Run this from the repo root:

```bash
git clone https://github.com/wjxiao2020/iShirt-Duo.git && cd iShirt-Duo

# MuJoCo simulator for Stretch
git clone https://github.com/hello-robot/stretch_mujoco
git -C stretch_mujoco checkout c78d6a1
git -C stretch_mujoco submodule update --init --recursive
git -C stretch_mujoco apply ../patches/stretch_mujoco-mjpython-path.patch
git -C stretch_mujoco/third_party/robocasa apply ../../../patches/robocasa-allow-numpy2.patch

# Stretch ROS 2 packages (robot model, sim RViz config)
git clone -b humble https://github.com/hello-robot/stretch_ros2 ament_ws/src/stretch_ros2
git -C ament_ws/src/stretch_ros2 checkout 751e701
git -C ament_ws/src/stretch_ros2 apply ../../../patches/stretch_ros2-rviz-drop-camera-display.patch
```

**3. Install everything and build:**

```bash
pixi install          # ROS 2 Humble, MuJoCo, OpenCV, ... (a few GB, takes a while)
pixi run ament-build  # builds stretch_ros2
# Robot model files for our Stretch (SE3 + DW3 wrist + SG3 gripper), then rebuild to install them
pixi run stretch_urdf_ros_update.py --model SE3 --tool eoa_wrist_dw3_tool_sg3 -y
pixi run ament-build
pixi run ros-build    # builds our stretch_fold package
pixi run test         # unit tests; a few seconds, checks the setup works
```

Prefix any command with `pixi run`, or run `pixi shell` once to work inside the environment
(it's like activating a venv). In VS Code, choose `.pixi/envs/default/bin/python` with
*Python: Select Interpreter*.

## Watch it fold in sim

```bash
pixi run view3      # MuJoCo window: the robot folds a t-shirt (plain sim, no ROS)
pixi run ros-fold   # the full ROS 2 pipeline: the real fold node driving the simulated robot
pixi run ros-eval   # score the last ros-fold run (how close it came to an ideal fold)
```

- `ros-fold` rebuilds first, opens the MuJoCo viewer, starts the fold node after about 5 s, and
  shuts everything down when the fold finishes. The results go to `sim/out/ros/latest/`.
- `pixi run ros-fold-headless` runs the same thing without a window. `pixi run stage1`,
  `stage2` and `stage3` record videos to `sim/out/` instead.
- To change options, launch it yourself inside `pixi shell`, e.g.
  `ros2 launch stretch_fold fold_sim.launch.py traj:=gfold use_rviz:=true`. The top of
  [fold_sim.launch.py](ros2_ws/src/stretch_fold/launch/fold_sim.launch.py) lists every option.

## Run on the real robot

The robot runs Ubuntu with stretch_ros2 already installed, so pixi isn't used there. On the robot:

```bash
git clone https://github.com/wjxiao2020/iShirt-Duo.git ~/iShirt-Duo
cd ~/iShirt-Duo/ros2_ws
# Installs what our package needs (e.g. py_trees_ros). The two skipped ones come from the robot's own stretch_ros2.
rosdep install --from-paths src --ignore-src -y --skip-keys "stretch_simulation stretch_description"
colcon build --symlink-install
source install/setup.bash   # do this in every terminal below
stretch_robot_home.py       # once after power-on
```

**New user account on the robot?** Run Hello Robot's `stretch_install/stretch_new_user_install.sh`
first. If its workspace step stops at `rosdep install` with "Cannot locate rosdep definition for
[python-transforms3d-pip]" (the key was removed upstream), the rest of that script never ran: build
`~/ament_ws` yourself (`colcon build --symlink-install --packages-up-to stretch_core stretch_description
stretch_calibration stretch_simulation realsense2_camera`), run `stretch_urdf_ros_update.py -y`,
`ros2 run stretch_calibration update_uncalibrated_urdf` and `update_with_most_recent_calibration`,
`pip3 install --user pyquaternion`, and add `source ~/ament_ws/install/setup.bash` to `~/.bashrc`.
`stretch_system_check.py` should then pass Actuators and Battery.

Park the robot side-on to the table: base parallel to the table edge and as close as it goes,
arm side facing the table (the wheels drive *along* the edge). Keep ~0.7 m of floor clear on both
sides along the edge: the base drives ±0.62 m to look at the cloth from two angles. Lay the shirt
flat in front of the arm with the hem toward the robot. Then use three terminals:

```bash
ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True   # 1: robot driver
ros2 launch stretch_core d435i_high_resolution.launch.py           # 2: head camera
ros2 launch stretch_fold fold_robot.launch.py shirt:="red tee S" operator:=<name>   # 3: fold
```

The fold launch also starts the gripper camera (D405) for the grasp check. If you already run it
yourself (`stretch_core d405_basic.launch.py`), add `gripper_camera:=false`.

`broadcast_odom_tf:=True` is required: the fold node plans in the `odom` frame, re-anchored at the
robot's pose when the fold starts (`AnchorHere`), so re-parking between runs needs no driver restart. Quit any gamepad/teleop program
first; only one process can drive the robot.

**Towel:** `cloth:=towel` folds a square towel into quarters (left half over, then far half
toward the robot). Center it in front of the arm, within ~50 cm reach.

**Table and cloth:** the default `segment:=table_depth` keeps only pixels the depth camera puts
on the table top, then marks those whose colour differs from the bare table, so pale cloth
(grey, beige, lavender) works and the floor around a small table is ignored. It needs an
**opaque, matte** table top: on glass the depth camera sees the floor through the table, so
cover it with a cloth, mat or cardboard, ideally darker than the towel. Each camera look saves
`segment_obs*_look*.jpg` to the run directory (blue: table, yellow: colour sample, red: cloth).

**Before folding**, `AlignToTable` squares the base to the table edge (> 1.5° off) and, if the
edge is more than 15 cm away and there is room to turn, turns, drives in to 6 cm and turns back.
Disable with `align_base:=false`.

**Reach.** The arm decides how far out the robot can grasp. 
With the wrist pointing down it reaches 0.12–0.64 m from the base centre. 
Steps beyond that pitch the wrist forward (`reach_pitch:=-1.05`, 0.25–0.77 m; `-1.57` turns this off), 
and a fold across the whole shirt (hem up to the shoulders) turns the wrist in the air during the carry. 
Lay the shirt hem-first close to the base, so that everything from the hem to the shoulders falls
within 0.12–0.77 m. Steps out of reach fail at `CheckReach`, or are dropped with
`skip_unreachable:=true`.

**Grasp check.** After each pinch the gripper lifts 5 cm and closes again (the gripper eases its
squeeze off after a pinch, so a pinch of carpet that stays behind would otherwise leave the fingers
open). With the default `grasp_vision:=require`, the gripper camera decides: the grasp is held if
it sees cloth hanging from the fingertips. Each check saves `gripcam_*.png` (red: hanging cloth).
With no usable camera image the grasp is kept, because the fingers cannot feel thin cloth: a hem
holds them ~0.01 rad apart, a single sleeve ~0.0006, inside the empty-close noise.
`grasp_vision:=log` lets the fingers decide (held if they stop short of the empty close; the first
held grasp sets that threshold) and only records the camera; `none` turns the camera off.

Otherwise the gripper lets go and the step retries.

**On the floor** (`table_source:=param table_z:=0`), `TouchDown` steps the retracted arm down until
it stops, and grasps never go below that point. It does this once per wrist pitch in use. This
covers a bin or tray on the mast, thick carpet or an uncalibrated URDF on whichever robot you get.
Keep the floor under the retracted gripper clear (up to ~0.3 m out from the base centre).
Off by default (`touch_down:=never`): grasp and place descents already stop on contact, slowly over
their last 3 cm, and the retracted gripper can land on the robot's own base. Enable with `touch_down:=auto`.

Each run is recorded to `~/stretch_fold_runs/<timestamp>/`. Afterwards, label it, then copy it
to your laptop to review offline:

```bash
ros2 run stretch_fold label_run <run_dir> --success yes
ros2 run stretch_fold replay <run_dir>
```

If the table measurement fails, pass a tape-measured height:
`table_source:=param table_z:=0.74`.

## Using the course Ubuntu VM instead

The pixi setup above only works on Apple Silicon Macs. The code is the same in the VM (not yet
tested there). After cloning and patching as in step 2, from the repo root:

```bash
pip install -e stretch_mujoco -e stretch_mujoco/third_party/robosuite \
    scipy matplotlib imageio imageio-ffmpeg transforms3d hello-robot-stretch-urdf
echo "export PYTHONPATH=$PWD/stretch_mujoco/third_party/robocasa:\$PYTHONPATH" >> ~/.bashrc  # pixi does this in activate.sh
source ~/.bashrc
(cd ament_ws && rosdep install --from-paths src --ignore-src -y && colcon build --symlink-install --packages-up-to stretch_simulation stretch_description)
source ament_ws/install/setup.bash
(cd ros2_ws && rosdep install --from-paths src --ignore-src -y --skip-keys "stretch_simulation stretch_description" \
  && colcon build --symlink-install)
```

[pixi.toml](pixi.toml) lists everything pixi installs, if something is still missing.

## Troubleshooting

- **`pixi install` fails on a missing path:** `stretch_mujoco/` hasn't been cloned (step 2).
- **`package 'stretch_description' not found`:** run `pixi run ament-build`.
- **`No such file or directory: ...stretch_description_SE3_eoa_wrist_dw3_tool_sg3.xacro`:** the robot
  model files are missing; run the `stretch_urdf_ros_update.py` line and `ament-build` from step 3.
- **`AssertionError: numpy version must be either 1.23...`:** the robocasa patch from step 2 isn't applied.
- **VS Code can't resolve imports** (`launch`, `rclpy`, ...): it's using another Python. Select
  `.pixi/envs/default/bin/python` (see step 3). For `fold` and `stretch_fold`, also add
  `"python.analysis.extraPaths": ["sim", "ros2_ws/src/stretch_fold"]` to `.vscode/settings.json`.
- **`No such file or directory` on a path cut off at a space:** your folder path has a space in it.
  Rename the folder, then delete `.pixi/` and the `build/`, `install/` and `log/` folders in
  `ament_ws/` and `ros2_ws/`, and redo step 3.
- **Talking to the real robot from your laptop:** pixi limits ROS 2 traffic to your own machine
  by default. Run `export ROS_LOCALHOST_ONLY=0` first.
