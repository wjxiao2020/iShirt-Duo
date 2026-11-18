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

Park the robot with its base under the table edge, arm side facing the table. Lay the shirt
flat in front of it with the hem toward the robot. Then use three terminals:

```bash
ros2 launch stretch_core stretch_driver.launch.py mode:=position   # 1: robot driver
ros2 launch stretch_core d435i_high_resolution.launch.py           # 2: head camera
ros2 launch stretch_fold fold_robot.launch.py shirt:="red tee S" operator:=<name>   # 3: fold
```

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
