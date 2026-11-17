# Sourced automatically by `pixi shell` / `pixi run`.

# robocasa is loaded from source rather than pip-installed: its setup.py pins
# numpy==1.23.3 / numba==0.56.4 (Python 3.10 only) and pulls tianshou -> torch,
# none of which the Stretch ROS driver needs at runtime.
export PYTHONPATH="$PIXI_PROJECT_ROOT/stretch_mujoco/third_party/robocasa${PYTHONPATH:+:$PYTHONPATH}"

# Overlay our colcon workspaces on top of ROS 2 Humble, if they have been built.
for ws in "$PIXI_PROJECT_ROOT/ament_ws" "$PIXI_PROJECT_ROOT/ros2_ws"; do
  if [ -n "$ZSH_VERSION" ] && [ -f "$ws/install/local_setup.zsh" ]; then
    . "$ws/install/local_setup.zsh"
  elif [ -f "$ws/install/local_setup.bash" ]; then
    . "$ws/install/local_setup.bash"
  fi
done

# Keep ROS 2 traffic on the loopback interface for local sim runs. Without this, DDS binds
# to the Wi-Fi address and a laptop that changes networks mid-run loses every topic and
# action ("ddsi_udp_conn_write ... failed"). Unset it (or export 0) to talk to a real robot.
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
