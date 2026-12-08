"""Real robot: the fold node, recording every run. Start the driver and head camera first:

    ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True
    ros2 launch stretch_core d435i_high_resolution.launch.py
    ros2 launch stretch_fold fold_robot.launch.py shirt:="white tee" surface:="lab floor" operator:=sean notes:="..."

Lay the shirt flat on the floor, face up, collar toward the robot on the arm side, its nearest edge
at least ~8 cm clear of the base's side. Plan stops the run and says how far to move it when it is
out of reach or too close. The plan frame is anchored where the robot stands at start-up.

The node's own parameter defaults are the floor setup, so this launch passes only the run
metadata and the output directory. Any node parameter in TUNABLE below can be given here to override
its default (e.g. grasp_check:=gripper_pos grasp_vision:=require); one not given keeps the node's
default (see FoldNode in fold_node.py).

With grasp_vision on, this launch also starts the gripper camera (D405, stretch_core
d405_basic.launch.py) and stops it when the fold ends. Already running it yourself? Add
gripper_camera:=false: two drivers cannot open the same camera.

Each run is recorded to its own directory, runs_dir/<YYYYmmdd-HHMMSS>[_tag]: run.json,
events.jsonl, captures/, plan.json (from the node) and bag/ (rosbag2: joint states, odom, TF, driver
status; record_camera:=true adds the raw camera streams). The run is then pushed to the robot-runs
branch (push_runs). Afterwards:

    ros2 run stretch_fold label_run <run_dir> --success yes --photo result.jpg
    ros2 run stretch_fold push_runs <run_dir>   # re-push after labelling
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, Shutdown, TimerAction
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from stretch_fold.recording import bag_process, new_run_dir

# Launch-only arguments.
ARGS = {
    "viewer": "true",  # open the "Fold view" window (annotated head camera; display only)
    "gripper_camera": "true",  # start the D405 here when grasp_vision uses it; false if you run it yourself
    "runs_dir": "~/stretch_fold_runs",
    "tag": "",
    "record_bag": "true",
    "record_camera": "false",
    "push_runs": "true",  # after the fold: commit the run (minus bag/) to the robot-runs branch and push
    # Run notes, stored in run.json
    "shirt": "",
    "surface": "",
    "operator": "",
    "notes": "",
}

# Node parameters that can be overridden from the command line ("" = the node's default), with the
# type the node declares them as (ROS refuses 0 for a float parameter).
_BOOL = lambda v: str(v).lower() == "true"
TUNABLE = {
    "table_z": float, "layer_thickness": float, "max_steps": int, "far_stance": str, "bottom_route": str,
    "side_standoff": float, "base_cloth_clearance": float, "lay_height_ratio": float, "pickup_lift": float,
    "front_look_lift": float, "grasp_dz": float, "reach_pitch": float, "approach": _BOOL, "refind": _BOOL,
    "grasp_check": str, "grasp_check_lift": float, "grasp_held_margin": float, "pinch_calibration": _BOOL,
    "grasp_vision": str, "jaw_roll": _BOOL, "jaw_roll_max_forward": float,
}


def _gripper_camera():
    """stretch_core's D405 launch (topics /gripper_camera/...). Missing package: warn, fold without it."""
    import os

    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    from launch.actions import IncludeLaunchDescription, LogInfo
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    try:
        path = os.path.join(get_package_share_directory("stretch_core"), "launch", "d405_basic.launch.py")
    except PackageNotFoundError:
        return LogInfo(msg="[stretch_fold] stretch_core not found: no gripper camera, the grasp check uses the fingers")
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path))


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)
    out = new_run_dir(lc("runs_dir"), lc("tag"))
    overrides = {k: cast(lc(k)) for k, cast in TUNABLE.items() if lc(k) != ""}
    params = {**overrides, "out_dir": str(out), "record": True,
              "meta_shirt": lc("shirt"), "meta_surface": lc("surface"), "meta_operator": lc("operator"),
              "meta_notes": lc("notes")}
    fold = Node(package="stretch_fold", executable="fold_node", output="screen", emulate_tty=True, parameters=[params])
    on_exit = [Shutdown(reason="fold finished")]
    if lc("push_runs") == "true":
        # Push this run (and any earlier one whose push failed), then shut down. The short delay lets
        # rosbag2 close its files; push_runs skips bag/ anyway.
        push = ExecuteProcess(cmd=["ros2", "run", "stretch_fold", "push_runs", "--runs-dir", lc("runs_dir")],
                              output="screen", name="push_runs")
        on_exit = [TimerAction(period=2.0, actions=[push]),
                   RegisterEventHandler(OnProcessExit(target_action=push, on_exit=[Shutdown(reason="fold finished")]))]
    actions = [fold, RegisterEventHandler(OnProcessExit(target_action=fold, on_exit=on_exit))]
    if lc("viewer") == "true":
        import os
        if os.environ.get("DISPLAY"):
            actions.append(Node(package="stretch_fold", executable="viewer", name="fold_viewer", output="log"))
        else:
            print("[stretch_fold] viewer:=true but no DISPLAY; view /stretch_fold/view with rqt_image_view instead")
    if lc("gripper_camera") == "true" and overrides.get("grasp_vision", "none") != "none":
        actions.append(_gripper_camera())
    if lc("record_bag") == "true":
        actions.insert(0, bag_process(out, camera=lc("record_camera") == "true"))
    print(f"[stretch_fold] recording this run to {out}")
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
                             + [DeclareLaunchArgument(k, default_value="") for k in TUNABLE]
                             + [OpaqueFunction(function=_setup)])
