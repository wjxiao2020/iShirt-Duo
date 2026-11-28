"""Real robot: the fold node, recording every run. Start the driver and head camera first:

    ros2 launch stretch_core stretch_driver.launch.py mode:=position
    ros2 launch stretch_core d435i_high_resolution.launch.py
    ros2 launch stretch_fold fold_robot.launch.py \\
        shirt:="red tee S" surface:="black EVA mat" operator:=sean notes:="nail tips v1"

The table height is measured with the head depth camera at start-up (MeasureTable). If that
fails at a demo, bypass it with a tape-measured height: table_source:=param table_z:=0.74

Each run is recorded to its own directory, runs_dir/<YYYYmmdd-HHMMSS>[_tag]:
run.json, events.jsonl, captures/, plan.json (from the node) and bag/ (rosbag2, joint states,
odom, TF, driver status; add record_camera:=true for the raw camera streams). Afterwards:

    ros2 run stretch_fold label_run <run_dir> --success yes --photo result.jpg
    ros2 run stretch_fold replay <run_dir>
    ros2 run stretch_fold push_runs <run_dir>   # re-push after labelling (runs auto-push to robot-runs)

Park the robot with its base under the table edge, arm side facing the table, the shirt laid
hem-toward-robot in front of it; odom starts where the driver was launched.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, Shutdown, TimerAction
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from stretch_fold.recording import bag_process, new_run_dir

ARGS = {
    "table_source": "measure",  # "measure" (head depth camera) | "param" (use table_z)
    "table_z": "0.74",  # only used with table_source:=param
    "layer_thickness": "0.002",  # real t-shirt layer
    "max_steps": "7",
    "viewer": "true",  # open the "Fold view" window (annotated head camera; display only)
    "aim_looks": "true",
    "look_mode": "sides",  # "sides" (two looks, base drives +-0.6/0.9 m) | "front" (one look from the parking spot)  # aim the two head looks from the measured surface height (table or floor)
    "align_base": "true",  # square up to the table edge / close the gap before folding
    "grasp_dz": "0.012",  # grasp-centre height above the cloth top (m); on carpet/floor try -0.004
    "skip_unreachable": "false",  # true: fold only the planned steps within reach (partial fold)
    "towel_size": "0",  # m, side of a square towel (e.g. 0.32): sanity-checks the detection; 0 = off
    "cloth": "shirt",  # "shirt" | "towel" (square towel, folded into quarters)
    "segment": "table_depth",  # depth-gated colour-vs-table (pale cloth, small tables) | "saturation"
    "use_fixer": "false",
    "traj": "flat",
    "height_ratio": "1.0",
    "grasp_check": "gripper_pos",
    # Held threshold above the empty close. pinch_calibration measures it every run: after the empty
    # close the gripper opens, waits pinch_wait_s for one layer of the shirt held between the fingers,
    # closes on it and uses half the difference. grasp_held_margin is the fallback when nothing was
    # held: 0.005, since a thin tee read only ~0.01 above empty (runs 20261124-160314/-160708).
    "pinch_calibration": "true",
    "pinch_wait_s": "10",
    "grasp_held_margin": "0.005",
    # Low surfaces (the floor): step the retracted arm down until it stops and never command the lift
    # below that. A bin at the foot of the mast or thick carpet stops it above where the URDF puts the
    # floor, and going lower trips "joint_lift contact detected". auto | on | off
    "touch_down": "auto",
    # recording
    "runs_dir": "~/stretch_fold_runs",
    "tag": "",
    "record_bag": "true",
    "push_runs": "true",  # after the fold: commit the run (minus bag/) to the robot-runs branch and push
    "record_camera": "false",
    "shirt": "",
    "surface": "",
    "operator": "",
    "notes": "",
}


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)
    out = new_run_dir(lc("runs_dir"), lc("tag"))
    params = {
        "table_source": lc("table_source"), "table_z": float(lc("table_z")),
        "layer_thickness": float(lc("layer_thickness")),
        "max_steps": int(lc("max_steps")), "cloth": lc("cloth"), "towel_size": float(lc("towel_size")), "skip_unreachable": lc("skip_unreachable") == "true", "grasp_dz": float(lc("grasp_dz")), "segment": lc("segment"), "align_base": lc("align_base") == "true",
        "aim_looks": lc("aim_looks") == "true", "look_mode": lc("look_mode"), "use_fixer": lc("use_fixer") == "true", "traj": lc("traj"),
        "height_ratio": float(lc("height_ratio")), "grasp_check": lc("grasp_check"),
        "grasp_held_margin": float(lc("grasp_held_margin")), "out_dir": str(out), "record": True,
        "pinch_calibration": lc("pinch_calibration") == "true", "pinch_wait_s": float(lc("pinch_wait_s")),
        "touch_down": lc("touch_down"),
        "meta_shirt": lc("shirt"), "meta_surface": lc("surface"), "meta_operator": lc("operator"),
        "meta_notes": lc("notes"),
    }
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
    if lc("record_bag") == "true":
        actions.insert(0, bag_process(out, camera=lc("record_camera") == "true"))
    print(f"[stretch_fold] recording this run to {out}")
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
                             + [OpaqueFunction(function=_setup)])
