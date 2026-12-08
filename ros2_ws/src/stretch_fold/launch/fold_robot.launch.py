"""Real robot: the fold node, recording every run. Start the driver and head camera first:

    ros2 launch stretch_core stretch_driver.launch.py mode:=position
    ros2 launch stretch_core d435i_high_resolution.launch.py
    ros2 launch stretch_fold fold_robot.launch.py shirt:="white tee" surface:="lab floor" operator:=sean notes:="..."

This launch also starts the gripper camera (D405, stretch_core d405_basic.launch.py) for the grasp
check, and stops it when the fold ends. Already running it yourself? Add gripper_camera:=false:
two drivers cannot open the same camera.

The defaults fold on the floor: surface height table_z (0 = bare floor; a few mm more on thick
carpet), one head look from the parking spot (look_mode:=front), no TouchDown, the smooth carry,
and grasp checks that are logged but never stop the fold. On a table instead:
table_source:=measure look_mode:=sides align_base:=true grasp_dz:=0.012 (the table height is then
measured with the head depth camera).

Each run is recorded to its own directory, runs_dir/<YYYYmmdd-HHMMSS>[_tag]:
run.json, events.jsonl, captures/, plan.json (from the node) and bag/ (rosbag2, joint states,
odom, TF, driver status; add record_camera:=true for the raw camera streams). Afterwards:

    ros2 run stretch_fold label_run <run_dir> --success yes --photo result.jpg
    ros2 run stretch_fold replay <run_dir>
    ros2 run stretch_fold push_runs <run_dir>   # re-push after labelling (runs auto-push to robot-runs)

Lay the shirt flat, hem toward the robot on the arm side, everything within ~0.77 m of the base
centre (Plan stops the run and says how much closer when it is not); keep the floor under the
retracted gripper clear. The plan frame is anchored where the robot stands at start-up.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, Shutdown, TimerAction
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from stretch_fold.recording import bag_process, new_run_dir

ARGS = {
    "table_source": "param",  # "param" (use table_z: the floor) | "measure" (head depth camera: a table)
    "table_z": "0.0",  # surface height (m) with table_source:=param; 0 = floor
    "layer_thickness": "0.002",  # real t-shirt layer
    "max_steps": "8",
    # triangle: lay the shirt collar toward the robot (nearest edge >= base_cloth_clearance off the base); the
    # robot folds the sleeves, then drives to the shirt's left (-x) side for the rest (needs ~0.6 m of
    # clear floor there). rectangle: the same lay-out and robot moves; sleeves in, left half onto the
    # right, collar down to the hem (five steps, ends a rectangle). classic: hem toward the robot,
    # the old seven-step fold.
    "fold_style": "triangle",  # sleeves over, hem corners into a triangle, tip to collar, letter fold, bottom up
    # Steps out of reach from where the robot parks: "bottom" drives around to beyond the hem
    # (rectangle: sleeves and shoulder from the collar, hem corner and collar-to-hem from the hem);
    # "side" folds them from the shirt's side.
    "far_stance": "bottom",
    # far_stance:=bottom: which end of the shirt to drive around. "forward" (ahead of the base): in the
    # lab the robot's cables trail behind/right of the base (operator, 2026-12-02). auto | forward | backward
    "bottom_route": "forward",
    "side_standoff": "0.25",  # m from the base centre to the cloth at the side stance
    "stance_gap": "0.08",  # m left between the base's side and the cloth it sees, once at a stance
    "last_grip_roll": "1.5708",  # rad: wrist roll for the last fold (the fingers grip the other way); 0 = off
    "lay_height_ratio": "0.3",  # carry peak / half the carry distance (lower = flatter folds)
    "pickup_lift": "0.02",  # m straight up after the pinch, before the carry
    "viewer": "true",  # open the "Fold view" window (annotated head camera; display only)
    "aim_looks": "true",
    # Lift height for look_mode:=front on the floor: the arm hangs in the camera's view, and the lower
    # it is, the less of the cloth near the robot it hides (0.35 hid the hem on 2026-12-01).
    "front_look_lift": "0.20",
    "look_mode": "front",  # "front" (one look from the parking spot) | "sides" (two looks, base drives +-0.6/0.9 m)
    "align_base": "false",  # true (tables only): square up to the table edge / close the gap before folding
    "grasp_dz": "0.0",  # grasp-centre height above the cloth top (m); floor 0.0 (-0.005 rammed the floor), table 0.012
    "skip_unreachable": "false",
    # m added to every grasp/place point along the base's heading: arm vs head-camera correction (0 = none)
    "grasp_offset_x": "0.0",
    "grasp_inset": "0.03",  # m in from the shirt's outline for fold_style:=rectangle grasps  # true: fold only the planned steps within reach (partial fold)
    # Wrist pitch for steps beyond the wrist-down reach (grasp centre 0.12-0.64 m out from the base
    # centre; -1.05 reaches 0.25-0.77 m). -1.57 = wrist down only.
    "reach_pitch": "-1.05",
    "towel_size": "0",  # m, side of a square towel (e.g. 0.32): sanity-checks the detection; 0 = off
    "cloth": "shirt",  # "shirt" | "towel" (square towel, folded into quarters)
    "segment": "table_depth",  # depth-gated colour-vs-table (pale cloth, small tables) | "saturation"
    "use_fixer": "false",
    "traj": "path",  # carry: "path" (smooth, sent as multi-point goals: no stop between moves) | "smooth" | "flat" | "gfold"
    "height_ratio": "1.0",
    # gripper_pos: lift grasp_check_lift after the pinch and check (grasp_vision below); a miss lets go,
    # re-perceives and retries. "none" never noticed an empty pinch (run 20261202-111505, first sleeve);
    # "record" checks and logs but folds anyway.
    # none (default): no empty-gripper frame before the grasp and no lift-and-check after it (~8 s a
    # grasp); the look before each grasp still moves it onto the cloth / flap (off_cloth, off_flap).
    "grasp_check": "none",
    # Grasp check after closing at the surface, lifting grasp_check_lift and closing again:
    #  - grasp_vision:=require: held if the gripper camera sees cloth hiding the surface under the
    #    fingers, compared with an empty-gripper frame taken at the same height just before the grasp;
    #    no usable image: kept (the fingers cannot feel a thin sleeve).
    #  - log / none: the fingers decide: held if they stop short of the empty close by more than the
    #    threshold (pinch_calibration: the first held grasp sets it; 0.002 rad until then).
    "pinch_calibration": "true",
    "grasp_held_margin": "0.005",
    "grasp_check_lift": "0.10",  # 5 cm left the fingertips too close to the floor for the camera
    "grasp_vision": "none",  # require: the gripper camera decides (with grasp_check:=gripper_pos)
    # At hover over each grasp the gripper camera finds the cloth's real edge: "correct" moves the
    # grasp to edge_inset in from it (the head camera's edge is good to ~2 cm) | "log" | "none"
    "edge_check": "correct",
    "edge_inset": "0.008",
    # Re-find each step's grasp and fold line on the cloth as it looks after the last fold (true), or
    # trust the fold model's predicted shape (false)
    "refind": "true",
    "gripper_camera": "true",  # start the D405 here (when grasp_vision or edge_check uses it); false if you run it yourself
    # Low surfaces (the floor): step the retracted arm down until it stops and never command the lift
    # below that. A bin at the foot of the mast or thick carpet stops it above where the URDF puts the
    # floor, and going lower trips "joint_lift contact detected". auto | always | never
    # Off by default: grasp and place descents already stop on contact (slowly, over their last 3 cm),
    # and probing with the retracted arm can land the gripper on the robot's own base.
    "touch_down": "never",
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
    params = {
        "table_source": lc("table_source"), "table_z": float(lc("table_z")),
        "layer_thickness": float(lc("layer_thickness")),
        "max_steps": int(lc("max_steps")), "fold_style": lc("fold_style"), "far_stance": lc("far_stance"), "bottom_route": lc("bottom_route"),
        "side_standoff": float(lc("side_standoff")), "stance_gap": float(lc("stance_gap")),
        "last_grip_roll": float(lc("last_grip_roll")), "lay_height_ratio": float(lc("lay_height_ratio")),
        "pickup_lift": float(lc("pickup_lift")), "cloth": lc("cloth"), "towel_size": float(lc("towel_size")), "skip_unreachable": lc("skip_unreachable") == "true", "grasp_inset": float(lc("grasp_inset")), "grasp_offset_x": float(lc("grasp_offset_x")), "grasp_dz": float(lc("grasp_dz")), "segment": lc("segment"), "align_base": lc("align_base") == "true",
        "aim_looks": lc("aim_looks") == "true", "look_mode": lc("look_mode"), "front_look_lift": float(lc("front_look_lift")), "use_fixer": lc("use_fixer") == "true", "traj": lc("traj"),
        "height_ratio": float(lc("height_ratio")), "grasp_check": lc("grasp_check"),
        "grasp_held_margin": float(lc("grasp_held_margin")), "out_dir": str(out), "record": True,
        "pinch_calibration": lc("pinch_calibration") == "true", "grasp_check_lift": float(lc("grasp_check_lift")),
        "grasp_vision": lc("grasp_vision"),
        "edge_check": lc("edge_check"), "edge_inset": float(lc("edge_inset")),
        "refind": lc("refind") == "true",
        "touch_down": lc("touch_down"), "reach_pitch": float(lc("reach_pitch")),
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
    if lc("gripper_camera") == "true" and (lc("grasp_vision") != "none" or lc("edge_check") != "none"):
        actions.append(_gripper_camera())
    if lc("record_bag") == "true":
        actions.insert(0, bag_process(out, camera=lc("record_camera") == "true"))
    print(f"[stretch_fold] recording this run to {out}")
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
                             + [OpaqueFunction(function=_setup)])
