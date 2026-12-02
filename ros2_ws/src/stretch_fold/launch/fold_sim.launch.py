"""Sim: stretch_mujoco driver with the t-shirt scene + robot/joint state publishers + the fold node.

    ros2 launch stretch_fold fold_sim.launch.py [use_mujoco_viewer:=true] [use_rviz:=false]
        [shirt_args:="--yaw 10 --dx 0.02 --table-friction 1.2"] [fold_node:=true] [tag:=latest] [max_steps:=7]
        [traj:=flat|smooth|gfold] [height_ratio:=1.0] [grasp_check:=gripper_pos|record|none]
        [table_source:=measure|param] [reach_pitch:=-1.57] [record_bag:=false] [record_camera:=false] [notes:="..."]
        [shirt_args:="--from-run <recorded run dir>"]   # same shirt layout as a recorded run
        [shirt_args:="--table-z 0.68"]                  # a different table; the fold node measures it

The fold node is the same executable as on the real robot (fold_robot.launch.py).
"""

import os
import shutil

from ament_index_python import get_package_share_path
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable,
                            Shutdown, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from stretch_fold import repo_root
from stretch_fold.recording import bag_process


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)
    out = str(repo_root() / "sim" / "out" / "ros" / lc("tag"))
    os.makedirs(out, exist_ok=True)
    urdf = get_package_share_path("stretch_description") / "urdf" / "stretch_description_SE3_eoa_wrist_dw3_tool_sg3.xacro"
    robot_description = ParameterValue(Command(["xacro ", str(urdf)]), value_type=str)
    actions = [
        SetEnvironmentVariable("FOLD_OUT", out),
        Node(package="joint_state_publisher", executable="joint_state_publisher", output="log",
             parameters=[{"source_list": ["/stretch/joint_states"]}, {"rate": 30.0},
                         {"robot_description": robot_description}],
             arguments=["--ros-args", "--log-level", "error"]),
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="log",
             parameters=[{"robot_description": robot_description}, {"publish_frequency": 30.0}],
             arguments=["--ros-args", "--log-level", "error"]),
        Node(package="stretch_fold", executable="sim_driver", output="screen", emulate_tty=True,
             arguments=lc("shirt_args").split(),
             remappings=[("cmd_vel", "/stretch/cmd_vel"), ("joint_states", "/stretch/joint_states")],
             parameters=[{"rate": 30.0, "timeout": 0.5, "broadcast_odom_tf": True, "fail_out_of_range_goal": False,
                          "mode": "position", "use_mujoco_viewer": lc("use_mujoco_viewer") == "true",
                          "use_cameras": True, "use_robocasa": False}]),
        Node(package="rviz2", executable="rviz2", output="log",
             arguments=["-d", str(get_package_share_path("stretch_simulation") / "rviz" / "stretch_sim.rviz")],
             condition=IfCondition(LaunchConfiguration("use_rviz"))),
    ]
    if lc("fold_node") == "true":
        fold = Node(package="stretch_fold", executable="fold_node", output="screen", emulate_tty=True,
                    parameters=[{"out_dir": out, "max_steps": int(lc("max_steps")),
                                 "use_fixer": lc("use_fixer") == "true", "traj": lc("traj"),
                                 "height_ratio": float(lc("height_ratio")), "grasp_check": lc("grasp_check"),
                                 "fold_style": lc("fold_style"),
                                 "table_source": lc("table_source"), "reach_pitch": float(lc("reach_pitch")),
                                 "record": True, "meta_shirt": "sim", "meta_surface": "sim", "meta_operator": "",
                                 "meta_notes": lc("notes") + (" " if lc("notes") else "") + f"shirt_args={lc('shirt_args')!r}"}])
        actions.append(TimerAction(period=5.0, actions=[fold]))
        # One run per launch: when the fold node finishes, take the sim down too (a second
        # sim driver on the same graph would answer the same action server).
        actions.append(RegisterEventHandler(OnProcessExit(target_action=fold, on_exit=[Shutdown(reason="fold finished")])))
    if lc("record_bag") == "true":
        # Sim runs reuse sim/out/ros/<tag>; rosbag2 refuses an existing output directory.
        shutil.rmtree(os.path.join(out, "bag"), ignore_errors=True)
        actions.append(bag_process(out, camera=lc("record_camera") == "true"))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("use_mujoco_viewer", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("use_rviz", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("fold_node", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("use_fixer", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("shirt_args", default_value="", description="sim_driver shirt args, e.g. '--yaw 10'"),
        DeclareLaunchArgument("max_steps", default_value="8"),
        DeclareLaunchArgument("fold_style", default_value="classic", choices=["classic", "triangle", "rectangle"],
                              description="triangle / rectangle: lay the shirt collar toward the robot (shirt_args:=\"--yaw 180\")"),
        DeclareLaunchArgument("tag", default_value="latest", description="output dir sim/out/ros/<tag>"),
        DeclareLaunchArgument("traj", default_value="flat", choices=["flat", "smooth", "gfold"], description="carry path"),
        DeclareLaunchArgument("height_ratio", default_value="1.0", description="g-fold peak height / grasp distance from the fold line"),
        DeclareLaunchArgument("grasp_check", default_value="gripper_pos", choices=["gripper_pos", "record", "none"]),
        DeclareLaunchArgument("table_source", default_value="measure", choices=["measure", "param"],
                              description="measure the table with the head depth camera, or use table_z=0.74"),
        DeclareLaunchArgument("reach_pitch", default_value="-1.57",
                              description="wrist pitch for steps beyond the wrist-down reach; -1.57 = off"),
        DeclareLaunchArgument("record_bag", default_value="false", choices=["true", "false"],
                              description="rosbag2 of joint states, odom, TF, driver status into <out>/bag"),
        DeclareLaunchArgument("record_camera", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("notes", default_value="", description="free text stored in run.json"),
        OpaqueFunction(function=_setup),
    ])
