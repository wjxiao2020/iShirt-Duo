"""Real robot: only the fold node. Start the driver and head camera first (on the robot):

    ros2 launch stretch_core stretch_driver.launch.py mode:=position
    ros2 launch stretch_core d435i_high_resolution.launch.py
    ros2 launch stretch_fold fold_robot.launch.py table_z:=0.74

Park the robot with its base under the table edge, arm side facing the table, the shirt laid
hem-toward-robot in front of it; odom starts where the driver was launched.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = {
        "table_z": "0.74",
        "layer_thickness": "0.002",  # real t-shirt layer
        "max_steps": "7",
        "out_dir": "/tmp/stretch_fold",
        "use_fixer": "false",
        "traj": "flat",
        "height_ratio": "1.0",
        "grasp_check": "gripper_pos",
        "grasp_held_margin": "0.05",  # re-measure on the robot: empty close vs a pinch of your shirt
    }
    decl = [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
    typed = {
        "table_z": ParameterValue(LaunchConfiguration("table_z"), value_type=float),
        "layer_thickness": ParameterValue(LaunchConfiguration("layer_thickness"), value_type=float),
        "max_steps": ParameterValue(LaunchConfiguration("max_steps"), value_type=int),
        "out_dir": LaunchConfiguration("out_dir"),
        "use_fixer": ParameterValue(LaunchConfiguration("use_fixer"), value_type=bool),
        "traj": LaunchConfiguration("traj"),
        "height_ratio": ParameterValue(LaunchConfiguration("height_ratio"), value_type=float),
        "grasp_check": LaunchConfiguration("grasp_check"),
        "grasp_held_margin": ParameterValue(LaunchConfiguration("grasp_held_margin"), value_type=float),
    }
    return LaunchDescription(decl + [
        Node(package="stretch_fold", executable="fold_node", output="screen", emulate_tty=True, parameters=[typed]),
    ])
