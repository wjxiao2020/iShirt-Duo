"""StretchIO: the blocking robot primitives the fold uses, over the stretch_driver interfaces."""

from __future__ import annotations

import math

import numpy as np
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from stretch_fold.arm import PITCH_DOWN, ArmMixin
from stretch_fold.cameras import CameraMixin
from stretch_fold.driver import DriverMixin


class StretchIO(DriverMixin, ArmMixin, CameraMixin):
    """Blocking robot primitives on top of the stretch_driver interfaces (call from worker threads)."""

    def __init__(self, node: Node):
        self.node = node
        self.log = node.get_logger()
        p = node.get_parameter
        self.plan_frame = p("plan_frame").value
        self.base_frame = p("base_frame").value
        self.grasp_frame = p("grasp_frame").value
        self.table_z = p("table_z").value
        self.ext_max = p("arm_extension_max").value
        self.lift_range = tuple(p("lift_range").value)
        self.grip_joint = p("gripper_joint").value
        self.grip_open, self.grip_closed = p("gripper_open").value, p("gripper_closed").value
        self.jaw_roll_max_forward = math.radians(p("jaw_roll_max_forward").value)
        cbg = ReentrantCallbackGroup()
        self.fjt = ActionClient(node, FollowJointTrajectory, "/stretch_controller/follow_joint_trajectory", callback_group=cbg)
        self.mode_srv = node.create_client(Trigger, "/switch_to_position_mode", callback_group=cbg)
        self.tf = Buffer()
        self.origin = None  # (x, y, yaw) of the plan frame's origin in plan_frame (odom); None = odom as-is
        self.tf_listener = TransformListener(self.tf, node)
        self.bridge = CvBridge()
        self._js: JointState | None = None
        self._js_wall = 0.0
        self._odom: Odometry | None = None
        self.pitch = PITCH_DOWN  # wrist pitch the gantry moves use (set_pitch)
        self.offs: dict[float, np.ndarray] = {}  # wrist pitch -> gantry offset (calibrate)
        self._img: Image | None = None
        self._info: CameraInfo | None = None
        self._adepth: Image | None = None  # depth aligned to the colour image (segment=table_depth)
        self.last_aligned_depth = None  # metres, same pixels/K as the last capture() colour image
        self.ev = lambda kind, **d: None  # set by FoldTask to its run log
        node.create_subscription(JointState, p("joint_states_topic").value, self._on_js, 10, callback_group=cbg)
        node.create_subscription(Odometry, p("odom_topic").value, self._on_odom, 10, callback_group=cbg)
        # stretch_driver's state flags (volatile, re-published every cycle): the run waits for them
        # before its first goal (preflight) and a runstop stops it at the next goal.
        self._mode, self._homed, self._runstopped = None, None, None
        node.create_subscription(String, p("mode_topic").value, lambda m: setattr(self, "_mode", m.data), 1,
                                 callback_group=cbg)
        node.create_subscription(Bool, p("homed_topic").value, lambda m: setattr(self, "_homed", m.data), 1,
                                 callback_group=cbg)
        node.create_subscription(Bool, p("runstop_topic").value, lambda m: setattr(self, "_runstopped", m.data), 1,
                                 callback_group=cbg)
        self.driver_state_wait = p("driver_state_wait").value
        # Base gyro (stretch_driver's /imu_mobile_base): the heading for Reposition's turns (imu_yaw).
        self._imu_yaw, self._imu_t, self._imu_wall, self._gyro_bias = 0.0, None, 0.0, 0.0
        self.imu_sign = None  # +1 / -1 once a turn has matched odometry (FoldTask.check_imu_turn); None: unconfirmed
        self.imu_on = p("turn_heading").value == "imu"
        if self.imu_on:
            node.create_subscription(Imu, p("imu_topic").value, self._on_imu, qos_profile_sensor_data, callback_group=cbg)
        node.create_subscription(Image, p("image_topic").value, self._on_img, qos_profile_sensor_data, callback_group=cbg)
        node.create_subscription(CameraInfo, p("camera_info_topic").value, self._on_info, qos_profile_sensor_data, callback_group=cbg)
        node.create_subscription(Image, p("aligned_depth_topic").value, self._on_adepth, qos_profile_sensor_data,
                                 callback_group=cbg)
        self._gdepth: Image | None = None  # gripper camera (D405) depth, for the grasp check
        self._gdepth_info: CameraInfo | None = None
        if p("grasp_vision").value != "none":
            node.create_subscription(Image, p("gripper_depth_topic").value, lambda m: setattr(self, "_gdepth", m),
                                     qos_profile_sensor_data, callback_group=cbg)
            node.create_subscription(CameraInfo, p("gripper_depth_info_topic").value,
                                     lambda m: setattr(self, "_gdepth_info", m), qos_profile_sensor_data, callback_group=cbg)
        # The robot's URDF (latched by robot_state_publisher): base and gripper collision shapes
        # for measure_base_clear_lift.
        self._urdf: str | None = None
        node.create_subscription(String, "/robot_description", lambda m: setattr(self, "_urdf", m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL), callback_group=cbg)
