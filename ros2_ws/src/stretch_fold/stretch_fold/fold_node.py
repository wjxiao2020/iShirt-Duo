"""Fold executive: a py_trees behaviour tree over the standard stretch_driver interfaces.

Three layers (course L2): behaviours (StretchIO: joint goals, gantry moves, head looks),
an executive (the behaviour tree below: sequence / retry / verify / abort), and a planner
(geometry.plan_from_landmarks; optional inspect-and-fix planner fold.fixer).

Interfaces used (identical on the real robot, `stretch_driver` in position mode):
  action  /stretch_controller/follow_joint_trajectory  (control_msgs/FollowJointTrajectory)
  service /switch_to_position_mode                       (std_srvs/Trigger)
  topic   /stretch/joint_states                          (sensor_msgs/JointState)
  topic   /camera/color/image_raw + /camera/color/camera_info
  topic   /camera/depth/image_rect_raw + /camera/depth/camera_info   (table measurement)
  TF      odom -> base_link -> ... -> camera_color_optical_frame, link_grasp_center

Tree:
  FoldShirt (sequence)
    PositionMode
    AnchorHere               plan from the robot's current pose (not the driver's start pose)
    CalibrateGripper         empty close -> finger position for the grasp check
    Retry(MeasureTable)      head depth image -> table height + near edge (fold.table)
    AlignToTable
    CalibrateReach           reach_pitch: gantry offset of the forward-pitched wrist (reaches further out)
    TouchDown                low surfaces: lower the arm until it stops -> lowest lift / grasp height, per wrist pitch
    Retry(Perceive)          two head looks -> fused table-plane mask -> landmarks
    Plan                     landmarks -> 7 pick-place steps over 5 fold lines
    Folds (sequence)
      <step k> (sequence): CheckReach, Retry(PickPlace), Verify
    FinalInspect
"""

from __future__ import annotations

import json
import math
import pathlib
import threading
import time
import traceback

import numpy as np
import py_trees
import py_trees_ros
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from stretch_fold import geometry as G
from stretch_fold import edge_check as EC
from stretch_fold import refind as RF
from stretch_fold import grasp_vision as GV
from stretch_fold import robot_model as RM
from stretch_fold import view as V
from stretch_fold import runlog as RL
from stretch_fold import repo_root, use_fold_lib

use_fold_lib()
from fold import perception as P  # noqa: E402  (shared classical perception library)
from fold import table as TB  # noqa: E402  (table height / edge from depth)

PITCH_DOWN = -1.57


class MotionError(RuntimeError):
    pass


class Unreachable(MotionError):
    pass


class Contact(MotionError):
    """The driver aborted a goal on a guarded contact ("<joint> contact detected", error_code 100)."""

    def __init__(self, msg, joint):
        super().__init__(msg)
        self.joint = joint


CONTACT_ERROR = 100  # stretch_core joint_trajectory_server: guarded contact detected


def contact_joint(error_code, error_string):
    """Joint named in a driver contact abort ("joint_lift contact detected."), else None."""
    if error_code != CONTACT_ERROR or "contact detected" not in (error_string or ""):
        return None
    return error_string.split("contact detected")[0].strip(" '\".")


class GraspMiss(RuntimeError):
    """The planned grasp point is not on the cloth (cloth moved, or perception was off)."""


# ----------------------------------------------------------------------------- behaviours


class StretchIO:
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
        self.roll = 0.0  # wrist roll the gantry moves keep (set_roll): turns the fingers about their own axis
        self.offs: dict[float, np.ndarray] = {}  # wrist pitch -> gantry offset (calibrate)
        self.lift_min: dict[float, float] = {}  # wrist pitch -> lowest lift found by touch_down
        self._img: Image | None = None
        self._info: CameraInfo | None = None
        self._depth: Image | None = None
        self._depth_info: CameraInfo | None = None
        self._adepth: Image | None = None  # depth aligned to the colour image (segment=table_depth)
        self.last_aligned_depth = None  # metres, same pixels/K as the last capture() colour image
        self.want_aligned_depth = p("segment").value == "table_depth"
        self.ev = lambda kind, **d: None  # set by FoldTask to its run log
        node.create_subscription(JointState, p("joint_states_topic").value, self._on_js, 10, callback_group=cbg)
        node.create_subscription(Odometry, p("odom_topic").value, self._on_odom, 10, callback_group=cbg)
        # Base gyro (stretch_driver's /imu_mobile_base): the heading for Reposition's turns (imu_yaw).
        self._imu_yaw, self._imu_t, self._imu_wall, self._gyro_bias = 0.0, None, 0.0, 0.0
        self.imu_sign = None  # +1 / -1 once a turn has matched odometry (FoldTask.check_imu_turn); None: unconfirmed
        self.imu_on = p("turn_heading").value == "imu"
        if self.imu_on:
            node.create_subscription(Imu, p("imu_topic").value, self._on_imu, qos_profile_sensor_data, callback_group=cbg)
        node.create_subscription(Image, p("image_topic").value, self._on_img, qos_profile_sensor_data, callback_group=cbg)
        node.create_subscription(CameraInfo, p("camera_info_topic").value, self._on_info, qos_profile_sensor_data, callback_group=cbg)
        if p("table_source").value == "measure":
            node.create_subscription(Image, p("depth_topic").value, self._on_depth, qos_profile_sensor_data, callback_group=cbg)
            node.create_subscription(CameraInfo, p("depth_info_topic").value, self._on_depth_info, qos_profile_sensor_data,
                                     callback_group=cbg)
        if self.want_aligned_depth:
            node.create_subscription(Image, p("aligned_depth_topic").value, self._on_adepth, qos_profile_sensor_data,
                                     callback_group=cbg)
        self._gdepth: Image | None = None  # gripper camera (D405) depth, for the grasp check
        self._gdepth_info: CameraInfo | None = None
        self._gimg: Image | None = None  # gripper camera colour, for the edge check (FoldTask.edge_correct)
        self._ginfo: CameraInfo | None = None
        if p("grasp_vision").value != "none" or p("edge_check").value != "none":
            node.create_subscription(Image, p("gripper_depth_topic").value, lambda m: setattr(self, "_gdepth", m),
                                     qos_profile_sensor_data, callback_group=cbg)
            node.create_subscription(CameraInfo, p("gripper_depth_info_topic").value,
                                     lambda m: setattr(self, "_gdepth_info", m), qos_profile_sensor_data, callback_group=cbg)
        if p("edge_check").value != "none":
            # The D405's colour comes off its depth module, so realsense-ros may publish it rectified
            # (image_rect_raw) or as image_raw: listen to both, use whichever arrives.
            ct = p("gripper_color_topic").value
            for topic in dict.fromkeys([ct, ct.replace("image_rect_raw", "image_raw"), ct.replace("image_raw", "image_rect_raw")]):
                node.create_subscription(Image, topic, lambda m: setattr(self, "_gimg", m),
                                         qos_profile_sensor_data, callback_group=cbg)
            node.create_subscription(CameraInfo, p("gripper_color_info_topic").value,
                                     lambda m: setattr(self, "_ginfo", m), qos_profile_sensor_data, callback_group=cbg)
        # The robot's URDF (latched by robot_state_publisher): base and gripper collision shapes
        # for measure_base_clear_lift.
        self._urdf: str | None = None
        node.create_subscription(String, "/robot_description", lambda m: setattr(self, "_urdf", m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL), callback_group=cbg)

    def _on_js(self, m):
        self._js, self._js_wall = m, time.time()

    def _on_odom(self, m):
        self._odom = m

    GYRO_STILL = 0.01  # rad/s: odometry turning slower than this counts as still (gyro bias update)

    def _on_imu(self, m):
        """Integrate the base gyro's yaw rate. While odometry says the base is not turning, the
        reading is bias: track it (slowly) and take it off, so a minute's move does not drift."""
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9 or time.time()
        gz = float(m.angular_velocity.z)
        od = self._odom
        if od is not None and abs(od.twist.twist.angular.z) < self.GYRO_STILL and abs(gz - self._gyro_bias) < 0.05:
            self._gyro_bias += 0.02 * (gz - self._gyro_bias)
        if self._imu_t is not None and 0.0 < t - self._imu_t < 0.2:
            self._imu_yaw += (gz - self._gyro_bias) * (t - self._imu_t)
        self._imu_t, self._imu_wall = t, time.time()

    def imu_yaw(self):
        """Integrated base gyro yaw (rad, unbounded), or None: IMU off, silent for 0.5 s, or
        found not to match the turns (FoldTask.check_imu_turn turns imu_on off)."""
        if not self.imu_on or self._imu_t is None or time.time() - self._imu_wall > 0.5:
            return None
        return self._imu_yaw

    def _on_img(self, m):
        self._img = m

    def _on_info(self, m):
        self._info = m

    def _on_depth(self, m):
        self._depth = m

    def _on_depth_info(self, m):
        self._depth_info = m

    def _on_adepth(self, m):
        self._adepth = m

    def _depth_m(self, img):
        depth = self.bridge.imgmsg_to_cv2(img, desired_encoding="passthrough").astype(float)
        if img.encoding in ("16UC1", "mono16"):
            depth *= 0.001
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        return depth

    def _aligned_depth_after(self, t_still, shape, timeout=10.0):
        """First aligned depth frame stamped after t_still (the robot is at rest by then)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            d = self._adepth
            if d is not None and Time.from_msg(d.header.stamp) > t_still:
                depth = self._depth_m(d)
                if depth.shape != tuple(shape[:2]):
                    raise MotionError(f"aligned depth {depth.shape} does not match colour {tuple(shape[:2])}")
                return depth
            time.sleep(0.05)
        raise MotionError("no aligned depth image (is the camera launched with depth aligned to colour?)")

    # ---- low level
    @staticmethod
    def _wait(fut, timeout):
        """Poll a future that the executor threads complete (no done-callback race)."""
        t0 = time.time()
        while not fut.done():
            if time.time() - t0 > timeout:
                raise MotionError(f"timed out after {timeout:.0f} s waiting for the driver")
            time.sleep(0.02)
        return fut.result()

    def position_mode(self):
        if not self.mode_srv.wait_for_service(timeout_sec=900.0):  # sim startup can take minutes on a loaded machine
            raise MotionError("/switch_to_position_mode not available")
        r = self._wait(self.mode_srv.call_async(Trigger.Request()), 10.0)
        self.log.info(f"position mode: {r.success} {r.message}")
        return True

    def joint(self, name):
        js = self._js
        if js is None or name not in js.name:
            raise MotionError(f"no joint state for {name}")
        return js.position[js.name.index(name)]

    LOOSE_JOINTS = {"joint_wrist_yaw", "joint_wrist_pitch", "joint_wrist_roll", "joint_head_pan", "joint_head_tilt"}
    LOOSE_TOL = 0.1  # rad
    ARM_MIN = 0.01  # m: lowest wrist_extension ever commanded (0.0 is the end stop)
    RETRACT_OK = 0.10  # m: a retract stopped by contact detection this close to the end stop is stowed
    STALE_CONTACT_S = 0.3  # a lift/arm contact abort this fast, with the joint unmoved, is a leftover flag
    CONTACT_RETRIES_UP = 4  # re-sends of a lift goal away from the floor after a stale contact abort
    CONTACT_RETRIES_DOWN = 1  # ... toward the floor (there the contact may be real: resting on it)

    CONTACT_RETRY_JOINTS = ("joint_lift", "wrist_extension")  # joints whose stale contact flags get re-sent

    def _joint_now(self, name):
        try:
            return float(self.joint(name))
        except MotionError:
            return None

    def _lift_now(self):
        return self._joint_now("joint_lift")

    def _execute(self, goal):
        """Send one goal and wait for its result: (ok, status, error_code, error_string, seconds)."""
        gh = self._wait(self.fjt.send_goal_async(goal), 60.0)
        if not gh.accepted:
            raise MotionError(f"goal rejected: {dict(zip(goal.trajectory.joint_names, goal.trajectory.points[0].positions))}")
        t_send = time.time()
        res = self._wait(gh.get_result_async(), 300.0)
        status, code = int(res.status), int(res.result.error_code)
        return (status == GoalStatus.STATUS_SUCCEEDED and code == 0, status, code, res.result.error_string,
                round(time.time() - t_send, 2))

    def send(self, joints: dict, duration=2.0, settle=True, speed=None):
        """One FollowJointTrajectory goal (single point). Raises MotionError unless SUCCEEDED.

        stretch_driver in position mode ignores `duration` (time_from_start): each joint moves at
        its default speed unless the point carries velocities. speed={joint: m/s or rad/s} sets
        them; it must name every joint in the goal (the driver reads one velocity per joint)."""
        if not self.fjt.wait_for_server(timeout_sec=120.0):
            raise MotionError("follow_joint_trajectory server not available")
        if "wrist_extension" in joints and joints["wrist_extension"] <= 0.02:
            # Arm already (nearly) retracted against its end stop: even a few-mm goal there can
            # trip "wrist_extension contact detected". Leave the arm where it is.
            try:
                if abs(self.joint("wrist_extension") - joints["wrist_extension"]) < 0.015:
                    joints = {k: v for k, v in joints.items() if k != "wrist_extension"}
                    if not joints:
                        return
            except MotionError:
                pass
        if "wrist_extension" in joints and joints["wrist_extension"] < self.ARM_MIN:
            # Fully retracted is the arm's hard stop: commanding 0.0 there trips the driver's
            # contact detection ("wrist_extension contact detected") without moving.
            joints = {**joints, "wrist_extension": self.ARM_MIN}
        if speed is not None:
            missing = [k for k in joints if k not in speed]
            if missing:
                raise ValueError(f"speed given without {missing}")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(joints)
        sec = max(duration, 0.1)
        goal.trajectory.points = [JointTrajectoryPoint(
            positions=[float(v) for v in joints.values()],
            velocities=[] if speed is None else [float(abs(speed[k])) for k in joints],
            time_from_start=DurationMsg(sec=int(sec), nanosec=int((sec % 1) * 1e9)))]
        q0 = {j: self._joint_now(j) for j in self.CONTACT_RETRY_JOINTS if j in joints}
        for attempt in range(self.CONTACT_RETRIES_UP + 1):
            ok, status, code, err, dt = self._execute(goal)
            self.ev("cmd", joints=joints, duration=sec, status=status, error_code=code, dt=dt,
                    **({} if speed is None else {"speed": {k: speed[k] for k in joints}}))
            cj = None if ok else contact_joint(code, err)
            if q0.get(cj) is None:
                break
            # The driver checks a joint's guarded-contact flag right after queuing the new move,
            # so a flag left over from an earlier contact (even one in a previous run) fails the
            # next goal for that joint within ~0.02 s without moving it. Re-sending a moment later
            # works. A goal that moved before stopping hit something real: raise it to the caller
            # (lower_to treats a lift contact as touching down).
            q1 = self._joint_now(cj)
            stale = dt < self.STALE_CONTACT_S and q1 is not None and abs(q1 - q0[cj]) < 0.002
            # Lift up: away from whatever is under the arm. The arm has no floor to press into.
            up = cj == "wrist_extension" or joints[cj] > q0[cj] + 0.002
            if not stale or attempt >= (self.CONTACT_RETRIES_UP if up else self.CONTACT_RETRIES_DOWN):
                break
            # First re-send sooner (most stale flags clear at once: 4 in run 141711, each costing the wait);
            # later ones as before (1.0, 1.5, ... s), so a flag that lingers still gets the same total time.
            wait = 0.25 if attempt == 0 else 0.5 * (attempt + 1)
            self.log.warn(f"{cj} goal {joints[cj]:.3f} failed on a stale contact flag after {dt:.2f} s "
                          f"(still at {q1:.3f}); re-sending in {wait:.1f} s")
            self.ev("contact_retry", joints=joints, joint=cj, attempt=attempt + 1, lift=q1, up=up, wait=wait)
            time.sleep(wait)
        if not ok and cj == "wrist_extension" and joints["wrist_extension"] <= self.ARM_MIN + 1e-6:
            # Retracting to the end stop, the arm's contact detection trips a few cm short (seen
            # at 4.5 cm, lift high, nothing in the way). That is stowed: finish the rest of the goal.
            ext = self._joint_now("wrist_extension")
            if ext is not None and ext <= self.RETRACT_OK:
                self.log.warn(f"arm stopped retracting at {ext:.3f} m (contact detection); counting it as retracted")
                self.ev("retract_short", ext=ext, joints=joints)
                rest = {k: v for k, v in joints.items() if k != "wrist_extension"}
                if rest:
                    self.send(rest, duration=duration, settle=settle,
                              speed=None if speed is None else {k: speed[k] for k in rest})
                return
        if not ok:
            # Wrist/head goal that timed out just short of its target (a cable or the robot's own
            # lift can hold the wrist a few degrees off): close enough to keep going.
            if code == -4 and set(joints) <= self.LOOSE_JOINTS:
                off = {k: abs(self.joint(k) - v) for k, v in joints.items()}
                if max(off.values()) < self.LOOSE_TOL:
                    self.log.warn(f"goal timed out but within {self.LOOSE_TOL} rad, continuing: "
                                  + ", ".join(f"{k} off {d:.3f}" for k, d in off.items()))
                    self.ev("cmd_loose_ok", joints=joints, off=off)
                    return
            msg = f"goal ended status={status} error_code={code} '{err}' for {list(joints)}"
            if cj:
                raise Contact(msg, cj)
            raise MotionError(msg)
        if settle:
            for attempt in range(2):  # one re-send at most
                r = self.wait_settled(targets=joints)
                if r != "off_target" or attempt == 1:
                    break
                # Joints are at rest away from the target: the command was dropped (the sim's
                # command channel can lose writes) or the joint is blocked. Re-send.
                self.log.warn(f"at rest off target: {self._off}; re-sending (attempt {attempt + 1})")
                gh = self._wait(self.fjt.send_goal_async(goal), 60.0)
                if gh.accepted:
                    self._wait(gh.get_result_async(), 300.0)

    def wait_settled(self, targets=None, base_goal=None, timeout=120.0):
        """Block until the commanded joints are at their targets and nothing is moving.

        Uses joint/odom *velocities* and target tolerances, not wall-clock stillness, so it
        stays correct when the simulator runs slower than real time. Driver goals can
        return before the motion is finished (the sim driver times out after 5 s wall).
        """
        t0, still, off, stuck_since = time.time(), 0, 0, None
        while time.time() - t0 < timeout:
            js, odom = self._js, self._odom
            if js is None or self._js_wall < t0:
                time.sleep(0.05)
                continue
            ok = True
            for n, v in (targets or {}).items():
                if n in js.name and n != self.grip_joint:  # a closed pinch stops on the cloth
                    tol = 0.02 if n in ("wrist_extension", "joint_lift") else 0.05  # lift sags ~1-1.5 cm under gravity in sim
                    q = js.position[js.name.index(n)]
                    if abs(q - v) > tol:
                        ok = False
                        self._off = f"{n}={q:.3f} (target {v:.3f})"
            vel = np.nan_to_num(np.abs(np.asarray(js.velocity, float))) if len(js.velocity) else np.zeros(1)
            base_v = abs(odom.twist.twist.linear.x) + abs(odom.twist.twist.angular.z) if odom else 0.0
            moving = vel.max() > 0.01 or base_v > 0.005
            if base_goal is not None:
                bx = self.base_xy_yaw()
                rem = float(np.linalg.norm(bx[:2] - base_goal))
                if rem > 0.02:
                    ok = False
                    if not moving:  # base command lost or blocked: give up after a while
                        stuck_since = stuck_since or time.time()
                        if time.time() - stuck_since > 20.0:
                            self.log.warn(f"base stopped {rem*100:.1f} cm short")
                            return False
            if ok and not moving:
                still += 1
                if still >= 3:
                    return True
            else:
                still = 0
            if not ok and not moving and targets and base_goal is None:
                off += 1
                if off >= 15:
                    return "off_target"
            else:
                off = 0
            time.sleep(0.1)
        self.log.warn(f"wait_settled: timed out (targets {list(targets or {})})")
        return False

    def lookup(self, target, source, stamp=None, timeout=1.0):
        try:
            tr = self.tf.lookup_transform(target, source, stamp or Time(), timeout=Duration(seconds=timeout))
        except Exception:
            if stamp is None:
                raise
            tr = self.tf.lookup_transform(target, source, Time(), timeout=Duration(seconds=timeout))
        q, t = tr.transform.rotation, tr.transform.translation
        R, t = G.quat_to_R(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])
        if target == self.plan_frame and self.origin is not None:
            # Express in the re-anchored plan frame (see reanchor()): p' = Rz(-yaw0) (p - p0)
            x0, y0, yaw0 = self.origin
            c, s_ = math.cos(-yaw0), math.sin(-yaw0)
            Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
            R, t = Rz @ R, Rz @ (t - np.array([x0, y0, 0.0]))
        return R, t

    def reanchor(self):
        """Make the base's current pose the plan-frame origin (like restarting the driver here).
        Everything (base_x looks, heading hold, perception grid) is relative to this pose."""
        self.origin = None
        R, t = self.lookup(self.plan_frame, self.base_frame)
        self.origin = (float(t[0]), float(t[1]), math.atan2(R[1, 0], R[0, 0]))
        self.ev("reanchor", origin_in_odom=list(self.origin))
        return self.origin

    def wait_for_tf(self, timeout=20.0):
        """Block until TF connects the plan frame to the base and the gripper. Right after start-up
        the listener has not heard robot_state_publisher yet; with grasp_check:=none nothing else
        filled that gap and CalibrateReach failed 3 s in ("link_grasp_center ... does not exist")."""
        t0 = time.time()
        for frame in (self.base_frame, self.grasp_frame):
            while True:
                try:
                    self.lookup(self.plan_frame, frame, timeout=0.5)
                    break
                except Exception as e:  # noqa: BLE001  (tf2 raises several lookup/connectivity types)
                    if time.time() - t0 > timeout:
                        raise MotionError(f"no TF {self.plan_frame} -> {frame} after {timeout:.0f} s "
                                          f"(driver running with broadcast_odom_tf:=True?): {e}") from e
                    time.sleep(0.2)
        self.log.info(f"TF ready after {time.time() - t0:.1f} s")

    def anchor_here(self):
        """Start of a run: plan from where the robot is parked now, not from where the driver was
        launched. Without this, a robot moved between runs (driver left running) drives back to
        the driver's start pose and heading before its first look, often across the cloth."""
        self.wait_for_tf()
        R, t = self.lookup(self.plan_frame, self.base_frame)
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        self.log.info(f"anchor: planning from the current pose ({float(np.hypot(t[0], t[1])):.2f} m, "
                      f"{yaw:+.0f} deg from where the driver started)")
        self.reanchor()
        return True

    def rotate_base(self, ang):
        """Rotate in place by ang (rad, + = counter-clockwise), in <= 0.8 rad goals."""
        n = max(1, int(math.ceil(abs(ang) / 0.8)))
        for _ in range(n):
            bx = self.base_xy_yaw()
            self.send({"rotate_mobile_base": ang / n}, duration=max(1.0, abs(ang / n) / 0.3), settle=False)
            self.wait_settled(base_goal=bx[:2])

    ARM_FRAMES = ("link_wrist_yaw", "link_wrist_pitch", "link_wrist_roll", "link_gripper_s3_body")

    def arm_polyline(self):
        """Plan-frame xy of the wrist links and the grasp centre, wrist to fingertips (None if TF
        has none of them)."""
        pts = []
        for f in self.ARM_FRAMES + (self.grasp_frame,):
            try:
                pts.append(self.lookup(self.plan_frame, f, timeout=0.2)[1][:2])
            except Exception:  # noqa: BLE001
                pass
        return np.array(pts) if pts else None

    def grasp_point(self):
        return self.lookup(self.plan_frame, self.grasp_frame)[1]

    def base_xy_yaw(self):
        R, t = self.lookup(self.plan_frame, self.base_frame)
        return np.array([t[0], t[1], math.atan2(R[1, 0], R[0, 0])])

    # ---- primitives
    def gripper(self, closed: bool, settle=True):
        """settle=False: trust the driver's result (it waits for the fingers) instead of also
        waiting for three still joint-state readings (~0.3 s or more each way)."""
        if closed:
            self.send({self.grip_joint: self.grip_closed}, duration=0.8, settle=settle)
            return
        # Opening right after a hard squeeze sometimes stalls on the real gripper with a 0.8 s goal
        # (timeout, fingers stay shut); a slower goal opens it. Retry once before failing.
        for attempt in range(2):
            try:
                self.send({self.grip_joint: self.grip_open}, duration=1.5 if attempt == 0 else 3.0, settle=settle)
                return
            except MotionError as e:
                if "error_code=-4" not in str(e) or attempt == 1:
                    raise
                self.log.warn("gripper open timed out; retrying slower")

    def gripper_pos(self, settle_s=0.5):
        """Finger position after the gripper has come to rest (cloth between the fingers stops
        them short of the empty-close position)."""
        time.sleep(settle_s)
        return float(self.joint(self.grip_joint))

    def hold_heading(self, tol=0.01):
        """Rotate back to the start heading (yaw 0 in the plan frame). The base can only
        drive along its heading, so heading error turns into sideways (arm-axis) drift."""
        for _ in range(2):
            yaw = self.base_xy_yaw()[2]
            if abs(yaw) < tol:
                return
            self.send({"rotate_mobile_base": -yaw}, duration=1.0, settle=False)
            bx = self.base_xy_yaw()
            self.wait_settled(base_goal=bx[:2])

    BASE_CHUNK = 0.4  # m per translate goal: the real base is slower than 0.2 m/s and the driver times out at 10 s

    BASE_SPEED = 0.08  # m/s: slow base translates (faster ones slipped sideways with the arm out)
    BASE_SPEED_STOWED = 0.15  # m/s with the arm pulled in (looks, Reposition): 2.4 m at 0.08 was 35 s of run 141711
    STOWED_EXT = 0.05  # m: arm extension at or below which the base may use BASE_SPEED_STOWED

    def move_base_by(self, dx, hold=True):
        """hold=False: drive along the current heading without first turning back to yaw 0."""
        n = int(math.ceil(abs(dx) / self.BASE_CHUNK))
        if n > 1:
            for _ in range(n):
                self._move_base_by(dx / n, hold)
            return
        self._move_base_by(dx, hold)

    def _move_base_by(self, dx, hold=True):
        if abs(dx) > 0.002:
            if hold and abs(dx) > 0.05:
                self.hold_heading()
            bx, by, yaw = self.base_xy_yaw()
            v = self.base_speed()
            try:
                self.send({"translate_mobile_base": dx}, duration=max(1.0, abs(dx) / v), settle=False,
                          speed={"translate_mobile_base": v})
            except MotionError as e:
                # On carpet the base can stall a few cm short and the driver's 10 s goal timeout
                # fires; callers (move_base_to_x, approach) re-measure and correct, so continue.
                if "error_code=-4" not in str(e):
                    raise
                self.log.warn(f"base move {dx:+.3f} m timed out; continuing from where it stopped")
                self.ev("base_timeout", dx=dx)
            self.wait_settled(base_goal=np.array([bx + dx * math.cos(yaw), by + dx * math.sin(yaw)]))

    def base_speed(self):
        """BASE_SPEED, or BASE_SPEED_STOWED when the arm is pulled in (nothing out to swing)."""
        try:
            ext = self.joint("wrist_extension")
        except MotionError:
            return self.BASE_SPEED
        return self.BASE_SPEED_STOWED if ext <= self.STOWED_EXT else self.BASE_SPEED

    def move_base_to_x(self, x):
        """Drive along the base heading until base_link x (plan frame) ~= x."""
        for _ in range(3):
            bx, _, yaw = self.base_xy_yaw()
            d = (x - bx) / max(math.cos(yaw), 0.5)
            if abs(d) < 0.005:
                return
            self.move_base_by(d)

    # Gantry model: at a fixed wrist pitch (yaw 0), grasp centre (base frame) =
    #   offs[pitch] + (0, -extension, lift).  Each offset is measured from TF, not hard-coded.
    # Pointing down reaches 0.12-0.64 m out from the base centre on stretch-se3-3134; a forward
    # pitch (reach_pitch) moves the whole window out (-1.05: 0.25-0.77 m).
    def _base_frame(self, p):
        R, t = self.lookup(self.plan_frame, self.base_frame)
        return R.T @ (np.asarray(p, float) - t)

    def calibrate(self):
        """Measure the gantry offset at the current wrist pitch (self.pitch)."""
        pitch, yaw = self.joint("joint_wrist_pitch"), self.joint("joint_wrist_yaw")
        if abs(pitch - self.pitch) > 0.05 or abs(yaw) > 0.05:
            raise MotionError(f"cannot calibrate gantry: wrist at pitch {pitch:.2f}, yaw {yaw:.2f} "
                              f"(expected pitch {self.pitch:.2f}, yaw 0)")
        gc_b = self._base_frame(self.grasp_point())
        off = gc_b - np.array([0.0, -self.joint("wrist_extension"), self.joint("joint_lift")])
        self.offs[self.pitch] = off
        return off

    def set_pitch(self, pitch):
        """Wrist pitch for the gantry moves that follow, turned with the lift at the top (nothing
        under the gripper can be hit)."""
        if self.pitch == pitch and abs(self.joint("joint_wrist_pitch") - pitch) < 0.05:
            return
        if self.clear_lift is None:
            self._raise_clear()
        elif pitch < self.joint("joint_wrist_pitch") - 0.05:
            # Floor: no trip to the top of the mast. Turning back toward pointing down drops the
            # grasp centre ~12 cm, so start at least TURN_DOWN_Z above the surface; turning forward
            # raises it (and moves it out), so it can turn right where it is.
            if float(self.grasp_point()[2]) < self.table_z + self.TURN_DOWN_Z:
                self.lower_to(self.table_z + self.TURN_DOWN_Z)
            self._raise_clear(self.clear_lift)  # and clear of the base, should the arm be pulled in
        self.turn_wrist(pitch)

    def set_roll(self, roll):
        """Turn the fingers about their own axis (wrist roll) for the gantry moves that follow, and
        measure the gantry offset there (link_grasp_center sits close to the roll axis, but measure)."""
        if abs(self.roll - roll) < 1e-3 and abs(self.joint("joint_wrist_roll") - roll) < 0.05:
            return
        self.send({"joint_wrist_roll": float(roll)}, duration=1.5)
        self.roll = float(roll)
        self.calibrate()
        self.ev("wrist_roll", roll=self.roll, pitch=self.pitch, off=self.offs[self.pitch])

    TURN_DOWN_Z = 0.16  # m above the surface: lowest grasp-centre height for turning the wrist back down

    def turn_wrist(self, pitch):
        """Turn the wrist to `pitch` where it is and measure the gantry offset there. The caller
        keeps the gripper clear of the surface: from pointing down to -1.05 the grasp centre moves
        ~13 cm out and ~12 cm up, and back again the other way."""
        self.send({"joint_wrist_pitch": pitch, "joint_wrist_yaw": 0.0, "joint_wrist_roll": self.roll}, duration=1.5)
        self.pitch = pitch
        self.calibrate()
        self.ev("wrist_pitch", pitch=pitch, off=self.offs[pitch])

    def ik(self, p, pitch=None):
        """Plan-frame point -> (base forward move, extension, lift) for the gripper at `pitch`
        (default: the current one)."""
        pitch = self.pitch if pitch is None else pitch
        if pitch not in self.offs:
            if pitch != PITCH_DOWN:
                raise MotionError(f"no gantry offset measured at wrist pitch {pitch:.2f}")
            self.work_pose()
        off = self.offs[pitch]
        pb = self._base_frame(p)
        return pb[0] - off[0], off[1] - pb[1], pb[2] - off[2]

    def lift_lo(self, pitch=None):
        """Lowest lift allowed at this wrist pitch: lift_range, raised by what touch_down found."""
        pitch = self.pitch if pitch is None else pitch
        return max(self.lift_range[0], self.lift_min.get(pitch, self.lift_range[0]))

    def reachable(self, p, margin=0.0, pitch=None):
        _, ext, lift = self.ik(p, pitch)
        return (-margin <= ext <= self.ext_max + margin) and (self.lift_lo(pitch) <= lift <= self.lift_range[1])

    def move_to(self, p, order="auto", tol=0.004, max_corrections=4):
        """Gantry move of link_grasp_center to p (plan frame) at the current wrist pitch, closed
        loop on TF.

        Base drive -> x (base heading), arm extension -> -y (base frame), lift -> z.
        Explicit waypoints: going up = lift first, then translate; going down = translate,
        then lower. Then up to `max_corrections` corrections on the measured grasp point.
        """
        p = np.asarray(p, float)
        dx, ext, lift = self.ik(p)
        lo, hi = self.lift_lo(), self.lift_range[1]
        if not (-0.01 <= ext <= self.ext_max + 0.01) or not (lo - 0.01 <= lift <= hi + 0.01):
            raise Unreachable(f"target {np.round(p, 3)} needs extension {ext:.3f} / lift {lift:.3f}"
                              f" at wrist pitch {self.pitch:.2f}")
        ext, lift = float(np.clip(ext, 0.0, self.ext_max)), float(np.clip(lift, lo, hi))
        arm = {"wrist_extension": ext, "joint_wrist_pitch": self.pitch, "joint_wrist_yaw": 0.0, "joint_wrist_roll": self.roll}
        dur = 1.0 + 2.0 * float(np.linalg.norm(p - self.grasp_point()))
        going_up = lift > self.joint("joint_lift") + 0.005
        if order == "together":
            self.send({**arm, "joint_lift": lift}, duration=dur)
            self.move_base_by(dx)
        elif going_up:
            self.send({"joint_lift": lift}, duration=dur)
            self.send(arm, duration=dur)
            self.move_base_by(dx)
        else:
            self.send(arm, duration=dur)
            self.move_base_by(dx)
            self.send({"joint_lift": lift}, duration=dur)
        for _ in range(max_corrections):
            e = p - self.grasp_point()
            if np.linalg.norm(e) < tol:
                break
            self.calibrate()
            dx, ext, lift = self.ik(p)
            self.send({"wrist_extension": float(np.clip(ext, 0.0, self.ext_max)),
                       "joint_lift": float(np.clip(lift, lo, hi))}, duration=1.0)
            self.move_base_by(dx)
        return float(np.linalg.norm(p - self.grasp_point()))

    CARRY_SPEED = 0.08  # m/s: grasp-centre speed of a glide (smooth carry)
    GLIDE_MAX_S = 6.0  # s per glide goal, under stretch_driver's 10 s goal timeout
    GLIDE_MIN_SPEED = 0.005  # driver speeds below this are left out (the joint barely moves)

    def glide_plan(self, p):
        """Joint goals for one straight move of the grasp centre to p: arm, lift and base together.
        [(joints, speed, seconds, base dx)], one per segment of at most GLIDE_MAX_S. Each joint's
        speed is its share of the move, so all of them start and stop together."""
        p = np.asarray(p, float)
        dx, ext, lift = self.ik(p)
        lo, hi = self.lift_lo(), self.lift_range[1]
        if not (-0.01 <= ext <= self.ext_max + 0.01) or not (lo - 0.01 <= lift <= hi + 0.01):
            raise Unreachable(f"glide target {np.round(p, 3)} needs extension {ext:.3f} / lift {lift:.3f}"
                              f" at wrist pitch {self.pitch:.2f}")
        ext, lift = float(np.clip(ext, 0.0, self.ext_max)), float(np.clip(lift, lo, hi))
        e0, l0 = self.joint("wrist_extension"), self.joint("joint_lift")
        d = np.array([dx, ext - e0, lift - l0])
        dist = float(np.linalg.norm(d))
        total = dist / self.CARRY_SPEED
        n = max(1, int(math.ceil(total / self.GLIDE_MAX_S)), int(math.ceil(abs(dx) / self.BASE_CHUNK)))
        sec = max(total / n, 1.0)
        plan = []
        for i in range(1, n + 1):
            seg = d / n
            joints, speed = {}, {}
            for name, delta, target in (("translate_mobile_base", seg[0], seg[0]),
                                        ("wrist_extension", seg[1], e0 + i * seg[1]),
                                        ("joint_lift", seg[2], l0 + i * seg[2])):
                v = abs(delta) / sec
                if v >= self.GLIDE_MIN_SPEED:
                    joints[name], speed[name] = float(target), v
            plan.append((joints, speed, sec, float(seg[0]) if "translate_mobile_base" in joints else 0.0))
        return plan

    def glide_to(self, p):
        """Carry the grasp centre to p in one smooth move (see glide_plan); no closed-loop
        correction here, the caller follows with move_to."""
        self.hold_heading()
        for joints, speed, sec, dx in self.glide_plan(p):
            if not joints:
                continue
            bx, by, yaw = self.base_xy_yaw()
            try:
                self.send(joints, duration=sec, settle=False, speed=speed)
            except MotionError as e:
                if "error_code=-4" not in str(e):  # base stalled short: move_to corrects
                    raise
                self.log.warn(f"glide segment timed out; continuing from where it stopped")
                self.ev("glide_timeout", joints=joints)
            self.wait_settled(targets={k: v for k, v in joints.items() if k != "translate_mobile_base"},
                              base_goal=np.array([bx + dx * math.cos(yaw), by + dx * math.sin(yaw)]) if dx else None)

    PATH_MIN_SPEED = 0.02  # m/s for a joint that barely moves in a path point (0 would stall it)
    PATH_MIN_S = 0.5  # s: shortest path point

    # m: stretch_driver drops a base value np.isclose to 0 (atol 1e-8) from that point, and then its
    # feedback_callback raises KeyError('translate_mobile_base') mid-goal: rclpy aborts the goal
    # (status 6, error_code 0, no message). Runs 20261207-170459 and -170841 lost the carry that way
    # on its straight-down last point. A base path keeps the base in every point at least this far
    # (far inside the driver's 5 mm "reached"), so the point is reached at once instead.
    BASE_KEEP_M = 1e-5

    def path_plan(self, pts):
        """Grasp-centre waypoints [(plan-frame xyz, speed m/s)] -> the points of one multi-point
        position-mode goal: [(joints, speed, seconds)], joints absolute except translate_mobile_base
        (the driver takes it relative to where the base is when that point starts). Each straight
        segment is split so a point stays under GLIDE_MAX_S (the driver's 10 s limit is per point)
        and BASE_CHUNK; every joint's speed is its share of the segment, so they finish together.
        The base drives along its heading: call hold_heading first."""
        lo, hi = self.lift_lo(), self.lift_range[1]
        e_prev, l_prev, x_prev = self.joint("wrist_extension"), self.joint("joint_lift"), 0.0
        segs = []
        for p, v in pts:
            p = np.asarray(p, float)
            dx, ext, lift = self.ik(p)  # dx: base move from where the base is now
            if not (-0.01 <= ext <= self.ext_max + 0.01) or not (lo - 0.01 <= lift <= hi + 0.01):
                raise Unreachable(f"path point {np.round(p, 3)} needs extension {ext:.3f} / lift {lift:.3f}"
                                  f" at wrist pitch {self.pitch:.2f}")
            ext, lift = float(np.clip(ext, self.ARM_MIN, self.ext_max)), float(np.clip(lift, lo, hi))
            segs.append((np.array([dx - x_prev, ext - e_prev, lift - l_prev]), ext, lift, v))
            e_prev, l_prev, x_prev = ext, lift, dx
        base = any(abs(d[0]) > 0.002 for d, *_ in segs)
        vb = self.base_speed()
        out = []
        for d, ext, lift, v in segs:
            dist = float(np.linalg.norm(d if base else d[1:]))
            if dist < 0.001:
                continue
            n = max(1, int(math.ceil(dist / v / self.GLIDE_MAX_S)), int(math.ceil(abs(d[0]) / self.BASE_CHUNK)) if base else 1)
            sec = max(dist / v / n, abs(d[0]) / n / vb if base else 0.0, self.PATH_MIN_S)
            e1, l1 = ext - d[1], lift - d[2]
            for i in range(1, n + 1):
                joints = {"wrist_extension": e1 + i * d[1] / n, "joint_lift": l1 + i * d[2] / n}
                speed = {"wrist_extension": abs(d[1]) / n / sec, "joint_lift": abs(d[2]) / n / sec}
                if base:
                    db = d[0] / n
                    if abs(db) < self.BASE_KEEP_M:
                        db = math.copysign(self.BASE_KEEP_M, db)
                    joints["translate_mobile_base"], speed["translate_mobile_base"] = db, abs(db) / sec
                speed = {k: float(max(sp, self.PATH_MIN_SPEED)) for k, sp in speed.items()}
                out.append(({k: float(q) for k, q in joints.items()}, speed, sec))
        return out

    def send_path(self, plan):
        """One FollowJointTrajectory goal through every point of `plan` (path_plan). stretch_driver
        in position mode moves to each point and starts the next as soon as it is reached, inside
        the driver: no result round trip, no settle wait between points. Raises like send()."""
        if not plan:
            return
        if not self.fjt.wait_for_server(timeout_sec=120.0):
            raise MotionError("follow_joint_trajectory server not available")
        names = list(plan[0][0])
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = names
        t = 0.0
        for joints, speed, sec in plan:
            t += sec
            goal.trajectory.points.append(JointTrajectoryPoint(
                positions=[float(joints[k]) for k in names], velocities=[float(speed[k]) for k in names],
                time_from_start=DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))))
        q0 = {j: self._joint_now(j) for j in self.CONTACT_RETRY_JOINTS if j in names}
        for attempt in range(2):
            ok, status, code, err, dt = self._execute(goal)
            self.ev("cmd_path", joints=names, points=[j for j, _, _ in plan], planned_s=round(t, 2),
                    status=status, error_code=code, dt=dt)
            cj = None if ok else contact_joint(code, err)
            if ok or q0.get(cj) is None or attempt:
                break
            q1 = self._joint_now(cj)
            if not (dt < self.STALE_CONTACT_S and q1 is not None and abs(q1 - q0[cj]) < 0.002):
                break
            self.log.warn(f"{cj} path failed on a stale contact flag after {dt:.2f} s; re-sending")
            self.ev("contact_retry", joints=names, joint=cj, attempt=1, path=True)
            time.sleep(0.25)
        if not ok:
            msg = f"path goal ended status={status} error_code={code} '{err}' for {names}"
            if cj:
                raise Contact(msg, cj)
            raise MotionError(msg)

    def follow(self, pts):
        """Move the grasp centre through [(xyz, speed)] in one goal (path_plan, send_path)."""
        self.send_path(self.path_plan(pts))

    SLOW_ZONE = 0.03  # m: a guarded descent (allow_contact) covers its last few cm slowly ...
    SLOW_SPEED = 0.02  # m/s: ... so the driver's contact detection stops the lift before it presses hard
    DROP_SPEED = 0.15  # m/s: long lift moves toward the floor (TouchDown's approach)

    def lower_to(self, z, tol=0.003, allow_contact=False, slow_zone=None):
        """Vertical move with the lift only. xy corrections happen at hover height, never with
        the fingertips on the table (dragging them there yaws and shoves the base).

        Returns "reached", "limit" (stopped at the lowest lift allowed, see touch_down) or
        "contact". allow_contact=True (grasp and place descents): a lift contact on the way down
        means the fingertips (or the carriage, on something at the foot of the mast) are on the
        surface, which is as low as the pinch can go, so stop there instead of failing. Such a
        descent goes at normal speed to slow_zone (SLOW_ZONE) above z, then the rest at SLOW_SPEED."""
        slow_zone = self.SLOW_ZONE if slow_zone is None else slow_zone
        slow = allow_contact and slow_zone > 0
        if slow and float(self.grasp_point()[2]) - z > slow_zone + tol:
            r = self.lower_to(z + slow_zone, tol=tol, allow_contact=True, slow_zone=0)
            if r != "reached":
                return r
        for _ in range(3):
            e = z - self.grasp_point()[2]
            if abs(e) < tol:
                return "reached"
            q = self.joint("joint_lift")
            cmd = float(np.clip(q + e, self.lift_lo(), self.lift_range[1]))
            if abs(cmd - q) < 0.001:
                self.log.info(f"lower_to z {z:.3f}: at the lift limit {self.lift_lo():.3f}, "
                              f"grasp centre at z {z - e:.3f}")
                return "limit"
            creep = slow and cmd < q
            dur = max(1.0, (q - cmd) / self.SLOW_SPEED) if creep else 1.0
            try:
                self.send({"joint_lift": cmd}, duration=dur, speed={"joint_lift": self.SLOW_SPEED} if creep else None)
            except Contact as c:
                if not allow_contact or c.joint != "joint_lift" or cmd > q:
                    raise
                gz, lift = float(self.grasp_point()[2]), self.joint("joint_lift")
                self.log.warn(f"lift contact lowering to z {z:.3f}: touched down at z {gz:.3f} (lift {lift:.3f}); "
                              "continuing from here")
                self.ev("touchdown_contact", target_z=z, z=gz, lift=lift)
                return "contact"
        return "reached"

    def touch_down(self, floor_z, pitch=PITCH_DOWN, start_above=0.04, step=0.004, max_below=0.04, clear=0.002):
        """Find how low this robot's arm really goes here at this wrist pitch: from just above
        where the model puts the floor, step the lift down until it stops (driver contact abort,
        or the lift not following). Something at the foot of the mast (a bin, a tray), carpet
        pile, or an uncalibrated URDF all move that point, and commanding below it trips the
        lift's contact detection. Raises the lowest lift at this pitch (lift_lo) to just above
        the stop. A forward-pitched gripper needs the lift ~12 cm lower for the same height, so
        the carriage can stop on something at the foot of the mast that a wrist-down grasp clears.

        Arm retracted: keep the floor under the retracted gripper clear (about 0.12 m out from the
        base centre wrist down, 0.25 m at pitch -1.05). Returns a dict for the run log."""
        self.work_pose()
        if pitch != PITCH_DOWN:
            self.set_pitch(pitch)
        q0, z0 = self.joint("joint_lift"), float(self.grasp_point()[2])
        q_model = q0 - (z0 - floor_z)  # lift at which the URDF puts the grasp centre on the surface
        q = max(q_model + start_above, self.lift_range[0])
        q_end = max(q_model - max_below, self.lift_range[0])
        why, n = None, 0
        try:  # the long drop from the work pose, at DROP_SPEED (one fast goal here slammed the gripper down)
            self.send({"joint_lift": q}, duration=max(2.0, abs(q0 - q) / self.DROP_SPEED),
                      speed={"joint_lift": self.DROP_SPEED})
        except Contact as c:  # stopped even higher than start_above over the model's floor
            if c.joint != "joint_lift":
                raise
            why = "contact"
        while q > q_end + 1e-4 and why is None:
            q, n = max(q - step, q_end), n + 1
            try:
                self.send({"joint_lift": q}, duration=1.0, settle=False)
                self.wait_settled(timeout=5.0)
            except Contact as c:
                if c.joint != "joint_lift":
                    raise
                why = "contact"
            except MotionError as e:
                if "error_code=-4" not in str(e):  # lift held short until the driver's goal timeout
                    raise
                why = "timeout"
            if why is None and self.joint("joint_lift") > q + 0.004:
                why = "blocked"  # stopped short with no error (a soft floor, or the sim)
        lift, z = self.joint("joint_lift"), float(self.grasp_point()[2])
        out = {"contact": why is not None, "stop": why, "lift": lift, "z": z, "model_lift": q_model,
               "floor_z": floor_z, "steps": n, "xy": [float(v) for v in self.grasp_point()[:2]], "pitch": pitch}
        if why is not None:
            self.lift_min[pitch] = max(self.lift_range[0], lift + clear)
            out["lift_min"] = self.lift_min[pitch]
        self.work_pose()
        return out

    LIFT_CHUNK = 0.3  # m per raise goal: the driver aborts a goal after 10 s (default_goal_timeout)

    def _raise_clear(self, z=0.98):
        """Lift first, alone: rotating the wrist with the lift low swings the gripper into the
        table (it jams the arm and shoves the base). Goes up in LIFT_CHUNK goals: one goal to the
        top took 6.2 s from 0.35 (run 20261207-161031) and ran past the driver's 10 s limit from
        lower down (run 20261207-161613, failed in CalibrateReach)."""
        q = self.joint("joint_lift")
        while q < z - 0.01:
            q = min(z, q + self.LIFT_CHUNK)
            self.send({"joint_lift": q})

    look_lift = 0.80  # lift height during head looks (FoldTask lowers it for front looks at the floor)
    look_yaw = None  # gripper yaw during head looks; None = by side (below)
    # Lift for the arm moves around a head look (retract, wrist turn) and where the arm waits after
    # it. None: the top (0.98), for tables, where a low wrist turn hits the table edge. On the floor
    # FoldTask sets it from base_clear_lift (measure_base_clear_lift): high enough that the wrist can
    # turn down with the arm pulled in without landing on the base, and no trip to the top and back
    # (~20 s per look, run 141711). 0.20 here put the fingers on the base (run 20261202-104618).
    clear_lift = None
    base_clear_lift = None  # measure_base_clear_lift: lowest lift for turning the wrist down with the arm in

    def aim_head(self, base_x, pan, tilt):
        """Stow the arm out of view, drive aside, aim the head."""
        self._raise_clear(0.98 if self.clear_lift is None else self.clear_lift)
        # Swing the gripper out of view (-1.2 presses on a stop in sim and shoves the base).
        # -0.8 (not -1.0) on the real robot: at -1.0 the gripper stalled against the lift carriage.
        yaw = self.look_yaw if self.look_yaw is not None else (1.57 if base_x > 0 else -0.8)
        # Pull the arm in with the wrist pointing down, and only then turn it out of view. Doing
        # both in one goal (d45c2b5) swung the gripper into the robot as the arm came in: the
        # retract stopped 9 cm short and the wrist stalled against it for 10 s (run 144617),
        # leaving the robot faulted.
        self.send({"wrist_extension": 0.0, "joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0})
        self.move_base_to_x(base_x)
        self.send({"joint_wrist_pitch": 0.0, "joint_wrist_yaw": yaw})
        q = self.joint("joint_lift")
        self.send({"joint_head_pan": pan, "joint_head_tilt": tilt}, duration=2.0)
        try:  # a low look lift is a long drop: go at DROP_SPEED, and stop on contact rather than fail
            down = self.look_lift < q
            self.send({"joint_lift": self.look_lift}, duration=max(2.0, abs(q - self.look_lift) / self.DROP_SPEED),
                      speed={"joint_lift": self.DROP_SPEED} if down else None)
        except Contact as c:
            if c.joint != "joint_lift" or self.look_lift >= q:
                raise
            self.log.warn(f"look: lift stopped on contact at {self.joint('joint_lift'):.3f} "
                          f"(look_lift {self.look_lift:.3f}); looking from there")
            self.ev("look_lift_contact", lift=self.joint("joint_lift"), look_lift=self.look_lift)
            self.send({"joint_lift": self.joint("joint_lift") + 0.02})  # off whatever it touched

    def head_look(self, base_x, pan, tilt):
        """Aim the head (arm stowed), wait until still, grab RGB."""
        self.aim_head(base_x, pan, tilt)
        return self.capture()

    def capture_depth(self, timeout=30.0, fresh=2):
        """Depth image (metres, float) taken after the robot came to rest, its K, and the depth
        camera pose (R, t) in the plan frame at the image stamp. Accepts the real D435i's 16UC1
        (millimetres) and the sim driver's 32FC1 (metres)."""
        return self._fresh_depth(lambda: (self._depth, self._depth_info), timeout, fresh,
                                 "no fresh depth image (is the depth stream on? see depth_topic)")

    def capture_gripper_depth(self, timeout=3.0, fresh=2):
        """Gripper camera (D405) depth in metres, its K, and the camera pose in the plan frame."""
        return self._fresh_depth(lambda: (self._gdepth, self._gdepth_info), timeout, fresh,
                                 "no fresh gripper camera depth (ros2 launch stretch_core d405_basic.launch.py)")

    def capture_gripper_rgb(self, timeout=1.5, fresh=2):
        """Gripper camera (D405) colour frame taken at rest (rgb8), its K, and its pose in the plan frame."""
        t_still = self.node.get_clock().now() + Duration(seconds=0.2)
        t0, seen, last = time.time(), 0, None
        while time.time() - t0 < timeout:
            img, info = self._gimg, self._ginfo
            if img is not None and info is not None and img is not last and Time.from_msg(img.header.stamp) > t_still:
                last, seen = img, seen + 1
                if seen >= fresh:
                    rgb = self.bridge.imgmsg_to_cv2(img, desired_encoding="rgb8")
                    K = np.array(info.k, float).reshape(3, 3)
                    R, t = self.lookup(self.plan_frame, img.header.frame_id, Time.from_msg(img.header.stamp))
                    return rgb, K, R, t
            time.sleep(0.02)
        raise MotionError("no fresh gripper camera colour frame (gripper_color_topic)")

    def _fresh_depth(self, get, timeout, fresh, err):
        t_still = self.node.get_clock().now() + Duration(seconds=0.3)
        t0, seen, last = time.time(), 0, None
        while time.time() - t0 < timeout:
            img, info = get()
            if img is not None and info is not None and img is not last and Time.from_msg(img.header.stamp) > t_still:
                last, seen = img, seen + 1
                if seen >= fresh:
                    depth = self._depth_m(img)
                    K = np.array(info.k, float).reshape(3, 3)
                    R, t = self.lookup(self.plan_frame, img.header.frame_id, Time.from_msg(img.header.stamp))
                    return depth, K, R, t
            time.sleep(0.05)
        raise MotionError(err)

    def capture(self, timeout=30.0, fresh=2):
        """Image taken after the robot came to rest (the `fresh`-th new frame after a short
        delay, so a frame rendered mid-motion is never used); pose from TF at its stamp."""
        t_still = self.node.get_clock().now() + Duration(seconds=0.3)
        t0, seen, last = time.time(), 0, None
        while time.time() - t0 < timeout:
            img, info = self._img, self._info
            if img is not None and info is not None and img is not last and Time.from_msg(img.header.stamp) > t_still:
                last, seen = img, seen + 1
                if seen >= fresh:
                    rgb = self.bridge.imgmsg_to_cv2(img, desired_encoding="rgb8")
                    self.last_aligned_depth = (self._aligned_depth_after(t_still, rgb.shape)
                                               if self.want_aligned_depth else None)
                    K = np.array(info.k, float).reshape(3, 3)
                    R, t = self.lookup(self.plan_frame, img.header.frame_id, Time.from_msg(img.header.stamp))
                    bx = self.base_xy_yaw()
                    self.log.info(f"capture: base ({bx[0]:.3f},{bx[1]:.3f},{bx[2]:.3f}) pan {self.joint('joint_head_pan'):.2f} "
                                  f"tilt {self.joint('joint_head_tilt'):.2f} cam ({t[0]:.3f},{t[1]:.3f},{t[2]:.3f})")
                    return rgb, K, R, t
            time.sleep(0.05)
        raise MotionError("no fresh camera image")

    _footprint = None

    def base_footprint(self):
        """The base's footprint from the URDF's base_link collision mesh (RM.base_footprint), or
        None without a URDF. Cached."""
        if self._footprint is None:
            t_end = time.time() + 3.0
            while self._urdf is None and time.time() < t_end:
                time.sleep(0.05)
            base = None if self._urdf is None else RM.collision_points(self._urdf, links={self.base_frame}).get(self.base_frame)
            if base is not None:
                self._footprint = RM.base_footprint(base)
        return self._footprint

    def measure_base_clear_lift(self, margin):
        """Measure base_clear_lift: the lowest lift at which the wrist, pointing down with the arm
        pulled in, stays `margin` above the robot's base. The base top comes from the URDF's
        collision mesh, the gripper's lowest point from its collision meshes placed by TF (call with
        the wrist pointing down). Below it, turning the wrist down with the arm in puts the fingers
        on the base (at lift 0.20 they hang ~11 cm below the base top). Returns None (and leaves
        base_clear_lift None) without a URDF or TF."""
        t_end = time.time() + 3.0
        while self._urdf is None and time.time() < t_end:
            time.sleep(0.05)
        if self._urdf is None:
            self.log.warn("no /robot_description: cannot measure the base clearance; arm moves around looks go to the top")
            return None
        base = RM.collision_points(self._urdf, links={self.base_frame}).get(self.base_frame)
        grip = RM.collision_points(self._urdf, links=RM.gripper_link)
        pts = []
        for link, v in grip.items():
            try:
                R, t = self.lookup(self.base_frame, link)
            except Exception:  # noqa: BLE001  (a link not in TF: skip it)
                continue
            pts.append(v @ R.T + t)
        if base is None or not pts:
            self.log.warn("URDF has no base / gripper collision meshes: cannot measure the base clearance")
            return None
        lift, base_top, drop = RM.clear_lift(base, np.vstack(pts), self.joint("joint_lift"), margin)
        lift = float(np.clip(lift, self.lift_range[0], self.lift_range[1]))
        self.base_clear_lift = lift
        self.log.info(f"base clearance: base top {base_top:.3f} m, gripper {drop:.3f} m below the lift pointing down "
                      f"-> turn the wrist down at lift >= {lift:.3f} (margin {margin:.3f})")
        self.ev("base_clear_lift", lift=lift, base_top=base_top, drop=drop, margin=margin)
        return lift

    def after_look(self):
        """Arm back to grasping after a head look: the work pose (lift at the top), or on the floor
        (clear_lift) just up to clear_lift, wrist down, so the next grasp or a re-look starts low."""
        if self.clear_lift is None:
            return self.work_pose()
        self._raise_clear(self.clear_lift)
        self.send({"joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0,
                   "joint_head_pan": -1.57, "joint_head_tilt": -0.9}, duration=1.5)
        self.pitch, self.roll = PITCH_DOWN, 0.0
        self.calibrate()

    def work_pose(self):
        self._raise_clear()
        self.send({"joint_lift": 0.98, "joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0,
                   "joint_head_pan": -1.57, "joint_head_tilt": -0.9}, duration=1.5)
        self.pitch, self.roll = PITCH_DOWN, 0.0
        self.calibrate()


def shirt_problems(det, collar_first=False):
    """Sanity checks on fitted shirt landmarks (plan frame, robot at y = 0, cloth at y < 0).
    collar_first: the shirt is laid collar toward the robot (fold_style:=triangle)."""
    problems = []
    hem_y = 0.5 * (det["hem_left"][1] + det["hem_right"][1])
    sh_y = 0.5 * (det["shoulder_left"][1] + det["shoulder_right"][1])
    if collar_first != (sh_y > hem_y):  # nearer the robot = larger y
        problems.append("shoulders are not nearer the robot than the hem" if collar_first
                        else "hem is not nearer the robot than the shoulders")
        return problems
    depth = abs(hem_y - sh_y)
    # A template fitted the wrong way round puts the collar on the hem and bunches the shoulders
    # (run 130658: collar at 1% of the hem->shoulder depth, shoulders 0.27 of the hem width; good
    # fits: ~100% and ~0.5) or collapses the hem (run 133209: hem corners 1 cm apart).
    if "collar_center" in det:
        frac = (hem_y - det["collar_center"][1]) / (hem_y - sh_y)
        if frac < 0.5:
            problems.append(f"collar on the hem side ({100 * frac:.0f}% of the way to the shoulders)")
    hem_w = abs(det["hem_right"][0] - det["hem_left"][0])
    sh_w = abs(det["shoulder_right"][0] - det["shoulder_left"][0])
    if hem_w < 0.5 * depth:
        problems.append(f"hem {100 * hem_w:.0f} cm wide for a {100 * depth:.0f} cm long shirt")
    elif sh_w / hem_w < 0.35:
        problems.append(f"shoulders {100 * sh_w:.0f} cm apart for a {100 * hem_w:.0f} cm hem")
    return problems


class FoldTask:
    """The fold-specific behaviours: perceive, plan, pick-place, verify."""

    def __init__(self, node: Node, io: StretchIO):
        self.node, self.io, self.log = node, io, node.get_logger()
        p = lambda n: node.get_parameter(n).value
        self.table_z = p("table_z")  # replaced by the measured height in measure_table()
        self.table_source = p("table_source")
        self.table_look = tuple(p("table_look"))
        self.table_z_limits = tuple(p("table_z_limits"))
        self.table = None  # fold.table.TableEstimate once measured
        hl = list(p("head_looks"))
        self.looks = [tuple(hl[i:i + 3]) for i in range(0, len(hl), 3)]
        self.lift_frac, self.overshoot = p("lift_frac"), p("overshoot")
        self.place_height, self.layer_t, self.grasp_dz = p("place_height"), p("layer_thickness"), p("grasp_dz")
        self.inspect_steps = set(p("inspect_steps"))
        self.max_steps = p("max_steps")
        self.cloth = p("cloth")
        self.segment = p("segment")
        self.towel_size, self.towel_size_tol = p("towel_size"), p("towel_size_tol")
        self.fold_style = p("fold_style")
        self.collar_first = self.cloth == "shirt" and self.fold_style in ("triangle", "rectangle")
        # shirt_angle_deg is relative to the expected lay-out: hem toward the robot (classic) or
        # collar toward the robot (triangle / rectangle, 180 degrees).
        self.shirt_angle = None if p("shirt_angle_deg") < -360 else \
            (p("shirt_angle_deg") + (180.0 if self.collar_first else 0.0) + 180.0) % 360.0 - 180.0
        self.side_standoff, self.base_turn_radius = p("side_standoff"), p("base_turn_radius")
        self.far_stance = p("far_stance")
        self.bottom_route = p("bottom_route")
        if self.bottom_route not in ("auto", "forward", "backward"):
            raise ValueError(f"bottom_route must be auto, forward or backward, not {self.bottom_route!r}")
        if self.far_stance not in ("bottom", "side"):
            raise ValueError(f"far_stance must be bottom or side, not {self.far_stance!r}")
        self._base_half_width_param = p("base_half_width")  # fallback without a URDF (base_geom)
        self.base_cloth_clearance, self.base_cloth_margin = p("base_cloth_clearance"), p("base_cloth_margin")
        self.stance_gap = p("stance_gap")
        self.lay_height_ratio, self.pickup_lift = p("lay_height_ratio"), p("pickup_lift")
        self.side = None  # side stance (G.side_stance) for fold_style:=triangle / rectangle, set in plan()
        self.shirt_min_iou = p("shirt_min_iou")
        self.blob_min_frac, self.approach = p("blob_min_frac"), p("approach")
        self.refind_on = p("refind")
        self._refound = {}  # step index -> observation it was last re-found on
        self.skip_unreachable = p("skip_unreachable")
        self.last_grip_roll = p("last_grip_roll")
        self.skipped_steps = set()  # step indices CheckReach skipped (skip_unreachable)
        self.obs_folds = 0  # len(folds_done) when last_obs was taken
        self.realigned_folds = 0  # len(folds_done) when the model was last lined up with a look (realign)
        self.align_base = p("align_base")
        self.aim_looks, self.look_target = p("aim_looks"), tuple(p("look_target"))
        self.look_bx, self.look_bx_low, self.low_z = p("look_base_x"), p("look_base_x_low"), p("low_surface_z")
        self.look_mode, self.front_ty, self.front_lift = p("look_mode"), p("front_look_target_y"), p("front_look_lift")
        self.base_clearance = p("base_clearance")
        self.grasp_inset = p("grasp_inset")
        self.grasp_offset_x = p("grasp_offset_x")
        self.edge_check, self.edge_inset, self.edge_max_move = p("edge_check"), p("edge_inset"), p("edge_max_move")
        if self.edge_check not in ("correct", "log", "none"):
            raise ValueError(f"edge_check:={self.edge_check!r}: use correct, log or none")
        self.hover_floor = p("hover_floor")
        self.view = V.ViewState()
        self.view_snap = None  # name of the next view snapshot to save (set on behaviour-tree step ends)
        self.align_tol = p("align_angle_tol_deg")
        self.edge_target, self.edge_max, self.turn_clear = p("align_edge_target"), p("align_edge_max"), p("align_turn_clearance")
        self.out = pathlib.Path(p("out_dir")) if p("out_dir") else None
        self.fixer_lib, self.use_fixer = None, p("use_fixer")
        try:
            from fold import fixer  # inspect-and-fix planner (sim/fold/fixer.py)
            self.fixer_lib = fixer
        except Exception as e:  # noqa: BLE001
            self.log.warn(f"fixer unavailable ({e}); verify uses the built-in ideal mask, no fixes")
        self.grid = (P.GRID_X, P.GRID_Y, P.GRID_RES)
        self.steps, self.folds, self.flat_pts, self.bev0 = [], [], None, None
        self.folds_done: list[int] = []
        self.log_rows: list[dict] = []
        self.executed: list[dict] = []  # every pick-place in order (sim_eval pairs these with releases)
        self.attempts: dict[int, int] = {}
        self.grasp_failures: list[dict] = []
        self.last_obs = None
        self.grasp_miss_m = p("grasp_miss_m")
        self.observe_every_step = p("observe_every_step")
        # Post-lift grasp check: after closing, lift grasp_check_lift, close again and compare the
        # finger position with the empty-close position measured at start-up (calibrate_gripper).
        self.grasp_check = p("grasp_check")
        self.grasp_check_lift = p("grasp_check_lift")
        self.grasp_held_margin = p("grasp_held_margin")
        self.grip_empty = None
        # Grasp-check threshold from the first held grasp (see holding()) and gripper-camera vote.
        self.pinch_calibration, self.margin_calibrated = p("pinch_calibration"), False
        self.pinch_margin_frac, self.pinch_min_delta = p("pinch_margin_frac"), p("pinch_min_delta")
        self.grasp_vision = p("grasp_vision")
        self.vision_radius, self.vision_min_area_cm2 = p("vision_radius"), p("vision_min_area_cm2")
        self.last_grasp_reason = None
        # TouchDown: "auto" (low surfaces) | "always" | "never"; reach_z_min = wrist pitch -> lowest
        # grasp-centre z found.
        self.touch_down_mode, self.touch_down_clear = p("touch_down"), p("touch_down_clear")
        self.reach_z_min: dict[float, float] = {}
        # Wrist pitches a step can use: pointing down, then reach_pitch for points beyond that
        # reach (pitch_for). reach_pitch at PITCH_DOWN = wrist down only.
        self.reach_pitch = p("reach_pitch")
        self.pitches = [PITCH_DOWN] + ([self.reach_pitch] if abs(self.reach_pitch - PITCH_DOWN) > 0.05 else [])
        # (Not on/off: YAML reads those as booleans when passed with `ros2 run ... -p`.)
        for name, val, ok in (("grasp_vision", self.grasp_vision, ("require", "log", "none")),
                              ("touch_down", self.touch_down_mode, ("auto", "always", "never"))):
            if val not in ok:
                raise ValueError(f"{name}:={val!r}: use one of {', '.join(ok)}")
        self.traj, self.height_ratio, self.carry_waypoints = p("traj"), p("height_ratio"), p("carry_waypoints")
        # Run recording (runlog.py): run.json, events.jsonl, captures/ in out_dir.
        self.rl = RL.RunLog(self.out) if (self.out and p("record")) else None
        if self.rl:
            io.ev = self.ev
        self.t0 = time.time()

    def ev(self, kind, **data):
        if self.rl:
            self.rl.event(kind, **data)
        try:
            self._view_event(kind, data)
        except Exception:  # noqa: BLE001  (the view must never break the fold)
            pass

    def _view_event(self, kind, d):
        v = self.view
        if kind == "bt":
            if d.get("phase") == "start":
                v.status = f"{d['node']} ..."
            else:
                v.status = f"{d['node']}: {d.get('result')}"
                if d.get("error"):
                    v.error = str(d["error"]).strip().splitlines()[-1]
                self.view_snap = f"{d['node']}_{d.get('result', '')}"
        elif kind == "table_measurement":
            if d.get("source") == "param":
                v.table_z, v.table_info = d["z"], f"surface z {d['z']:.3f} m (param)"
            elif d.get("estimate"):
                e = d["estimate"]
                v.table_z = e["z"]
                v.table_info = f"table z {e['z']:.3f} m" + (f", edge {abs(e['edge_y']):.2f} m, {e['edge_angle_deg']:+.1f} deg"
                                                           if e.get("edge_y") is not None else "")
                if d.get("problems"):
                    v.error = "; ".join(d["problems"])
        elif kind == "perceive":
            v.landmarks = {k: np.asarray(x, float) for k, x in d["landmarks"].items()}
        elif kind == "plan":
            v.last_check = f"plan: {len(d.get('steps', []))} steps"
        elif kind == "touch_down":
            v.last_check = (f"touch-down: lift stops at {d['lift']:.3f} ({d['lift'] - d['model_lift']:+.3f} vs model)"
                            if d.get("contact") else "touch-down: no stop (model floor ok)")
        elif kind == "grasp_check":
            v.last_check = (f"grasp check {d.get('step', '')}: "
                            + ("HELD" if d.get("held") else f"EMPTY ({d.get('reason') or 'empty'})"))
        elif kind == "verify":
            v.last_check = f"verify {d.get('step', '')}: IoU {d.get('observed_iou', 0):.2f}"
        elif kind == "align":
            if d.get("gap") is not None:
                v.table_info = f"align: edge {d['gap']:.2f} m, {d['angle_deg']:+.1f} deg"

    # ---- grasp check
    def calibrate_gripper(self):
        """Close the gripper in the air and record where the fingers stop with nothing in them."""
        if self.grasp_check not in ("gripper_pos", "record"):
            return True
        self.io.gripper(True)
        self.grip_empty = self.io.gripper_pos()
        self.io.gripper(False)
        self.ev("gripper_calibration", empty=self.grip_empty, margin=self.grasp_held_margin)
        self.log.info(f"gripper empty-close position {self.grip_empty:.3f} "
                      f"(held if > {self.grip_empty + self.grasp_held_margin:.3f})")
        return True

    def measure_table(self):
        """Table height (and the edge facing the robot) from one head depth image, so an unknown
        table needs no hand-measured table_z. Fails, rather than guessing, if the result is
        implausible; relaunch with table_source:=param table_z:=<metres> to bypass."""
        if self.table_source == "param":
            self.log.info(f"table: using table_z param {self.table_z:.3f} m (table_source=param)")
            self.ev("table_measurement", source="param", z=self.table_z)
            return True
        self.io.aim_head(*self.table_look)
        depth, K, R, t = self.io.capture_depth()
        est = TB.estimate_table(depth, K, R, t, base_xy_yaw=self.io.base_xy_yaw())
        problems = TB.check(est, z_limits=self.table_z_limits)
        self.ev("table_measurement", source="depth", estimate=est.as_dict() if est else None, problems=problems,
                configured_z=self.table_z)
        if problems:
            self.log.error("TABLE MEASUREMENT FAILED: " + "; ".join(problems))
            return False
        msg = (f"table: top at {est.z:.3f} m (fit rms {est.rms_mm:.1f} mm, tilt {est.tilt_deg:.1f} deg, "
               f"{est.n_inliers} points; table_z param was {self.table_z:.3f})")
        if est.edge_y is not None:
            msg += f"; near edge {abs(est.edge_y):.3f} m from base, {est.edge_angle_deg:+.1f} deg to the drive axis"
        else:
            msg += "; near edge not visible"
        self.log.info(msg)
        if est.edge_angle_deg is not None and abs(est.edge_angle_deg) > 5.0:
            # Folding works in the odom frame from the detected cloth, so this is not fatal; but
            # side folds drive the base along its own axis, i.e. diagonally across the table.
            self.log.warn(f"robot is parked {est.edge_angle_deg:+.1f} deg to the table edge; re-park it square for best results")
        self.table, self.table_z = est, est.z
        self.io.table_z = est.z
        self.io.work_pose()
        return True

    def align_to_table(self):
        """Fix the parking before folding: square the drive axis to the near table edge and,
        if the edge is too far for the arm, turn toward the table, drive in and turn back.
        Then re-anchor the plan frame at the new pose and re-measure. Needs the edge from
        MeasureTable; without it this step only warns."""
        if not self.align_base:
            return True
        for attempt in range(2):
            est = self.table
            if est is None or est.edge_y is None:
                self.log.warn("align: table edge not seen; skipping alignment (check the parking by eye)")
                self.ev("align", skipped="no edge")
                return True
            ang, gap = est.edge_angle_deg, -est.edge_y  # gap > 0: edge is on the arm side
            rotate = abs(ang) > self.align_tol
            approach = gap > self.edge_max
            self.log.info(f"align: edge {gap:.3f} m from base, {ang:+.1f} deg off the drive axis"
                          + ("" if rotate or approach else " -> parked fine"))
            self.ev("align", attempt=attempt, gap=gap, angle_deg=ang, rotate=rotate, approach=approach)
            if not rotate and not approach:
                break
            if approach and gap < self.turn_clear:
                self.log.warn(f"align: edge is {gap:.2f} m away (> {self.edge_max:.2f}) but too close to turn "
                              f"safely (< {self.turn_clear:.2f}); push the robot ~{gap - self.edge_target:.2f} m closer")
                approach = False
            self.io.work_pose()  # arm retracted, lifted, wrist down: nothing sticks out while turning
            if rotate:
                self.log.info(f"align: rotating {ang:+.1f} deg to square up with the table")
                self.io.rotate_base(math.radians(ang))
            if approach:
                d = min(gap - self.edge_target, 0.5)
                self.log.info(f"align: closing the gap by {d:.2f} m (turn, drive, turn back)")
                self.io.rotate_base(-math.pi / 2)  # drive axis now points at the table (arm side)
                self.io.move_base_by(d, hold=False)
                self.io.rotate_base(math.pi / 2)
            self.io.reanchor()
            if not self.measure_table():
                return False
        else:
            self.log.warn("align: still off after two corrections; continuing")
        return True

    def calibrate_reach(self):
        """Measure the gantry offset at reach_pitch, so steps beyond the wrist-down reach can use
        it (pitch_for). Nothing to do with reach_pitch off."""
        io = self.io
        for pitch in self.pitches[1:]:
            io.set_pitch(pitch)
            spans = {pp: (-io.offs[pp][1], -io.offs[pp][1] + io.ext_max) for pp in (PITCH_DOWN, pitch) if pp in io.offs}
            self.ev("reach_offset", pitch=pitch, off=io.offs[pitch], spans=spans)
            self.log.info("grasp centre reach out from the base centre: " + ", ".join(
                f"pitch {pp:.2f}: {a:.3f}-{b:.3f} m" for pp, (a, b) in spans.items()))
        io.work_pose()
        if self.table_z < self.low_z:
            io.measure_base_clear_lift(self.base_clearance)
        return True

    def touch_down(self):
        """On a low surface, find where the arm really stops (StretchIO.touch_down) at each wrist
        pitch in use, so grasps aim just above it instead of at the URDF's floor. Not finding a
        stop is fine (nothing under the arm, the model is right); only a failed motion fails the step."""
        mode = self.touch_down_mode
        if mode == "never" or (mode == "auto" and self.table_z >= self.low_z):
            return True
        for pitch in self.pitches:
            r = self.io.touch_down(self.table_z, pitch=pitch, clear=self.touch_down_clear)
            self.ev("touch_down", **r)
            if not r["contact"]:
                self.log.info(f"touch-down at pitch {pitch:.2f}: no stop down to lift {r['lift']:.3f} "
                              f"({r['model_lift'] - r['lift']:+.3f} m below the model's floor); lift limit unchanged")
                continue
            self.reach_z_min[pitch] = r["z"] + self.touch_down_clear
            self.log.warn(f"touch-down at pitch {pitch:.2f} ({r['stop']}): arm stops at lift {r['lift']:.3f}, "
                          f"{r['lift'] - r['model_lift']:+.3f} m from where the model puts the surface; grasp centre "
                          f"there at z {r['z']:.3f}. Lowest lift now {r['lift_min']:.3f}, grasps no lower than "
                          f"z {self.reach_z_min[pitch]:.3f}")
        return True

    def grasp_z(self, n_grasp, pitch=PITCH_DOWN):
        """Grasp-centre height for a pinch through n_grasp layers, never below what TouchDown found
        at this wrist pitch."""
        z = self.table_z + 0.004 + (n_grasp - 1) * self.layer_t + self.grasp_dz
        z_min = self.reach_z_min.get(pitch)
        return z if z_min is None else max(z, z_min)

    def holding(self, label=""):
        """Post-lift grasp check, after closing at the surface and lifting grasp_check_lift.
        True/False, None if the check is off or uncalibrated; the reason for False is left in
        self.last_grasp_reason. Two signals:

        fingers  closed again after the lift, the fingers stop more than the threshold short of the
                 empty close. The SG3 gripper's overload sentry eases the goal open once a squeeze
                 stalls, so without the second close a pinch of carpet or cloth that slid out during the
                 lift leaves the fingers where they were. The second close and the reading follow the
                 same sequence as calibrate_gripper, so both readings see the same backoff. Before the
                 first held grasp the threshold is pinch_min_delta (4x the empty-close noise); with
                 pinch_calibration the first held grasp then sets it to pinch_margin_frac of its own
                 reading. A tee's hem reads ~0.01 rad above empty, but a single sleeve only ~0.0006,
                 inside the empty-close noise.
        vision   the gripper camera sees cloth between the fingertips and the surface: compared with
                 the empty-gripper frame from just before the grasp (vision_reference), cloth hides
                 the surface under the gripper (grasp_vision.hidden_area). Looked at on every grasp.

        grasp_vision:=require: the camera decides; with no usable image the grasp is kept (the fingers
        cannot rule out thin cloth). log: the fingers decide, the camera is only recorded. none: fingers."""
        self.last_grasp_reason = None
        if self.grasp_check not in ("gripper_pos", "record") or self.grip_empty is None:
            return None
        self.io.gripper(True)
        q = self.io.gripper_pos()
        calibrating = self.pinch_calibration and not self.margin_calibrated
        thr = self.pinch_min_delta if calibrating else self.grasp_held_margin
        delta = q - self.grip_empty
        fingers = delta > thr
        vision, vis = (None, {})
        if self.grasp_vision != "none":
            vision, vis = self.gripper_vision(label)
        if self.grasp_vision == "require" and vision is not None:
            held, decided = vision, "camera"
        elif self.grasp_vision == "require":
            # No usable camera image. A thin sleeve barely moves the fingers (0.0006 rad on
            # 2026-12-01, inside the empty-close noise), so "fingers empty" proves nothing: keep
            # the grasp rather than drop a good one; Verify still checks the fold afterwards.
            held, decided = True, "fingers" if fingers else "unchecked"
        else:
            held, decided = fingers, "fingers"
        reason = None if held else ("vision_empty" if fingers else "empty")
        self.last_grasp_reason = reason
        self.ev("grasp_check", step=label, finger=q, empty=self.grip_empty, margin=thr, fingers=fingers,
                vision=vision, vision_info=vis, held=held, decided_by=decided, reason=reason, calibrating=calibrating)
        self.log.info(f"grasp check {label}: finger {q:.4f} vs empty {self.grip_empty:.4f} (thr {thr:.4f})"
                      + ("" if vision is None else f", gripper camera {vis.get('area_cm2', 0):.1f} cm2 of the surface hidden")
                      + f" -> {'HELD' if held else 'EMPTY (' + reason + ')'} [{decided}]")
        if decided == "unchecked":
            self.log.warn(f"grasp check {label}: no gripper-camera image and the fingers cannot feel thin cloth; "
                          "assuming held (is the D405 publishing?)")
        if held and fingers and calibrating:
            self.grasp_held_margin = max(self.pinch_min_delta, self.pinch_margin_frac * delta)
            self.margin_calibrated = True
            self.ev("grasp_margin_calibrated", step=label, delta=delta, margin=self.grasp_held_margin,
                    vision=vision)
            self.log.info(f"grasp threshold calibrated on {label}: cloth reads {delta:.4f} above empty -> "
                          f"later grasps held if > {self.grasp_held_margin:.4f}")
        return held

    def record_gripper_frame(self, label, phase):
        """Raw gripper-camera depth at the closed pinch, before any lift, saved for building a
        no-lift grasp check offline (captures/grip_NNN_<phase>_depth.png, uint16 mm, + .json with
        K, the camera pose and the grasp centre in the plan frame). Verify after the step labels it
        (did the flap fold?). Recording only: never fails or delays the fold by more than ~1 s."""
        if not self.rl or self.grasp_vision == "none":
            return
        try:
            import cv2
            depth, K, R, t = self.io.capture_gripper_depth(timeout=1.0)
            gc = self.io.grasp_point()
            self.n_gripframe = getattr(self, "n_gripframe", 0) + 1
            name = f"grip{self.n_gripframe:03d}_{phase}"
            cap = self.rl.dir / "captures"
            cap.mkdir(exist_ok=True)
            mm = np.nan_to_num(np.asarray(depth, float) * 1000.0, nan=0.0)
            cv2.imwrite(str(cap / f"{name}_depth.png"), np.clip(mm, 0, 65535).astype(np.uint16))
            (cap / f"{name}.json").write_text(json.dumps(RL._jsonable(
                {"K": K, "R": R, "t": t, "grasp": gc, "step": label, "phase": phase})))
            self.ev("gripper_frame", name=name, step=label, phase=phase)
        except Exception as e:  # noqa: BLE001
            self.ev("gripper_frame", step=label, phase=phase, error=f"{type(e).__name__}: {e}")

    def _save_gripper_depth(self, name, depth, K, R, t, gc, label):
        """Raw gripper-camera depth (captures/<name>_depth.png, uint16 mm) + .json, for offline tuning."""
        if not self.rl:
            return
        try:
            import cv2
            cap = self.rl.dir / "captures"
            cap.mkdir(exist_ok=True)
            mm = np.nan_to_num(np.asarray(depth, float) * 1000.0, nan=0.0)
            cv2.imwrite(str(cap / f"{name}_depth.png"), np.clip(mm, 0, 65535).astype(np.uint16))
            (cap / f"{name}.json").write_text(json.dumps(RL._jsonable({"K": K, "R": R, "t": t, "grasp": gc, "step": label})))
        except Exception:  # noqa: BLE001  (recording only)
            pass

    def vision_reference(self, label, z_grasp):
        """Before a grasp goes down: gripper closed and empty, at the height the post-lift check will
        look from (z_grasp + grasp_check_lift), one gripper-camera frame. holding() compares the
        lifted frame with it (grasp_vision.hidden_area). Adds a lift move and a close/open per grasp."""
        self._vision_ref = None
        if self.grasp_check not in ("gripper_pos", "record") or self.grasp_vision == "none":
            return
        io = self.io
        io.lower_to(z_grasp + self.grasp_check_lift)
        io.gripper(True)
        try:
            self._vision_ref = (*io.capture_gripper_depth(), io.grasp_point())
        except Exception as e:  # noqa: BLE001  (no camera / no TF: the check then keeps the grasp)
            self.log.warn(f"{label}: no gripper-camera reference frame ({type(e).__name__}: {e})")
            self.ev("vision_reference", step=label, error=f"{type(e).__name__}: {e}")
        else:
            self.n_visref = getattr(self, "n_visref", 0) + 1
            self._save_gripper_depth(f"visref{self.n_visref:03d}", *self._vision_ref, label)
            self.ev("vision_reference", step=label, name=f"visref{self.n_visref:03d}")
        finally:
            io.gripper(False)

    def gripper_vision(self, label):
        """(held?, info) from the lifted gripper-camera frame against the empty-gripper reference
        taken before the grasp (vision_reference): True/False, or None if unusable."""
        ref = getattr(self, "_vision_ref", None)
        if ref is None:
            return None, {"error": "no reference frame from before the grasp"}
        try:
            depth, K, R, t = self.io.capture_gripper_depth()
            gc = self.io.grasp_point()
        except Exception as e:  # noqa: BLE001  (no camera / no TF: decide on the fingers)
            self.log.warn(f"gripper camera unavailable ({type(e).__name__}: {e}); grasp check uses the fingers only",
                          throttle_duration_sec=60.0)
            return None, {"error": str(e)}
        self._save_gripper_depth(f"vischk{getattr(self, 'n_visref', 0):03d}", depth, K, R, t, gc, label)
        d0, K0, R0, t0, g0 = ref
        if np.shape(d0) != np.shape(depth):
            return None, {"error": f"reference {np.shape(d0)} and check {np.shape(depth)} frames differ in size"}
        r = GV.hidden_area(d0, depth, K0, R0, t0, g0, radius=self.vision_radius)
        if r is None:
            return None, {"error": "too few surface points under the gripper in the reference frame"}
        info = {k: v for k, v in r.items() if k != "mask"}
        info["lift_cm"] = round(100 * float(gc[2] - g0[2]), 1)  # ~0 when the check looks from where ref did
        if self.out:
            try:
                import cv2
                self.n_gripcam = getattr(self, "n_gripcam", 0) + 1
                name = f"gripcam_{self.n_gripcam:02d}_{label.split()[0].replace('/', 'of')}.png"
                cv2.imwrite(str(self.out / name), GV.debug_image(depth, r))
                info["image"] = name
            except Exception:  # noqa: BLE001
                pass
        return r["area_cm2"] >= self.vision_min_area_cm2, info

    # ---- perception
    ARM_MASK_R = 0.07  # m around the wrist-gripper line cleared from each look

    def look_from(self, bx):
        """A front look from base x = bx (plan frame), aimed at the model's centre along x and the
        usual front_look_target_y, so the whole shirt stays in view. Only for look_mode front."""
        if self.look_mode != "front" or not self.aim_looks:
            return None
        try:
            _, h = self.io.lookup(self.io.base_frame, "link_head_tilt")
        except Exception:  # noqa: BLE001
            h = np.array([0.0, 0.0, 1.30])
        cx = float(self._cloud()[:, 0].mean())
        dx, dy = cx - bx - h[0], self.front_ty - h[1]
        pan = math.atan2(dy, dx)
        tilt = -math.atan2(h[2] - self.table_z, math.hypot(dx, dy))
        return (float(bx), float(pan), float(np.clip(tilt, -1.45, 0.0)))

    LOOK_FROM_GRASP_M = 0.15  # m: a grasp this far along from the last look gets a new look from there

    def nearest_look(self):
        """The look whose base_x is closest to where the base is now (no long drive)."""
        bx = self.io.base_xy_yaw()[0]
        return [min(self.looks, key=lambda lk: abs(lk[0] - bx))]

    def observe(self, purpose="verify", looks=None):
        bev = None
        self.n_obs = getattr(self, "n_obs", 0) + 1
        for i, look in enumerate(looks or self.looks):
            rgb, K, R, t = self.io.head_look(*look)
            self.last_look_bx = float(look[0])
            arm = self.io.arm_polyline()  # where the robot's own wrist and gripper are for this look
            if self.rl:
                self.rl.capture(rgb, K, R, t, obs=self.n_obs, look=i, look_cmd=list(look), purpose=purpose,
                                base=self.io.base_xy_yaw(), table_z=self.table_z, segment=self.segment,
                                depth=self.io.last_aligned_depth)
            if self.segment == "table_depth":
                dbg = {}
                # Nothing lies below the floor: on a low surface accept a deep band below it (dark carpet
                # gives sparse, biased depth: the floor read 3-5 cm low at 1.5-3 m on the robot).
                band = (-0.15, 0.06) if self.table_z < self.low_z else (-0.015, 0.05)
                # Threshold from the work area in front of the arm only (x +-0.7 m along the base, up
                # to 1.1 m out), not from far clutter or the robot's own parts.
                m = P.segment_table_depth(rgb, self.io.last_aligned_depth, K, R, t, self.table_z, band=band,
                                          work_xy=((-0.7 + look[0], 0.7 + look[0]), (-1.1, -0.15)), debug=dbg)
                self.ev("segment", obs=self.n_obs, look=i, table_px=dbg["table_px"], cloth_px=dbg["cloth_px"],
                        table_lab=dbg["table_lab"], thr=dbg["thr"])
                self.log.info(f"segment obs {self.n_obs} look {i}: table {dbg['table_px']} px, cloth {dbg['cloth_px']} px, "
                              f"colour threshold {dbg['thr']:.1f}")
                if self.table_source == "param":
                    # Known surface height (e.g. the floor): re-level the camera pose from the depth of the
                    # bare surface before projecting the cloth (head calibration is ~1 deg off on the robot).
                    R, deg = P.level_camera(self.io.last_aligned_depth, K, R, t, dbg["table"] & ~m, self.table_z)
                    self.ev("level_camera", obs=self.n_obs, look=i, correction_deg=deg)
                    self.log.info(f"level camera obs {self.n_obs} look {i}: corrected tilt {deg:+.2f} deg")
                import cv2
                seg_bgr = cv2.cvtColor(P.draw_segmentation(rgb, m, dbg), cv2.COLOR_RGB2BGR)
                self.view.seg_thumb = cv2.resize(cv2.rotate(seg_bgr, cv2.ROTATE_90_CLOCKWISE), None, fx=0.3, fy=0.3)
                if self.out:
                    cv2.imwrite(str(self.out / f"segment_obs{self.n_obs}_look{i}.jpg"), seg_bgr)
            else:
                m = P.segment(rgb)
            b, _ = G.birdseye(m, K, R, t, self.table_z, *self.grid)
            if arm is not None:
                # The robot's own wrist and gripper (white/grey, low over the floor at a front look,
                # further out when the retract stops short) segment as cloth: run 143933 saw
                # "cloth" 9 cm from the drive line and refused to Reposition.
                near = G.near_polyline(arm, *self.grid, self.ARM_MASK_R)
                if (b & near).any():
                    self.ev("arm_masked", obs=self.n_obs, look=i, cells=int((b & near).sum()))
                b &= ~near
            bev = b if bev is None else (bev | b)
        if bev is not None:
            bev, dropped = G.cloth_components(bev, getattr(self, "blob_min_frac", 0.0))
            if dropped:
                gx, gy, res = self.grid
                at = [[round(gx[0] + c * res, 3), round(gy[0] + r * res, 3)] for _, (r, c) in dropped]
                self.ev("blobs_dropped", obs=self.n_obs, cells=[n for n, _ in dropped], at=at)
                self.log.warn(f"not the shirt (separate, < {100 * self.blob_min_frac:.0f}% of it), ignored: "
                              + ", ".join(f"{n} cells at ({x:+.2f}, {y:+.2f})" for (n, _), (x, y) in zip(dropped, at)))
        self.io.after_look()
        return bev

    def aimed_looks(self):
        """Two head looks aimed at the cloth area on a surface at self.table_z: pan/tilt from
        geometry instead of fixed angles tuned for a 0.74 m table. Low surfaces (the floor)
        use looks further along the base so the line of sight passes clear of the arm."""
        try:
            _, h = self.io.lookup(self.io.base_frame, "link_head_tilt")
        except Exception:  # noqa: BLE001
            h = np.array([0.0, 0.0, 1.30])
        if self.look_mode == "front":
            # One look from the parking spot, straight out over the arm side. On a low surface the
            # arm is lowered (below the camera's line of sight) and the gripper turned along the
            # base; on a table the arm stays up (lowering it could hit the table edge).
            low = self.table_z < self.low_z
            self.io.look_lift = self.front_lift if low else 0.80
            self.io.look_yaw = 1.57 if low else None
            self.io.clear_lift = max(self.io.base_clear_lift, self.front_lift) \
                if low and self.io.base_clear_lift is not None else None
            pan = math.atan2(self.front_ty - h[1], 0.0 - h[0])
            tilt = -math.atan2(h[2] - self.table_z, math.hypot(h[0], self.front_ty - h[1]))
            return [(0.0, float(pan), float(np.clip(tilt, -1.45, 0.0)))]
        bx0 = self.look_bx_low if self.table_z < self.low_z else self.look_bx
        tx, ty = self.look_target
        looks = []
        for bx in (bx0, -bx0):
            cx, cy, cz = bx + h[0], h[1], h[2]
            gx = np.sign(bx) * tx
            pan = math.atan2(ty - cy, gx - cx)
            tilt = -math.atan2(cz - self.table_z, math.hypot(gx - cx, ty - cy))
            looks.append((float(bx), float(pan), float(np.clip(tilt, -1.45, 0.0))))
        return looks

    def perceive(self):
        if self.aim_looks:
            self.looks = self.aimed_looks()
            self.log.info("head looks for surface z %.3f m: " % self.table_z
                          + ", ".join(f"(base_x {b:+.2f}, pan {p:+.2f}, tilt {t:+.2f})" for b, p, t in self.looks))
            self.ev("looks", looks=self.looks, table_z=self.table_z)
        bev = self.observe(purpose="perceive")
        if self.cloth == "towel":
            det, contour = P.towel_corners_from_mask(bev)
            self.landmarks = {k: v for k, v in det.items() if not k.startswith("_")}
            c = {k: np.asarray(det[k]) for k in ("near_left", "near_right", "far_left", "far_right")}
            w = 0.5 * (np.linalg.norm(c["near_right"] - c["near_left"]) + np.linalg.norm(c["far_right"] - c["far_left"]))
            h = 0.5 * (np.linalg.norm(c["far_left"] - c["near_left"]) + np.linalg.norm(c["far_right"] - c["near_right"]))
            self.log.info(f"towel: {w * 100:.0f} x {h * 100:.0f} cm ({det['_area_m2'] * 1e4:.0f} cm^2), "
                          f"rectangle fill {det['_fill']:.2f}, angle {det['_angle_deg']:.1f} deg")
            if self.towel_size > 0:
                bad = [n for n, v in (("width", w), ("depth", h)) if abs(v / self.towel_size - 1) > self.towel_size_tol]
                if bad:
                    self.ev("perceive_rejected", width=w, depth=h, expected=self.towel_size)
                    self.log.error(f"towel looks {w * 100:.0f} x {h * 100:.0f} cm, expected {self.towel_size * 100:.0f} cm "
                                   f"square (+-{self.towel_size_tol * 100:.0f}%): re-perceiving instead of planning on it")
                    if self.out:
                        import cv2
                        cv2.imwrite(str(self.out / f"rejected_towel_obs{self.n_obs}.png"),
                                    cv2.cvtColor(P.draw(bev, det, contour), cv2.COLOR_RGB2BGR))
                    return False
        else:
            det, contour = P.landmarks_from_mask(bev, expect_angle_deg=self.shirt_angle)
            need = ("hem_left", "hem_right", "armpit_left", "armpit_right", "shoulder_left", "shoulder_right",
                    "sleeve_left_end", "sleeve_right_end")
            missing = [k for k in need if k not in det]
            problems = [f"missing {', '.join(missing)}"] if missing else []
            if det.get("_template_iou", 0) < self.shirt_min_iou:
                problems.append(f"template fit {det.get('_template_iou', 0):.2f} < {self.shirt_min_iou:.2f}")
            if not missing:
                hem_y = 0.5 * (det["hem_left"][1] + det["hem_right"][1])
                sh_y = 0.5 * (det["shoulder_left"][1] + det["shoulder_right"][1])
                problems += shirt_problems(det, collar_first=self.collar_first)
            if problems:
                self.ev("perceive_rejected", problems=problems, template_iou=det.get("_template_iou"))
                self.log.error("shirt landmarks rejected (" + "; ".join(problems) + "): re-perceiving")
                if self.out:
                    import cv2
                    cv2.imwrite(str(self.out / f"rejected_shirt_obs{self.n_obs}.png"),
                                cv2.cvtColor(P.draw(bev, det, contour), cv2.COLOR_RGB2BGR))
                return False
            self.landmarks = P.as_plan_landmarks({k: v for k, v in det.items() if not k.startswith("_")})
        self.ev("perceive", obs=self.n_obs, landmarks=self.landmarks, mask_cells=int(bev.sum()),
                angle_deg=det.get("_angle_deg"), template_iou=det.get("_template_iou"))
        self.bev0 = self.last_obs = bev
        self.flat_pts = G.mask_points(bev, *self.grid)
        self.log.info("landmarks: " + ", ".join(f"{k}=({v[0]:.3f},{v[1]:.3f})" for k, v in self.landmarks.items()))
        if self.out:
            import cv2
            cv2.imwrite(str(self.out / "detected_landmarks.png"), cv2.cvtColor(P.draw(bev, det, contour), cv2.COLOR_RGB2BGR))
        return True

    def plan(self):
        plan_fn = G.plan_towel if self.cloth == "towel" else G.plan_from_landmarks if not self.collar_first \
            else G.plan_rectangle if self.fold_style == "rectangle" else G.plan_triangle
        self.steps, self.folds = plan_fn(self.landmarks, inset=self.grasp_inset) if plan_fn is G.plan_rectangle \
            else plan_fn(self.landmarks)
        self.steps = self.steps[: self.max_steps]
        moved = self.approach_shirt()
        if moved is False:
            return False
        if moved:  # the model is in the new frame now: plan again from there
            self.steps, self.folds = plan_fn(self.landmarks, inset=self.grasp_inset) if plan_fn is G.plan_rectangle \
                else plan_fn(self.landmarks)
            self.steps = self.steps[: self.max_steps]
        if self.fold_style == "rectangle" and self.collar_first:
            self.choose_stances()
        self.side = None
        if any(st.get("stance") == "side" for st in self.steps):
            # Folds finished before the move (a fold split across it, rectangle 3/5 + 4/5, is not yet).
            moved = {st["fold"] for st in self.steps if st.get("stance") in ("side", "side2")}
            front = sorted({st["fold"] for st in self.steps if st.get("stance") not in ("side", "side2")} - moved)
            cloud = G.apply_folds(self.flat_pts, [self.folds[i] for i in front])
            try:
                self.side = self.away_stance(cloud)
            except ValueError as e:
                self.log.error(f"side stance: {e}")
                return False
            self.side["cloud_front"] = cloud
            self.ev("side_stance", pose=self.side["pose"], turn=self.side["turn"], far=self.side["far"])
            if self.side.get("kind") == "bottom":
                # From beyond the hem a long shirt's collar is past the arm's reach (run
                # 20261202-133907: 0.92 m out): those steps move on to the shirt's side (Reposition2).
                later = False
                for k, st in enumerate(self.steps):
                    if st.get("stance") != "side":
                        continue
                    later = later or not self.reach_planned(k, quiet=True)
                    if later:
                        st["stance"] = "side2"
                side2 = [st["label"] for st in self.steps if st.get("stance") == "side2"]
                if side2:
                    self.log.info(f"stances: out of reach beyond the hem, from the shirt's side: {'; '.join(side2)}")
                    self.ev("stances_side2", steps=side2)
        if self.steps and getattr(self, "last_grip_roll", 0.0):
            # The last fold grips with the fingers turned (operator, 2026-12-07: "rotate the gripper
            # 90 degrees so it grips the other way").
            self.steps[-1]["grip_roll"] = float(self.last_grip_roll)
        self.ev("plan", steps=[{"label": s["label"], "grasp": s["grasp"], "fold": s["fold"],
                                "stance": s.get("stance", "front")} for s in self.steps],
                folds=[[a, b, f] for a, b, f in self.folds])
        self._save()
        return self.front_clearance_ok() and self.plan_in_reach()

    def approach_shirt(self):
        """The shirt lies past the arm's reach for the folds done from here (run 20261207-165137: the
        sleeves 0.86 m out, the arm reaching 0.78): turn toward it, drive the shortfall, turn back,
        and line the model up with a new look (_move_to_stance). None: no move needed; True: moved
        (the caller re-plans from the moved model); False: the drive would cross the cloth."""
        if not getattr(self, "approach", False):
            return None
        ends = [self.io.ext_max - self.io.offs[pt][1] for pt in self.pitches if pt in self.io.offs]
        front = [st for st in self.steps if st.get("stance") not in ("side", "side2")]
        if not ends or not front:
            return None
        reach = max(ends) - 0.02  # the margin side_stance keeps (_side_limits)
        bx, by, yaw = self.io.base_xy_yaw()
        pts = np.array([p for st in front for p in (st["grasp"], G.target_for(st["grasp"], self.folds[st["fold"]]))])
        out = -G.to_frame(pts, (bx, by, yaw))[:, 1]  # distance out on the arm side
        d = float(out.max()) - reach
        if d <= 0:
            return None
        # Toward the shirt is the arm side (-y of the base).
        toward = yaw - math.pi / 2
        end = (bx + d * math.cos(toward), by + d * math.sin(toward))
        turn_r = self.base_geom()[1] + self.cloth_margin()
        problems = G.route_problems(self.flat_pts, (bx, by), [(bx, by), end], end, self.base_half_width,
                                    turn_r, self.cloth_margin())
        if (np.linalg.norm(self.flat_pts - end, axis=1) < turn_r).any():
            problems.append("cloth inside the turn there")
        self.ev("approach", shortfall=d, farthest_m=float(out.max()), reach_m=reach, end=end, problems=problems)
        if problems:
            self.log.error(f"the shirt is {100 * d:.0f} cm past the arm's reach, and driving toward it would cross it "
                           f"({'; '.join(problems)}): move it {100 * d + 3:.0f} cm toward the robot and run again")
            return False
        self.log.info(f"the shirt is {100 * d:.0f} cm past the arm's reach: driving {100 * d:.0f} cm toward it")
        self._move_to_stance({"kind": "approach", "pose": (end[0], end[1], yaw), "route": [(bx, by), end],
                              "turn": (bx, by), "headings": [toward, yaw]})
        return True

    def choose_stances(self):
        """Fold from where the robot parks whenever the arm reaches: each group of side-stance
        steps (consecutive steps of one fold, so a fold is never split across a move) whose grasp
        and place points are all in reach from here becomes a front step, until the first group
        that is not; that group and everything after it stay at the side stance (Reposition)."""
        groups = []
        for k, st in enumerate(self.steps):
            if st.get("stance") != "side":
                continue
            if groups and groups[-1][-1] == k - 1 and self.steps[k - 1]["fold"] == st["fold"]:
                groups[-1].append(k)
            else:
                groups.append([k])
        moved, why = [], None
        if self.far_stance == "bottom":
            # From beyond the hem the near half of a fold is as easy as the far half, so a fold may be
            # split across the move: every step in reach from here stays here, up to the first one
            # that is not (rectangle: sleeves and the shoulder here, hem corner and collar from the hem).
            groups = [[k] for g in groups for k in g]
        for g in groups:
            out = [k for k in g if self.step_pitches(self.steps[k]["grasp"],
                                                     G.target_for(self.steps[k]["grasp"], self.folds[self.steps[k]["fold"]])) is None]
            if out:
                why = f"{self.steps[out[0]]['label']} is out of reach from here"
                break
            for k in g:
                self.steps[k]["stance"] = "front"
                moved.append(self.steps[k]["label"])
        side = [st["label"] for st in self.steps if st.get("stance") == "side"]
        self.log.info("stances: " + ("every step from here, no Reposition" if not side else
                                     f"{why}: Reposition ({self.far_stance}) before {side[0]}"))
        self.ev("stances", front=[st["label"] for st in self.steps if st.get("stance") != "side"], side=side, why=why)

    def front_clearance_ok(self):
        """The base drives along the shirt for the front steps (a carry along the base is a drive):
        no cloth within base_cloth_clearance of the base's side over the stretch of floor it drives
        across. Otherwise stop and say how far to move the shirt away."""
        fp = self.io.base_footprint() or {"x_min": -self.base_geom()[1], "x_max": self.base_geom()[1]}
        hw = self.base_half_width
        bx, by, _ = self.io.base_xy_yaw()
        xs = [bx]
        for st in self.steps:
            if st.get("stance") in ("side", "side2"):
                continue
            g = np.asarray(st["grasp"], float)
            t = G.target_for(g, self.folds[st["fold"]])
            pts = self.step_pitches(g, t)
            if pts is None:
                continue  # plan_in_reach reports it
            for xy, pitch in ((g, pts[0]), (t, pts[1])):
                xs.append(bx + self.io.ik(np.r_[xy, self.table_z + 0.03], pitch)[0])
        lo, hi = min(xs) + fp["x_min"], max(xs) + fp["x_max"]
        cloth = self.flat_pts[(self.flat_pts[:, 0] > lo) & (self.flat_pts[:, 0] < hi)]
        if not len(cloth):
            return True
        gap = float(np.min(np.abs(cloth[:, 1] - by))) - hw
        self.ev("front_clearance", gap=gap, needs=self.base_cloth_clearance, drive_x=[lo, hi])
        if gap >= self.base_cloth_clearance:
            return True
        if gap >= self.cloth_margin():
            self._tight("front drive", [f"cloth {gap:.2f} m from the base's side"])
            return True
        self.log.error(f"the shirt is under the base where it drives ({100 * gap:.0f} cm from its side): "
                       f"move the shirt {100 * (self.cloth_margin() - gap) + 1:.0f} cm away from the robot and run again")
        return False

    def reach_planned(self, k, quiet=False):
        """check_reach for a step done from where the robot is now; side-stance steps (before the
        robot has moved there) are checked against the planned side pose: distance out from the
        new drive line within the arm's span at some wrist pitch."""
        st = self.steps[k]
        if st.get("stance") != "side" or self.side is None or self.side.get("done"):
            return self.check_reach(k)
        spans = [(-self.io.offs[pt][1], self.io.ext_max - self.io.offs[pt][1]) for pt in self.pitches if pt in self.io.offs]
        if not spans:
            return True
        tgt = G.target_for(st["grasp"], self.folds[st["fold"]])
        out = -G.to_frame(np.array([st["grasp"], tgt]), self.side["pose"])[:, 1]  # distance out on the arm side
        ok = any(all(lo + 0.01 <= d <= hi - 0.01 for d in out) for lo, hi in spans) or \
            all(any(lo + 0.01 <= d <= hi - 0.01 for lo, hi in spans) for d in out)
        if not ok and not quiet:
            self.log.error(f"{st['label']}: from the side stance, grasp/place {np.round(out, 3)} m out; "
                           "arm reaches " + ", ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in spans))
        return ok

    def stance_out_of_reach(self, pose, ks):
        """Labels (comma-joined, '' if none) of the steps ks whose grasp or place point is out of the
        arm's span from a base at pose (plan frame), by the same test as reach_planned."""
        spans = [(-self.io.offs[pt][1], self.io.ext_max - self.io.offs[pt][1]) for pt in self.pitches if pt in self.io.offs]
        if not spans:
            return ""
        out = []
        for k in ks:
            st = self.steps[k]
            tgt = G.target_for(st["grasp"], self.folds[st["fold"]])
            d = -G.to_frame(np.array([st["grasp"], tgt]), pose)[:, 1]  # distance out on the arm side
            ok = any(all(lo + 0.01 <= x <= hi - 0.01 for x in d) for lo, hi in spans) or \
                all(any(lo + 0.01 <= x <= hi - 0.01 for lo, hi in spans) for x in d)
            if not ok:
                out.append(st["label"])
        return ", ".join(out)

    def later_side_step(self, k):
        """A side-stance step while the robot is still at the front stance (reach not known yet)."""
        if self.steps[k].get("stance") == "side2":
            return not getattr(self, "side2_done", False)  # planned only once the robot is beyond the hem
        return self.steps[k].get("stance") == "side" and self.side is not None and not self.side.get("done")

    def reach_shortfall(self, xy):
        """How far (m) xy is past the arm's reach from where the base is now, at the best wrist
        pitch (<= 0 when in reach): the distance to move the shirt toward the robot."""
        z = self.table_z + 0.03
        need = [self.io.ik(np.r_[xy, z], pt)[1] - self.io.ext_max for pt in self.pitches if pt in self.io.offs]
        return min(need) if need else None

    def stop_for_required(self, k):
        """A step the rest of the fold is laid on (triangle hem corners, rectangle half fold) is out of reach: fail with
        how far to move the shirt, never skip it (run 142757 skipped step 4 and the tip, thirds and
        final fold went onto half a triangle)."""
        st = self.steps[k]
        tgt = G.target_for(st["grasp"], self.folds[st["fold"]])
        far = [v for v in (self.reach_shortfall(st["grasp"]), self.reach_shortfall(tgt)) if v is not None]
        move = f"move the shirt {100 * max(far) + 3:.0f} cm toward the robot" if far and max(far) > 0 \
            else "move the shirt toward the robot"
        self.log.error(f"{st['label']} is out of reach and the later folds depend on it: stopping. "
                       f"{move} and run again.")
        self.ev("required_step_unreachable", step=st["label"], shortfall_m=max(far) if far else None)
        return False

    def check_reach_or_skip(self, k):
        """CheckReach: with skip_unreachable, a step out of reach from where the robot is now is
        skipped (do_step and verify pass it through) instead of failing the fold. A required step
        (see stop_for_required) is never skipped."""
        if self.check_reach(k):
            return True
        if (self.side is not None and self.side.get("kind") == "bottom" and self.side.get("done")
                and self.steps[k].get("stance") == "side" and not getattr(self, "side2_done", False)):
            # Planned in reach from beyond the hem, but not from where the robot really stands (run
            # 20261202-133907: collar 0.92 m out): move on to the shirt's side and check again there.
            self.log.warn(f"{self.steps[k]['label']}: out of reach beyond the hem; moving to the shirt's side")
            self.ev("side2_fallback", step=self.steps[k]["label"])
            for st in self.steps[k:]:
                st["stance"] = "side2"
            if self.reposition_side() and self.check_reach(k):
                return True
        if not self.skip_unreachable:
            return False
        if self.steps[k].get("required"):
            return self.stop_for_required(k)
        self.skipped_steps.add(k)
        self.log.warn(f"skip_unreachable: skipping {self.steps[k]['label']}")
        self.ev("step_skipped", step=self.steps[k]["label"])
        return True

    def plan_in_reach(self):
        """Every step's grasp and place point within reach, checked before the first fold (run
        131535 folded three steps and then stopped on a shoulder 0.86 m out). Fails the plan
        with how far to move the shirt, unless skip_unreachable (the tree then drops those steps)."""
        out = [k for k in range(len(self.steps)) if not self.reach_planned(k)]
        later = [k for k in out if self.later_side_step(k)]
        if later:
            # From the side stance: only an estimate before the move. Fold what can be folded from
            # here; CheckReach decides after Reposition, from the new pose and a new look.
            labels = [self.steps[k]["label"] for k in later]
            self.ev("plan_side_reach_warning", steps=labels)
            self.log.warn(f"may be out of reach from the side stance (checked again there): {'; '.join(labels)}")
            out = [k for k in out if k not in later]
        if not out:
            return True
        far = 0.0
        for k in out:
            pts = np.array([self.steps[k]["grasp"], G.target_for(self.steps[k]["grasp"], self.folds[self.steps[k]["fold"]])])
            if self.steps[k].get("stance") == "side" and self.side is not None and not self.side.get("done"):
                pts = G.to_frame(pts, self.side["pose"])
            far = max(far, float(np.max(-pts[:, 1])))  # distance out on the arm side
        ends = [self.io.ext_max - self.io.offs[pt][1] for pt in self.pitches if pt in self.io.offs]
        reach = max(ends) if ends else None
        labels = [self.steps[k]["label"] for k in out]
        self.ev("plan_out_of_reach", steps=labels, farthest_m=far, reach_m=reach)
        if self.skip_unreachable:
            self.log.warn(f"out of reach, skipping: {'; '.join(labels)}")
            return True
        closer = f" (arm reaches {reach:.2f} m): move the shirt {far - reach + 0.03:.2f} m toward the robot" \
            if reach is not None and far > reach else ": move the shirt toward the robot"
        self.log.error(f"out of reach: {'; '.join(labels)}. Farthest point {far:.2f} m out{closer} and run "
                       "again, or add skip_unreachable:=true for a partial fold")
        return False

    # ---- execution
    def _cloud(self, extra_fold=None):
        folds = [self.folds[i] for i in self.folds_done] + ([self.folds[extra_fold]] if extra_fold is not None else [])
        return G.apply_folds(self.flat_pts, folds)

    def _reaches(self, xy, pitch):
        """Can the gripper at this wrist pitch get 3 cm above the surface at xy?"""
        z = max(self.table_z, self.reach_z_min.get(pitch, self.table_z)) + 0.03
        return self.io.reachable(np.r_[xy, z], margin=0.01, pitch=pitch)

    def pitch_for(self, *xys):
        """First wrist pitch (pointing down, then reach_pitch) that reaches all of these points; None if none does."""
        for pitch in self.pitches:
            if all(self._reaches(xy, pitch) for xy in xys):
                return pitch
        return None

    def step_pitches(self, grasp_xy, target_xy):
        """(grasp pitch, place pitch) for one pick-place, or None if a point is out of reach.
        One pitch for both when one reaches both. Each pitch covers a band as deep as the arm's
        travel (0.52 m), and a fold across the whole shirt (hem up to the shoulders) is deeper
        than that: then the wrist turns in the air during the carry (pick_place)."""
        both = self.pitch_for(grasp_xy, target_xy)
        if both is not None:
            return both, both
        g, t = self.pitch_for(grasp_xy), self.pitch_for(target_xy)
        return None if g is None or t is None else (g, t)

    SLIDE_MAX = 0.06  # m: how far a side-stance grasp may slide toward the robot to come within reach
    SLIDE_STEP = 0.01
    SLIDE_KEEP = 0.04  # m: ... staying at least this far from the fold line (on the flap)

    def slide_into_reach(self, k, grasp):
        """A side-stance step whose grasp or place point is just past the arm's reach (the far hem
        corner and third): the nearest point on the same flap, up to SLIDE_MAX toward the robot
        (+y, the base's drive line), that is in reach. The fold line stays put, so the flap still
        folds there; only its last few cm trail. None if there is none (or not a side step)."""
        st = self.steps[k]
        if st.get("stance") not in ("side", "side2"):
            return None
        a, b, side_pt = (np.asarray(p, float) for p in self.folds[st["fold"]])
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        s = np.sign((side_pt - a) @ n)
        grasp = np.asarray(grasp, float)
        for i in range(1, int(round(self.SLIDE_MAX / self.SLIDE_STEP)) + 1):
            g = grasp + np.array([0.0, i * self.SLIDE_STEP])
            if s * ((g - a) @ n) < self.SLIDE_KEEP:
                return None  # slid off the flap
            if self.step_pitches(g, G.target_for(g, self.folds[st["fold"]])) is not None:
                return g
        return None

    def check_reach(self, k):
        st = self.steps[k]
        tgt = G.target_for(st["grasp"], self.folds[st["fold"]])
        if self.step_pitches(st["grasp"], tgt) is not None:
            return True
        slid = self.slide_into_reach(k, st["grasp"])
        if slid is not None:
            self.log.info(f"{st['label']}: out of reach as planned; grasping "
                          f"{100 * np.linalg.norm(slid - np.asarray(st['grasp'], float)):.0f} cm nearer the robot instead")
            return True
        for name, xy in (("grasp", st["grasp"]), ("place", tgt)):
            if self.pitch_for(xy) is None:
                self.log.error(f"{st['label']}: {name} point {np.round(xy, 3)} unreachable at wrist pitch "
                               + " or ".join(f"{p_:.2f}" for p_ in self.pitches))
        return False

    def base_geom(self):
        """(half width, turn radius) of the base: from the URDF (StretchIO.base_footprint), else the
        base_half_width / base_turn_radius parameters."""
        fp = self.io.base_footprint()
        if fp is None:
            return self._base_half_width_param, self.base_turn_radius
        return fp["half_width"], fp["turn_radius"]

    @property
    def base_half_width(self):
        return self.base_geom()[0]

    def side_standoff_min(self):
        """Nearest a stance away from the front may stand to the cloth: the base's side plus
        base_cloth_clearance, and at least stance_gap (what _hold_gap keeps on arrival)."""
        return self.base_half_width + max(self.base_cloth_clearance, getattr(self, "stance_gap", None) or 0.0)

    def _side_limits(self, stance="side"):
        """side_stance limits: the grasp and place points of the folds still to do from that stance
        within the arm's reach (2 cm margin), base side >= base_cloth_clearance off the cloth."""
        ends = [self.io.ext_max - self.io.offs[pt][1] for pt in self.pitches if pt in self.io.offs]
        return {"max_far": max(ends) - 0.02 if ends else None, "min_standoff": self.side_standoff_min(),
                "reach_pts": self.stance_points(stance)}

    def stance_points(self, stance):
        """Grasp and place points (N, 2) of the steps still to do from `stance` (not skipped)."""
        skipped = getattr(self, "skipped_steps", set())
        pts = []
        for k, st in enumerate(getattr(self, "steps", None) or []):
            if st.get("stance") == stance and k not in skipped:
                pts += [np.asarray(st["grasp"], float), G.target_for(st["grasp"], self.folds[st["fold"]])]
        return np.array(pts).reshape(-1, 2)

    def away_stance(self, cloud, standoff=None):
        """The stance for the steps out of reach from the front (far_stance): the shirt's side
        (G.side_stance) or beyond its hem (G.bottom_stance). standoff: base centre to the nearest
        cloth (default side_standoff, at least side_standoff_min)."""
        # A given standoff is kept: the caller checks reach for the steps themselves (stance_out_of_reach),
        # not the whole shirt's far edge (max_far), which would shrink it straight back.
        lim = self._side_limits() if standoff is None else {}
        standoff = max(self.side_standoff, self.side_standoff_min()) if standoff is None else standoff
        if self.far_stance == "bottom":
            _, _, v, _, _ = G.shirt_axes(self.landmarks)
            bx = self.io.base_xy_yaw()[0]
            sp = G.bottom_stance(cloud, v, standoff,
                                 base_xy=self.io.base_xy_yaw()[:2],
                                 turn_clear=self.base_geom()[1] + self.base_cloth_clearance, **lim)
            if self.bottom_route in ("forward", "backward"):
                # Only around that end (bottom_route): the room past the other may hold cables.
                want = 1.0 if self.bottom_route == "forward" else -1.0
                sp["routes"] = [r for r in sp["routes"] if np.sign(r[0][0] - bx) == want]
                sp["route"] = sp["routes"][0]
                sp["turn"] = sp["route"][0]
            return sp
        _, u, _, _, _ = G.shirt_axes(self.landmarks)
        return G.side_stance(cloud, u, standoff, **lim)

    def side_clearance(self, cloud, clearance=None):
        """Problems (list of str) with driving to self.side: cloth within `clearance` (default
        base_cloth_clearance) of the drive along the current heading, of the turn, or of the drive
        along the new heading."""
        c = self.base_cloth_clearance if clearance is None else clearance
        sp, problems = self.side, []
        (tx, ty), (px, py, yaw) = sp["turn"], sp["pose"]
        bx, by, _ = self.io.base_xy_yaw()
        if sp.get("kind") == "bottom":
            # Around the nearer end of the shirt, else the other one (run 20261202-122652: an
            # unfolded sleeve lay 2 cm off the drive line past the +x end).
            found = []
            for route in sp.get("routes", [sp["route"]]):
                found = G.route_problems(cloud, (bx, by), route, (px, py), self.base_half_width,
                                         self.base_geom()[1] + c, c)
                if not found:
                    sp["route"], sp["turn"] = route, route[0]
                    return []
                problems.append(f"around x {route[0][0]:+.2f}: " + "; ".join(found))
            return problems
        # 1. Along the current drive line (y ~ by) from here to the turn point.
        lo, hi = sorted((bx, tx))
        on = (cloud[:, 0] > lo - self.base_half_width) & (cloud[:, 0] < hi + self.base_half_width)
        if on.any():
            gap = float(np.min(np.abs(cloud[on, 1] - by)))
            if gap < self.base_half_width + c:
                problems.append(f"cloth {gap:.2f} m from the drive line to the turn point")
        # 2. The turn.
        d = float(np.min(np.linalg.norm(cloud - [tx, ty], axis=1)))
        turn_r = self.base_geom()[1] + c
        if d < turn_r:
            problems.append(f"cloth {d:.2f} m from the turn point (needs {turn_r:.2f})")
        # 3. Along the new drive line: the standoff from the nearest cloth.
        if sp.get("standoff", self.side_standoff) < self.base_half_width + c - 1e-6:
            problems.append(f"standoff {sp.get('standoff', self.side_standoff):.2f} m too small for the base")
        return problems

    def cloth_margin(self):
        """The least gap the base may pass the cloth by: base_cloth_margin (default 0, i.e. not
        over it). base_cloth_clearance is only what the stance and route aim for."""
        return getattr(self, "base_cloth_margin", 0.0)

    def _tight(self, where, problems):
        self.log.warn(f"{where}: less than {100 * self.base_cloth_clearance:.0f} cm between the base and the cloth "
                      "(" + "; ".join(problems) + "); clear of it, so driving on")
        self.ev("tight_clearance", where=where, problems=problems, aim=self.base_cloth_clearance,
                margin=self.cloth_margin())

    STANDOFF_STEP = 0.02  # m: how much farther out each retry of a blocked stance stands
    STANDOFF_MAX = 0.60  # m: never farther than this from the cloth

    def reposition(self):
        """Move from the front stance to the side stance (see G.side_stance): stow the arm, back
        along the current heading to the turn point, turn 90 degrees, drive along the new heading
        level with the shirt. Then re-anchor the plan frame there (so heading hold, looks and the
        perception grid work as before), carry the fold model over, look again and register the
        predicted shirt onto what the camera sees (corrects the odometry of the move)."""
        if self.side is None or self.side.get("done"):
            return True
        io = self.io
        # First line the model up with the last look (Verify's, after the last front fold): the
        # sleeve folds push the shirt away from the robot (3 cm by step 2 in run 142757). Without
        # this the stale model's near edge set the drive line, and the robot stood 7 cm too far
        # out: the far hem corner and third (steps 4, 7) ended 0.86 m away, past the arm's reach.
        if self.last_obs is not None and self.last_obs.any() and self.realigned_folds != len(self.folds_done):
            self.realign(self.last_obs, "reposition: before the move")
        # Plan the move around the cloth the camera saw last as well as the model: a sleeve that
        # did not fold (no grasp check) still lies where the base would turn and drive.
        cloud = self._cloud()
        if self.last_obs is not None and self.last_obs.any():
            cloud = np.vstack([cloud, G.mask_points(self.last_obs, *self.grid)])
        try:
            sp = self.side = self.away_stance(cloud)
        except ValueError as e:
            self.log.error(f"reposition: {e}")
            return False
        problems = self.side_clearance(cloud)
        # Not enough room: stand farther out, STANDOFF_STEP at a time, while the steps this stance
        # is for stay in reach (run 20261207-164208 stopped over 1 cm on its one try).
        skipped = getattr(self, "skipped_steps", set())
        todo = [k for k, st in enumerate(self.steps) if st.get("stance") == "side" and k not in skipped]
        # base_cloth_clearance is the aim, not a gate: the nearest stance that meets it while the
        # steps stay in reach; else the nearest whose route clears the cloth at all (cloth_margin).
        rejected, standoff, fallback = [], float(sp.get("standoff", self.side_standoff)), None
        while True:
            if fallback is None and not self.side_clearance(cloud, self.cloth_margin()):
                fallback = sp
            problems = self.side_clearance(cloud)
            if not problems:
                break
            rejected.append(f"standoff {standoff:.2f} m: " + "; ".join(problems))
            standoff += self.STANDOFF_STEP
            if standoff > self.STANDOFF_MAX + 1e-9:
                break
            try:
                nxt = self.away_stance(cloud, standoff)
            except ValueError:
                break
            far = self.stance_out_of_reach(nxt["pose"], todo)
            if far:
                rejected.append(f"standoff {standoff:.2f} m: {far} out of reach")
                break
            sp = self.side = nxt
        if problems and fallback is not None:
            sp = self.side = fallback
            self.side_clearance(cloud, self.cloth_margin())  # its route, chosen at the margin
            self._tight("reposition", problems)
            problems = []
        self.ev("reposition_start", pose=sp["pose"], turn=sp["turn"], problems=problems,
                standoff=float(sp.get("standoff", standoff)), rejected=rejected)
        if problems:
            problems = rejected[-3:]
            where = "beyond the shirt's hem" if sp.get("kind") == "bottom" else "to the shirt's side"
            self.log.error(f"reposition: not enough room to move {where}: " + "; ".join(problems))
            return False
        return self._move_to_stance(sp)

    def reposition_side(self):
        """Second move (far_stance:=bottom, a long shirt): from beyond the hem to the shirt's side,
        for the steps the arm does not reach from the hem (the collar). G.side_stance from here,
        the nearest standoff whose drive, turn and new line all clear the cloth."""
        if getattr(self, "side2_done", False):
            return True
        cloud = self._cloud()
        if self.last_obs is not None and self.last_obs.any():
            cloud = np.vstack([cloud, G.mask_points(self.last_obs, *self.grid)])
        _, u, _, _, _ = G.shirt_axes(self.landmarks)
        lim = self._side_limits("side2")
        todo = [k for k, st in enumerate(self.steps) if st.get("stance") == "side2" and k not in self.skipped_steps]
        sp, problems, rejected, fallback = None, ["no standoff tried"], [], None
        # Nearest standoff first; a farther one only while the steps this stance is for stay in
        # reach. Run 20261207-161739 stepped out to 0.63 m (every nearer standoff failed a clearance
        # check, which went unlogged) and then stood with the tip 0.98 m out: a 1.5 m drive for
        # steps the arm could never reach.
        for standoff in np.arange(self.side_standoff_min(), (lim["max_far"] or 0.8) - 0.1, 0.02):
            try:
                sp = self.side = G.side_stance(cloud, u, float(standoff))
            except ValueError as e:
                self.log.error(f"reposition to the side: {e}")
                return False
            far = self.stance_out_of_reach(sp["pose"], todo)
            if far:
                problems = [f"standoff {standoff:.2f} m: {far} out of reach"]
                rejected.append(problems[0])
                break
            if fallback is None and not self.side_clearance(cloud, self.cloth_margin()):
                fallback = sp
            problems = self.side_clearance(cloud)
            if not problems:
                break
            rejected.append(f"standoff {standoff:.2f} m: " + "; ".join(problems))
        if problems and fallback is not None:  # clear of the cloth, just not by base_cloth_clearance
            sp = self.side = fallback
            self.side_clearance(cloud, self.cloth_margin())
            self._tight("reposition to the side", problems)
            standoff, problems = sp.get("standoff", standoff), []
        self.ev("reposition_start", pose=sp["pose"], turn=sp["turn"], problems=problems, second=True,
                standoff=float(standoff), rejected=rejected)
        if problems:
            self.log.error("reposition: no stance at the shirt's side both clears the cloth and reaches "
                           f"{', '.join(self.steps[k]['label'] for k in todo)}: " + " | ".join(rejected[-4:]))
            return False
        sp["long"] = True
        ok = self._move_to_stance(sp)
        self.side2_done = ok
        return ok

    def _hem_check(self, sp, goal, yaw):
        """Bottom route, at the end of the drive down past the hem, before the last turn: look, line
        the model up with the cloth, and drive along so the base's side ends base_cloth_clearance
        from the hem (the drive and turns on carpet slip: run 20261202-133907 stood ~13 cm too far
        out). Re-anchors the plan frame here. Returns the last leg's (goal, heading) in the new
        frame (moved with it even when the look finds too little cloth), or None when the shirt is not
        on the arm side (nothing re-anchored)."""
        io = self.io
        b = self.dr_pose()
        arm = np.array([math.sin(b[2]), -math.cos(b[2])])  # the base's -y (arm side), plan frame
        if (self._cloud().mean(0) - np.asarray(b[:2])) @ arm <= 0:
            return None
        sp.setdefault("reanchors", []).append([float(v) for v in b])
        io.reanchor()
        self.heading_reset()
        self.dr_reset()
        self.transform_model(lambda xy: G.to_frame(xy, b))
        # The plan frame moved here: the last leg goes with it even if the look below finds nothing.
        keep = G.to_frame(np.atleast_2d(np.asarray(goal, float)[:2]), b)[0], yaw - b[2]
        obs = self.observe(purpose="reposition_check")
        if obs is None or not obs.any():
            return keep
        # From here the shirt is mostly behind the base and the head camera sees only its hem end,
        # so measure the hem directly (nearest seen cloth along the heading, within 0.3 m of the
        # model, robust to specks) and leave the model to the full look after the last turn.
        cloud = self._cloud()
        seen = G.mask_points(obs, *self.grid)
        if len(seen):
            dist = np.min(np.linalg.norm(seen[:, None, :] - cloud[None, :: max(1, len(cloud) // 400), :], axis=2), axis=1)
            seen = seen[dist < 0.30]
        if len(seen) < 30:
            self.log.warn("reposition: hem check saw too little cloth; keeping the planned stance")
            return keep
        near = float(np.percentile(seen[:, 0], 98))  # the hem: the cloth nearest along the heading (the shirt is behind)
        # 2 cm over the standoff: the move on to the shirt's side (Reposition2) first drives along this line.
        d = float(np.clip(near + sp.get("standoff", self.side_standoff_min()) + 0.02, -0.40, 0.30))
        self.ev("hem_check", near=near, drive=d)
        self.log.info(f"reposition: hem {-near:.2f} m behind the base; driving {100 * d:+.0f} cm so its side "
                      f"ends {100 * self.base_cloth_clearance + 2:.0f} cm from it")
        if abs(d) > 0.005:
            self.dr_drive(d)
        along = 0.5 * (float(cloud[:, 1].min()) + float(cloud[:, 1].max()))  # level with the shirt's middle
        return np.array([self._dr[0], along]), yaw - b[2]

    def dr_reset(self):
        """Dead reckoning for a stance move: position from the wheels' distance along the true
        heading (gyro), not odometry's own pose. Odometry integrates its position along its own
        heading, which drifts 10-17 degrees over the turns on carpet: run 20261207-165716's 1.4 m
        leg down past the hem ended 28 cm off in odometry and the model came over 19 cm off."""
        self._dr = np.asarray(self.io.base_xy_yaw()[:2], float).copy()

    def dr_pose(self):
        """(x, y, yaw) of the base in the plan frame: dead-reckoned position, true heading."""
        return np.r_[self._dr, self.true_heading()]

    def dr_drive(self, d, hold=False):
        """move_base_by(d) along the base's heading, adding the distance the wheels covered to the
        dead-reckoned position along the true heading."""
        io = self.io
        a, th = io.base_xy_yaw(), self.true_heading()
        io.move_base_by(d, hold=hold)
        b = io.base_xy_yaw()
        ds = float((np.asarray(b[:2]) - a[:2]) @ [math.cos(a[2]), math.sin(a[2])])
        self._dr = self._dr + ds * np.array([math.cos(th), math.sin(th)])

    def heading_reset(self):
        """Start tracking the base heading from here (the start of a move, or a re-anchor)."""
        self._hd0 = (float(self.io.base_xy_yaw()[2]), self.io.imu_yaw())

    def true_heading(self):
        """Base heading in the plan frame for Reposition's turns: odometry's at heading_reset plus
        the gyro's turn since. Odometry alone without a usable IMU. Run 20261207-161739: after a
        move with two 90 degree turns odometry put the base on its planned pose to 0.2 degrees, but
        the next look found the shirt turned 8 degrees and 16 cm off (the wheels slip turning on
        carpet; odometry counts the slip as turning)."""
        o0, i0 = getattr(self, "_hd0", (0.0, None))
        i1 = self.io.imu_yaw()
        if i0 is None or i1 is None or self.io.imu_sign is None:  # no gyro, or not yet matched to a turn
            return float(self.io.base_xy_yaw()[2])
        return o0 + (self.io.imu_sign or 1.0) * (i1 - i0)

    IMU_RATIO = (0.8, 1.25)  # gyro turn / odometry turn accepted as the same turn (slip is a few %)

    def check_imu_turn(self, o0, i0):
        """After a turn: does the gyro agree with odometry (sign, rough size)? The first big turn
        settles the gyro's sign; a turn that does not match (wrong units, no gyro) switches the
        IMU off for the run, back to odometry."""
        io = self.io
        i1 = io.imu_yaw()
        if i0 is None or i1 is None:
            return
        do = (io.base_xy_yaw()[2] - o0 + math.pi) % (2 * math.pi) - math.pi
        di = i1 - i0
        if abs(do) < 0.2:
            return
        r = di / do
        lo, hi = self.IMU_RATIO
        sign = 1.0 if lo <= r <= hi else -1.0 if lo <= -r <= hi else None
        self.ev("imu_turn", odom=do, imu=di, ratio=r, sign=sign)
        if sign is None or (io.imu_sign is not None and sign != io.imu_sign):
            self.log.warn(f"base gyro turned {math.degrees(di):+.0f} deg where odometry turned {math.degrees(do):+.0f}: "
                          "turning on odometry from here")
            io.imu_on = False
            return
        if io.imu_sign is None:
            io.imu_sign = sign
            self.log.info(f"base gyro matches odometry (ratio {r:+.2f}): turns close on the gyro")

    def turn_to(self, yaw):
        """Turn the base to heading yaw (plan frame) on true_heading, to 0.6 degrees."""
        io = self.io
        for _ in range(3):
            err = (yaw - self.true_heading() + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 0.01:
                break
            o0, i0 = float(io.base_xy_yaw()[2]), io.imu_yaw()
            io.rotate_base(err)
            if io.imu_sign is None:
                # The first big turn decides whether the gyro is usable; once it is, true_heading
                # measures this turn on it too (heading_reset kept the gyro reading from before it),
                # and the next pass corrects what odometry missed.
                self.check_imu_turn(o0, i0)

    def _move_to_stance(self, sp):
        """Drive sp's route (turn points, then the stance pose), re-anchor there, look and line the
        fold model up with the cloth. Turns close on the base gyro (true_heading)."""
        io = self.io
        self.heading_reset()
        self.dr_reset()
        route = sp.get("route", [sp["turn"]])
        headings = sp.get("headings", [sp["pose"][2]])
        self.log.info(f"reposition ({sp.get('kind', 'side')}): to ({sp['pose'][0]:+.2f}, {sp['pose'][1]:+.2f}) heading "
                      f"{math.degrees(sp['pose'][2]):+.0f} deg via " + ", ".join(f"({x:+.2f}, {y:+.2f})" for x, y in route))
        # On the floor the arm only needs to clear the base (clear_lift, ~0.35), not the top of the
        # mast: the trip to 0.98 and back cost ~11 s per move (run 20261207-155437).
        clear = getattr(io, "clear_lift", None)
        io._raise_clear(0.98 if clear is None else clear)
        io.send({"wrist_extension": 0.0, "joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0})
        for _ in range(3):  # along the current heading to the first turn point (move_base_to_x)
            b = self.dr_pose()
            d = (route[0][0] - b[0]) / max(math.cos(b[2]), 0.5)
            if abs(d) < 0.005:
                break
            self.dr_drive(d, hold=True)
        legs = [np.asarray(p, float) for p in [*route[1:], sp["pose"][:2]]]
        headings = list(headings)
        wide = sp.get("kind") == "bottom" or bool(sp.get("long"))
        sp["pose_now"] = [float(v) for v in sp["pose"]]  # the stance in the current plan frame (sp["pose"]: as planned)
        for i in range(len(legs)):
            yaw, goal = headings[i], legs[i]
            self.turn_to(yaw)  # the turn is open loop: check and correct the heading before driving
            start = self.dr_pose()
            self._drive_leg(goal, yaw)
            self.ev("reposition_leg", goal=list(goal[:2]), heading=yaw, base=self.dr_pose(), odom=io.base_xy_yaw())
            if sp.get("kind") == "bottom" and i == len(legs) - 2:
                nxt = self._hem_check(sp, legs[-1], headings[-1])
                if nxt is not None:
                    legs[-1], headings[-1] = nxt
                    sp["pose_now"] = [float(legs[-1][0]), float(legs[-1][1]), float(headings[-1])]
            elif i < len(legs) - 1 and np.linalg.norm(np.asarray(goal[:2]) - start[:2]) >= self.LOOK_LEG_MIN:
                # A long leg ends a few degrees of heading off and 10-20 cm to the side (run
                # 20261207-171307: 14 cm past the hem after a 1.25 m leg). Look at the shirt and move
                # the rest of the route with it before going on.
                rest = self._relocate(sp, list(zip(legs[i + 1:], headings[i + 1:])), "route", wide=True)
                legs[i + 1:], headings[i + 1:] = [g for g, _ in rest], [h for _, h in rest]
        # Arrived: measure the stance on the shirt and drive the rest of the way to it.
        for attempt in range(self.STANCE_TRIES + 1):
            self._relocate(sp, [], "reached" if attempt == 0 else "corrected", wide=wide and attempt == 0)
            if attempt == self.STANCE_TRIES or not self._stance_fix(sp):
                break
        self.ev("reposition_reached", planned=sp["pose"], stance_now=sp["pose_now"], reanchors=sp.get("reanchors"),
                odom=io.base_xy_yaw())
        sp["done"] = True
        return True

    LOOK_LEG_MIN = 0.5  # m: after a route leg this long, look at the shirt and correct the rest of the route
    STANCE_TOL = 0.03  # m: arrive this close to the stance along the shirt, measured on it, or drive the rest
    STANCE_TOL_SIDE = 0.01  # m: ... and this close toward / away from the cloth (the gap to it, stance_gap)
    STANCE_TOL_YAW = math.radians(3.0)
    STANCE_FIX_MAX = 0.35  # m: further off than this the look is not trusted to drive on
    STANCE_TRIES = 2  # correction drives at most (each followed by another look)

    def _drive_leg(self, goal, yaw):
        """Drive along heading yaw until level with goal (dead-reckoned)."""
        h = np.array([math.cos(yaw), math.sin(yaw)])
        for _ in range(3):
            b = self.dr_pose()
            d = float((np.array(goal[:2]) - b[:2]) @ h)
            if abs(d) < 0.005:
                break
            self.dr_drive(d)

    @staticmethod
    def _rigid_fit(a, b):
        """Rigid 2D map (rotation + shift) taking points a onto b (least squares): (f(xy), dyaw)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca).T @ (b - cb)
        th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        return (lambda xy: (np.atleast_2d(np.asarray(xy, float)) - ca) @ R.T + cb), th

    def _relocate(self, sp, rest, why, wide=False):
        """Re-anchor the plan frame where the base is, look, and line the fold model up with the
        shirt. The rest of the route [(goal xy, heading)] and the stance are tied to the
        shirt, so they move with the model (sp["pose_now"]). Returns the rest in the new frame."""
        io = self.io
        b = self.dr_pose()
        sp.setdefault("reanchors", []).append([float(v) for v in b])
        sp["reanchor_pose"] = [float(v) for v in b]  # previous plan frame -> new: G.to_frame(p, reanchor_pose)
        io.reanchor()
        self.heading_reset()
        self.dr_reset()
        self.transform_model(lambda xy: G.to_frame(xy, b))
        to = lambda xy: G.to_frame(np.atleast_2d(np.asarray(xy, float)), b)[0]
        rest = [(to(g), h - b[2]) for g, h in rest]
        sp["pose_now"] = [*to(sp["pose_now"][:2]), float(sp["pose_now"][2] - b[2])]
        ref = np.array(list(self.landmarks.values()), float)
        self.last_obs = obs = self.observe(purpose=f"reposition_{why}" if why != "reached" else "reposition")
        self.obs_folds = len(self.folds_done)
        if obs is None or not obs.any():
            self.log.warn(f"reposition ({why}): no cloth in view; going on dead reckoning")
            return rest
        if wide:
            # A long drive and turns on carpet slip more than the wheels see: centre the model on the
            # cloth first, then register with a wider turn search.
            sp["centred"] = self.centre_on(obs, f"reposition ({why})")
        sp["registration"] = self.realign(obs, f"reposition ({why})", max_rot_deg=15.0 if wide else 8.0)
        f, dyaw = self._rigid_fit(ref, np.array(list(self.landmarks.values()), float))
        rest = [(f(g)[0], h + dyaw) for g, h in rest]
        sp["pose_now"] = [*f(sp["pose_now"][:2])[0], float(sp["pose_now"][2] + dyaw)]
        return rest

    GAP_MOVE_MAX = 0.15  # m: the most the seen gap may move a stance (more: the look is not trusted for it)

    def _hold_gap(self, sp):
        """Move sp["pose_now"] along its arm side (-y of the stance) so the gap between the base's
        side and the nearest cloth seen in the last look is stance_gap. Only cloth level with the base
        (within its turn radius along it) counts: that is what its side would touch."""
        want = getattr(self, "stance_gap", None)
        obs = self.last_obs
        if want is None or obs is None or not obs.any():
            return
        px, py, pyaw = (float(v) for v in sp["pose_now"])
        half, reach = self.base_geom()
        q = G.to_frame(G.mask_points(obs, *self.grid), (px, py, pyaw))
        beside = q[(np.abs(q[:, 0]) <= reach) & (q[:, 1] < 0)]
        if len(beside) < 10:
            return
        gap = float(np.percentile(-beside[:, 1], 1)) - half  # robust to a few specks
        move = float(np.clip(gap - want, -self.GAP_MOVE_MAX, self.GAP_MOVE_MAX))  # + : toward the cloth
        self.ev("stance_gap", gap_cm=round(100 * gap, 1), want_cm=round(100 * want, 1), move_cm=round(100 * move, 1))
        if abs(move) < 0.01:
            return
        self.log.info(f"reposition: {100 * gap:.0f} cm between the base and the cloth seen beside it; "
                      f"moving the stance {abs(100 * move):.0f} cm {'in' if move > 0 else 'out'} to leave {100 * want:.0f} cm")
        arm = np.array([math.sin(pyaw), -math.cos(pyaw)])  # the stance's -y, plan frame
        sp["pose_now"] = [px + move * arm[0], py + move * arm[1], pyaw]

    def _stance_fix(self, sp):
        """After _relocate the base is at the plan frame's origin, heading 0, and sp["pose_now"] is the
        stance measured on the shirt (moved to keep stance_gap, _hold_gap). Drive and turn onto it if it is
        off by more than STANCE_TOL along, STANCE_TOL_SIDE toward the cloth or
        STANCE_TOL_YAW. False when there is nothing (more) to do, or the correction is not safe."""
        self._hold_gap(sp)
        px, py, pyaw = (float(v) for v in sp["pose_now"])
        off = math.hypot(px, py)
        dyaw = (pyaw + math.pi) % (2 * math.pi) - math.pi
        self.ev("stance_error", off_cm=round(100 * off, 1), along_cm=round(100 * px, 1), side_cm=round(100 * py, 1),
                yaw_deg=round(math.degrees(dyaw), 1))
        if abs(px) < self.STANCE_TOL and abs(py) < self.STANCE_TOL_SIDE and abs(dyaw) < self.STANCE_TOL_YAW:
            self.log.info(f"reposition: at the stance ({100 * off:.1f} cm, {math.degrees(dyaw):+.1f} deg off, on the shirt)")
            return False
        if off > self.STANCE_FIX_MAX:
            self.log.warn(f"reposition: the look puts the stance {100 * off:.0f} cm away; not driving on one look")
            return False
        if abs(px) >= self.STANCE_TOL or abs(py) >= self.STANCE_TOL_SIDE:
            problems = G.route_problems(self._cloud(), (0.0, 0.0), [], (px, py), self.base_half_width,
                                        self.base_geom()[1] + self.cloth_margin(), self.cloth_margin())
            if problems:
                self.log.warn(f"reposition: stance {100 * off:.0f} cm off but cloth in the way ({'; '.join(problems)}); staying")
                return False
            self.log.info(f"reposition: stance {100 * px:+.0f} cm along, {100 * py:+.0f} cm to the side, "
                          f"{math.degrees(dyaw):+.0f} deg off (on the shirt): driving onto it")
            if abs(py) >= self.STANCE_TOL_SIDE:
                aim = math.atan2(py, px)
                d = off
                if abs(aim) > math.pi / 2:  # behind: back up to it instead of turning round
                    aim, d = (aim + math.pi + math.pi) % (2 * math.pi) - math.pi, -off
                self.turn_to(aim)
                self.dr_drive(d)
            else:
                self.dr_drive(px)
        self.turn_to(pyaw)
        return True

    def centre_on(self, obs, why):
        """Move the fold model so its cloth's centre sits on the centre of the cloth in obs, if that
        overlays them better: a first guess for realign after a long drive (run 20261202-132333:
        11 cm and 8 deg off after the move to the hem, past realign's search). Returns the shift."""
        seen = G.mask_points(obs, *self.grid)
        cloud = self._cloud()
        if len(seen) < 50 or not len(cloud):
            return None
        d = seen.mean(0) - cloud.mean(0)
        res = self.grid[2]
        before = G.iou(G.raster(cloud, *self.grid), obs)
        after = G.iou(G.raster(cloud + d, *self.grid), obs)
        self.ev("centre_on", why=why, shift=d, iou_before=before, iou_after=after, applied=bool(after > before))
        self.log.info(f"{why}: model centre onto the seen cloth: {100 * np.linalg.norm(d):.1f} cm, "
                      f"IoU {before:.2f} -> {after:.2f}" + ("" if after > before else " (not applied)"))
        if after > before:
            self.transform_model(lambda xy: xy + d)
            return d
        return None

    def realign(self, obs, why, max_rot_deg=8.0):
        """Line the fold model (cloth, fold lines, grasp points) up with the cloth in obs: the rigid
        shift/turn that best overlays them (G.register). Corrects base slip and a shirt tugged by
        the last fold. Applied only when it clearly helps and is not at the search limit. Returns
        the registration (JSON-ready) for plan.json."""
        reg = G.register(self._cloud(), obs, *self.grid, max_rot_deg=max_rot_deg)
        shift = math.hypot(reg["dx"], reg["dy"])
        at_limit = shift > 0.095 or abs(math.degrees(reg["dyaw"])) > max_rot_deg - 0.5
        apply = not at_limit and reg["iou_after"] > reg["iou_before"] + 0.02 and reg["iou_after"] > 0.4
        self.ev("realign", why=why, **{k: v for k, v in reg.items() if k != "c0"}, shift=shift, applied=apply)
        self.log.info(f"{why}: model vs camera IoU {reg['iou_before']:.2f} -> {reg['iou_after']:.2f} after "
                      f"{100 * shift:.1f} cm, {math.degrees(reg['dyaw']):+.1f} deg" + ("" if apply else " (not applied)"))
        if at_limit:
            self.log.warn(f"{why}: registration hit its search limit; not applying it")
        elif apply:
            self.transform_model(lambda xy: G.apply_rigid(xy, reg["c0"], reg["dx"], reg["dy"], reg["dyaw"]))
        elif reg["iou_before"] < 0.4:
            self.log.warn(f"{why}: the folded shirt does not match the camera view well; the next "
                          "grasps snap onto the observed cloth")
        self.realigned_folds = len(self.folds_done)
        return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in reg.items()}

    def transform_model(self, f):
        """Apply a plan-frame point map f to the fold model (unfolded cloud, fold lines, grasps)."""
        one = lambda p: f(np.asarray(p, float)[None])[0]
        self.flat_pts = f(self.flat_pts)
        self.folds = [(one(a), one(b), one(c)) for a, b, c in self.folds]
        for st in self.steps:
            st["grasp"] = one(st["grasp"])
            if st.get("anchor") is not None:
                st["anchor"] = one(st["anchor"])
        self.landmarks = {k: one(v) for k, v in self.landmarks.items()}
        self.bev0 = G.raster(self.flat_pts, *self.grid)
        self._save()

    PITCH_TURN_Z = StretchIO.TURN_DOWN_Z  # m above the surface: lowest grasp-centre height for turning the wrist mid-carry

    PLACE_SHORT_MAX = 0.05  # m: a place point past reach may land this much short of the target, no more
    REACH_STEP = 0.005

    def place_goal(self, grasp_xy, target_xy, goal, pitch, z):
        """The place point the arm can actually reach at `pitch`: the overshoot goal if it is in
        reach, else the farthest point back along goal -> target -> grasp that is, up to
        PLACE_SHORT_MAX short of the target. None if even that is out of reach.
        Run 141120: the reach check passed the target, the 2 cm overshoot past it needed
        extension 0.532 (> 0.52 + 0.01), the glide raised mid-carry and the sleeve dropped."""
        grasp_xy, target_xy, goal = (np.asarray(v, float) for v in (grasp_xy, target_xy, goal))
        ok = lambda xy: self.io.reachable(np.r_[xy, z], margin=0.01, pitch=pitch)
        if ok(goal):
            return goal
        over = float(np.linalg.norm(goal - target_xy))
        back = (target_xy - goal) / over if over > 1e-9 else np.zeros(2)
        travel = target_xy - grasp_xy
        d = travel / max(float(np.linalg.norm(travel)), 1e-9)
        for i in range(1, int(round((over + self.PLACE_SHORT_MAX) / self.REACH_STEP)) + 1):
            s = i * self.REACH_STEP
            xy = goal + s * back if s <= over else target_xy - (s - over) * d
            if ok(xy):
                return xy
        return None

    def pick_place(self, grasp_xy, target_xy, label, kind="step", low=False, measured=False, roll=0.0):
        """low=True grasps at single-layer height whatever the fold model predicts (used on the
        retry after an empty grasp: a pinch closed above the cloth is the usual cause).
        measured=True: the grasp was set from the gripper camera's view of the edge (edge_correct),
        so grasp_offset_x (a head-camera correction) is not added. roll: wrist roll for the whole
        pick-place (the fingers turned about their axis; 0 = as calibrated)."""
        cell = self.grid[2] ** 2
        cloud = self._cloud()
        grasp_xy, target_xy = np.asarray(grasp_xy, float), np.asarray(target_xy, float)
        travel = target_xy - grasp_xy
        dist = float(np.linalg.norm(travel))
        if dist < 0.02:
            self.log.info(f"{label}: already in place, skip")
            return True
        if getattr(self, "grasp_offset_x", 0.0) and not measured:
            # Where the arm lands vs where the head camera put the cloth, along the base's heading
            # (grasp_offset_x). Grasp and place move together, so the fold line stays put.
            dx = np.array([self.grasp_offset_x, 0.0])
            grasp_xy, target_xy = grasp_xy + dx, target_xy + dx
            self.ev("grasp_offset", step=label, dx=self.grasp_offset_x)
        goal = target_xy + self.overshoot * travel / dist
        pitches = self.step_pitches(grasp_xy, target_xy)
        if pitches is None:
            raise Unreachable(f"{label}: grasp {np.round(grasp_xy, 3)} or place {np.round(target_xy, 3)} "
                              "out of reach at every wrist pitch")
        pitch, place_pitch = pitches
        n_grasp = 1 if low else max(1, G.layers_at(cloud, grasp_xy, cell))
        n_goal = G.layers_at(cloud, goal, cell, r=0.03)
        z_grasp = self.grasp_z(n_grasp, pitch)
        stack_top = self.table_z + (0.004 + (n_goal - 1) * self.layer_t if n_goal >= 1 else 0.0)
        place_z = max(self.table_z + self.place_height, stack_top + 0.012)
        # Decide where the place ends before the gripper closes: never find out mid-carry.
        reach_goal = self.place_goal(grasp_xy, target_xy, goal, place_pitch, place_z + 0.01)
        if reach_goal is None:
            raise Unreachable(f"{label}: place {np.round(target_xy, 3)} more than "
                              f"{100*self.PLACE_SHORT_MAX:.0f} cm past reach at wrist pitch {place_pitch:.2f}")
        if np.linalg.norm(reach_goal - goal) > 1e-6:
            short = float((goal - reach_goal) @ (travel / dist)) - self.overshoot
            self.log.warn(f"{label}: place point past reach; placing at the reach limit "
                          + (f"{100*short:.1f} cm short of the target" if short > 0 else "with less overshoot"))
            self.ev("place_clipped", step=label, goal=goal, clipped=reach_goal, short_cm=round(100 * short, 1))
            goal = reach_goal
        # Approach / leave height: just above the cloth on the floor (Sean: the arm went far higher
        # than it needs to), 10 cm on a table.
        low = self.table_z < self.low_z
        hover = max(self.table_z + (self.hover_floor if low else 0.10), z_grasp + 0.03, place_z + 0.03)
        lift_h = self.table_z + max(0.06, self.lift_frac * dist)
        self.log.info(f"{label}: grasp {np.round(grasp_xy, 3)} ({n_grasp} layers) -> {np.round(target_xy, 3)} "
                      f"({dist*100:.0f} cm, stack {n_goal}), place z {place_z - self.table_z:.3f}")
        io = self.io
        self.ev("pick_place", step=label, step_kind=kind, grasp=grasp_xy, target=target_xy, goal=goal, n_grasp=n_grasp,
                n_goal=n_goal, z_grasp=z_grasp, place_z=place_z, traj=self.traj, low=low, pitch=pitch,
                place_pitch=place_pitch)
        if (pitch, place_pitch) != (PITCH_DOWN, PITCH_DOWN):
            self.log.info(f"{label}: wrist pitch {pitch:.2f}" + (f", turning to {place_pitch:.2f} during the carry"
                                                                 if place_pitch != pitch else ""))

        def carry(p, last=False, **kw):
            # Turn to the place pitch at the first waypoint it reaches (at the latest before the
            # place point), high enough that the turn (grasp centre ~12 cm down when going back to
            # pointing down) clears the surface.
            if io.pitch != place_pitch and (last or self._reaches(p[:2], place_pitch)):
                io.lower_to(max(float(io.grasp_point()[2]), self.table_z + self.PITCH_TURN_Z))
                io.turn_wrist(place_pitch)
            io.move_to(p, **kw)

        if self.traj == "path" and pitch == place_pitch and self.grasp_check == "none":
            return self._pick_place_path(label, kind, grasp_xy, target_xy, goal, pitch, z_grasp, place_z, hover, roll=roll)
        io.set_pitch(pitch)
        if hasattr(io, "set_roll"):
            io.set_roll(roll)  # every step sets it: a turned grip never carries into the next
        io.hold_heading()
        io.move_to(np.r_[grasp_xy, hover], tol=0.003)
        self.vision_reference(label, z_grasp)
        descent = io.lower_to(z_grasp, allow_contact=True)
        gc, b = io.grasp_point(), io.base_xy_yaw()
        self.ev("at_grasp", step=label, planned=np.r_[grasp_xy, z_grasp], measured=gc, base=b, descent=descent)
        self.log.info(f"{label}: at grasp, error {100*np.linalg.norm(gc[:2]-grasp_xy):.1f} cm xy / {100*(gc[2]-z_grasp):+.1f} cm z; "
                      f"base ({b[0]:.3f},{b[1]:.3f},{b[2]:.3f})")
        io.gripper(True)
        self.record_gripper_frame(label, "closed")
        self.executed.append({"label": label, "kind": kind, "grasp": grasp_xy.tolist(), "target": target_xy.tolist(),
                              "t": round(time.time() - self.t0, 1)})
        try:
            if self.grasp_check != "none":
                # Straight lift, then the check: did what the pinch closed on come up with the gripper?
                io.lower_to(z_grasp + self.grasp_check_lift)
                held = self.holding(label)
                if held is False and self.grasp_check == "record":
                    self.log.warn(f"{label}: grasp check says {self.last_grasp_reason or 'empty'}; "
                                  "grasp_check:=record, folding anyway")
                    self.ev("grasp_check_ignored", step=label, reason=self.last_grasp_reason or "empty")
                elif held is False:
                    reason = self.last_grasp_reason or "empty"
                    self.grasp_failures.append({"step": label, "post_lift": True, "reason": reason})
                    self.ev("grasp_failure", step=label, reason=f"{reason}_after_lift" if reason == "empty" else reason)
                    self.log.error(f"GRASP FAILURE {label}: {reason} after lifting "
                                   f"{100*self.grasp_check_lift:.0f} cm -> re-perceive and retry")
                    raise GraspMiss(f"{reason} after lift")
            if self.traj == "gfold":
                # Gravity-based fold path (van den Berg et al. 2010): the height above the
                # straight start->place line rises with distance travelled, peaks at
                # dv = half the travel over the fold line, and returns to place height at the
                # mirror point, so the flap hangs from the gripper with its crease on the line.
                z0, dv, n = z_grasp + 0.012, 0.5 * float(np.linalg.norm(goal - grasp_xy)), self.carry_waypoints
                for i in range(1, n + 1):
                    s_ = i / n
                    z_ = z0 + s_ * (place_z - z0) + self.height_ratio * dv * (1 - abs(1 - 2 * s_))
                    # "auto" lifts before moving on the way up and moves before lowering on the
                    # way down, so the flap stays above the ideal path. "together" sends arm+lift
                    # and then drives the base, which on side folds (carried in x by the base)
                    # lowers the flap first and drags it.
                    carry(np.r_[grasp_xy + s_ * (goal - grasp_xy), max(z_, place_z)], last=i == n, order="auto",
                          max_corrections=3 if i == n else 0)
            elif self.traj == "smooth" and io.pitch == place_pitch:
                # G-fold profile in two glides (arm, lift and base together, no stop-start): rise to
                # the peak over the fold line, then descend on a diagonal to just above the goal, so
                # the flap is laid down progressively as the gripper moves on. Carrying level and
                # then lowering straight down dropped the hanging flap onto itself (run 131535: each
                # sleeve ended as a lump). Peak = lay_height_ratio x half the travel (1.0 would
                # be the whole flap hanging from the gripper over the fold line).
                # Low on the floor (lay_height_ratio 0.3): a sleeve rises ~5 cm, not ~16.
                ratio = self.lay_height_ratio if self.collar_first else self.height_ratio
                if self.collar_first:
                    io.lower_to(max(float(io.grasp_point()[2]), z_grasp + self.pickup_lift))
                peak = max(float(io.grasp_point()[2]), place_z + 0.02,
                           place_z + ratio * 0.5 * float(np.linalg.norm(goal - grasp_xy)))
                io.glide_to(np.r_[grasp_xy + 0.5 * (goal - grasp_xy), peak])
                io.glide_to(np.r_[goal, place_z + 0.01])
                io.move_to(np.r_[goal, place_z + 0.01], order="auto", tol=0.015, max_corrections=1)
            else:
                if self.traj == "smooth":
                    self.log.info(f"{label}: wrist pitch changes during the carry, using the flat path")
                carry(np.r_[grasp_xy + 0.15 * (goal - grasp_xy), lift_h], order="together", max_corrections=1)
                carry(np.r_[grasp_xy + 0.5 * (goal - grasp_xy), lift_h], order="together", max_corrections=1)
                # "auto" (not "together"): reach the place point at carry height, then lower. "together"
                # dropped the lift to place height at the half-way point and only then drove the base,
                # dragging the flap flat across the cloth on side folds (towel fold 1, shirt sleeves).
                carry(np.r_[goal, place_z + 0.03], last=True, order="auto", max_corrections=3)
            io.lower_to(place_z, allow_contact=True)
        except GraspMiss:
            raise
        except Exception:
            # A carry that fails holding the cloth: put it down where the gripper is before letting
            # go, not drop it from carry height (run 141120 opened 7.5 cm up, 16 cm short).
            try:
                io.lower_to(place_z, allow_contact=True)
            except Exception as e:  # noqa: BLE001
                self.log.warn(f"{label}: could not lower before releasing: {e}")
            raise
        finally:
            io.gripper(False)  # always let go, even on a motion error
            try:  # never let logging hide the motion error that got us here
                gp = io.grasp_point()
                self.ev("release", step=label, at=gp, goal_err_cm=round(100 * float(np.linalg.norm(gp[:2] - goal)), 2))
            except Exception as e:  # noqa: BLE001
                self.ev("release", step=label, error=str(e))
        io.lower_to(hover)
        return True

    APPROACH_SPEED = 0.12  # m/s: grasp-centre speed of path moves with nothing held
    HOVER_TOL = 0.004  # m: a path that ends further than this from the hover point is corrected on TF

    @staticmethod
    def _path_cut_short(e):
        """A path goal that ran and ended early without a contact (timed out -4, or aborted by the
        driver: status 6) leaves the joints part way. Finishing closed-loop from there is safe; a
        contact or an unreachable point is not."""
        return isinstance(e, MotionError) and not isinstance(e, (Contact, Unreachable)) and "path goal ended" in str(e)

    def _pick_place_path(self, label, kind, grasp_xy, target_xy, goal, pitch, z_grasp, place_z, hover, roll=0.0):
        """traj:=path. The same pick-place as traj:=smooth (approach at hover, guarded descent, the
        G-fold rise over the fold line and the diagonal down onto the goal), sent as three
        multi-point goals (StretchIO.follow) instead of ~20 single-joint goals each followed by
        a settle wait: approach, descent, then carry + place. Run 20261207-161739 spent 95 s of
        400 in the gaps between goals and 55 s waiting for joints to read still.

        Closed-loop correction only where it pays: at hover, if the approach landed more than
        HOVER_TOL off (the grasp is the precise end). Holding the wrist pitch for the whole step
        (step_pitches), and no post-lift grasp check (grasp_check:=none): either one needs the
        stop-and-look pick_place."""
        io = self.io
        io.set_pitch(pitch)
        if hasattr(io, "set_roll"):
            io.set_roll(roll)  # every step sets it: a turned grip never carries into the next
        io.hold_heading()
        hp = np.r_[grasp_xy, hover]
        gp = io.grasp_point()
        # Up first, then across; across, then down: the gripper never drops toward the cloth off target.
        via = np.r_[gp[:2], hover] if hover > gp[2] else np.r_[grasp_xy, gp[2]]
        try:
            io.follow([(via, self.APPROACH_SPEED), (hp, self.APPROACH_SPEED)])
        except MotionError as e:
            if not self._path_cut_short(e):
                raise
            self.log.warn(f"{label}: approach cut short ({e}); correcting from where it stopped")
            self.ev("path_cut_short", step=label, phase="approach", error=str(e))
        err = float(np.linalg.norm(hp - io.grasp_point()))
        if err > self.HOVER_TOL:
            self.ev("path_correct", step=label, phase="hover", err_cm=round(100 * err, 2))
            io.move_to(hp, tol=0.003, max_corrections=2)
        self.vision_reference(label, z_grasp)
        descent = "reached"
        try:
            io.follow([(np.r_[grasp_xy, z_grasp + io.SLOW_ZONE], self.APPROACH_SPEED),
                       (np.r_[grasp_xy, z_grasp], io.SLOW_SPEED)])
        except Contact as c:
            if c.joint != "joint_lift":
                raise
            descent = "contact"  # the fingertips are on the surface: as low as the pinch goes
            self.ev("touchdown_contact", target_z=z_grasp, z=float(io.grasp_point()[2]), lift=io.joint("joint_lift"))
        except MotionError as e:
            if not self._path_cut_short(e):
                raise
            self.log.warn(f"{label}: descent cut short ({e}); finishing it closed-loop")
            self.ev("path_cut_short", step=label, phase="descent", error=str(e))
            descent = io.lower_to(z_grasp, allow_contact=True)
        gc, b = io.grasp_point(), io.base_xy_yaw()
        self.ev("at_grasp", step=label, planned=np.r_[grasp_xy, z_grasp], measured=gc, base=b, descent=descent)
        self.log.info(f"{label}: at grasp, error {100*np.linalg.norm(gc[:2]-grasp_xy):.1f} cm xy / {100*(gc[2]-z_grasp):+.1f} cm z; "
                      f"base ({b[0]:.3f},{b[1]:.3f},{b[2]:.3f})")
        io.gripper(True, settle=False)
        self.record_gripper_frame(label, "closed")
        self.executed.append({"label": label, "kind": kind, "grasp": grasp_xy.tolist(), "target": target_xy.tolist(),
                              "t": round(time.time() - self.t0, 1)})
        try:
            ratio = self.lay_height_ratio if self.collar_first else self.height_ratio
            peak = max(float(gc[2]), place_z + 0.02, place_z + ratio * 0.5 * float(np.linalg.norm(goal - grasp_xy)))
            pts = []
            if self.collar_first:
                pts.append((np.r_[grasp_xy, max(float(gc[2]), z_grasp + self.pickup_lift)], io.CARRY_SPEED))
            pts += [(np.r_[grasp_xy + 0.5 * (goal - grasp_xy), peak], io.CARRY_SPEED),
                    (np.r_[goal, place_z + io.SLOW_ZONE], io.CARRY_SPEED),
                    (np.r_[goal, place_z], io.SLOW_SPEED)]
            try:
                io.follow(pts)
            except Contact as c:
                # The lift stopping on the stack in the last few cm is the place.
                if c.joint != "joint_lift" or float(io.grasp_point()[2]) > place_z + io.SLOW_ZONE + 0.01:
                    raise
                self.ev("touchdown_contact", target_z=place_z, z=float(io.grasp_point()[2]), lift=io.joint("joint_lift"))
            except MotionError as e:
                if not self._path_cut_short(e):
                    raise
                self.log.warn(f"{label}: carry cut short ({e}); finishing it closed-loop")
                self.ev("path_cut_short", step=label, phase="carry", error=str(e))
                io.move_to(np.r_[goal, place_z + 0.01], order="auto", tol=0.015, max_corrections=1)
                io.lower_to(place_z, allow_contact=True)
        except Exception:
            try:  # put the cloth down where the gripper is before letting go
                io.lower_to(place_z, allow_contact=True)
            except Exception as e:  # noqa: BLE001
                self.log.warn(f"{label}: could not lower before releasing: {e}")
            raise
        finally:
            io.gripper(False, settle=False)
            try:
                gp = io.grasp_point()
                self.ev("release", step=label, at=gp, goal_err_cm=round(100 * float(np.linalg.norm(gp[:2] - goal)), 2))
            except Exception as e:  # noqa: BLE001
                self.ev("release", step=label, error=str(e))
        gp = io.grasp_point()
        try:
            io.follow([(np.r_[gp[:2], hover], self.APPROACH_SPEED)])
        except MotionError as e:
            if not self._path_cut_short(e):
                raise
            self.ev("path_cut_short", step=label, phase="up", error=str(e))
            io.lower_to(hover)  # lift only: the fold is placed, just get clear of it
        return True

    def _signed_dist(self, mask):
        """xy (N,2) -> signed distance (m) from the edge of a plan-grid cloth mask, positive inside."""
        import cv2
        gx, gy, res = self.grid
        m = mask.astype(np.uint8)
        sd = (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)) * res

        def f(xy):
            xy = np.asarray(xy, float)
            c = np.round((xy[:, 0] - gx[0]) / res).astype(int)
            r = np.round((xy[:, 1] - gy[0]) / res).astype(int)
            ok = (r >= 0) & (r < m.shape[0]) & (c >= 0) & (c < m.shape[1])
            out = np.full(len(xy), -1.0)
            out[ok] = sd[r[ok], c[ok]]
            return out
        return f

    EDGE_FAILS_OFF = 2  # gripper colour frames missing this many grasps in a row: edge check off for the run

    def edge_correct(self, st, grasp, fold):
        """Edge check (edge_check:=correct / log): at hover over the grasp, the gripper camera finds
        the cloth's real edge (edge_check.py) and logs how far in from it the grasp is
        (edge_cm: the head camera's error). With correct, returns the point edge_inset in from that
        edge nearest the step's anchor (no more than edge_max_move away, still on the flap);
        otherwise, or when the camera cannot tell cloth from floor, None (keep the grasp)."""
        if getattr(self, "edge_check", "none") == "none" or self.last_obs is None or not self.last_obs.any():
            return None
        io, label = self.io, st["label"]
        tgt = G.target_for(grasp, fold)
        pitches = self.step_pitches(grasp, tgt)
        if pitches is None:
            return None
        hover = self.table_z + (self.hover_floor if self.table_z < self.low_z else 0.10)
        io.set_pitch(pitches[0])
        io.hold_heading()
        io.move_to(np.r_[grasp, hover], tol=0.003)
        try:
            rgb, K, R, t = io.capture_gripper_rgb()
        except Exception as e:  # noqa: BLE001  (no colour stream: fold on with the head camera's grasp)
            self.edge_fails = getattr(self, "edge_fails", 0) + 1
            self.log.warn(f"{label}: edge check: {e}")
            self.ev("edge_check", step=label, error=str(e))
            if self.edge_fails >= self.EDGE_FAILS_OFF:
                self.log.warn("edge check off for this run: no gripper camera colour frames")
                self.edge_check = "none"
            return None
        self.edge_fails = 0
        try:
            depth = io.capture_gripper_depth(timeout=1.0)
        except Exception:  # noqa: BLE001  (fingers then are not masked; the check still runs)
            depth = None
        anchor = st.get("anchor")
        res = EC.check(rgb, K, R, t, self.table_z, self._signed_dist(self.last_obs), grasp, anchor=anchor,
                       inset=self.edge_inset, max_move=self.edge_max_move, depth=depth,
                       flap_ok=lambda xy: self.flap_depth(xy, fold) >= self.FLAP_MIN)
        n = self.n_edge = getattr(self, "n_edge", 0) + 1
        info = {k: res[k] for k in ("ok", "reason", "edge_cm", "edge_after_cm", "moved_cm", "accuracy",
                                    "n_cloth", "n_floor", "applied")}
        self.ev("edge_check", step=label, mode=self.edge_check, given=grasp, corrected=res["grasp"],
                anchor=anchor, at=io.grasp_point(), name=f"edge{n:03d}", **info)
        if res["edge_cm"] is not None:
            self.log.info(f"{label}: gripper camera: grasp {res['edge_cm']:+.1f} cm in from the real edge"
                          + (f" -> moved {res['moved_cm']:.1f} cm, now {res['edge_after_cm']:+.1f} cm in"
                             if res["ok"] and self.edge_check == "correct" else "")
                          + ("" if res["ok"] else f" (kept: {res['reason']})"))
        else:
            self.log.warn(f"{label}: edge check: {res['reason']}; grasp kept")
        if self.out:
            try:
                import cv2
                cap = self.out / "captures"
                cap.mkdir(exist_ok=True)
                cv2.imwrite(str(cap / f"edge{n:03d}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                (cap / f"edge{n:03d}.json").write_text(json.dumps(RL._jsonable(
                    {"K": K, "R": R, "t": t, "grasp": grasp, "anchor": anchor, "step": label, "surface_z": self.table_z})))
                cv2.imwrite(str(self.out / f"edge_{n:02d}_{label.split()[0].replace('/', 'of')}.png"),
                            EC.debug_image(rgb, K, R, t, self.table_z, res, anchor))
            except Exception:  # noqa: BLE001  (recording only)
                pass
        if res["ok"] and self.edge_check == "correct" and res["applied"]:
            return np.asarray(res["grasp"], float)
        return None

    def _cloth_dist(self, mask, xy):
        pts = G.mask_points(mask, *self.grid)
        return float(np.min(np.linalg.norm(pts - np.asarray(xy), axis=1))) if len(pts) else float("inf")

    # m: a grasp must be at least this far onto the flap it folds. The bad snap in run
    # 20261202-122652 was < 1 cm from the sleeve's fold line; a good cuff grasp on this small shirt's
    # second sleeve (run 20261202-131505, model fit 0.94) was only 1.3-1.4 cm onto it.
    FLAP_MIN = 0.01
    EDGE_INSET = 0.02  # m: a grasp on the cloth's edge moves this far inside (1 cm missed the cuff, run 20261202-122652)

    @staticmethod
    def flap_depth(xy, fold):
        """How far (m) xy lies from the fold line on the side that folds over (negative: the other side)."""
        a, b, side_pt = (np.asarray(p, float) for p in fold)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        return float(((np.asarray(xy, float) - a) @ n) * np.sign((side_pt - a) @ n))

    def _snap(self, mask, xy, inset=0.015):
        """Nearest observed cloth point at least `inset` in from the silhouette edge."""
        import cv2
        r = int(round(inset / self.grid[2]))
        er = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
        pts = G.mask_points(er if er.any() else mask, *self.grid)
        return pts[np.argmin(np.linalg.norm(pts - np.asarray(xy), axis=1))]

    def refind_step(self, k):
        """Move step k's anchor, grasp and fold line onto the cloth in the latest look (RF.refind):
        the folded shape drifts from the model's prediction fold by fold, and realign only shifts and
        turns the whole model. Once per look, only after a fold, and only for a fold line no earlier
        step has used (a shared line is fixed by then). True if the step was moved."""
        obs = self.last_obs
        if not getattr(self, "refind_on", False) or not self.folds_done or obs is None or not obs.any():
            return False
        if self.obs_folds != len(self.folds_done) or self._refound.get(k) == self.n_obs:
            return False
        self._refound[k] = self.n_obs
        st, i = self.steps[k], self.steps[k]["fold"]
        if st.get("anchor") is None or any(self.steps[j]["fold"] == i for j in range(k)):
            return False
        pred = G.raster(self._cloud(), *self.grid)
        r, info = RF.refind(st["anchor"], st["grasp"], self.folds[i], pred, obs, self.grid)
        brief = {k_: info[k_] for k_ in ("corners", "matched", "points")}
        if r is None:
            self.log.warn(f"{st['label']}: not re-found on the cloth ({info['why']}); using the model's step")
            self.ev("refind", step=st["label"], obs=self.n_obs, applied=False, why=info["why"], **brief)
            return False
        old = (np.asarray(st["anchor"], float), np.asarray(st["grasp"], float), self.folds[i])
        self._draw_refind(k, pred, obs, old, r)
        st["anchor"], st["grasp"], self.folds[i] = r["anchor"], r["grasp"], r["fold"]
        self.ev("refind", step=st["label"], obs=self.n_obs, applied=True, how=r["how"],
                anchor_cm=round(100 * r["anchor_moved"], 1), target_cm=round(100 * r["target_moved"], 1),
                turn_deg=round(r["turn_deg"], 1), anchor=r["anchor"], grasp=r["grasp"],
                fold=[np.asarray(v).tolist() for v in r["fold"]], **brief)
        self.log.info(f"{st['label']}: re-found on the cloth ({r['how']}): anchor moved {100 * r['anchor_moved']:.1f} cm, "
                      f"target {100 * r['target_moved']:.1f} cm, fold line turned {r['turn_deg']:+.1f} deg")
        self._save()
        return True

    def _draw_refind(self, k, pred, obs, old, new):
        """refind_<step>_obs<n>.png: observed cloth (grey), predicted outline (red), the model's
        anchor and fold line (red) and the re-found ones (green). Plan grid, +y up."""
        if not self.out:
            return
        import cv2
        gx, gy, res = self.grid
        img = np.where(obs[..., None], 170, 30).astype(np.uint8).repeat(3, axis=2)
        cs, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (0, 0, 255), 1)
        px = lambda p: (int(round((p[0] - gx[0]) / res)), int(round((p[1] - gy[0]) / res)))
        for (anchor, grasp, fold), col in ((old, (0, 0, 255)), ((new["anchor"], new["grasp"], new["fold"]), (0, 200, 0))):
            cv2.line(img, px(fold[0]), px(fold[1]), col, 1)
            cv2.circle(img, px(anchor), 4, col, -1)
            cv2.circle(img, px(grasp), 2, (255, 255, 0), -1)
        cv2.circle(img, px(new["target"]), 4, (0, 200, 0), 1)
        cv2.imwrite(str(self.out / f"refind_{k + 1}_obs{self.n_obs}.png"), np.flipud(img))

    def do_step(self, k):
        """One pick-place. Grasp check: if the planned grasp point is > grasp_miss_m from the cloth
        in the latest observation, log GRASP FAILURE and fail; the Retry decorator re-runs this
        (up to twice), re-perceiving and snapping the grasp onto the observed cloth. After an
        empty grasp (post-lift check) the retry also moves 2 cm into the cloth and grasps at
        single-layer height."""
        if k in self.skipped_steps:
            return True
        st, fold = self.steps[k], self.folds[self.steps[k]["fold"]]
        self.view.step, self.view.grasp = st["label"], np.asarray(st["grasp"], float)
        self.view.place, self.view.fold_line = G.target_for(st["grasp"], fold), (fold[0], fold[1])
        attempt = self.attempts[k] = self.attempts.get(k, 0) + 1
        far_look = None
        if attempt == 1 and self.folds_done:
            gx = float(np.asarray(st["grasp"], float)[0])
            if abs(gx - getattr(self, "last_look_bx", 0.0)) > self.LOOK_FROM_GRASP_M:
                far_look = self.look_from(gx)
        if attempt == 1 and self.folds_done and (self.realigned_folds != len(self.folds_done) or far_look):
            # Look again before grasping after a fold: the base slips on the drive between grasps
            # and a fold can tug the shirt, so a grasp planned from the first look can land a few
            # cm off a sleeve corner (run 141120). Reuses Verify's look when it was after this fold
            # and taken from about here. A grasp far along the base (the second sleeve, 0.4 m) is
            # looked at from there: the 0.4 m drive after the look put the grasp beside the sleeve
            # (run 143933, sleeve not folded).
            if far_look is not None:
                self.last_obs = self.observe(purpose="pre_grasp", looks=[far_look])
                self.obs_folds = len(self.folds_done)
            elif self.last_obs is None or self.obs_folds != len(self.folds_done):
                self.last_obs = self.observe(purpose="pre_grasp")
                self.obs_folds = len(self.folds_done)
            self.realign(self.last_obs, f"{st['label']}: pre-grasp")
            fold = self.folds[st["fold"]]
            self.view.grasp = np.asarray(st["grasp"], float)
            self.view.place, self.view.fold_line = G.target_for(st["grasp"], fold), (fold[0], fold[1])
        if attempt > 1:
            self.log.warn(f"{st['label']}: retry {attempt - 1}: re-perceiving")
            self.ev("retry", step=st["label"], attempt=attempt)
            self.last_obs = self.observe(purpose="retry", looks=self.nearest_look() if self.cloth == "towel" else None)
            self.obs_folds = len(self.folds_done)
            # Line the model (this step's grasp included) up with the new look before choosing where
            # to grasp: run 20261202-122652 snapped the cuff grasp 4.2 cm to the nearest cloth, which
            # was the body next to the fold line, so the sleeve "needed no move" and was never folded.
            self.realign(self.last_obs, f"{st['label']}: retry")
            fold = self.folds[st["fold"]]
        if self.refind_step(k):
            fold = self.folds[st["fold"]]
            self.view.grasp = np.asarray(st["grasp"], float)
            self.view.place, self.view.fold_line = G.target_for(st["grasp"], fold), (fold[0], fold[1])
        grasp = np.asarray(st["grasp"], float)
        # Did the previous attempt at this step close on nothing (post-lift check)?
        post_lift_miss = attempt > 1 and any(f.get("step") == st["label"] and f.get("post_lift")
                                             for f in self.grasp_failures)
        if self.last_obs is not None:
            d = self._cloth_dist(self.last_obs, grasp)
            if d <= self.grasp_miss_m and post_lift_miss:
                # Closed on nothing at a point that looked like cloth: move well inside the cloth.
                inner = self._snap(self.last_obs, grasp, inset=0.02)
                self.log.warn(f"{st['label']}: after an empty grasp, moved {100*np.linalg.norm(inner - grasp):.1f} cm into the cloth")
                grasp = inner
            elif d <= self.grasp_miss_m:
                # On (or just off) the cloth: make sure the pinch lands inside the silhouette, not
                # on its edge (sleeve ends and corners are edge points).
                # Step the inset down if moving in takes the grasp off a short flap (a stub sleeve:
                # "inside" is toward its fold line; run 20261202-131505).
                for inset in (self.EDGE_INSET, 0.015, 0.01, 0.005):
                    inner = self._snap(self.last_obs, grasp, inset=inset)
                    if self.flap_depth(inner, fold) >= self.FLAP_MIN:
                        break
                else:
                    inner = grasp
                if np.linalg.norm(inner - grasp) > 0.003:
                    self.log.info(f"{st['label']}: grasp moved {100*np.linalg.norm(inner - grasp):.1f} cm inside the cloth edge")
                    grasp = inner
            if d > self.grasp_miss_m:
                if attempt == 1:
                    self.log.error(f"GRASP FAILURE {st['label']}: planned grasp {np.round(grasp, 3)} is {100*d:.1f} cm "
                                   "from the observed cloth -> re-perceive and retry once")
                    self.grasp_failures.append({"step": st["label"], "dist_cm": round(100 * d, 1)})
                    self.ev("grasp_failure", step=st["label"], reason="off_cloth", dist_cm=round(100 * d, 1), planned=grasp)
                    raise GraspMiss(f"grasp {100*d:.1f} cm from cloth")
                snapped = self._snap(self.last_obs, grasp)
                self.log.warn(f"{st['label']}: grasp snapped {100*np.linalg.norm(snapped - grasp):.1f} cm onto observed cloth")
                if self.grasp_failures and self.grasp_failures[-1]["step"] == st["label"]:
                    self.grasp_failures[-1]["snapped_cm"] = round(100 * float(np.linalg.norm(snapped - grasp)), 1)
                grasp = snapped
        tgt = G.target_for(grasp, fold)
        on_flap = self.flap_depth(grasp, fold)
        if on_flap < self.FLAP_MIN and not st.get("required") and self.flap_depth(st["grasp"], fold) < self.FLAP_MIN \
                and attempt > 1:
            # Even the model's own grasp is (almost) on the fold line: this flap barely sticks out
            # past it (a stub sleeve), so there is nothing to fold. Skip it rather than stop the run.
            self.log.warn(f"{st['label']}: flap only {100 * on_flap:+.1f} cm past its fold line; nothing to fold, skipping")
            self.ev("step_skipped", step=st["label"], reason="flap_too_short", flap_cm=round(100 * on_flap, 1))
            self.skipped_steps.add(k)
            return True
        if on_flap < self.FLAP_MIN:
            # Not on the part this step folds (or within a few cm of its fold line): pinching here
            # moves nothing, and "already in place" would pass a step that never happened.
            self.log.error(f"GRASP FAILURE {st['label']}: grasp {np.round(grasp, 3)} is {100 * on_flap:+.1f} cm "
                           f"onto the flap (needs {100 * self.FLAP_MIN:.1f}) -> re-perceive and retry")
            self.grasp_failures.append({"step": st["label"], "off_flap_cm": round(100 * on_flap, 1)})
            self.ev("grasp_failure", step=st["label"], reason="off_flap", flap_cm=round(100 * on_flap, 1), planned=grasp)
            raise GraspMiss(f"grasp {100 * on_flap:+.1f} cm onto the flap")
        if self.step_pitches(grasp, tgt) is None:
            slid = self.slide_into_reach(k, grasp)
            if slid is not None:
                self.ev("grasp_slid", step=st["label"], planned=grasp, slid=slid,
                        cm=round(100 * float(np.linalg.norm(slid - grasp)), 1))
                self.log.warn(f"{st['label']}: grasp slid {100 * np.linalg.norm(slid - grasp):.0f} cm toward the robot to be in reach")
                grasp, tgt = slid, G.target_for(slid, fold)
        measured = False
        fixed = self.edge_correct(st, grasp, fold)
        if fixed is not None:
            ft = G.target_for(fixed, fold)
            if self.step_pitches(fixed, ft) is not None:
                grasp, tgt, measured = fixed, ft, True
        self.ev("grasp_choice", step=st["label"], attempt=attempt, planned=st["grasp"], chosen=grasp, target=tgt,
                low=post_lift_miss, edge_measured=measured)
        if post_lift_miss:
            self.log.warn(f"{st['label']}: retrying at single-layer height")
        self.pick_place(grasp, tgt, st["label"], low=post_lift_miss, measured=measured, roll=st.get("grip_roll", 0.0))
        f = st["fold"]
        if all(s["fold"] != f for s in self.steps[k + 1:]) and f not in self.folds_done:
            self.folds_done.append(f)
        return True

    def verify(self, k, final=False):
        """Execution monitoring: re-observe after a completed fold, compare with the ideal, optionally fix."""
        if k in self.skipped_steps and not final:
            return True
        st = self.steps[k]
        completes = all(s["fold"] != st["fold"] for s in self.steps[k + 1:])
        if not (final or k in self.inspect_steps or self.observe_every_step):
            return True
        obs = self.last_obs = self.observe(purpose="final" if final else "verify",
                                           looks=self.nearest_look() if self.cloth == "towel" and not final else None)
        self.obs_folds = len(self.folds_done)
        if not completes:
            return True
        done = [self.folds[i] for i in self.folds_done]
        if self.fixer_lib is not None:
            ideal = self.fixer_lib.ideal_masks(self.bev0, done)[-1]
        else:
            ideal = G.raster(self._cloud(), *self.grid)
        score = G.iou(obs, ideal)
        row = {"step": st["label"], "observed_iou_vs_ideal": round(score, 3), "t": round(time.time() - self.t0, 1)}
        self.log.info(f"VERIFY {st['label']}: observed IoU vs ideal {score:.3f}")
        self.ev("verify", step=st["label"], obs=self.n_obs, observed_iou=score, final=final)
        if self.use_fixer and self.fixer_lib is not None:
            try:
                fix = self.fixer_lib.plan_fix(obs, ideal, [self.folds[st["fold"]]])
            except Exception as e:  # noqa: BLE001
                self.log.warn(f"fixer failed: {e}")
                fix = None
            if fix is not None:
                pick, target = np.asarray(fix["pick"])[:2], np.asarray(fix["target"])[:2]
                self.log.info(f"FIX ({fix.get('mode')}): move {np.round(pick, 3)} -> {np.round(target, 3)}")
                self.pick_place(pick, target, f"fix after {st['label']}", kind="fix")
                obs = self.observe()
                row["fix"] = {"mode": fix.get("mode"), "pick": pick.tolist(), "target": target.tolist()}
                row["after_fix_iou"] = round(G.iou(obs, ideal), 3)
        self.log_rows.append(row)
        self._save()
        return score >= self.node.get_parameter("abort_below_iou").value

    def _save(self):
        if not self.out:
            return
        js = lambda a: np.asarray(a).tolist()
        doc = {
            "landmarks": {k: js(v) for k, v in getattr(self, "landmarks", {}).items()},
            "steps": [{"label": s["label"], "grasp": js(s["grasp"]), "fold": s["fold"], "stance": s.get("stance", "front"),
                       **({"required": True} if s.get("required") else {})} for s in self.steps],
            # After Reposition, landmarks/steps/folds are in the side-stance frame; reanchor_pose and
            # registration map the earlier (front) frame onto it.
            "side_stance": None if self.side is None else {k: js(v) if not isinstance(v, dict) else v
                                                           for k, v in self.side.items() if k != "cloud_front"},
            "folds": [[js(a), js(b), js(f)] for a, b, f in self.folds],
            "executed": self.executed,
            "verify": self.log_rows,
            "grasp_failures": self.grasp_failures,
            # The start-up gripper calibration opens the gripper once before any pick-place
            # (the sim driver saves a cloth snapshot on every opening; sim_eval skips that one).
            "gripper_calibration_releases": 1 if self.grip_empty is not None else 0,
            "wall_s": round(time.time() - self.t0, 1),
        }
        (self.out / "plan.json").write_text(json.dumps(doc, indent=1))


# ----------------------------------------------------------------------------- executive


class Job(py_trees.behaviour.Behaviour):
    """Runs a blocking behaviour in a worker thread; RUNNING until it returns.
    True/None -> SUCCESS, False or an exception -> FAILURE (logged)."""

    def __init__(self, name, fn, logger, ev=lambda kind, **d: None):
        super().__init__(name)
        self.fn, self.logger_, self.ev = fn, logger, ev
        self._result = None
        self._thread = None

    def initialise(self):
        self._result = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        self.ev("bt", node=self.name, phase="start")
        err = None
        try:
            ok = self.fn()
            self._result = py_trees.common.Status.FAILURE if ok is False else py_trees.common.Status.SUCCESS
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            self.logger_.error(f"[{self.name}] {err}\n{traceback.format_exc(limit=3)}")
            self._result = py_trees.common.Status.FAILURE
        self.ev("bt", node=self.name, phase="end", result=self._result.name, error=err)

    def update(self):
        return self._result or py_trees.common.Status.RUNNING


def build_tree(task: FoldTask, io: StretchIO, logger):
    S, R = py_trees.composites.Sequence, py_trees.decorators.Retry
    J = lambda name, fn: Job(name, fn, logger, task.ev)

    folds_seq = S("Folds", memory=True, children=[])

    class Expand(py_trees.behaviour.Behaviour):
        """Adds one subtree per planned step (synchronous, in the tick thread)."""

        def update(self):
            if not folds_seq.children:
                if task.skip_unreachable and task.steps:
                    # Partial fold: drop the steps whose grasp or place point the arm cannot reach
                    # from here (check_reach logs which point), and run the rest. Side-stance steps
                    # are only estimated before the move: CheckReach skips them there if need be.
                    keep = [st for k, st in enumerate(task.steps) if task.later_side_step(k) or task.reach_planned(k)]
                    dropped = [k for k, st in enumerate(task.steps) if st not in keep]
                    if any(task.steps[k].get("required") for k in dropped):
                        task.stop_for_required(next(k for k in dropped if task.steps[k].get("required")))
                        return py_trees.common.Status.FAILURE
                    skipped = [st["label"] for st in task.steps if st not in keep]
                    if skipped:
                        logger.warning(f"skip_unreachable: skipping {len(skipped)} of {len(task.steps)} steps: "
                                       + "; ".join(skipped))
                        task.ev("steps_skipped", skipped=skipped, kept=[st["label"] for st in keep])
                    if not keep:
                        logger.error("skip_unreachable: no planned step is within reach")
                        return py_trees.common.Status.FAILURE
                    task.steps = keep
                for k, st in enumerate(task.steps):
                    if st.get("stance") == "side" and (k == 0 or task.steps[k - 1].get("stance") != "side"):
                        folds_seq.add_child(J("Reposition", task.reposition))
                    if st.get("stance") == "side2" and (k == 0 or task.steps[k - 1].get("stance") != "side2"):
                        folds_seq.add_child(J("Reposition2", task.reposition_side))
                    folds_seq.add_child(S(st["label"], memory=True, children=[
                        J("CheckReach", lambda k=k: task.check_reach_or_skip(k)),
                        R("RetryPickPlace", J("PickPlace", lambda k=k: task.do_step(k)), num_failures=3),
                        J("Verify", lambda k=k: task.verify(k)),
                    ]))
                logger.info(f"plan: {len(task.steps)} steps")
            return py_trees.common.Status.SUCCESS

    def final():
        return task.verify(len(task.steps) - 1, final=True) if task.steps else True

    root = S("FoldShirt", memory=True, children=[
        J("PositionMode", io.position_mode),
        J("AnchorHere", io.anchor_here),
        J("CalibrateGripper", task.calibrate_gripper),
        R("RetryMeasureTable", J("MeasureTable", task.measure_table), num_failures=2),
        J("AlignToTable", task.align_to_table),
        J("CalibrateReach", task.calibrate_reach),
        J("TouchDown", task.touch_down),
        R("RetryPerceive", J("Perceive", task.perceive), num_failures=2),
        J("Plan", task.plan),
        Expand("ExpandPlan"),
        folds_seq,
        # One retry: a single dropped driver command should not fail a fold that already succeeded.
        R("RetryFinalInspect", J("FinalInspect", final), num_failures=2),
    ])
    return root


class FoldNode(Node):
    def __init__(self):
        super().__init__("stretch_fold")
        dp = self.declare_parameter
        dp("plan_frame", "odom")
        dp("base_frame", "base_link")
        dp("grasp_frame", "link_grasp_center")
        dp("joint_states_topic", "/stretch/joint_states")
        dp("odom_topic", "/odom")
        # Reposition's turns: "imu" closes them on the base gyro (odometry's heading misses the
        # wheels' slip on carpet) and falls back to odometry without one | "odom"
        dp("turn_heading", "imu")
        dp("imu_topic", "/imu_mobile_base")
        dp("image_topic", "/camera/color/image_raw")
        dp("camera_info_topic", "/camera/color/camera_info")
        dp("table_z", 0.74)  # used as-is only with table_source=param
        dp("table_source", "measure")  # "measure": head depth camera at start-up | "param": trust table_z
        dp("depth_topic", "/camera/depth/image_rect_raw")  # same name on the robot (16UC1 mm) and in sim (32FC1 m)
        dp("depth_info_topic", "/camera/depth/camera_info")
        dp("aligned_depth_topic", "/camera/aligned_depth_to_color/image_raw")
        dp("segment", "saturation")  # "saturation" (sim, coloured cloth) | "table_depth" (real robot, pale cloth)
        dp("table_look", [0.0, -1.57, -1.1])  # base_x, head pan, head tilt for the measurement
        dp("table_z_limits", [0.45, 1.0])  # reject measurements outside (m)
        dp("arm_extension_max", 0.52)
        # Wrist pitch (rad) for steps whose grasp or place point the wrist-down gripper cannot
        # reach; -1.57 (pointing down) = off.
        dp("reach_pitch", PITCH_DOWN)
        dp("lift_range", [0.1, 1.09])
        dp("gripper_joint", "joint_gripper_finger_left")
        dp("gripper_open", 0.5)
        dp("gripper_closed", -0.3)
        dp("head_looks", [float(v) for look in P.HEAD_LOOKS for v in look])  # base_x, pan, tilt per look
        dp("lift_frac", 0.55)
        dp("overshoot", 0.02)
        dp("place_height", 0.025)
        dp("layer_thickness", 0.008)  # sim cloth: 2 x flex radius; a real t-shirt layer is ~0.002
        dp("grasp_dz", 0.012)
        dp("inspect_steps", [3, 5])
        dp("observe_every_step", True)  # head looks after every step: feeds the pre-grasp check
        dp("grasp_miss_m", 0.02)
        # carry path: "flat" (lift, carry level in stages, lower) | "smooth" (g-fold profile as two
        # glides with arm/lift/base together: up to the fold line, diagonal down to the goal) | "gfold"
        # (the same profile as stop-start waypoints)
        dp("traj", "flat")
        dp("height_ratio", 1.0)
        dp("carry_waypoints", 6)
        # "gripper_pos" (finger position vs empty close; a miss re-perceives and retries) | "record" (same
        # check, logged, the fold goes on) | "none"
        dp("grasp_check", "gripper_pos")
        dp("grasp_check_lift", 0.03)
        dp("grasp_held_margin", 0.05)  # finger-joint units above empty close that count as cloth
        dp("pinch_calibration", False)  # the first held grasp sets the threshold (else grasp_held_margin)
        dp("pinch_margin_frac", 0.5)  # calibrated threshold = this fraction of the first held grasp's reading
        dp("pinch_min_delta", 0.002)  # rad: threshold before calibration, and the floor after it
        dp("grasp_vision", "none")  # gripper camera: "require" (must see cloth hanging) | "log" (record only) | "none"
        dp("gripper_depth_topic", "/gripper_camera/depth/image_rect_raw")
        # Edge check at hover before each grasp (FoldTask.edge_correct, edge_check.py): the gripper
        # camera finds the cloth's real edge. "correct": move the grasp to edge_inset from it |
        # "log": measure only | "none"
        dp("edge_check", "none")
        dp("edge_inset", 0.008)  # m in from the real edge
        dp("edge_max_move", 0.03)  # m: a correction larger than this is not trusted (the grasp stays)
        dp("gripper_color_topic", "/gripper_camera/color/image_rect_raw")
        dp("gripper_color_info_topic", "/gripper_camera/color/camera_info")
        dp("gripper_depth_info_topic", "/gripper_camera/depth/camera_info")
        dp("vision_radius", 0.06)  # m around the grasp centre (horizontal): the surface looked at under the gripper
        # Surface area (of the ~113 cm2 looked at) hidden after the lift that counts as held. Held
        # sleeves hide much more (cloth bunched at the fingers); depth noise on an empty lift a few cm2.
        dp("vision_min_area_cm2", 10.0)
        dp("touch_down", "auto")  # find the arm's real lowest point: "auto" (low surfaces) | "always" | "never"
        dp("touch_down_clear", 0.002)  # m above the touch-down stop for the lift limit and grasp height
        dp("use_fixer", False)
        dp("abort_below_iou", 0.0)
        dp("max_steps", 8)
        dp("aim_looks", False)  # recompute head looks (pan/tilt) from the measured surface height
        dp("look_target", [0.19, -0.48])  # aim point (|x| toward the look's own side, y) on the surface
        dp("look_base_x", 0.62)  # base_x of the two looks on a table ...
        dp("look_base_x_low", 0.9)  # ... and on a low surface / the floor (line of sight clears the arm)
        dp("low_surface_z", 0.3)  # surfaces below this count as "low"
        dp("look_mode", "sides")  # "sides": two looks from base_x +-look_base_x | "front": one look from the
        #                          parking spot (no driving: no odometry drift between looking and grasping)
        dp("front_look_target_y", -0.52)  # aim point (plan y) of the front look
        # m between the base top and the gripper's lowest point when the wrist turns down with the arm
        # pulled in (floor looks); the lift for it comes from the URDF and TF (measure_base_clear_lift)
        dp("base_clearance", 0.05)
        # m: fold_style:=rectangle grasps this far in from the shirt's outline (a grasp on the outline
        # itself closed on the floor beside a sleeve, run 20261202-111505)
        dp("grasp_inset", 0.03)
        # m added to every grasp and place point along the base's heading (plan-frame x) before the
        # arm goes there: a correction for the arm landing off where the head camera saw the cloth.
        # 0 = none. 2026-12-02 (operator): grasps landed ~2 cm toward +x; tried -0.02. To be
        # measured (wrist ArUco vs FK along the base) rather than guessed.
        dp("grasp_offset_x", 0.0)
        dp("hover_floor", 0.06)  # m: grasp-centre height above the floor for approaching and leaving a grasp/place
        dp("front_look_lift", 0.20)  # arm height for a front look at a low surface: low, so it hides less of the cloth
        dp("align_base", True)  # AlignToTable: square up to the table edge and close the gap before folding
        dp("align_angle_tol_deg", 1.5)
        dp("align_edge_target", 0.06)  # m from base to near table edge after closing the gap
        dp("align_edge_max", 0.15)  # gap above this triggers turn-drive-turn
        dp("align_turn_clearance", 0.25)  # need at least this gap to turn 90 deg without hitting the table
        dp("shirt_angle_deg", 0.0)  # lay-out turned from the expected one (deg); < -360 = search all orientations
        # "classic" (hem toward the robot: sleeves in, sides in, hem up) | "triangle" (collar toward
        # the robot: sleeves over from the front, then from the shirt's -x side: hem corners to the
        # centre, tip to the collar, letter fold, bottom to top; see geometry.plan_triangle) |
        # "rectangle" (same lay-out and stances: sleeves in, left half onto the right, collar to hem;
        # see geometry.plan_rectangle)
        dp("fold_style", "classic")
        # Steps out of reach from the front: "bottom" (drive around to beyond the hem; a fold may be
        # split across the move) or "side" (the shirt's -x side; a fold moves as a whole).
        dp("far_stance", "bottom")
        # far_stance:=bottom: drive around the shirt's end ahead of the base ("forward"), behind it
        # ("backward"), or whichever is shorter and clear ("auto").
        dp("bottom_route", "auto")
        dp("side_standoff", 0.25)  # m from the base centre to the nearest cloth at the side stance
        dp("base_turn_radius", 0.34)  # m, without a URDF only (see base_half_width)
        # Without a URDF only: base centre to its side, and the radius its corner sweeps turning in
        # place (base_geom reads both from the URDF's base_link collision mesh: 0.18 / 0.34 m).
        dp("base_half_width", 0.18)
        # m: the least gap between the base's side (or its corner while turning) and the cloth. The
        # side stance kept 4 cm and the base drove onto the shirt after Reposition (run 20261202-111505).
        dp("base_cloth_clearance", 0.08)
        # m: the least gap a drive may actually leave (0: not over the cloth). Below
        # base_cloth_clearance a stance or route is still taken, with a tight_clearance warning.
        dp("base_cloth_margin", 0.0)
        # m: the gap a stance leaves between the base's arm side and the nearest cloth the camera sees
        # there (the plan's standoff is measured on the fold model, which can sit a few cm off the shirt)
        dp("stance_gap", 0.08)
        # traj:=smooth carry: lift pickup_lift straight up, peak at lay_height_ratio x half the travel
        # over the fold line, then a diagonal down onto the goal (low folds: the flap stays near the floor)
        dp("lay_height_ratio", 0.3)
        dp("pickup_lift", 0.02)
        # Mask pieces smaller than this fraction of the largest are not the shirt (tape, a sock, glare).
        dp("blob_min_frac", 0.02)
        # Before each grasp after a fold, re-find the step's anchor, target and fold line on the cloth as
        # it looks now (refind.py) instead of trusting the fold model's prediction of the folded shape
        dp("refind", True)
        # Shirt laid past the arm's reach from where the robot parked: drive toward it, just enough.
        dp("approach", True)
        dp("shirt_min_iou", 0.6)  # reject landmark sets whose template fit is worse
        dp("last_grip_roll", 1.5708)  # rad: wrist roll for the plan's last fold (the fingers grip the other way); 0 = off
        dp("skip_unreachable", False)  # drop planned steps outside the arm's reach instead of failing
        dp("towel_size", 0.0)  # m, side of a square towel; > 0: reject detections whose sides are off by > tol
        dp("towel_size_tol", 0.35)
        dp("cloth", "shirt")  # "shirt" | "towel" (square towel folded into quarters)
        dp("out_dir", "")
        # Run recording (see runlog.py). meta_* describe the physical setup for the run record.
        dp("record", True)
        dp("meta_shirt", "")
        dp("meta_surface", "")
        dp("meta_operator", "")
        dp("meta_notes", "")
        if self.get_parameter("out_dir").value:
            pathlib.Path(self.get_parameter("out_dir").value).mkdir(parents=True, exist_ok=True)
        self.io = StretchIO(self)
        self.task = FoldTask(self, self.io)
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        self.view_pub = self.create_publisher(Image, "/stretch_fold/view", 1)
        self._n_snap = 0
        self.create_timer(0.2, self._publish_view, callback_group=MutuallyExclusiveCallbackGroup())
        self.tree = py_trees_ros.trees.BehaviourTree(build_tree(self.task, self.io, self.get_logger()))
        self.done = None
        if self.task.rl:
            params = {n: self.get_parameter(n).value for n in sorted(self._parameters)}
            meta = {k[5:]: v for k, v in params.items() if k.startswith("meta_")}
            self.task.rl.start(params=params, meta=meta, repo_root=repo_root())
            self.get_logger().info(f"recording run to {self.task.rl.dir}")

    def _publish_view(self):
        """Annotated head-camera image at 5 Hz on /stretch_fold/view (+ a snapshot per step end)."""
        try:
            img, info = self.io._img, self.io._info
            if img is None or info is None:
                return
            rgb = self.io.bridge.imgmsg_to_cv2(img, desired_encoding="rgb8")
            K = np.array(info.k, float).reshape(3, 3)
            try:
                R, t = self.io.lookup(self.io.plan_frame, img.header.frame_id, Time.from_msg(img.header.stamp), timeout=0.05)
            except Exception:  # noqa: BLE001  (no pose yet: draw the status bar only)
                R, t = np.eye(3), np.array([0.0, 0.0, -100.0])
            out = V.render(rgb, K, R, t, self.task.view)
            # Built by hand: cv_bridge.cv2_to_imgmsg breaks under OpenCV 5 (type codes changed).
            out = np.ascontiguousarray(out, dtype=np.uint8)
            msg = Image(header=img.header, height=out.shape[0], width=out.shape[1], encoding="bgr8",
                        is_bigendian=0, step=out.shape[1] * 3, data=out.tobytes())
            self.view_pub.publish(msg)
            snap, self.task.view_snap = self.task.view_snap, None
            if snap and self.task.out:
                import cv2
                d = self.task.out / "view"
                d.mkdir(exist_ok=True)
                self._n_snap += 1
                cv2.imwrite(str(d / f"{self._n_snap:03d}_{snap}.jpg"), out)
        except Exception as e:  # noqa: BLE001  (the view must never break the fold)
            self.get_logger().warn(f"view: {type(e).__name__}: {e}", throttle_duration_sec=10.0)

    def start(self):
        self.tree.setup(node=self, timeout=15.0)
        self.tree.add_post_tick_handler(self._post_tick)
        self.tree.tick_tock(period_ms=200)

    def _post_tick(self, tree):
        st = tree.root.status
        if st in (py_trees.common.Status.SUCCESS, py_trees.common.Status.FAILURE) and self.done is None:
            self.done = st
            self.task.view.status = f"FOLD {st.name}  ({time.time() - self.task.t0:.0f} s)"
            self.task.view_snap = f"FOLD_{st.name}"
            self.get_logger().info(f"FOLD {st.name}  ({time.time() - self.task.t0:.0f} s)\n"
                                   + py_trees.display.unicode_tree(tree.root, show_status=True))
            self.task._save()
            if self.task.rl:
                tk = self.task
                self.task.rl.finish({"status": st.name, "steps_planned": len(tk.steps),
                                     "pick_places": len(tk.executed), "folds_done": len(tk.folds_done),
                                     "grasp_failures": tk.grasp_failures,
                                     "observed_iou_last": tk.log_rows[-1]["observed_iou_vs_ideal"] if tk.log_rows else None,
                                     "gripper_empty": tk.grip_empty,
                                     "table_z_used": tk.table_z,
                                     "table_measured": tk.table.as_dict() if tk.table else None})
                self.task.rl.close()


def main():
    rclpy.init()
    node = FoldNode()
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    node.start()
    try:
        while rclpy.ok() and node.done is None:
            ex.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        code = 0 if node.done == py_trees.common.Status.SUCCESS else 1
        node.tree.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
