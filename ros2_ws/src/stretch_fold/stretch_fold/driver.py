"""stretch_driver primitives: goals, driver state, TF and the plan frame, base moves, base gyro."""

from __future__ import annotations

import math
import time

import numpy as np
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from rclpy.duration import Duration
from rclpy.time import Time
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

from stretch_fold import geometry as G
from stretch_fold.errors import Contact, MotionError, contact_joint


class DriverMixin:
    """Joint goals, settling, driver state, TF / plan frame, gripper and base moves (StretchIO)."""

    def _on_js(self, m):
        self._js, self._js_wall = m, time.time()

    def _on_odom(self, m):
        self._odom = m

    GYRO_STILL = 0.01  # rad/s: odometry turning slower than this counts as still (gyro bias update)

    def _on_imu(self, m):
        """Integrate the base gyro's yaw rate over the real time between readings (trapezoid). While
        odometry says the base is not turning, the reading is bias: track it (slowly) and take it
        off, so a minute's move does not drift. A gap between readings (the executor busy, or
        messages dropped) is integrated across, not skipped: dropping gaps over 0.2 s lost turning."""
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9 or time.time()
        gz = float(m.angular_velocity.z)
        od = self._odom
        if od is not None and abs(od.twist.twist.angular.z) < self.GYRO_STILL and abs(gz - self._gyro_bias) < 0.05:
            self._gyro_bias += 0.02 * (gz - self._gyro_bias)
        if self._imu_t is not None and t > self._imu_t:
            prev = getattr(self, "_imu_gz", gz)
            self._imu_yaw += (0.5 * (gz + prev) - self._gyro_bias) * (t - self._imu_t)
        if self._imu_t is None or t > self._imu_t:
            self._imu_t, self._imu_gz = t, gz
        self._imu_wall = time.time()

    def imu_yaw(self):
        """Integrated base gyro yaw (rad, unbounded), or None: IMU off, silent for 0.5 s, or
        found not to match the turns (FoldTask.check_imu_turn turns imu_on off)."""
        if not self.imu_on or self._imu_t is None or time.time() - self._imu_wall > 0.5:
            return None
        return self._imu_yaw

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
        if not self.mode_srv.wait_for_service(timeout_sec=30.0):
            raise MotionError("/switch_to_position_mode not available")
        r = self._wait(self.mode_srv.call_async(Trigger.Request()), 10.0)
        self.log.info(f"position mode: {r.success} {r.message}")
        if not r.success:
            raise MotionError(f"/switch_to_position_mode failed: {r.message}")
        self.preflight()
        return True

    def preflight(self):
        """Refuse to start on a robot that is not homed, is runstopped, or did not reach position
        mode. stretch_driver only warns about an unhomed robot (its goals then fail or move wrong),
        and its mode service answers success even when the switch failed, so read /mode back.
        A driver that publishes none of these (an old stretch_core) is let through with a warning."""
        t0 = time.time()
        while time.time() - t0 < self.driver_state_wait and (self._mode != "position" or self._homed is None
                                                              or self._runstopped is None):
            time.sleep(0.05)
        state = {"mode": self._mode, "homed": self._homed, "runstopped": self._runstopped}
        self.ev("driver_state", **state)
        if all(v is None for v in state.values()):
            self.log.warn(f"no driver state on /mode, /is_homed, /is_runstopped in {self.driver_state_wait:.0f} s "
                          "(old stretch_core?): not checking homing or runstop")
            return
        if self._runstopped:
            raise MotionError("the runstop is on: release it (the button on the robot's head) and start again")
        if self._homed is False:
            raise MotionError("the robot is not homed: run stretch_robot_home.py (or call /home_the_robot) first")
        if self._mode is not None and self._mode != "position":
            raise MotionError(f"stretch_driver is in {self._mode!r} mode, not position, after /switch_to_position_mode")

    def check_runstop(self):
        if self._runstopped:
            raise MotionError("runstop pressed: release it and start the fold again")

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

    def _execute(self, goal):
        """Send one goal and wait for its result: (ok, status, error_code, error_string, seconds)."""
        self.check_runstop()
        gh = self._wait(self.fjt.send_goal_async(goal), 60.0)
        if not gh.accepted:
            raise MotionError(f"goal rejected: {dict(zip(goal.trajectory.joint_names, goal.trajectory.points[0].positions))}")
        t_send = time.time()
        res = self._wait(gh.get_result_async(), 300.0)
        status, code = int(res.status), int(res.result.error_code)
        if status != GoalStatus.STATUS_SUCCEEDED:
            self.check_runstop()  # a goal the runstop ended: stop here, no retries or corrections
        return (status == GoalStatus.STATUS_SUCCEEDED and code == 0, status, code, res.result.error_string,
                round(time.time() - t_send, 2))

    def send(self, joints: dict, duration=2.0, settle=True, speed=None, _split=False):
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
                if not _split:
                    # Run 20261208-132150: the stow's wrist goal (pitch, yaw, roll together) timed out
                    # after the arm stopped retracting on contact, and the run ended there. Send the
                    # joints still off target one at a time (one blocked joint then holds up only
                    # itself); go on if that gets them all within LOOSE_TOL.
                    still = [k for k, d in off.items() if d >= self.LOOSE_TOL]
                    self.log.warn(f"goal timed out with {', '.join(still)} off target; sending them one at a time")
                    self.ev("cmd_split", joints=joints, off=off)
                    try:
                        for k in still:
                            self.send({k: joints[k]}, duration=duration, settle=settle,
                                      speed=None if speed is None else {k: speed[k]}, _split=True)
                        return
                    except MotionError as e:
                        self.log.warn(f"one joint at a time did not finish it either: {e}")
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

    OFF_TARGET_S = 1.5  # s at rest off target before wait_settled gives up on a goal

    def wait_settled(self, targets=None, base_goal=None, timeout=120.0):
        """Block until the commanded joints are at their targets and nothing is moving.

        Uses joint/odom *velocities* and target tolerances, not wall-clock stillness. Called after
        the goal's result, so one fresh still sample on target is enough (3 x 0.1 s of stillness
        cost ~0.6 s on each of ~1,900 goals in run 20261207-171307). At rest off target for
        OFF_TARGET_S: "off_target" (send re-sends the goal).
        """
        t0, off_since, stuck_since = time.time(), None, None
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
                return True
            if not ok and not moving and targets and base_goal is None:
                off_since = off_since or time.time()
                if time.time() - off_since > self.OFF_TARGET_S:
                    return "off_target"
            else:
                off_since = None
            time.sleep(0.03)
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

    def base_xy_yaw(self):
        R, t = self.lookup(self.plan_frame, self.base_frame)
        return np.array([t[0], t[1], math.atan2(R[1, 0], R[0, 0])])

    # ---- primitives
    def gripper(self, closed: bool):
        if closed:
            self.send({self.grip_joint: self.grip_closed}, duration=0.8)
            return
        # Opening right after a hard squeeze sometimes stalls on the real gripper with a 0.8 s goal
        # (timeout, fingers stay shut); a slower goal opens it. Retry once before failing.
        for attempt in range(2):
            try:
                self.send({self.grip_joint: self.grip_open}, duration=1.5 if attempt == 0 else 3.0)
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
