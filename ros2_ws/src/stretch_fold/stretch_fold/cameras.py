"""Head looks (arm out of view, head aimed) and camera captures taken at rest."""

from __future__ import annotations

import time

import numpy as np
from rclpy.duration import Duration
from rclpy.time import Time

from stretch_fold.arm import PITCH_DOWN
from stretch_fold.errors import Contact, MotionError


class CameraMixin:
    """Head camera looks and frames, the gripper camera's depth (StretchIO)."""

    def _on_img(self, m):
        self._img = m

    def _on_info(self, m):
        self._info = m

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
        # Swing the gripper out of view (-1.2 presses on a stop in sim and shoves the base).
        # -0.8 (not -1.0) on the real robot: at -1.0 the gripper stalled against the lift carriage.
        yaw = self.look_yaw if self.look_yaw is not None else (1.57 if base_x > 0 else -0.8)
        if self.past_base():
            return self._aim_head_from_out(base_x, pan, tilt, yaw)
        self._raise_clear(0.98 if self.clear_lift is None else self.clear_lift)
        # Pull the arm in with the wrist pointing down, and only then turn it out of view. Doing
        # both in one goal (d45c2b5) swung the gripper into the robot as the arm came in: the
        # retract stopped 9 cm short and the wrist stalled against it for 10 s (run 144617),
        # leaving the robot faulted.
        self.send({"wrist_extension": 0.0, "joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0})
        self.roll = 0.0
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

    def _aim_head_from_out(self, base_x, pan, tilt, yaw):
        """aim_head with the arm out past the base (a look right after a release, F5): no trip up to
        clear_lift and back down. Straight up to the look height, the wrist up (it swings out, away
        from the robot, and only rises), pulled in pointing out, then turned out of view: the look
        pose, which is clear of the base top. Retract and turn stay separate goals (run 144617)."""
        q = self.joint("joint_lift")
        if self.look_lift > q + 0.005:
            self.send({"joint_lift": self.look_lift})
        self.send({"joint_wrist_pitch": 0.0, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0})
        self.roll = 0.0
        self.send({"wrist_extension": 0.0})
        self.send({"joint_wrist_yaw": yaw})
        self.move_base_to_x(base_x)
        self.send({"joint_head_pan": pan, "joint_head_tilt": tilt}, duration=2.0)
        q = self.joint("joint_lift")
        if self.look_lift < q - 0.005:
            self.send({"joint_lift": self.look_lift}, duration=max(2.0, (q - self.look_lift) / self.DROP_SPEED),
                      speed={"joint_lift": self.DROP_SPEED})

    def head_look(self, base_x, pan, tilt):
        """Aim the head (arm stowed), wait until still, grab RGB."""
        self.aim_head(base_x, pan, tilt)
        return self.capture()

    AFTER_LOOK_Z = 0.06  # m: lowest grasp-centre height (above the surface) for turning the wrist down out past the base

    def after_look(self):
        """Arm back to grasping after a head look: the work pose (lift at the top), or on the floor
        (clear_lift) wrist down, so the next grasp starts low. Out past the base (ext_past_base
        measured) the wrist turns down at the look height: pointing out first (a horizontal swing
        at the look pose's height, clear of the base top), out past the base's side, then down (it
        swings away from the robot). Else up to clear_lift with the arm in, and down there."""
        if self.clear_lift is None:
            return self.work_pose()
        if self.ext_past_base is not None and PITCH_DOWN in self.offs:
            self.send({"joint_wrist_pitch": 0.0, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0})
            lift = max(self.joint("joint_lift"), self.table_z + self.AFTER_LOOK_Z - float(self.offs[PITCH_DOWN][2]))
            out = {"wrist_extension": max(self.joint("wrist_extension"), self.ext_past_base)}
            if lift > self.joint("joint_lift") + 0.001:  # in the same goal: no extra stop
                out["joint_lift"] = lift
            self.send(out)
            self.send({"joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0,
                       "joint_head_pan": -1.57, "joint_head_tilt": -0.9}, duration=1.5)
            self.pitch, self.roll = PITCH_DOWN, 0.0
            self.calibrate()
            return
        self._raise_clear(self.clear_lift)
        self.send({"joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0,
                   "joint_head_pan": -1.57, "joint_head_tilt": -0.9}, duration=1.5)
        self.pitch, self.roll = PITCH_DOWN, 0.0
        self.calibrate()

    def capture_gripper_depth(self, timeout=3.0, fresh=2):
        """Gripper camera (D405) depth in metres, its K, and the camera pose in the plan frame."""
        return self._fresh_depth(lambda: (self._gdepth, self._gdepth_info), timeout, fresh,
                                 "no fresh gripper camera depth (ros2 launch stretch_core d405_basic.launch.py)")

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
                    self.last_aligned_depth = self._aligned_depth_after(t_still, rgb.shape)
                    K = np.array(info.k, float).reshape(3, 3)
                    R, t = self.lookup(self.plan_frame, img.header.frame_id, Time.from_msg(img.header.stamp))
                    bx = self.base_xy_yaw()
                    self.log.info(f"capture: base ({bx[0]:.3f},{bx[1]:.3f},{bx[2]:.3f}) pan {self.joint('joint_head_pan'):.2f} "
                                  f"tilt {self.joint('joint_head_tilt'):.2f} cam ({t[0]:.3f},{t[1]:.3f},{t[2]:.3f})")
                    return rgb, K, R, t
            time.sleep(0.05)
        raise MotionError("no fresh camera image")
