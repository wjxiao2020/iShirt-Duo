"""Fold executive: a py_trees behaviour tree over the standard stretch_driver interfaces.

Folds a t-shirt on the floor (triangle fold, geometry.plan_triangle). Three layers: robot
primitives (StretchIO: joint goals, gantry moves, head looks), an executive (the behaviour tree
below: sequence / retry / verify) and a planner (geometry).

Interfaces (stretch_driver in position mode):
  action  /stretch_controller/follow_joint_trajectory  (control_msgs/FollowJointTrajectory)
  service /switch_to_position_mode                       (std_srvs/Trigger)
  topic   /mode, /is_homed, /is_runstopped               (driver state, checked before the first goal)
  topic   /stretch/joint_states, /odom, /imu_mobile_base
  topic   /camera/color/image_raw + camera_info, /camera/aligned_depth_to_color/image_raw
  topic   /gripper_camera/depth/...                      (grasp check, grasp_vision only)
  TF      odom -> base_link -> ... -> camera_color_optical_frame, link_grasp_center

Tree:
  FoldShirt (sequence)
    PositionMode             switch mode, check homed / runstop
    AnchorHere               plan from the robot's current pose (not the driver's start pose)
    CalibrateGripper         empty close -> finger position for the grasp check (grasp_check only)
    CalibrateReach           gantry offset of the forward-pitched wrist; lift that clears the base
    Retry(Perceive)          one head look -> floor-plane mask -> shirt landmarks
    Plan                     landmarks -> six pick-place steps; drive closer if the shirt is past reach
    Folds (sequence)
      [Reposition]           before the first step done from beyond the hem / the shirt's side
      <step k> (sequence): CheckReach, Retry(PickPlace), Verify
    FinalInspect
"""

import pathlib
import time

import cv2
import numpy as np
import py_trees
import py_trees_ros
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image

from stretch_fold import repo_root
from stretch_fold import view as V
from stretch_fold.robot_io import StretchIO
from stretch_fold.task import FoldTask
from stretch_fold.tree import build_tree


class FoldNode(Node):
    def __init__(self):
        super().__init__("stretch_fold")
        dp = self.declare_parameter
        # Defaults are the real robot's floor setup: `ros2 run stretch_fold fold_node` alone folds
        # the same way as fold_robot.launch.py.
        # ---- frames and topics (stretch_driver, d435i, d405)
        dp("plan_frame", "odom")
        dp("base_frame", "base_link")
        dp("grasp_frame", "link_grasp_center")
        dp("joint_states_topic", "/stretch/joint_states")
        dp("odom_topic", "/odom")
        dp("imu_topic", "/imu_mobile_base")
        dp("mode_topic", "/mode")
        dp("homed_topic", "/is_homed")
        dp("runstop_topic", "/is_runstopped")
        dp("image_topic", "/camera/color/image_raw")
        dp("camera_info_topic", "/camera/color/camera_info")
        dp("aligned_depth_topic", "/camera/aligned_depth_to_color/image_raw")
        dp("gripper_depth_topic", "/gripper_camera/depth/image_rect_raw")
        dp("gripper_depth_info_topic", "/gripper_camera/depth/camera_info")
        dp("driver_state_wait", 3.0)  # s to wait for the driver's state flags before the first goal
        # Reposition's turns: "imu" closes them on the base gyro (odometry's heading misses the
        # wheels' slip on carpet) and falls back to odometry without one | "odom"
        dp("turn_heading", "imu")
        # ---- robot
        dp("arm_extension_max", 0.52)
        dp("lift_range", [0.1, 1.09])
        dp("gripper_joint", "joint_gripper_finger_left")
        dp("gripper_open", 0.5)
        dp("gripper_closed", -0.3)
        # Wrist pitch (rad) for steps beyond the wrist-down reach (grasp centre 0.12-0.64 m out from
        # the base centre; -1.05 reaches 0.25-0.77 m). -1.57 = wrist down only.
        dp("reach_pitch", -1.05)
        # Without a URDF only: base centre to its side, and the radius its corner sweeps turning in
        # place (base_geom reads both from the URDF's base_link collision mesh: 0.18 / 0.34 m).
        dp("base_half_width", 0.18)
        dp("base_turn_radius", 0.34)
        # m between the base top and the gripper's lowest point when the wrist turns down with the arm
        # pulled in (floor looks); the lift for it comes from the URDF and TF (measure_base_clear_lift)
        dp("base_clearance", 0.05)
        # ---- surface and cloth
        dp("table_z", 0.0)  # surface height (m): the floor
        dp("layer_thickness", 0.002)  # one t-shirt layer
        dp("shirt_min_iou", 0.6)  # reject landmark sets whose template fit is worse
        # Mask pieces smaller than this fraction of the largest are not the shirt (tape, a sock, glare).
        dp("blob_min_frac", 0.02)
        # ---- looks
        dp("front_look_target_y", -0.52)  # aim point (plan y) of the front look
        # Lift height for the front look: the arm hangs in the camera's view, and the lower it is, the
        # less of the cloth near the robot it hides (0.35 hid the hem on 2026-12-01).
        dp("front_look_lift", 0.20)
        # ---- plan and stances
        dp("max_steps", 8)
        # Steps out of reach from the front: "bottom" (drive around to beyond the hem; a fold may be
        # split across the move) or "side" (the shirt's -x side; a fold moves as a whole).
        dp("far_stance", "bottom")
        # far_stance:=bottom: which end of the shirt to drive around: "forward" (ahead of the base; in
        # the lab the robot's cables trail behind/right of it, operator 2026-12-02) | "backward" | "auto"
        dp("bottom_route", "forward")
        # m from the base centre to the nearest cloth at the side / bottom stance: at least the base's
        # side (0.18) + base_cloth_clearance; a smaller value is raised to that (side_standoff_min)
        dp("side_standoff", 0.28)
        # m: the gap every stance, route and carry drive keeps between the base's side (or its corner
        # while turning) and the cloth; a plan that cannot keep it stops and says what to move. The
        # side stance kept 4 cm and the base drove onto the shirt after Reposition (run 20261202-111505).
        dp("base_cloth_clearance", 0.08)
        # m: the least gap a correction drive onto an arrived-at stance may leave (0: not over the cloth)
        dp("base_cloth_margin", 0.0)
        # Shirt laid past the arm's reach from where the robot parked: drive toward it, just enough.
        dp("approach", True)
        # Before each grasp after a fold, re-find the step's anchor, target and fold line on the cloth as
        # it looks now (refind.py) instead of trusting the fold model's prediction of the folded shape
        dp("refind", True)
        # ---- grasp, carry, place
        # Roll the wrist so the jaws close across the edge (geometry.plan_triangle close_dir), checked
        # at start-up (StretchIO.measure_jaw); false: roll 0, the jaws close along the base heading
        dp("jaw_roll", True)
        dp("jaw_roll_max_forward", 20.0)  # deg: |roll| limit at the forward wrist pitch (a fingertip hangs low)
        dp("grasp_dz", 0.0)  # grasp-centre height above the cloth top (m); -0.005 rammed the floor
        dp("grasp_miss_m", 0.02)
        dp("hover_floor", 0.06)  # m: grasp-centre height above the floor for approaching and leaving a grasp/place
        dp("overshoot", 0.02)
        dp("place_height", 0.025)
        dp("pickup_lift", 0.02)  # m straight up after the pinch, before the carry
        dp("lay_height_ratio", 0.3)  # carry peak / half the carry distance (lower = flatter folds)
        dp("lift_frac", 0.55)  # carry height / travel when the wrist pitch turns mid-carry (flat path)
        # ---- grasp check (off by default: ~8-10 s a grasp)
        # "gripper_pos": lift grasp_check_lift after the pinch and check (grasp_vision); a miss lets go,
        # re-perceives and retries | "none"
        dp("grasp_check", "none")
        dp("grasp_check_lift", 0.10)  # 5 cm left the fingertips too close to the floor for the camera
        dp("grasp_held_margin", 0.005)  # finger-joint units above empty close that count as cloth
        dp("pinch_calibration", True)  # the first held grasp sets the threshold (else grasp_held_margin)
        dp("pinch_margin_frac", 0.5)  # calibrated threshold = this fraction of the first held grasp's reading
        dp("pinch_min_delta", 0.002)  # rad: threshold before calibration, and the floor after it
        # "require": the gripper camera decides (cloth hides the surface under the fingers) | "log" | "none"
        dp("grasp_vision", "none")
        dp("vision_radius", 0.06)  # m around the grasp centre (horizontal): the surface looked at under the gripper
        # Surface area (of the ~113 cm2 looked at) hidden after the lift that counts as held. Held
        # sleeves hide much more (cloth bunched at the fingers); depth noise on an empty lift a few cm2.
        dp("vision_min_area_cm2", 10.0)
        # ---- run record (runlog.py); meta_* describe the physical setup
        dp("out_dir", "")
        dp("record", True)
        dp("meta_shirt", "")
        dp("meta_surface", "")
        dp("meta_operator", "")
        dp("meta_notes", "")
        if self.get_parameter("out_dir").value:
            pathlib.Path(self.get_parameter("out_dir").value).mkdir(parents=True, exist_ok=True)
        self.io = StretchIO(self)
        self.task = FoldTask(self, self.io)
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
                                     "table_z_used": tk.table_z})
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
