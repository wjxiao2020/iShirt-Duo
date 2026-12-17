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

from stretch_fold import config, repo_root
from stretch_fold import view as V
from stretch_fold.robot_io import StretchIO
from stretch_fold.task import FoldTask
from stretch_fold.tree import build_tree


class FoldNode(Node):
    def __init__(self):
        super().__init__("stretch_fold")
        # Defaults are the real robot's floor setup (config.FoldConfig).
        for name, default in config.defaults().items():
            self.declare_parameter(name, default)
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
