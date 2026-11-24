"""Window showing /stretch_fold/view (the fold node's annotated head-camera image).

Display only: it subscribes to one image topic and never commands the robot. Closing the
window (or pressing q / Esc) closes the viewer; the fold carries on.

    ros2 run stretch_fold viewer [--topic /stretch_fold/view]
"""

from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

WINDOW = "Fold view"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/stretch_fold/view")
    args, _ = ap.parse_known_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = Node("fold_viewer")
    latest = {}
    node.create_subscription(Image, args.topic, lambda m: latest.__setitem__("m", m), qos_profile_sensor_data)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    waiting = np.zeros((360, 640, 3), np.uint8)
    cv2.putText(waiting, f"waiting for {args.topic} ...", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    shown = None
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            m = latest.pop("m", None)
            if m is not None:
                shown = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
                if m.encoding == "rgb8":
                    shown = shown[..., ::-1]
            cv2.imshow(WINDOW, shown if shown is not None else waiting)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
