"""Launch-side recording helpers: one directory per run, and an optional rosbag2 recording.

The fold node itself writes run.json / events.jsonl / captures/ (runlog.py). The rosbag adds
the raw robot streams around it: joint states (with efforts), odometry, TF, driver status,
trajectory action status/feedback and the node's own log, so a run can be replayed or
inspected at full rate later. Camera streams are large (raw 30 Hz RGB fills gigabytes per
run), so they are off unless record_camera is set; the node already saves every image it
used, with its pose, in captures/.
"""

from __future__ import annotations

import datetime as _dt
import pathlib

BAG_TOPICS = [
    "/stretch/joint_states", "/odom", "/tf", "/tf_static",
    "/stretch_controller/follow_joint_trajectory/_action/status",
    "/stretch_controller/follow_joint_trajectory/_action/feedback",
    "/mode", "/is_runstopped", "/is_homed", "/battery", "/imu_mobile_base", "/imu_wrist",
    "/camera/color/camera_info", "/rosout",
]
CAMERA_TOPICS = ["/camera/color/image_raw", "/camera/aligned_depth_to_color/image_raw",
                 "/camera/aligned_depth_to_color/camera_info"]


def new_run_dir(base, tag="") -> pathlib.Path:
    """<base>/<YYYYmmdd-HHMMSS>[_tag], created; never reuses an existing directory."""
    base = pathlib.Path(base).expanduser()
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = stamp + (f"_{tag}" if tag else "")
    d, i = base / name, 1
    while d.exists():
        i += 1
        d = base / f"{name}-{i}"
    d.mkdir(parents=True)
    return d


def bag_process(out_dir, camera=False):
    """ros2 bag record into <out_dir>/bag (zstd-compressed). Stops when the launch shuts down."""
    from launch.actions import ExecuteProcess

    topics = BAG_TOPICS + (CAMERA_TOPICS if camera else [])
    return ExecuteProcess(
        cmd=["ros2", "bag", "record", "-o", str(pathlib.Path(out_dir) / "bag"),
             "--compression-mode", "file", "--compression-format", "zstd",
             "--include-hidden-topics", *topics],  # the trajectory action's _action/* topics are "hidden"
        output="log", sigterm_timeout="20")
