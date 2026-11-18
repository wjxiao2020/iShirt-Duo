"""Check fold.table (table height + near edge from the head depth camera) against sim ground truth.

Builds the stage scene at several table heights, table distances and robot parking angles,
renders the head D435i depth image from the calibration look, and compares the estimate with
the true table.

Run:  pixi run python sim/table_eval.py
"""

import argparse
import json

import mujoco
import numpy as np

from fold import scene, table
from fold.robot import Stretch

CAM = "d435i_camera_rgb"
W, H = 424, 240  # the D435i stream size stretch_mujoco renders


def render_depth(m, d, r):
    """Depth image + (K, R, t) in the ROS optical convention (x right, y down, z forward)."""
    r.update_scene(d, camera=CAM)
    depth = r.render().copy()
    cid = m.camera(CAM).id
    f = (H / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    R_mj = d.cam_xmat[cid].reshape(3, 3)  # MuJoCo camera: x right, y up, looks along -z
    return depth, K, R_mj @ np.diag([1.0, -1.0, -1.0]), d.cam_xpos[cid].copy()


def trial(table_z, near_y, yaw_deg, pan=-1.57, tilt=-1.1):
    scene.TABLE_Z, scene.TABLE_NEAR_Y = table_z, near_y
    m = scene.build_scene()
    d = mujoco.MjData(m)
    bot = Stretch(m, d)
    q = lambda j: m.jnt_qposadr[m.joint(j).id]  # noqa: E731
    yaw = np.radians(yaw_deg)
    d.qpos[bot.base_qadr + 3: bot.base_qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    # The calibration look: arm retracted, gripper swung out of view (as in fold_node.head_look).
    d.qpos[q("joint_lift")] = 0.80
    d.qpos[q("joint_wrist_pitch")], d.qpos[q("joint_wrist_yaw")] = 0.0, 1.57
    d.qpos[q("joint_head_pan")], d.qpos[q("joint_head_tilt")] = pan, tilt
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    r.enable_depth_rendering()
    depth, K, R, t = render_depth(m, d, r)
    r.close()
    est = table.estimate_table(depth, K, R, t, base_xy_yaw=bot.base_pose())
    problems = table.check(est)
    truth = {"z": table_z, "edge_y": near_y / np.cos(yaw), "edge_angle_deg": -yaw_deg}
    out = {"truth": {k: round(v, 4) for k, v in truth.items()}, "est": est.as_dict() if est else None, "problems": problems}
    if est:
        out["err_z_mm"] = round(1000 * (est.z - table_z), 1)
        if est.edge_y is not None:
            out["err_edge_mm"] = round(1000 * (est.edge_y - truth["edge_y"]), 1)
            out["err_angle_deg"] = round(est.edge_angle_deg - truth["edge_angle_deg"], 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilt", type=float, default=-1.1)
    a = ap.parse_args()
    rows = []
    for z in (0.62, 0.74, 0.86):
        for near_y in (-0.08, -0.15):
            for yaw in (0.0, 4.0, -6.0):
                res = trial(z, near_y, yaw, tilt=a.tilt)
                rows.append(res)
                print(json.dumps({"table_z": z, "near_y": near_y, "yaw": yaw,
                                  **{k: res.get(k) for k in ("err_z_mm", "err_edge_mm", "err_angle_deg", "problems")}}), flush=True)
    ez = [abs(r["err_z_mm"]) for r in rows if "err_z_mm" in r]
    ee = [abs(r["err_edge_mm"]) for r in rows if "err_edge_mm" in r]
    ea = [abs(r["err_angle_deg"]) for r in rows if "err_angle_deg" in r]
    print(f"SUMMARY  height found {len(ez)}/{len(rows)}, max |err| {max(ez):.1f} mm;  "
          f"edge found {len(ee)}/{len(rows)}, max |err| {max(ee) if ee else float('nan'):.1f} mm, "
          f"max angle err {max(ea) if ea else float('nan'):.2f} deg")
