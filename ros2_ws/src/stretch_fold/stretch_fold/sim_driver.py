"""Sim-only driver: the stock stretch_simulation `stretch_mujoco_driver` node, running our
table + t-shirt scene, with a simulated pinch.

Everything here is invisible to the fold node, which only sees the same topics / actions /
services as the real stretch_driver. Changes relative to the stock sim driver:

1. Scene: Stretch + legged table + t-shirt (sim/fold), instead of robocasa / the default.
2. Grasp hook (inside the physics process): when the gripper is commanded closed and the
   fingers have closed with cloth within 2 cm of link_grasp_center, every cloth layer under
   the fingers is pinned to the grasp centre with a point constraint ("magic grasp";
   MuJoCo 3.2.6 cloth slips out of friction grasps). Opening the gripper releases it.
3. `translate_mobile_base` / `rotate_mobile_base` in FollowJointTrajectory goals: the stock
   sim trajectory server calls move_to() on them, which raises; the real driver treats them
   as relative moves, so we route them to move_by().
4. Wheel actuators retuned (stock model caps the base at ~0.09 m/s, real Stretch 3 ~0.3).
5. Start pose with the lift above the table (the base sits under the tabletop overhang; the
   stock "home" keyframe lowers the lift to 0.6 m, which would trap the arm under the table).
6. camera_info for the head camera is made consistent with what MuJoCo renders (the stock
   driver publishes fx=304 from a real-robot calibration, but renders with fovy=42 -> fx=313).
7. Ground-truth cloth vertex dumps (sim/out/ros/<tag>/cloth_XX.npy) for offline scoring.

Run (normally via `ros2 launch stretch_fold fold_sim.launch.py`):
    ros2 run stretch_fold sim_driver --ros-args -p use_robocasa:=false -p use_cameras:=true
"""

from __future__ import annotations

import json
import os
import pathlib
import threading

import numpy as np

from stretch_fold import use_fold_lib

ROOT = use_fold_lib()

import mujoco  # noqa: E402

from stretch_mujoco import stretch_mujoco_simulator as sms  # noqa: E402
from stretch_mujoco.enums.actuators import Actuators  # noqa: E402
from stretch_mujoco.enums.stretch_cameras import StretchCameras  # noqa: E402
from stretch_mujoco.mujoco_server import MujocoServer  # noqa: E402
from stretch_mujoco.mujoco_server_passive import MujocoServerPassive  # noqa: E402

N_GRASP_EQ = 4  # max cloth layers one pinch can hold
GRIP_SLIDE_CLOSED_CMD = 0.0  # sim gripper slide ctrl below this = "commanded closed" (range -0.02..0.04)
GRIP_SLIDE_OPEN_CMD = 0.01
CLOTH_STOP_SLIDE = 0.0  # where pinched cloth stops the sim fingers (empty close rests near -0.012)
READY = {"lift": 0.95, "arm": 0.0, "wrist_yaw": 0.0, "wrist_pitch": -1.57, "wrist_roll": 0.0,
         "gripper": 0.04, "head_pan": -1.57, "head_tilt": -0.9}


def out_dir() -> pathlib.Path:
    d = pathlib.Path(os.environ.get("FOLD_OUT", ROOT / "sim" / "out" / "ros" / "latest"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def scene_path() -> pathlib.Path:
    return ROOT / "sim" / "build" / "ros_scene.xml"


def build(shirt_kw: dict, table_friction: float = 0.6, table_z: float | None = None) -> pathlib.Path:
    """Build the cloth scene XML (main process). Adds extra grasp equalities for multi-layer pinches.
    table_z moves the tabletop (default fold.scene.TABLE_Z); the fold node is not told, it measures it."""
    from fold import scene
    from fold.cloth import tshirt
    from fold.scene import build_scene

    if table_z is not None:
        scene.TABLE_Z = table_z  # read by scene.table_xml when the scene is built
        shirt_kw = {**shirt_kw, "z": table_z + 0.006}
    shirt = tshirt(**shirt_kw)
    path = scene_path()
    build_scene(cloth=shirt, path=path, table_friction=table_friction)
    xml = path.read_text()
    extra = "".join(
        f'<connect name="grasp{i}" body1="link_grasp_center" body2="{shirt.name}_0" anchor="0 0 0" active="false" solref="0.01 1"/>'
        for i in range(1, N_GRASP_EQ))
    xml = xml.replace("</equality>", extra + "</equality>", 1)
    # fold.scene strips all of stretch.xml's <sensor> block (the lidar costs ~95% of a step);
    # the ROS driver needs the base IMU back.
    imu = '<sensor><gyro name="base_gyro" site="base_imu"/><accelerometer name="base_accel" site="base_imu"/></sensor>'
    i = xml.rindex("</mujoco>")
    xml = xml[:i] + imu + "\n" + xml[i:]
    path.write_text(xml)
    mujoco.MjModel.from_xml_path(str(path))  # fail early, in the main process
    od = out_dir()
    np.save(od / "tris.npy", shirt.tris)
    (od / "shirt.json").write_text(json.dumps({"name": shirt.name, "landmarks": shirt.landmarks, "kw": shirt_kw}))
    for f in od.glob("cloth_*.npy"):
        f.unlink()
    return path


class _FoldServer:
    """Mixin for the MuJoCo physics-process server (runs in the spawned child)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        m, d = self.mjmodel, self.mjdata
        m.opt.solver = mujoco.mjtSolver.mjSOL_CG
        m.opt.cone, m.opt.impratio = mujoco.mjtCone.mjCONE_PYRAMIDAL, 1.0
        for n in ("left_wheel_vel", "right_wheel_vel"):
            a_ = m.actuator(n).id
            m.actuator_gear[a_][0] = 1.0
            m.actuator_gainprm[a_][0] = 80.0
            m.actuator_biasprm[a_][2] = -80.0
            m.actuator_ctrlrange[a_] = [-7.0, 7.0]
        jq = lambda j: m.jnt_qposadr[m.joint(j).id]
        d.qpos[jq("joint_lift")] = READY["lift"]
        d.qpos[jq("joint_wrist_pitch")] = READY["wrist_pitch"]
        d.qpos[jq("joint_gripper_slide")] = READY["gripper"]
        for k, v in READY.items():
            d.ctrl[m.actuator(k).id] = v
        mujoco.mj_forward(m, d)
        self._grip_act = m.actuator("gripper").id
        self._grip_q = jq("joint_gripper_slide")
        self._gc = m.body("link_grasp_center").id
        self._eqs = [m.equality("grasp" if i == 0 else f"grasp{i}").id for i in range(N_GRASP_EQ)]
        self._v0, self._nv = int(m.flex_vertadr[0]), int(m.flex_vertnum[0])
        self._vbody = m.flex_vertbodyid[self._v0:self._v0 + self._nv].copy()
        self._install_base_profile()
        self._closed = False  # latched "fingers closed" state (one grasp attempt per close)
        self._attached: list[int] = []
        self._tris = None
        self._dumps = 0
        self._dumped_initial = False
        self._out = out_dir()
        print(f"[fold sim] cloth vertices={self._nv}, grasp slots={len(self._eqs)}, out={self._out}", flush=True)

    def _install_base_profile(self):
        """translate_mobile_base like the real base controller: hold the start heading and
        slow down near the goal. The stock sim drives open loop at a constant 0.3 m/s, and the
        sim base yaws ~0.05 rad per metre driven, which turns into sideways drift of the arm."""
        bc = self.base_controller

        def translate_by(x_inc):
            pose = bc.get_base_pose()
            done = float(np.linalg.norm(pose[:2] - bc.start_pose[:2]))
            rem = abs(x_inc) - done
            if rem <= 0.0015:
                return bc._clear_command(is_stop_motion=True)
            yaw_err = (pose[2] - bc.start_pose[2] + np.pi) % (2 * np.pi) - np.pi
            v = np.sign(x_inc) * min(0.3, max(0.02, 2.5 * rem))
            bc._set_base_velocity(v, float(np.clip(-4.0 * yaw_err, -0.5, 0.5)))

        bc._base_translate_by = translate_by

    def push_command(self, command_status):
        # stretch_mujoco shares commands through a Manager dict that both processes
        # read-modify-write; a client write can resurrect an already-consumed relative base
        # move (trigger=True again), and the base then drives the distance twice. Absolute
        # joint targets are immune; drop exact repeats of relative base moves.
        last = getattr(self, "_last_base_cmd", {})
        for name, cmd in command_status.move_by.items():
            if cmd.trigger and cmd.actuator_name in (Actuators.base_translate.name, Actuators.base_rotate.name):
                prev = last.get(cmd.actuator_name)
                if prev is not None and prev[0] == cmd.pos and self.mjdata.time - prev[1] < 60.0:
                    cmd.trigger = False
                else:
                    last[cmd.actuator_name] = (cmd.pos, self.mjdata.time)
        self._last_base_cmd = last
        # The stock server writes its whole (stale) copy back after consuming triggers, which
        # silently drops any command the client wrote in between -> joints that "never reach"
        # their target. Instead: consume, then re-read and clear only what we consumed.
        consumed = [(kind, name, cmd.pos) for kind in ("move_to", "move_by")
                    for name, cmd in getattr(command_status, kind).items() if cmd.trigger]
        bv = command_status.base_velocity.trigger if command_status.base_velocity is not None else False
        kf = command_status.keyframe.trigger if command_status.keyframe is not None else False
        dp = self.data_proxies
        dp.set_command = lambda v: None
        try:
            super().push_command(command_status)
        finally:
            del dp.set_command
        if not (consumed or bv or kf):
            return
        fresh = dp.get_command()
        for kind, name, pos in consumed:
            c = getattr(fresh, kind).get(name)
            if c is not None and c.trigger and c.pos == pos:
                c.trigger = False
        if bv and fresh.base_velocity is not None:
            fresh.base_velocity.trigger = False
        if kf and fresh.keyframe is not None:
            fresh.keyframe.trigger = False
        dp.set_command(fresh)

    def _cloth_xyz(self):
        return self.mjdata.flexvert_xpos[self._v0:self._v0 + self._nv].copy()

    def _dump(self, name):
        xyz = self._cloth_xyz()
        threading.Thread(target=np.save, args=(self._out / name, xyz), daemon=True).start()

    def _ctrl_callback(self, model, data):
        super()._ctrl_callback(model, data)
        d = self.mjdata
        if not self._dumped_initial and d.time > 1.0:
            self._dumped_initial = True
            self._dump("cloth_00.npy")
        cmd = d.ctrl[self._grip_act]
        if self._closed and cmd > GRIP_SLIDE_OPEN_CMD:
            self._closed = False
            for e in self._eqs:
                d.eq_active[e] = 0
            if self._attached:
                print(f"[fold sim] release ({len(self._attached)} layers) t={d.time:.1f}", flush=True)
            self._attached = []
            self._dumps += 1
            self._dump(f"cloth_{self._dumps:02d}.npy")
        elif not self._closed and cmd < GRIP_SLIDE_CLOSED_CMD and d.qpos[self._grip_q] < 0.005:
            self._closed = True
            self._try_attach()
        if self._closed and self._attached:
            # Cloth between the fingers stops them short of the empty-close position (about
            # -0.012 slide), which is the signal the fold node's post-lift grasp check reads.
            d.ctrl[self._grip_act] = max(d.ctrl[self._grip_act], CLOTH_STOP_SLIDE)

    def _try_attach(self):
        """Pinch = the grasp centre is over cloth (inside a cloth triangle, within 3 cm in z).
        Testing triangles, not just the nearest vertex, matters: the sim mesh has ~2.8 cm
        edges, so a pinch in the middle of a triangle is ~1.6 cm from every vertex. One
        vertex per layer under the fingers is pinned (a real pinch catches all layers)."""
        m, d = self.mjmodel, self.mjdata
        g = d.xpos[self._gc]
        v = self._cloth_xyz()
        if self._tris is None:
            self._tris = np.load(self._out / "tris.npy")
        A, B, C = v[self._tris[:, 0]], v[self._tris[:, 1]], v[self._tris[:, 2]]
        e0, e1, ep = B[:, :2] - A[:, :2], C[:, :2] - A[:, :2], g[:2] - A[:, :2]
        den = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        b1 = (ep[:, 0] * e1[:, 1] - ep[:, 1] * e1[:, 0]) / den
        b2 = (e0[:, 0] * ep[:, 1] - e0[:, 1] * ep[:, 0]) / den
        tz = (A[:, 2] + B[:, 2] + C[:, 2]) / 3
        hit = (b1 >= -0.05) & (b2 >= -0.05) & (b1 + b2 <= 1.05) & (np.abs(tz - g[2]) < 0.03)
        dxy = np.linalg.norm(v[:, :2] - g[:2], axis=1)
        if not hit.any():
            print(f"[fold sim] pinch missed: grasp centre not over cloth (nearest vertex {100*dxy.min():.1f} cm)", flush=True)
            return
        chosen = []
        for t in np.argsort(np.where(hit, -tz, np.inf)):  # hit triangles, top layer first
            if not hit[t] or len(chosen) >= len(self._eqs):
                break
            if all(abs(tz[t] - v[j, 2]) > 0.005 for j in chosen):
                tri = self._tris[t]
                chosen.append(int(tri[np.argmin(dxy[tri])]))
        R = d.xmat[self._gc].reshape(3, 3)
        for e, vi in zip(self._eqs, chosen):
            b = int(self._vbody[vi])
            m.eq_obj1id[e] = self._gc
            m.eq_obj2id[e] = b
            m.eq_data[e, 0:3] = R.T @ (d.xpos[b] - g)
            m.eq_data[e, 3:6] = 0.0
            d.eq_active[e] = 1
        self._attached = chosen
        print(f"[fold sim] pinch: {len(chosen)} layer(s), nearest vertex {100*dxy[chosen[0]]:.1f} cm t={d.time:.1f}", flush=True)


class FoldServer(_FoldServer, MujocoServer):
    pass


class FoldServerPassive(_FoldServer, MujocoServerPassive):
    pass


class FoldSimulator(sms.StretchMujocoSimulator):
    """Drop-in for StretchMujocoSimulator inside the stock driver node."""

    def __init__(self, scene_xml_path=None, model=None, camera_hz=30, cameras_to_use=(), **kw):
        cams = [StretchCameras.cam_d435i_rgb, StretchCameras.cam_d435i_depth] if cameras_to_use else []
        super().__init__(scene_xml_path=str(scene_path()), model=None, camera_hz=camera_hz,
                         cameras_to_use=cams, **kw)

    def home(self):
        for k, v in READY.items():
            self.move_to(Actuators[k], v)
        self.wait_while_is_moving(Actuators.lift)

    def wait_while_is_moving(self, actuator, *a, **kw):
        # The stock trajectory server waits on the wheel actuators, which raises in
        # Actuators.get_position_relative(); wait on the base translation instead.
        if isinstance(actuator, str):
            actuator = Actuators[actuator]
        if actuator in (Actuators.left_wheel_vel, Actuators.right_wheel_vel):
            actuator = Actuators.base_translate
        return super().wait_while_is_moving(actuator, *a, **kw)

    def move_to(self, actuator, pos):
        if isinstance(actuator, str):
            actuator = Actuators[actuator]
        if actuator in (Actuators.base_translate, Actuators.base_rotate):
            return self.move_by(actuator, pos)
        return super().move_to(actuator, pos)


def _camera_info_matching_render(orig):
    def create_camera_info(camera_settings, frame_id, timestamp):
        msg = orig(camera_settings=camera_settings, frame_id=frame_id, timestamp=timestamp)
        f = (camera_settings.height / 2) / np.tan(np.radians(camera_settings.field_of_view_vertical_in_degrees) / 2)
        k = list(msg.k)
        k[0] = k[4] = float(f)
        msg.k = k
        p = list(msg.p)
        p[0] = p[5] = float(f)
        msg.p = p
        return msg
    return create_camera_info


def main():
    import argparse
    import sys

    from rclpy.utilities import remove_ros_args

    ap = argparse.ArgumentParser()
    ap.add_argument("--yaw", type=float, default=0.0, help="shirt yaw (deg)")
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--dy", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--friction", type=float, default=0.7)
    ap.add_argument("--table-friction", type=float, default=0.6, help="tabletop friction; a rubber mat is ~1.2")
    ap.add_argument("--table-z", type=float, default=None, help="tabletop height (m); default 0.74")
    ap.add_argument("--from-run", default=None,
                    help="recorded run dir: lay the shirt where that run's robot detected it (overrides --yaw/--dx/--dy/--scale)")
    a = ap.parse_args(remove_ros_args(sys.argv)[1:])
    shirt_kw = {"yaw": float(np.radians(a.yaw)),"center": (a.dx, -0.40 + a.dy), "scale": a.scale, "friction": a.friction}
    if a.from_run:
        from fold.runs import shirt_kw_from_run

        shirt_kw.update(shirt_kw_from_run(a.from_run))
        print(f"[fold sim] shirt from run {a.from_run}: {shirt_kw}", flush=True)
    build(shirt_kw, table_friction=a.table_friction, table_z=a.table_z)

    from stretch_mujoco_driver import stretch_mujoco_driver as drv

    sms.MujocoServer = FoldServer
    sms.MujocoServerPassive = FoldServerPassive
    drv.StretchMujocoSimulator = FoldSimulator
    drv.create_camera_info = _camera_info_matching_render(drv.create_camera_info)
    # The stock driver republishes the latest rendered frame on every timer tick with a fresh
    # stamp, so a frame rendered mid-motion can look "new". A real camera publishes each
    # frame once; do the same (skip frames whose render time has already been published).
    orig_pub = drv.StretchMujocoDriver.publish_camera_and_lidar

    def publish_new_frames_only(self, current_time=None):
        t = self.sim.pull_camera_data().time
        if t == getattr(self, "_last_frame_time", None):
            return
        self._last_frame_time = t
        return orig_pub(self, current_time=current_time)

    drv.StretchMujocoDriver.publish_camera_and_lidar = publish_new_frames_only
    drv.main()


if __name__ == "__main__":
    main()
