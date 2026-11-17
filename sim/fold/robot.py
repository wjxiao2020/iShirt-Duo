"""Stretch control for table-top work in raw MuJoCo.

Top-down IK: with the wrist pitched straight down (-pi/2) and yaw 0, the grasp
centre is a pure translation of (base_x, arm extension, lift), so Stretch behaves
like a Cartesian gantry:  x <- base drive, y <- telescope, z <- lift.
The offsets are measured from the model at start-up rather than hard-coded.
"""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

WHEEL_R = 0.1016 / 2
WHEEL_SEP = 0.3153
PITCH_DOWN = -1.57
GRIP_OPEN, GRIP_CLOSED = 0.04, -0.02


def _id(m, kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    if i < 0:
        raise KeyError(name)
    return i


class Stretch:
    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, on_step: Callable[[], None] | None = None):
        self.m, self.d = m, d
        self.on_step = on_step or (lambda: None)
        J, A, B = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_BODY
        self.act = {n: _id(m, A, n) for n in
                    ["left_wheel_vel", "right_wheel_vel", "lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll", "gripper", "head_pan", "head_tilt"]}
        self.qadr = {n: m.jnt_qposadr[_id(m, J, n)] for n in
                     ["joint_lift", "joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3",
                      "joint_wrist_yaw", "joint_wrist_pitch", "joint_wrist_roll", "joint_gripper_slide"]}
        self.base = _id(m, B, "base_link")
        self.gc = _id(m, B, "link_grasp_center")
        self.base_qadr = m.jnt_qposadr[m.body_jntadr[self.base]]  # free joint of the base
        self.grasp_eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp")
        self.grasp_eqs = [e for e in [self.grasp_eq] + [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{i}")
                                                       for i in range(1, 16)] if e >= 0]
        self.grasped: int | None = None
        self.target = {"lift": 0.9, "arm": 0.0, "wrist_yaw": 0.0, "wrist_pitch": PITCH_DOWN, "wrist_roll": 0.0,
                       "gripper": GRIP_OPEN, "head_pan": -1.57, "head_tilt": -0.9}
        self.base_x_target = 0.0
        self._retune_wheels()
        self._calibrate()
        self.ready_pose()

    def _retune_wheels(self):
        """stretch_mujoco's wheel actuators (gear 3, kv 20) plus wheel frictionloss=35 cap the
        sim base at ~0.09 m/s, a third of the real Stretch 3. Make ctrl = wheel rad/s."""
        for n in ("left_wheel_vel", "right_wheel_vel"):
            a = self.act[n]
            self.m.actuator_gear[a][0] = 1.0
            self.m.actuator_gainprm[a][0] = 80.0
            self.m.actuator_biasprm[a][2] = -80.0
            self.m.actuator_ctrlrange[a] = [-7.0, 7.0]

    def ready_pose(self, lift=0.95):
        """Start with the lift above the tabletop (the base sits partly under the table's
        overhang, so starting low would trap the arm beneath it)."""
        d = self.d
        d.qpos[self.qadr["joint_lift"]] = lift
        d.qpos[self.qadr["joint_wrist_pitch"]] = PITCH_DOWN
        d.qpos[self.qadr["joint_gripper_slide"]] = GRIP_OPEN
        self.target["lift"] = lift
        mujoco.mj_forward(self.m, d)

    # ---------- kinematics ----------
    def _calibrate(self):
        """Measure grasp-centre offset from base for the top-down wrist pose."""
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.m.qpos0
        d.qpos[self.qadr["joint_lift"]] = 0.8
        d.qpos[self.qadr["joint_wrist_pitch"]] = PITCH_DOWN
        mujoco.mj_forward(self.m, d)
        base = d.xpos[self.base]
        self.off = d.xpos[self.gc] - base - np.array([0, 0, 0.8])  # gc = base + off + (0, -ext, lift)

    def base_pose(self):
        q = self.d.qpos[self.base_qadr: self.base_qadr + 7]
        w, x, y, z = q[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return q[0], q[1], yaw

    def ik(self, p):
        """World point -> (base_x, ext, lift) for a top-down grasp. Uses current base y."""
        _, by, _ = self.base_pose()
        base_x = p[0] - self.off[0]
        ext = (by + self.off[1]) - p[1]
        lift = p[2] - self.off[2]
        return base_x, ext, lift

    def reachable(self, p, margin=0.0):
        _, ext, lift = self.ik(p)
        return -margin <= ext <= 0.52 + margin and 0.0 <= lift <= 1.1

    def grasp_point(self):
        return self.d.xpos[self.gc].copy()

    # ---------- low-level stepping ----------
    def _base_control(self):
        # P on base x (tuned by step response: <1 mm error, no overshoot, ~1-2 s settle).
        x, y, yaw = self.base_pose()
        ex = self.base_x_target - x
        v = np.clip(6.0 * ex, -0.3, 0.3)
        w = np.clip(-4.0 * yaw, -0.5, 0.5)
        wl = (v - w * WHEEL_SEP / 2) / WHEEL_R
        wr = (v + w * WHEEL_SEP / 2) / WHEEL_R
        self.d.ctrl[self.act["left_wheel_vel"]] = wl
        self.d.ctrl[self.act["right_wheel_vel"]] = wr

    def step(self, n=1):
        for _ in range(n):
            for k, v in self.target.items():
                self.d.ctrl[self.act[k]] = v
            self._base_control()
            mujoco.mj_step(self.m, self.d)
            self.on_step()

    def settle(self, t=0.5):
        self.step(int(t / self.m.opt.timestep))

    # ---------- motions ----------
    def move_joints(self, duration=1.0, base_x=None, **targets):
        """Min-jerk interpolate actuator targets (and base x) over `duration` seconds."""
        start = {k: self.target[k] for k in targets}
        bx0 = self.base_x_target
        n = max(1, int(duration / self.m.opt.timestep))
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s**3 - 15 * s**4 + 6 * s**5
            for k, v in targets.items():
                self.target[k] = start[k] + (v - start[k]) * s
            if base_x is not None:
                self.base_x_target = bx0 + (base_x - bx0) * s
            self.step()

    def move_to(self, p, duration=1.5, settle=0.3, tol=0.004, max_corrections=6):
        """Move the grasp centre to world point p (top-down).

        Open-loop min-jerk move, then a few closed-loop corrections on the measured grasp
        point (compensates lift sag under load and base wheel friction). On the real robot
        the same role is played by stretch_body's joint controllers + base odometry.
        """
        p = np.asarray(p, float)
        bx, ext, lift = self.ik(p)
        ext = float(np.clip(ext, 0.0, 0.52))
        lift = float(np.clip(lift, 0.0, 1.1))
        self.move_joints(duration, base_x=bx, arm=ext, lift=lift, wrist_pitch=PITCH_DOWN, wrist_yaw=0.0)
        self.settle(settle)
        for _ in range(max_corrections):
            e = p - self.grasp_point()
            if np.linalg.norm(e) < tol:
                break
            self.base_x_target += e[0]
            self.target["arm"] = float(np.clip(self.target["arm"] - e[1], 0.0, 0.52))
            self.target["lift"] = float(np.clip(self.target["lift"] + e[2], 0.0, 1.1))
            self.settle(0.25)
        return float(np.linalg.norm(self.grasp_point() - p))

    def gripper(self, closed: bool, duration=0.5):
        self.move_joints(duration, gripper=GRIP_CLOSED if closed else GRIP_OPEN)

    # ---------- cloth "magic" grasp (point constraint to a flex vertex body) ----------
    def attach(self, body_id):
        """Hold one vertex body, or a list of them (one per cloth layer under the fingers)."""
        m, d = self.m, self.d
        ids = [body_id] if np.isscalar(body_id) else list(body_id)
        for e, bid in zip(self.grasp_eqs, ids):
            m.eq_obj1id[e] = self.gc
            m.eq_obj2id[e] = bid
            # connect semantics: anchor1 (in body1) must coincide with anchor2 (in body2).
            # Put the offset on body1's side so the vertex is held where it currently is
            # (vertex bodies have no rotation DOF, so their frame is world-aligned).
            R = d.xmat[self.gc].reshape(3, 3)
            m.eq_data[e, 0:3] = R.T @ (d.xpos[bid] - d.xpos[self.gc])
            m.eq_data[e, 3:6] = 0.0
            d.eq_active[e] = 1
        self.grasped = ids[0]

    def release(self):
        for e in self.grasp_eqs:
            self.d.eq_active[e] = 0
        self.grasped = None
