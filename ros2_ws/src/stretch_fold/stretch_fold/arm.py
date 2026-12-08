"""Gantry model of the arm: grasp-centre moves (base x, extension, lift) at a wrist pitch."""

from __future__ import annotations

import math
import time

import numpy as np

from stretch_fold import robot_model as RM
from stretch_fold.errors import Contact, MotionError, Unreachable


PITCH_DOWN = -1.57  # wrist pitch pointing straight down
TURN_DOWN_Z = 0.16  # m above the surface: lowest grasp-centre height for turning the wrist back down
# The one reach model (reachable, FoldTask.spans): wrist extension in [EXT_MIN, ext_max], planned
# REACH_MARGIN inside both ends; the lift within its range at the real height. Moves (move_to,
# glide_plan) refuse a point past the limits themselves (Unreachable) instead of clipping to them.
EXT_MIN = 0.045  # m: retracting below this the arm's contact detection trips (seen at 4.5 cm, driver.RETRACT_OK)
REACH_MARGIN = 0.03  # m inside the extension limits for planning, CheckReach and the place point


class ArmMixin:
    """Gantry moves of link_grasp_center in the plan frame, closed loop on TF (StretchIO)."""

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
            lift = self.clear_lift_at(self.joint("wrist_extension"))
            if lift is not None:  # and clear of the base, with the arm pulled in over it
                self._raise_clear(lift)
        self.turn_wrist(pitch)

    TURN_DOWN_Z = TURN_DOWN_Z

    def turn_wrist(self, pitch):
        """Turn the wrist to `pitch` where it is and measure the gantry offset there. The caller
        keeps the gripper clear of the surface: from pointing down to -1.05 the grasp centre moves
        ~13 cm out and ~12 cm up, and back again the other way."""
        self.send({"joint_wrist_pitch": pitch, "joint_wrist_yaw": 0.0, "joint_wrist_roll": self.roll}, duration=1.5)
        self.pitch = pitch
        self.calibrate()
        self.ev("wrist_pitch", pitch=pitch, off=self.offs[pitch])

    ext_past_base = None  # arm extension past which the gripper is clear of the base's side (measure_base_clear_lift)

    def clear_lift_at(self, ext):
        """The lift a wrist turn needs at arm extension ext: clear_lift with the gripper over the
        base, None (turn where it is) once the arm is out past the base (ext_past_base)."""
        if self.ext_past_base is not None and ext >= self.ext_past_base:
            return None
        return self.clear_lift

    def past_base(self):
        try:
            return self.clear_lift is not None and self.clear_lift_at(self.joint("wrist_extension")) is None
        except MotionError:
            return False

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
        """Lowest lift allowed (the same at every wrist pitch)."""
        return self.lift_range[0]

    def reachable(self, p, pitch=None):
        """Plan-frame point p (at its real height) in reach at `pitch`: extension REACH_MARGIN inside
        [EXT_MIN, ext_max], lift within its range."""
        _, ext, lift = self.ik(p, pitch)
        return (EXT_MIN + REACH_MARGIN <= ext <= self.ext_max - REACH_MARGIN) and \
            (self.lift_lo(pitch) <= lift <= self.lift_range[1])

    def _check_limits(self, what, p, ext, lift):
        """Unreachable if a move needs the arm or lift past its limits (no clipping)."""
        lo, hi = self.lift_lo(), self.lift_range[1]
        if not (EXT_MIN - 1e-3 <= ext <= self.ext_max + 1e-3) or not (lo - 1e-3 <= lift <= hi + 1e-3):
            raise Unreachable(f"{what} {np.round(p, 3)} needs extension {ext:.3f} (limits {EXT_MIN:.3f}-{self.ext_max:.3f})"
                              f" / lift {lift:.3f} ({lo:.3f}-{hi:.3f}) at wrist pitch {self.pitch:.2f}")

    def move_to(self, p, order="auto", tol=0.008, max_corrections=1):
        """Gantry move of link_grasp_center to p (plan frame) at the current wrist pitch, closed
        loop on TF.

        Base drive -> x (base heading), arm extension -> -y (base frame), lift -> z.
        Explicit waypoints: going up = lift first, then translate; going down = translate,
        then lower. With the arm pulled in the base drives first, at BASE_SPEED_STOWED (0.15 m/s,
        not 0.08 with the arm out). Then up to `max_corrections` corrections on the measured grasp
        point: 8 mm is well inside what the head camera places the cloth to (~2 cm), and each
        correction is a goal or two of dead time.
        """
        p = np.asarray(p, float)
        dx, ext, lift = self.ik(p)
        self._check_limits("target", p, ext, lift)
        ext, lift = float(ext), float(lift)
        arm = {"wrist_extension": ext, "joint_wrist_pitch": self.pitch, "joint_wrist_yaw": 0.0, "joint_wrist_roll": self.roll}
        dur = 1.0 + 2.0 * float(np.linalg.norm(p - self.grasp_point()))
        going_up = lift > self.joint("joint_lift") + 0.005
        # Joints already where they go get no goal (each goal costs ~0.6 s of dead time).
        arm = arm if not self._at(arm) else {}
        lifts = {"joint_lift": lift} if not self._at({"joint_lift": lift}) else {}
        send = lambda j: j and self.send(j, duration=dur)
        base_first = abs(dx) > 0.05 and self.joint("wrist_extension") <= self.STOWED_EXT
        if order == "together":
            if base_first:
                self.move_base_by(dx)
            send({**arm, **lifts})
            if not base_first:
                self.move_base_by(dx)
        elif going_up:
            send(lifts)
            if base_first:
                self.move_base_by(dx)
            send(arm)
            if not base_first:
                self.move_base_by(dx)
        else:
            if base_first:
                self.move_base_by(dx)
            send(arm)
            if not base_first:
                self.move_base_by(dx)
            send(lifts)
        for _ in range(max_corrections):
            e = p - self.grasp_point()
            if np.linalg.norm(e) < tol:
                break
            self.calibrate()
            dx, ext, lift = self.ik(p)
            self._check_limits("target", p, ext, lift)
            fix = {k: float(v) for k, v in (("wrist_extension", ext), ("joint_lift", lift)) if not self._at({k: v})}
            if fix:
                self.send(fix, duration=1.0)
            self.move_base_by(dx)
        return float(np.linalg.norm(p - self.grasp_point()))

    def _at(self, joints, tol=0.003, tol_rad=0.02):
        """Are these joints already at these positions (m / rad)?"""
        try:
            return all(abs(self.joint(k) - v) <= (tol if k in ("wrist_extension", "joint_lift") else tol_rad)
                       for k, v in joints.items())
        except (MotionError, KeyError):
            return False

    CARRY_SPEED = 0.08  # m/s: grasp-centre speed of a glide (smooth carry)

    GLIDE_MAX_S = 6.0  # s per glide goal, under stretch_driver's 10 s goal timeout

    GLIDE_MIN_SPEED = 0.005  # driver speeds below this are left out (the joint barely moves)

    def glide_plan(self, p):
        """Joint goals for one straight move of the grasp centre to p: arm, lift and base together.
        [(joints, speed, seconds, base dx)], one per segment of at most GLIDE_MAX_S. Each joint's
        speed is its share of the move, so all of them start and stop together."""
        p = np.asarray(p, float)
        dx, ext, lift = self.ik(p)
        self._check_limits("glide target", p, ext, lift)
        ext, lift = float(ext), float(lift)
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

    SLOW_ZONE = 0.03  # m: a guarded descent (allow_contact) covers its last few cm slowly ...

    SLOW_SPEED = 0.02  # m/s: ... so the driver's contact detection stops the lift before it presses hard

    DROP_SPEED = 0.15  # m/s: long lift moves toward the floor (the drop to a low look)

    def lower_to(self, z, tol=0.003, allow_contact=False, slow_zone=None):
        """Vertical move with the lift only. xy corrections happen at hover height, never with
        the fingertips on the table (dragging them there yaws and shoves the base).

        Returns "reached", "limit" (stopped at the lowest lift allowed) or
        "contact". allow_contact=True (grasp and place descents): a lift contact on the way down
        means the fingertips (or the carriage, on something at the foot of the mast) are on the
        surface, which is as low as the pinch can go, so stop there instead of failing. Such a
        descent goes at normal speed to slow_zone (SLOW_ZONE) above z, then the rest at SLOW_SPEED."""
        slow_zone = self.SLOW_ZONE if slow_zone is None else slow_zone
        slow = allow_contact and slow_zone > 0
        # A short descent (from hover) goes slow all the way: one goal instead of two.
        if slow and float(self.grasp_point()[2]) - z > 2 * slow_zone + tol:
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

    CLEAR_LIFT_START = 0.50  # lift for the first wrist turn, before base_clear_lift is measured (~0.35)

    def work_pose(self):
        """Wrist down, lift high enough to turn it: the top of the mast, or clear_lift on the floor
        (CalibrateReach sets CLEAR_LIFT_START first: three chunked raises to the top were ~5 s)."""
        lift = 0.98 if self.clear_lift is None else self.clear_lift
        self._raise_clear(lift)
        self.send({"joint_lift": max(lift, self.joint("joint_lift")), "joint_wrist_pitch": PITCH_DOWN,
                   "joint_wrist_yaw": 0.0, "joint_wrist_roll": self.roll,
                   "joint_head_pan": -1.57, "joint_head_tilt": -0.9}, duration=1.5)
        self.pitch = PITCH_DOWN
        self.calibrate()

    # ---- jaw direction (wrist roll)
    # Wrist yaw stays 0 (the gantry model assumes it), so with roll 0 the jaws close along a fixed
    # direction in the base frame and follow the base heading: after the drive around the shirt the
    # hem grasps closed along the edge. The roll turns them instead: pointing down, its axis is
    # vertical through the grasp centre, so the gantry offsets do not change (measure_jaw checks).
    roll = 0.0  # wrist roll every wrist goal sends; 0 around looks (aim_head, after_look)

    jaw0 = None  # jaw closing direction at roll 0 in the base frame (rad, measure_jaw); None: roll stays 0

    roll_sign = 1.0  # +1: a positive roll turns the jaws counter-clockwise seen from above

    jaw_roll_max_forward = math.radians(20.0)  # |roll| limit at a forward wrist pitch (see roll_jaws)

    JAW_FRAMES = (("link_gripper_fingertip_left", "link_gripper_fingertip_right"),
                  ("link_gripper_finger_left", "link_gripper_finger_right"))

    ROLL_CENTRE_TOL = 0.005  # m: the grasp centre may move this much as the wrist rolls

    def set_roll(self, roll):
        self.send({"joint_wrist_roll": float(roll)}, duration=1.0)
        self.roll = float(roll)

    def _jaw_angle(self):
        """Direction (base frame, rad) from the left to the right finger, or None without TF."""
        for left, right in self.JAW_FRAMES:
            try:
                d = self.lookup(self.base_frame, right)[1] - self.lookup(self.base_frame, left)[1]
            except Exception:  # noqa: BLE001  (a link not in TF: try the next pair)
                continue
            return math.atan2(d[1], d[0])
        return None

    def measure_jaw(self):
        """Start-up check, wrist pointing down with the lift high: roll to 0 and +-90 deg and read
        the fingers from TF. Sets jaw0 and roll_sign, or leaves jaw0 None (roll stays 0, as before)
        when TF has no fingers, the jaws do not turn 90 deg, or the grasp centre moves more than
        ROLL_CENTRE_TOL (then rolling would move the grasp; there is no yaw fallback)."""
        self.jaw0 = None
        wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
        centre = lambda: self.lookup(self.base_frame, self.grasp_frame)[1]
        self.set_roll(0.0)
        a0, c0 = self._jaw_angle(), centre()
        seen = {}
        if a0 is not None:
            for r in (math.pi / 2, -math.pi / 2):
                self.set_roll(r)
                seen[r] = (self._jaw_angle(), centre())
            self.set_roll(0.0)
        if a0 is None or any(a is None for a, _ in seen.values()):
            self.log.warn("no finger frames in TF: the jaws keep roll 0 (they close along the base heading)")
            self.ev("jaw_roll_check", ok=False, why="no finger frames")
            return None
        turn = {r: wrap(a - a0) for r, (a, _) in seen.items()}
        moved = max(float(np.linalg.norm(c - c0)) for _, c in seen.values())
        sign = 1.0 if turn[math.pi / 2] > 0 else -1.0
        ok = moved <= self.ROLL_CENTRE_TOL and all(abs(abs(t) - math.pi / 2) < 0.35 for t in turn.values()) \
            and turn[math.pi / 2] * turn[-math.pi / 2] < 0
        self.ev("jaw_roll_check", ok=ok, jaw0=a0, sign=sign, turn=turn, centre_moved=moved)
        if not ok:
            self.log.warn(f"wrist roll check failed (jaws turned {math.degrees(turn[math.pi / 2]):+.0f} / "
                          f"{math.degrees(turn[-math.pi / 2]):+.0f} deg for +-90, grasp centre moved "
                          f"{1000 * moved:.0f} mm): the jaws keep roll 0")
            return None
        self.jaw0, self.roll_sign = a0, sign
        self.log.info(f"wrist roll: jaws close along {math.degrees(a0):+.0f} deg (base frame) at roll 0, "
                      f"roll sign {sign:+.0f}, grasp centre moves {1000 * moved:.1f} mm")
        return a0

    def jaw_roll(self, close_dir, yaw=None):
        """Wrist roll (rad, in (-90, 90] deg: the jaws are symmetric) that closes them along
        close_dir (plan frame) with the base at heading yaw (default: where it is). 0 unmeasured."""
        if self.jaw0 is None or close_dir is None:
            return 0.0
        yaw = float(self.base_xy_yaw()[2]) if yaw is None else yaw
        want = math.atan2(close_dir[1], close_dir[0]) - yaw  # base frame
        r = self.roll_sign * (want - self.jaw0)
        return -((math.pi / 2 - r) % math.pi - math.pi / 2)

    def roll_jaws(self, close_dir):
        """Roll the jaws across the edge before a descent (jaw_roll). At a forward wrist pitch the
        gripper axis is ~30 deg off vertical: rolled 90 deg, one open fingertip hangs ~5 cm below the
        other, touches first and stops the guarded descent there. So |roll| is limited to
        jaw_roll_max_forward there, and the shortfall logged. Returns the roll sent."""
        r = self.jaw_roll(close_dir)
        if abs(self.pitch - PITCH_DOWN) > 0.05 and abs(r) > self.jaw_roll_max_forward:
            lim = math.copysign(self.jaw_roll_max_forward, r)
            self.log.warn(f"jaw roll {math.degrees(r):+.0f} deg limited to {math.degrees(lim):+.0f} at wrist pitch "
                          f"{self.pitch:.2f}: the jaws close {math.degrees(abs(r - lim)):.0f} deg off across the edge")
            self.ev("jaw_roll_limited", want=r, sent=lim, pitch=self.pitch)
            r = lim
        if abs(r - self.roll) > 0.01:
            self.set_roll(r)
        return r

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
        self.ext_past_base = float(np.clip(RM.ext_clear(base, np.vstack(pts), self.joint("wrist_extension"), margin),
                                           0.0, self.ext_max))
        self.log.info(f"base clearance: base top {base_top:.3f} m, gripper {drop:.3f} m below the lift pointing down "
                      f"-> turn the wrist down at lift >= {lift:.3f} (margin {margin:.3f}), or anywhere with the "
                      f"arm out past {self.ext_past_base:.3f}")
        self.ev("base_clear_lift", lift=lift, base_top=base_top, drop=drop, margin=margin, ext_past_base=self.ext_past_base)
        return lift
