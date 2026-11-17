"""Emulated fingertip pinch for cloth on the Stretch SG3 gripper.

Why emulate: in MuJoCo a flex sheet cannot be held by fingertip friction alone. The pads
tunnel through the sheet and any "hold" is the cloth hooked over the pad (see
sim/pinch_study/aids_summary.md). The fold pipeline therefore uses a "magic grasp" that glues
the nearest vertex to the hand whenever the gripper closes, even if the fingers missed.

This module sits in between. The fingers really descend, press and close on the towel (pad/cloth
contact is switched on), and the grasp is only *granted* when the pinch is physically plausible:

  gate   all of: (1) the fingertips have closed to <= `max_gap`; (2) the cloth surface (a
         triangle, not just a vertex: the towel mesh is far coarser than the pad gap) lies under
         the closing point; (3) the pad tips are down at that surface (within `contact_tol`), not
         hovering above it; (4) pad-on-cloth friction `mu` beats cloth-on-table friction, so the
         closing pads drag the cloth into a fold instead of sliding over it.
         Closing on air, beside the towel, or above it gives nothing.
  hold   the cloth vertices under the pad footprint around the closing point (at least the
         nearest vertex of the triangle that was pinched) are tied to the gripper with point
         constraints at their current offsets.
  slip   a pinch is two friction interfaces, so it can carry at most  F_max = 2 * mu * F_grip.
         Every step the net force the gripper exerts on the held cloth is read from the
         constraint solver; while it exceeds F_max (over a short window) the most loaded vertex
         is let go, so an overloaded pinch peels and drops the towel.
  open   opening the fingers past `release_gap` releases everything.

`grip_force` and `mu` are the two numbers to measure on the real robot (squeeze force at the
SG3 pads, and towel-on-rubber friction). The defaults below are placeholders.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .robot import GRIP_CLOSED, GRIP_OPEN
from .scene import GROUP_CLOTH, TABLE_Z


@dataclass
class PinchEvent:
    t: float
    kind: str  # "pinch", "miss", "slip", "drop", "release"
    detail: dict = field(default_factory=dict)


class PinchGrasp:
    def __init__(self, bot, cloth, grip_force=5.0, mu=0.8, mu_table=None, max_gap=0.012, release_gap=0.03,
                 contact_tol=0.004, zone_margin=0.003, slip_window=0.02, support_clear=0.01,
                 pad_cloth_contact=True, jaw_len=None, bunch_depth=0.02):
        self.bot, self.cloth, self.m, self.d = bot, cloth, bot.m, bot.d
        self.grip_force, self.mu = float(grip_force), float(mu)
        self.max_gap, self.release_gap, self.contact_tol = max_gap, release_gap, contact_tol
        self.zone_margin, self.support_clear = zone_margin, support_clear
        m = self.m
        if mu_table is None:  # MuJoCo combines by max; use the cloth/table pair from the model
            mu_table = max(float(m.geom("table_top").friction[0]), float(m.flex_friction[cloth.fid][0]))
        self.mu_table = float(mu_table)
        self.tris = np.asarray(cloth.cloth.tris)
        self.radius = float(m.flex_radius[cloth.fid])
        self.last_check: dict = {}
        self.pads = []
        for side in ("left", "right"):
            b = m.body(f"rubber_tip_{side}").id
            g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
            self.pads.append(g[0])
        self.bunch_depth = bunch_depth  # cloth gathered between the jaws, across the closing axis
        if jaw_len is not None:
            # Wide jaws (LeRobot's large-surface jaws / Sean's bar fingertips): stretch each rubber
            # pad along its width axis, which lies along the edge being pinched. Shown in renders.
            for g in self.pads:
                m.geom_size[g][1] = jaw_len / 2
                m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
                m.geom_group[g] = 2
                m.geom_rgba[g] = (0.95, 0.55, 0.1, 1.0)
        self.jaw_len = 2 * float(m.geom_size[self.pads[0]][1])
        self._aff0 = {g: int(m.geom_conaffinity[g]) for g in self.pads}
        self.pad_cloth_contact = pad_cloth_contact
        self._set_pad_cloth(pad_cloth_contact)
        self.held: list[int] = []  # flex vertex indices currently pinched
        self.events: list[PinchEvent] = []
        self._load = deque(maxlen=max(1, int(slip_window / m.opt.timestep)))
        self.peak_load = 0.0
        self.armed = False  # only grant a pinch while a close is in progress
        self._contact_pending = False  # pad/cloth contact waits until the tips are clear
        prev = bot.on_step
        bot.on_step = lambda: (self.update(), prev())

    # ---------- geometry ----------
    @property
    def capacity(self):
        return 2.0 * self.mu * self.grip_force

    def _set_pad_cloth(self, on):
        for g in self.pads:
            self.m.geom_conaffinity[g] = self._aff0[g] | (GROUP_CLOTH if on else 0)

    def _pad(self, g):
        d = self.d
        R = d.geom_xmat[g].reshape(3, 3)
        return d.geom_xpos[g].copy(), R, self.m.geom_size[g]

    def tip_low(self):
        """Lowest world z of the two rubber pads."""
        return float(min(c[2] - np.abs(R[2]) @ s for c, R, s in map(self._pad, self.pads)))

    def frame(self):
        """Inner-face points of both pads, closing axis a (left->right), width axis w, and the gap."""
        (cL, RL, sL), (cR, RR, sR) = map(self._pad, self.pads)
        a = cR - cL
        a /= max(np.linalg.norm(a), 1e-9)
        # each pad's inner face is the box face whose normal points most toward the other pad
        fL = cL + sL[2] * np.sign(RL[:, 2] @ a) * RL[:, 2]
        fR = cR - sR[2] * np.sign(RR[:, 2] @ a) * RR[:, 2]
        w = RL[:, 1]
        return fL, fR, a, w, float((fR - fL) @ a)

    def gap(self):
        return self.frame()[4]

    def zone(self):
        """Mask of cloth vertices inside the pinch volume between the pads."""
        fL, fR, a, w, gap = self.frame()
        P = self.cloth.xyz
        s = (P - fL) @ a
        mid = 0.5 * (fL + fR)
        lat = np.abs((P - mid) @ w)
        z_lo = self.tip_low() - self.zone_margin
        z_hi = max(c[2] + np.abs(R[2]) @ sz for c, R, sz in map(self._pad, self.pads))
        half_w = self.m.geom_size[self.pads[0]][1]
        e = self.zone_margin
        return (s >= -e) & (s <= max(gap, 0.0) + e) & (lat <= half_w + e) & (P[:, 2] >= z_lo) & (P[:, 2] <= z_hi)

    def surface_at(self, p):
        """Top cloth triangle whose xy footprint contains p: (tri index, surface z) or (None, None)."""
        P = self.cloth.xyz
        A, B, C = P[self.tris[:, 0]], P[self.tris[:, 1]], P[self.tris[:, 2]]
        v0, v1, v2 = (B - A)[:, :2], (C - A)[:, :2], p[:2] - A[:, :2]
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        b = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        c = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        inside = (b >= 0) & (c >= 0) & (b + c <= 1)
        if not inside.any():
            return None, None
        z = (A[:, 2] + b * (B[:, 2] - A[:, 2]) + c * (C[:, 2] - A[:, 2]))
        k = int(np.flatnonzero(inside)[np.argmax(z[inside])])
        return k, float(z[k])

    # ---------- grasp logic ----------
    def try_pinch(self):
        if self.held:
            return True
        fL, fR, a, w, gap = self.frame()
        if gap > self.max_gap:
            return False
        mid = 0.5 * (fL + fR)
        # the pads are 4 cm wide: any cloth along the closing line across their width counts
        half_w = self.m.geom_size[self.pads[0]][1]
        tri = zs = None
        for off in sorted(np.linspace(-half_w, half_w, 9), key=abs):
            tri, zs = self.surface_at(mid + off * w)
            if tri is not None:
                mid = mid + off * w
                break
        tip = self.tip_low()
        # the sheet's top surface is zs + radius; the tips must be down at (or pressed into) it
        chk = {"gap_mm": round(1e3 * gap, 1), "on_cloth": tri is not None,
               "tip_above_cloth_mm": None if zs is None else round(1e3 * (tip - (zs + self.radius)), 1),
               "drags_cloth": self.mu > self.mu_table}
        self.last_check = chk
        if tri is None or tip - (zs + self.radius) > self.contact_tol or not chk["drags_cloth"]:
            return False
        # hold the vertices under the pad footprint around the closing point, nearest first
        P = self.cloth.xyz
        foot = ((np.abs((P - mid) @ w) <= half_w) & (np.abs((P - mid) @ a) <= self.bunch_depth)
                & (np.abs(P[:, 2] - zs) < 0.01))
        idx = np.flatnonzero(foot)
        if len(idx) == 0:
            tv = self.tris[tri]
            idx = tv[[int(np.argmin(np.linalg.norm(P[tv] - mid, axis=1)))]]
        idx = idx[np.argsort(np.linalg.norm(P[idx] - mid, axis=1))][:len(self.bot.grasp_eqs)]
        self.held = [int(i) for i in idx]
        self.bot.attach([int(self.cloth.bodies[i]) for i in self.held])
        self._set_pad_cloth(False)  # the constraint now models the pad contacts
        self._load.clear()
        self.events.append(PinchEvent(self.d.time, "pinch", {"verts": len(self.held), **chk}))
        return True

    def _eq_forces(self):
        """World-frame force each active grasp constraint applies, keyed by slot."""
        d = self.d
        out = {}
        for k, e in enumerate(self.bot.grasp_eqs[:len(self.held)]):
            rows = np.flatnonzero((d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:d.nefc] == e))
            if len(rows) == 3:
                out[k] = d.efc_force[rows].copy()
        return out

    def _drop_slot(self, k):
        """Release one held vertex; keep the remaining slots packed at the front."""
        keep = [v for j, v in enumerate(self.held) if j != k]
        self.bot.release()
        self.held = []
        if keep:
            self.held = keep
            self.bot.attach([int(self.cloth.bodies[i]) for i in keep])

    def update(self):
        if self._contact_pending and self.tip_low() > float(self.cloth.xyz[:, 2].max()) + 0.03:
            self._contact_pending = False
            self._set_pad_cloth(self.pad_cloth_contact)
        if self.armed:  # fingers still closing: only look for the pinch; the tips are still on
            if not self.held:  # the table, so constraint forces there are table reaction, not load
                self.try_pinch()
            return
        if not self.held:
            return
        fL, fR, a, _, gap = self.frame()
        if gap > self.release_gap:
            self.release("fingers opened")
            return
        if self.tip_low() < TABLE_Z + self.support_clear:
            # tips still on (or just off) the table: it pushes back on the pressed cloth, and that
            # normal force is carried by the table, not by pad friction
            self._load.clear()
            return
        f = self._eq_forces()
        if not f:
            return
        # force along the closing axis is taken by the pads' normals; friction must carry the rest
        F = sum(f.values())
        net = float(np.linalg.norm(F - (F @ a) * a))
        self._load.append(net)
        self.peak_load = max(self.peak_load, float(np.mean(self._load)))
        if len(self._load) == self._load.maxlen and min(self._load) > self.capacity:
            k = max(f, key=lambda j: np.linalg.norm(f[j] - (f[j] @ a) * a))
            self.events.append(PinchEvent(self.d.time, "slip", {"load_N": round(net, 2), "cap_N": round(self.capacity, 2),
                                                                "left": len(self.held) - 1}))
            self._drop_slot(k)
            self._load.clear()
            if not self.held:
                self.events.append(PinchEvent(self.d.time, "drop", {}))
                self._contact_pending = True

    def hanging_load(self):
        """Upward force the pinch is currently exerting on the held cloth [N]."""
        f = self._eq_forces()
        return float(-sum(f.values())[2]) if f else 0.0

    def release(self, why="release"):
        if self.held:
            self.bot.release()
            self.held = []
            self.events.append(PinchEvent(self.d.time, "release", {"why": why}))
            # Re-enabling contact while the opening jaws are still inside the gathered cloth makes
            # them snag and drag it; turn it back on once the tips are 3 cm above the cloth.
            self._contact_pending = True


def pinch_and_lift(bot, pg: PinchGrasp, xy, roll=0.0, lift_h=0.15, press=0.0, t_close=1.0, t_lift=1.5,
                   t_hold=2.0, shake=0.0, say=lambda s: None):
    """Top-down pinch at world xy: hover, descend until the pads touch the table, close while the
    lift keeps the fingertips pressed down (the SG3 tips swing up ~4 cm as they close), then lift
    `lift_h`, hold, and optionally shake sideways by +/-`shake` m to load the pinch.

    `roll` turns the closing axis (0 = fingers close along world x). Returns a result dict."""
    cloth = pg.cloth
    z_flat = cloth.xyz[:, 2].copy()
    pinched = pinch(bot, pg, xy, roll=roll, press=press, t_close=t_close, say=say)
    say(f"Lift {lift_h * 100:.0f} cm")
    p = bot.grasp_point()
    bot.move_to(np.r_[p[:2], p[2] + lift_h], duration=t_lift, settle=0.1, max_corrections=1)
    return _hold_and_report(bot, pg, z_flat, pinched, t_hold, shake, say)


def pinch(bot, pg: PinchGrasp, xy, roll=0.0, press=0.0, t_close=1.0, say=lambda s: None):
    """Hover over xy, descend until the pads touch the table, then close while the lift keeps the
    fingertips pressed down. Returns True if the gate granted a pinch."""
    m, d = bot.m, bot.d
    xy = np.asarray(xy, float)
    bot.move_joints(0.4, wrist_roll=roll)
    bot.gripper(False, duration=0.3)
    say("Reach above the pinch point")
    bot.move_to(np.r_[xy, TABLE_Z + 0.10], duration=1.4)
    # gc-to-fingertip offset with the hand open, so the descent stops with the pads on the table
    off = bot.grasp_point()[2] - pg.tip_low()
    say("Descend onto the towel")
    bot.move_to(np.r_[xy, TABLE_Z + off + 0.004], duration=0.8, settle=0.15, max_corrections=2)
    say("Close while pressing down")
    pg.armed = True
    n = int(t_close / m.opt.timestep)
    g0 = bot.target["gripper"]
    for i in range(1, n + 1):
        s = i / n
        s = s * s * (3 - 2 * s)
        bot.target["gripper"] = g0 + (GRIP_CLOSED - g0) * s
        if not pg.held:  # keep the tips on the table until the pinch is made
            err = (TABLE_Z + press) - pg.tip_low()
            bot.target["lift"] = float(np.clip(bot.target["lift"] + 0.03 * err, 0.0, 1.1))
        bot.step()
    bot.settle(0.15)
    pg.armed = False
    pinched = any(e.kind == "pinch" for e in pg.events)
    if not pinched:
        pg.events.append(PinchEvent(d.time, "miss", dict(pg.last_check)))
    say("Pinched" if pinched else "Missed: nothing between the fingertips")
    return pinched


def edge_fold(bot, pg: PinchGrasp, edge_xy, outward, fold_p0, fold_p1, inset=0.01, height_ratio=0.8,
              carry_time=4.0, overshoot=0.015, place_height=0.02, say=lambda s: None):
    """LeRobot-style edge grasp and fold-over, single arm.

    The jaws straddle the cloth edge at `edge_xy` (outward = unit normal pointing off the cloth):
    the closing axis is turned to lie along `outward`, the outer jaw lands on the table just
    past the edge and the inner jaw on the cloth, and closing gathers a strip of the edge
    (`pg.jaw_len` long) between them. The held edge is then carried on a gravity-fold arc
    (height peaks over the fold line p0-p1) to its mirror image and laid down.
    Returns (pinched, held_through_carry)."""
    edge_xy, outward = np.asarray(edge_xy, float), np.asarray(outward, float)
    outward = outward / np.linalg.norm(outward)
    # closing axis is world x at roll 0; turning the wrist roll rotates it about the vertical
    roll = float(np.arctan2(outward[1], outward[0]))
    roll = (roll + np.pi / 2) % np.pi - np.pi / 2  # the closing axis is a line, not a direction
    grasp_xy = edge_xy - inset * outward  # closing point just inside the edge
    pinched = pinch(bot, pg, grasp_xy, roll=roll, say=say)
    if not pinched:
        return False, False
    p = bot.grasp_point()
    p0, p1 = np.asarray(fold_p0, float), np.asarray(fold_p1, float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([-u[1], u[0]])
    dist = float((p[:2] - p0) @ nrm)
    goal = p[:2] - 2 * dist * nrm - overshoot * np.sign(dist) * nrm
    dv = abs(dist)
    say(f"Fold the edge over ({100 * 2 * dv:.0f} cm)")
    # Lay the held edge ON the cloth already at the goal (stack-aware), not at a fixed height:
    # pressing it into the layer below makes the two flex layers interpenetrate, and they spring
    # apart violently once the grasp lets go.
    P = pg.cloth.xyz
    held = np.array(pg.held)
    drop = float(p[2] - P[held, 2].min())  # hand height above its lowest held vertex
    near = np.linalg.norm(P[:, :2] - goal, axis=1) < 0.05
    near[held] = False
    stack_top = float(P[near, 2].max()) if near.any() else TABLE_Z
    z0 = float(p[2])
    # end the arc a little above the stack, then lower under force feedback (below)
    place_z = max(stack_top + 2 * pg.radius, TABLE_Z) + place_height + drop
    n_wp = 10
    for i in range(1, n_wp + 1):
        s = i / n_wp
        xy = p[:2] + s * (goal - p[:2])
        z = z0 + s * (place_z - z0) + height_ratio * dv * (1 - abs(1 - 2 * s))
        bot.move_to(np.r_[xy, z], duration=carry_time / n_wp, settle=0.0 if i < n_wp else 0.3,
                    max_corrections=0 if i < n_wp else 2)
    lower_until_supported(bot, pg, say=say)
    held = bool(pg.held)
    say("Release")
    bot.gripper(False, duration=0.4)
    pg.release("placed")
    q = bot.grasp_point()
    bot.move_to(np.r_[q[:2], q[2] + 0.08], duration=0.8, settle=0.3, max_corrections=0)
    bot.move_joints(0.4, wrist_roll=0.0)
    return True, held


def lower_until_supported(bot, pg: PinchGrasp, speed=0.02, frac=0.3, max_drop=0.05, say=lambda s: None):
    """Lower the held cloth until whatever is underneath carries most of its weight: the hanging
    load the pinch feels drops below `frac` of its value at the start. This is what the real
    robot does with the lift effort; here the load is read from the grasp constraints. Stopping
    on a fixed height instead presses held vertices into the layer below, and the overlapping
    flex layers spring apart violently when the grasp opens."""
    if not pg.held:
        return 0.0
    say("Lower until the cloth is supported")
    dt = bot.m.opt.timestep
    l0 = max(pg.hanging_load(), 1e-3)
    z_start = bot.target["lift"]
    while bot.target["lift"] > z_start - max_drop:
        bot.target["lift"] -= speed * dt
        bot.step()
        if pg.hanging_load() < frac * l0:
            break
    bot.settle(0.2)
    return float(z_start - bot.target["lift"])


def _hold_and_report(bot, pg, z_flat, pinched, t_hold, shake, say):
    cloth = pg.cloth
    d = bot.d
    say("Hold")
    bot.settle(t_hold)
    res_hold = _lift_stats(cloth, z_flat)
    if shake > 0:
        say(f"Shake +/-{shake * 100:.0f} cm")
        q = bot.grasp_point()
        for sgn in (1, -1, 1, -1, 0):  # along y: the telescoping arm is the fast axis
            bot.move_to(np.r_[q[0], q[1] + sgn * shake, q[2]], duration=0.3, settle=0.0, max_corrections=0)
        bot.settle(1.0)
    res_end = _lift_stats(cloth, z_flat)
    out = {
        "pinched": pinched,
        "verts_pinched": max((e.detail.get("verts", 0) for e in pg.events if e.kind == "pinch"), default=0),
        "held_after_hold": res_hold["held"],
        "held_at_end": res_end["held"] and bool(pg.held),
        "frac_lifted_hold": res_hold["frac"],
        "frac_lifted_end": res_end["frac"],
        "max_height_cm": res_end["max_cm"],
        "verts_still_held": len(pg.held),
        "capacity_N": round(pg.capacity, 2),
        "peak_load_N": round(pg.peak_load, 2),
        "events": [(round(e.t, 3), e.kind, e.detail) for e in pg.events],
    }
    return out


def _lift_stats(cloth, z_flat):
    z = cloth.xyz[:, 2]
    return {"frac": round(float(np.mean(z - z_flat > 0.03)), 3),
            "max_cm": round(100 * float(z.max() - TABLE_Z), 1),
            "held": bool(z.max() > TABLE_Z + 0.06)}
