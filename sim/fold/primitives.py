"""Cloth manipulation primitives built on the Stretch controller.

The grasp is a point constraint between the grasp centre and one cloth vertex
("magic grasp"), the standard way to grasp cloth in MuJoCo: a 3.2.6 flex slips out of
friction grasps (see mujoco issue #1480). It models "the pinch succeeded" so planning and
motion can be developed in sim; the pinch itself has to be tuned on the real robot.
"""

from __future__ import annotations

import numpy as np

from .scene import TABLE_Z


class ClothHandle:
    def __init__(self, m, d, cloth):
        self.m, self.d, self.cloth = m, d, cloth
        self.fid = m.flex(cloth.name).id if hasattr(m, "flex") else 0
        self.v0 = m.flex_vertadr[self.fid]
        self.nv = m.flex_vertnum[self.fid]
        self.bodies = m.flex_vertbodyid[self.v0: self.v0 + self.nv]

    @property
    def xyz(self):
        return self.d.flexvert_xpos[self.v0: self.v0 + self.nv]

    @property
    def xy(self):
        return self.xyz[:, :2].copy()

    def landmark(self, name):
        return self.xyz[self.cloth.landmarks[name]].copy()

    def nearest(self, p):
        return int(np.argmin(np.linalg.norm(self.xyz[:, :2] - np.asarray(p)[:2], axis=1)))


def layers_under(cloth, vidx, g, radius=0.012, dz=0.003, max_layers=4):
    """Vertices of other cloth layers within `radius` (xy) of the grasp point: nearest first,
    each at least `dz` above/below every vertex already chosen."""
    xyz = cloth.xyz
    r = np.linalg.norm(xyz[:, :2] - g[:2], axis=1)
    chosen = [vidx]
    for i in np.argsort(r):
        if r[i] > radius or len(chosen) >= max_layers:
            break
        if all(abs(xyz[i, 2] - xyz[j, 2]) > dz for j in chosen):
            chosen.append(int(i))
    return chosen[1:]


def bar_vertices(cloth, vidx, travel, width, depth, dz=0.004):
    """Vertices of the grasped vertex's layer under bar jaws centred on it, long axis
    perpendicular to the carry direction (i.e. parallel to the fold line). Nearest first."""
    xyz = cloth.xyz
    c = xyz[vidx]
    t = np.asarray(travel, float) / max(float(np.linalg.norm(travel)), 1e-9)
    u = np.array([-t[1], t[0]])
    rel = xyz[:, :2] - c[:2]
    a, b = rel @ u, rel @ t
    ok = (np.abs(a) <= width / 2) & (np.abs(b) <= depth) & (np.abs(xyz[:, 2] - c[2]) < dz)
    ok[vidx] = False
    idx = np.flatnonzero(ok)
    return [int(i) for i in idx[np.argsort(np.abs(a[idx]))]]


def pick_place(bot, cloth: ClothHandle, vidx: int, target_xy, lift_frac=0.5, overshoot=0.02,
               place_height=0.025, say=lambda s: None, label="", by_identity=False, stack_aware=False,
               all_layers=False, bar_width=0.0, bar_depth=0.015, traj="flat", height_ratio=1.0, carry_time=4.0):
    """Grasp vertex `vidx`, carry it along a lifted arc and drop it at target_xy.

    by_identity=False grasps whichever vertex ends up under the fingers (top layer);
    True grasps `vidx` itself even if another layer lies on top.
    all_layers=True also holds one vertex of every other layer under the fingers (a pinch at
    the edge of a folded stack catches all of it); False holds a single vertex.
    bar_width > 0 models wide bar fingertips (jaws `bar_width` long, `bar_depth` deep) turned by the
    wrist to lie parallel to the fold line: every vertex of the grasped layer under the jaws is held.
    traj: "flat"  lift to lift_frac*dist early, carry flat, lower at the goal (the original motion);
          "gfold" gravity-based folding path (van den Berg et al. 2010): height above the start
                  rises with distance travelled, peaks height_ratio*d over the fold line (d = grasp
                  distance from the line) and comes back down at the mirror point, so the flap
                  hangs from the gripper and its crease tracks the fold line;
          "rpath" same rise to the top of the fold line, then a circular arc of radius d down to
                  the mirror point (Petrik et al. 2019), which keeps the flap extended longer.
    carry_time: seconds for the whole carry in gfold/rpath (slow folds land better).
    """
    p = cloth.xyz[vidx].copy()
    target_xy = np.asarray(target_xy, float)
    travel = target_xy - p[:2]
    dist = float(np.linalg.norm(travel))
    # Place a little past the target: released cloth springs back toward where it came from.
    goal = target_xy + overshoot * travel / max(dist, 1e-6)
    hover = TABLE_Z + 0.10
    say(f"{label}: reach above grasp point")
    bot.move_to(np.r_[p[:2], hover], duration=1.6)
    say(f"{label}: descend and pinch")
    p = cloth.xyz[vidx].copy()
    bot.move_to(np.r_[p[:2], p[2] + 0.012], duration=1.0, settle=0.2)
    bot.gripper(True, duration=0.4)
    # Grasp whatever vertex is actually under the fingers, and only if it is close.
    g = bot.grasp_point()
    if not by_identity:
        vidx = cloth.nearest(g)
    gap = float(np.linalg.norm(cloth.xyz[vidx][:2] - g[:2]))
    if gap > 0.02:
        raise RuntimeError(f"{label}: nothing to grasp ({gap*100:.1f} cm from nearest cloth vertex)")
    held = [vidx]
    if bar_width > 0:
        held += bar_vertices(cloth, vidx, travel, bar_width, bar_depth)
    if all_layers:
        held += layers_under(cloth, vidx, g)
    held = list(dict.fromkeys(held))
    bot.attach([int(cloth.bodies[i]) for i in held])
    say(f"{label}: lift and carry ({dist*100:.0f} cm)")
    lift_h = TABLE_Z + max(0.06, lift_frac * dist)
    mid = p[:2] + 0.5 * (goal - p[:2])
    if traj == "flat":
        bot.move_to(np.r_[p[:2] + 0.15 * (goal - p[:2]), lift_h], duration=1.2, settle=0.1, max_corrections=1)
        bot.move_to(np.r_[mid, lift_h], duration=1.4, settle=0.1, max_corrections=1)
    # Release height: above whatever is already stacked at the goal (on the real robot: the
    # depth camera, or lowering until the lift effort rises). A fixed height pushes the
    # grasped point into earlier folds and drags the stack.
    near = np.linalg.norm(cloth.xyz[:, :2] - goal, axis=1) < 0.05
    near[vidx] = False
    stack_top = float(cloth.xyz[near, 2].max()) if near.any() else TABLE_Z
    if stack_aware:
        place_z = max(TABLE_Z + place_height, stack_top + 0.012)
    else:
        place_z = TABLE_Z + place_height
    if traj in ("gfold", "rpath"):
        z0 = float(p[2]) + 0.012
        dv = 0.5 * float(np.linalg.norm(goal - p[:2]))  # distance of the grasp from the fold line
        n_wp = 8
        for i in range(1, n_wp + 1):
            s_ = i / n_wp
            if traj == "rpath" and s_ > 0.5:
                phi = (s_ - 0.5) * np.pi  # 0 at the top of the fold line, pi/2 at the mirror point
                off, hz = dv * np.sin(phi), dv * np.cos(phi)
                xy_ = mid + off * (goal - p[:2]) / max(2 * dv, 1e-9)
            else:
                xy_ = p[:2] + s_ * (goal - p[:2])
                hz = dv * (1 - abs(1 - 2 * s_))
            base_z = z0 + s_ * (place_z - z0)
            z_ = max(base_z + height_ratio * hz, place_z if s_ == 1 else base_z)
            bot.move_to(np.r_[xy_, z_], duration=carry_time / n_wp, settle=0.0 if i < n_wp else 0.3,
                        max_corrections=0 if i < n_wp else 2)
    else:
        bot.move_to(np.r_[goal, place_z + 0.03], duration=1.6, settle=0.2, max_corrections=2)
        bot.move_to(np.r_[goal, place_z], duration=0.8, settle=0.3, max_corrections=2)
    say(f"{label}: release")
    bot.release()
    bot.gripper(False, duration=0.4)
    bot.move_to(np.r_[goal, hover], duration=1.0, settle=0.3, max_corrections=1)
    return float(np.linalg.norm(cloth.xyz[vidx][:2] - target_xy))
