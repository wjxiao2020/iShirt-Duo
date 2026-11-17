"""Stage 2d: physical pinch of a flat towel with the STOCK Stretch SG3 gripper. No attachments.

Nothing ties the cloth to the hand: no weld/connect constraint, no "magic" grasp, no pinch
emulation, no extra fingertips. The SG3's own rubber pads collide with the flex towel and the
towel is lifted only by contact + friction. Sequence, as on the robot:

  1. open the gripper part-way (~4 cm between the pads) and hover over the towel's edge, so
     the outer pad is over bare table just past the edge and the inner pad over the towel
  2. descend until the pads touch (measured contact force)
  3. press down firmly: the lift is servoed on the measured pad contact force (`--press` N)
  4. close the gripper fully while still pressing (the SG3 tips swing up as they close, so the
     lift keeps chasing the press force); the inner pad drags the edge strip into the outer pad
  5. lift `--lift` m, hold, optionally shake

Pick points: `--where edge` (middle of the left edge, default), `corner`, `interior`.
`grip_from_edge_cm` in the output says how far from the towel's edge the gripped cloth started.
One trial is ~40 s on a laptop (15x15 cloth mesh); `--set '{"n":21,"dt":0.002}'` for a finer mesh (~60 s).

Needs MuJoCo >= 3.5 (flex friction pinching landed in 3.5.0; tested on 4.0.1), so it runs in
the second venv:   .venv-mj/bin/python sim/stage2_stretch_pinch.py --video

Reported checks that the hold is a real pinch (after Sean's pinch_study):
  tunnelled  cloth vertices inside a pad's volume or above its top (pad punched through)
  Fz_friction / Fz_normal  how the gripper carries the cloth's weight: a real pinch carries it
             by friction on the pad faces; cloth draped/hooked over a pad carries it by normals.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import mujoco
import numpy as np

from fold.robot import GRIP_CLOSED, GRIP_OPEN, Stretch
from fold.scene import BUILD, GROUP_CLOTH, GROUP_ROBOT, STRETCH_MODELS, TABLE_Z, table_xml

DEBUG = bool(os.environ.get("PINCH_DEBUG"))
VER = tuple(int(x) for x in mujoco.__version__.split(".")[:3])
OUT = BUILD.parent / "out"
SIZE, CENTER = 0.30, (0.0, -0.40)


def stretch_xml():
    src = (STRETCH_MODELS / "stretch_mj_3.3.0.xml").read_text()
    src = src.replace('assetdir="assets"', f'assetdir="{STRETCH_MODELS / "assets"}"')
    src = re.sub(r"<sensor>.*?</sensor>", "", src, flags=re.S)  # lidar: ~95% of step time
    # Let the stock rubber fingertip pads touch the cloth. This has to be in the XML: MuJoCo's
    # broad phase filters on per-body collision masks computed at compile time, so editing
    # geom_contype afterwards leaves pad/cloth pairs silently unchecked.
    rub = re.search(r'(<default class="rubber">\s*<geom [^>]*?)conaffinity="1"', src)
    assert rub, "rubber default class not found in stretch_mj_3.3.0.xml"
    src = src.replace(rub.group(0), rub.group(1) + f'contype="{GROUP_ROBOT | GROUP_CLOTH}" conaffinity="{GROUP_ROBOT | GROUP_CLOTH}"')
    BUILD.mkdir(parents=True, exist_ok=True)
    out = BUILD / f"stretch_new_{os.getpid()}.xml"
    out.write_text(src)
    return out


def towel_xml(c):
    n, s = c["n"], c["size"]
    xs = np.linspace(-s / 2, s / 2, n)
    X, Y = np.meshgrid(xs, xs)
    verts = np.c_[X.ravel() + CENTER[0], Y.ravel() + CENTER[1], np.full(X.size, TABLE_Z + c["radius"] + 0.001)]
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, cc, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            tris += [(a, b, d), (a, d, cc)]
    pts = " ".join(f"{v:.5f}" for v in verts.reshape(-1))
    els = " ".join(str(i) for i in np.array(tris).reshape(-1))
    return f"""
    <flexcomp name="towel" type="direct" dim="2" radius="{c['radius']}" mass="{c['mass']}"
              rgba="0.15 0.35 0.85 1" point="{pts}" element="{els}">
      <contact selfcollide="auto" condim="{c['cloth_condim']}" friction="{c['cloth_mu']} 0.005 0.0001"
               solref="{c['cloth_solref']}" solimp="0.95 0.99 0.0005"
               contype="{GROUP_CLOTH}" conaffinity="{GROUP_CLOTH}"/>
      <edge equality="true"/>
      <elasticity young="{c['bend_young']}" poisson="0" thickness="0.002" elastic2d="bend"/>
    </flexcomp>"""


def build(c):
    xml = f"""
<mujoco model="stretch_pinch">
  <include file="{stretch_xml()}"/>
  <size memory="600M"/>
  <option timestep="{c['dt']}" integrator="{c['integrator']}" cone="elliptic" impratio="{c['impratio']}"
          solver="{c['solver']}" iterations="{c['iterations']}" tolerance="{c['tolerance']}"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/></visual>
  <asset>
    <texture name="wood" type="2d" file="{STRETCH_MODELS / 'assets' / 'wood.png'}"/>
    <material name="wood" texture="wood"/>
    <material name="tabletop" rgba="0.93 0.93 0.9 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 2.2" dir="-0.1 0.1 -1" diffuse="0.6 0.6 0.6"/>
    <light pos="-1 1 2" dir="0.4 -0.4 -1" directional="true" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <geom name="floor" type="plane" size="0 0 0.05" rgba="0.3 0.3 0.32 1"/>
    <camera name="topdown" pos="0 -0.42 2.05" xyaxes="1 0 0 0 1 0" fovy="42"/>
    {table_xml(c['table_mu'])}
    {towel_xml(c)}
  </worldbody>
</mujoco>"""
    path = BUILD / f"stretch_pinch_{os.getpid()}.xml"
    path.write_text(xml)
    m = mujoco.MjModel.from_xml_path(str(path))
    # the stock SG3 rubber pads (stretch.xml class "rubber": box, condim 6, mu 2) also touch cloth
    pads = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("rubber_tip")
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    for g in pads:
        assert m.geom_conaffinity[g] & GROUP_CLOTH
        m.geom_friction[g][0] = c["pad_mu"]
        if c["pad_solref"]:
            m.geom_solref[g] = [float(x) for x in c["pad_solref"].split()]
        if c["pad_solimp"]:
            m.geom_solimp[g][:3] = [float(x) for x in c["pad_solimp"].split()]
    return m, pads


DEFAULTS = dict(n=15, size=SIZE, radius=0.004, mass=0.13, cloth_mu=0.7, cloth_condim=3, cloth_solref="0.01 1",
                bend_young=30.0, table_mu=0.6, pad_mu=2.0, pad_solref="", pad_solimp="", dt=0.001, integrator="discrete", impratio=10,
                solver="Newton", iterations=100, tolerance=1e-6,
                press=8.0, press_gain=1.5e-5, lift=0.15, t_close=1.2, t_hold=1.0, shake=0.0, where="edge", roll=0.0,
                open=0.005, inset=0.005)

# Pinch points: (point on the towel's left edge, inward direction). The pads close along world x
# (roll 0), i.e. straight across the left edge. The grasp centre sits `inset` m inside the edge, so
# the outer pad lands on the bare table just past the edge and the inner pad on the towel.
EDGE_X = CENTER[0] - SIZE / 2
WHERE = {
    "edge": ((EDGE_X, CENTER[1]), 1.0),                             # middle of the left edge
    "corner": ((EDGE_X, CENTER[1] + SIZE / 2 - 0.025), 1.0),        # left edge, pad flush with the corner
    "interior": ((CENTER[0] - SIZE / 4, CENTER[1]), 0.0),           # both pads on the towel (comparison)
}


def grasp_xy(c):
    if not isinstance(c["where"], str):
        return np.asarray(c["where"], float)
    (x, y), inward = WHERE[c["where"]]
    return np.array([x + inward * c["inset"], y])


class Probe:
    """Contact bookkeeping for the pads."""

    def __init__(self, m, d, pads):
        self.m, self.d, self.pads = m, d, set(pads)
        self.padlist = list(pads)
        self.f6 = np.zeros(6)

    def pad_forces(self):
        """(upward push on pads from table+cloth [N], Fz on gripper from cloth: normal, friction)."""
        m, d = self.m, self.d
        push = fzn = fzf = 0.0
        for i in range(d.ncon):
            con = d.contact[i]
            gs = (int(con.geom[0]), int(con.geom[1]))
            on1, on2 = gs[0] in self.pads, gs[1] in self.pads
            if not (on1 or on2):
                continue
            mujoco.mj_contactForce(m, d, i, self.f6)
            fr = con.frame.reshape(3, 3)
            sgn = 1.0 if on2 else -1.0  # force on the pad
            fn = sgn * self.f6[0] * fr[0]
            ft = sgn * (self.f6[1] * fr[1] + self.f6[2] * fr[2])
            push += fn[2] + ft[2]
            if con.flex[0] >= 0 or con.flex[1] >= 0:
                fzn += fn[2]
                fzf += ft[2]
        return push, -fzn, -fzf

    def tip_low(self):
        d = self.d
        lo = np.inf
        for g in self.padlist:
            R = d.geom_xmat[g].reshape(3, 3)
            lo = min(lo, d.geom_xpos[g][2] - np.abs(R[2]) @ self.m.geom_size[g])
        return float(lo)

    def face_gap(self):
        """Distance between the pads' inner faces along the closing line [m]."""
        a, b = self.padlist
        pa, pb = self.d.geom_xpos[a], self.d.geom_xpos[b]
        u = (pb - pa) / np.linalg.norm(pb - pa)
        ha = np.abs(self.d.geom_xmat[a].reshape(3, 3).T @ u) @ self.m.geom_size[a]
        hb = np.abs(self.d.geom_xmat[b].reshape(3, 3).T @ u) @ self.m.geom_size[b]
        return float(np.linalg.norm(pb - pa) - ha - hb)

    def grip_origin(self, P, P0):
        """Where the cloth in the grip came from: cloth vertices within 2.5 cm of the pad midpoint,
        and how far each one started from the nearest towel edge (rest layout P0)."""
        mid = np.mean([self.d.geom_xpos[g] for g in self.padlist], axis=0)
        near = np.linalg.norm(P - mid, axis=1) < 0.025
        lo, hi = P0[:, :2].min(0), P0[:, :2].max(0)
        from_edge = np.minimum(P0[:, :2] - lo, hi - P0[:, :2]).min(1)
        if not near.any():
            return dict(grip_verts=0, grip_from_edge_cm=None)
        return dict(grip_verts=int(near.sum()),
                    grip_from_edge_cm=[round(100 * float(from_edge[near].min()), 1),
                                       round(100 * float(from_edge[near].max()), 1)])

    def tunnelled(self, P):
        """Cloth verts inside a pad's volume or above its top within its footprint."""
        n = 0
        for g in self.padlist:
            sz = self.m.geom_size[g]
            loc = (P - self.d.geom_xpos[g]) @ self.d.geom_xmat[g].reshape(3, 3)
            inside_fp = (np.abs(loc[:, 0]) < sz[0]) & (np.abs(loc[:, 1]) < sz[1])
            n += int(np.sum(inside_fp & (np.abs(loc[:, 2]) < sz[2] - 0.0005)))
        return n


def run(cfg, video=None, view=False):
    c = dict(DEFAULTS)
    c.update(cfg)
    m, pads = build(c)
    d = mujoco.MjData(m)
    on_step, rec = None, None
    if video:
        from fold.record import Recorder
        xy_c = grasp_xy(c)
        rec = Recorder(m, d, OUT / video, lookat=(xy_c[0], xy_c[1], TABLE_Z + 0.03), distance=0.45,
                       azimuth=150.0, elevation=-12.0, inset=False)
        on_step = rec
    elif view:
        from mujoco import viewer as mjviewer
        v = mjviewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
        gx, gy = grasp_xy(c)
        v.cam.lookat[:] = (gx, gy, TABLE_Z + 0.05)
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.55, 200.0, -20.0
        import time
        every, t0 = max(1, round((1 / 60) / m.opt.timestep)), [time.perf_counter(), 0]

        def on_step():
            t0[1] += 1
            if t0[1] % every == 0:
                v.sync()
                lag = d.time - (time.perf_counter() - t0[0])
                if lag > 0:
                    time.sleep(lag)
    bot = Stretch(m, d, on_step=on_step)
    pr = Probe(m, d, pads)
    say = (lambda t: setattr(rec, "caption", t)) if rec else (lambda t: None)
    v0, nv = int(m.flex_vertadr[0]), int(m.flex_vertnum[0])
    P = lambda: d.flexvert_xpos[v0:v0 + nv]
    out = dict(cfg={k: c[k] for k in cfg}, mujoco=mujoco.__version__)

    bot.settle(0.4)
    P0 = P().copy()
    z_flat = P0[:, 2]
    xy = grasp_xy(c)
    bot.target["wrist_roll"] = c["roll"]
    # open only part-way: fully open, the SG3 pads are ~18 cm apart and the inner pad would land
    # ~10 cm inside the towel and drag a fold out of its middle
    bot.move_joints(0.3, gripper=c["open"])
    out["open_gap_cm"] = round(100 * pr.face_gap(), 1)
    say(f"Hover over the towel edge, gripper open {out['open_gap_cm']:.0f} cm")
    bot.move_to(np.r_[xy, TABLE_Z + 0.08], duration=1.0, settle=0.1)
    off = bot.grasp_point()[2] - pr.tip_low()
    bot.move_to(np.r_[xy, TABLE_Z + off + 0.012], duration=0.5, settle=0.1, max_corrections=2)

    say("Descend until the fingertips touch")
    dt = m.opt.timestep
    for _ in range(int(1.0 / dt)):
        if pr.pad_forces()[0] > 0.5:
            break
        bot.target["lift"] -= 0.04 * dt  # 4 cm/s
        bot.step()
    out["touch_tip_mm"] = round(1e3 * (pr.tip_low() - TABLE_Z), 1)

    tip_prev = [pr.tip_low()]

    def press_step(target):
        """Hold the fingertips down on the table with `target` N. Feed-forward cancels the SG3 tips
        swinging up as the fingers close; a force term trims the press."""
        push = pr.pad_forces()[0]
        tip = pr.tip_low()
        bot.target["lift"] -= (tip - tip_prev[0]) + c["press_gain"] * (target - push)
        tip_prev[0] = tip
        bot.step()
        if DEBUG and int(round(d.time / dt)) % 100 == 0:
            ncf, fnf = 0, 0.0
            for i in range(d.ncon):
                con = d.contact[i]
                if (int(con.geom[0]) in pr.pads or int(con.geom[1]) in pr.pads) and (con.flex[0] >= 0 or con.flex[1] >= 0):
                    ncf += 1
                    mujoco.mj_contactForce(m, d, i, pr.f6)
                    fnf += pr.f6[0]
            Pn = P()
            near = np.linalg.norm(Pn[:, :2] - xy, axis=1) < 0.05
            print(f"t={d.time:.2f} push={push:.2f} tip={1e3*(tip-TABLE_Z):.1f}mm slide={d.qpos[bot.qadr['joint_gripper_slide']]:.3f} "
                  f"pad-cloth contacts={ncf} Fn={fnf:.2f}  cloth-near-hand: mean x={Pn[near,0].mean():.4f} z max={1e3*(Pn[near,2].max()-TABLE_Z):.1f}mm "
                  f"pads x={[round(float(d.geom_xpos[g][0]),3) for g in pr.padlist]}", file=sys.stderr)
        return push

    say(f"Press down firmly ({c['press']:g} N)")
    pushes = [press_step(c["press"]) for _ in range(int(0.3 / dt))]
    out["press_N"] = round(float(np.mean(pushes[-100:])), 2)
    say("Close the fingers while pressing")
    n = int(c["t_close"] / dt)
    g0 = bot.target["gripper"]
    closing = []
    for i in range(1, n + 1):
        s = i / n
        bot.target["gripper"] = g0 + (GRIP_CLOSED - g0) * s * s * (3 - 2 * s)
        closing.append(press_step(c["press"]))
    for _ in range(int(0.2 / dt)):
        press_step(c["press"])
    out["press_during_close_N"] = round(float(np.mean(closing)), 2)
    out["tip_above_table_close_mm"] = round(1e3 * (pr.tip_low() - TABLE_Z), 1)
    out["closed_slide"] = round(float(d.qpos[bot.qadr["joint_gripper_slide"]]), 4)
    out["tunnelled_after_close"] = pr.tunnelled(P())

    say(f"Lift {100 * c['lift']:.0f} cm")
    p = bot.grasp_point()
    bot.move_to(np.r_[p[:2], p[2] + c["lift"]], duration=1.2, settle=0.1, max_corrections=1)
    say("Hold")
    bot.settle(c["t_hold"])
    if c["shake"] > 0:
        say(f"Shake +/-{100 * c['shake']:.0f} cm")
        q = bot.grasp_point()
        for sgn in (1, -1, 1, -1, 0):
            bot.move_to(np.r_[q[0], q[1] + sgn * c["shake"], q[2]], duration=0.3, settle=0.0, max_corrections=0)
        bot.settle(0.5)
    # support forces averaged over 0.3 s of still holding (a single instant can catch a bounce)
    acc = np.zeros(2)
    k = int(0.3 / dt)
    for _ in range(k):
        bot.step()
        acc += pr.pad_forces()[1:]
    fzn, fzf = acc / k
    z = P()[:, 2]
    out.update(
        # held = cloth is up AND up at the fingertips (not just falling / piled on the table)
        held=bool(z.max() > TABLE_Z + 0.06 and z.max() > pr.tip_low() - 0.03),
        frac_lifted=round(float(np.mean(z - z_flat > 0.03)), 3),
        max_height_cm=round(100 * float(z.max() - TABLE_Z), 1),
        tunnelled_end=pr.tunnelled(P()),
        **pr.grip_origin(P(), P0),
        Fz_friction_N=round(fzf, 3), Fz_normal_N=round(fzn, 3),
        towel_weight_N=round(9.81 * c["mass"], 3),
        sim_s=round(d.time, 2),
    )
    # share of the upward support on the cloth that comes from friction (normals that push the
    # cloth down, as on the inward-tilted pad faces, count as zero support)
    up = max(fzf, 0.0) + max(fzn, 0.0)
    out["friction_share"] = round(max(fzf, 0.0) / up, 2) if up > 1e-3 else None
    verdict = ("HELD by friction" if out["held"] and (out["friction_share"] or 0) > 0.7 and out["tunnelled_end"] == 0
               else "held, but not a clean pinch" if out["held"] else "dropped / not picked up")
    out["verdict"] = verdict
    say(f"{verdict}: {100 * out['frac_lifted']:.0f}% of towel lifted")
    if rec:
        rec.hold(1.5)
        rec.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--where", default="edge", choices=list(WHERE))
    ap.add_argument("--press", type=float, default=DEFAULTS["press"], help="press-down force before/during close [N]")
    ap.add_argument("--lift", type=float, default=DEFAULTS["lift"])
    ap.add_argument("--shake", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=DEFAULTS["n"], help="towel vertices per side")
    ap.add_argument("--inset", type=float, default=DEFAULTS["inset"], help="grasp centre this far inside the edge [m]")
    ap.add_argument("--set", default="{}", help="JSON of extra settings, e.g. '{\"pad_mu\": 1.5}'")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--view", action="store_true", help="live viewer (run with mjpython)")
    a = ap.parse_args()
    if VER < (3, 5, 0):
        sys.exit(f"MuJoCo {mujoco.__version__}: flex friction pinching needs >= 3.5. Use .venv-mj/bin/python.")
    cfg = dict(where=a.where, press=a.press, lift=a.lift, shake=a.shake, n=a.n, inset=a.inset)
    cfg.update(json.loads(a.set))
    video = f"stretch_pinch_{a.where}_p{a.press:g}.mp4" if a.video else None
    print(json.dumps(run(cfg, video=video, view=a.view), indent=2))


if __name__ == "__main__":
    main()
