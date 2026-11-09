"""Friction-only cloth pinch test: table + flexcomp cloth + mocap two-finger gripper.

Runs under any MuJoCo >= 3.2.6 (cloth XML branches on version: shell plugin vs elastic2d).
No weld/connect between gripper and cloth: the cloth is held only by pad contacts.

Strategies
  a: cloth overhangs the table edge by `overhang`; fingers (vertical, closing along y)
     straddle the hanging flap under the tabletop, close, pull out, lift to table+10 cm.
  b: flat on table; open fingers pressed down onto the cloth (force-limited z), close
     while sliding over the table so the cloth bunches between the pads, lift 10 cm.
  c: SpeedFolding-style (Avigal et al. 2022, Sec IV-A): same vertical press/close/rise
     schedule as b, but the hand is tilted `c_tilt_deg` about its finger-width axis so
     finger R is lower, and slides `c_slide` toward the higher finger L while closing.
     With c_tilt_deg=0 and c_slide=0, c is identical to b.

Aids options (defaults reproduce the original behaviour):
  pad_tip: "box" (pad_type geom) | "round" (ellipsoid, round_solimp: stock-like dome) |
           "nail" (box pad + thin hard lip protruding nail_ext below it, flush with the
           inner face) | "nail_grip" (nail + 1 mm rubber layer on the lip's inner face)
  surface: "table" (hard, priority 0) | "mat" (soft EVA/rubber foam: mat_solref/mat_solimp,
           mat_friction, priority 2 so pad/cloth-mat contacts use the mat's parameters)
  mu_scale: multiplies every sliding friction coefficient in the scene
  pinch_mode: "interior" (fingers close along x, pads pinch_inset in from the +y edge) |
              "edge" (fingers close along y across the +y edge; palm centre at
              edge + edge_offset, finger R outside the cloth); pinch_dx shifts in x
  layers: 2 stacks a second identical cloth under the first (doubled-shirt check)

Metrics: frac_lifted = fraction of cloth verts whose z rose > 3 cm vs. the settled
pose (measured right after lift and after a 2 s hold); held = any vert > table+6 cm
after the hold (pads end ~10 cm up).

Usage:  python3 pinch.py '{"strategy":"b","finger_force":20}' [--video out.mp4]
"""

from __future__ import annotations

import json
import math
import sys
import time

import mujoco
import numpy as np

VER = tuple(int(x) for x in mujoco.__version__.split(".")[:3])
TABLE_Z = 0.74
TABLE_HALF = 0.25  # table spans [-0.25, 0.25] in x and y

DEFAULTS = dict(
    strategy="b",
    # cloth (project values)
    size=0.30, n=21, mass=0.13, radius=0.004, young=4e3, bend_young=30.0,
    cloth_friction=0.7, cloth_condim=3, cloth_solref="0.02 1", cloth_solimp="0.95 0.99 0.0005",
    cloth_margin=0.0, selfcollide="auto", edge_equality=True,
    # pads (Stretch SG3 rubber class: box .02 .02 .01, condim 6, friction 2 .02 .1, priority 1)
    pad_condim=6, pad_friction="2 0.02 0.1", pad_priority=1, pad_solref="0.02 1",
    pad_solimp="0.99 0.99 0.01", pad_margin=0.0, pad_type="box",
    pad_half=(0.01, 0.02, 0.02),  # (closing-direction thickness, width, height) half-sizes
    table_friction=0.6, table_bullnose=False,  # rounded (capsule) +y table edge for strategy a
    finger_force=10.0, finger_kp=3000.0, finger_damping=20.0, gap=0.08,
    press_force=3.0, wrist_kp=2000.0,
    # b: mocap target goes press_depth below the table (wrist spring turns it into press force);
    # close_rise > 0 raises the hand by that much *while* closing, bleeding off the press force
    # (this is what MuJoCo's own pinch test effectively does).
    press_depth=0.02, close_rise=0.0,
    # strategy b pinch point: centred in x, pad centre `pinch_inset` in from the +y edge
    pinch_inset=0.04,
    overhang=0.14,
    # solver (project's effective settings: stretch.xml sets implicitfast/elliptic/impratio 20)
    timestep=0.002, integrator="auto", cone="elliptic", impratio=20, solver="Newton",
    iterations=80, tolerance=1e-6, noslip=0, multiccd=True,
    t_settle=1.0, t_close=1.0, t_lift=1.0, t_hold=2.0,
    # --- aids study options (defaults = original behaviour) ---
    wrist_range=0.06,
    c_tilt_deg=8.0, c_slide=0.01,
    pad_tip="box", round_solimp="0.99 0.99 0.01",
    nail_thick=0.001, nail_ext=0.004, nail_friction="0.35 0.005 0.0001",
    nail_solref="0.01 1", nail_solimp="0.99 0.9999 0.0005",
    grip_thick=0.001, grip_friction="2 0.02 0.1",
    surface="table", mat_friction=1.1, mat_solref="0.03 1", mat_solimp="0.9 0.95 0.001",
    mu_scale=1.0,
    pinch_mode="interior", pinch_dx=0.0, edge_offset=-0.015,
    layers=1,
)


def _mu(f, scale):
    """Scale the sliding component of a friction spec (number or 'a b c' string)."""
    v = str(f).split()
    v[0] = f"{float(v[0]) * scale:.4g}"
    return " ".join(v)


def _quat_yaw_tilt(yaw_deg, tilt_deg):
    """R = Rz(yaw) * Ry(tilt) as a MuJoCo (w x y z) quaternion; tilt>0 lowers body +x."""
    a, b = math.radians(yaw_deg) / 2, math.radians(tilt_deg) / 2
    qz = np.array([math.cos(a), 0, 0, math.sin(a)])
    qy = np.array([math.cos(b), 0, math.sin(b), 0])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = qy
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def cloth_grid(size, n, center, z):
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs, xs)
    verts = np.c_[X.ravel() + center[0], Y.ravel() + center[1], np.full(X.size, z)]
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            tris += [(a, b, d), (a, d, c)]
    return verts, np.array(tris)


def build_xml(c):
    s = c["strategy"]
    if s == "a":
        cy = TABLE_HALF + c["overhang"] - c["size"] / 2
        center = (0.0, cy)
    else:
        center = (0.0, 0.0)
    mu = c["mu_scale"]
    nl = int(c["layers"])
    # layer 0 ("cloth") is the top layer; extra layers are stacked underneath it
    layer_z = [TABLE_Z + c["radius"] + 0.002 + (nl - 1 - k) * (2 * c["radius"] + 0.002) for k in range(nl)]

    old = VER < (3, 3, 3)  # shell plugin removed in 3.3.3 -> elastic2d
    bend, ext = "", ""
    if c["bend_young"] > 0:
        if old:
            ext = '<extension><plugin plugin="mujoco.elasticity.shell"/></extension>'
            bend = f"""<plugin plugin="mujoco.elasticity.shell">
          <config key="young" value="{c['bend_young']}"/><config key="poisson" value="0.0"/>
          <config key="thickness" value="0.002"/></plugin>"""
        else:
            bend = f'<elasticity young="{c["bend_young"]}" poisson="0" thickness="0.002" elastic2d="bend"/>'
    internal = 'internal="false"' if VER < (3, 15, 0) else ""
    cloth = ""
    for k in range(nl):
        verts, tris = cloth_grid(c["size"], c["n"], center, layer_z[k])
        pts = " ".join(f"{v:.5f}" for v in verts.reshape(-1))
        els = " ".join(str(i) for i in tris.reshape(-1))
        name = "cloth" if k == 0 else f"cloth{k + 1}"
        rgba = "0.15 0.35 0.85 1" if k == 0 else "0.85 0.35 0.15 1"
        cloth += f"""
    <flexcomp name="{name}" type="direct" dim="2" radius="{c['radius']}" mass="{c['mass']}"
              rgba="{rgba}" point="{pts}" element="{els}">
      <contact selfcollide="{c['selfcollide']}" {internal} condim="{c['cloth_condim']}"
               friction="{_mu(c['cloth_friction'], mu)} 0.005 0.0001" margin="{c['cloth_margin']}"
               solref="{c['cloth_solref']}" solimp="{c['cloth_solimp']}" contype="2" conaffinity="2"/>
      <edge equality="{str(c['edge_equality']).lower()}" damping="0.002"/>
      {bend}
    </flexcomp>"""

    px, py, pz = c["pad_half"]
    tip = c["pad_tip"]
    pad_type, pad_solimp = c["pad_type"], c["pad_solimp"]
    if tip == "round":
        pad_type, pad_solimp = "ellipsoid", c["round_solimp"]
    if pad_type == "box":
        padgeom = f'type="box" size="{px} {py} {pz}"'
    elif pad_type == "ellipsoid":
        padgeom = f'type="ellipsoid" size="{px} {py} {pz}"'
    else:  # capsule along finger (z), radius = closing half-thickness
        padgeom = f'type="capsule" size="{px} {pz - px}"'
    pad_cls = (f'condim="{c["pad_condim"]}" friction="{_mu(c["pad_friction"], mu)}" priority="{c["pad_priority"]}" '
               f'solref="{c["pad_solref"]}" solimp="{pad_solimp}" margin="{c["pad_margin"]}" '
               f'contype="3" conaffinity="3" rgba="0.2 0.2 0.2 1" mass="0.01"')
    half_open = c["gap"] / 2 + px  # pad centre offset from palm axis when open
    fingers = ""
    for side, sgn in (("L", -1), ("R", 1)):
        fingers += f"""
        <body name="finger{side}" pos="{sgn * half_open:.4f} 0 0" gravcomp="1">
          <joint name="slide{side}" type="slide" axis="{-sgn} 0 0" range="0 {c['gap'] / 2:.4f}"
                 damping="{c['finger_damping']}" armature="0.01"/>
          <geom type="box" size="0.006 0.012 0.05" pos="{sgn * 0.016:.3f} 0 {pz + 0.05:.3f}"
                contype="0" conaffinity="0" rgba="0.9 0.9 0.9 1" mass="0.04"/>
          <geom name="pad{side}" {padgeom} {pad_cls}/>{_nail_xml(c, side, sgn, mu)}
        </body>"""

    if s == "a":
        yaw = 90  # fingers close along world y, straddling the flap hanging off the y=+0.25 edge
        # pads sit just under the 3 cm tabletop slab, inner pad face 1 cm inside the edge
        flap_y = TABLE_HALF - 0.01 + c["gap"] / 2
        gpos = (center[0], flap_y, TABLE_Z - 0.03 - 0.02 - pz)  # 2 cm clearance below slab
    elif c["pinch_mode"] == "edge":
        yaw = 90  # fingers close along world y across the +y cloth edge; finger R outside
        gpos = (center[0] + c["pinch_dx"], center[1] + c["size"] / 2 + c["edge_offset"], TABLE_Z + 0.06)
    else:
        yaw = 0
        gpos = (center[0] + c["pinch_dx"], center[1] + c["size"] / 2 - c["pinch_inset"], TABLE_Z + 0.06)
    tilt = c["c_tilt_deg"] if s == "c" else 0.0
    q = _quat_yaw_tilt(yaw, tilt)
    orient = f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"' if (s == "c" or c["pinch_mode"] == "edge") else f'euler="0 0 {yaw}"'
    if c["surface"] == "mat":
        tbl = (f'friction="{_mu(c["mat_friction"], mu)} 0.005 0.0001" priority="2" '
               f'solref="{c["mat_solref"]}" solimp="{c["mat_solimp"]}" rgba="0.25 0.45 0.3 1"')
    else:
        tbl = f'friction="{_mu(c["table_friction"], mu)} 0.005 0.0001" rgba="0.85 0.82 0.75 1"'

    ccd = '<flag multiccd="enable"/>' if c["multiccd"] else ""
    if c["integrator"] == "auto":  # 3.13+ requires 'discrete' for flex elasticity (bending)
        c["integrator"] = "discrete" if (VER >= (3, 13, 0) and c["bend_young"] > 0) else "implicitfast"
    bullnose = ""
    if c["table_bullnose"]:
        bullnose = (f'<geom name="bullnose" type="capsule" size="0.015" fromto="-{TABLE_HALF} {TABLE_HALF - 0.015} {TABLE_Z - 0.015} '
                    f'{TABLE_HALF} {TABLE_HALF - 0.015} {TABLE_Z - 0.015}" rgba="0.85 0.82 0.75 1" '
                    f'friction="{c["table_friction"]} 0.005 0.0001" contype="3" conaffinity="3"/>')
    xml = f"""
<mujoco model="pinch">
  <option timestep="{c['timestep']}" integrator="{c['integrator']}" cone="{c['cone']}"
          impratio="{c['impratio']}" solver="{c['solver']}" iterations="{c['iterations']}"
          tolerance="{c['tolerance']}" noslip_iterations="{c['noslip']}">{ccd}</option>
  <size memory="300M"/>
  <visual><global offwidth="960" offheight="720"/><quality shadowsize="2048"/></visual>
  {ext}
  <worldbody>
    <light pos="0.3 -0.5 2" dir="-0.1 0.2 -1" diffuse="0.7 0.7 0.7"/>
    <light pos="-0.5 0.5 2" dir="0.2 -0.2 -1" directional="true" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <geom type="plane" size="2 2 0.1" rgba="0.3 0.3 0.32 1" contype="0" conaffinity="0"/>
    <geom name="table" type="box" size="{TABLE_HALF} {TABLE_HALF} 0.015" pos="0 0 {TABLE_Z - 0.015}"
          {tbl} contype="3" conaffinity="3"/>
    {bullnose}
    <camera name="cam" pos="{gpos[0] + 0.45} {gpos[1] + 0.35} {TABLE_Z + 0.3}" mode="targetbody" target="palm"/>
    <body name="mocap" mocap="true" pos="{gpos[0]} {gpos[1]} {gpos[2]}" {orient}>
      <body name="palm" gravcomp="1">
        <joint name="wrist_z" type="slide" axis="0 0 1" range="-{c['wrist_range']} {c['wrist_range']}" damping="10" armature="0.01"/>
        <geom type="box" size="{half_open + px + 0.01:.4f} 0.02 0.01" pos="0 0 {2 * pz + 0.1:.3f}"
              contype="0" conaffinity="0" rgba="0.5 0.5 0.55 1" mass="0.2"/>
        {fingers}
      </body>
    </body>
    {cloth}
  </worldbody>
  <actuator>
    <position name="wrist" joint="wrist_z" kp="{c['wrist_kp']}" forcerange="-{c['press_force']} {c['press_force']}" forcelimited="true"/>
    <position name="fL" joint="slideL" kp="{c['finger_kp']}" forcerange="-{c['finger_force']} {c['finger_force']}" forcelimited="true"/>
    <position name="fR" joint="slideR" kp="{c['finger_kp']}" forcerange="-{c['finger_force']} {c['finger_force']}" forcelimited="true"/>
  </actuator>
</mujoco>"""
    return xml


def _nail_xml(c, side, sgn, mu):
    """Thin hard lip at the bottom of the finger, flush with the pad's inner face
    (inner direction is local -sgn*x), protruding nail_ext below the pad bottom."""
    if c["pad_tip"] not in ("nail", "nail_grip"):
        return ""
    px, py, pz = c["pad_half"]
    nt, ext, up = c["nail_thick"] / 2, c["nail_ext"], 0.01
    nzh = (ext + up) / 2
    out = (f'\n          <geom name="nail{side}" type="box" size="{nt} {py} {nzh:.5f}" '
           f'pos="{-sgn * (px - nt):.5f} 0 {-pz - ext + nzh:.5f}" condim="3" '
           f'friction="{_mu(c["nail_friction"], mu)}" priority="1" solref="{c["nail_solref"]}" '
           f'solimp="{c["nail_solimp"]}" contype="3" conaffinity="3" rgba="0.8 0.8 0.85 1" mass="0.002"/>')
    if c["pad_tip"] == "nail_grip":
        gt = c["grip_thick"] / 2
        z0, z1 = -pz - ext + 0.001, -pz + 0.015  # stops 1 mm above the lip's edge
        out += (f'\n          <geom name="grip{side}" type="box" size="{gt} {py} {(z1 - z0) / 2:.5f}" '
                f'pos="{-sgn * (px + gt):.5f} 0 {(z0 + z1) / 2:.5f}" condim="{c["pad_condim"]}" '
                f'friction="{_mu(c["grip_friction"], mu)}" priority="1" solref="{c["pad_solref"]}" '
                f'solimp="{c["pad_solimp"]}" contype="3" conaffinity="3" rgba="0.6 0.1 0.1 1" mass="0.001"/>')
    return out


def tip_low(m, d):
    """Lowest world z over all collidable gripper geoms (pads, nails, grips)."""
    lo = np.inf
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 or m.geom_bodyid[g] == 0:
            continue
        nm = m.geom(g).name
        if not nm.startswith(("pad", "nail", "grip")):
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        sz = m.geom_size[g]
        z = d.geom_xpos[g][2]
        t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            lo = min(lo, z - np.abs(R[2]) @ sz)
        elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            lo = min(lo, z - math.sqrt(float(np.sum((R[2] * sz) ** 2))))
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            lo = min(lo, z - abs(R[2, 2]) * sz[1] - sz[0])
        else:
            lo = min(lo, z - m.geom_rbound[g])
    return float(lo)


def pad_vert_class(m, d):
    """Top-layer cloth vertices whose xy lies inside a pad's footprint (pad local frame), summed
    over both pads: [below pad, inside pad volume, above pad top].  A cloth pressed or pinched
    from above can only be below/beside a pad; inside/above means the pad passed through the
    sheet (flex tunnelling), so a later 'hold' is the cloth hooked over the pad, not a pinch."""
    a, k = int(m.flex_vertadr[0]), int(m.flex_vertnum[0])
    P = d.flexvert_xpos[a:a + k]
    cnt = [0, 0, 0]
    for side in ("L", "R"):
        g = m.geom(f"pad{side}").id
        sz = m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            sz = np.array([sz[0], sz[0], sz[1] + sz[0]])
        loc = (P - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
        lz = loc[(np.abs(loc[:, 0]) < sz[0]) & (np.abs(loc[:, 1]) < sz[1]), 2]
        cnt[0] += int(np.sum(lz < -sz[2]))
        cnt[1] += int(np.sum(np.abs(lz) <= sz[2]))
        cnt[2] += int(np.sum(lz > sz[2]))
    return cnt


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def run(cfg, video=None, verbose=False, cb=None):
    c = dict(DEFAULTS)
    c.update(cfg)
    xml = build_xml(c)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    fv0 = m.flex_vertadr[0]
    nv = m.flex_vertnum[0]
    a_w, a_l, a_r = 0, 1, 2
    wrist_j = m.joint("wrist_z").qposadr[0]
    p0 = d.mocap_pos[0].copy()
    gap2 = c["gap"] / 2
    s = c["strategy"]
    pz = c["pad_half"][2]
    # mocap-z minus lowest fingertip point at rest; equals pz for untilted pads without a nail
    tip_off = float(p0[2] - tip_low(m, d))
    exact_old = abs(tip_off - pz) < 1e-9
    if exact_old:
        tip_off = pz
    # strategy c: lateral slide toward the higher finger (body -x), horizontal in world
    R0 = d.xmat[m.body("mocap").id].reshape(3, 3)
    slide_vec = -np.array([R0[0, 0], R0[1, 0], 0.0])
    slide_vec /= max(np.linalg.norm(slide_vec), 1e-12)
    vadr = [int(m.flex_vertadr[i]) for i in range(m.nflex)]
    vnum = [int(m.flex_vertnum[i]) for i in range(m.nflex)]

    renderer = frames = None
    if video:
        renderer = mujoco.Renderer(m, 480, 640)
        frames = []
        fps, next_frame = 30, 0.0

    # phase schedule: list of (name, duration)
    if s == "a":
        phases = [("settle", c["t_settle"] + 0.5), ("close", c["t_close"]), ("pull", 0.5),
                  ("lift", c["t_lift"]), ("hold", c["t_hold"])]
    else:
        phases = [("settle", c["t_settle"]), ("lower", 0.5), ("close", c["t_close"]),
                  ("lift", c["t_lift"]), ("hold", c["t_hold"])]
    pad_bot0 = None
    z_settled = None
    out = dict(cfg=cfg, version=mujoco.__version__, ok=True)
    tstart = time.perf_counter()
    nsteps = 0
    lift_from = None
    for name, dur in phases:
        n = int(round(dur / dt))
        mpos_start = d.mocap_pos[0].copy()
        for k in range(n):
            u = (k + 1) / n
            # finger + wrist commands
            if name in ("settle", "lower"):
                d.ctrl[a_l] = d.ctrl[a_r] = 0.0
            else:
                d.ctrl[a_l] = d.ctrl[a_r] = gap2  # fully closed target; force-limited
            if s in ("b", "c"):
                if name == "settle":
                    d.ctrl[a_w] = 0.0
                elif name == "lower":
                    # mocap descends so pads would end 2 cm below the table; the force-limited
                    # wrist actuator turns the overshoot into a ~press_force downward push.
                    d.mocap_pos[0, 2] = mpos_start[2] + (TABLE_Z - c["press_depth"] + tip_off - mpos_start[2]) * smooth(u)
                    d.ctrl[a_w] = 0.0
                elif name == "close" and (c["close_rise"] > 0 or s == "c"):
                    if c["close_rise"] > 0:
                        d.mocap_pos[0, 2] = mpos_start[2] + c["close_rise"] * u
                    if s == "c" and c["c_slide"] != 0:
                        d.mocap_pos[0, :2] = mpos_start[:2] + slide_vec[:2] * c["c_slide"] * smooth(u)
                elif name == "lift":
                    if lift_from is None:
                        # stiffen wrist for lifting so the cloth weight cannot sag it
                        lift_from = d.qpos[wrist_j]
                        m.actuator_forcerange[a_w] = [-30, 30]
                        d.ctrl[a_w] = lift_from
                        mpos_start = d.mocap_pos[0].copy()
                        if exact_old:
                            zstart_pad = d.geom_xpos[m.geom("padL").id][2] - c["pad_half"][2]
                        else:
                            zstart_pad = tip_low(m, d)
                        lift_target = TABLE_Z + 0.10 - zstart_pad  # pad bottom to table+10cm
                    d.mocap_pos[0, 2] = mpos_start[2] + lift_target * smooth(u)
            else:  # strategy a
                m.actuator_forcerange[a_w] = [-30, 30]
                d.ctrl[a_w] = 0.0
                if name == "pull":
                    d.mocap_pos[0, 1] = mpos_start[1] + 0.06 * smooth(u)
                elif name == "lift":
                    if lift_from is None:
                        lift_from = 1
                        zstart_pad = d.geom_xpos[m.geom("padL").id][2] - c["pad_half"][2]
                        lift_target = TABLE_Z + 0.10 - zstart_pad
                    d.mocap_pos[0, 2] = mpos_start[2] + lift_target * smooth(u)
            mujoco.mj_step(m, d)
            nsteps += 1
            if cb is not None:
                cb(name, k, n, m, d)
            if video and d.time >= next_frame:
                renderer.update_scene(d, camera="cam")
                frames.append(renderer.render())
                next_frame += 1.0 / fps
            if not np.all(np.isfinite(d.qpos)) or np.abs(d.qvel).max() > 1e3:
                out.update(ok=False, fail=f"diverged in {name} at t={d.time:.3f}")
                break
        if not out["ok"]:
            break
        zall = d.flexvert_xpos[:, 2].copy()
        z = zall[vadr[0]:vadr[0] + vnum[0]]  # top layer ("cloth"); == all verts when layers=1
        if name == "settle":
            z_settled = z
            zall_settled = zall
        if name in ("lower", "close", "hold"):
            out.setdefault("pad_verts", {})[name] = pad_vert_class(m, d)
        if name == "lower" and s in ("b", "c"):
            out["press_N"] = round(float(-d.actuator_force[a_w]), 2)
            out["tip_z_press_mm"] = round(1e3 * (tip_low(m, d) - TABLE_Z), 2)
        if name == "close":
            out["finger_q_closed"] = [round(float(d.qpos[m.joint(j).qposadr[0]]), 4) for j in ("slideL", "slideR")]
            out["ncon_close"] = int(d.ncon)
        if name == "lift":
            out["frac_lift"] = float(np.mean(z - z_settled > 0.03))
            out["maxz_lift"] = float(z.max() - TABLE_Z)
        if name == "hold":
            out["frac_hold"] = float(np.mean(z - z_settled > 0.03))
            out["maxz_hold"] = float(z.max() - TABLE_Z)
            out["held"] = bool(z.max() > TABLE_Z + 0.06)
            pad_bot = d.geom_xpos[m.geom("padL").id][2] - c["pad_half"][2] - TABLE_Z
            out["pad_bottom_above_table"] = float(pad_bot)
            if m.nflex > 1:
                out["layer_frac_hold"] = [round(float(np.mean(zall[a:a + k] - zall_settled[a:a + k] > 0.03)), 4)
                                          for a, k in zip(vadr, vnum)]
                out["layer_held"] = [bool(zall[a:a + k].max() > TABLE_Z + 0.06) for a, k in zip(vadr, vnum)]
    wall = time.perf_counter() - tstart
    out["wall_s"] = round(wall, 2)
    out["ms_per_step"] = round(1e3 * wall / max(nsteps, 1), 3)
    out["realtime_x"] = round(nsteps * dt / wall, 3)
    if not out["ok"]:
        out.setdefault("held", False)
    if "pad_verts" in out:
        pv = out["pad_verts"]
        out["tunnelled_press"] = bool(sum(pv.get("lower", [0, 0, 0])[1:]) > 0)
        out["tunnelled_any"] = any(sum(v[1:]) > 0 for v in pv.values())
        out["held_clean"] = bool(out.get("held")) and not out["tunnelled_any"]
    if video and frames:
        import imageio
        imageio.mimsave(video, frames, fps=30, macro_block_size=1)
        out["video"] = video
    return out


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    video = None
    if "--video" in sys.argv:
        video = sys.argv[sys.argv.index("--video") + 1]
    if "--xml" in sys.argv:
        c = dict(DEFAULTS); c.update(cfg)
        print(build_xml(c)); sys.exit()
    print(json.dumps(run(cfg, video=video)))
