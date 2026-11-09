"""How is the lifted cloth supported at the end of the hold?  Decomposes the vertical force the
cloth exerts on the gripper geoms into (a) contact-normal and (b) friction components.
A genuine friction pinch carries the weight mostly via friction on near-vertical pad faces;
a cloth draped over / impaled on a pad (flex tunnelling) carries it via upward normals.
Usage: python3 diag_support.py '<cfg json>' [more cfgs...]"""
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pinch  # noqa: E402


def diag(cfg):
    res = {}

    def cb(name, k, n, m, d):
        if name != "hold" or k != n - 1:
            return
        grip = {g for g in range(m.ngeom) if m.geom(g).name.startswith(("pad", "nail", "grip"))}
        fn_z = ff_z = 0.0
        nz_up = []
        per = {}  # geom prefix -> [Fz normal, Fz friction, sum |normal force|, sum |normal force|*|n_z|]
        f6 = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            gs = [int(con.geom[0]), int(con.geom[1])]
            fl = [int(con.flex[0]), int(con.flex[1])]
            if not (any(g in grip for g in gs) and any(f >= 0 for f in fl)):
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fr = con.frame.reshape(3, 3)
            # contact force acts on geom/flex 2 from 1 along +normal; flip so it is force ON the gripper
            sgn = 1.0 if gs[1] in grip else -1.0
            fn = sgn * f6[0] * fr[0]
            ft = sgn * (f6[1] * fr[1] + f6[2] * fr[2])
            fn_z += fn[2]
            ff_z += ft[2]
            gname = m.geom(gs[0] if gs[0] in grip else gs[1]).name[:-1]
            q = per.setdefault(gname, [0.0, 0.0, 0.0, 0.0])
            q[0] -= fn[2]; q[1] -= ft[2]; q[2] += abs(f6[0]); q[3] += abs(f6[0]) * abs(fr[0][2])
            nz_up.append(abs(fr[0][2]))
        z = d.flexvert_xpos[:, 2]
        res.update(held=bool(z.max() > pinch.TABLE_Z + 0.06), Fz_normal=round(-fn_z, 3), Fz_friction=round(-ff_z, 3),
                   n_cloth_grip_contacts=len(nz_up),
                   per_geom={k: dict(Fz_normal=round(v[0], 3), Fz_friction=round(v[1], 3),
                                     force_weighted_vertical_normal=round(v[3] / max(v[2], 1e-9), 2))
                             for k, v in per.items()},
                   frac_contacts_normal_vertical=round(float(np.mean(np.array(nz_up) > 0.7)), 2) if nz_up else None)

    out = pinch.run(cfg, cb=cb)
    res.update(frac_hold=round(out.get("frac_hold", 0), 3), press_N=out.get("press_N"))
    return res


if __name__ == "__main__":
    for a in sys.argv[1:]:
        cfg = json.loads(a)
        print(json.dumps({"cfg": {k: v for k, v in cfg.items() if k in ("strategy", "pad_tip", "surface", "press_depth", "mu_scale", "pinch_mode", "size")}, **diag(cfg)}), flush=True)
