"""Flex-tunnelling check.  For each pad box, cloth vertices whose xy lies inside the pad footprint
(pad local frame) are classified as below the pad, inside the pad volume (penetrating), or above the
pad top.  A real cloth can only be below (or beside) a pad pressed onto it; 'inside'/'above' counts
mean the pad has passed through the sheet (MuJoCo flex contact artefact), so a 'hold' is the cloth
hooked over/impaled on the pad, not a friction pinch.  Also reports the vertical force split.
Usage: python3 diag_tunnel.py '<cfg json>' [...]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pinch  # noqa: E402


def classify(m, d, c):
    out = {}
    P = d.flexvert_xpos[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    for side in ("L", "R"):
        g = m.geom(f"pad{side}").id
        R = d.geom_xmat[g].reshape(3, 3)
        sz = m.geom_size[g]
        loc = (P - d.geom_xpos[g]) @ R  # world -> pad local
        inside_fp = (np.abs(loc[:, 0]) < sz[0]) & (np.abs(loc[:, 1]) < sz[1])
        lz = loc[inside_fp, 2]
        out[side] = dict(below=int(np.sum(lz < -sz[2])), inside=int(np.sum(np.abs(lz) <= sz[2])),
                         above=int(np.sum(lz > sz[2])))
    return out


def diag(cfg):
    res = {}
    c = dict(pinch.DEFAULTS)
    c.update(cfg)

    def cb(name, k, n, m, d):
        if k == n - 1 and name in ("lower", "close", "hold"):
            res[name] = classify(m, d, c)

    o = pinch.run(cfg, cb=cb)
    res.update(held=o.get("held"), frac_hold=round(o.get("frac_hold", 0), 3), press_N=o.get("press_N"))
    return res


if __name__ == "__main__":
    for a in sys.argv[1:]:
        cfg = json.loads(a)
        tag = {k: cfg.get(k) for k in ("strategy", "pad_tip", "surface", "press_depth", "mu_scale", "pinch_mode", "size", "layers", "pinch_dx")}
        print(json.dumps({"cfg": tag, **diag(cfg)}), flush=True)
