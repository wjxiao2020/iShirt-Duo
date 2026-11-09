"""Which shirt colours can each segmentation method handle, and does a mat help?

Segmentation "saturation" keeps strongly coloured pixels; "table" keeps whatever does not
match the table's own colour. Each case: two head-camera looks, landmarks vs ground truth.
Run:  pixi run python sim/perception_colors.py
"""

import json

import imageio.v2 as imageio
import numpy as np

from fold import perception as P
from fold.cloth import tshirt
from fold.primitives import ClothHandle
from fold.scene import TABLE_Z
from fold.sim import OUT, make
from perception_eval import COMPARE, ground_truth

SHIRTS = {
    "red": "0.85 0.25 0.2 1",
    "navy": "0.1 0.15 0.4 1",
    "black": "0.08 0.08 0.08 1",
    "grey": "0.55 0.55 0.55 1",
    "white": "0.95 0.95 0.95 1",
    "pastel_blue": "0.65 0.75 0.9 1",
}
# A dark felt mat on the table: gives contrast for light shirts and more grip than the table.
MAT = (f'<body name="mat" pos="0 -0.42 {TABLE_Z + 0.001}"><geom type="box" size="0.55 0.33 0.001" '
       f'rgba="0.12 0.3 0.22 1" contype="0" conaffinity="0"/></body>')


_REFS = {}


def reference(mat):
    """Empty-table looks, taken in a scene with no shirt (the real robot: before laying it out)."""
    if mat not in _REFS:
        m, d, bot, _ = make(cloth=None, objects_xml=MAT if mat else "")
        bot.settle(0.6)
        _REFS[mat] = P.capture_reference(m, d, bot)
    return _REFS[mat]


def run(shirt_name, rgba, method, mat=False, yaw=0.0):
    refs = reference(mat) if method == "reference" else None
    shirt = tshirt(rgba=rgba, yaw=yaw)
    m, d, bot, _ = make(cloth=shirt, objects_xml=MAT if mat else "")
    cloth = ClothHandle(m, d, shirt)
    bot.settle(0.6)
    gt = ground_truth(cloth, shirt)
    try:
        det, bev, contour = P.detect_with_head(m, d, bot, method=method, refs=refs)
        errs = {k: round(100 * float(np.linalg.norm(det[k] - gt[k])), 2) for k in COMPARE if k in det}
        res = {"mean_err_cm": round(float(np.mean(list(errs.values()))), 2), "max_err_cm": max(errs.values()),
               "missing": [k for k in COMPARE if k not in det], "template_fit": round(det["_template_iou"], 2)}
        imageio.imwrite(OUT / "colors" / f"{shirt_name}_{method}{'_mat' if mat else ''}.png", P.draw(bev, det, contour))
    except Exception as e:
        res = {"error": repr(e)[:120]}
    print(f"{shirt_name:12s} {method:10s} mat={mat!s:5s} {json.dumps(res)}", flush=True)
    return res


def main():
    (OUT / "colors").mkdir(exist_ok=True)
    path = OUT / "perception_colors.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    cases = [(n, "reference", False) for n in SHIRTS] + [(n, "reference", True) for n in ("white", "grey", "pastel_blue", "black")]
    for name, method, mat in cases:
        out[f"{name}/{method}{'/mat' if mat else ''}"] = run(name, SHIRTS[name], method, mat=mat)
        path.write_text(json.dumps(out, indent=2))
    out["red/reference/yaw150"] = run("red_yaw150", SHIRTS["red"], "reference", yaw=np.radians(150))
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
