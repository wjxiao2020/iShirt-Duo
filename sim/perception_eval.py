"""Evaluate classical landmark detection against simulator ground truth.

Compares: (a) a fixed overhead camera, (b) two Stretch head-camera looks fused in the
table plane, (c) a single head-camera look. Also a rotated/shifted blue shirt.
Run:  pixi run python sim/perception_eval.py
"""

import json

import imageio.v2 as imageio
import numpy as np

from fold import perception as P
from fold.cloth import tshirt
from fold.primitives import ClothHandle
from fold.sim import OUT, make

COMPARE = ["hem_left", "hem_right", "armpit_left", "armpit_right", "shoulder_left", "shoulder_right",
           "sleeve_left_end", "sleeve_right_end", "collar_center"]


def ground_truth(cloth, shirt):
    L = {k: cloth.xyz[i][:2] for k, i in shirt.landmarks.items()}
    L["sleeve_left_end"] = 0.5 * (L["sleeve_left_high"] + L["sleeve_left_low"])
    L["sleeve_right_end"] = 0.5 * (L["sleeve_right_high"] + L["sleeve_right_low"])
    return L


def head_look(m, d, bot, base_x, pan, tilt=-0.75):
    """Step the base aside, lower+stow the arm so it is out of the view, aim the head."""
    bot.move_joints(1.0, lift=0.98, arm=0.0, wrist_pitch=-1.57, wrist_yaw=0.0)
    bot.move_joints(2.5, base_x=base_x)
    bot.move_joints(1.2, wrist_pitch=0.0, wrist_yaw=1.57 if base_x > 0 else -1.2, lift=0.80, head_pan=pan, head_tilt=tilt)
    bot.settle(1.0)
    img, K = P.render(m, d, "d435i_camera_rgb")
    return img, K


def evaluate(name, shirt_kw, views):
    shirt = tshirt(**shirt_kw)
    m, d, bot, _ = make(cloth=shirt)
    cloth = ClothHandle(m, d, shirt)
    bot.settle(0.6)
    gt = ground_truth(cloth, shirt)
    bev = np.zeros_like(P.birdseye(np.zeros((2, 2), bool), {"pos": np.zeros(3), "R": np.eye(3), "fovy": 45, "h": 2, "w": 2})[0])
    images = []
    for v in views:
        if v == "overhead":
            bot.move_joints(1.0, lift=0.98, arm=0.0)
            bot.move_joints(2.5, base_x=0.75)
            img, K = P.render(m, d, "topdown", 480, 640)
        else:
            img, K = head_look(m, d, bot, *v)
        mask = P.segment(img)
        b, _ = P.birdseye(mask, K)
        bev |= b
        images.append(np.rot90(img, -1) if v != "overhead" else img)
    det, contour = P.landmarks_from_mask(bev)
    errs = {k: round(100 * float(np.linalg.norm(det[k] - gt[k])), 2) for k in COMPARE if k in det}
    missing = [k for k in COMPARE if k not in det]
    vis = P.draw(bev, det, contour)
    imageio.imwrite(OUT / f"perception_{name}_bev.png", vis)  # flip so robot side is up, like the top-down camera
    for i, im in enumerate(images):
        imageio.imwrite(OUT / f"perception_{name}_view{i}.png", im)
    res = {"mean_err_cm": round(float(np.mean(list(errs.values()))), 2), "max_err_cm": max(errs.values()),
           "missing": missing, "per_landmark_cm": errs}
    print(name, json.dumps(res), flush=True)
    return res


def main(only=None):
    two_looks = [(0.62, -2.3, -0.72), (-0.62, -0.85, -0.72)]
    results = {
        "overhead_camera": evaluate("overhead", {}, ["overhead"]),
        "head_two_looks": evaluate("head2", {}, two_looks),
        "head_single_look": evaluate("head1", {}, two_looks[:1]),
        "head_two_looks_rotated_blue": evaluate("head2_rot", {"yaw": np.radians(12), "center": (0.04, -0.41), "rgba": "0.15 0.3 0.85 1"}, two_looks),
        "head_two_looks_rotated_green": evaluate("head2_rot_neg", {"yaw": np.radians(-20), "center": (-0.03, -0.40), "rgba": "0.2 0.7 0.3 1"}, two_looks),
    }
    (OUT / "perception_result.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
