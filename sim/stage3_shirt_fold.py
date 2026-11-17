"""Stage 3: fold a t-shirt with one arm using a hand-designed, landmark-relative plan.

Plan (standard one-arm sequence): sleeves in along the side seams, sides in to a third
of the width (hem corner, then shoulder), then hem up to the shoulders.
Every target is the grasp point reflected across a fold line defined from landmarks,
which is exactly what the real-robot pipeline would compute from detected landmarks.

Run:  pixi run python sim/stage3_shirt_fold.py [--no-video]
"""

import argparse
import json
import time

import numpy as np

from fold import metrics
from fold import perception as P
from fold.cloth import tshirt
from fold.primitives import ClothHandle, pick_place
from fold.sim import OUT, make, say


def plan_from_landmarks(L, nearest_to, variant="baseline", frame="robot"):
    """Build the fold plan from landmark positions (dict name -> xy). Returns a list of steps:
    (label, grasp vertex index, fold-line point A, fold-line point B, grasp-by-identity).

    variant: "baseline" folds each side hem corner first, then shoulder;
             "shoulder_first" does the shoulder first.
    frame:   "robot" draws the side/half fold lines along the robot's x/y axes (fine when the
             hem faces the robot); "shirt" draws them in the shirt's own frame (hem-corner
             axis), so they follow a rotated shirt."""
    hem_l_xy, hem_r_xy = np.asarray(L["hem_left"], float), np.asarray(L["hem_right"], float)
    h0 = 0.5 * (hem_l_xy + hem_r_xy)
    s0 = 0.5 * (np.asarray(L["shoulder_left"], float) + np.asarray(L["shoulder_right"], float))
    if frame == "shirt":
        ex = (hem_r_xy - hem_l_xy) / np.linalg.norm(hem_r_xy - hem_l_xy)
    elif frame == "robot":
        ex = np.array([1.0, 0.0])
    else:
        raise ValueError(f"unknown frame {frame!r}")
    n = np.array([-ex[1], ex[0]])
    up = n * np.sign((s0 - h0) @ n)  # hem -> collar direction
    W = (hem_r_xy - hem_l_xy) @ ex
    Ls = (s0 - h0) @ up
    third = W / 6.0
    mid = h0 + 0.5 * Ls * up
    lines = {
        "sleeve_left": (L["armpit_left"], L["shoulder_left"]),
        "sleeve_right": (L["armpit_right"], L["shoulder_right"]),
        "side_left": (h0 - third * ex, h0 - third * ex + Ls * up),
        "side_right": (h0 + third * ex, h0 + third * ex + Ls * up),
        "half": (mid - ex, mid + ex),
    }
    sleeve_l = nearest_to(0.5 * (L["sleeve_left_high"] + L["sleeve_left_low"]))
    sleeve_r = nearest_to(0.5 * (L["sleeve_right_high"] + L["sleeve_right_low"]))
    hem_mid = nearest_to(h0 + 0.01 * up)
    # Shoulder grasps a little in from the outer edge so the pinch lands on cloth.
    sh_l = nearest_to(L["shoulder_left"] + 0.02 * ex - 0.03 * up)
    sh_r = nearest_to(L["shoulder_right"] - 0.02 * ex - 0.03 * up)
    hem_l = nearest_to(hem_l_xy + 0.01 * ex + 0.01 * up)
    hem_r = nearest_to(hem_r_xy - 0.01 * ex + 0.01 * up)
    flags = set(variant.split("+"))
    unknown = flags - {"baseline", "shoulder_first", "hem2", "side1"}
    if unknown:
        raise ValueError(f"unknown plan variant flag(s) {unknown}")
    left = [("Left side: hem corner", hem_l), ("Left side: shoulder", sh_l)]
    right = [("Right side: hem corner", hem_r), ("Right side: shoulder", sh_r)]
    if "side1" in flags:
        # One grasp per side, halfway between the hem-corner and shoulder grasps (for wide bar
        # fingertips that hold a long stretch of the side edge).
        ml = 0.5 * (hem_l_xy + 0.01 * ex + np.asarray(L["shoulder_left"]) + 0.02 * ex)
        mr = 0.5 * (hem_r_xy - 0.01 * ex + np.asarray(L["shoulder_right"]) - 0.02 * ex)
        left, right = [("Left side: one grasp", nearest_to(ml))], [("Right side: one grasp", nearest_to(mr))]
    if "shoulder_first" in flags:
        left, right = left[::-1], right[::-1]
    if "hem2" in flags:
        # Hem up in two grasps, each at the middle of one half of the folded strip.
        q = W / 12.0
        hem = [("Hem up: left half", nearest_to(h0 - q * ex + 0.01 * up)),
               ("Hem up: right half", nearest_to(h0 + q * ex + 0.01 * up))]
    else:
        hem = [("Hem up to shoulders", hem_mid)]
    n = 2 + len(left) + len(right) + len(hem)
    seq = [("Left sleeve in", sleeve_l, "sleeve_left", False), ("Right sleeve in", sleeve_r, "sleeve_right", False)]
    seq += [(lab, v, "side_left", True) for lab, v in left] + [(lab, v, "side_right", True) for lab, v in right]
    seq += [(lab, v, "half", True) for lab, v in hem]
    return [(f"{i+1}/{n} {lab}", v, *lines[ln], ident) for i, (lab, v, ln, ident) in enumerate(seq)], lines


def ideal_after(xy_flat, steps_lines):
    """Apply each fold's reflection to the flat shirt in sequence (the 'perfect' result)."""
    xy = xy_flat.copy()
    out = []
    for name, (a, b, flap_point) in steps_lines:
        xy = metrics.reflect(xy, a, b, flap_point)
        out.append((name, xy.copy()))
    return out


GROUPS = [  # (fold name(s) checked after the group, step indices in the group, ideal index)
    (["sleeve_left", "sleeve_right"], [0, 1], 1),
    (["side_left"], [2, 3], 2),
    (["side_right"], [4, 5], 3),
    (["half"], [6], 4),
]


def main(video=True, lift_frac=0.55, overshoot=0.02, place_height=0.025, friction=0.7, perceive=False, tag="",
         stack_aware=True, shirt_kw=None, variant="baseline", targets="current", inspect="none", max_fixes=2,
         write_outputs=True, frame="robot", segment="saturation", all_layers=False,
         fix_after=("sleeve_right", "side_left", "side_right", "half"), table_friction=None, bar_width=0.0, traj="flat", height_ratio=1.0, carry_time=4.0,
         bar_on=("sleeve_left", "sleeve_right", "side_left", "side_right", "half")):
    """targets: "current" places each grasp at the reflection of where that point is now;
                "plan" places it where the plan (made from the flat shirt) says it should end up.
    inspect:    "none" | "camera" (head looks, as the real robot) | "oracle" (true silhouette;
                same planner, fast) -> after each fold group, look and do up to max_fixes fixes."""
    shirt_kw = dict(shirt_kw or {})
    shirt_kw.setdefault("friction", friction)
    shirt = tshirt(**shirt_kw)
    name = "stage3" + (f"_{tag}" if tag else "")
    m, d, bot, rec = make(cloth=shirt, video=f"{name}.mp4" if video else None)
    if table_friction is not None:  # e.g. a rubber mat (~1.0-1.5) instead of the 0.6 tabletop
        m.geom_friction[m.geom("table_top").id, 0] = table_friction
    cloth = ClothHandle(m, d, shirt)
    s = lambda t: say(rec, t)
    wall0 = time.time()

    s("Stage 3: fold a t-shirt (single arm, landmark-based plan)")
    bot.settle(1.0)
    xy0 = cloth.xy
    L_true = {k: cloth.xyz[i][:2].copy() for k, i in shirt.landmarks.items()}
    det_err = {}
    bev0 = None
    if perceive:
        s("Perceive: two head-camera looks, fused into a bird's-eye mask")
        det, bev0, contour = P.detect_with_head(m, d, bot, method=segment)
        L = P.as_plan_landmarks({k: v for k, v in det.items() if not k.startswith("_")})
        for k in ["armpit_left", "armpit_right", "shoulder_left", "shoulder_right", "hem_left", "hem_right"]:
            det_err[k] = round(100 * float(np.linalg.norm(L[k] - L_true[k])), 2)
            print(f"    detected {k}: error {det_err[k]:.1f} cm", flush=True)
        if write_outputs:
            import imageio.v2 as imageio
            imageio.imwrite(OUT / f"{name}_detected_landmarks.png", P.draw(bev0, det, contour))
    else:
        L = L_true
    steps, lines = plan_from_landmarks(L, cloth.nearest, variant=variant, frame=frame)

    # A fold may take several grasps of the same flap (e.g. hem corner, then shoulder).
    fold_order = ["sleeve_left", "sleeve_right", "side_left", "side_right", "half"]
    step_line = [next(n for n, (a, b) in lines.items() if np.array_equal(a, st[2]) and np.array_equal(b, st[3]))
                 for st in steps]
    steps_of = {n: [k for k, ln in enumerate(step_line) if ln == n] for n in fold_order}
    flap_step = {n: ks[0] for n, ks in steps_of.items()}
    ideal_steps = [(k, (*lines[k], xy0[steps[flap_step[k]][1]])) for k in fold_order]
    ideals = dict(ideal_after(xy0, ideal_steps))
    # Score a fold once its last grasp is done.
    ideal_for_step = [ln if k == steps_of[ln][-1] else None for k, ln in enumerate(step_line)]
    # Where the plan says each grasp point ends up (from the flat-shirt positions).
    plan_target = {k: metrics.reflect(xy0[st[1]][None], st[2], st[3], xy0[st[1]])[0] for k, st in enumerate(steps)}

    # Inspect-and-fix works only from what a camera could see.
    if inspect != "none":
        from fold import fixer
        if bev0 is None:
            bev0 = fixer.oracle_bev(xy0, shirt.tris, (len(np.arange(*P.GRID_Y, P.GRID_RES)), len(np.arange(*P.GRID_X, P.GRID_RES))))
        folds_seen = [(*lines[k], xy0[steps[flap_step[k]][1]]) for k in fold_order]
        ideal_bev = fixer.ideal_masks(bev0, folds_seen)

        def observe():
            if inspect == "camera":
                return P.look_bev(m, d, bot, method=segment)
            return fixer.oracle_bev(cloth.xy, shirt.tris, bev0.shape)

    log, fixes = [], []
    flat_area = metrics.area(metrics.footprint(xy0, shirt.tris))

    def score(label, k=None, err=float("nan"), extra=None):
        xy = cloth.xy
        entry = {"step": label, "grasp_to_target_cm": round(100 * err, 2),
                 "area_frac_of_flat": round(metrics.area(metrics.footprint(xy, shirt.tris)) / flat_area, 3),
                 "sim_time_s": round(d.time, 1)}
        if k is not None and ideal_for_step[k]:
            ideal = ideals[ideal_for_step[k]]
            entry["iou_vs_ideal"] = round(metrics.iou(metrics.footprint(xy, shirt.tris), metrics.footprint(ideal, shirt.tris)), 3)
            entry["mean_vertex_err_cm"] = round(100 * metrics.mean_vertex_error(xy, ideal), 2)
        entry.update(extra or {})
        print("   ", entry, flush=True)
        log.append(entry)
        return entry

    def top_snapshot(fname):
        if rec:
            bx = bot.base_pose()[0]
            bot.move_joints(0.8, lift=0.98)
            bot.move_joints(2.0, base_x=0.75)
            rec.snapshot(OUT / fname, camera=rec.top)
            bot.move_joints(2.0, base_x=bx)

    if rec:
        rec.snapshot(OUT / f"{name}_step0_top.png", camera=rec.top)
    groups = [(n, [k for x in n for k in steps_of[x]], j) for n, _, j in GROUPS]
    for names, idxs, ideal_k in groups:
        for k in idxs:
            label, vidx, a, b, ident = steps[k]
            if targets == "plan":
                target = plan_target[k]
            else:
                target = metrics.reflect(cloth.xyz[vidx][None, :2], a, b, cloth.xyz[vidx][:2])[0]
            dist = np.linalg.norm(target - cloth.xyz[vidx][:2])
            if dist < 0.02:
                s(f"{label}: already in place, skip")
                continue
            # Diagnostics: does the part that should stay put move (stack shift), and how far does
            # the flap land from its reflection (flap error)? Points within 2 cm of the line skipped.
            xy_b = cloth.xy
            ab = np.asarray(b, float) - np.asarray(a, float)
            side = lambda q: np.sign(ab[0] * (q[..., 1] - a[1]) - ab[1] * (q[..., 0] - a[0]))
            dline = np.abs(ab[0] * (xy_b[:, 1] - a[1]) - ab[1] * (xy_b[:, 0] - a[0])) / np.linalg.norm(ab)
            flap_v = (side(xy_b) == side(xy_b[vidx])) & (dline > 0.02)
            stay_v = (side(xy_b) != side(xy_b[vidx])) & (dline > 0.02)
            try:
                err = pick_place(bot, cloth, vidx, target, lift_frac=lift_frac, overshoot=overshoot,
                                 place_height=place_height, say=s, label=label, by_identity=ident,
                                 stack_aware=stack_aware, all_layers=all_layers,
                                 bar_width=bar_width if step_line[k] in bar_on else 0.0, traj=traj, height_ratio=height_ratio, carry_time=carry_time)
            except RuntimeError as e:
                s(str(e))
                err = float("nan")
            bot.settle(0.8)
            xy_a = cloth.xy
            diag = {"stack_shift_cm": round(100 * float(np.linalg.norm(xy_a[stay_v] - xy_b[stay_v], axis=1).mean()), 2)
                    if stay_v.any() else None,
                    "flap_err_cm": round(100 * float(np.linalg.norm(
                        xy_a[flap_v] - metrics.reflect(xy_b[flap_v], a, b, xy_b[vidx]), axis=1).mean()), 2)
                    if flap_v.any() else None}
            entry = score(label, k, err, extra=diag)
            if rec:
                rec.stats = f"IoU vs ideal: {entry.get('iou_vs_ideal', '-')}"
                # Step aside so the arm doesn't hide the shirt (the real robot must do this to inspect).
                top_snapshot(f"{name}_step{k+1}_top.png")
        if inspect == "none" or not any(n in fix_after for n in names):
            continue
        grp_lines = [(*lines[n], xy0[steps[flap_step[n]][1]]) for n in names]
        for j in range(max_fixes):
            s(f"Inspect after {'+'.join(names)}")
            fix = fixer.plan_fix(observe(), ideal_bev[ideal_k], grp_lines)
            if fix is None:
                s("Inspect: fold looks right")
                break
            if not (bot.reachable(np.r_[fix["pick"], 0.8]) and bot.reachable(np.r_[fix["target"], 0.8])):
                s("Inspect: fix out of reach, skip")
                break
            label = f"Fix {'+'.join(names)} #{j+1} ({fix['mode']})"
            try:
                err = pick_place(bot, cloth, cloth.nearest(fix["pick"]), fix["target"], lift_frac=lift_frac,
                                 overshoot=0.0, place_height=place_height, say=s, label=label,
                                 by_identity=False, stack_aware=stack_aware, all_layers=all_layers)
            except RuntimeError as e:
                s(str(e))
                err = float("nan")
            bot.settle(0.8)
            k_last = idxs[-1]
            entry = score(label, k_last, err, {k2: fix[k2] for k2 in ("mode", "excess_cm2", "depth_cm")})
            fixes.append(entry)

    xy = cloth.xy
    final_mask = metrics.footprint(xy, shirt.tris)
    goal_mask = metrics.footprint(ideals["half"], shirt.tris)
    ys, xs = np.nonzero(final_mask)
    bbox = ((xs.max() - xs.min()) * metrics.RES, (ys.max() - ys.min()) * metrics.RES)
    gy, gx = np.nonzero(goal_mask)
    gbox = ((gx.max() - gx.min()) * metrics.RES, (gy.max() - gy.min()) * metrics.RES)
    steps_iou = {e["step"]: e["iou_vs_ideal"] for e in log if "iou_vs_ideal" in e and not e["step"].startswith("Fix")}
    result = {
        "final_iou_vs_ideal": round(metrics.iou(final_mask, goal_mask), 3),
        "final_mean_vertex_err_cm": round(100 * metrics.mean_vertex_error(xy, ideals["half"]), 2),
        "final_footprint_cm": [round(100 * bbox[0], 1), round(100 * bbox[1], 1)],
        "ideal_footprint_cm": [round(100 * gbox[0], 1), round(100 * gbox[1], 1)],
        "area_frac_of_flat": round(metrics.area(final_mask) / flat_area, 3),
        "rectangularity": round(metrics.area(final_mask) / (bbox[0] * bbox[1]), 3),
        "stack_height_cm": round(100 * (cloth.xyz[:, 2].max() - cloth.xyz[:, 2].min()), 2),
        "exploded": bool(not np.isfinite(cloth.xyz).all() or np.abs(cloth.xyz).max() > 5),
        "n_fixes": len(fixes),
        "failed_grasps": sum(1 for e in log if e["grasp_to_target_cm"] != e["grasp_to_target_cm"]),
        "detection_err_cm": det_err,
        "params": {"lift_frac": lift_frac, "overshoot": overshoot, "place_height": place_height,
                   "perceive": perceive, "stack_aware": stack_aware, "variant": variant,
                   "targets": targets, "inspect": inspect, "max_fixes": max_fixes, "frame": frame, "segment": segment, "all_layers": all_layers, "fix_after": list(fix_after),
                   "shirt": {k: (list(v) if isinstance(v, tuple) else v) for k, v in shirt_kw.items()}},
        "step_iou": steps_iou,
        "sim_time_s": round(d.time, 1),
        "wall_time_s": round(time.time() - wall0, 1),
        "steps": log,
    }
    s(f"Done: IoU vs ideal fold {result['final_iou_vs_ideal']:.2f}, footprint {result['final_footprint_cm'][0]:.0f} x {result['final_footprint_cm'][1]:.0f} cm")
    if rec:
        rec.hold(2.5)
        rec.snapshot(OUT / f"{name}_final.png")
        bot.move_joints(0.8, lift=0.98)
        bot.move_joints(2.0, base_x=0.75)
        rec.snapshot(OUT / f"{name}_final_top.png", camera=rec.top)
        rec.close()
    if write_outputs:
        print(json.dumps({k: v for k, v in result.items() if k != "steps"}, indent=2))
        (OUT / f"{name}_result.json").write_text(json.dumps(result, indent=2))
        np.save(OUT / f"{name}_final_xyz.npy", cloth.xyz)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--perceive", action="store_true", help="plan from head-camera landmark detection instead of ground truth")
    ap.add_argument("--lift-frac", type=float, default=0.55)
    ap.add_argument("--overshoot", type=float, default=0.02)
    ap.add_argument("--place-height", type=float, default=0.025)
    ap.add_argument("--friction", type=float, default=0.7, help="cloth friction coefficient")
    ap.add_argument("--fixed-release", action="store_true", help="release at a fixed height instead of just above the existing stack")
    ap.add_argument("--stack-aware", action="store_true", help=argparse.SUPPRESS)  # kept for old commands; now the default
    ap.add_argument("--variant", default="baseline", help='"baseline", or flags joined by "+": shoulder_first, hem2')
    ap.add_argument("--targets", default="current", choices=["current", "plan"])
    ap.add_argument("--inspect", default="none", choices=["none", "camera", "oracle"])
    ap.add_argument("--max-fixes", type=int, default=2)
    ap.add_argument("--fix-after", default="sleeve_right,side_left,side_right,half",
                    help="comma list of folds to inspect after (sleeve_right = both sleeves)")
    ap.add_argument("--frame", default="robot", choices=["robot", "shirt"])
    ap.add_argument("--segment", default="saturation", choices=["saturation", "table"])  # "reference" needs an empty-table look: see perception_colors.py
    ap.add_argument("--all-layers", action="store_true", help="a pinch holds every cloth layer under the fingers")
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="rotate the shirt on the table")
    ap.add_argument("--color", default=None, help='shirt rgba, e.g. "0.08 0.08 0.08 1"')
    ap.add_argument("--traj", default="flat", choices=["flat", "gfold", "rpath"], help="carry path (gfold = gravity-based fold)")
    ap.add_argument("--height-ratio", type=float, default=1.0)
    ap.add_argument("--carry-time", type=float, default=4.0)
    ap.add_argument("--table-friction", type=float, default=None, help="tabletop friction (default 0.6; rubber mat ~1.2)")
    ap.add_argument("--bar-width", type=float, default=0.0, help="wide bar fingertips of this length (m)")
    ap.add_argument("--bar-on", default="sleeve_left,sleeve_right,side_left,side_right,half")
    ap.add_argument("--from-run", default=None,
                    help="recorded run dir (real robot or ROS sim): lay the shirt where that run detected it")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    shirt_kw = {"yaw": np.radians(a.yaw_deg), **({"rgba": a.color} if a.color else {})}
    if a.from_run:
        from fold.runs import shirt_kw_from_run

        shirt_kw.update(shirt_kw_from_run(a.from_run))
        print(f"shirt from run {a.from_run}: {shirt_kw}", flush=True)
    main(video=not a.no_video, lift_frac=a.lift_frac, overshoot=a.overshoot, place_height=a.place_height,
         friction=a.friction, perceive=a.perceive, tag=a.tag, stack_aware=not a.fixed_release,
         variant=a.variant, targets=a.targets, inspect=a.inspect, max_fixes=a.max_fixes, frame=a.frame,
         segment=a.segment, all_layers=a.all_layers, fix_after=tuple(a.fix_after.split(",")),
         traj=a.traj, height_ratio=a.height_ratio, carry_time=a.carry_time, table_friction=a.table_friction,
         bar_width=a.bar_width, bar_on=tuple(a.bar_on.split(",")), shirt_kw=shirt_kw)
