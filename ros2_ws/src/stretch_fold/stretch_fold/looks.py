"""Head looks at the shirt: observe (floor mask), the front look, perceive (landmarks)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from stretch_fold import geometry as G
from stretch_fold import perception as P


def shirt_problems(det, collar_first=False):
    """Sanity checks on fitted shirt landmarks (plan frame, robot at y = 0, cloth at y < 0).
    collar_first: the shirt is laid collar toward the robot (fold_style:=triangle)."""
    problems = []
    hem_y = 0.5 * (det["hem_left"][1] + det["hem_right"][1])
    sh_y = 0.5 * (det["shoulder_left"][1] + det["shoulder_right"][1])
    if collar_first != (sh_y > hem_y):  # nearer the robot = larger y
        problems.append("shoulders are not nearer the robot than the hem" if collar_first
                        else "hem is not nearer the robot than the shoulders")
        return problems
    depth = abs(hem_y - sh_y)
    # A template fitted the wrong way round puts the collar on the hem and bunches the shoulders
    # (run 130658: collar at 1% of the hem->shoulder depth, shoulders 0.27 of the hem width; good
    # fits: ~100% and ~0.5) or collapses the hem (run 133209: hem corners 1 cm apart).
    if "collar_center" in det:
        frac = (hem_y - det["collar_center"][1]) / (hem_y - sh_y)
        if frac < 0.5:
            problems.append(f"collar on the hem side ({100 * frac:.0f}% of the way to the shoulders)")
    hem_w = abs(det["hem_right"][0] - det["hem_left"][0])
    sh_w = abs(det["shoulder_right"][0] - det["shoulder_left"][0])
    if hem_w < 0.5 * depth:
        problems.append(f"hem {100 * hem_w:.0f} cm wide for a {100 * depth:.0f} cm long shirt")
    elif sh_w / hem_w < 0.35:
        problems.append(f"shoulders {100 * sh_w:.0f} cm apart for a {100 * hem_w:.0f} cm hem")
    return problems


class LookMixin:
    """Looking at the cloth (FoldTask)."""

    # ---- perception
    ARM_MASK_R = 0.07  # m around the wrist-gripper line cleared from each look

    def look_from(self, bx):
        """A front look from base x = bx (plan frame), aimed at the model's centre along x and the
        usual front_look_target_y, so the whole shirt stays in view."""
        try:
            _, h = self.io.lookup(self.io.base_frame, "link_head_tilt")
        except Exception:  # noqa: BLE001
            h = np.array([0.0, 0.0, 1.30])
        cx = float(self._cloud()[:, 0].mean())
        dx, dy = cx - bx - h[0], self.front_ty - h[1]
        pan = math.atan2(dy, dx)
        tilt = -math.atan2(h[2] - self.table_z, math.hypot(dx, dy))
        return (float(bx), float(pan), float(np.clip(tilt, -1.45, 0.0)))

    LOOK_FROM_GRASP_M = 0.15  # m: a grasp this far along from the last look gets a new look from there

    def observe(self, purpose="verify", looks=None, next_look=False):
        """One observation: a head look (or several) -> the cloth's bird's-eye mask. next_look: what
        follows stows the arm for driving anyway (a Reposition), so the arm stays in the look pose
        instead of turning down for a grasp (after_look)."""
        bev = None
        self.n_obs = getattr(self, "n_obs", 0) + 1
        for i, look in enumerate(looks or self.looks):
            rgb, K, R, t = self.io.head_look(*look)
            self.last_look_bx = float(look[0])
            self.look_base = np.asarray(self.io.base_xy_yaw(), float)  # where the base stood for it
            arm = self.io.arm_polyline()  # where the robot's own wrist and gripper are for this look
            if self.rl:
                self.rl.capture(rgb, K, R, t, obs=self.n_obs, look=i, look_cmd=list(look), purpose=purpose,
                                base=self.io.base_xy_yaw(), table_z=self.table_z, segment="table_depth",
                                depth=self.io.last_aligned_depth)
            m, R, deg, dbg = P.segment_floor(rgb, self.io.last_aligned_depth, K, R, t, self.table_z, look_x=look[0])
            self.ev("segment", obs=self.n_obs, look=i, table_px=dbg["table_px"], cloth_px=dbg["cloth_px"],
                    table_lab=dbg["table_lab"], thr=dbg["thr"])
            self.ev("level_camera", obs=self.n_obs, look=i, correction_deg=deg)
            self.log.info(f"segment obs {self.n_obs} look {i}: table {dbg['table_px']} px, cloth {dbg['cloth_px']} px, "
                          f"colour threshold {dbg['thr']:.1f}; camera re-levelled {deg:+.2f} deg")
            seg_bgr = cv2.cvtColor(P.draw_segmentation(rgb, m, dbg), cv2.COLOR_RGB2BGR)
            self.view.seg_thumb = cv2.resize(cv2.rotate(seg_bgr, cv2.ROTATE_90_CLOCKWISE), None, fx=0.3, fy=0.3)
            if self.out:
                cv2.imwrite(str(self.out / f"segment_obs{self.n_obs}_look{i}.jpg"), seg_bgr)
            b, _ = G.birdseye(m, K, R, t, self.table_z, *self.grid)
            if arm is not None:
                # The robot's own wrist and gripper (white/grey, low over the floor at a front look,
                # further out when the retract stops short) segment as cloth: run 143933 saw
                # "cloth" 9 cm from the drive line and refused to Reposition.
                near = G.near_polyline(arm, *self.grid, self.ARM_MASK_R)
                if (b & near).any():
                    self.ev("arm_masked", obs=self.n_obs, look=i, cells=int((b & near).sum()))
                b &= ~near
            bev = b if bev is None else (bev | b)
        if bev is not None:
            # Gaps are bridged only once something is folded: the flat shirt's inward corners
            # (shoulders, armpits) are landmarks, and closing rounds them off (up to 3 cm, run 20261208-132928).
            close = getattr(self, "cloth_close_m", 0.0) if getattr(self, "folds_done", None) else 0.0
            bev, dropped = G.cloth_components(bev, int(round(close / self.grid[2])))
            if dropped:
                gx, gy, res = self.grid
                at = [[round(gx[0] + c * res, 3), round(gy[0] + r * res, 3)] for _, (r, c) in dropped]
                self.ev("blobs_dropped", obs=self.n_obs, cells=[n for n, _ in dropped], at=at)
                self.log.warn("not the shirt (apart from the largest piece), ignored: "
                              + ", ".join(f"{n} cells at ({x:+.2f}, {y:+.2f})" for (n, _), (x, y) in zip(dropped, at)))
        if not next_look:
            self.io.after_look()
        return bev

    def base_moved_since_look(self, tol=0.02, tol_yaw=0.03):
        """Has the base moved (> tol m or tol_yaw rad) since the last look?"""
        b0 = getattr(self, "look_base", None)
        if b0 is None:
            return False
        b = np.asarray(self.io.base_xy_yaw(), float)
        return bool(np.linalg.norm(b[:2] - b0[:2]) > tol or abs((b[2] - b0[2] + math.pi) % (2 * math.pi) - math.pi) > tol_yaw)

    def looks_for(self, k):
        """The look before step k's grasp: from the grasp's base x when that is more than
        LOOK_FROM_GRASP_M along from the default look (None: the default looks)."""
        gx = float(np.asarray(self.steps[k]["grasp"], float)[0])
        bx = float(self.looks[0][0]) if self.looks else 0.0
        return [self.look_from(gx)] if abs(gx - bx) > self.LOOK_FROM_GRASP_M else None

    def front_look(self):
        """The one head look from the parking spot, straight out over the arm side at
        front_look_target_y. The arm is lowered (below the camera's line of sight) and the gripper
        turned along the base, so it hides as little of the cloth as possible."""
        try:
            _, h = self.io.lookup(self.io.base_frame, "link_head_tilt")
        except Exception:  # noqa: BLE001
            h = np.array([0.0, 0.0, 1.30])
        self.io.look_lift = self.front_lift
        self.io.look_yaw = 1.57
        self.io.clear_lift = None if self.io.base_clear_lift is None else max(self.io.base_clear_lift, self.front_lift)
        pan = math.atan2(self.front_ty - h[1], 0.0 - h[0])
        tilt = -math.atan2(h[2] - self.table_z, math.hypot(h[0], self.front_ty - h[1]))
        return [(0.0, float(pan), float(np.clip(tilt, -1.45, 0.0)))]

    def perceive(self):
        self.looks = self.front_look()
        self.log.info("head look for surface z %.3f m: " % self.table_z
                      + ", ".join(f"(base_x {b:+.2f}, pan {p:+.2f}, tilt {t:+.2f})" for b, p, t in self.looks))
        self.ev("looks", looks=self.looks, table_z=self.table_z)
        bev = self.observe(purpose="perceive")
        det, contour = P.landmarks_from_mask(bev, expect_angle_deg=self.shirt_angle)
        need = ("hem_left", "hem_right", "armpit_left", "armpit_right", "shoulder_left", "shoulder_right",
                "sleeve_left_end", "sleeve_right_end")
        missing = [k for k in need if k not in det]
        problems = [f"missing {', '.join(missing)}"] if missing else []
        if det.get("_template_iou", 0) < self.shirt_min_iou:
            problems.append(f"template fit {det.get('_template_iou', 0):.2f} < {self.shirt_min_iou:.2f}")
        if not missing:
            problems += shirt_problems(det, collar_first=True)
        if problems:
            self.ev("perceive_rejected", problems=problems, template_iou=det.get("_template_iou"))
            self.log.error("shirt landmarks rejected (" + "; ".join(problems) + "): re-perceiving")
            if self.out:
                cv2.imwrite(str(self.out / f"rejected_shirt_obs{self.n_obs}.png"),
                            cv2.cvtColor(P.draw(bev, det, contour), cv2.COLOR_RGB2BGR))
            return False
        self.landmarks = P.as_plan_landmarks({k: v for k, v in det.items() if not k.startswith("_")})
        self.ev("perceive", obs=self.n_obs, landmarks=self.landmarks, mask_cells=int(bev.sum()),
                angle_deg=det.get("_angle_deg"), template_iou=det.get("_template_iou"))
        self.bev0 = self.last_obs = bev
        self.flat_pts = G.mask_points(bev, *self.grid)
        self.log.info("landmarks: " + ", ".join(f"{k}=({v[0]:.3f},{v[1]:.3f})" for k, v in self.landmarks.items()))
        if self.out:
            cv2.imwrite(str(self.out / "detected_landmarks.png"), cv2.cvtColor(P.draw(bev, det, contour), cv2.COLOR_RGB2BGR))
        return True
