"""Post-lift grasp check: finger position against the empty close, and the gripper camera."""

from __future__ import annotations

import json

import cv2
import numpy as np

from stretch_fold import grasp_vision as GV
from stretch_fold import runlog as RL


class GraspCheckMixin:
    """Did the pinch close on cloth? (FoldTask)"""

    # ---- grasp check
    FINGER_DEPTH = 0.10  # m: in the air, gripper-camera pixels nearer than this (or too near to read) are fingers

    def calibrate_gripper(self):
        """Close the gripper in the air and record where the fingers stop with nothing in them. With
        the gripper camera on, also which of its pixels the closed fingers cover (finger_px): the
        grasp check's reference frame is taken with the gripper open (vision_reference), so those
        pixels see the surface there and the fingers in the check."""
        if self.grasp_check == "none":
            return True
        self.io.gripper(True)
        self.grip_empty = self.io.gripper_pos()
        closed = self._gripper_depth()
        self.io.gripper(False)
        opened = self._gripper_depth()
        self.finger_px = None
        if closed is not None and opened is not None and np.shape(closed) == np.shape(opened):
            near = lambda d: ~np.isfinite(d) | (d < self.FINGER_DEPTH)
            self.finger_px = near(closed) & ~near(opened)
            self.ev("finger_pixels", n=int(self.finger_px.sum()))
        self.ev("gripper_calibration", empty=self.grip_empty, margin=self.grasp_held_margin)
        self.log.info(f"gripper empty-close position {self.grip_empty:.3f} "
                      f"(held if > {self.grip_empty + self.grasp_held_margin:.3f})")
        return True

    def holding(self, label=""):
        """Post-lift grasp check, after closing at the surface and lifting grasp_check_lift.
        True/False, None if the check is off or uncalibrated; the reason for False is left in
        self.last_grasp_reason. Two signals:

        fingers  closed again after the lift, the fingers stop more than the threshold short of the
                 empty close. The SG3 gripper's overload sentry eases the goal open once a squeeze
                 stalls, so without the second close a pinch of carpet or cloth that slid out during the
                 lift leaves the fingers where they were. The second close and the reading follow the
                 same sequence as calibrate_gripper, so both readings see the same backoff. Before the
                 first held grasp the threshold is pinch_min_delta (4x the empty-close noise); with
                 pinch_calibration the first held grasp then sets it to pinch_margin_frac of its own
                 reading. A tee's hem reads ~0.01 rad above empty, but a single sleeve only ~0.0006,
                 inside the empty-close noise.
        vision   the gripper camera sees cloth between the fingertips and the surface: compared with
                 the empty-gripper frame from just before the grasp (vision_reference), cloth hides
                 the surface under the gripper (grasp_vision.hidden_area). Looked at on every grasp.

        grasp_vision:=require: the camera decides; with no usable image the grasp is kept (the fingers
        cannot rule out thin cloth). log: the fingers decide, the camera is only recorded. none: fingers."""
        self.last_grasp_reason = None
        if self.grasp_check == "none" or self.grip_empty is None:
            return None
        self.io.gripper(True)
        q = self.io.gripper_pos()
        calibrating = self.pinch_calibration and not self.margin_calibrated
        thr = self.pinch_min_delta if calibrating else self.grasp_held_margin
        delta = q - self.grip_empty
        fingers = delta > thr
        vision, vis = (None, {})
        if self.grasp_vision != "none":
            vision, vis = self.gripper_vision(label)
        if self.grasp_vision == "require" and vision is not None:
            held, decided = vision, "camera"
        elif self.grasp_vision == "require":
            # No usable camera image. A thin sleeve barely moves the fingers (0.0006 rad on
            # 2026-12-01, inside the empty-close noise), so "fingers empty" proves nothing: keep
            # the grasp rather than drop a good one; Verify still checks the fold afterwards.
            held, decided = True, "fingers" if fingers else "unchecked"
        else:
            held, decided = fingers, "fingers"
        reason = None if held else ("vision_empty" if fingers else "empty")
        self.last_grasp_reason = reason
        self.ev("grasp_check", step=label, finger=q, empty=self.grip_empty, margin=thr, fingers=fingers,
                vision=vision, vision_info=vis, held=held, decided_by=decided, reason=reason, calibrating=calibrating)
        self.log.info(f"grasp check {label}: finger {q:.4f} vs empty {self.grip_empty:.4f} (thr {thr:.4f})"
                      + ("" if vision is None else f", gripper camera {vis.get('area_cm2', 0):.1f} cm2 of the surface hidden")
                      + f" -> {'HELD' if held else 'EMPTY (' + reason + ')'} [{decided}]")
        if decided == "unchecked":
            self.log.warn(f"grasp check {label}: no gripper-camera image and the fingers cannot feel thin cloth; "
                          "assuming held (is the D405 publishing?)")
        if held and fingers and calibrating:
            self.grasp_held_margin = max(self.pinch_min_delta, self.pinch_margin_frac * delta)
            self.margin_calibrated = True
            self.ev("grasp_margin_calibrated", step=label, delta=delta, margin=self.grasp_held_margin,
                    vision=vision)
            self.log.info(f"grasp threshold calibrated on {label}: cloth reads {delta:.4f} above empty -> "
                          f"later grasps held if > {self.grasp_held_margin:.4f}")
        return held

    def record_gripper_frame(self, label, phase):
        """Raw gripper-camera depth at the closed pinch, before any lift, saved for building a
        no-lift grasp check offline (captures/grip_NNN_<phase>_depth.png, uint16 mm, + .json with
        K, the camera pose and the grasp centre in the plan frame). Verify after the step labels it
        (did the flap fold?). Recording only: never fails or delays the fold by more than ~1 s."""
        if not self.rl or self.grasp_vision == "none":
            return
        try:
            depth, K, R, t = self.io.capture_gripper_depth(timeout=1.0)
            gc = self.io.grasp_point()
            self.n_gripframe = getattr(self, "n_gripframe", 0) + 1
            name = f"grip{self.n_gripframe:03d}_{phase}"
            cap = self.rl.dir / "captures"
            cap.mkdir(exist_ok=True)
            mm = np.nan_to_num(np.asarray(depth, float) * 1000.0, nan=0.0)
            cv2.imwrite(str(cap / f"{name}_depth.png"), np.clip(mm, 0, 65535).astype(np.uint16))
            (cap / f"{name}.json").write_text(json.dumps(RL._jsonable(
                {"K": K, "R": R, "t": t, "grasp": gc, "step": label, "phase": phase})))
            self.ev("gripper_frame", name=name, step=label, phase=phase)
        except Exception as e:  # noqa: BLE001
            self.ev("gripper_frame", step=label, phase=phase, error=f"{type(e).__name__}: {e}")

    def _save_gripper_depth(self, name, depth, K, R, t, gc, label):
        """Raw gripper-camera depth (captures/<name>_depth.png, uint16 mm) + .json, for offline tuning."""
        if not self.rl:
            return
        try:
            cap = self.rl.dir / "captures"
            cap.mkdir(exist_ok=True)
            mm = np.nan_to_num(np.asarray(depth, float) * 1000.0, nan=0.0)
            cv2.imwrite(str(cap / f"{name}_depth.png"), np.clip(mm, 0, 65535).astype(np.uint16))
            (cap / f"{name}.json").write_text(json.dumps(RL._jsonable({"K": K, "R": R, "t": t, "grasp": gc, "step": label})))
        except Exception:  # noqa: BLE001  (recording only)
            pass

    def _gripper_depth(self):
        try:
            return self.io.capture_gripper_depth()[0]
        except Exception:  # noqa: BLE001  (no camera: no finger mask)
            return None

    def vision_reference(self, label, z_grasp):
        """Before a grasp goes down: one gripper-camera frame at hover, gripper open and empty.
        holding() compares the lifted frame with it (grasp_vision.hidden_area, rescaled for the
        height difference), leaving out the pixels the closed fingers cover (finger_px). Going to
        the check height and closing for it cost ~5 s a grasp."""
        self._vision_ref = None
        if self.grasp_check == "none" or self.grasp_vision == "none":
            return
        io = self.io
        try:
            self._vision_ref = (*io.capture_gripper_depth(), io.grasp_point())
        except Exception as e:  # noqa: BLE001  (no camera / no TF: the check then keeps the grasp)
            self.log.warn(f"{label}: no gripper-camera reference frame ({type(e).__name__}: {e})")
            self.ev("vision_reference", step=label, error=f"{type(e).__name__}: {e}")
        else:
            self.n_visref = getattr(self, "n_visref", 0) + 1
            self._save_gripper_depth(f"visref{self.n_visref:03d}", *self._vision_ref, label)
            self.ev("vision_reference", step=label, name=f"visref{self.n_visref:03d}")

    def gripper_vision(self, label):
        """(held?, info) from the lifted gripper-camera frame against the empty-gripper reference
        taken before the grasp (vision_reference): True/False, or None if unusable."""
        ref = getattr(self, "_vision_ref", None)
        if ref is None:
            return None, {"error": "no reference frame from before the grasp"}
        try:
            depth, K, R, t = self.io.capture_gripper_depth()
            gc = self.io.grasp_point()
        except Exception as e:  # noqa: BLE001  (no camera / no TF: decide on the fingers)
            self.log.warn(f"gripper camera unavailable ({type(e).__name__}: {e}); grasp check uses the fingers only",
                          throttle_duration_sec=60.0)
            return None, {"error": str(e)}
        self._save_gripper_depth(f"vischk{getattr(self, 'n_visref', 0):03d}", depth, K, R, t, gc, label)
        d0, K0, R0, t0, g0 = ref
        if np.shape(d0) != np.shape(depth):
            return None, {"error": f"reference {np.shape(d0)} and check {np.shape(depth)} frames differ in size"}
        r = GV.hidden_area(d0, depth, K0, R0, t0, g0, radius=self.vision_radius,
                           exclude=getattr(self, "finger_px", None))
        if r is None:
            return None, {"error": "too few surface points under the gripper in the reference frame"}
        info = {k: v for k, v in r.items() if k != "mask"}
        info["lift_cm"] = round(100 * float(gc[2] - g0[2]), 1)  # ~0 when the check looks from where ref did
        if self.out:
            try:
                self.n_gripcam = getattr(self, "n_gripcam", 0) + 1
                name = f"gripcam_{self.n_gripcam:02d}_{label.split()[0].replace('/', 'of')}.png"
                cv2.imwrite(str(self.out / name), GV.debug_image(depth, r))
                info["image"] = name
            except Exception:  # noqa: BLE001
                pass
        return r["area_cm2"] >= self.vision_min_area_cm2, info
