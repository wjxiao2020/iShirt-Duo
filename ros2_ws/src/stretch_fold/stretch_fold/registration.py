"""Keeping the fold model on the cloth: rigid registration of the predicted cloth onto a look."""

from __future__ import annotations

import math

import numpy as np

from stretch_fold import geometry as G


class RegistrationMixin:
    """Line the fold model up with what the camera sees (FoldTask)."""

    @staticmethod
    def _rigid_fit(a, b):
        """Rigid 2D map (rotation + shift) taking points a onto b (least squares): (f(xy), dyaw)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca).T @ (b - cb)
        th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        return (lambda xy: (np.atleast_2d(np.asarray(xy, float)) - ca) @ R.T + cb), th

    def centre_on(self, obs, why):
        """Move the fold model so its cloth's centre sits on the centre of the cloth in obs, if that
        overlays them better: a first guess for realign after a long drive (run 20261202-132333:
        11 cm and 8 deg off after the move to the hem, past realign's search). Returns the shift."""
        seen = G.mask_points(obs, *self.grid)
        cloud = self._cloud()
        if len(seen) < 50 or not len(cloud):
            return None
        d = seen.mean(0) - cloud.mean(0)
        res = self.grid[2]
        before = G.iou(G.raster(cloud, *self.grid), obs)
        after = G.iou(G.raster(cloud + d, *self.grid), obs)
        self.ev("centre_on", why=why, shift=d, iou_before=before, iou_after=after, applied=bool(after > before))
        self.log.info(f"{why}: model centre onto the seen cloth: {100 * np.linalg.norm(d):.1f} cm, "
                      f"IoU {before:.2f} -> {after:.2f}" + ("" if after > before else " (not applied)"))
        if after > before:
            self.transform_model(lambda xy: xy + d)
            return d
        return None

    def realign(self, obs, why, max_rot_deg=8.0):
        """Line the fold model (cloth, fold lines, grasp points) up with the cloth in obs: the rigid
        shift/turn that best overlays them (G.register). Corrects base slip and a shirt tugged by
        the last fold. Applied only when it clearly helps and is not at the search limit. Returns
        the registration (JSON-ready) for plan.json."""
        reg = G.register(self._cloud(), obs, *self.grid, max_rot_deg=max_rot_deg)
        shift = math.hypot(reg["dx"], reg["dy"])
        at_limit = shift > 0.095 or abs(math.degrees(reg["dyaw"])) > max_rot_deg - 0.5
        apply = not at_limit and reg["iou_after"] > reg["iou_before"] + 0.02 and reg["iou_after"] > 0.4
        self.ev("realign", why=why, **{k: v for k, v in reg.items() if k != "c0"}, shift=shift, applied=apply)
        self.log.info(f"{why}: model vs camera IoU {reg['iou_before']:.2f} -> {reg['iou_after']:.2f} after "
                      f"{100 * shift:.1f} cm, {math.degrees(reg['dyaw']):+.1f} deg" + ("" if apply else " (not applied)"))
        if at_limit:
            self.log.warn(f"{why}: registration hit its search limit; not applying it")
        elif apply:
            self.transform_model(lambda xy: G.apply_rigid(xy, reg["c0"], reg["dx"], reg["dy"], reg["dyaw"]))
        elif reg["iou_before"] < 0.4:
            self.log.warn(f"{why}: the folded shirt does not match the camera view well; the next "
                          "grasps snap onto the observed cloth")
        self.realigned_folds = len(self.folds_done)
        return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in reg.items()}

    def transform_model(self, f):
        """Apply a plan-frame point map f to the fold model (unfolded cloud, fold lines, grasps)."""
        one = lambda p: f(np.asarray(p, float)[None])[0]
        self.flat_pts = f(self.flat_pts)
        self.folds = [(one(a), one(b), one(c)) for a, b, c in self.folds]
        for st in self.steps:
            if st.get("close_dir") is not None:  # a direction: turned by f, not shifted
                d = one(np.asarray(st["grasp"], float) + st["close_dir"]) - one(st["grasp"])
                st["close_dir"] = d / max(float(np.linalg.norm(d)), 1e-9)
            st["grasp"] = one(st["grasp"])
            if st.get("anchor") is not None:
                st["anchor"] = one(st["anchor"])
        self.landmarks = {k: one(v) for k, v in self.landmarks.items()}
        self.bev0 = G.raster(self.flat_pts, *self.grid)
        self._save()
