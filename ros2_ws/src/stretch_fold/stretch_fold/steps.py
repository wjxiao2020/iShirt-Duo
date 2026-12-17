"""One fold step: choose the grasp on the cloth as seen, pick, carry, place, then verify."""

from __future__ import annotations

import time

import cv2
import numpy as np

from stretch_fold import geometry as G
from stretch_fold import refind as RF
from stretch_fold.arm import PITCH_DOWN, TURN_DOWN_Z
from stretch_fold.errors import GraspMiss, Unreachable


class StepMixin:
    """Pick-place steps (FoldTask)."""

    # ---- execution
    def _cloud(self, extra_fold=None):
        folds = [self.folds[i] for i in self.folds_done] + ([self.folds[extra_fold]] if extra_fold is not None else [])
        return G.apply_folds(self.flat_pts, folds)

    def grasp_z(self, n_grasp, pitch=PITCH_DOWN):
        """Grasp-centre height for a pinch through n_grasp layers (the same at every wrist pitch)."""
        return self.table_z + 0.004 + (n_grasp - 1) * self.layer_t + self.grasp_dz

    PITCH_TURN_Z = TURN_DOWN_Z  # m above the surface: lowest grasp-centre height for turning the wrist mid-carry

    PLACE_SHORT_MAX = 0.05  # m: a place point past reach may land this much short of the target, no more

    REACH_STEP = 0.005

    def place_goal(self, grasp_xy, target_xy, goal, pitch, z):
        """The place point the arm can actually reach at `pitch` (and base_keepout or more from the
        base: a flap laid closer goes against the base): the overshoot goal if it is in reach, else the farthest point back along goal -> target -> grasp that is, up to
        PLACE_SHORT_MAX short of the target. None if even that is out of reach.
        Run 141120: the reach check passed the target, the 2 cm overshoot past it needed
        extension 0.532 (> 0.52 + 0.01), the glide raised mid-carry and the sleeve dropped. A place
        point placed short is logged (place_clipped), never silent."""
        grasp_xy, target_xy, goal = (np.asarray(v, float) for v in (grasp_xy, target_xy, goal))
        ok = lambda xy: self._out(xy) >= self.base_keepout() - 1e-9 and self.io.reachable(np.r_[xy, z], pitch=pitch)
        if ok(goal):
            return goal
        over = float(np.linalg.norm(goal - target_xy))
        back = (target_xy - goal) / over if over > 1e-9 else np.zeros(2)
        travel = target_xy - grasp_xy
        d = travel / max(float(np.linalg.norm(travel)), 1e-9)
        for i in range(1, int(round((over + self.PLACE_SHORT_MAX) / self.REACH_STEP)) + 1):
            s = i * self.REACH_STEP
            xy = goal + s * back if s <= over else target_xy - (s - over) * d
            if ok(xy):
                return xy
        return None

    def pick_place(self, grasp_xy, target_xy, label, kind="step", low=False, close_dir=None):
        """low=True grasps at single-layer height whatever the fold model predicts (used on the
        retry after an empty grasp: a pinch closed above the cloth is the usual cause). close_dir:
        the plan-frame direction the jaws close along (across the edge), set at hover and held
        through the carry and the release."""
        cell = self.grid[2] ** 2
        cloud = self._cloud()
        grasp_xy, target_xy = np.asarray(grasp_xy, float), np.asarray(target_xy, float)
        travel = target_xy - grasp_xy
        dist = float(np.linalg.norm(travel))
        if dist < 0.02:
            self.log.info(f"{label}: already in place, skip")
            return True
        goal = target_xy + self.overshoot * travel / dist
        pitches = self.step_pitches(grasp_xy, target_xy)
        if pitches is None:
            raise Unreachable(f"{label}: grasp {np.round(grasp_xy, 3)} or place {np.round(target_xy, 3)} "
                              "out of reach at every wrist pitch")
        pitch, place_pitch = pitches
        n_grasp = 1 if low else max(1, G.layers_at(cloud, grasp_xy, cell))
        n_goal = G.layers_at(cloud, goal, cell, r=0.03)
        z_grasp = self.grasp_z(n_grasp, pitch)
        stack_top = self.table_z + (0.004 + (n_goal - 1) * self.layer_t if n_goal >= 1 else 0.0)
        place_z = max(self.table_z + self.place_height, stack_top + 0.012)
        # Decide where the place ends before the gripper closes: never find out mid-carry.
        reach_goal = self.place_goal(grasp_xy, target_xy, goal, place_pitch, place_z + 0.01)
        if reach_goal is None:
            raise Unreachable(f"{label}: place {np.round(target_xy, 3)} more than "
                              f"{100*self.PLACE_SHORT_MAX:.0f} cm past reach at wrist pitch {place_pitch:.2f}")
        if np.linalg.norm(reach_goal - goal) > 1e-6:
            short = float((goal - reach_goal) @ (travel / dist)) - self.overshoot
            self.log.warn(f"{label}: place point past reach; placing at the reach limit "
                          + (f"{100*short:.1f} cm short of the target" if short > 0 else "with less overshoot"))
            self.ev("place_clipped", step=label, goal=goal, clipped=reach_goal, short_cm=round(100 * short, 1))
            goal = reach_goal
        # Approach / leave height: just above the cloth (Sean: the arm went far higher than it needs to).
        hover = max(self.table_z + self.hover_floor, z_grasp + 0.03, place_z + 0.03)
        lift_h = self.table_z + max(0.06, self.lift_frac * dist)
        self.log.info(f"{label}: grasp {np.round(grasp_xy, 3)} ({n_grasp} layers) -> {np.round(target_xy, 3)} "
                      f"({dist*100:.0f} cm, stack {n_goal}), place z {place_z - self.table_z:.3f}")
        io = self.io
        self.ev("pick_place", step=label, step_kind=kind, grasp=grasp_xy, target=target_xy, goal=goal, n_grasp=n_grasp,
                n_goal=n_goal, z_grasp=z_grasp, place_z=place_z, low=low, pitch=pitch,
                place_pitch=place_pitch)
        if (pitch, place_pitch) != (PITCH_DOWN, PITCH_DOWN):
            self.log.info(f"{label}: wrist pitch {pitch:.2f}" + (f", turning to {place_pitch:.2f} during the carry"
                                                                 if place_pitch != pitch else ""))

        def carry(p, last=False, **kw):
            # Turn to the place pitch at the first waypoint it reaches (at the latest before the
            # place point), high enough that the turn (grasp centre ~12 cm down when going back to
            # pointing down) clears the surface.
            if io.pitch != place_pitch and (last or self._reaches(p[:2], place_pitch)):
                io.lower_to(max(float(io.grasp_point()[2]), self.table_z + self.PITCH_TURN_Z))
                io.turn_wrist(place_pitch)
            io.move_to(p, **kw)

        io.set_pitch(pitch)
        io.hold_heading()
        io.move_to(np.r_[grasp_xy, hover])
        roll = io.roll_jaws(close_dir)
        self.vision_reference(label, z_grasp)
        descent = io.lower_to(z_grasp, allow_contact=True)
        gc, b = io.grasp_point(), io.base_xy_yaw()
        self.ev("at_grasp", step=label, planned=np.r_[grasp_xy, z_grasp], measured=gc, base=b, descent=descent, roll=roll)
        self.log.info(f"{label}: at grasp, error {100*np.linalg.norm(gc[:2]-grasp_xy):.1f} cm xy / {100*(gc[2]-z_grasp):+.1f} cm z; "
                      f"base ({b[0]:.3f},{b[1]:.3f},{b[2]:.3f})")
        io.gripper(True)
        self.record_gripper_frame(label, "closed")
        self.executed.append({"label": label, "kind": kind, "grasp": grasp_xy.tolist(), "target": target_xy.tolist(),
                              "t": round(time.time() - self.t0, 1)})
        try:
            if self.grasp_check == "gripper_pos":
                # Straight lift, then the check: did what the pinch closed on come up with the gripper?
                io.lower_to(z_grasp + self.grasp_check_lift)
                held = self.holding(label)
                if held is False:
                    reason = self.last_grasp_reason or "empty"
                    self.grasp_failures.append({"step": label, "post_lift": True, "reason": reason})
                    self.ev("grasp_failure", step=label, reason=f"{reason}_after_lift" if reason == "empty" else reason)
                    self.log.error(f"GRASP FAILURE {label}: {reason} after lifting "
                                   f"{100*self.grasp_check_lift:.0f} cm -> re-perceive and retry")
                    raise GraspMiss(f"{reason} after lift")
            if io.pitch == place_pitch:
                # G-fold profile in two glides (arm, lift and base together, no stop-start): rise to
                # the peak over the fold line, then descend on a diagonal to just above the goal, so
                # the flap is laid down progressively as the gripper moves on. Carrying level and
                # then lowering straight down dropped the hanging flap onto itself (run 131535: each
                # sleeve ended as a lump). Peak = lay_height_ratio x half the travel (1.0 would
                # be the whole flap hanging from the gripper over the fold line).
                # The pickup lift is the first glide's rise (no separate straight-up goal).
                peak = max(float(io.grasp_point()[2]) + self.pickup_lift, place_z + 0.02,
                           place_z + self.lay_height_ratio * 0.5 * float(np.linalg.norm(goal - grasp_xy)))
                io.glide_to(np.r_[grasp_xy + 0.5 * (goal - grasp_xy), peak])
                io.glide_to(np.r_[goal, place_z + 0.01])
                io.move_to(np.r_[goal, place_z + 0.01], order="auto", tol=0.015, max_corrections=1)
            else:
                # The wrist pitch changes during the carry: stop-start waypoints at carry height.
                self.log.info(f"{label}: wrist pitch changes during the carry, using the flat path")
                carry(np.r_[grasp_xy + 0.15 * (goal - grasp_xy), lift_h], order="together", max_corrections=1)
                carry(np.r_[grasp_xy + 0.5 * (goal - grasp_xy), lift_h], order="together", max_corrections=1)
                # "auto" (not "together"): reach the place point at carry height, then lower. "together"
                # dropped the lift to place height at the half-way point and only then drove the base,
                # dragging the flap flat across the cloth (shirt sleeves).
                carry(np.r_[goal, place_z + 0.03], last=True, order="auto")
            io.lower_to(place_z, allow_contact=True)
        except GraspMiss:
            raise
        except Exception:
            # A carry that fails holding the cloth: put it down where the gripper is before letting
            # go, not drop it from carry height (run 141120 opened 7.5 cm up, 16 cm short).
            try:
                io.lower_to(place_z, allow_contact=True)
            except Exception as e:  # noqa: BLE001
                self.log.warn(f"{label}: could not lower before releasing: {e}")
            raise
        finally:
            io.gripper(False)  # always let go, even on a motion error
            try:  # never let logging hide the motion error that got us here
                gp = io.grasp_point()
                self.ev("release", step=label, at=gp, goal_err_cm=round(100 * float(np.linalg.norm(gp[:2] - goal)), 2))
            except Exception as e:  # noqa: BLE001
                self.ev("release", step=label, error=str(e))
        # No hover: Verify's look follows, and its aim_head goes straight up to the look height.
        return True

    def _cloth_dist(self, mask, xy):
        pts = G.mask_points(mask, *self.grid)
        return float(np.min(np.linalg.norm(pts - np.asarray(xy), axis=1))) if len(pts) else float("inf")

    # m: a grasp must be at least this far onto the flap it folds. The bad snap in run
    # 20261202-122652 was < 1 cm from the sleeve's fold line; a good cuff grasp on this small shirt's
    # second sleeve (run 20261202-131505, model fit 0.94) was only 1.3-1.4 cm onto it.
    FLAP_MIN = 0.01

    EDGE_INSET = 0.02  # m: a grasp on the cloth's edge moves this far inside (1 cm missed the cuff, run 20261202-122652)

    @staticmethod
    def flap_depth(xy, fold):
        """How far (m) xy lies from the fold line on the side that folds over (negative: the other side)."""
        a, b, side_pt = (np.asarray(p, float) for p in fold)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        return float(((np.asarray(xy, float) - a) @ n) * np.sign((side_pt - a) @ n))

    def _snap(self, mask, xy, inset=0.015):
        """Nearest observed cloth point at least `inset` in from the silhouette edge."""
        r = int(round(inset / self.grid[2]))
        er = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
        pts = G.mask_points(er if er.any() else mask, *self.grid)
        return pts[np.argmin(np.linalg.norm(pts - np.asarray(xy), axis=1))]

    def first_grasp_outward(self, st, grasp):
        """Step 1's grasp moved first_grasp_out toward its cuff (against close_dir, which points
        from the cuff into the body), at most to 5 mm short of the cuff point (the anchor)."""
        out = float(getattr(self, "first_grasp_out", 0.0))
        if out <= 0 or st.get("close_dir") is None or st.get("anchor") is None:
            return grasp
        d = -np.asarray(st["close_dir"], float)
        d /= max(float(np.linalg.norm(d)), 1e-9)
        room = float((np.asarray(st["anchor"], float) - grasp) @ d) - 0.005
        move = min(out, max(room, 0.0))
        if move < 1e-4:
            return grasp
        self.log.info(f"{st['label']}: grasp moved {100 * move:.1f} cm out toward the cuff (first_grasp_out)")
        self.ev("first_grasp_out", step=st["label"], cm=round(100 * move, 1))
        return grasp + move * d

    def refind_step(self, k):
        """Move step k's anchor, grasp and fold line onto the cloth in the latest look (RF.refind):
        the folded shape drifts from the model's prediction fold by fold, and realign only shifts and
        turns the whole model. Once per look, only after a fold, and only for a fold line no earlier
        step has used (a shared line is fixed by then). True if the step was moved."""
        obs = self.last_obs
        if not getattr(self, "refind_on", False) or not self.folds_done or obs is None or not obs.any():
            return False
        if self.obs_folds != len(self.folds_done) or self._refound.get(k) == self.n_obs:
            return False
        self._refound[k] = self.n_obs
        st, i = self.steps[k], self.steps[k]["fold"]
        if st.get("anchor") is None or any(self.steps[j]["fold"] == i for j in range(k)):
            return False
        pred = G.raster(self._cloud(), *self.grid)
        r, info = RF.refind(st["anchor"], st["grasp"], self.folds[i], pred, obs, self.grid)
        brief = {k_: info[k_] for k_ in ("corners", "matched", "points")}
        if r is None:
            self.log.warn(f"{st['label']}: not re-found on the cloth ({info['why']}); using the model's step")
            self.ev("refind", step=st["label"], obs=self.n_obs, applied=False, why=info["why"], **brief)
            return False
        old = (np.asarray(st["anchor"], float), np.asarray(st["grasp"], float), self.folds[i])
        self._draw_refind(k, pred, obs, old, r)
        st["anchor"], st["grasp"], self.folds[i] = r["anchor"], r["grasp"], r["fold"]
        if st.get("close_dir") is not None:  # the edge turned with the fold line
            a = np.radians(r["turn_deg"])
            st["close_dir"] = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.asarray(st["close_dir"], float)
        self.ev("refind", step=st["label"], obs=self.n_obs, applied=True, how=r["how"],
                anchor_cm=round(100 * r["anchor_moved"], 1), target_cm=round(100 * r["target_moved"], 1),
                turn_deg=round(r["turn_deg"], 1), anchor=r["anchor"], grasp=r["grasp"],
                fold=[np.asarray(v).tolist() for v in r["fold"]], **brief)
        self.log.info(f"{st['label']}: re-found on the cloth ({r['how']}): anchor moved {100 * r['anchor_moved']:.1f} cm, "
                      f"target {100 * r['target_moved']:.1f} cm, fold line turned {r['turn_deg']:+.1f} deg")
        self._save()
        return True

    def _draw_refind(self, k, pred, obs, old, new):
        """refind_<step>_obs<n>.png: observed cloth (grey), predicted outline (red), the model's
        anchor and fold line (red) and the re-found ones (green). Plan grid, +y up."""
        if not self.out:
            return
        gx, gy, res = self.grid
        img = np.where(obs[..., None], 170, 30).astype(np.uint8).repeat(3, axis=2)
        cs, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (0, 0, 255), 1)
        px = lambda p: (int(round((p[0] - gx[0]) / res)), int(round((p[1] - gy[0]) / res)))
        for (anchor, grasp, fold), col in ((old, (0, 0, 255)), ((new["anchor"], new["grasp"], new["fold"]), (0, 200, 0))):
            cv2.line(img, px(fold[0]), px(fold[1]), col, 1)
            cv2.circle(img, px(anchor), 4, col, -1)
            cv2.circle(img, px(grasp), 2, (255, 255, 0), -1)
        cv2.circle(img, px(new["target"]), 4, (0, 200, 0), 1)
        cv2.imwrite(str(self.out / f"refind_{k + 1}_obs{self.n_obs}.png"), np.flipud(img))

    def do_step(self, k):
        """One pick-place. Grasp check: if the planned grasp point is > grasp_miss_m from the cloth
        in the latest observation, log GRASP FAILURE and fail; the Retry decorator re-runs this
        (up to twice), re-perceiving and snapping the grasp onto the observed cloth. After an
        empty grasp (post-lift check) the retry also moves 2 cm into the cloth and grasps at
        single-layer height."""
        if k in self.skipped_steps:
            return True
        st, fold = self.steps[k], self.folds[self.steps[k]["fold"]]
        self.view.step, self.view.grasp = st["label"], np.asarray(st["grasp"], float)
        self.view.place, self.view.fold_line = G.target_for(st["grasp"], fold), (fold[0], fold[1])
        attempt = self.attempts[k] = self.attempts.get(k, 0) + 1
        if attempt == 1 and self.folds_done:
            # The model is lined up with a look after the last fold before grasping: the base slips
            # on the drive between grasps and a fold can tug the shirt, so a grasp planned from the
            # first look can land a few cm off a sleeve corner (run 141120). Verify looks from this
            # step's look pose (looks_for), so its frame is reused: a separate pre-grasp look only
            # when there is none after this fold, the base has moved since, or it was taken far
            # along from this grasp (the 0.4 m drive after a look put the grasp beside the second
            # sleeve, run 143933).
            gx = float(np.asarray(st["grasp"], float)[0])
            stale = self.last_obs is None or self.obs_folds != len(self.folds_done) or self.base_moved_since_look() \
                or abs(gx - getattr(self, "last_look_bx", 0.0)) > self.LOOK_FROM_GRASP_M
            if stale:
                self.last_obs = self.observe(purpose="pre_grasp", looks=self.looks_for(k))
                self.obs_folds = len(self.folds_done)
        if attempt == 1 and self.folds_done and (stale or self.realigned_folds != len(self.folds_done)):
            self.realign(self.last_obs, f"{st['label']}: pre-grasp")
            fold = self.folds[st["fold"]]
            self.view.grasp = np.asarray(st["grasp"], float)
            self.view.place, self.view.fold_line = G.target_for(st["grasp"], fold), (fold[0], fold[1])
        if attempt > 1:
            self.log.warn(f"{st['label']}: retry {attempt - 1}: re-perceiving")
            self.ev("retry", step=st["label"], attempt=attempt)
            self.last_obs = self.observe(purpose="retry")
            self.obs_folds = len(self.folds_done)
            # Line the model (this step's grasp included) up with the new look before choosing where
            # to grasp: run 20261202-122652 snapped the cuff grasp 4.2 cm to the nearest cloth, which
            # was the body next to the fold line, so the sleeve "needed no move" and was never folded.
            self.realign(self.last_obs, f"{st['label']}: retry")
            fold = self.folds[st["fold"]]
        if self.refind_step(k):
            fold = self.folds[st["fold"]]
            self.view.grasp = np.asarray(st["grasp"], float)
            self.view.place, self.view.fold_line = G.target_for(st["grasp"], fold), (fold[0], fold[1])
        if st.get("edge_mid") and self.last_obs is not None and self.last_obs.any():
            # The last fold: grasp the middle of the side as it is now, so the flap goes over straight.
            found = G.edge_middle(self.last_obs, self.grid, fold)
            if found is None:
                self.log.warn(f"{st['label']}: side not seen well enough; grasping where the model puts it")
                self.ev("edge_mid", step=st["label"], applied=False)
            else:
                anchor, g = found
                moved = float(np.linalg.norm(g - np.asarray(st["grasp"], float)))
                st["anchor"], st["grasp"] = anchor, g
                self.log.info(f"{st['label']}: grasp at the middle of the side ({100 * moved:.1f} cm from the model's)")
                self.ev("edge_mid", step=st["label"], applied=True, anchor=anchor, grasp=g, moved_cm=round(100 * moved, 1))
                self.view.grasp = np.asarray(g, float)
                self.view.place = G.target_for(g, fold)
        grasp = np.asarray(st["grasp"], float)
        # Did the previous attempt at this step close on nothing (post-lift check)?
        post_lift_miss = attempt > 1 and any(f.get("step") == st["label"] and f.get("post_lift")
                                             for f in self.grasp_failures)
        if self.last_obs is not None:
            d = self._cloth_dist(self.last_obs, grasp)
            if d <= self.grasp_miss_m and post_lift_miss:
                # Closed on nothing at a point that looked like cloth: move well inside the cloth.
                inner = self._snap(self.last_obs, grasp, inset=0.02)
                self.log.warn(f"{st['label']}: after an empty grasp, moved {100*np.linalg.norm(inner - grasp):.1f} cm into the cloth")
                grasp = inner
            elif d <= self.grasp_miss_m:
                # On (or just off) the cloth: make sure the pinch lands inside the silhouette, not
                # on its edge (sleeve ends and corners are edge points).
                # Step the inset down if moving in takes the grasp off a short flap (a stub sleeve:
                # "inside" is toward its fold line; run 20261202-131505).
                for inset in (self.EDGE_INSET, 0.015, 0.01, 0.005):
                    inner = self._snap(self.last_obs, grasp, inset=inset)
                    if self.flap_depth(inner, fold) >= self.FLAP_MIN:
                        break
                else:
                    inner = grasp
                if np.linalg.norm(inner - grasp) > 0.003:
                    self.log.info(f"{st['label']}: grasp moved {100*np.linalg.norm(inner - grasp):.1f} cm inside the cloth edge")
                    grasp = inner
            if d > self.grasp_miss_m:
                if attempt == 1:
                    self.log.error(f"GRASP FAILURE {st['label']}: planned grasp {np.round(grasp, 3)} is {100*d:.1f} cm "
                                   "from the observed cloth -> re-perceive and retry once")
                    self.grasp_failures.append({"step": st["label"], "dist_cm": round(100 * d, 1)})
                    self.ev("grasp_failure", step=st["label"], reason="off_cloth", dist_cm=round(100 * d, 1), planned=grasp)
                    raise GraspMiss(f"grasp {100*d:.1f} cm from cloth")
                snapped = self._snap(self.last_obs, grasp)
                self.log.warn(f"{st['label']}: grasp snapped {100*np.linalg.norm(snapped - grasp):.1f} cm onto observed cloth")
                if self.grasp_failures and self.grasp_failures[-1]["step"] == st["label"]:
                    self.grasp_failures[-1]["snapped_cm"] = round(100 * float(np.linalg.norm(snapped - grasp)), 1)
                grasp = snapped
        if k == 0 and attempt == 1:
            grasp = self.first_grasp_outward(st, grasp)
        tgt = G.target_for(grasp, fold)
        on_flap = self.flap_depth(grasp, fold)
        if on_flap < self.FLAP_MIN and not st.get("required") and self.flap_depth(st["grasp"], fold) < self.FLAP_MIN \
                and attempt > 1:
            # Even the model's own grasp is (almost) on the fold line: this flap barely sticks out
            # past it (a stub sleeve), so there is nothing to fold. Skip it rather than stop the run.
            self.log.warn(f"{st['label']}: flap only {100 * on_flap:+.1f} cm past its fold line; nothing to fold, skipping")
            self.ev("step_skipped", step=st["label"], reason="flap_too_short", flap_cm=round(100 * on_flap, 1))
            self.skipped_steps.add(k)
            return True
        if on_flap < self.FLAP_MIN:
            # Not on the part this step folds (or within a few cm of its fold line): pinching here
            # moves nothing, and "already in place" would pass a step that never happened.
            self.log.error(f"GRASP FAILURE {st['label']}: grasp {np.round(grasp, 3)} is {100 * on_flap:+.1f} cm "
                           f"onto the flap (needs {100 * self.FLAP_MIN:.1f}) -> re-perceive and retry")
            self.grasp_failures.append({"step": st["label"], "off_flap_cm": round(100 * on_flap, 1)})
            self.ev("grasp_failure", step=st["label"], reason="off_flap", flap_cm=round(100 * on_flap, 1), planned=grasp)
            raise GraspMiss(f"grasp {100 * on_flap:+.1f} cm onto the flap")
        if self.step_pitches(grasp, tgt) is None:
            slid = self.slide_into_reach(k, grasp)
            if slid is not None:
                self.ev("grasp_slid", step=st["label"], planned=grasp, slid=slid,
                        cm=round(100 * float(np.linalg.norm(slid - grasp)), 1))
                self.log.warn(f"{st['label']}: grasp slid {100 * np.linalg.norm(slid - grasp):.0f} cm toward the robot to be in reach")
                grasp, tgt = slid, G.target_for(slid, fold)
        self.ev("grasp_choice", step=st["label"], attempt=attempt, planned=st["grasp"], chosen=grasp, target=tgt,
                low=post_lift_miss)
        if post_lift_miss:
            self.log.warn(f"{st['label']}: retrying at single-layer height")
        self.pick_place(grasp, tgt, st["label"], low=post_lift_miss, close_dir=st.get("close_dir"))
        f = st["fold"]
        if all(s["fold"] != f for s in self.steps[k + 1:]) and f not in self.folds_done:
            self.folds_done.append(f)
        return True

    SLIP_LOG_M = 0.02  # m: a correction at least this large is reported as base slip

    def _verify_realign(self, obs, label):
        """realign on Verify's look; returns the correction applied along the base's drive axis
        and across it [cm] (None if nothing was applied) and logs a base_slip event when it is
        SLIP_LOG_M or more."""
        before = self._cloud().mean(0)
        reg = self.realign(obs, f"{label}: verify")
        moved = self._cloud().mean(0) - before
        if float(np.linalg.norm(moved)) < 1e-6:
            return None
        yaw = float(self.io.base_xy_yaw()[2])
        drive = np.array([np.cos(yaw), np.sin(yaw)])
        along, across = float(moved @ drive), float(moved @ np.array([-drive[1], drive[0]]))
        slip = [round(100 * along, 1), round(100 * across, 1)]
        if np.linalg.norm(moved) >= self.SLIP_LOG_M:
            self.ev("base_slip", step=label, along_cm=slip[0], across_cm=slip[1],
                    turn_deg=round(float(np.degrees(reg.get("dyaw", 0.0))), 1))
            self.log.warn(f"{label}: the shirt is {abs(slip[0]):.1f} cm {'behind' if along < 0 else 'ahead of'} "
                          f"where the robot thought (base slip along its drive) and {abs(slip[1]):.1f} cm across; "
                          "model lined up with the look")
        return slip

    def verify(self, k, final=False):
        """Execution monitoring: look after every step and, after a completed fold, score it against
        the fold model. The look is taken from the next step's look pose (looks_for), so it is also
        that step's pre-grasp look; before a Reposition the arm stays in the look pose (the move
        stows it). FinalInspect reuses the last Verify's frame when nothing has moved since."""
        if k in self.skipped_steps and not final:
            return True
        st = self.steps[k]
        completes = all(s["fold"] != st["fold"] for s in self.steps[k + 1:])
        if final and self.last_obs is not None and self.obs_folds == len(self.folds_done) \
                and not self.base_moved_since_look():
            obs = self.last_obs
        else:
            nxt = k + 1 if k + 1 < len(self.steps) and self.steps[k + 1].get("stance") == st.get("stance") else None
            obs = self.last_obs = self.observe(purpose="final" if final else "verify",
                                               looks=None if final or nxt is None else self.looks_for(nxt),
                                               next_look=not final and nxt is None and k + 1 < len(self.steps))
        self.obs_folds = len(self.folds_done)
        if not completes:
            return True
        raw = G.iou(obs, G.raster(self._cloud(), *self.grid))
        slip = None
        if obs is not None and obs.any() and self.realigned_folds != len(self.folds_done):
            # The base slips on plain drives over carpet: runs 20261208-124827..134645 all saw the
            # untouched hem 6-9 cm along the drive axis (under 2 deg of turn) after the 0.4 m drive
            # to the next look, though the sleeve had been laid where planned. Line the model up
            # with this look first, so the next grasps, the stance and the score all use where the
            # robot really is, and the score judges the fold, not the slip.
            slip = self._verify_realign(obs, st["label"])
        score = G.iou(obs, G.raster(self._cloud(), *self.grid))
        self.log.info(f"VERIFY {st['label']}: observed IoU vs ideal {score:.3f}"
                      + (f" ({raw:.3f} before lining up with the look)" if abs(score - raw) > 0.005 else ""))
        self.ev("verify", step=st["label"], obs=self.n_obs, observed_iou=score, final=final,
                observed_iou_unaligned=raw, slip_cm=slip)
        self.log_rows.append({"step": st["label"], "observed_iou_vs_ideal": round(score, 3),
                              "t": round(time.time() - self.t0, 1)})
        self._save()
        return True
