"""What the arm reaches: wrist pitch per step, the plan's reach check, CheckReach."""

from __future__ import annotations

import numpy as np

from stretch_fold import geometry as G
from stretch_fold.arm import EXT_MIN, PITCH_DOWN, REACH_MARGIN


class ReachMixin:
    """Reach checks for planned steps (FoldTask)."""

    def calibrate_reach(self):
        """Wrist down at a lift that clears the base (CLEAR_LIFT_START, then the measured
        base_clear_lift: no trip to the top of the mast), the wrist roll check, and the gantry offset
        at reach_pitch, so steps beyond the wrist-down reach can use it (pitch_for)."""
        io = self.io
        io.clear_lift = io.CLEAR_LIFT_START
        io.work_pose()
        self.ev("gantry_offset", pitch=PITCH_DOWN, off=io.offs[PITCH_DOWN])  # for replay's plan check
        # Measured with the wrist down; None without a URDF: the arm then turns at the top as before.
        io.clear_lift = io.measure_base_clear_lift(self.base_clearance)
        if self.jaw_roll_on:
            io.measure_jaw()
        for pitch in self.pitches[1:]:
            io.set_pitch(pitch)
            spans = {pp: (-io.offs[pp][1], -io.offs[pp][1] + io.ext_max) for pp in (PITCH_DOWN, pitch) if pp in io.offs}
            self.ev("reach_offset", pitch=pitch, off=io.offs[pitch], spans=spans)
            self.log.info("grasp centre reach out from the base centre: " + ", ".join(
                f"pitch {pp:.2f}: {a:.3f}-{b:.3f} m" for pp, (a, b) in spans.items()))
        io.set_pitch(PITCH_DOWN)
        return True

    def spans(self):
        """[(near, far)] per measured wrist pitch: how far out from the base centre (on the arm side)
        the grasp centre reaches, REACH_MARGIN inside the extension limits (the reach model of
        StretchIO.reachable) and no nearer than base_keepout. A pitch whose lift cannot bring the
        grasp centre down to grasp height is left out."""
        io, z, keep = self.io, self.grasp_z(1), self.base_keepout()
        out = []
        for pt in self.pitches:
            if pt not in io.offs:
                continue
            off = io.offs[pt]
            if not io.lift_range[0] <= z - off[2] <= io.lift_range[1]:
                continue
            out.append((max(EXT_MIN + REACH_MARGIN - off[1], keep), io.ext_max - REACH_MARGIN - off[1]))
        return out

    @staticmethod
    def _in_spans(out, spans):
        """Distances out (from the base centre) all inside one span, or each inside some span (the
        wrist turns in the air between them)."""
        return any(all(lo <= d <= hi for d in out) for lo, hi in spans) or \
            all(any(lo <= d <= hi for lo, hi in spans) for d in out)

    def reach_planned(self, k, quiet=False):
        """check_reach for a step done from where the robot is now; side-stance steps (before the
        robot has moved there) are checked against the planned side pose: distance out from the
        new drive line within the arm's span at some wrist pitch."""
        st = self.steps[k]
        if st.get("stance") != "side" or self.side is None or self.side.get("done"):
            return self.check_reach(k)
        spans = self.spans()
        if not spans:
            return True
        tgt = G.target_for(st["grasp"], self.folds[st["fold"]])
        out = -G.to_frame(np.array([st["grasp"], tgt]), self.side["pose"])[:, 1]  # distance out on the arm side
        ok = self._in_spans(out, spans)
        if not ok and not quiet:
            self.log.error(f"{st['label']}: from the side stance, grasp/place {np.round(out, 3)} m out; "
                           "arm reaches " + ", ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in spans))
        return ok

    def stance_reach_misses(self, pose, ks):
        """The steps ks whose grasp or place point is out of the arm's span from a base at pose (plan
        frame), by the same test as reach_planned: [(label, too_far, gap_m)]. too_far: a point lies
        past the farthest reach, so standing farther out cannot help; otherwise the miss is a point
        too near the base (inside base_keepout or the shortest extension), which standing farther
        out can fix. gap_m: how far the worst point lies outside the reach."""
        spans = self.spans()
        if not spans:
            return []
        near, far = min(lo for lo, _ in spans), max(hi for _, hi in spans)
        out = []
        for k in ks:
            st = self.steps[k]
            tgt = G.target_for(st["grasp"], self.folds[st["fold"]])
            d = -G.to_frame(np.array([st["grasp"], tgt]), pose)[:, 1]  # distance out on the arm side
            if not self._in_spans(d, spans) and self.slide_into_reach(k, st["grasp"], pose) is None:
                # (a grasp CheckReach would slide into reach from there is no miss: run 20261208-132405
                # stopped on hem-corner and edge grasps 1.7 cm past the far reach)
                too_far = bool(d.max() > far)
                gap = float(d.max() - far) if too_far else max(float(near - d.min()), 0.0)
                out.append((st["label"], too_far, gap))
        return out

    @staticmethod
    def reach_miss_text(misses):
        return ", ".join(f"{label} out of reach ({100 * gap:.1f} cm "
                         f"{'past the far reach' if too_far else 'too near the base'})"
                         for label, too_far, gap in misses)

    def stance_out_of_reach(self, pose, ks):
        """Labels (comma-joined, '' if none) of the steps ks out of reach from a base at pose."""
        return ", ".join(label for label, _, _ in self.stance_reach_misses(pose, ks))

    def later_side_step(self, k):
        """A side-stance step while the robot is still at the front stance (reach not known yet)."""
        if self.steps[k].get("stance") == "side2":
            return not getattr(self, "side2_done", False)  # planned only once the robot is beyond the hem
        return self.steps[k].get("stance") == "side" and self.side is not None and not self.side.get("done")

    def check_reach_or_move(self, k):
        """CheckReach: the step's grasp and place points in reach from where the robot is now. A
        step planned in reach from beyond the hem that is not from where the robot really stands
        moves on to the shirt's side (Reposition2) and is checked again there."""
        if self.check_reach(k):
            return True
        if (self.side is not None and self.side.get("kind") == "bottom" and self.side.get("done")
                and self.steps[k].get("stance") == "side" and not getattr(self, "side2_done", False)):
            # Run 20261202-133907: collar 0.92 m out from beyond the hem.
            self.log.warn(f"{self.steps[k]['label']}: out of reach beyond the hem; moving to the shirt's side")
            self.ev("side2_fallback", step=self.steps[k]["label"])
            for st in self.steps[k:]:
                st["stance"] = "side2"
            if self.reposition_side() and self.check_reach(k):
                return True
        return False

    def plan_in_reach(self):
        """Every step's grasp and place point within reach, checked before the first fold (run
        131535 folded three steps and then stopped on a shoulder 0.86 m out). Fails the plan
        with how far to move the shirt."""
        out = [k for k in range(len(self.steps)) if not self.reach_planned(k)]
        later = [k for k in out if self.later_side_step(k)]
        if later:
            # From the side stance: only an estimate before the move. Fold what can be folded from
            # here; CheckReach decides after Reposition, from the new pose and a new look.
            labels = [self.steps[k]["label"] for k in later]
            self.ev("plan_side_reach_warning", steps=labels)
            self.log.warn(f"may be out of reach from the side stance (checked again there): {'; '.join(labels)}")
            out = [k for k in out if k not in later]
        if not out:
            return True
        far = 0.0
        for k in out:
            pts = np.array([self.steps[k]["grasp"], G.target_for(self.steps[k]["grasp"], self.folds[self.steps[k]["fold"]])])
            if self.steps[k].get("stance") == "side" and self.side is not None and not self.side.get("done"):
                pts = G.to_frame(pts, self.side["pose"])
            far = max(far, float(np.max(-pts[:, 1])))  # distance out on the arm side
        ends = [hi for _, hi in self.spans()]
        reach = max(ends) if ends else None
        labels = [self.steps[k]["label"] for k in out]
        self.ev("plan_out_of_reach", steps=labels, farthest_m=far, reach_m=reach)
        closer = f" (arm reaches {reach:.2f} m): move the shirt {far - reach + 0.03:.2f} m toward the robot" \
            if reach is not None and far > reach else ": move the shirt toward the robot"
        self.log.error(f"out of reach: {'; '.join(labels)}. Farthest point {far:.2f} m out{closer} and run again")
        return False

    def _out(self, xy):
        """How far out from the base centre, on the arm side, xy lies (the base where it is now)."""
        return float(-G.to_frame(np.atleast_2d(np.asarray(xy, float)), self.io.base_xy_yaw())[0, 1])

    def _reaches(self, xy, pitch):
        """Can the gripper at this wrist pitch pinch a single layer at xy (StretchIO.reachable at the
        real grasp height, so the lift's low limit counts), base_keepout or more from the base?"""
        return self._out(xy) >= self.base_keepout() - 1e-9 and self.io.reachable(np.r_[xy, self.grasp_z(1)], pitch=pitch)

    def pitch_for(self, *xys):
        """First wrist pitch (pointing down, then reach_pitch) that reaches all of these points; None if none does."""
        for pitch in self.pitches:
            if all(self._reaches(xy, pitch) for xy in xys):
                return pitch
        return None

    def step_pitches(self, grasp_xy, target_xy):
        """(grasp pitch, place pitch) for one pick-place, or None if a point is out of reach.
        One pitch for both when one reaches both. Each pitch covers a band as deep as the arm's
        travel (0.52 m), and a fold across the whole shirt (hem up to the shoulders) is deeper
        than that: then the wrist turns in the air during the carry (pick_place)."""
        both = self.pitch_for(grasp_xy, target_xy)
        if both is not None:
            return both, both
        g, t = self.pitch_for(grasp_xy), self.pitch_for(target_xy)
        return None if g is None or t is None else (g, t)

    SLIDE_MAX = 0.06  # m: how far a side-stance grasp may slide toward the robot to come within reach

    SLIDE_STEP = 0.01

    SLIDE_KEEP = 0.04  # m: ... staying at least this far from the fold line (on the flap)

    def slide_into_reach(self, k, grasp, pose=None):
        """A side-stance step whose grasp or place point is just past the arm's reach (the far hem
        corner and third): the nearest point on the same flap, up to SLIDE_MAX toward the robot
        (toward the base's drive line), that is in reach. The fold line stays put, so the flap still
        folds there; only its last few cm trail. None if there is none (or not a side step).
        pose: a base pose to check from (a stance not yet driven to); default where the base is."""
        st = self.steps[k]
        if st.get("stance") not in ("side", "side2"):
            return None
        if pose is None:
            yaw = self.io.base_xy_yaw()[2]
            reaches = lambda g, t: self.step_pitches(g, t) is not None
        else:
            yaw, spans = pose[2], self.spans()
            reaches = lambda g, t: self._in_spans(-G.to_frame(np.array([g, t]), pose)[:, 1], spans)
        toward = np.array([-np.sin(yaw), np.cos(yaw)])  # the base's +y: from the arm side back to the base
        a, b, side_pt = (np.asarray(p, float) for p in self.folds[st["fold"]])
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        s = np.sign((side_pt - a) @ n)
        grasp = np.asarray(grasp, float)
        for i in range(1, int(round(self.SLIDE_MAX / self.SLIDE_STEP)) + 1):
            g = grasp + i * self.SLIDE_STEP * toward
            if s * ((g - a) @ n) < self.SLIDE_KEEP:
                return None  # slid off the flap
            if reaches(g, G.target_for(g, self.folds[st["fold"]])):
                return g
        return None

    def check_reach(self, k):
        st = self.steps[k]
        tgt = G.target_for(st["grasp"], self.folds[st["fold"]])
        if self.step_pitches(st["grasp"], tgt) is not None:
            return True
        slid = self.slide_into_reach(k, st["grasp"])
        if slid is not None:
            self.log.info(f"{st['label']}: out of reach as planned; grasping "
                          f"{100 * np.linalg.norm(slid - np.asarray(st['grasp'], float)):.0f} cm nearer the robot instead")
            return True
        for name, xy in (("grasp", st["grasp"]), ("place", tgt)):
            if self.pitch_for(xy) is None:
                self.log.error(f"{st['label']}: {name} point {np.round(xy, 3)} unreachable at wrist pitch "
                               + " or ".join(f"{p_:.2f}" for p_ in self.pitches))
        return False
