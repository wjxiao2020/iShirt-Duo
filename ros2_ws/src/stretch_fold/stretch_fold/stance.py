"""Where the base stands: approach, clearance from the cloth, Reposition and its dead reckoning, and
lining the fold model up with what the camera sees."""

from __future__ import annotations

import math

import numpy as np

from stretch_fold import geometry as G
from stretch_fold.arm import PITCH_DOWN


class StanceMixin:
    """Base stances and the moves between them (FoldTask)."""

    def approach_shirt(self):
        """The shirt lies past the arm's reach for the folds done from here (run 20261207-165137: the
        sleeves 0.86 m out, the arm reaching 0.78): turn toward it, drive the shortfall, turn back,
        and line the model up with a new look (_move_to_stance). None: no move needed; True: moved
        (the caller re-plans from the moved model); False: the drive would cross the cloth."""
        if not getattr(self, "approach", False):
            return None
        ends = [hi for _, hi in self.spans()]
        front = [st for st in self.steps if st.get("stance") not in ("side", "side2")]
        if not ends or not front:
            return None
        reach = max(ends)
        bx, by, yaw = self.io.base_xy_yaw()
        pts = np.array([p for st in front for p in (st["grasp"], G.target_for(st["grasp"], self.folds[st["fold"]]))])
        out = -G.to_frame(pts, (bx, by, yaw))[:, 1]  # distance out on the arm side
        d = float(out.max()) - reach
        if d <= 0:
            return None
        # Toward the shirt is the arm side (-y of the base).
        toward = yaw - math.pi / 2
        end = (bx + d * math.cos(toward), by + d * math.sin(toward))
        c = self.base_cloth_clearance
        turn_r = self.base_geom()[1] + c
        problems = G.route_problems(self.flat_pts, (bx, by), [(bx, by), end], end, self.base_half_width, turn_r, c)
        if (np.linalg.norm(self.flat_pts - end, axis=1) < turn_r).any():
            problems.append("cloth inside the turn there")
        self.ev("approach", shortfall=d, farthest_m=float(out.max()), reach_m=reach, end=end, problems=problems)
        if problems:
            self.log.error(f"the shirt is {100 * d:.0f} cm past the arm's reach, and driving toward it would cross it "
                           f"({'; '.join(problems)}): move it {100 * d + 3:.0f} cm toward the robot and run again")
            return False
        self.log.info(f"the shirt is {100 * d:.0f} cm past the arm's reach: driving {100 * d:.0f} cm toward it")
        self._move_to_stance({"kind": "approach", "pose": (end[0], end[1], yaw), "route": [(bx, by), end],
                              "turn": (bx, by), "headings": [toward, yaw]})
        return True

    def front_clearance_ok(self):
        """The base drives along the shirt for the front steps (a carry along the base is a drive):
        no cloth within base_cloth_clearance of the base's side over the stretch of floor it drives
        across. Otherwise stop with one message: how far to move the shirt away, and whether the arm
        still reaches it then. (Stepping the base out instead means turning in place, whose corner
        sweeps 0.34 m: over a shirt this close.)"""
        fp = self.io.base_footprint() or {"x_min": -self.base_geom()[1], "x_max": self.base_geom()[1]}
        hw = self.base_half_width
        bx, by, _ = self.io.base_xy_yaw()
        xs = [bx]
        for st in self.steps:
            if st.get("stance") in ("side", "side2"):
                continue
            g = np.asarray(st["grasp"], float)
            t = G.target_for(g, self.folds[st["fold"]])
            pts = self.step_pitches(g, t)
            if pts is None:
                continue  # plan_in_reach reports it
            for xy, pitch in ((g, pts[0]), (t, pts[1])):
                xs.append(bx + self.io.ik(np.r_[xy, self.table_z + 0.03], pitch)[0])
        lo, hi = min(xs) + fp["x_min"], max(xs) + fp["x_max"]
        cloth = self.flat_pts[(self.flat_pts[:, 0] > lo) & (self.flat_pts[:, 0] < hi)]
        if not len(cloth):
            return True
        gap = float(np.min(np.abs(cloth[:, 1] - by))) - hw
        self.ev("front_clearance", gap=gap, needs=self.base_cloth_clearance, drive_x=[lo, hi])
        if gap >= self.base_cloth_clearance - 1e-3:
            return True
        move = self.base_cloth_clearance - gap + 0.01
        where = "under the base" if gap < 0 else f"{100 * gap:.0f} cm from the base's side"
        ends = [hi_ for _, hi_ in self.spans()]
        front = [st for st in self.steps if st.get("stance") not in ("side", "side2")]
        pts = [p_ for st in front for p_ in (st["grasp"], G.target_for(st["grasp"], self.folds[st["fold"]]))]
        far = float(np.max(-G.to_frame(np.array(pts), (bx, by, self.io.base_xy_yaw()[2]))[:, 1])) if pts else 0.0
        then = "" if not ends or far + move <= max(ends) else \
            (f"; the sleeves are then {100 * (far + move - max(ends)):.0f} cm past the arm's reach, so lay the shirt "
             "with its sleeves folded nearer the body")
        self.log.error(f"the shirt is {where} where it drives (needs {100 * self.base_cloth_clearance:.0f} cm): "
                       f"move the shirt {100 * move:.0f} cm away from the robot and run again{then}")
        return False

    def base_geom(self):
        """(half width, turn radius) of the base: from the URDF (StretchIO.base_footprint), else the
        base_half_width / base_turn_radius parameters."""
        fp = self.io.base_footprint()
        if fp is None:
            return self._base_half_width_param, self.base_turn_radius
        return fp["half_width"], fp["turn_radius"]

    @property
    def base_half_width(self):
        return self.base_geom()[0]

    def side_standoff_min(self):
        """Nearest the side stance may stand to the cloth: the base's side plus base_cloth_clearance."""
        return self.base_half_width + self.base_cloth_clearance

    def _side_limits(self, stance="side"):
        """side_stance limits: the grasp and place points of the folds still to do from that stance
        within the arm's reach (spans), base side >= base_cloth_clearance off the cloth."""
        ends = [hi for _, hi in self.spans()]
        return {"max_far": max(ends) if ends else None, "min_standoff": self.side_standoff_min(),
                "reach_pts": self.stance_points(stance)}

    def stance_points(self, stance):
        """Grasp and place points (N, 2) of the steps still to do from `stance` (not skipped)."""
        skipped = getattr(self, "skipped_steps", set())
        pts = []
        for k, st in enumerate(getattr(self, "steps", None) or []):
            if st.get("stance") == stance and k not in skipped:
                pts += [np.asarray(st["grasp"], float), G.target_for(st["grasp"], self.folds[st["fold"]])]
        return np.array(pts).reshape(-1, 2)

    def away_stance(self, cloud, standoff=None):
        """The stance for the steps out of reach from the front (far_stance): the shirt's side
        (G.side_stance) or beyond its hem (G.bottom_stance). standoff: base centre to the nearest
        cloth (default side_standoff, at least side_standoff_min)."""
        # A given standoff is kept: the caller checks reach for the steps themselves (stance_out_of_reach),
        # not the whole shirt's far edge (max_far), which would shrink it straight back.
        lim = self._side_limits() if standoff is None else {}
        standoff = max(self.side_standoff, self.side_standoff_min()) if standoff is None else standoff
        if self.far_stance == "bottom":
            _, _, v, _, _ = G.shirt_axes(self.landmarks)
            bx = self.io.base_xy_yaw()[0]
            sp = G.bottom_stance(cloud, v, standoff,
                                 base_xy=self.io.base_xy_yaw()[:2],
                                 turn_clear=self.base_geom()[1] + self.base_cloth_clearance, **lim)
            if self.bottom_route in ("forward", "backward"):
                # Only around that end (bottom_route): the room past the other may hold cables.
                want = 1.0 if self.bottom_route == "forward" else -1.0
                sp["routes"] = [r for r in sp["routes"] if np.sign(r[0][0] - bx) == want]
                sp["route"] = sp["routes"][0]
                sp["turn"] = sp["route"][0]
            return sp
        _, u, _, _, _ = G.shirt_axes(self.landmarks)
        return G.side_stance(cloud, u, standoff, **lim)

    def side_clearance(self, cloud, clearance=None):
        """Problems (list of str) with driving to self.side: cloth within `clearance` (default
        base_cloth_clearance) of the drive along the current heading, of the turn, or of the drive
        along the new heading."""
        c = self.base_cloth_clearance if clearance is None else clearance
        sp, problems = self.side, []
        (tx, ty), (px, py, _) = sp["turn"], sp["pose"]
        bx, by, _ = self.io.base_xy_yaw()
        # The stance's own drive line (the carries drive along it): the standoff from the nearest cloth.
        if sp.get("standoff", self.side_standoff) < self.base_half_width + c - 1e-6:
            return [f"standoff {sp.get('standoff', self.side_standoff):.2f} m too small for the base"]
        if sp.get("kind") == "bottom":
            # Around the nearer end of the shirt, else the other one (run 20261202-122652: an
            # unfolded sleeve lay 2 cm off the drive line past the +x end).
            found = []
            for route in sp.get("routes", [sp["route"]]):
                found = G.route_problems(cloud, (bx, by), route, (px, py), self.base_half_width,
                                         self.base_geom()[1] + c, c)
                if not found:
                    sp["route"], sp["turn"] = route, route[0]
                    return []
                problems.append(f"around x {route[0][0]:+.2f}: " + "; ".join(found))
            return problems
        # 1. Along the current drive line (y ~ by) from here to the turn point.
        lo, hi = sorted((bx, tx))
        on = (cloud[:, 0] > lo - self.base_half_width) & (cloud[:, 0] < hi + self.base_half_width)
        if on.any():
            gap = float(np.min(np.abs(cloud[on, 1] - by)))
            if gap < self.base_half_width + c:
                problems.append(f"cloth {gap:.2f} m from the drive line to the turn point")
        # 2. The turn.
        d = float(np.min(np.linalg.norm(cloud - [tx, ty], axis=1)))
        turn_r = self.base_geom()[1] + c
        if d < turn_r:
            problems.append(f"cloth {d:.2f} m from the turn point (needs {turn_r:.2f})")
        return problems

    def cloth_margin(self):
        """The least gap a correction drive onto a stance already chosen may pass the cloth by
        (_stance_fix): base_cloth_margin (default 0, i.e. not over it). Stances and routes are
        chosen with base_cloth_clearance."""
        return getattr(self, "base_cloth_margin", 0.0)

    def base_keepout(self):
        """Nearest a grasp or place point may be to the base centre (on the arm side): its side
        plus base_cloth_clearance. Cloth laid closer ends up against or under the base."""
        return self.base_half_width + self.base_cloth_clearance

    STANDOFF_STEP = 0.02  # m: how much farther out each retry of a blocked stance stands

    STANDOFF_MAX = 0.60  # m: never farther than this from the cloth

    def reposition(self):
        """Move from the front stance to the side stance (see G.side_stance): stow the arm, back
        along the current heading to the turn point, turn 90 degrees, drive along the new heading
        level with the shirt. Then re-anchor the plan frame there (so heading hold, looks and the
        perception grid work as before), carry the fold model over, look again and register the
        predicted shirt onto what the camera sees (corrects the odometry of the move)."""
        if self.side is None or self.side.get("done"):
            return True
        # First line the model up with the last look (Verify's, after the last front fold): the
        # sleeve folds push the shirt away from the robot (3 cm by step 2 in run 142757). Without
        # this the stale model's near edge set the drive line, and the robot stood 7 cm too far
        # out: the far hem corner and third (steps 4, 7) ended 0.86 m away, past the arm's reach.
        if self.last_obs is not None and self.last_obs.any() and self.realigned_folds != len(self.folds_done):
            self.realign(self.last_obs, "reposition: before the move")
        # Plan the move around the cloth the camera saw last as well as the model: a sleeve that
        # did not fold (no grasp check) still lies where the base would turn and drive.
        cloud = self._cloud()
        if self.last_obs is not None and self.last_obs.any():
            cloud = np.vstack([cloud, G.mask_points(self.last_obs, *self.grid)])
        try:
            sp = self.side = self.away_stance(cloud)
        except ValueError as e:
            self.log.error(f"reposition: {e}")
            return False
        problems = self.side_clearance(cloud)
        # Not enough room: stand farther out, STANDOFF_STEP at a time, while the steps this stance
        # is for stay in reach (run 20261207-164208 stopped over 1 cm on its one try).
        skipped = getattr(self, "skipped_steps", set())
        todo = [k for k, st in enumerate(self.steps) if st.get("stance") == "side" and k not in skipped]
        # base_cloth_clearance is a gate: the nearest stance that meets it while the steps stay in reach.
        rejected, standoff = [], float(sp.get("standoff", self.side_standoff))
        problems = self.side_clearance(cloud)
        while problems:
            rejected.append(f"standoff {standoff:.2f} m: " + "; ".join(problems))
            nxt, standoff = self._next_stance_in_reach(cloud, standoff, todo, rejected)
            if nxt is None:
                break
            sp = self.side = nxt
            problems = self.side_clearance(cloud)
        self.ev("reposition_start", pose=sp["pose"], turn=sp["turn"], problems=problems,
                standoff=float(sp.get("standoff", standoff)), rejected=rejected)
        if problems:
            where = "beyond the shirt's hem" if sp.get("kind") == "bottom" else "at the shirt's side"
            self.log.error(f"reposition: no stance {where} keeps the base {100 * self.base_cloth_clearance:.0f} cm "
                           "off the cloth with the steps still in reach: clear the floor around the shirt "
                           "(or lay it nearer the robot) and run again. Tried: " + "; ".join(rejected[-3:]))
            return False
        return self._move_to_stance(sp)

    def _next_stance_in_reach(self, cloud, standoff, todo, rejected):
        """(stance, standoff): the next away_stance out from `standoff`, STANDOFF_STEP at a time up to
        STANDOFF_MAX, with the steps todo in reach; (None, standoff) if there is none. A stance that
        leaves a point too near the base is passed over (one step farther out may reach it); one
        with a point past the far reach ends the search (farther out only makes that worse)."""
        while True:
            standoff += self.STANDOFF_STEP
            if standoff > self.STANDOFF_MAX + 1e-9:
                return None, standoff
            try:
                nxt = self.away_stance(cloud, standoff)
            except ValueError:
                return None, standoff
            misses = self.stance_reach_misses(nxt["pose"], todo)
            if not misses:
                return nxt, standoff
            rejected.append(f"standoff {standoff:.2f} m: " + self.reach_miss_text(misses))
            if any(too_far for _, too_far, _ in misses):
                return None, standoff

    def reposition_side(self):
        """Second move (far_stance:=bottom, a long shirt): from beyond the hem to the shirt's side,
        for the steps the arm does not reach from the hem (the collar). G.side_stance from here,
        the nearest standoff whose drive, turn and new line all clear the cloth."""
        if getattr(self, "side2_done", False):
            return True
        cloud = self._cloud()
        if self.last_obs is not None and self.last_obs.any():
            cloud = np.vstack([cloud, G.mask_points(self.last_obs, *self.grid)])
        _, u, _, _, _ = G.shirt_axes(self.landmarks)
        lim = self._side_limits("side2")
        todo = [k for k, st in enumerate(self.steps) if st.get("stance") == "side2" and k not in self.skipped_steps]
        sp, problems, rejected = None, ["no standoff tried"], []
        # Nearest standoff first; a farther one only while the steps this stance is for stay in
        # reach. Run 20261207-161739 stepped out to 0.63 m (every nearer standoff failed a clearance
        # check, which went unlogged) and then stood with the tip 0.98 m out: a 1.5 m drive for
        # steps the arm could never reach. A point too near the base is different: run
        # 20261208-124827 stopped at 0.26 m with step 6's place point (the near edge) 1 mm inside
        # base_keepout, and 0.28 m reached both of its points. So step out past those.
        for standoff in np.arange(self.side_standoff_min(), (lim["max_far"] or 0.8) - 0.1, self.STANDOFF_STEP):
            try:
                sp = self.side = G.side_stance(cloud, u, float(standoff))
            except ValueError as e:
                self.log.error(f"reposition to the side: {e}")
                return False
            misses = self.stance_reach_misses(sp["pose"], todo)
            if misses:
                problems = [f"standoff {standoff:.2f} m: " + self.reach_miss_text(misses)]
                rejected.append(problems[0])
                if any(too_far for _, too_far, _ in misses):
                    break
                continue
            problems = self.side_clearance(cloud)
            if not problems:
                break
            rejected.append(f"standoff {standoff:.2f} m: " + "; ".join(problems))
        self.ev("reposition_start", pose=sp["pose"], turn=sp["turn"], problems=problems, second=True,
                standoff=float(standoff), rejected=rejected)
        if problems:
            self.log.error("reposition: no stance at the shirt's side both clears the cloth and reaches "
                           f"{', '.join(self.steps[k]['label'] for k in todo)}: " + " | ".join(rejected[-4:]))
            return False
        sp["long"] = True
        ok = self._move_to_stance(sp)
        self.side2_done = ok
        return ok

    def _hem_check(self, sp, goal, yaw):
        """Bottom route, at the end of the drive down past the hem, before the last turn: look, line
        the model up with the cloth, and drive along so the base's side ends base_cloth_clearance
        from the hem (the drive and turns on carpet slip: run 20261202-133907 stood ~13 cm too far
        out). Re-anchors the plan frame here. Returns the last leg's (goal, heading) in the new
        frame (moved with it even when the look finds too little cloth), or None when the shirt is not
        on the arm side (nothing re-anchored)."""
        io = self.io
        b = self.dr_pose()
        arm = np.array([math.sin(b[2]), -math.cos(b[2])])  # the base's -y (arm side), plan frame
        if (self._cloud().mean(0) - np.asarray(b[:2])) @ arm <= 0:
            return None
        sp.setdefault("reanchors", []).append([float(v) for v in b])
        io.reanchor()
        self.heading_reset()
        self.transform_model(lambda xy: G.to_frame(xy, b))
        # The plan frame moved here: the last leg goes with it even if the look below finds nothing.
        keep = G.to_frame(np.atleast_2d(np.asarray(goal, float)[:2]), b)[0], yaw - b[2]
        obs = self.observe(purpose="reposition_check", next_look=True)
        self._stow()
        if obs is None or not obs.any():
            return keep
        # From here the shirt is mostly behind the base and the head camera sees only its hem end,
        # so measure the hem directly (nearest seen cloth along the heading, within 0.3 m of the
        # model, robust to specks) and leave the model to the full look after the last turn.
        cloud = self._cloud()
        seen = G.mask_points(obs, *self.grid)
        if len(seen):
            dist = np.min(np.linalg.norm(seen[:, None, :] - cloud[None, :: max(1, len(cloud) // 400), :], axis=2), axis=1)
            seen = seen[dist < 0.30]
        if len(seen) < 30:
            self.log.warn("reposition: hem check saw too little cloth; keeping the planned stance")
            return keep
        near = float(np.percentile(seen[:, 0], 98))  # the hem: the cloth nearest along the heading (the shirt is behind)
        # 2 cm over the standoff: the move on to the shirt's side (Reposition2) first drives along this line.
        d = float(np.clip(near + sp.get("standoff", self.side_standoff_min()) + 0.02, -0.40, 0.30))
        self.ev("hem_check", near=near, drive=d)
        self.log.info(f"reposition: hem {-near:.2f} m behind the base; driving {100 * d:+.0f} cm so its side "
                      f"ends {100 * self.base_cloth_clearance + 2:.0f} cm from it")
        if abs(d) > 0.005:
            self.dr_drive(d)
        along = 0.5 * (float(cloud[:, 1].min()) + float(cloud[:, 1].max()))  # level with the shirt's middle
        return np.array([self.dr_pose()[0], along]), yaw - b[2]

    def _move_to_stance(self, sp):
        """Drive sp's route (turn points, then the stance pose), re-anchor there, look and line the
        fold model up with the cloth. Turns close on the base gyro (true_heading)."""
        io = self.io
        self.heading_reset()
        route = sp.get("route", [sp["turn"]])
        headings = sp.get("headings", [sp["pose"][2]])
        self.log.info(f"reposition ({sp.get('kind', 'side')}): to ({sp['pose'][0]:+.2f}, {sp['pose'][1]:+.2f}) heading "
                      f"{math.degrees(sp['pose'][2]):+.0f} deg via " + ", ".join(f"({x:+.2f}, {y:+.2f})" for x, y in route))
        self._stow()
        for _ in range(3):  # along the current heading to the first turn point (move_base_to_x)
            b = self.dr_pose()
            d = (route[0][0] - b[0]) / max(math.cos(b[2]), 0.5)
            if abs(d) < 0.005:
                break
            self.dr_drive(d, hold=True)
        legs = [np.asarray(p, float) for p in [*route[1:], sp["pose"][:2]]]
        headings = list(headings)
        wide = sp.get("kind") == "bottom" or bool(sp.get("long"))
        sp["pose_now"] = [float(v) for v in sp["pose"]]  # the stance in the current plan frame (sp["pose"]: as planned)
        for i in range(len(legs)):
            yaw, goal = headings[i], legs[i]
            self.turn_to(yaw)  # the turn is open loop: check and correct the heading before driving
            start = self.dr_pose()
            self._drive_leg(goal, yaw)
            self.ev("reposition_leg", goal=list(goal[:2]), heading=yaw, base=self.dr_pose(), odom=io.base_xy_yaw())
            if sp.get("kind") == "bottom" and i == len(legs) - 2:
                nxt = self._hem_check(sp, legs[-1], headings[-1])
                if nxt is not None:
                    legs[-1], headings[-1] = nxt
                    sp["pose_now"] = [float(legs[-1][0]), float(legs[-1][1]), float(headings[-1])]
            elif i < len(legs) - 1 and np.linalg.norm(np.asarray(goal[:2]) - start[:2]) >= self.LOOK_LEG_MIN:
                # A long leg ends a few degrees of heading off and 10-20 cm to the side (run
                # 20261207-171307: 14 cm past the hem after a 1.25 m leg). Look at the shirt and move
                # the rest of the route with it before going on.
                rest = self._relocate(sp, list(zip(legs[i + 1:], headings[i + 1:])), "route", wide=True)
                legs[i + 1:], headings[i + 1:] = [g for g, _ in rest], [h for _, h in rest]
        # Arrived: measure the stance on the shirt and drive the rest of the way to it.
        for attempt in range(self.STANCE_TRIES + 1):
            self._relocate(sp, [], "reached" if attempt == 0 else "corrected", wide=wide and attempt == 0)
            if attempt == self.STANCE_TRIES or not self._stance_fix(sp):
                break
        self.ev("reposition_reached", planned=sp["pose"], stance_now=sp["pose_now"], reanchors=sp.get("reanchors"),
                odom=io.base_xy_yaw())
        sp["done"] = True
        return True

    def _stow(self):
        """The arm as the base drives a stance move: pulled in, wrist down, at clear_lift. On the
        floor the arm only needs to clear the base (clear_lift, ~0.35), not the top of the mast: the
        trip to 0.98 and back cost ~11 s per move (run 20261207-155437). The looks during the move
        leave the arm in the look pose for this (observe next_look), not out past the base low over
        the floor where after_look would put it."""
        io = self.io
        clear = getattr(io, "clear_lift", None)
        io._raise_clear(0.98 if clear is None else clear)
        io.send({"wrist_extension": 0.0, "joint_wrist_pitch": PITCH_DOWN, "joint_wrist_yaw": 0.0, "joint_wrist_roll": 0.0})
        io.roll = 0.0

    LOOK_LEG_MIN = 0.5  # m: after a route leg this long, look at the shirt and correct the rest of the route

    STANCE_TOL = 0.03  # m: arrive this close to the stance, measured on the shirt, or drive the rest

    STANCE_TOL_YAW = math.radians(3.0)

    STANCE_FIX_MAX = 0.35  # m: further off than this the look is not trusted to drive on

    STANCE_TRIES = 2  # correction drives at most (each followed by another look)

    def _relocate(self, sp, rest, why, wide=False):
        """Re-anchor the plan frame where the base is, look, and line the fold model up with the
        shirt. The rest of the route [(goal xy, heading)] and the stance are tied to the
        shirt, so they move with the model (sp["pose_now"]). Returns the rest in the new frame."""
        io = self.io
        b = self.dr_pose()
        sp.setdefault("reanchors", []).append([float(v) for v in b])
        sp["reanchor_pose"] = [float(v) for v in b]  # previous plan frame -> new: G.to_frame(p, reanchor_pose)
        io.reanchor()
        self.heading_reset()
        self.transform_model(lambda xy: G.to_frame(xy, b))
        to = lambda xy: G.to_frame(np.atleast_2d(np.asarray(xy, float)), b)[0]
        rest = [(to(g), h - b[2]) for g, h in rest]
        sp["pose_now"] = [*to(sp["pose_now"][:2]), float(sp["pose_now"][2] - b[2])]
        ref = np.array(list(self.landmarks.values()), float)
        self.last_obs = obs = self.observe(purpose=f"reposition_{why}" if why != "reached" else "reposition",
                                           next_look=True)
        self._stow()
        self.obs_folds = len(self.folds_done)
        if obs is None or not obs.any():
            self.log.warn(f"reposition ({why}): no cloth in view; going on dead reckoning")
            return rest
        if wide:
            # A long drive and turns on carpet slip more than the wheels see: centre the model on the
            # cloth first, then register with a wider turn search.
            sp["centred"] = self.centre_on(obs, f"reposition ({why})")
        sp["registration"] = self.realign(obs, f"reposition ({why})", max_rot_deg=self.WIDE_ROT_DEG)
        f, dyaw = self._rigid_fit(ref, np.array(list(self.landmarks.values()), float))
        rest = [(f(g)[0], h + dyaw) for g, h in rest]
        sp["pose_now"] = [*f(sp["pose_now"][:2])[0], float(sp["pose_now"][2] + dyaw)]
        return rest

    def _stance_fix(self, sp):
        """After _relocate the base is at the plan frame's origin, heading 0, and sp["pose_now"] is the
        stance measured on the shirt. Drive and turn onto it if it is off by more than STANCE_TOL /
        STANCE_TOL_YAW. False when there is nothing (more) to do, or the correction is not safe."""
        px, py, pyaw = (float(v) for v in sp["pose_now"])
        off = math.hypot(px, py)
        dyaw = (pyaw + math.pi) % (2 * math.pi) - math.pi
        self.ev("stance_error", off_cm=round(100 * off, 1), along_cm=round(100 * px, 1), side_cm=round(100 * py, 1),
                yaw_deg=round(math.degrees(dyaw), 1))
        if off < self.STANCE_TOL and abs(dyaw) < self.STANCE_TOL_YAW:
            self.log.info(f"reposition: at the stance ({100 * off:.1f} cm, {math.degrees(dyaw):+.1f} deg off, on the shirt)")
            return False
        if off > self.STANCE_FIX_MAX:
            self.log.warn(f"reposition: the look puts the stance {100 * off:.0f} cm away; not driving on one look")
            self.ev("stance_fix_refused", off_cm=round(100 * off, 1), problems=["too far to trust one look"])
            return False
        if off >= self.STANCE_TOL:
            # from_start: run 20261208-132405 arrived 30 cm off with the base nearer the cloth than
            # the margin, so every correction (even one away from the cloth) read "cloth in the way"
            # and the base stayed put, out of reach of the next step.
            problems = G.route_problems(self._cloud(), (0.0, 0.0), [], (px, py), self.base_half_width,
                                        self.base_geom()[1] + self.cloth_margin(), self.cloth_margin(),
                                        from_start=True)
            if problems:
                self.log.warn(f"reposition: stance {100 * off:.0f} cm off but cloth in the way ({'; '.join(problems)}); staying")
                self.ev("stance_fix_refused", off_cm=round(100 * off, 1), problems=problems)
                return False
            self.log.info(f"reposition: stance {100 * px:+.0f} cm along, {100 * py:+.0f} cm to the side, "
                          f"{math.degrees(dyaw):+.0f} deg off (on the shirt): driving onto it")
            if abs(py) >= self.STANCE_TOL:
                aim = math.atan2(py, px)
                d = off
                if abs(aim) > math.pi / 2:  # behind: back up to it instead of turning round
                    aim, d = (aim + math.pi + math.pi) % (2 * math.pi) - math.pi, -off
                self.turn_to(aim)
                self.dr_drive(d)
            else:
                self.dr_drive(px)
        self.turn_to(pyaw)
        return True
