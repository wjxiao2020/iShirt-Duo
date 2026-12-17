"""FoldTask: the fold's state (plan, fold model, observations) and its behaviours."""

from __future__ import annotations

import json
import pathlib
import time
from typing import TYPE_CHECKING

import numpy as np

from stretch_fold import geometry as G
from stretch_fold import perception as P
from stretch_fold import runlog as RL
from stretch_fold import view as V
from stretch_fold.arm import PITCH_DOWN
from stretch_fold.grasp_check import GraspCheckMixin
from stretch_fold.heading import HeadingMixin
from stretch_fold.looks import LookMixin
from stretch_fold.reach import ReachMixin
from stretch_fold.registration import RegistrationMixin
from stretch_fold.stance import StanceMixin
from stretch_fold.steps import StepMixin

if TYPE_CHECKING:
    from rclpy.node import Node

    from stretch_fold.robot_io import StretchIO


class FoldTask(LookMixin, ReachMixin, StanceMixin, HeadingMixin, RegistrationMixin, StepMixin, GraspCheckMixin):
    """The fold-specific behaviours: perceive, plan, pick-place, verify."""

    def __init__(self, node: Node, io: StretchIO):
        self.node, self.io, self.log = node, io, node.get_logger()
        p = lambda n: node.get_parameter(n).value
        self.table_z = p("table_z")  # surface height: the floor (0)
        self.overshoot = p("overshoot")
        self.lift_frac = p("lift_frac")  # flat carry (wrist pitch turning mid-carry): carry height / travel
        self.place_height, self.layer_t, self.grasp_dz = p("place_height"), p("layer_thickness"), p("grasp_dz")
        self.max_steps = p("max_steps")
        self.first_grasp_out = p("first_grasp_out")
        # The shirt lies collar toward the robot: the template fit only tries orientations near that.
        self.shirt_angle = 180.0
        self.side_standoff, self.base_turn_radius = p("side_standoff"), p("base_turn_radius")
        self.far_stance = p("far_stance")
        self.bottom_route = p("bottom_route")
        if self.bottom_route not in ("auto", "forward", "backward"):
            raise ValueError(f"bottom_route must be auto, forward or backward, not {self.bottom_route!r}")
        if self.far_stance not in ("bottom", "side"):
            raise ValueError(f"far_stance must be bottom or side, not {self.far_stance!r}")
        self._base_half_width_param = p("base_half_width")  # fallback without a URDF (base_geom)
        self.base_cloth_clearance, self.base_cloth_margin = p("base_cloth_clearance"), p("base_cloth_margin")
        self.lay_height_ratio, self.pickup_lift = p("lay_height_ratio"), p("pickup_lift")
        self.side = None  # side stance (G.side_stance), set in plan()
        self.shirt_min_iou = p("shirt_min_iou")
        self.cloth_close_m, self.approach = p("cloth_close_m"), p("approach")
        self.refind_on = p("refind")
        self.jaw_roll_on = p("jaw_roll")  # roll the jaws across the edge (StretchIO.measure_jaw / roll_jaws)
        self._refound = {}  # step index -> observation it was last re-found on
        self.skipped_steps = set()  # step indices do_step skipped (a flap too short to fold)
        self.obs_folds = 0  # len(folds_done) when last_obs was taken
        self.realigned_folds = 0  # len(folds_done) when the model was last lined up with a look (realign)
        self.front_ty, self.front_lift = p("front_look_target_y"), p("front_look_lift")
        self.base_clearance = p("base_clearance")
        self.hover_floor = p("hover_floor")
        self.view = V.ViewState()
        self.view.table_z, self.view.table_info = self.table_z, f"surface z {self.table_z:.3f} m"
        self.view_snap = None  # name of the next view snapshot to save (set on behaviour-tree step ends)
        self.out = pathlib.Path(p("out_dir")) if p("out_dir") else None
        self.grid = (P.GRID_X, P.GRID_Y, P.GRID_RES)
        self.looks = []  # head looks (base_x, pan, tilt), set in perceive()
        self.steps, self.folds, self.flat_pts, self.bev0 = [], [], None, None
        self.folds_done: list[int] = []
        self.log_rows: list[dict] = []
        self.executed: list[dict] = []  # every pick-place in order
        self.attempts: dict[int, int] = {}
        self.grasp_failures: list[dict] = []
        self.last_obs = None
        self.grasp_miss_m = p("grasp_miss_m")
        # Post-lift grasp check: after closing, lift grasp_check_lift, close again and compare the
        # finger position with the empty-close position measured at start-up (calibrate_gripper).
        self.grasp_check = p("grasp_check")
        self.grasp_check_lift = p("grasp_check_lift")
        self.grasp_held_margin = p("grasp_held_margin")
        self.grip_empty = None
        # Grasp-check threshold from the first held grasp (see holding()) and gripper-camera vote.
        self.pinch_calibration, self.margin_calibrated = p("pinch_calibration"), False
        self.pinch_margin_frac, self.pinch_min_delta = p("pinch_margin_frac"), p("pinch_min_delta")
        self.grasp_vision = p("grasp_vision")
        self.vision_radius, self.vision_min_area_cm2 = p("vision_radius"), p("vision_min_area_cm2")
        self.last_grasp_reason = None
        # Wrist pitches a step can use: pointing down, then reach_pitch for points beyond that
        # reach (pitch_for). reach_pitch at PITCH_DOWN = wrist down only.
        self.reach_pitch = p("reach_pitch")
        self.pitches = [PITCH_DOWN] + ([self.reach_pitch] if abs(self.reach_pitch - PITCH_DOWN) > 0.05 else [])
        # (Not on/off: YAML reads those as booleans when passed with `ros2 run ... -p`.)
        for name, val, ok in (("grasp_check", self.grasp_check, ("gripper_pos", "none")),
                              ("grasp_vision", self.grasp_vision, ("require", "log", "none"))):
            if val not in ok:
                raise ValueError(f"{name}:={val!r}: use one of {', '.join(ok)}")
        # Run recording (runlog.py): run.json, events.jsonl, captures/ in out_dir.
        self.rl = RL.RunLog(self.out) if (self.out and p("record")) else None
        if self.rl:
            io.ev = self.ev
        self.t0 = time.time()

    def ev(self, kind, **data):
        if self.rl:
            self.rl.event(kind, **data)
        try:
            self._view_event(kind, data)
        except Exception:  # noqa: BLE001  (the view must never break the fold)
            pass

    def _view_event(self, kind, d):
        v = self.view
        if kind == "bt":
            if d.get("phase") == "start":
                v.status = f"{d['node']} ..."
            else:
                v.status = f"{d['node']}: {d.get('result')}"
                if d.get("error"):
                    v.error = str(d["error"]).strip().splitlines()[-1]
                self.view_snap = f"{d['node']}_{d.get('result', '')}"
        elif kind == "perceive":
            v.landmarks = {k: np.asarray(x, float) for k, x in d["landmarks"].items()}
        elif kind == "plan":
            v.last_check = f"plan: {len(d.get('steps', []))} steps"
        elif kind == "grasp_check":
            v.last_check = (f"grasp check {d.get('step', '')}: "
                            + ("HELD" if d.get("held") else f"EMPTY ({d.get('reason') or 'empty'})"))
        elif kind == "verify":
            v.last_check = f"verify {d.get('step', '')}: IoU {d.get('observed_iou', 0):.2f}"

    def _plan_steps(self):
        self.steps, self.folds = G.plan_triangle(self.landmarks)
        self.steps = self.steps[: self.max_steps]

    def plan(self):
        self._plan_steps()
        moved = self.approach_shirt()
        if moved is False:
            return False
        if moved:  # the model is in the new frame now: plan again from there
            self._plan_steps()
        self.side = None
        if any(st.get("stance") == "side" for st in self.steps):
            # Folds finished before the move (a fold split across it is not yet).
            moved = {st["fold"] for st in self.steps if st.get("stance") in ("side", "side2")}
            front = sorted({st["fold"] for st in self.steps if st.get("stance") not in ("side", "side2")} - moved)
            cloud = G.apply_folds(self.flat_pts, [self.folds[i] for i in front])
            try:
                self.side = self.away_stance(cloud)
            except ValueError as e:
                self.log.error(f"side stance: {e}")
                return False
            self.side["cloud_front"] = cloud
            self.ev("side_stance", pose=self.side["pose"], turn=self.side["turn"], far=self.side["far"])
            if self.side.get("kind") == "bottom":
                # From beyond the hem a long shirt's collar is past the arm's reach (run
                # 20261202-133907: 0.92 m out): those steps move on to the shirt's side (Reposition2).
                later = False
                for k, st in enumerate(self.steps):
                    if st.get("stance") != "side":
                        continue
                    later = later or not self.reach_planned(k, quiet=True)
                    if later:
                        st["stance"] = "side2"
                side2 = [st["label"] for st in self.steps if st.get("stance") == "side2"]
                if side2:
                    self.log.info(f"stances: out of reach beyond the hem, from the shirt's side: {'; '.join(side2)}")
                    self.ev("stances_side2", steps=side2)
        self.ev("plan", steps=[{"label": s["label"], "grasp": s["grasp"], "fold": s["fold"],
                                "stance": s.get("stance", "front")} for s in self.steps],
                folds=[[a, b, f] for a, b, f in self.folds])
        self._save()
        return all([self.front_clearance_ok(), self.plan_in_reach(), self.route_clearance_ok()])

    def route_clearance_ok(self):
        """The move to the far stance, checked on the shirt as the front folds will leave it, before
        the first fold: its first leg runs along the line the robot parked on, which no standoff can
        move, so a shirt too near it stops here with one message instead of at Reposition."""
        if self.side is None or self.side.get("cloud_front") is None:
            return True
        problems = self.side_clearance(self.side["cloud_front"])
        if not problems:
            return True
        self.ev("route_clearance", problems=problems)
        self.log.error(f"the drive around the shirt would pass the folded shirt closer than "
                       f"{100 * self.base_cloth_clearance:.0f} cm ({'; '.join(problems)}): move the shirt a few cm away "
                       "from the robot (or clear the floor past its ends) and run again")
        return False

    def _save(self):
        if not self.out:
            return
        js = lambda a: np.asarray(a).tolist()
        doc = {
            "landmarks": {k: js(v) for k, v in getattr(self, "landmarks", {}).items()},
            "steps": [{"label": s["label"], "grasp": js(s["grasp"]), "fold": s["fold"], "stance": s.get("stance", "front"),
                       **({"close_dir": js(s["close_dir"])} if s.get("close_dir") is not None else {}),
                       **({"required": True} if s.get("required") else {})} for s in self.steps],
            # After Reposition, landmarks/steps/folds are in the side-stance frame; reanchor_pose and
            # registration map the earlier (front) frame onto it.
            "side_stance": None if self.side is None else {k: js(v) if not isinstance(v, dict) else v
                                                           for k, v in self.side.items() if k != "cloud_front"},
            "folds": [[js(a), js(b), js(f)] for a, b, f in self.folds],
            "executed": self.executed,
            "verify": self.log_rows,
            "grasp_failures": self.grasp_failures,
            "wall_s": round(time.time() - self.t0, 1),
        }
        (self.out / "plan.json").write_text(json.dumps(doc, indent=1))
