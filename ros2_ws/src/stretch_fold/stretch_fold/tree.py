"""The behaviour tree: py_trees over blocking behaviours run in worker threads."""

from __future__ import annotations

import threading
import traceback
from typing import TYPE_CHECKING

import py_trees

if TYPE_CHECKING:
    from stretch_fold.robot_io import StretchIO
    from stretch_fold.task import FoldTask


class Job(py_trees.behaviour.Behaviour):
    """Runs a blocking behaviour in a worker thread; RUNNING until it returns.
    True/None -> SUCCESS, False or an exception -> FAILURE (logged)."""

    def __init__(self, name, fn, logger, ev=lambda kind, **d: None):
        super().__init__(name)
        self.fn, self.logger_, self.ev = fn, logger, ev
        self._result = None
        self._thread = None

    def initialise(self):
        self._result = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        self.ev("bt", node=self.name, phase="start")
        err = None
        try:
            ok = self.fn()
            self._result = py_trees.common.Status.FAILURE if ok is False else py_trees.common.Status.SUCCESS
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            self.logger_.error(f"[{self.name}] {err}\n{traceback.format_exc(limit=3)}")
            self._result = py_trees.common.Status.FAILURE
        self.ev("bt", node=self.name, phase="end", result=self._result.name, error=err)

    def update(self):
        return self._result or py_trees.common.Status.RUNNING


def build_tree(task: FoldTask, io: StretchIO, logger):
    S, R = py_trees.composites.Sequence, py_trees.decorators.Retry
    J = lambda name, fn: Job(name, fn, logger, task.ev)

    folds_seq = S("Folds", memory=True, children=[])

    class Expand(py_trees.behaviour.Behaviour):
        """Adds one subtree per planned step (synchronous, in the tick thread)."""

        def update(self):
            if not folds_seq.children:
                for k, st in enumerate(task.steps):
                    if st.get("stance") == "side" and (k == 0 or task.steps[k - 1].get("stance") != "side"):
                        folds_seq.add_child(J("Reposition", task.reposition))
                    if st.get("stance") == "side2" and (k == 0 or task.steps[k - 1].get("stance") != "side2"):
                        folds_seq.add_child(J("Reposition2", task.reposition_side))
                    folds_seq.add_child(S(st["label"], memory=True, children=[
                        J("CheckReach", lambda k=k: task.check_reach_or_move(k)),
                        R("RetryPickPlace", J("PickPlace", lambda k=k: task.do_step(k)), num_failures=3),
                        J("Verify", lambda k=k: task.verify(k)),
                    ]))
                logger.info(f"plan: {len(task.steps)} steps")
            return py_trees.common.Status.SUCCESS

    def final():
        return task.verify(len(task.steps) - 1, final=True) if task.steps else True

    root = S("FoldShirt", memory=True, children=[
        J("PositionMode", io.position_mode),
        J("AnchorHere", io.anchor_here),
        J("CalibrateGripper", task.calibrate_gripper),
        J("CalibrateReach", task.calibrate_reach),
        R("RetryPerceive", J("Perceive", task.perceive), num_failures=2),
        J("Plan", task.plan),
        Expand("ExpandPlan"),
        folds_seq,
        # One retry: a single dropped driver command should not fail a fold that already succeeded.
        R("RetryFinalInspect", J("FinalInspect", final), num_failures=2),
    ])
    return root
