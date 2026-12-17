"""Errors the robot primitives and fold steps raise."""

from __future__ import annotations


class MotionError(RuntimeError):
    pass


class Unreachable(MotionError):
    pass


class Contact(MotionError):
    """The driver aborted a goal on a guarded contact ("<joint> contact detected", error_code 100)."""

    def __init__(self, msg, joint):
        super().__init__(msg)
        self.joint = joint


CONTACT_ERROR = 100  # stretch_core joint_trajectory_server: guarded contact detected


def contact_joint(error_code, error_string):
    """Joint named in a driver contact abort ("joint_lift contact detected."), else None."""
    if error_code != CONTACT_ERROR or "contact detected" not in (error_string or ""):
        return None
    return error_string.split("contact detected")[0].strip(" '\".")


class GraspMiss(RuntimeError):
    """The planned grasp point is not on the cloth (cloth moved, or perception was off)."""
