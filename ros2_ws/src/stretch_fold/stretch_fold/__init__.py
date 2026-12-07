"""stretch_fold: t-shirt folding on the floor with Hello Robot Stretch, through the standard
stretch_driver interfaces."""

import os
import pathlib


def repo_root() -> pathlib.Path:
    """The git checkout this package runs from (colcon --symlink-install links back into it), or
    FOLD_REPO_ROOT."""
    env = os.environ.get("FOLD_REPO_ROOT")
    if env:
        return pathlib.Path(env)
    for p in pathlib.Path(__file__).resolve().parents:
        if (p / "ros2_ws" / "src" / "stretch_fold").is_dir():
            return p
    raise RuntimeError("Cannot find the repo (ros2_ws/src/stretch_fold above this file). Set FOLD_REPO_ROOT.")
