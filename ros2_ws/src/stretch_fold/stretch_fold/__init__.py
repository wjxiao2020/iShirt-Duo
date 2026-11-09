"""stretch_fold: t-shirt folding on Stretch through the standard stretch_driver interfaces.

The perception / fold-geometry library lives in the repo's `sim/fold` package (shared with
the raw-MuJoCo experiments). `use_fold_lib()` puts it on sys.path.
"""

import os
import pathlib
import sys


def repo_root() -> pathlib.Path:
    env = os.environ.get("FOLD_REPO_ROOT")
    if env:
        return pathlib.Path(env)
    for p in pathlib.Path(__file__).resolve().parents:
        if (p / "sim" / "fold" / "__init__.py").is_file():
            return p
    raise RuntimeError("Cannot find the repo (sim/fold). Set FOLD_REPO_ROOT to the robotics repo root.")


def use_fold_lib() -> pathlib.Path:
    root = repo_root()
    sim = str(root / "sim")
    if sim not in sys.path:
        sys.path.insert(0, sim)
    return root
