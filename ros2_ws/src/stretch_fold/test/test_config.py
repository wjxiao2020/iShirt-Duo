"""config.FoldConfig: every node parameter and its default in one place; the launch's TUNABLE list
comes from it."""

import importlib.util
import pathlib

import pytest

from stretch_fold import config

LAUNCH = pathlib.Path(__file__).resolve().parents[1] / "launch" / "fold_robot.launch.py"


def test_defaults_cover_the_parameters_the_node_reads():
    d = config.defaults()
    pkg = pathlib.Path(config.__file__).parent
    read = set()
    for f in ("robot_io.py", "task.py", "fold_node.py"):
        src = (pkg / f).read_text()
        for marker in ('p("', 'get_parameter("'):
            read |= {chunk.split('"')[0] for chunk in src.split(marker)[1:]}
    assert read - set(d) == set()
    assert d["side_standoff"] >= 0.1815 + d["base_cloth_clearance"]  # F4: never below the minimum standoff


def test_launch_tunables_come_from_the_config():
    pytest.importorskip("launch")
    spec = importlib.util.spec_from_file_location("fold_robot_launch", LAUNCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t = config.tunable()
    assert set(mod.TUNABLE) == set(t) and "jaw_roll" in t and "table_z" in t
    assert mod.TUNABLE["max_steps"] is int and mod.TUNABLE["table_z"] is float
    assert mod.TUNABLE["approach"]("true") is True and mod.TUNABLE["approach"]("false") is False
