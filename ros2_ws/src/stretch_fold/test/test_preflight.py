"""Driver state gate: no fold on an unhomed, runstopped or wrong-mode stretch_driver. Fake IO, no driver."""

import types

import pytest

pytest.importorskip("rclpy")
from stretch_fold.errors import MotionError  # noqa: E402
from stretch_fold.robot_io import StretchIO  # noqa: E402
SIO = StretchIO


def _io(mode="position", homed=True, runstopped=False, wait=0.1):
    io = types.SimpleNamespace(_mode=mode, _homed=homed, _runstopped=runstopped, driver_state_wait=wait,
                               events=[], warns=[])
    io.ev = lambda kind, **d: io.events.append((kind, d))
    io.log = types.SimpleNamespace(warn=io.warns.append, info=lambda *a: None)
    return io


def test_a_ready_robot_passes():
    io = _io()
    SIO.preflight(io)
    assert io.events == [("driver_state", {"mode": "position", "homed": True, "runstopped": False})]


@pytest.mark.parametrize("state, says", [({"homed": False}, "not homed"), ({"runstopped": True}, "runstop"),
                                         ({"mode": "navigation"}, "'navigation' mode")])
def test_an_unready_robot_is_refused_with_what_to_do(state, says):
    with pytest.raises(MotionError, match=says):
        SIO.preflight(_io(**state))


def test_a_driver_without_state_topics_is_let_through_with_a_warning():
    io = _io(mode=None, homed=None, runstopped=None)
    SIO.preflight(io)
    assert io.warns and "not checking" in io.warns[0]


def test_a_runstop_stops_the_next_goal_before_it_is_sent():
    sent = []
    io = types.SimpleNamespace(_runstopped=True, fjt=types.SimpleNamespace(send_goal_async=sent.append))
    io.check_runstop = lambda: SIO.check_runstop(io)
    with pytest.raises(MotionError, match="runstop"):
        SIO._execute(io, object())
    assert not sent
