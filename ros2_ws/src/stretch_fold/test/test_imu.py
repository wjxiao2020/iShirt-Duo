"""Base gyro integration (StretchIO._on_imu): real dt, gaps integrated across."""

import types

import pytest

pytest.importorskip("rclpy")
from builtin_interfaces.msg import Time  # noqa: E402
from stretch_fold.robot_io import StretchIO  # noqa: E402


def _io():
    io = object.__new__(StretchIO)
    io._imu_yaw, io._imu_t, io._imu_wall, io._gyro_bias = 0.0, None, 0.0, 0.0
    io._odom = None
    return io


def _msg(t, gz):
    s = int(t)
    return types.SimpleNamespace(header=types.SimpleNamespace(stamp=Time(sec=s, nanosec=int(round((t - s) * 1e9)))),
                                 angular_velocity=types.SimpleNamespace(z=gz))


def test_a_gap_between_readings_is_integrated_not_dropped():
    # Registration held the executor for seconds: readings 0.5 s apart were dropped, turning lost.
    io = _io()
    for t in (10.0, 10.05, 10.10, 10.60, 10.65, 11.65):  # two gaps: 0.5 s and 1.0 s
        io._on_imu(_msg(t, 0.4))
    assert io._imu_yaw == pytest.approx(0.4 * 1.65)


def test_an_out_of_order_reading_adds_nothing():
    io = _io()
    for t in (5.0, 5.1, 5.05, 5.2):
        io._on_imu(_msg(t, 1.0))
    assert io._imu_yaw == pytest.approx(0.2)
