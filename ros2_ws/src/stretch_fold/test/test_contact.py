"""Lift contact handling, touch-down, pinch calibration: robot-independent behaviour without a driver.

The driver is faked at StretchIO._execute (one goal -> ok/status/error_code/error_string/seconds),
with the joint failure patterns seen on the robot.
"""

import types

import numpy as np
import pytest

fold_node = pytest.importorskip("stretch_fold.fold_node")

CONTACT = (False, 6, 100, "joint_lift contact detected.", 0.02)
OK = (True, 4, 0, "", 1.0)
MODEL_OFF = 0.142  # grasp-centre z = lift - MODEL_OFF (what the URDF said on stretch-se3-3134)


class Lift:
    """Lift joint that stops at `stop` (a bin at the foot of the mast) and reports contact there."""

    def __init__(self, q=0.98, stop=None, dt=0.5):
        self.q, self.stop, self.dt, self.goals = q, stop, dt, []

    def execute(self, goal):
        target = dict(zip(goal.trajectory.joint_names, goal.trajectory.points[0].positions)).get("joint_lift")
        self.goals.append(target)
        if target is None:
            return OK
        if self.stop is not None and target < self.stop - 1e-9:
            self.q = self.stop
            return (False, 6, 100, "joint_lift contact detected.", self.dt)
        self.q = target
        return OK


def _io(lift, responses=None):
    io = object.__new__(fold_node.StretchIO)
    io.log = types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
    io.events = []
    io.ev = lambda kind, **d: io.events.append(kind)
    io.fjt = types.SimpleNamespace(wait_for_server=lambda timeout_sec: True)
    io.lift_range = (0.1, 1.09)
    io.pitch, io.offs, io.lift_min = fold_node.PITCH_DOWN, {}, {}
    io.set_pitch = lambda pitch: setattr(io, "pitch", pitch)
    io.joint = lambda name: lift.q
    io.grasp_point = lambda: np.array([0.0, -0.3, lift.q - MODEL_OFF])
    io.wait_settled = lambda **kw: True
    io.work_pose = lambda: (setattr(lift, "q", 0.98), setattr(io, "pitch", fold_node.PITCH_DOWN))
    if responses is None:
        io._execute = lift.execute
    else:
        it = iter(responses)
        io._execute = lambda goal: (lift.goals.append(goal), next(it))[1]
    return io


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(fold_node.time, "sleep", lambda s: None)


def test_contact_joint_parses_driver_message():
    assert fold_node.contact_joint(100, "joint_lift contact detected.") == "joint_lift"
    assert fold_node.contact_joint(100, "wrist_extension contact detected.") == "wrist_extension"
    assert fold_node.contact_joint(-4, "Time to execute ... exceeded") is None


def test_stale_flag_on_raise_is_resent():
    # The first raise of a run fails in 0.02 s with the lift unmoved; the re-send works.
    lift = Lift(q=0.142)
    io = _io(lift, [CONTACT, CONTACT, OK])
    io.send({"joint_lift": 0.98})
    assert len(lift.goals) == 3 and io.events.count("contact_retry") == 2


def test_stale_flag_on_raise_gives_up_after_retries():
    lift = Lift(q=0.142)
    io = _io(lift, [CONTACT] * 10)
    with pytest.raises(fold_node.Contact) as e:
        io.send({"joint_lift": 0.98})
    assert e.value.joint == "joint_lift"
    assert len(lift.goals) == 1 + fold_node.StretchIO.CONTACT_RETRIES_UP


def test_real_contact_going_down_raises_without_retry():
    # Lowering to the grasp, the lift moves for 0.49 s and stops on the bin/carpet.
    lift = Lift(q=0.24, stop=0.158, dt=0.49)
    io = _io(lift)
    with pytest.raises(fold_node.Contact):
        io.send({"joint_lift": 0.142})
    assert len(lift.goals) == 1


def test_instant_contact_going_down_retries_once():
    lift = Lift(q=0.158)
    io = _io(lift, [CONTACT] * 5)
    with pytest.raises(fold_node.Contact):
        io.send({"joint_lift": 0.142})
    assert len(lift.goals) == 1 + fold_node.StretchIO.CONTACT_RETRIES_DOWN


def test_timeout_is_not_a_contact():
    io = _io(Lift(), [(False, 6, -4, "exceeded the default_goal_timeout", 10.0)])
    with pytest.raises(fold_node.MotionError) as e:
        io.send({"joint_lift": 0.5})
    assert not isinstance(e.value, fold_node.Contact)


def test_grasp_descent_stops_on_contact_instead_of_failing():
    lift = Lift(q=0.24, stop=0.158)
    io = _io(lift)
    assert io.lower_to(0.0, allow_contact=True) == "contact"
    assert lift.q == pytest.approx(0.158)
    with pytest.raises(fold_node.Contact):
        _io(Lift(q=0.24, stop=0.158)).lower_to(0.0)


def test_lower_to_stops_at_lift_limit():
    lift = Lift(q=0.24)
    io = _io(lift)
    io.lift_range = (0.160, 1.09)
    assert io.lower_to(0.0) == "limit"
    assert lift.q == pytest.approx(0.160)
    assert lift.goals == [pytest.approx(0.160)]  # no repeated goals at the limit


def test_touch_down_finds_the_bin_and_raises_lift_limit():
    # stretch-se3-3134 with the bin on: model floor at lift 0.142, arm stops at ~0.158.
    lift = Lift(stop=0.158)
    io = _io(lift)
    r = io.touch_down(floor_z=0.0)
    assert r["contact"] and r["stop"] == "contact"
    assert r["model_lift"] == pytest.approx(0.142)
    assert r["lift"] == pytest.approx(0.158)
    assert r["z"] == pytest.approx(0.016)
    assert io.lift_lo() == pytest.approx(0.160)
    assert lift.q == pytest.approx(0.98)  # back in the work pose


def test_touch_down_limits_only_its_wrist_pitch():
    # Pitched forward the lift goes ~12 cm lower for the same height; a tray at the foot of the mast
    # stops the carriage there. That stop must not apply to wrist-down grasps, and vice versa.
    io = _io(Lift(stop=0.134))
    r = io.touch_down(floor_z=0.0, pitch=-1.05)
    assert r["contact"] and r["pitch"] == -1.05
    assert io.lift_lo(-1.05) == pytest.approx(0.136)
    assert io.lift_lo(fold_node.PITCH_DOWN) == pytest.approx(0.1)
    assert io.pitch == fold_node.PITCH_DOWN  # back in the work pose
    assert io.lift_range == (0.1, 1.09)


def test_touch_down_stop_above_start_height():
    lift = Lift(stop=0.25)  # something tall under the arm: stops on the first (fast) move
    io = _io(lift)
    r = io.touch_down(floor_z=0.0)
    assert r["contact"] and r["lift"] == pytest.approx(0.25) and r["steps"] == 0


def test_touch_down_without_a_stop_keeps_limits():
    io = _io(Lift())
    r = io.touch_down(floor_z=0.0)
    assert not r["contact"] and io.lift_lo() == pytest.approx(0.1)
    assert r["lift"] == pytest.approx(0.142 - 0.04)


EMPTY = -0.2936  # empty close on stretch-se3-3134
TEE = -0.2839  # one bite of the white tee after the lift


def _check_task(readings, vision=None, calibrate=True, vision_mode="require", margin=0.005):
    """FoldTask stand-in for holding(): `readings` are the finger readings after the post-lift close,
    one per call. io.calls records the gripper commands and readings in order."""
    it = iter(readings)
    calls = []

    def gripper_pos():
        calls.append("read")
        return next(it)

    io = types.SimpleNamespace(gripper=lambda closed: calls.append("close" if closed else "open"),
                               gripper_pos=gripper_pos, calls=calls)
    t = types.SimpleNamespace(
        grasp_check="gripper_pos", grip_empty=EMPTY, grasp_held_margin=margin, pinch_calibration=calibrate,
        margin_calibrated=False, pinch_margin_frac=0.5, pinch_min_delta=0.002, grasp_vision=vision_mode, io=io,
        log=types.SimpleNamespace(info=lambda *a: None, warn=lambda *a, **k: None), events=[])
    t.ev = lambda kind, **d: t.events.append((kind, d))
    t.vision_calls = 0

    def gripper_vision(label):
        t.vision_calls += 1
        return vision, {"area_cm2": 3.0 if vision else 0.0}

    t.gripper_vision = gripper_vision
    return t


def test_first_held_grasp_sets_the_threshold():
    t = _check_task([TEE, TEE], vision=True)
    assert fold_node.FoldTask.holding(t, "3/7 hem") is True  # judged against the 0.002 floor
    assert t.margin_calibrated and t.grasp_held_margin == pytest.approx(0.5 * (TEE - EMPTY))
    assert fold_node.FoldTask.holding(t, "5/7 hem") is True  # same bite passes the new threshold
    assert fold_node.FoldTask.holding(_check_task([EMPTY + 0.0003], vision=False)) is False


def test_threads_only_bite_does_not_calibrate():
    # Fingers barely past the 0.002 floor, but the gripper camera sees nothing hanging: not held,
    # and that bite must not set a too-low threshold for the rest of the run.
    t = _check_task([EMPTY + 0.003], vision=False)
    assert fold_node.FoldTask.holding(t) is False
    assert t.last_grasp_reason == "vision_empty" and not t.margin_calibrated


def test_fingers_close_again_before_the_reading():
    # The gripper eases its squeeze off after a stall, so the reading must follow a fresh close:
    # a pinch of carpet that stayed behind then reads as the empty close.
    t = _check_task([EMPTY + 0.0003], vision=False)
    assert fold_node.FoldTask.holding(t) is False
    assert t.io.calls == ["close", "read"]
    assert t.last_grasp_reason == "empty" and t.vision_calls == 1 and not t.margin_calibrated


SLEEVE = EMPTY + 0.0006  # run 20261201-124400: a held sleeve, fingers barely apart


def test_thin_sleeve_held_when_the_camera_sees_it():
    t = _check_task([SLEEVE], vision=True)
    assert fold_node.FoldTask.holding(t, "1/7 sleeve") is True
    assert t.events[0][1]["decided_by"] == "camera"
    assert not t.margin_calibrated  # fingers did not register it: no threshold from this bite


def test_no_gripper_camera_keeps_the_grasp():
    assert fold_node.FoldTask.holding(_check_task([TEE], vision=None)) is True
    t = _check_task([SLEEVE], vision=None)
    assert fold_node.FoldTask.holding(t) is True  # fingers cannot rule out a thin sleeve
    assert t.events[0][1]["decided_by"] == "unchecked"


def test_vision_log_mode_records_but_does_not_decide():
    t = _check_task([TEE], vision=False, vision_mode="log")
    assert fold_node.FoldTask.holding(t) is True
    assert t.events[0][1]["vision"] is False
    t = _check_task([SLEEVE], vision=True, vision_mode="log")
    assert fold_node.FoldTask.holding(t) is False and t.events[0][1]["vision"] is True


def test_grasp_height_never_below_touch_down():
    t = types.SimpleNamespace(table_z=0.0, layer_t=0.002, grasp_dz=-0.004, reach_z_min={})
    assert fold_node.FoldTask.grasp_z(t, 1) == pytest.approx(0.0)
    t.reach_z_min = {fold_node.PITCH_DOWN: 0.018}
    assert fold_node.FoldTask.grasp_z(t, 1) == pytest.approx(0.018)
    assert fold_node.FoldTask.grasp_z(t, 12) == pytest.approx(0.022)  # thick stack: model wins
    assert fold_node.FoldTask.grasp_z(t, 1, pitch=-1.05) == pytest.approx(0.0)  # found wrist down only


class TimedLift(Lift):
    """Lift that also records each goal's duration (s) and per-joint speeds (what the driver uses)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.durations, self.speeds, self.names = [], [], []

    def execute(self, goal):
        t = goal.trajectory.points[0].time_from_start
        self.durations.append(t.sec + t.nanosec * 1e-9)
        self.speeds.append(list(goal.trajectory.points[0].velocities))
        self.names.append(list(goal.trajectory.joint_names))
        return super().execute(goal)


def test_guarded_descent_slows_for_the_last_centimetres():
    lift = TimedLift(q=0.24)  # grasp centre at z 0.098
    io = _io(lift)
    assert io.lower_to(0.0, allow_contact=True) == "reached"
    assert lift.goals[0] == pytest.approx(0.142 + io.SLOW_ZONE)  # normal speed down to 3 cm above
    assert lift.speeds[0] == []  # driver default speed
    assert lift.goals[-1] == pytest.approx(0.142)
    assert lift.speeds[-1] == [pytest.approx(io.SLOW_SPEED)]  # then ~2 cm/s


def test_unguarded_moves_keep_normal_speed():
    lift = TimedLift(q=0.24)
    _io(lift).lower_to(0.0)
    assert lift.speeds == [[]]


def test_touch_down_drops_slowly_from_the_work_pose():
    lift = TimedLift()
    _io(lift).touch_down(floor_z=0.0)
    assert lift.speeds[lift.goals.index(pytest.approx(0.182))] == [pytest.approx(fold_node.StretchIO.DROP_SPEED)]


def test_low_look_stops_on_contact_and_still_aims_the_head():
    lift = TimedLift(stop=0.27)  # something under the arm above the 0.20 look lift
    io = _io(lift)
    io.move_base_to_x = lambda x: None
    io.look_lift, io.look_yaw = 0.20, 1.57
    io.aim_head(0.0, -1.59, -1.19)
    assert lift.q == pytest.approx(0.29)  # stopped at 0.27, backed off 2 cm
    assert lift.speeds[lift.goals.index(pytest.approx(0.20))] == [pytest.approx(fold_node.StretchIO.DROP_SPEED)]
    assert ["joint_head_pan", "joint_head_tilt"] in lift.names  # head aimed in its own goal


def test_speed_must_cover_every_joint():
    io = _io(TimedLift())
    with pytest.raises(ValueError):
        io.send({"joint_lift": 0.5, "wrist_extension": 0.1}, speed={"joint_lift": 0.02})


def test_stale_arm_contact_is_resent():
    lift = Lift(q=0.5)
    io = _io(lift, [(False, 6, 100, "wrist_extension contact detected.", 0.03), OK])
    io.send({"wrist_extension": 0.3}, settle=False)
    assert "contact_retry" in io.events


def test_real_arm_contact_raises():
    lift = Lift(q=0.5)
    io = _io(lift, [(False, 6, 100, "wrist_extension contact detected.", 2.5)])
    with pytest.raises(fold_node.Contact):
        io.send({"wrist_extension": 0.3}, settle=False)
    assert "contact_retry" not in io.events


class Arm(Lift):
    """Arm that stops retracting at `stop` with a contact abort."""

    def __init__(self, ext=0.45, stop=0.055):
        super().__init__(q=0.98)
        self.ext, self.stop, self.sent = ext, stop, []

    def execute(self, goal):
        j = dict(zip(goal.trajectory.joint_names, goal.trajectory.points[0].positions))
        self.sent.append(j)
        if "wrist_extension" in j:
            if j["wrist_extension"] < self.stop:
                self.ext = self.stop
                return (False, 6, 100, "wrist_extension contact detected.", 3.5)
            self.ext = j["wrist_extension"]
        return OK


def _arm_io(arm):
    io = _io(arm, None)
    io._execute = arm.execute
    io.joint = lambda name: arm.ext if name == "wrist_extension" else arm.q
    return io


def test_retract_stopped_near_the_end_counts_as_stowed():
    arm = Arm(stop=0.055)
    io = _arm_io(arm)
    io.send({"wrist_extension": 0.0, "joint_wrist_pitch": -1.57, "joint_wrist_yaw": 0.0})
    assert "retract_short" in io.events
    assert arm.sent[-1] == {"joint_wrist_pitch": -1.57, "joint_wrist_yaw": 0.0}  # rest of the goal still sent


def test_retract_stopped_far_out_still_raises():
    io = _arm_io(Arm(stop=0.20))
    with pytest.raises(fold_node.Contact):
        io.send({"wrist_extension": 0.0, "joint_wrist_pitch": -1.57})


def _look_io(q0):
    io = object.__new__(fold_node.StretchIO)
    io.q = {"joint_lift": q0}
    io.lifts = []
    io.joint = lambda name: io.q.get(name, 0.0)

    io.goals = []

    def send(joints, **kw):
        io.goals.append(dict(joints))
        if "joint_lift" in joints:
            io.lifts.append(round(joints["joint_lift"], 3))
        io.q.update(joints)
    io.send = send
    io.move_base_to_x = lambda x: None
    io.calibrate = lambda: None
    io.ev = lambda kind, **d: None
    io.log = types.SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
    io.look_lift, io.look_yaw = 0.20, 1.57
    io.work_pose = lambda: send({"joint_lift": 0.98})
    return io


def test_floor_look_stays_low():
    # Run 141711: each look went 0.23 -> 0.98 -> 0.20 -> 0.98 on the lift (~20 s). On the floor
    # (clear_lift) the arm only rises to clear_lift around the look and waits there after it.
    io = _look_io(0.23)
    io.clear_lift = 0.35
    io.aim_head(0.0, -1.57, -1.19)
    io.after_look()
    assert io.lifts == [0.35, 0.20, 0.35] and max(io.lifts) < 0.5


def test_table_look_keeps_the_work_pose():
    io = _look_io(0.80)
    io.clear_lift = None
    io.aim_head(0.0, -1.57, -1.19)
    io.after_look()
    assert io.lifts[0] == 0.98 and io.lifts[-1] == 0.98


def test_raise_to_the_top_goes_in_chunks_under_the_driver_timeout():
    # Run 20261207-161613: one 0.98 goal from low down passed the driver's 10 s goal timeout.
    io = _look_io(0.10)
    io._raise_clear(0.98)
    steps = np.diff([0.10] + io.lifts)
    assert io.lifts[-1] == 0.98 and len(io.lifts) == 3
    assert max(steps) <= fold_node.StretchIO.LIFT_CHUNK + 1e-9
    io = _look_io(0.80)  # a short raise is still one goal
    io._raise_clear(0.98)
    assert io.lifts == [0.98]


def test_look_pulls_the_arm_in_before_turning_the_wrist():
    # Run 144617: retract and wrist turn in one goal stalled the wrist against the robot.
    io = _look_io(0.23)
    io.q["wrist_extension"] = 0.40
    io.clear_lift = 0.20
    io.aim_head(0.0, -1.57, -1.19)
    ret = [g for g in io.goals if "wrist_extension" in g]
    turn = [g for g in io.goals if g.get("joint_wrist_yaw") == pytest.approx(1.57)]
    assert ret[0]["joint_wrist_yaw"] == 0.0 and "wrist_extension" not in turn[0]
    assert io.goals.index(ret[0]) < io.goals.index(turn[0])


def test_base_drives_faster_only_with_the_arm_in():
    io = _look_io(0.35)
    io.q["wrist_extension"] = 0.01
    assert io.base_speed() == io.BASE_SPEED_STOWED > io.BASE_SPEED
    io.q["wrist_extension"] = 0.30
    assert io.base_speed() == io.BASE_SPEED


def test_floor_wrist_turns_without_the_trip_to_the_top():
    io = _look_io(0.19)
    io.clear_lift, io.table_z, io.pitch = 0.20, 0.0, fold_node.PITCH_DOWN
    io.q["joint_wrist_pitch"] = fold_node.PITCH_DOWN
    io.grasp_point = lambda: np.array([0.0, -0.5, io.q["joint_lift"] - 0.13])
    io.lower_to = lambda z, **kw: io.send({"joint_lift": z + 0.13})
    io.turn_wrist = lambda p: (io.q.update({"joint_wrist_pitch": p}), setattr(io, "pitch", p))
    io.set_pitch(-1.05)  # forward: turns where it is (6 cm up)
    assert io.lifts == [] and io.pitch == -1.05
    io.set_pitch(fold_node.PITCH_DOWN)  # back down: only up to TURN_DOWN_Z, not the top
    assert io.lifts == [pytest.approx(io.TURN_DOWN_Z + 0.13)] and max(io.lifts) < 0.5
