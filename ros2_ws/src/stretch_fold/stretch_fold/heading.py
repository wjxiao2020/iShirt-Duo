"""Base heading and dead reckoning for stance moves: turns closed on the base gyro, position from
the wheels' travel along the true heading."""

from __future__ import annotations

import math

import numpy as np


class HeadingMixin:
    """Turns and drives that know where the base really points (FoldTask)."""

    def dr_reset(self):
        """Dead reckoning for a stance move: position from the wheels' distance along the true
        heading (gyro), not odometry's own pose. Odometry integrates its position along its own
        heading, which drifts 10-17 degrees over the turns on carpet: run 20261207-165716's 1.4 m
        leg down past the hem ended 28 cm off in odometry and the model came over 19 cm off."""
        self._dr = np.asarray(self.io.base_xy_yaw()[:2], float).copy()

    def dr_pose(self):
        """(x, y, yaw) of the base in the plan frame: dead-reckoned position, true heading."""
        return np.r_[self._dr, self.true_heading()]

    def dr_drive(self, d, hold=False):
        """move_base_by(d) along the base's heading, adding the distance the wheels covered to the
        dead-reckoned position along the true heading."""
        io = self.io
        a, th = io.base_xy_yaw(), self.true_heading()
        io.move_base_by(d, hold=hold)
        b = io.base_xy_yaw()
        ds = float((np.asarray(b[:2]) - a[:2]) @ [math.cos(a[2]), math.sin(a[2])])
        self._dr = self._dr + ds * np.array([math.cos(th), math.sin(th)])

    def heading_reset(self):
        """Start tracking the base heading from here (the start of a move, or a re-anchor)."""
        self._hd0 = (float(self.io.base_xy_yaw()[2]), self.io.imu_yaw())

    def true_heading(self):
        """Base heading in the plan frame for Reposition's turns: odometry's at heading_reset plus
        the gyro's turn since. Odometry alone without a usable IMU. Run 20261207-161739: after a
        move with two 90 degree turns odometry put the base on its planned pose to 0.2 degrees, but
        the next look found the shirt turned 8 degrees and 16 cm off (the wheels slip turning on
        carpet; odometry counts the slip as turning)."""
        o0, i0 = getattr(self, "_hd0", (0.0, None))
        i1 = self.io.imu_yaw()
        if i0 is None or i1 is None or self.io.imu_sign is None:  # no gyro, or not yet matched to a turn
            return float(self.io.base_xy_yaw()[2])
        return o0 + (self.io.imu_sign or 1.0) * (i1 - i0)

    IMU_RATIO = (0.8, 1.25)  # gyro turn / odometry turn accepted as the same turn (slip is a few %)

    def check_imu_turn(self, o0, i0):
        """After a turn: does the gyro agree with odometry (sign, rough size)? The first big turn
        settles the gyro's sign; a turn that does not match (wrong units, no gyro) switches the
        IMU off for the run, back to odometry."""
        io = self.io
        i1 = io.imu_yaw()
        if i0 is None or i1 is None:
            return
        do = (io.base_xy_yaw()[2] - o0 + math.pi) % (2 * math.pi) - math.pi
        di = i1 - i0
        if abs(do) < 0.2:
            return
        r = di / do
        lo, hi = self.IMU_RATIO
        sign = 1.0 if lo <= r <= hi else -1.0 if lo <= -r <= hi else None
        self.ev("imu_turn", odom=do, imu=di, ratio=r, sign=sign)
        if sign is None or (io.imu_sign is not None and sign != io.imu_sign):
            self.log.warn(f"base gyro turned {math.degrees(di):+.0f} deg where odometry turned {math.degrees(do):+.0f}: "
                          "turning on odometry from here")
            io.imu_on = False
            return
        if io.imu_sign is None:
            io.imu_sign = sign
            self.log.info(f"base gyro matches odometry (ratio {r:+.2f}): turns close on the gyro")

    def turn_to(self, yaw):
        """Turn the base to heading yaw (plan frame) on true_heading, to 0.6 degrees."""
        io = self.io
        for _ in range(3):
            err = (yaw - self.true_heading() + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 0.01:
                break
            o0, i0 = float(io.base_xy_yaw()[2]), io.imu_yaw()
            io.rotate_base(err)
            if io.imu_sign is None:
                # The first big turn decides whether the gyro is usable; once it is, true_heading
                # measures this turn on it too (heading_reset kept the gyro reading from before it),
                # and the next pass corrects what odometry missed.
                self.check_imu_turn(o0, i0)

    def _drive_leg(self, goal, yaw):
        """Drive along heading yaw until level with goal (dead-reckoned)."""
        h = np.array([math.cos(yaw), math.sin(yaw)])
        for _ in range(3):
            b = self.dr_pose()
            d = float((np.array(goal[:2]) - b[:2]) @ h)
            if abs(d) < 0.005:
                break
            self.dr_drive(d)
