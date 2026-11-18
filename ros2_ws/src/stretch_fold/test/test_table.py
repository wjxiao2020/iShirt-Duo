import numpy as np

from stretch_fold import use_fold_lib

use_fold_lib()
from fold import table as T  # noqa: E402

TABLE_Z = 0.74
K = np.array([[300.0, 0, 200], [0, 300.0, 150], [0, 0, 1]])
R_DOWN = np.diag([1.0, -1.0, -1.0])  # optical frame looking straight down, x_opt = x, y_opt = -y


def render(edge_y=-0.10, edge_slope=0.0, cam=(0.0, 0.0, TABLE_Z + 0.6), occluder_cols=None, noise=0.0, seed=0):
    """Depth image of a table (y < edge_y + slope*x, top at TABLE_Z) above a floor at z=0."""
    v, u = np.mgrid[0:300, 0:400]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1) @ R_DOWN.T
    c = np.asarray(cam)
    t_tab = (TABLE_Z - c[2]) / ray[..., 2]
    hit = c + t_tab[..., None] * ray
    on_table = hit[..., 1] < edge_y + edge_slope * hit[..., 0]
    depth = np.where(on_table, t_tab, (0.0 - c[2]) / ray[..., 2])
    if occluder_cols is not None:  # e.g. the robot's arm, 0.3 m in front of the camera
        depth[:, occluder_cols[0]:occluder_cols[1]] = 0.3
    if noise:
        depth = depth + np.random.default_rng(seed).normal(0, noise, depth.shape)
    return depth, c


def test_height_and_square_edge():
    depth, c = render()
    est = T.estimate_table(depth, K, R_DOWN, c)
    assert abs(est.z - TABLE_Z) < 0.002
    assert est.tilt_deg < 0.5
    assert abs(est.edge_y - (-0.10)) < 0.01 and abs(est.edge_angle_deg) < 1.0
    assert T.check(est) == []


def test_edge_angle_when_parked_crooked():
    depth, c = render(edge_slope=np.tan(np.radians(5.0)))
    est = T.estimate_table(depth, K, R_DOWN, c)
    assert abs(est.edge_angle_deg - 5.0) < 1.0


def test_base_pose_is_applied():
    # Same table, but the base is 5 cm further back (+y) and turned 3 deg: the edge must be
    # reported in the base frame.
    depth, c = render()
    yaw = np.radians(3.0)
    est = T.estimate_table(depth, K, R_DOWN, c, base_xy_yaw=(0.0, 0.05, yaw))
    assert abs(est.edge_angle_deg - (-3.0)) < 1.0
    assert abs(est.edge_y - (-0.15) / np.cos(yaw)) < 0.01


def test_occluding_arm_does_not_fake_an_edge():
    # A vertical band nearer the camera hides part of the edge; its outline must not be
    # mistaken for the table edge.
    depth, c = render(occluder_cols=(180, 220))  # ~8 cm wide, like the arm
    est = T.estimate_table(depth, K, R_DOWN, c)
    assert abs(est.z - TABLE_Z) < 0.002
    assert abs(est.edge_y - (-0.10)) < 0.01 and abs(est.edge_angle_deg) < 1.0


def test_edge_not_visible_is_reported_as_unknown():
    depth, c = render(occluder_cols=(0, 400))  # everything beyond the occluder hidden
    assert T.estimate_table(depth, K, R_DOWN, c) is None or T.estimate_table(depth, K, R_DOWN, c).edge_y is None
    depth, c = render(edge_y=0.5)  # table fills the view, its edge is out of frame
    est = T.estimate_table(depth, K, R_DOWN, c)
    assert abs(est.z - TABLE_Z) < 0.002 and est.edge_y is None


def test_noisy_depth_still_close():
    # Roughly D435i-level noise at 0.6 m.
    depth, c = render(noise=0.004)
    est = T.estimate_table(depth, K, R_DOWN, c)
    assert abs(est.z - TABLE_Z) < 0.003
    assert T.check(est) == []


def test_check_rejects_implausible():
    depth, c = render()
    est = T.estimate_table(depth, K, R_DOWN, c)
    assert T.check(est, z_limits=(0.8, 1.0))  # outside the allowed range
    assert T.check(None) == ["no horizontal surface found at table height"]
