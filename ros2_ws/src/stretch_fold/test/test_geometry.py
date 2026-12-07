import numpy as np

from stretch_fold import geometry as G


def _look_down_camera(height=1.0):
    # Optical frame looking straight down (z_opt = -z_world), x_opt = x_world, y_opt = -y_world.
    R = np.diag([1.0, -1.0, -1.0])
    t = np.array([0.0, -0.4, 0.74 + height])
    K = np.array([[300.0, 0, 200], [0, 300.0, 150], [0, 0, 1]])
    return K, R, t


def test_birdseye_projects_square_to_table():
    K, R, t = _look_down_camera()
    mask = np.zeros((300, 400), bool)
    # 60x60 px square centred on the principal point = 0.2 m at 1 m height.
    mask[120:180, 170:230] = True
    bev, seen = G.birdseye(mask, K, R, t, 0.74, (-0.8, 0.8), (-0.9, 0.0), 0.005)
    pts = G.mask_points(bev, (-0.8, 0.8), (-0.9, 0.0), 0.005)
    assert abs(pts[:, 0].mean()) < 0.01 and abs(pts[:, 1].mean() + 0.4) < 0.01
    area = len(pts) * 0.005 ** 2
    assert abs(area - 0.2 * 0.2) / 0.04 < 0.1


def test_layers_model_counts_folded_stack():
    xs, ys = np.meshgrid(np.arange(-0.1, 0.1, 0.005), np.arange(-0.1, 0.1, 0.005))
    pts = np.c_[xs.ravel(), ys.ravel()]
    assert G.layers_at(pts, [0.05, 0.0], 0.005 ** 2) == 1
    folded = G.apply_folds(pts, [(np.array([0.0, -1]), np.array([0.0, 1]), np.array([-0.05, 0]))])
    assert G.layers_at(folded, [0.05, 0.0], 0.005 ** 2) == 2
    assert G.layers_at(folded, [-0.05, 0.0], 0.005 ** 2) == 0
