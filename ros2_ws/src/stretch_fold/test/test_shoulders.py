"""Shoulder landmarks: the corner where the sleeve's top edge meets the shoulder line, with or
without a collar notch (run 142633: a flat-laid tee showed a smooth dome at the neck)."""
import numpy as np
import pytest

from stretch_fold import use_fold_lib

use_fold_lib()
from fold import perception as P  # noqa: E402


def edge(*corners, step=0.002):
    """Dense points along a polyline (canonical frame: collar toward -y)."""
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.linalg.norm(b - a) / step))
        pts += [a + (b - a) * s for s in np.linspace(0, 1, n, endpoint=False)]
    pts.append(np.asarray(corners[-1], float))
    return np.array(pts)


# Left half of the collar-side edge: sleeve top corner -> steep sleeve top edge -> shoulder corner
# at x = -0.22 -> shallow shoulder line up to the neck at x = 0.
SLEEVE_TOP, SHOULDER = (-0.42, 0.16), (-0.22, 0.04)


def test_corner_on_a_dome_neckline():
    pts = edge(SLEEVE_TOP, SHOULDER, (-0.10, 0.012), (0.0, 0.0))
    sh = P._shoulder_corner(pts, SLEEVE_TOP[0], 0.0, x_armpit=-0.27)
    assert sh[0] == pytest.approx(SHOULDER[0], abs=0.015)


def test_corner_with_a_collar_notch():
    pts = edge(SLEEVE_TOP, SHOULDER, (-0.08, 0.0), (-0.06, 0.05), (0.0, 0.07))
    sh = P._shoulder_corner(pts, SLEEVE_TOP[0], 0.0, x_armpit=-0.27)
    assert sh[0] == pytest.approx(SHOULDER[0], abs=0.015)


def test_mirrored_right_side():
    pts = edge(SLEEVE_TOP, SHOULDER, (-0.10, 0.012), (0.0, 0.0)) * np.array([-1.0, 1.0])
    sh = P._shoulder_corner(pts, -SLEEVE_TOP[0], 0.0, x_armpit=0.27)
    assert sh[0] == pytest.approx(-SHOULDER[0], abs=0.015)


def test_corner_stays_on_the_body_when_the_sleeve_bends_first():
    """A sleeve laid with a kink out on it must not pull the shoulder past the armpit."""
    pts = edge(SLEEVE_TOP, (-0.36, 0.05), (-0.22, 0.035), (0.0, 0.0))
    sh = P._shoulder_corner(pts, SLEEVE_TOP[0], 0.0, x_armpit=-0.27)
    assert sh[0] >= -0.27
