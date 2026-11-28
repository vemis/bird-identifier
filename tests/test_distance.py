import numpy as np
import pytest
from conftest import random_unit

from birdid.search.distance import DistanceCounter, l2, l2_normalize, l2_pairwise, l2_to_many

TOL = 1e-3  # the dot-product formula loses precision near 0 (self-distance ~1e-4)


def test_normalize_gives_unit_length_float32():
    x = np.random.default_rng(0).standard_normal((10, 8)) * 5
    y = l2_normalize(x)
    assert y.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(l2_normalize(np.array([3.0, 4.0]))), 1.0, atol=1e-6)


@pytest.mark.parametrize("bad", [np.zeros(4), np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([np.nan, 1.0])])
def test_normalize_rejects_zero_and_nan(bad):
    with pytest.raises(ValueError):
        l2_normalize(bad)


def test_matches_explicit_difference():
    x = random_unit(50, 32)
    c = DistanceCounter()
    expected = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    np.testing.assert_allclose(l2_pairwise(x, x, c), expected, atol=TOL)
    np.testing.assert_allclose(l2_to_many(x[3], x, c), expected[3], atol=TOL)
    assert l2(x[1], x[2], c) == pytest.approx(expected[1, 2], abs=TOL)


def test_metric_properties():
    x = random_unit(200, 16, seed=3)
    d = l2_pairwise(x, x, DistanceCounter())
    np.testing.assert_allclose(d, d.T, atol=1e-6)  # symmetric
    assert d.min() >= 0 and d.max() <= 2 + 1e-6  # in [0, 2] for unit vectors
    assert np.abs(np.diag(d)).max() < TOL  # identity, up to rounding
    rng = np.random.default_rng(4)
    i, j, k = rng.integers(0, len(x), (3, 5000))
    assert np.all(d[i, k] <= d[i, j] + d[j, k] + 1e-5)  # triangle inequality: it is a metric


def test_distance_to_itself_never_negative_or_nan():
    x = random_unit(1000, 1536, seed=5)
    self_d = np.array([l2(v, v, DistanceCounter()) for v in x])
    assert np.all(self_d >= 0) and np.all(np.isfinite(self_d)) and self_d.max() < TOL


def test_counts_are_exact():
    x, q = random_unit(37, 8), random_unit(5, 8, seed=1)
    c = DistanceCounter()
    l2(q[0], x[0], c)
    assert c.count == 1
    l2_to_many(q[0], x, c)
    assert c.count == 1 + 37
    l2_pairwise(q, x, c)
    assert c.count == 1 + 37 + 5 * 37
    c.reset()
    assert c.count == 0
