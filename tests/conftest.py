import numpy as np
import pytest


def random_unit(n, d=64, seed=0):
    x = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def unit_vectors():
    return random_unit(500, 64, seed=0)


@pytest.fixture
def unit_queries():
    return random_unit(20, 64, seed=1)
