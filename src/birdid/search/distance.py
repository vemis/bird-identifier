"""The single shared distance: Euclidean (L2) on unit vectors, with counting.

Every distance evaluated anywhere in the project goes through these functions, so the
distance-computation count (the main cost measure for comparing indexes) is exact.

For unit vectors ||q - x||^2 = 2 - 2 q·x, so distances come from one matrix product.
Rounding makes 2 - 2 q·x slightly negative or positive near 0, so it is clipped at 0 and a
vector's distance to itself is ~1e-4 rather than exactly 0 (the square root magnifies the
error). Compare distances with a tolerance; never rely on exact zeros.
FAISS reports *squared* L2: wrappers must take the square root to match these values.
"""

import dataclasses

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Scale vectors ([D] or [N, D]) to unit L2 length as float32; zero or non-finite vectors raise."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("cannot normalize a zero or non-finite vector")
    return (x / norms).astype(np.float32, copy=False)


@dataclasses.dataclass
class DistanceCounter:
    """Number of distance evaluations. Use a fresh one per query (thread-safe, no mixing of indexes).

    ``extra`` collects index-specific numbers (e.g. graph hops) that end up in SearchStats.extra.
    """

    count: int = 0
    extra: dict = dataclasses.field(default_factory=dict)

    def add(self, n: int) -> None:
        self.count += int(n)

    def add_extra(self, values: dict) -> None:
        for key, value in values.items():
            self.extra[key] = self.extra.get(key, 0) + value

    def reset(self) -> None:
        self.count = 0
        self.extra = {}


def _from_dot(dot: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(2.0 - 2.0 * dot, 0.0)).astype(np.float32, copy=False)


def l2(q: np.ndarray, x: np.ndarray, counter: DistanceCounter) -> float:
    """Distance between two unit vectors; counts 1."""
    counter.add(1)
    return float(_from_dot(np.dot(q, x)))


def l2_to_many(q: np.ndarray, xs: np.ndarray, counter: DistanceCounter) -> np.ndarray:
    """[N] distances from one unit vector to N unit vectors; counts N."""
    counter.add(len(xs))
    return _from_dot(xs @ q)


def l2_pairwise(qs: np.ndarray, xs: np.ndarray, counter: DistanceCounter) -> np.ndarray:
    """[Q, N] distances between Q and N unit vectors; counts Q * N."""
    counter.add(len(qs) * len(xs))
    return _from_dot(qs @ xs.T)
