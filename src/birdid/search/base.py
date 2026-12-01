"""The interface every index implements, exact or approximate, hand-written or library-backed.

ids returned by knn are row positions in the vectors given to build(), never xeno-canto ids;
mapping rows to recordings is the engine's job. Excluding results (e.g. the query's own
recording) is not the index's job either.
"""

import abc
import dataclasses
import time

import numpy as np

from birdid.search.distance import DistanceCounter

UNIT_TOLERANCE = 1e-3


@dataclasses.dataclass
class SearchStats:
    distance_computations: int = 0
    time_s: float = 0.0
    extra: dict = dataclasses.field(default_factory=dict)  # index-specific numbers, e.g. visited nodes

    def __add__(self, other: "SearchStats") -> "SearchStats":
        extra = dict(self.extra)
        for key, value in other.extra.items():
            extra[key] = extra.get(key, 0) + value
        return SearchStats(self.distance_computations + other.distance_computations,
                           self.time_s + other.time_s, extra)

    def __radd__(self, other):  # lets sum() start from 0
        return self if other == 0 else NotImplemented


def top_k(distances: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k smallest of [N] distances as (ids, distances), ascending, ties broken by smaller id.

    Deterministic even at the k-th boundary: every candidate tied with the k-th value is
    considered before choosing by id (argpartition alone would pick among ties arbitrarily).
    """
    n = len(distances)
    k = min(k, n)
    if k < n:
        kth = np.partition(distances, k - 1)[k - 1]
        candidates = np.flatnonzero(distances <= kth)
    else:
        candidates = np.arange(n)
    order = np.lexsort((candidates, distances[candidates]))[:k]
    ids = candidates[order].astype(np.int64)
    return ids, distances[ids]


def check_unit_vectors(x: np.ndarray, what: str) -> None:
    norms = np.linalg.norm(x, axis=-1)
    if not np.allclose(norms, 1.0, atol=UNIT_TOLERANCE):  # also catches NaN/Inf
        raise ValueError(f"{what} must be L2-normalized (norms {norms.min():.4g}..{norms.max():.4g})")


class Index(abc.ABC):
    """Subclasses set ``name`` and ``exact`` and implement ``_build`` and ``_knn``.

    They compute every distance through ``birdid.search.distance`` with the counter they are
    given (or, for library indexes, add the library's own count to it).
    """

    name: str = "index"
    exact: bool = False
    build_distances_counted: bool = True  # False: the library does not report them -> build_stats says -1
    search_params: tuple[str, ...] = ()  # parameters that set_search_params may change without a rebuild

    def __init__(self, **params):
        self.params = params
        self.n = 0
        self.dim = 0
        self.build_time_s: float | None = None
        self.build_stats = SearchStats()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self.params.items())})"

    # --- public API --------------------------------------------------------------------------

    def build(self, vectors: np.ndarray) -> None:
        if not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32 or vectors.ndim != 2:
            raise ValueError("vectors must be a float32 array of shape [N, D]")
        if len(vectors) == 0:
            raise ValueError("cannot build an index over zero vectors")
        check_unit_vectors(vectors, "vectors")
        self.n, self.dim = vectors.shape
        counter = DistanceCounter()
        t = time.perf_counter()
        self._build(vectors, counter)
        self.build_time_s = time.perf_counter() - t
        count = counter.count if self.build_distances_counted else -1
        self.build_stats = SearchStats(count, self.build_time_s, counter.extra)

    def knn(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, SearchStats]:
        """The k nearest rows to one unit vector: ids [k'], distances [k'] ascending, stats.

        Exact indexes return k' = min(k, N); approximate ones return at most that many (e.g. an
        IVF probe may find fewer vectors). Ties are broken by smaller id.
        """
        query = self._check_query(query, ndim=1)
        k = self._check_k(k)
        counter = DistanceCounter()
        t = time.perf_counter()
        ids, dists = self._knn(query, k, counter)
        return ids, dists, SearchStats(counter.count, time.perf_counter() - t, counter.extra)

    def knn_batch(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, SearchStats]:
        """knn for each row of [Q, D] queries: ids [Q, k'], distances [Q, k'], summed stats.

        If an approximate index finds fewer results for some rows, they are padded with id -1 and
        distance inf (only then); use knn for ragged results.
        """
        queries = self._check_query(queries, ndim=2)
        k = self._check_k(k)
        counter = DistanceCounter()
        t = time.perf_counter()
        ids, dists = self._knn_batch(queries, k, counter)
        return ids, dists, SearchStats(counter.count, time.perf_counter() - t, counter.extra)

    def set_search_params(self, **params) -> None:
        """Change search-time parameters (e.g. ef_search, nprobe) of a built index without rebuilding."""
        if unknown := set(params) - set(self.search_params):
            raise ValueError(f"{type(self).__name__} cannot change {sorted(unknown)} without a rebuild;"
                             f" search parameters: {list(self.search_params)}")
        self.params.update(params)
        if self.n:
            self._apply_search_params()

    def _apply_search_params(self) -> None:
        """Push self.params into the built structure (indexes with search_params override this)."""

    # --- to implement ------------------------------------------------------------------------

    @abc.abstractmethod
    def _build(self, vectors: np.ndarray, counter: DistanceCounter) -> None: ...

    @abc.abstractmethod
    def _knn(self, query: np.ndarray, k: int, counter: DistanceCounter) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids int64 [k], distances float32 [k]) sorted by (distance, id); k <= N already."""

    def _knn_batch(self, queries: np.ndarray, k: int, counter: DistanceCounter) -> tuple[np.ndarray, np.ndarray]:
        """Default: one _knn per query. Override for speed, keeping the total count correct."""
        results = [self._knn(q, k, counter) for q in queries]
        return np.stack([r[0] for r in results]), np.stack([r[1] for r in results])

    # --- helpers -----------------------------------------------------------------------------

    def _check_query(self, query: np.ndarray, ndim: int) -> np.ndarray:
        if self.n == 0:
            raise RuntimeError(f"{type(self).__name__}.build() has not been called")
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != ndim or query.shape[-1] != self.dim:
            shape = "[D]" if ndim == 1 else "[Q, D]"
            raise ValueError(f"query must have shape {shape} with D={self.dim}, got {query.shape}")
        check_unit_vectors(query, "query")
        return query

    def _check_k(self, k: int) -> int:
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        return min(int(k), self.n)
