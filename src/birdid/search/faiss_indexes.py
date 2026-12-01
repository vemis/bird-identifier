"""FAISS indexes behind the birdid Index interface. FAISS is imported only in this module.

Wrapper rules (so every FAISS index passes tests/test_index_contract.py):
- FAISS returns *squared* L2: take the square root (clipped at 0) to match birdid.search.distance.
- FAISS pads missing results with id -1 and distance ~3.4e38: padding is stripped, so an
  approximate index may return fewer than k results ("at most k"); exact ones return min(k, N).
- FAISS does not break ties by id: every row is re-sorted by (distance, id).
- FAISS's statistics counters are process-global, so each search and its counter read happen
  under one module-level lock (Streamlit serves sessions in threads).

Distance computations per query (verified with faiss 1.16, 2026-12-01):
- FaissFlat: N, known exactly (FAISS does not report it).
- FaissHNSW: hnsw_stats.ndis covers the greedy descent through the upper layers and the
  level-0 search (they add up exactly); the first distance, to the entry point, is not
  counted by FAISS, so 1 is added per query.
- FaissIVF: indexIVF_stats.ndis counts only the vectors in the probed lists; the coarse
  quantizer's nlist centroid distances are added per query.
- Build: neither HNSW insertion nor IVF k-means training is counted by FAISS, so
  build_stats.distance_computations is reported as -1 ("not available"), not 0.
"""

import math
import threading

import faiss
import numpy as np

from birdid.search.base import Index
from birdid.search.distance import DistanceCounter

_STATS_LOCK = threading.Lock()
NOT_AVAILABLE = -1


def _finish(sq_dists: np.ndarray, ids: np.ndarray, k: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per row: drop padding, sqrt, re-sort by (distance, id), keep k. Rows may have different lengths."""
    out_ids, out_d = [], []
    for d_row, i_row in zip(sq_dists, ids):
        keep = i_row >= 0
        i_row = i_row[keep].astype(np.int64)
        d_row = np.sqrt(np.maximum(d_row[keep], 0.0)).astype(np.float32)
        order = np.lexsort((i_row, d_row))[:k]
        out_ids.append(i_row[order])
        out_d.append(d_row[order])
    return out_ids, out_d


def _stack(rows: list[np.ndarray], fill, dtype) -> np.ndarray:
    """Rows of possibly different lengths -> one array; only exact indexes are guaranteed rectangular."""
    width = max((len(r) for r in rows), default=0)
    if all(len(r) == width for r in rows):
        return np.stack(rows).astype(dtype) if rows else np.zeros((0, 0), dtype)
    out = np.full((len(rows), width), fill, dtype)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


class _FaissIndex(Index):
    """Shared search path; subclasses create self._index and report distances per search."""

    build_distances_counted = False  # FAISS does not count distances while building
    TIE_MARGIN = 0  # extra results requested so ties at the k-th place can be broken by id

    def _search(self, queries: np.ndarray, k: int, counter: DistanceCounter):
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        k_search = min(self.n, k + self.TIE_MARGIN)
        with _STATS_LOCK:
            self._before_search(k_search)
            sq_dists, ids = self._index.search(queries, k_search)
            ndis, extra = self._distances(len(queries))
        counter.add(ndis)
        counter.add_extra(extra)
        return _finish(sq_dists, ids, k)

    def _before_search(self, k: int) -> None:
        """Reset FAISS's global statistics (called under the lock)."""

    def _distances(self, n_queries: int) -> tuple[int, dict]:
        raise NotImplementedError

    def _knn(self, query, k, counter):
        ids, dists = self._search(query[None, :], k, counter)
        return ids[0], dists[0]

    def _knn_batch(self, queries, k, counter):
        ids, dists = self._search(queries, k, counter)
        return _stack(ids, -1, np.int64), _stack(dists, np.inf, np.float32)

    def memory_bytes(self) -> int:
        return int(faiss.serialize_index(self._index).size)


class FaissFlat(_FaissIndex):
    """IndexFlatL2: exact; checks that the FAISS code path reproduces SequentialScan."""

    name = "faiss_flat"
    exact = True
    TIE_MARGIN = 8

    def _build(self, vectors, counter):
        self._index = faiss.IndexFlatL2(vectors.shape[1])
        self._index.add(np.ascontiguousarray(vectors))

    def _distances(self, n_queries):
        return n_queries * self.n, {}


class FaissHNSW(_FaissIndex):
    """IndexHNSWFlat: a navigable small-world graph. M neighbours per node (2M on level 0);
    ef_construction/ef_search are the candidate-list sizes when building/searching.
    In faiss 1.16 the search effort depends only on ef_search, not on k: with ef_search < k it
    still returns k results (from the nodes it visited), but recall@k drops."""

    name = "faiss_hnsw"
    exact = False
    search_params = ("ef_search",)

    def __init__(self, M: int = 16, ef_construction: int = 200, ef_search: int = 200):
        super().__init__(M=M, ef_construction=ef_construction, ef_search=ef_search)

    def _build(self, vectors, counter):
        self._index = faiss.IndexHNSWFlat(vectors.shape[1], self.params["M"])
        self._index.hnsw.efConstruction = self.params["ef_construction"]
        self._index.add(np.ascontiguousarray(vectors))
        self._apply_search_params()

    def _apply_search_params(self):
        self._index.hnsw.efSearch = self.params["ef_search"]

    def _before_search(self, k):
        faiss.cvar.hnsw_stats.reset()

    def _distances(self, n_queries):
        s = faiss.cvar.hnsw_stats
        return int(s.ndis) + n_queries, {"hops": int(s.nhops)}  # + the uncounted entry-point distance


class FaissIVF(_FaissIndex):
    """IndexIVFFlat: k-means partitions the vectors into nlist cells (inverted lists); a query
    scans the nprobe cells with the nearest centroids. nlist=None means round(sqrt(N)), so the
    same parameters also work for the small pooled-recording index."""

    name = "faiss_ivf"
    exact = False
    search_params = ("nprobe",)

    def __init__(self, nlist: int | None = None, nprobe: int = 32):
        super().__init__(nlist=nlist, nprobe=nprobe)

    def _build(self, vectors, counter):
        n, d = vectors.shape
        self.nlist = self.params["nlist"] or max(1, round(math.sqrt(n)))
        if self.nlist > n:
            raise ValueError(f"nlist={self.nlist} exceeds the {n} vectors")
        self._quantizer = faiss.IndexFlatL2(d)  # kept referenced: the IVF index does not own it
        self._index = faiss.IndexIVFFlat(self._quantizer, d, self.nlist, faiss.METRIC_L2)
        self._index.cp.min_points_per_centroid = 1  # small pooled sets: no warning spam
        self._index.train(np.ascontiguousarray(vectors))
        self._index.add(np.ascontiguousarray(vectors))
        self._apply_search_params()

    def _apply_search_params(self):
        self._index.nprobe = min(self.params["nprobe"], self.nlist)

    def _before_search(self, k):
        faiss.cvar.indexIVF_stats.reset()

    def _distances(self, n_queries):
        s = faiss.cvar.indexIVF_stats
        return int(s.ndis) + n_queries * self.nlist, {"lists_visited": int(s.nlist)}


def set_single_thread() -> None:
    """FAISS OpenMP threads = 1 (for timing comparisons with the single-threaded scan)."""
    faiss.omp_set_num_threads(1)
