"""SequentialScan: exact kNN by comparing the query with every vector. The ground truth."""

import numpy as np

from birdid.search.base import Index, top_k
from birdid.search.distance import DistanceCounter, l2_pairwise, l2_to_many

BATCH_ROWS = 256  # queries per matrix product in knn_batch (256 x 14,829 float32 = 15 MB)


class SequentialScan(Index):
    name = "sequential"
    exact = True

    def _build(self, vectors: np.ndarray, counter: DistanceCounter) -> None:
        self._vectors = vectors  # a reference; nothing is precomputed

    def _knn(self, query: np.ndarray, k: int, counter: DistanceCounter) -> tuple[np.ndarray, np.ndarray]:
        return top_k(l2_to_many(query, self._vectors, counter), k)

    def _knn_batch(self, queries: np.ndarray, k: int, counter: DistanceCounter) -> tuple[np.ndarray, np.ndarray]:
        ids = np.empty((len(queries), k), np.int64)
        dists = np.empty((len(queries), k), np.float32)
        for start in range(0, len(queries), BATCH_ROWS):
            block = l2_pairwise(queries[start:start + BATCH_ROWS], self._vectors, counter)
            for i, row in enumerate(block, start):
                ids[i], dists[i] = top_k(row, k)
        return ids, dists
