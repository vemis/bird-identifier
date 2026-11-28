import numpy as np
import pytest

from birdid import config
from birdid.search.base import top_k
from birdid.search.sequential import SequentialScan


def test_matches_brute_force_argsort(unit_vectors, unit_queries):
    scan = SequentialScan()
    scan.build(unit_vectors)
    for q in unit_queries:
        ids, _, _ = scan.knn(q, 15)
        expected = np.argsort(np.linalg.norm(unit_vectors - q, axis=1), kind="stable")[:15]
        np.testing.assert_array_equal(ids, expected)


def test_count_is_n_per_query_and_q_times_n_per_batch(unit_vectors, unit_queries):
    scan = SequentialScan()
    scan.build(unit_vectors)
    assert scan.build_stats.distance_computations == 0  # nothing precomputed
    assert scan.knn(unit_queries[0], 5)[2].distance_computations == len(unit_vectors)
    assert scan.knn_batch(unit_queries, 5)[2].distance_computations == len(unit_queries) * len(unit_vectors)


def test_ties_broken_by_id():
    d = np.array([0.5, 0.2, 0.5, 0.2, 0.5, 0.9], np.float32)
    ids, dists = top_k(d, 3)
    np.testing.assert_array_equal(dists, d[[1, 3, 0]])
    np.testing.assert_array_equal(ids, [1, 3, 0])  # 0.5 is tied three times at the boundary: smallest id wins
    np.testing.assert_array_equal(top_k(d, 4)[0], [1, 3, 0, 2])
    np.testing.assert_array_equal(top_k(d, 10)[0], [1, 3, 0, 2, 4, 5])


def test_duplicate_vectors_tie_deterministically(unit_vectors):
    x = np.concatenate([unit_vectors[:10], unit_vectors[:10]])  # rows i and i+10 are identical
    scan = SequentialScan()
    scan.build(x)
    ids, _, _ = scan.knn(x[13], 2)
    np.testing.assert_array_equal(ids, [3, 13])


@pytest.mark.skipif(not (config.EMBEDDINGS_DIR / "perch_v2.npz").exists(), reason="embeddings not built")
def test_real_store_every_window_finds_itself():
    """All 14,829 windows; the only allowed 'miss' is an identical vector winning the tie by smaller id
    (XC721683 is an exact audio duplicate of XC721682)."""
    from birdid.embedding.store import EmbeddingStore, StorePaths

    store = EmbeddingStore.load(StorePaths.for_name("perch_v2"))
    scan = SequentialScan()
    scan.build(store.vectors)
    ids, dists, stats = scan.knn_batch(store.vectors, 2)
    rows = np.arange(store.n_windows)
    first_is_self_or_identical = (ids[:, 0] == rows) | np.all(store.vectors[ids[:, 0]] == store.vectors, axis=1)
    assert first_is_self_or_identical.all()
    assert np.all(ids[:, 0] <= rows)  # an identical vector wins only if its id is smaller
    assert dists[:, 0].max() < 2e-3  # float32 rounding of 2 - 2 q.x near 0; measured max 9.8e-4
    assert stats.distance_computations == store.n_windows**2
