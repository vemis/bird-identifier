"""Generic tests every index must pass. Phase 4 adds the FAISS indexes to INDEX_FACTORIES
(later via the registry), so they are held to the same contract automatically."""

import numpy as np
import pytest

from birdid.search.base import Index, SearchStats
from birdid.search.sequential import SequentialScan

INDEX_FACTORIES = {
    "sequential": SequentialScan,
}


@pytest.fixture(params=sorted(INDEX_FACTORIES))
def index(request, unit_vectors) -> Index:
    idx = INDEX_FACTORIES[request.param]()
    idx.build(unit_vectors)
    return idx


def test_metadata(index):
    assert isinstance(index.name, str) and index.name
    assert isinstance(index.exact, bool)
    assert isinstance(index.params, dict)
    assert index.n == 500 and index.dim == 64
    assert index.build_time_s is not None and index.build_time_s >= 0
    assert isinstance(index.build_stats, SearchStats)


def test_knn_shapes_dtypes_and_order(index, unit_queries):
    ids, dists, stats = index.knn(unit_queries[0], 10)
    assert ids.shape == (10,) and ids.dtype == np.int64
    assert dists.shape == (10,) and dists.dtype == np.float32
    assert np.all(np.diff(dists) >= 0)
    assert len(set(ids.tolist())) == 10 and ids.min() >= 0 and ids.max() < index.n
    assert isinstance(stats, SearchStats) and stats.distance_computations > 0 and stats.time_s >= 0


def test_distances_are_true_distances(index, unit_vectors, unit_queries):
    ids, dists, _ = index.knn(unit_queries[0], 5)
    np.testing.assert_allclose(dists, np.linalg.norm(unit_vectors[ids] - unit_queries[0], axis=1), atol=1e-3)


def test_k_larger_than_n_returns_n(index, unit_queries):
    ids, dists, _ = index.knn(unit_queries[0], 10_000)
    assert len(ids) == len(dists) == index.n


def test_batch_matches_single_queries(index, unit_queries):
    ids, dists, stats = index.knn_batch(unit_queries, 7)
    assert ids.shape == dists.shape == (len(unit_queries), 7)
    singles = [index.knn(q, 7) for q in unit_queries]
    np.testing.assert_array_equal(ids, np.stack([s[0] for s in singles]))
    np.testing.assert_allclose(dists, np.stack([s[1] for s in singles]), atol=1e-6)
    assert stats.distance_computations == sum(s[2].distance_computations for s in singles)


def test_repeated_queries_are_deterministic(index, unit_queries):
    a, b = index.knn(unit_queries[1], 10), index.knn(unit_queries[1], 10)
    np.testing.assert_array_equal(a[0], b[0])


def test_exact_index_finds_stored_vector_first(index, unit_vectors):
    if not index.exact:
        pytest.skip("only exact indexes guarantee this")
    ids, dists, _ = index.knn_batch(unit_vectors[:50], 3)
    np.testing.assert_array_equal(ids[:, 0], np.arange(50))
    assert dists[:, 0].max() < 1e-3


@pytest.mark.parametrize("bad", [
    lambda v: v.astype(np.float64),  # wrong dtype
    lambda v: v[0],  # 1-D
    lambda v: v * 2,  # not unit length
    lambda v: v[:0],  # empty
])
def test_build_rejects_bad_vectors(bad, unit_vectors):
    for factory in INDEX_FACTORIES.values():
        with pytest.raises(ValueError):
            factory().build(bad(unit_vectors))


def test_bad_queries_and_k_raise(index, unit_queries):
    with pytest.raises(ValueError):
        index.knn(unit_queries[0][:10], 5)  # wrong dimension
    with pytest.raises(ValueError):
        index.knn(unit_queries[0] * 3, 5)  # not unit length
    with pytest.raises(ValueError):
        index.knn(unit_queries[0], 0)
    with pytest.raises(ValueError):
        index.knn_batch(unit_queries[0], 5)  # batch needs [Q, D]


def test_query_before_build_raises(unit_queries):
    for factory in INDEX_FACTORIES.values():
        with pytest.raises(RuntimeError):
            factory().knn(unit_queries[0], 5)


def test_search_stats_add():
    a = SearchStats(10, 0.5, {"visited": 3})
    b = SearchStats(5, 0.25, {"visited": 1, "hops": 2})
    total = sum([a, b])
    assert total.distance_computations == 15 and total.time_s == pytest.approx(0.75)
    assert total.extra == {"visited": 4, "hops": 2}
