"""Generic tests every index must pass. INDEX_FACTORIES comes from the registry, so every
registered index (with its default parameters) is held to the same contract automatically.

Exact indexes return min(k, N) results identical to brute force; approximate ones return at
most that many, sorted, without padding, and must reach a recall floor on clustered data.
"""

import functools

import numpy as np
import pytest
from conftest import random_unit

from birdid.search.base import Index, SearchStats
from birdid.search.registry import INDEXES, make_index
from birdid.search.sequential import SequentialScan

INDEX_FACTORIES = {name: functools.partial(make_index, name) for name in INDEXES}
APPROXIMATE = [name for name in INDEXES if not INDEXES[name].cls.exact]


def clustered_unit(n, d=64, clusters=20, spread=0.4, seed=0):
    """Unit vectors around random centres: closer to real embeddings than uniform noise."""
    rng = np.random.default_rng(seed)
    centres = random_unit(clusters, d, seed=seed + 100)
    x = centres[rng.integers(0, clusters, n)] + spread * rng.standard_normal((n, d)) / np.sqrt(d)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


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


def test_k_larger_than_n_returns_at_most_n(index, unit_queries):
    ids, dists, _ = index.knn(unit_queries[0], 10_000)
    assert len(ids) == len(dists)
    if index.exact:
        assert len(ids) == index.n
    else:
        assert 1 <= len(ids) <= index.n


def test_no_padding_leaks(index, unit_queries):
    """FAISS pads missing results with id -1 and ~3.4e38; none of it may come out of knn."""
    for k in (1, 10, 499, 500, 10_000):
        ids, dists, _ = index.knn(unit_queries[2], k)
        assert np.all(ids >= 0) and np.all(np.isfinite(dists)) and np.all(dists <= 2 + 1e-3)
        assert len(set(ids.tolist())) == len(ids)


def test_batch_matches_single_queries(index, unit_queries):
    ids, dists, stats = index.knn_batch(unit_queries, 7)
    assert ids.shape == dists.shape == (len(unit_queries), 7)
    singles = [index.knn(q, 7) for q in unit_queries]
    np.testing.assert_array_equal(ids, np.stack([s[0] for s in singles]))
    np.testing.assert_allclose(dists, np.stack([s[1] for s in singles]), atol=1e-6)
    assert stats.distance_computations == sum(s[2].distance_computations for s in singles)


def test_build_stats_counted_or_marked_unavailable(index):
    assert index.build_stats.distance_computations >= 0 or index.build_stats.distance_computations == -1
    if not type(index).build_distances_counted:
        assert index.build_stats.distance_computations == -1  # "not available", never a fake 0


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


def test_faiss_flat_matches_sequential_exactly(unit_vectors, unit_queries):
    flat, scan = make_index("faiss_flat"), SequentialScan()
    flat.build(unit_vectors)
    scan.build(unit_vectors)
    for k in (1, 10, 100):
        f_ids, f_d, f_stats = flat.knn_batch(unit_queries, k)
        s_ids, s_d, s_stats = scan.knn_batch(unit_queries, k)
        np.testing.assert_array_equal(f_ids, s_ids)
        np.testing.assert_allclose(f_d, s_d, atol=1e-3)
        assert f_stats.distance_computations == s_stats.distance_computations == len(unit_queries) * 500


def test_faiss_flat_breaks_ties_by_id_like_sequential(unit_vectors):
    x = np.concatenate([unit_vectors[:10], unit_vectors[:10]])  # rows i and i+10 identical
    flat, scan = make_index("faiss_flat"), SequentialScan()
    flat.build(x)
    scan.build(x)
    for row in (3, 13):
        np.testing.assert_array_equal(flat.knn(x[row], 3)[0], scan.knn(x[row], 3)[0])


@pytest.mark.parametrize("name", APPROXIMATE)
def test_approximate_recall_and_fewer_distances(name):
    """Default parameters: recall@10 >= 0.9 against exact search on clustered data, with fewer
    distance computations than a scan (checks the counter wiring, not speed)."""
    x = clustered_unit(5000, seed=1)
    queries = clustered_unit(100, seed=2)
    index, scan = make_index(name), SequentialScan()
    index.build(x)
    scan.build(x)
    exact_ids, _, _ = scan.knn_batch(queries, 10)
    recall = []
    for q, truth in zip(queries, exact_ids):
        ids, _, stats = index.knn(q, 10)
        recall.append(len(set(ids.tolist()) & set(truth.tolist())) / 10)
        assert 0 < stats.distance_computations < len(x)
    assert np.mean(recall) >= 0.9


@pytest.fixture
def single_thread_faiss():
    import faiss

    before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    yield
    faiss.omp_set_num_threads(before)


@pytest.mark.parametrize("name", APPROXIMATE)
def test_approximate_results_are_deterministic_across_builds(name, single_thread_faiss):
    """Reproducible evaluation: with one thread (as evaluate_indexes.py runs), two builds give the
    same results. Multithreaded HNSW insertion does not guarantee an identical graph."""
    x, q = clustered_unit(2000, seed=3), clustered_unit(5, seed=4)
    a, b = make_index(name), make_index(name)
    a.build(x)
    b.build(x)
    np.testing.assert_array_equal(a.knn_batch(q, 20)[0], b.knn_batch(q, 20)[0])


def test_set_search_params_equals_fresh_build(single_thread_faiss):
    x, q = clustered_unit(2000, seed=5), clustered_unit(10, seed=6)
    for name, (param, value) in {"faiss_hnsw": ("ef_search", 20), "faiss_ivf": ("nprobe", 2)}.items():
        changed, fresh = make_index(name), make_index(name, **{param: value})
        changed.build(x)
        fresh.build(x)
        changed.set_search_params(**{param: value})
        assert changed.params[param] == value
        np.testing.assert_array_equal(changed.knn_batch(q, 10)[0], fresh.knn_batch(q, 10)[0])
    with pytest.raises(ValueError):
        make_index("faiss_hnsw").set_search_params(M=8)  # a build parameter
    with pytest.raises(ValueError):
        SequentialScan().set_search_params(ef_search=5)


def test_search_stats_add():
    a = SearchStats(10, 0.5, {"visited": 3})
    b = SearchStats(5, 0.25, {"visited": 1, "hops": 2})
    total = sum([a, b])
    assert total.distance_computations == 15 and total.time_s == pytest.approx(0.75)
    assert total.extra == {"visited": 4, "hops": 2}
