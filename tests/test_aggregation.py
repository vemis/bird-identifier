import numpy as np
import pytest

from birdid.search.aggregation import aggregate_windows, pool_query, pool_windows, species_vote
from birdid.search.sequential import SequentialScan

# 6 reference windows -> recordings: rows 0,1 -> rec 0; rows 2,3 -> rec 1; rows 4,5 -> rec 2
WINDOW_REC = np.array([0, 0, 1, 1, 2, 2])


def test_mean_uses_nearest_window_and_cap():
    ids = np.array([[0, 2, 1], [4, 0, 5]])  # two query windows, k=3
    dists = np.array([[0.1, 0.3, 0.4], [0.2, 0.5, 0.6]], np.float32)
    recs, scores = aggregate_windows(ids, dists, WINDOW_REC, "mean")
    # rec 0: min(0.1, 0.4)=0.1 and 0.5 -> 0.30; rec 1: 0.3 and cap 0.6 -> 0.45; rec 2: cap 0.4 and 0.2 -> 0.30
    np.testing.assert_array_equal(recs, [0, 2, 1])  # tie 0.30 broken by recording row
    np.testing.assert_allclose(scores, [0.30, 0.30, 0.45], atol=1e-6)


def test_hausdorff_takes_the_worst_window():
    ids = np.array([[0, 2, 1], [4, 0, 5]])
    dists = np.array([[0.1, 0.3, 0.4], [0.2, 0.5, 0.6]], np.float32)
    recs, scores = aggregate_windows(ids, dists, WINDOW_REC, "hausdorff")
    # rec 0: max(0.1, 0.5)=0.5; rec 1: max(0.3, 0.6)=0.6; rec 2: max(0.4, 0.2)=0.4
    np.testing.assert_array_equal(recs, [2, 0, 1])
    np.testing.assert_allclose(scores, [0.4, 0.5, 0.6], atol=1e-6)


def test_one_noisy_window_hurts_hausdorff_more_than_mean():
    # rec 0 matches 3 of 4 query windows perfectly; rec 1 is mediocre everywhere.
    ids = np.array([[0, 2], [1, 3], [0, 2], [2, 0]])
    dists = np.array([[0.05, 0.5], [0.05, 0.5], [0.05, 0.5], [0.5, 1.4]], np.float32)
    assert aggregate_windows(ids, dists, WINDOW_REC, "mean")[0][0] == 0
    assert aggregate_windows(ids, dists, WINDOW_REC, "hausdorff")[0][0] == 1


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        aggregate_windows(np.zeros((1, 1), int), np.zeros((1, 1)), WINDOW_REC, "median")


def test_pooled_single_window_equals_window_search(unit_vectors, unit_queries):
    window_rec = np.arange(len(unit_vectors))  # every recording has one window
    pooled = pool_windows(unit_vectors, window_rec, len(unit_vectors))
    np.testing.assert_allclose(pooled, unit_vectors, atol=1e-6)
    a, b = SequentialScan(), SequentialScan()
    a.build(unit_vectors)
    b.build(pooled)
    np.testing.assert_array_equal(a.knn(unit_queries[0], 10)[0], b.knn(pool_query(unit_queries[:1]), 10)[0])


def test_pool_is_normalized_mean():
    v = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    pooled = pool_windows(v, np.array([0, 0, 1]), 2)
    np.testing.assert_allclose(pooled, [[2**-0.5, 2**-0.5], [1, 0]], atol=1e-6)


def test_species_vote_weights_and_ties():
    # ranks 1..4: A, B, B, A -> A: 1 + 1/4 = 1.25, B: 1/2 + 1/3 = 0.833
    vote = species_vote(["A", "B", "B", "A"], m=10)
    assert [sp for sp, _ in vote] == ["A", "B"]
    assert sum(s for _, s in vote) == pytest.approx(1.0)
    assert vote[0][1] == pytest.approx(1.25 / (1.25 + 1 / 2 + 1 / 3))
    # only the top m count
    assert [sp for sp, _ in species_vote(["A", "B", "B", "B"], m=1)] == ["A"]
    # exact tie: A at rank 2 (1/2) vs B at ranks 3 and 6 (1/3 + 1/6) -> A, ranked earlier, wins
    vote = dict(species_vote(["X", "A", "B", "Y", "Z", "B"], m=10))
    assert vote["A"] == vote["B"]
    assert [sp for sp, _ in species_vote(["X", "A", "B", "Y", "Z", "B"], m=10)][1:3] == ["A", "B"]


def test_padded_rows_are_ignored():
    """An approximate index may return fewer hits for one window: -1 ids / inf distances are padding."""
    ids = np.array([[0, 2, 1], [4, -1, -1]])
    dists = np.array([[0.1, 0.3, 0.4], [0.2, np.inf, np.inf]], np.float32)
    recs, scores = aggregate_windows(ids, dists, WINDOW_REC, "mean")
    # window 2's cap is its last real distance 0.2: rec 0 -> (0.1 + 0.2)/2, rec 2 -> (0.4 + 0.2)/2, rec 1 -> (0.3+0.2)/2
    np.testing.assert_array_equal(recs, [0, 1, 2])
    np.testing.assert_allclose(scores, [0.15, 0.25, 0.30], atol=1e-6)
    assert np.all(np.isfinite(scores))
