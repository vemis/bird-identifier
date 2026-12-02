import numpy as np
import pandas as pd
import pytest
from conftest import random_unit

from birdid.embedding.store import EmbeddingStore
from birdid.engine import SearchEngine
from birdid.search.sequential import SequentialScan


@pytest.fixture
def reference():
    """40 recordings x 3 windows; 4 species, each with its own cluster direction."""
    rng = np.random.default_rng(0)
    centers = random_unit(4, 32, seed=9)
    vectors, window_rec = [], []
    for r in range(40):
        for _ in range(3):
            v = centers[r % 4] + 0.35 * rng.standard_normal(32)
            vectors.append(v / np.linalg.norm(v))
            window_rec.append(r)
    store = EmbeddingStore(vectors=np.array(vectors, np.float32), window_rec=np.array(window_rec, np.int32),
                           window_start_s=np.zeros(120, np.float32), raw_norm=np.ones(120, np.float32),
                           rec_ids=np.arange(100, 140))
    md = pd.DataFrame({"species": [f"sp{r % 4}" for r in range(40)]}, index=np.arange(100, 140))
    return store, md


@pytest.mark.parametrize("aggregation", ["mean", "hausdorff", "pooled"])
def test_copy_of_a_reference_recording_ranks_first(reference, aggregation):
    store, md = reference
    engine = SearchEngine(store, SequentialScan(), md, aggregation=aggregation, k_windows=20, vote_m=5)
    query = store.vectors[store.windows_of(117)]
    result = engine.search_vectors(query)
    assert result.rec_ids[0] == 117
    assert result.scores[0] < 1e-3 and np.all(np.diff(result.scores) >= 0)
    assert result.predicted_species == "sp1"
    expected = 3 * store.n_windows if aggregation != "pooled" else store.n_recordings
    assert result.stats.distance_computations == expected  # W x N, or N_recordings for pooled


def test_window_hits_and_max_results(reference):
    store, md = reference
    engine = SearchEngine(store, SequentialScan(), md, k_windows=7, max_results=5)
    result = engine.search_vectors(store.vectors[:2])
    assert result.window_ids.shape == result.window_dists.shape == (2, 7)
    assert len(result.rec_ids) == 5


def test_unknown_aggregation_raises(reference):
    store, md = reference
    with pytest.raises(ValueError):
        SearchEngine(store, SequentialScan(), md, aggregation="median")


class FakeEmbedder:
    """Stands in for PerchEmbedder: 'embeds' by returning fixed window vectors (no TensorFlow)."""

    def __init__(self, vectors, n_silent=0):
        self.vectors, self.n_silent = vectors, n_silent

    def embed(self, audio):
        from birdid.embedding.model import WindowEmbeddings

        n = len(self.vectors)
        return WindowEmbeddings(vectors=self.vectors, logits=np.zeros((n, 1), np.float32),
                                start_s=np.arange(n, dtype=np.float32) * 5 + 5 * self.n_silent,
                                raw_norm=np.ones(n, np.float32), peak=np.ones(n + self.n_silent, np.float32),
                                n_windows=n + self.n_silent)


@pytest.mark.parametrize("aggregation", ["mean", "pooled"])
def test_search_audio_uses_the_embedder(reference, aggregation):
    store, md = reference
    engine = SearchEngine(store, SequentialScan(), md, aggregation=aggregation, k_windows=20)
    result = engine.search_audio(np.zeros(160_000, np.float32), FakeEmbedder(store.vectors[store.windows_of(121)], 1))
    assert result.rec_ids[0] == 121
    assert result.n_silent == 1
    np.testing.assert_array_equal(result.query_start_s, [5, 10, 15])


def test_search_audio_all_silent_raises(reference):
    store, md = reference
    engine = SearchEngine(store, SequentialScan(), md)
    with pytest.raises(ValueError, match="silent"):
        engine.search_audio(np.zeros(160_000, np.float32), FakeEmbedder(np.zeros((0, 32), np.float32), 2))


def test_scan_cost_and_active_index(reference):
    store, md = reference
    windows = SearchEngine(store, SequentialScan(), md, aggregation="mean")
    pooled = SearchEngine(store, SequentialScan(), md, aggregation="pooled")
    assert windows.active_index is windows.index and pooled.active_index is pooled.pooled_index
    assert windows.scan_cost(4) == 4 * store.n_windows
    assert pooled.scan_cost(4) == store.n_recordings


def test_set_search_params_reaches_the_pooled_index(reference):
    from birdid.search.registry import make_index

    store, md = reference
    engine = SearchEngine(store, make_index("faiss_ivf", nlist=4, nprobe=1), md, aggregation="pooled")
    engine.set_search_params(nprobe=3)
    assert engine.pooled_index.params["nprobe"] == 3
    with pytest.raises(ValueError):
        engine.set_search_params(nlist=8)  # needs a rebuild


def test_best_window_pair_finds_the_identical_window(reference):
    store, md = reference
    engine = SearchEngine(store, SequentialScan(), md)
    rows = store.windows_of(110)
    query = np.stack([store.vectors[store.windows_of(111)[0]], store.vectors[rows[2]]])
    w, ref_row, d = engine.best_window_pair(query, 110)
    assert (w, ref_row) == (1, rows[2]) and d < 1e-3
