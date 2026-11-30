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
