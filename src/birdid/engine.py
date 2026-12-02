"""SearchEngine: the single entry point for the GUI and the evaluation, so they cannot differ.

query windows --index kNN--> window hits --aggregation--> ranked recordings --vote--> species
"""

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from birdid.embedding.store import EmbeddingStore
from birdid.search import aggregation as agg
from birdid.search.base import Index, SearchStats
from birdid.search.distance import DistanceCounter, l2_normalize, l2_pairwise

if TYPE_CHECKING:  # the engine stays TensorFlow-free; the embedder is passed in
    from birdid.embedding.model import PerchEmbedder, WindowEmbeddings

AGGREGATIONS = (*agg.WINDOW_AGGREGATIONS, "pooled")


@dataclasses.dataclass
class SearchResult:
    rec_ids: np.ndarray  # [M] xeno-canto ids, best first
    scores: np.ndarray  # [M] aggregated distances, ascending
    species: list[tuple[str, float]]  # species vote, best first
    stats: SearchStats  # summed over every index call of this query
    aggregation: str
    window_ids: np.ndarray | None = None  # [W, k] reference window rows hit by each query window
    window_dists: np.ndarray | None = None  # [W, k]
    query_start_s: np.ndarray | None = None  # [W] start of each query window (search_audio only)
    n_silent: int = 0  # silent query windows dropped before the search (search_audio only)

    @property
    def predicted_species(self) -> str | None:
        return self.species[0][0] if self.species else None


class SearchEngine:
    """Search a reference store (the reference split's subset) with any Index.

    The engine builds `index` on the reference windows; for "pooled" aggregation it instead
    builds and owns an index of the same type and parameters on the pooled recording vectors.
    Query recordings are not in the reference store (split), so nothing is excluded here.
    """

    def __init__(self, store: EmbeddingStore, index: Index, metadata: pd.DataFrame, aggregation: str = "mean",
                 k_windows: int = 200, vote_m: int = 10, max_results: int = 100):
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"unknown aggregation {aggregation!r}, expected one of {AGGREGATIONS}")
        self.store, self.index, self.metadata = store, index, metadata
        self.aggregation, self.k_windows, self.vote_m, self.max_results = aggregation, k_windows, vote_m, max_results
        self.rec_species = metadata.loc[store.rec_ids, "species"].to_numpy()
        if aggregation == "pooled":
            self.pooled_index = type(index)(**index.params)
            self.pooled_index.build(agg.pool_windows(store.vectors, store.window_rec, store.n_recordings))
        else:
            index.build(store.vectors)

    def search_vectors(self, query_windows: np.ndarray) -> SearchResult:
        """Rank reference recordings for a query given as [W, D] window vectors."""
        query_windows = l2_normalize(np.atleast_2d(query_windows))
        if self.aggregation == "pooled":
            rec_rows, scores, stats = self.pooled_index.knn(agg.pool_query(query_windows), self.max_results)
            window_ids = window_dists = None
        else:
            window_ids, window_dists, stats = self.index.knn_batch(query_windows, self.k_windows)
            rec_rows, scores = agg.aggregate_windows(window_ids, window_dists, self.store.window_rec,
                                                     self.aggregation)
            rec_rows, scores = rec_rows[:self.max_results], scores[:self.max_results]
        species = agg.species_vote(self.rec_species[rec_rows].tolist(), self.vote_m)
        return SearchResult(rec_ids=self.store.rec_ids[rec_rows], scores=scores, species=species, stats=stats,
                            aggregation=self.aggregation, window_ids=window_ids, window_dists=window_dists)

    def search_audio(self, audio: np.ndarray, embedder: "PerchEmbedder") -> SearchResult:
        """Embed a clip (32 kHz mono float32, e.g. from ``load_audio``) and search with its windows.

        Raises ValueError if every 5 s window is silent (nothing to search with).
        """
        return self.search_embedded(embedder.embed(audio))

    def search_embedded(self, query: "WindowEmbeddings") -> SearchResult:
        """Search with an already embedded clip (the GUI embeds once and re-searches on every
        settings change). Raises ValueError if it has no non-silent window."""
        if len(query.vectors) == 0:
            raise ValueError(f"all {query.n_windows} windows of the query are silent")
        result = self.search_vectors(query.vectors)
        result.query_start_s, result.n_silent = query.start_s, query.n_silent
        return result

    @property
    def active_index(self) -> Index:
        """The index the queries go to: on pooled recording vectors for "pooled", else on windows."""
        return self.pooled_index if self.aggregation == "pooled" else self.index

    def set_search_params(self, **params) -> None:
        """Change search-time parameters (e.g. ef_search, nprobe) of the active index, no rebuild."""
        self.active_index.set_search_params(**params)

    def scan_cost(self, n_query_windows: int) -> int:
        """Distance computations a sequential scan needs for a query of this many windows."""
        return self.active_index.n * (1 if self.aggregation == "pooled" else n_query_windows)

    def best_window_pair(self, query_windows: np.ndarray, xc_id: int) -> tuple[int, int, float]:
        """(query window, reference window row, distance) of the closest window pair with one recording.

        For display only (which segment to play): the distances are computed directly, with a
        throwaway counter, and are not part of any search cost.
        """
        rows = self.store.windows_of(xc_id)
        d = l2_pairwise(l2_normalize(np.atleast_2d(query_windows)), self.store.vectors[rows], DistanceCounter())
        w, r = np.unravel_index(int(np.argmin(d)), d.shape)
        return int(w), int(rows[r]), float(d[w, r])
