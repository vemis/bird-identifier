"""Window hits -> ranked recordings, and the species vote. Separate from the index.

A query is a set of windows; the index returns, for each query window, its k nearest
reference windows. These functions turn that into a recording ranking:

- "mean" (default): an approximation of the asymmetric mean-of-nearest-window set distance
  (Chamfer-like): score(r) = mean over query windows i of d_i(r), where d_i(r) is the smallest
  distance among r's windows in window i's k-list. If r is not in that list, d_i(r) is the
  window's k-th distance (a lower bound on the true nearest distance, the "cap"). With exact
  search it is exact for every recording that appears in all lists.
- "hausdorff": the maximum instead of the mean (directed Hausdorff); one noisy query window
  dominates it, which shows why the mean is more robust.
- pooled vectors: each recording (and the query) becomes one normalized mean vector, searched
  in a second index (see pool_windows; the engine owns that index).

None of these set distances is a metric (asymmetric, no triangle inequality); metric
properties are only needed inside the index, which works on window distances.
"""

import numpy as np

from birdid.search.distance import l2_normalize

WINDOW_AGGREGATIONS = ("mean", "hausdorff")


def aggregate_windows(ids: np.ndarray, dists: np.ndarray, window_rec: np.ndarray,
                      method: str = "mean") -> tuple[np.ndarray, np.ndarray]:
    """Rank recordings from per-window kNN results.

    ids, dists: [W, k] row ids (into the reference windows) and ascending distances.
    window_rec: [N] reference window row -> recording row.
    Returns (recording rows, scores), ascending by score, ties broken by recording row.
    """
    if method not in WINDOW_AGGREGATIONS:
        raise ValueError(f"unknown aggregation {method!r}, expected one of {WINDOW_AGGREGATIONS}")
    ids, dists = np.atleast_2d(ids), np.atleast_2d(dists)
    valid = ids >= 0  # approximate indexes may pad short rows with id -1 / distance inf
    if not valid.any(axis=1).all():
        raise ValueError("a query window has no results")
    hit_rec = window_rec[np.where(valid, ids, 0)]  # [W, k]
    candidates = np.unique(hit_rec[valid])
    cap = np.where(valid, dists, -np.inf).max(axis=1)  # last real (k-th) distance of each query window
    per_window = np.repeat(cap[:, None], len(candidates), axis=1).astype(np.float32)  # [W, C]
    rows = np.repeat(np.arange(len(ids)), ids.shape[1]).reshape(ids.shape)
    np.minimum.at(per_window, (rows[valid], np.searchsorted(candidates, hit_rec[valid])), dists[valid])
    scores = per_window.mean(axis=0) if method == "mean" else per_window.max(axis=0)  # over query windows
    order = np.lexsort((candidates, scores))
    return candidates[order].astype(np.int64), scores[order].astype(np.float32)


def pool_windows(vectors: np.ndarray, window_rec: np.ndarray, n_recordings: int) -> np.ndarray:
    """[R, D] normalized mean vector of each recording's windows."""
    sums = np.zeros((n_recordings, vectors.shape[1]), np.float64)
    np.add.at(sums, window_rec, vectors)
    return l2_normalize(sums)


def pool_query(query_windows: np.ndarray) -> np.ndarray:
    return l2_normalize(np.asarray(query_windows, np.float64).mean(axis=0))


def species_vote(species: list[str], m: int = 10) -> list[tuple[str, float]]:
    """Weighted vote of the top-m ranked recordings' species, weight 1/rank.

    `species` are the species of the ranked recordings, best first. Returns (species, share)
    pairs, shares summing to 1, sorted by share; ties go to the species ranked earlier.
    """
    totals, first_rank = {}, {}
    for rank, sp in enumerate(species[:m], start=1):
        totals[sp] = totals.get(sp, 0.0) + 1.0 / rank
        first_rank.setdefault(sp, rank)
    norm = sum(totals.values())
    ranked = sorted(totals, key=lambda sp: (-totals[sp], first_rank[sp]))
    return [(sp, totals[sp] / norm) for sp in ranked]
