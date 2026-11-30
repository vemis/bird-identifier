"""Retrieval metrics on one ranked list (lecture 002).

`rel` is the 0/1 relevance of the ranked results, best first (a recording is relevant if its
species is the query's; background species are ignored). `n_relevant` (R) is the number of
relevant recordings in the whole reference set, so relevant recordings that were never
retrieved count as misses even when the ranking is truncated.
"""

import numpy as np
import pandas as pd

RECALL_LEVELS = np.linspace(0.0, 1.0, 11)


def _rel(rel) -> np.ndarray:
    return np.asarray(rel, dtype=bool)


def precision_at_k(rel, k: int) -> float:
    """Relevant among the top k / k (a list shorter than k counts the missing ranks as misses)."""
    return float(_rel(rel)[:k].sum() / k)


def recall_at_k(rel, k: int, n_relevant: int) -> float:
    return float(_rel(rel)[:k].sum() / n_relevant) if n_relevant else 0.0


def average_precision(rel, n_relevant: int) -> float:
    """Truncated AP: sum of P@i at each relevant rank i, divided by R (not by the retrieved relevant)."""
    rel = _rel(rel)
    if n_relevant == 0:
        return 0.0
    hits = np.flatnonzero(rel)
    return float(np.sum(np.arange(1, len(hits) + 1) / (hits + 1)) / n_relevant)


def r_precision(rel, n_relevant: int) -> float:
    return precision_at_k(rel, n_relevant) if n_relevant else 0.0


def reciprocal_rank(rel) -> float:
    hits = np.flatnonzero(_rel(rel))
    return float(1.0 / (hits[0] + 1)) if len(hits) else 0.0


def pr_curve_11pt(rel, n_relevant: int) -> np.ndarray:
    """Interpolated precision at recall 0.0, 0.1, ..., 1.0: max precision at any recall >= level.

    Levels beyond the recall reached by the (truncated) ranking get precision 0.
    """
    rel = _rel(rel)
    if n_relevant == 0 or not rel.any():
        return np.zeros(len(RECALL_LEVELS))
    cum = np.cumsum(rel)
    precision = cum / np.arange(1, len(rel) + 1)
    recall = cum / n_relevant
    return np.array([precision[recall >= level - 1e-12].max(initial=0.0) for level in RECALL_LEVELS])


def topk_species_accuracy(predicted: list[str], true_species: str, k: int) -> float:
    """1 if the true species is among the first k predicted species, else 0."""
    return float(true_species in predicted[:k])


def per_species(results: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Mean of metric columns per query species (results needs a 'species' column)."""
    return results.groupby("species")[columns].mean().assign(queries=results.groupby("species").size())


def confusion_matrix(true_species, predicted_species, labels: list[str]) -> pd.DataFrame:
    """Counts of (true species row, predicted species column)."""
    table = pd.crosstab(pd.Series(list(true_species), name="true"), pd.Series(list(predicted_species), name="pred"))
    return table.reindex(index=labels, columns=labels, fill_value=0)
