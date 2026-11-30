"""Run query recordings through a SearchEngine and score the rankings with species labels."""

import time

import numpy as np
import pandas as pd

from birdid.embedding.store import EmbeddingStore
from birdid.engine import SearchEngine
from birdid.evaluation import metrics

SUMMARY_COLUMNS = ["ap", "p_at_1", "p_at_5", "p_at_10", "r_precision", "rr", "top1_species", "top3_species",
                   "distance_computations", "time_s"]


def evaluate_queries(engine: SearchEngine, queries: EmbeddingStore) -> tuple[pd.DataFrame, np.ndarray]:
    """One row of metrics per query recording, plus [queries, 11] interpolated PR curves."""
    md = engine.metadata
    reference_counts = pd.Series(engine.rec_species).value_counts()
    rows, curves = [], []
    for xc_id in queries.rec_ids:
        species = md.at[xc_id, "species"]
        n_relevant = int(reference_counts.get(species, 0))
        t = time.perf_counter()
        result = engine.search_vectors(queries.vectors[queries.windows_of(xc_id)])
        elapsed = time.perf_counter() - t
        rel = md.loc[result.rec_ids, "species"].to_numpy() == species
        predicted = [sp for sp, _ in result.species]
        rows.append({
            "xc_id": int(xc_id), "species": species, "windows": len(queries.windows_of(xc_id)),
            "n_relevant": n_relevant, "retrieved": len(result.rec_ids),
            "ap": metrics.average_precision(rel, n_relevant),
            "p_at_1": metrics.precision_at_k(rel, 1), "p_at_5": metrics.precision_at_k(rel, 5),
            "p_at_10": metrics.precision_at_k(rel, 10), "r_precision": metrics.r_precision(rel, n_relevant),
            "rr": metrics.reciprocal_rank(rel),
            "predicted_species": predicted[0] if predicted else "",
            "top1_species": metrics.topk_species_accuracy(predicted, species, 1),
            "top3_species": metrics.topk_species_accuracy(predicted, species, 3),
            "top_distance": float(result.scores[0]) if len(result.scores) else np.nan,
            "distance_computations": result.stats.distance_computations, "time_s": elapsed,
        })
        curves.append(metrics.pr_curve_11pt(rel, n_relevant))
    return pd.DataFrame(rows), np.array(curves)


def random_baseline_map(queries: EmbeddingStore, engine: SearchEngine) -> float:
    """Expected AP of a random full ranking is ~R / N_reference; averaged over the queries."""
    counts = pd.Series(engine.rec_species).value_counts()
    species = engine.metadata.loc[queries.rec_ids, "species"]
    return float((species.map(counts).fillna(0) / len(engine.rec_species)).mean())
