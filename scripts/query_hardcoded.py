"""Simplified scripts/query.py: one query recording, all settings hardcoded below. Edit and run:

    .venv/bin/python scripts/query_hardcoded.py
"""

# ---- Settings ---------------------------------------------------------------------------------
# xeno-canto id of the query recording; it must be a val or test recording, because the reference
# recordings are the ones being searched (a reference recording would just find itself).
QUERY_ID = 737729
# Which index searches the reference windows: "sequential" (exact scan), "faiss_flat" (exact, FAISS),
# "faiss_hnsw" (approximate graph search) or "faiss_ivf" (approximate search in k-means cells).
INDEX = "faiss_hnsw"
# Parameters of that index, e.g. {} for sequential/faiss_flat, {"M": 16, "ef_search": 200} for
# faiss_hnsw (M = neighbours per graph node, ef_search = candidate list size while searching),
# {"nprobe": 32} for faiss_ivf (number of k-means cells scanned per query window). Parameters left
# out keep their defaults. The full list with defaults and valid ranges is in INDEXES in
# src/birdid/search/registry.py (or run: .venv/bin/python scripts/query.py --help); an unknown
# parameter or an invalid value stops the script with a message listing the valid ones.
INDEX_PARAMS = {"M": 16, "ef_search": 200}
# How window hits become a recording ranking: "mean" (mean over query windows of the nearest-window
# distance), "hausdorff" (the maximum instead of the mean) or "pooled" (one mean vector per recording).
AGGREGATION = "mean"
# How many nearest reference windows are retrieved for each query window (ignored by "pooled").
K_WINDOWS = 200
# How many of the top-ranked recordings vote for the species (weight 1/rank).
VOTE_M = 10
# How many ranked recordings to print.
TOP = 10
# -----------------------------------------------------------------------------------------------

# Project paths and constants (where the embeddings live, the embedding set's name).
from birdid import config

# Reads datasets/xeno-canto/metadata.csv: species, recordist, licence, ... per xeno-canto id.
from birdid.data.metadata import load_metadata

# The reference / val / test split of the recordings (datasets/splits/split.json).
from birdid.data.split import Split

# The window embeddings of all recordings (datasets/embeddings/perch_v2.*) and their file paths.
from birdid.embedding.store import EmbeddingStore, StorePaths

# Query windows -> index kNN -> aggregation into ranked recordings -> species vote.
from birdid.engine import SearchEngine

# Creates an index by its registry name with default parameters plus overrides.
from birdid.search.registry import make_index


# Everything the script does, run when the file is executed.
def main():
    # Load the recording table (indexed by xeno-canto id).
    metadata = load_metadata()
    # Load the fixed reference / val / test split.
    split = Split.load()
    # Load the stored window vectors of all 2,499 recordings ("perch_v2" embedding set).
    store = EmbeddingStore.load(StorePaths.for_name(config.embeddings_name()))

    # Look up which side of the split the query recording is on ("reference", "val" or "test").
    side = split.side_of(QUERY_ID)
    # A reference recording would be searched for among its own windows, so refuse it.
    if side == "reference":
        # Stop with an explanation instead of printing a meaningless result.
        raise SystemExit(f"XC{QUERY_ID} is in the reference set it would be searched in; pick a val/test recording")
    # Keep only the reference recordings' windows: this is the collection that gets searched.
    reference = store.subset(split.ids("reference"))
    # The query: the stored 5 s window vectors of the query recording ([windows, 1536]).
    query_windows = store.vectors[store.windows_of(QUERY_ID)]
    # The query's true species, used only to mark correct results (the search never sees it).
    query_species = metadata.at[QUERY_ID, "species"]
    # Show what is being searched for.
    print(f"Query XC{QUERY_ID} ({side}): {query_species}, {len(query_windows)} windows")

    # Build the chosen index over the reference windows and set up aggregation and voting.
    engine = SearchEngine(reference, make_index(INDEX, **INDEX_PARAMS), metadata,
                          # Aggregation method, windows retrieved per query window, recordings that vote.
                          aggregation=AGGREGATION, k_windows=K_WINDOWS, vote_m=VOTE_M)
    # Run the search: kNN per query window, aggregate into ranked recordings, vote on the species.
    result = engine.search_vectors(query_windows)

    # Print the winning species of the vote and whether it matches the query's true species.
    print(f"Predicted species: {result.predicted_species}"
          # Compare the prediction with the true label.
          f" ({'correct' if result.predicted_species == query_species else 'wrong'})")
    # Go through the three species with the largest vote shares.
    for species, share in result.species[:3]:
        # Print each species with its share of the vote.
        print(f"  {share:5.1%}  {species}")

    # Header for the ranked list, with the index and aggregation used.
    print(f"Top {TOP} recordings ({INDEX} {INDEX_PARAMS}, {AGGREGATION}):")
    # Go through the best TOP recordings: rank (from 1), xeno-canto id and aggregated distance.
    for rank, (xc_id, score) in enumerate(zip(result.rec_ids[:TOP], result.scores), 1):
        # Look up the species of this result recording.
        species = metadata.at[xc_id, "species"]
        # Print rank, id, score (lower = closer), "+" if it has the query's species, and the species.
        print(f"  {rank:2d}. XC{xc_id:<8d} {score:.4f}  {'+' if species == query_species else ' '} {species}")

    # Print what the search cost: distance computations (all query windows together) and index time.
    print(f"Cost: {result.stats.distance_computations:,} distance computations, {result.stats.time_s * 1e3:.2f} ms")


# Run main() only when the file is executed as a script, not when it is imported.
if __name__ == "__main__":
    # Start the script.
    main()
