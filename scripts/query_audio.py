"""Like scripts/query_hardcoded.py, but the query is a new audio file (e.g. your own recording).
Edit the settings below and run:

    .venv/bin/python scripts/query_audio.py

The file is embedded with Perch (TensorFlow takes the whole GPU, so no other TF process may run;
the first call compiles for ~23 s) and searched against the reference split.
"""

# ---- Settings ---------------------------------------------------------------------------------
# Any audio file librosa can decode (mp3, wav, ...); clips shorter than 5 s are zero-padded.
# Absolute, or relative to the repository root (independent of the working directory).
AUDIO_FILE = "datasets/xeno-canto/audio/XC737729.mp3"
# Index, its parameters, aggregation, k, vote size and number of printed results: as in
# scripts/query_hardcoded.py (see the comments there).
INDEX = "faiss_hnsw"
INDEX_PARAMS = {"M": 16, "ef_search": 200}
AGGREGATION = "mean"
K_WINDOWS = 200
VOTE_M = 10
TOP = 10
# Set to True to run Perch without a GPU (slow).
ALLOW_CPU = False
# -----------------------------------------------------------------------------------------------

from birdid import config
from birdid.data.audio import load_audio
from birdid.data.metadata import load_metadata
from birdid.data.split import Split
from birdid.embedding.model import PerchEmbedder  # imports the GPU workaround; TensorFlow loads in PerchEmbedder
from birdid.embedding.store import EmbeddingStore, StorePaths
from birdid.engine import SearchEngine
from birdid.search.registry import make_index


def main():
    # Decode the file to 32 kHz mono float32 and embed its 5 s windows (silent windows are dropped).
    # A relative AUDIO_FILE is taken relative to the repository root, not the working directory.
    audio_file = config.REPO_ROOT / AUDIO_FILE
    if not audio_file.is_file():
        raise SystemExit(f"audio file not found: {audio_file}")
    audio = load_audio(audio_file)
    query = PerchEmbedder(require_gpu=not ALLOW_CPU).embed(audio)
    print(f"Query {audio_file}: {len(audio) / config.SAMPLE_RATE:.1f} s, {len(query.vectors)} windows"
          + (f" ({query.n_silent} silent dropped)" if query.n_silent else ""))
    if len(query.vectors) == 0:
        raise SystemExit("the file has no non-silent 5 s window")

    # The collection to search: the reference split's windows.
    metadata = load_metadata()
    store = EmbeddingStore.load(StorePaths.for_name(config.embeddings_name()))
    reference = store.subset(Split.load().ids("reference"))

    engine = SearchEngine(reference, make_index(INDEX, **INDEX_PARAMS), metadata,
                          aggregation=AGGREGATION, k_windows=K_WINDOWS, vote_m=VOTE_M)
    result = engine.search_vectors(query.vectors)

    print(f"Predicted species: {result.predicted_species}")
    for species, share in result.species[:3]:
        print(f"  {share:5.1%}  {species}")

    print(f"Top {TOP} recordings ({INDEX} {INDEX_PARAMS}, {AGGREGATION}):")
    for rank, (xc_id, score) in enumerate(zip(result.rec_ids[:TOP], result.scores), 1):
        print(f"  {rank:2d}. XC{xc_id:<8d} {score:.4f}  {metadata.at[xc_id, 'species']}")
    print(f"Cost: {result.stats.distance_computations:,} distance computations, {result.stats.time_s * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
