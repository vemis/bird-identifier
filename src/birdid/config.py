"""Paths and constants shared by the whole project. Must stay light: no TensorFlow import."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
XC_DIR = DATASETS_DIR / "xeno-canto"
XC_METADATA = XC_DIR / "metadata.csv"
XC_AUDIO_DIR = XC_DIR / "audio"
EMBEDDINGS_DIR = DATASETS_DIR / "embeddings"
SPLITS_DIR = DATASETS_DIR / "splits"
RESULTS_DIR = REPO_ROOT / "results"

# Perch 2.0 input/output, as verified with perch-hoplite 1.0.2.
MODEL_NAME = "perch_v2"
SAMPLE_RATE = 32_000
WINDOW_S = 5.0
HOP_S = 5.0
EMBEDDING_DIM = 1536
NUM_CLASSES = 14_795

# Every distinct batch size costs a 12-60 s XLA compilation on the GTX 1050, so the model
# is always called with this many windows (padded); 16 runs in ~0.28 s, ~17 ms per window.
EMBED_BATCH = 16

# Windows whose peak amplitude after mean removal is at or below this are treated as silent
# and dropped: hoplite's peak normalization leaves an all-zero window uninitialized, and a
# near-zero one would just amplify decoder noise. 1e-4 is -80 dBFS.
SILENCE_PEAK = 1e-4

SEED = 20261126


def embeddings_name(hop_s: float = HOP_S) -> str:
    """Base file name of an embedding set, e.g. 'perch_v2' or 'perch_v2_hop2.5'."""
    return MODEL_NAME if hop_s == HOP_S else f"{MODEL_NAME}_hop{hop_s:g}"
