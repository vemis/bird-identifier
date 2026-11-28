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

# xeno-canto API v3 download (scripts/download_xeno_canto.py). These document how
# datasets/xeno-canto was made; the owner's rule is not to download any more data.
ENV_FILE = REPO_ROOT / ".env"  # gitignored; holds XC_API_KEY=...
XC_API_KEY_VAR = "XC_API_KEY"
XC_API_URL = "https://xeno-canto.org/api/3/recordings"
XC_PER_PAGE = 500  # the API accepts 50-500
XC_REQUEST_PAUSE_S = 1.0  # be polite: one request at a time with a short pause
XC_SEARCH_TIMEOUT_S = 120  # search responses can take 25-35 s
XC_AUDIO_TIMEOUT_S = 180
XC_RETRY_ATTEMPTS = 5
XC_RETRY_BACKOFF_S = 30  # wait backoff * attempt before retrying
XC_METADATA_FIELDS = ["id", "gen", "sp", "ssp", "en", "type", "sex", "stage", "q", "length",
                      "date", "uploaded", "rec", "cnt", "loc", "lat", "lon", "also", "lic",
                      "url", "file_name"]
# Download defaults; the current dataset was made with these.
XC_MAX_PER_SPECIES = 50
XC_PER_RECORDIST = 3
XC_FILTERS = "area:europe len:5-60"
XC_QUALITIES = "A,B"
XC_DOWNLOAD_SEED = 0  # not SEED: changing it would select a different dataset


def embeddings_name(hop_s: float = HOP_S) -> str:
    """Base file name of an embedding set, e.g. 'perch_v2' or 'perch_v2_hop2.5'."""
    return MODEL_NAME if hop_s == HOP_S else f"{MODEL_NAME}_hop{hop_s:g}"
