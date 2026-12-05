"""Bird identifier: the browser GUI.

    .venv/bin/streamlit run app/streamlit_app.py

The user picks an index and its parameters, the aggregation and k in the sidebar, uploads an
audio file, and gets a species guess with the most similar reference recordings (playable).
Everything runs through birdid.engine.SearchEngine, exactly as in the CLI scripts and the evaluation.

Streamlit reruns this whole script on every interaction, so:
- the reference store, the built indexes and Perch live in @st.cache_resource (shared by all sessions);
- a query is embedded once (its embeddings are kept in st.session_state, keyed by a hash of the
  audio bytes), and only the search reruns on a settings change. Search-time parameters
  (ef_search, nprobe) are applied to the built index; only build parameters cause a rebuild;
- Perch loads lazily on the first audio query, because TensorFlow takes the whole GPU.
"""

import hashlib
import io
import math
import tempfile
import threading
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import streamlit as st

from birdid import config
from birdid.data.audio import load_audio
from birdid.data.metadata import audio_path, load_metadata
from birdid.data.split import Split
from birdid.embedding.store import EmbeddingStore, StorePaths
from birdid.engine import AGGREGATIONS, SearchEngine
from birdid.search.registry import INDEXES, check_params, list_indexes, make_index

AGGREGATION_HELP = {
    "mean": "Mean over query windows of the distance to the recording's nearest window",
    "hausdorff": "Max over query windows (one bad window dominates)",
    "pooled": "One mean vector per recording; a single kNN over recordings (cheapest)",
}
UPLOAD_TYPES = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg",
                "m4a": "audio/mp4", "webm": "audio/webm"}  # extension -> MIME type for the query player


# ---- cached resources (shared by all sessions) ------------------------------------------------

@st.cache_resource(show_spinner="Loading the reference collection…")
def load_reference() -> tuple:
    metadata = load_metadata()
    store = EmbeddingStore.load(StorePaths.for_name(config.embeddings_name()))
    reference = store.subset(Split.load().ids("reference"))
    english = metadata.groupby("species")["en"].first().to_dict()
    return metadata, reference, english


@st.cache_resource(show_spinner=False)
def get_engine(index_name: str, build_params: tuple, family: str) -> SearchEngine:
    """A built engine per (index, build parameters, window or pooled vectors).

    mean and hausdorff share the window index ("window" family); the aggregation and the
    search-time parameters are set per query (see run_search), so they never cause a rebuild.
    """
    metadata, reference, _ = load_reference()
    index = make_index(index_name, **dict(build_params))
    return SearchEngine(reference, index, metadata, aggregation="pooled" if family == "pooled" else "mean")


@st.cache_resource(show_spinner=False)
def load_embedder():
    from birdid.embedding.model import PerchEmbedder  # imports the GPU workaround; TensorFlow loads here

    embedder = PerchEmbedder(require_gpu=False)
    # Compile XLA for the fixed batch size now (~25 s once), not during the first query.
    embedder.embed(np.random.default_rng(0).uniform(-0.1, 0.1, int(config.WINDOW_S * config.SAMPLE_RATE))
                   .astype(np.float32))
    return embedder


@st.cache_resource
def locks() -> dict:
    """Cached objects are shared by all sessions: one search and one embedding at a time."""
    return {"search": threading.Lock(), "embed": threading.Lock()}


@st.cache_data(show_spinner=False, max_entries=500)
def load_segment(xc_id: int, start_s: float, duration_s: float = config.WINDOW_S) -> bytes:
    """Decode only the matched window of a reference recording (small payload for the browser),
    at 32 kHz mono as Perch gets it, and return it as WAV bytes at its original level.

    st.audio would rescale a NumPy array so its peak hits full scale (up to ~+30 dB on quiet
    windows); bytes pass through unchanged. 32-bit float, because ~5% of recordings exceed
    |1.0| after decoding and 16-bit PCM would clip them. Playback only: retrieval uses the
    stored embeddings.
    """
    metadata, _, _ = load_reference()
    audio, _ = librosa.load(audio_path(metadata, xc_id), sr=config.SAMPLE_RATE, mono=True,
                            offset=float(start_s), duration=duration_s)
    buf = io.BytesIO()
    sf.write(buf, audio, config.SAMPLE_RATE, format="WAV", subtype="FLOAT")
    return buf.getvalue()


# ---- helpers ----------------------------------------------------------------------------------

def mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def is_search_param(index_name: str, param: str) -> bool:
    return param in INDEXES[index_name].cls.search_params


def embed_query(data: bytes, name: str) -> dict:
    """Decode and embed an uploaded clip; the result is kept per audio hash."""
    digest = hashlib.sha1(data).hexdigest()
    cached = st.session_state.get("query")
    if cached and cached["hash"] == digest:
        return cached
    query = {"hash": digest, "name": name, "error": None, "embeddings": None, "duration_s": 0.0}
    try:
        # Through a temporary file, so formats that need ffmpeg (m4a, webm) decode as well.
        with tempfile.NamedTemporaryFile(suffix=Path(name).suffix or ".wav") as f:
            f.write(data)
            f.flush()
            audio = load_audio(f.name)
    except Exception as e:  # noqa: BLE001  any decoder error is shown to the user
        query["error"] = f"Could not decode {name}: {e}"
    else:
        query["duration_s"] = len(audio) / config.SAMPLE_RATE
        if "embedder" not in st.session_state.get("loaded", ()):
            with st.status("Loading Perch 2.0 and compiling it (about 30 s, only once)…", expanded=False) as s:
                load_embedder()
                s.update(label="Perch 2.0 loaded", state="complete")
            st.session_state.loaded = {"embedder"}
        with st.spinner("Embedding the query…"), locks()["embed"]:
            query["embeddings"] = load_embedder().embed(audio)
    st.session_state.query = query
    return query


def run_search(settings: dict, embeddings):
    """Search with the current settings; returns (engine, result) or raises ValueError."""
    engine = get_engine(settings["index"], settings["build_params"],
                        "pooled" if settings["aggregation"] == "pooled" else "window")
    with locks()["search"]:
        engine.aggregation = settings["aggregation"]
        engine.k_windows, engine.vote_m = settings["k_windows"], settings["vote_m"]
        if settings["search_params"]:
            engine.set_search_params(**settings["search_params"])
        return engine, engine.search_embedded(embeddings)


# ---- sidebar ----------------------------------------------------------------------------------

def sidebar(reference: EmbeddingStore) -> dict | None:
    sb = st.sidebar
    sb.header("Search settings")
    aggregation = sb.segmented_control("Aggregation", AGGREGATIONS, default="mean", required=True,
                                       help="How window distances become a distance between recordings")
    sb.caption(AGGREGATION_HELP[aggregation])
    n_indexed = reference.n_recordings if aggregation == "pooled" else reference.n_windows

    index_name = sb.selectbox("Index", list_indexes(), index=list_indexes().index("faiss_hnsw"))
    spec = INDEXES[index_name]
    sb.caption(spec.description)

    params = {}
    for key, p in spec.params.items():
        kind = "search-time" if is_search_param(index_name, key) else "needs a rebuild"
        widget_key = f"{index_name}.{key}"
        if p.default is None:  # "automatic" parameters (IVF nlist = round(sqrt(N)))
            auto = round(math.sqrt(n_indexed))
            if sb.toggle(f"{key}: automatic (√N = {auto})", value=True, key=widget_key + ".auto", help=p.help):
                params[key] = None
                continue
            default = auto
        else:
            default = p.default
        high = p.high
        if index_name == "faiss_ivf" and key == "nprobe":  # more probes than cells are clamped anyway
            nlist = params.get("nlist") or round(math.sqrt(n_indexed))
            high, default = nlist, min(default, nlist)
        params[key] = sb.slider(f"{key} ({kind})", p.low, high, min(default, high), key=widget_key,
                                help=p.help)

    try:
        check_params(index_name, params)
    except ValueError as e:
        sb.error(str(e))
        return None

    with sb.expander("Retrieval", expanded=True):
        # k is not used by pooled aggregation, so the slider is hidden then. Streamlit drops the state of
        # a widget that is not drawn, so its value is kept separately and restored when it reappears.
        if aggregation == "pooled":
            k_windows = st.session_state.get("k_windows_kept", 200)
        else:
            if "k_windows" not in st.session_state:
                st.session_state.k_windows = st.session_state.get("k_windows_kept", 200)
            k_windows = st.slider("k (nearest windows per query window)", 10, 500, step=10, key="k_windows",
                                  help="Limits recall: a recording can only rank if one of its windows is in"
                                       " some query window's k nearest.")
            st.session_state.k_windows_kept = k_windows
        vote_m = st.slider("Recordings in the species vote", 1, 30, 10,
                           help="The top m recordings vote for their species with weight 1/rank")
        top = st.slider("Recordings shown", 3, 30, 10)

    loaded = "embedder" in st.session_state.get("loaded", ())
    sb.caption(f"Model: Perch 2.0 ({load_embedder().device if loaded else 'loads with the first query'}) · "
               f"reference: {reference.n_recordings:,} recordings, {reference.n_windows:,} windows of 5 s")
    if loaded and load_embedder().device == "CPU":
        sb.warning("TensorFlow sees no GPU: embedding runs on the CPU (slow).")

    return {
        "index": index_name,
        "aggregation": aggregation,
        "build_params": tuple(sorted((k, v) for k, v in params.items() if not is_search_param(index_name, k))),
        "search_params": {k: v for k, v in params.items() if is_search_param(index_name, k)},
        "k_windows": k_windows,
        "vote_m": vote_m,
        "top": top,
    }


# ---- main area --------------------------------------------------------------------------------

def query_input() -> tuple[bytes, str] | None:
    """The uploaded audio file as (bytes, file name), or None."""
    # Streamlit puts a "+" (Add files) button next to the uploaded file, even for a single-file
    # uploader, where it only replaces the file; it suggests several files can be loaded. Hide it,
    # so a new query means removing the current file (x) first. The st-key-<key> class scopes the rule.
    st.html('<style>.st-key-audio_upload button[aria-label="Add files"] {display: none;}</style>')
    uploaded = st.file_uploader("Upload a bird recording", type=list(UPLOAD_TYPES), key="audio_upload")
    if uploaded is None:
        return None
    return uploaded.getvalue(), uploaded.name


def show_guess(result, english: dict) -> None:
    with st.container(border=True):
        left, right = st.columns([1.1, 1], gap="large")
        with left:
            st.caption("MOST LIKELY SPECIES")
            if not result.species:
                st.write("No recordings found.")
                return
            species, share = result.species[0]
            st.markdown(f"## {english.get(species, species)}")
            st.markdown(f"*{species}*")
            certain = share >= 0.5
            st.badge(f"{share:.0%} of the vote" + ("" if certain else " · uncertain"),
                     color="green" if certain else "orange",
                     icon=":material/check_circle:" if certain else ":material/help:")
        with right:
            st.caption("SPECIES VOTE OF THE TOP RECORDINGS")
            for sp, sh in result.species[:5]:
                st.progress(float(sh), text=f"{english.get(sp, sp)} · *{sp}* — {sh:.0%}")


def show_cost(engine: SearchEngine, result, settings: dict) -> None:
    n_query = len(result.query_start_s)
    stats = result.stats
    scan = engine.scan_cost(n_query)
    index = engine.active_index
    c1, c2, c3 = st.columns(3)
    c1.metric("Distance computations", f"{stats.distance_computations:,}",
              delta=f"{stats.distance_computations / scan:.1%} of a sequential scan ({scan:,})",
              delta_color="off", delta_arrow="off", border=True,
              help="The index's cost measure: query–vector distances evaluated for this query")
    c2.metric("Index search time", f"{stats.time_s * 1e3:.1f} ms", border=True,
              delta=", ".join(f"{k.replace('_', ' ')}: {v:,}" for k, v in stats.extra.items()) or None,
              delta_color="off", delta_arrow="off")
    c3.metric("Query windows (5 s)", n_query, border=True,
              delta=f"{result.n_silent} silent dropped" if result.n_silent else None,
              delta_color="off", delta_arrow="off")
    what = "pooled recording vectors" if settings["aggregation"] == "pooled" else "reference windows"
    st.caption(f"{index!r} over {index.n:,} {what}, built in {index.build_time_s:.2f} s.")


def show_results(engine: SearchEngine, result, embeddings, settings: dict, metadata, english: dict) -> None:
    guess = result.predicted_species
    reference = engine.store
    for rank, (xc_id, score) in enumerate(zip(result.rec_ids[:settings["top"]], result.scores), 1):
        xc_id = int(xc_id)
        row = metadata.loc[xc_id]
        with st.container(border=True):
            info, player = st.columns([1.2, 1], gap="medium")
            with info:
                st.markdown(f"**{rank}. {english.get(row['species'], row['species'])}** · *{row['species']}*")
                with st.container(horizontal=True, gap="small"):
                    st.badge(f"distance {score:.3f}", color="gray")
                    if row["species"] == guess:
                        st.badge("guessed species", color="green", icon=":material/check:")
                    if row["type"]:
                        st.badge(row["type"][:40], color="blue")
                st.caption(f"{row['recordist']} · {row['cnt']} · {row['date']} · quality {row['q']}  \n"
                           f"[XC{xc_id}]({row['url']}) · {row['licence']}")
            with player:
                w, ref_row, d = engine.best_window_pair(embeddings.vectors, xc_id)
                start = float(reference.window_start_s[ref_row])
                q_start = float(result.query_start_s[w])
                st.audio(load_segment(xc_id, start), format="audio/wav")
                st.caption(f"Closest 5 s: yours {mmss(q_start)}–{mmss(q_start + 5)} ≈ "
                           f"theirs {mmss(start)}–{mmss(start + 5)} (d = {d:.3f})")
                if st.toggle("Full recording", key=f"full.{xc_id}"):
                    st.audio(str(audio_path(metadata, xc_id)))


def main() -> None:
    st.set_page_config(page_title="Bird identifier", page_icon="🐦", layout="wide")
    try:
        metadata, reference, english = load_reference()
    except FileNotFoundError as e:
        st.error(f"The reference data are missing ({e}). Run scripts/embed_dataset.py and scripts/make_split.py.")
        st.stop()

    settings = sidebar(reference)

    st.title("🐦 Bird identifier")
    st.caption("Upload a bird recording and find the most similar recordings among "
               f"{reference.n_recordings:,} xeno-canto recordings of {len(english)} Central European species "
               "(content-based similarity search on Perch 2.0 embeddings).")
    with st.expander("How it works"):
        st.markdown(
            "1. The audio is cut into 5 s windows; silent windows are dropped.\n"
            "2. Each window becomes a 1,536-dim Perch 2.0 embedding, L2-normalized; the distance is Euclidean.\n"
            "3. The chosen index finds each window's k nearest reference windows (or, for *pooled*, the "
            "nearest recordings to the mean vector).\n"
            "4. The aggregation turns window distances into a ranking of recordings; the top m recordings "
            "vote for the species (weight 1/rank).\n\n"
            "Cost is counted in distance computations and compared with a sequential scan. Note: Perch was "
            "trained largely on xeno-canto, so it has probably heard many of these reference recordings.")

    # Build (or fetch) the index before any query, so its build time is visible and the first query is fast.
    if settings is None:
        st.stop()
    with st.spinner(f"Building {settings['index']}…"):
        get_engine(settings["index"], settings["build_params"],
                   "pooled" if settings["aggregation"] == "pooled" else "window")

    picked = query_input()
    if picked is None:
        st.info("Upload a recording (mp3, wav, flac, ogg, m4a, webm) to start.",
                icon=":material/graphic_eq:")
        return
    data, name = picked
    query = embed_query(data, name)
    st.audio(data, format=UPLOAD_TYPES.get(Path(name).suffix.lower().lstrip("."), "audio/wav"))
    if query["error"]:
        st.error(query["error"])
        return
    try:
        engine, result = run_search(settings, query["embeddings"])
    except ValueError as e:  # every window silent
        st.warning(f"Nothing to search with: {e}. Try a louder or longer recording.")
        return
    st.caption(f"{name} · {query['duration_s']:.1f} s")

    show_guess(result, english)
    show_cost(engine, result, settings)
    st.subheader(f"Most similar recordings ({settings['aggregation']}"
                 + (f", k = {settings['k_windows']}" if settings["aggregation"] != "pooled" else "") + ")")
    show_results(engine, result, query["embeddings"], settings, metadata, english)


main()
