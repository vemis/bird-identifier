# Project structure plan for bird-identifier

**Status: proposal (2026-11-26). Phases 0 (package skeleton, dependencies, tooling), 1 (data and embeddings), 2 (exact search core), 3 (split, aggregation, retrieval evaluation) and 4 (FAISS indexes, index evaluation) are done.** A possible structure to reference when building the system. Where it differs from `CLAUDE.md`, `CLAUDE.md` is authoritative (the `knn` interface returning distances is now adopted there).

## Guiding principles

1. **The model is touched once.** Only the embedding layer imports TensorFlow and Perch. Its output is a file of vectors. Indexes, aggregation, feedback, evaluation and tests all work on NumPy arrays. So tests and evaluation run in seconds without the GPU, and the retrieval logic, which is what the course grades, is visibly separate from the model.
2. **One installable package, several thin entry points.** All logic lives in `src/birdid/`. Scripts, the Streamlit app and the tests only call into it. An editable install (`pip install -e .`) removes the need for `sys.path` hacks.
3. **Layers stay apart:** audio → window vectors → index (window level) → aggregation (recording level) → engine → GUI or evaluation. Each layer only knows about the one below it.

## Directory tree

```
bird-identifier/
├── pyproject.toml              # package metadata, ruff + pytest config
├── requirements.txt            # pinned env: perch-hoplite, cuDNN pin, faiss-cpu, streamlit, pytest, ruff, matplotlib
├── README.md                   # install → download → embed → split → run app / evaluation
├── CLAUDE.md
│
├── src/birdid/
│   ├── config.py               # paths under datasets/, constants (32 kHz, 5 s, dim 1536), global seed
│   ├── data/
│   │   ├── metadata.py         # metadata.csv → Recording table; species list; attribution/licence text
│   │   ├── audio.py            # decode mp3/wav/uploaded bytes → 32 kHz mono float32; pad clips < 5 s
│   │   └── split.py            # train/val/test split by recording, grouped by recordist, stratified by species
│   ├── embedding/
│   │   ├── gpu.py              # GPU workaround (exists since Phase 0)
│   │   ├── model.py            # load Perch once; embed(audio) → (n_windows, 1536) L2-normalized
│   │   └── store.py            # EmbeddingStore: vectors + window→recording map + window offsets; save/load
│   ├── search/
│   │   ├── distance.py         # l2_normalize, DistanceCounter, counted L2 distance functions
│   │   ├── base.py             # Index ABC + SearchStats dataclass
│   │   ├── sequential.py       # SequentialScan: exact, the ground truth
│   │   ├── faiss_indexes.py    # FAISS wrappers (HNSW, IVF, …), read FAISS's own ndis counters
│   │   ├── registry.py         # name → (class, default params); feeds the GUI selector and evaluation
│   │   ├── aggregation.py      # window hits → ranked recordings; species vote
│   │   └── feedback.py         # Rocchio query shift
│   ├── engine.py               # SearchEngine facade: query → results; apply feedback → re-query
│   └── evaluation/
│       ├── metrics.py          # P@k, AP/mAP, PR curve, top-k species accuracy, recall@k vs exact
│       ├── retrieval.py        # label-based quality over a query set
│       ├── indexes.py          # recall vs SequentialScan, distance computations, time; parameter sweeps
│       └── feedback_sim.py     # simulated user: same species = 👍, others = 👎, n rounds
│
├── scripts/                    # CLI entry points, ~30–80 lines each, no logic of their own
│   ├── download_xeno_canto.py  # moved from experiments/ (a real pipeline step)
│   ├── embed_dataset.py        # all recordings → datasets/embeddings/, resumable
│   ├── make_split.py           # → datasets/splits/split.json (fixed seed)
│   ├── evaluate_retrieval.py   # → results/retrieval_*.csv + plots
│   └── evaluate_indexes.py     # → results/indexes_*.csv + plots
│
├── app/
│   └── streamlit_app.py        # GUI; imports only birdid.engine (+ config)
│
├── tests/                      # pytest, no TensorFlow except tests marked `model`
│   ├── conftest.py             # random unit vectors, tiny fake EmbeddingStore
│   ├── test_distance.py
│   ├── test_indexes.py         # every registered index vs SequentialScan: shapes, recall, stats filled
│   ├── test_aggregation.py
│   ├── test_feedback.py
│   ├── test_metrics.py         # small hand-computed examples
│   └── test_split.py           # no recording or recordist on both sides; all species in every split
│
├── experiments/                # throwaway scripts, as now (smoke test, classify_recordings)
├── results/                    # gitignored, local only: CSVs + PNGs for the presentation
└── datasets/                   # gitignored
    ├── xeno-canto/             # audio/ + metadata.csv (exists)
    ├── embeddings/perch_v2.npz # + perch_v2.json manifest (model id, window, hop, date, n windows)
    ├── splits/split.json
    └── indexes/                # optional cached built FAISS indexes
```

## What each core piece does

**`embedding/store.py`: the central data structure.** Everything after the model reads this.
- `vectors`: float32 array `(N, 1536)`, unit length. Roughly 16k windows for 22 h of audio, about 95 MB.
- `window_rec`: an int array `(N,)` mapping each window to its row in the recording table.
- `window_start_s`: where each window starts, so the GUI can play the matching 5 s segment.
- `recordings`: xeno-canto id, species, recordist and licence for each recording, taken from the metadata.
- `subset(recording_ids)`: returns a smaller store. The evaluation uses it to build an index from the reference split only.

**`search/base.py`: the index interface.**
```python
@dataclass
class SearchStats:
    distance_computations: int
    time_s: float

class Index(ABC):
    name: str
    exact: bool
    def build(self, vectors: np.ndarray) -> None: ...
    def knn(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, SearchStats]:
        """ids, distances (ascending), stats"""
```
This differs from CLAUDE.md in one way: `knn` also returns **distances**, because aggregation needs them. A hand-written index added later only has to subclass `Index` and add one line to `registry.py`.

**`search/aggregation.py`: windows → recordings.** A query is a set of windows (a 30 s upload gives 6), so one index call is made per query window.
- **Set distance:** score each recording by the mean, over the query windows, of the nearest distance to that recording's windows. If a recording never showed up in a window's top k, use the k-th distance as a cap.
- **Pooled vector:** the mean of a recording's windows, normalised. This is the alternative representation; comparing the two is a nice retrieval-concept result.
- **Species vote:** a vote over the top recordings, weighted by distance, giving a ranked list of species.

**`search/feedback.py`: Rocchio.** `rocchio(query_windows, liked, disliked, α, β, γ)`. Each liked or disliked recording is represented by its pooled vector, and every query window is shifted and normalised again. It's a pure function, which makes it easy to test.

**`engine.py`: the single entry point** for both the GUI and the evaluation, so they can't behave differently.
```python
engine = SearchEngine(store, index, aggregation="set", k_windows=50)
res = engine.search_audio(audio)                    # embeds, then search_vectors
res = engine.search_vectors(query_windows)          # → recordings, scores, species vote, summed stats
res = engine.refine(res.query, liked=[...], disliked=[...])
```
The evaluation calls `search_vectors` with stored test vectors, so it never loads the model.

**`data/split.py`:** splits by recording, keeps all of a recordist's recordings on one side, and stratifies by species. A suggested split is 35 reference / 5 validation / 10 test recordings per species, giving 250 validation and 500 test queries. The evaluation index holds only the reference split. The GUI index holds all 2,500 recordings.

**`app/streamlit_app.py`:**
- **Sidebar:** index selector and its parameters (from the registry), k, and aggregation method.
- **Main area:** upload or record audio (`st.audio_input`), then a species guess and a result list. Each result has a player for the matching segment, its species, a licence and attribution link, and 👍/👎 buttons, followed by a "Refine" button.
- **Stats panel:** distance computations and time compared with the sequential scan.
- `@st.cache_resource` holds the model, the store and the built indexes, keyed by index name and parameters. `st.session_state` holds the current query and the feedback.

## Expert notes
- **Distance computations are the measure that matters.** At 16k vectors, every index answers in about a millisecond, so query time won't separate them. To show scaling, `evaluate_indexes.py` can also run on a denser windowing (e.g. a 2.5 s hop), which doubles N.
- **Use `faiss-cpu`, not `faiss-gpu`.** GPU FAISS is a poor fit for the Pascal card, and at this size the CPU version is plenty. Check that a Python 3.13 wheel exists before pinning it.
- **The GPU workaround moves into the package.** `embedding/gpu.py` is imported at the top of `embedding/model.py`. Then nobody has to remember the import order, and nothing outside `embedding/` imports TensorFlow.
- **Results stay local** (`results/` is gitignored, owner's decision 2026-11-30): they are regenerated by the evaluation scripts, and the key numbers are recorded in CLAUDE.md.

## Build order
1. `pyproject.toml`, `config.py`, `data/` and the embedding layer, then `embed_dataset.py`. Gate: the vectors exist on disk.
2. `distance.py`, `base.py`, `sequential.py` and the tests. Gate: the exact search works.
3. `split.py`, `aggregation.py`, `metrics.py` and `evaluate_retrieval.py`. Gate: the first mAP figure.
4. `faiss_indexes.py`, the registry and `evaluate_indexes.py`. Gate: recall vs. distance computation curves.
5. `engine.py` and the Streamlit app.
6. `feedback.py` and `feedback_sim.py`. Gate: mAP after each feedback round.
7. Tune on the validation split, report on the test split, then the README and presentation plots.

Steps 1–4 make a complete evaluable system with no GUI, which is a safe checkpoint if time gets short.
