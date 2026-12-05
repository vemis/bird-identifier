# Project structure plan for bird-identifier

**Status: proposal (2026-11-26). Phases 0 (package skeleton, dependencies, tooling), 1 (data and embeddings), 2 (exact search core), 3 (split, aggregation, retrieval evaluation) and 4 (FAISS indexes, index evaluation) are done. Phase 5 (relevance feedback) is dropped: the application has no user feedback (owner's decision, 2026-12-01).** A possible structure to reference when building the system. Where it differs from `AGENTS.md`, `AGENTS.md` is authoritative (the `knn` interface returning distances is now adopted there).

## Guiding principles

1. **The model is touched once.** Only the embedding layer imports TensorFlow and Perch. Its output is a file of vectors. Indexes, aggregation, evaluation and tests all work on NumPy arrays. So tests and evaluation run in seconds without the GPU, and the retrieval logic, which is what the course grades, is visibly separate from the model.
2. **One installable package, several thin entry points.** All logic lives in `src/birdid/`. Scripts, the Streamlit app and the tests only call into it. An editable install (`pip install -e .`) removes the need for `sys.path` hacks.
3. **Layers stay apart:** audio → window vectors → index (window level) → aggregation (recording level) → engine → GUI or evaluation. Each layer only knows about the one below it.

## Directory tree

```
bird-identifier/
├── pyproject.toml              # package metadata, ruff + pytest config
├── requirements.txt            # pinned env: perch-hoplite, cuDNN pin, faiss-cpu, streamlit, pytest, ruff, matplotlib
├── README.md                   # install → download → embed → split → run app / evaluation
├── AGENTS.md                   # guidance for coding agents (the single source)
├── CLAUDE.md                   # imports AGENTS.md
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
│   │   └── aggregation.py      # window hits → ranked recordings; species vote
│   ├── engine.py               # SearchEngine facade: query audio or vectors → results
│   └── evaluation/
│       ├── metrics.py          # P@k, AP/mAP, PR curve, top-k species accuracy, recall@k vs exact
│       ├── retrieval.py        # label-based quality over a query set
│       └── indexes.py          # recall vs SequentialScan, distance computations, time; parameter sweeps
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
This differs from AGENTS.md in one way: `knn` also returns **distances**, because aggregation needs them. A hand-written index added later only has to subclass `Index` and add one line to `registry.py`.

**`search/aggregation.py`: windows → recordings.** A query is a set of windows (a 30 s upload gives 6), so one index call is made per query window.
- **Set distance:** score each recording by the mean, over the query windows, of the nearest distance to that recording's windows. If a recording never showed up in a window's top k, use the k-th distance as a cap.
- **Pooled vector:** the mean of a recording's windows, normalised. This is the alternative representation; comparing the two is a nice retrieval-concept result.
- **Species vote:** a vote over the top recordings, weighted by distance, giving a ranked list of species.

**`engine.py`: the single entry point** for both the GUI and the evaluation, so they can't behave differently.
```python
engine = SearchEngine(store, index, aggregation="set", k_windows=50)
res = engine.search_audio(audio)                    # embeds, then search_vectors
res = engine.search_vectors(query_windows)          # → recordings, scores, species vote, summed stats
```
The evaluation calls `search_vectors` with stored test vectors, so it never loads the model.

**`data/split.py`:** splits by recording, keeps all of a recordist's recordings on one side, and stratifies by species. A suggested split is 35 reference / 5 validation / 10 test recordings per species, giving 250 validation and 500 test queries. The evaluation index holds only the reference split. The GUI index holds all 2,500 recordings.

**`app/streamlit_app.py`:**
- **Sidebar:** index selector and its parameters (from the registry), k, and aggregation method.
- **Main area:** upload an audio file (no microphone recording, owner's decision 2026-12-02), then a species guess and a result list. Each result has a player for the matching segment, its species, and a licence and attribution link. One query, one answer: there is no relevance feedback.
- **Stats panel:** distance computations and time compared with the sequential scan.
- `@st.cache_resource` holds the model, the store and the built indexes, keyed by index name and parameters. `st.session_state` holds the current query and its result.

## Expert notes
- **Distance computations are the measure that matters.** At 16k vectors, every index answers in about a millisecond, so query time won't separate them. To show scaling, `evaluate_indexes.py` can also run on a denser windowing (e.g. a 2.5 s hop), which doubles N.
- **Use `faiss-cpu`, not `faiss-gpu`.** GPU FAISS is a poor fit for the Pascal card, and at this size the CPU version is plenty. Check that a Python 3.13 wheel exists before pinning it.
- **The GPU workaround moves into the package.** `embedding/gpu.py` is imported at the top of `embedding/model.py`. Then nobody has to remember the import order, and nothing outside `embedding/` imports TensorFlow.
- **Results stay local** (`results/` is gitignored, owner's decision 2026-11-30): they are regenerated by the evaluation scripts, and the key numbers are recorded in AGENTS.md.

## Build order

Each phase ends with something that can be run and checked. The evaluation code is built early (Phase 3) because it is how the core is checked and how parameters are chosen; only the final test-split numbers wait until the end.

- **Phase 0 – Housekeeping.** `pyproject.toml`, faiss-cpu, streamlit, pytest, ruff, matplotlib; `gpu.py` into the package; the download script into `scripts/`. Gate: `pip install -e .` works, pytest runs and `ruff check` passes. *Done.*
- **Phase 1 – Data and embeddings.** `config.py`, `data/metadata.py`, `data/audio.py`, `embedding/model.py`, `embedding/store.py`, `scripts/embed_dataset.py`. Gate: the vector file exists; vectors have unit length, window counts ≈ duration ÷ 5, neighbouring windows are close. *Done.*
- **Phase 2 – Exact search core.** `distance.py` with the counter, the `Index` base class, `SequentialScan` and their tests. Gate: a stored window finds itself at distance ≈ 0 and the count is N per query. *Done.*
- **Phase 3 – Retrieval pipeline and evaluation.** `split.py`, `aggregation.py`, `engine.search_vectors`, `metrics.py`, `evaluate_retrieval.py` on the validation split. Gate: a first P@k / mAP / species accuracy figure with exact search. *Done.*
- **Phase 4 – Library indexes.** `faiss_indexes.py` (HNSW, IVF), `registry.py`, `evaluate_indexes.py` and a contract test that runs every registered index against the sequential scan. Gate: recall vs. distance computation curves. *Done.*
- **Phase 5 – Relevance feedback. Dropped** (owner's decision, 2026-12-01): the application has no user feedback, so there is no `feedback.py`, no simulated user and no feedback-round evaluation. The phase number is kept so that the later numbers stay valid.
- **Phase 6 – GUI.** `engine.search_audio` (embed an uploaded clip, then `search_vectors`; prototyped in `scripts/query_audio.py`), then `app/streamlit_app.py`. Gate: the user picks the parameters (index and its parameters, aggregation, k), uploads an audio file, and gets the species estimate with the most similar reference recordings and the search cost compared with a sequential scan. *Done* (2026-12-02): `SearchEngine.search_audio` / `search_embedded`, `app/streamlit_app.py`, theme in `.streamlit/config.toml`.
- **Phase 7 – Optional: a hand-written index** (e.g. LAESA) through the `Index` interface, to show the metric-indexing concepts of lectures 011–013 directly. It plugs into the registry, the evaluation and the GUI with no other changes. The hop-2.5 scaling experiment also fits here.
- **Phase 8 – Tuning and freeze, on validation only.** Choose the aggregation, `k_windows`, `vote_m` and the index parameters (HNSW `ef_search`, IVF `nprobe`, and whether to use IVF's cluster-filter effect deliberately), then freeze them.
- **Phase 9 – Final evaluation and presentation.** Run the test split once with the frozen settings (`--final`); these are the reported numbers, with the leakage caveat. Plots in `results/`, the README, demo queries, rehearsal.

In parallel: recording the owner's own birds (in winter mostly calls, so plan the demo around species active then), checking the Perch weight licence on Kaggle, and committing after each phase.

Phases 0–4 make a complete evaluable system with no GUI, which is a safe checkpoint if time gets short.
