# AGENTS.md

This file provides guidance to AI coding agents (Claude Code, Codex, Cursor, Copilot, Gemini CLI, ...) and human contributors working with code in this repository. `CLAUDE.md` only imports this file, so edit this one.

**Reference setup.** This file records the project owner's local state, and its concrete facts apply to the default dataset only: the 50 species in `scripts/species_central_europe_50.txt` × 50 xeno-canto recordings (2,500 files, downloaded October 2026), the embeddings, split and indexes built from it, and the results measured on them. This covers recording counts and ids, known data defects, window counts, split sizes, timings, distance counts, recall, mAP and the chosen default parameters, as well as hardware notes (GTX 1050). With a different dataset (other species, another `--max`, a fresh download, since xeno-canto changes over time) or different hardware, these numbers will not match, and the defaults were tuned on the reference setup, not on yours. Treat them as a documented reference run, not as a specification to check your data against. The code, commands, interfaces and evaluation rules apply to any dataset. Keep these facts as they are: do not rewrite them to match another dataset.

## Project

Individual software project for the course NDBI034 Multimedia Retrieval (MFF UK, Prof. Tomáš Skopal), presented in person in January/February 2027. The result is a browser app that identifies a bird species from a sound recording by content-based similarity search: the user uploads an audio file and gets the most similar recordings from a reference collection, plus a species guess.

The course is graded on retrieval concepts, not on ML or front-end work. Prefer solutions that make those concepts explicit and measurable over the most convenient black box. Lecture references: 002 (evaluation measures), 004–005 (similarity queries and distances), 010 (audio features, spectrograms, segmentation, MFCCs), 011–013 (metric indexing, approximate search).

## Status

Phases 0–4 and 6 of `docs/project_structure_plan.md` are done: the environment, the installable package `birdid` (`src/` layout) with tooling, the data and embedding layer (`birdid.config`, `birdid.data`, `birdid.embedding`) with all recordings embedded (see Embeddings below), the exact search core (`birdid.search`: distance, `Index` interface, `SequentialScan`; see Search below), recording-level retrieval with its evaluation (`birdid.data.split`, `birdid.search.aggregation`, `birdid.engine`, `birdid.evaluation`; see Split and Retrieval below), FAISS indexes behind the same interface with their evaluation against exact search (`birdid.search.faiss_indexes`, `birdid.search.registry`; see Indexes below), and the Streamlit GUI (`app/streamlit_app.py`; see GUI below). Phase 5 (relevance feedback) is dropped (owner's decision, 2026-12-01); the phase numbers 6–9 stay as they are. **No further phases** (owner's decision, 2026-12-03): Phases 7 (hand-written index) and 8 (tuning) are skipped, the current settings are final, and the test split was evaluated on 2026-12-03 (see Final test results below). Record new commands here. Concept tests and throwaway scripts go in `experiments/` (excluded from ruff); pipeline scripts go in `scripts/`.

### Environment

```bash
sudo apt-get install libsndfile1 ffmpeg     # system packages (both installed)
python3 -m venv .venv                       # system Python 3.13; perch-hoplite needs >=3.10,<3.15
.venv/bin/pip install -r requirements.txt   # pinned: perch-hoplite[tf-cuda], cuDNN, faiss-cpu, streamlit, pytest, ruff; ~7.5 GB
.venv/bin/pip install -e .                  # the birdid package (src/birdid), editable
.venv/bin/python experiments/perch_smoke_test.py [AUDIO_FILE]   # load Perch 2.0, embed, print top species
.venv/bin/python experiments/classify_recordings.py 1090502 1104910   # Perch's classifier vs. metadata label, per xeno-canto id
.venv/bin/python scripts/download_xeno_canto.py --species-file scripts/species_central_europe_50.txt --max 50   # DO NOT RUN: no new downloads (see below); kept for reference
```

```bash
.venv/bin/pytest                                   # all tests except those marked `model` (skipped by default)
.venv/bin/pytest tests/test_store.py::test_subset_reindexes_and_keeps_file_rows   # a single test
.venv/bin/pytest -m model                          # only the slow TensorFlow/Perch tests
.venv/bin/ruff check                               # lint (line length 120, experiments/ excluded; ruff 0.17 defaults include I and RUF)
```

```bash
.venv/bin/python scripts/embed_dataset.py              # embed all recordings -> datasets/embeddings/perch_v2.* (resumable)
.venv/bin/python scripts/embed_dataset.py --limit 20   # quick run on the first 20 ids (manifest says complete=false)
.venv/bin/python scripts/embed_dataset.py --hop 2.5    # denser windows -> perch_v2_hop2.5.* (for index scaling tests)
.venv/bin/python experiments/inspect_embeddings.py     # sanity checks + leave-one-recording-out 1-NN preview
.venv/bin/python experiments/sequential_baseline.py    # exact-search reference numbers (time, distance computations)
.venv/bin/python scripts/make_split.py                 # create datasets/splits/split.json once (refuses to overwrite; --force)
.venv/bin/python scripts/evaluate_retrieval.py         # val queries, mean/hausdorff/pooled, k_windows=200 -> results/
.venv/bin/python scripts/evaluate_retrieval.py --k-windows 200 10 25 50 100 500   # plus a k sweep and map_vs_k_val.png
.venv/bin/python scripts/evaluate_retrieval.py --aggregation pooled --vote-m 5 --max-results 100   # other flags
.venv/bin/python scripts/evaluate_retrieval.py --index faiss_hnsw --index-param ef_search=100   # any registry index; files get a _<index>_<params> tag
.venv/bin/python scripts/evaluate_indexes.py           # recall@10/@200 vs distances/time sweeps + mAP check -> results/indexes_val*.csv, recall_vs_*_val.png
.venv/bin/python scripts/evaluate_indexes.py --hnsw-m 16 --ef 50 200 --nprobe 8 32 --no-retrieval   # smaller sweep
.venv/bin/python scripts/rank_indexes.py               # rank indexes from indexes_val.csv: cheapest per recall target, Pareto front -> results/indexes_val_ranking.csv, _pareto.csv
.venv/bin/python scripts/rank_indexes.py --targets 0.95 --cost time_batch_ms_per_query   # other criteria (distances_mean | time_single_ms_median | time_batch_ms_per_query)
.venv/bin/python scripts/query.py --list "Passer montanus"   # list query recordings (val split by default)
.venv/bin/python scripts/query.py --id XC737729 --index faiss_hnsw --index-param ef_search=50 --compare-exact   # one query, any index
.venv/bin/python scripts/query.py --species "Parus major" --aggregation pooled --index faiss_ivf --top 20      # random pick of a species
```

`scripts/query.py` runs one stored query recording through `SearchEngine` and prints the species vote, the ranked recordings (with the best-matching window pair for window aggregations), this query's AP / P@10 / R-precision and the cost relative to a scan. It defaults to `--split val`; `--split test` works but prints a reminder that the test split is for Phase 9. `scripts/query_hardcoded.py` is a simplified version with the query id and all settings as constants at the top of the file (edit, then run without arguments). `scripts/query_audio.py` is the same for a new audio file (`AUDIO_FILE` constant, e.g. the owner's own recording): `load_audio` → `SearchEngine.search_audio` (`PerchEmbedder.embed`, then `search_vectors`) against the reference split; it loads Perch, so it needs the GPU free (`ALLOW_CPU = True` otherwise). Verified 2026-12-01: XC737729's audio file gives the same vote, top 10 and scores as its stored vectors.

### GUI

```bash
.venv/bin/streamlit run app/streamlit_app.py    # http://localhost:8501 (theme and settings in .streamlit/config.toml)
.venv/bin/pytest tests/test_app.py              # headless AppTest: starts, builds every index (mean and pooled)
.venv/bin/pytest -m model tests/test_app.py     # + uploads XC737729.mp3 end to end (loads Perch)
```

`app/streamlit_app.py` (Phase 6, 2026-12-02): sidebar with the aggregation, the index and one slider per registry `ParamSpec` (generated from `INDEXES`, so a new index appears automatically; IVF `nlist` has an "automatic √N" toggle, the `nprobe` slider is capped at nlist), k (hidden for pooled, which does not use it; its value is kept in `st.session_state.k_windows_kept` and restored), vote m and results shown; main area with a file upload (no microphone recording: removed at the owner's request, 2026-12-02; one file only: Streamlit's "+" / "Add files" button next to the uploaded file is hidden by a CSS rule scoped to the uploader's `st-key-audio_upload` class, so a new query means removing the current file first, owner's request 2026-12-05), the species guess with the vote of the top 5, three cost metrics (distance computations as a share of a sequential scan via `SearchEngine.scan_cost`, index time with hops / lists visited, query windows and dropped silent ones) and a card per result recording with metadata, licence link and a player of the best-matching 5 s window (`SearchEngine.best_window_pair`, display only and not counted in the cost; decoded at 32 kHz mono by `load_segment` and passed to `st.audio` as 32-bit float WAV bytes, because a NumPy array would be peak-normalized by Streamlit, up to ~+30 dB on quiet windows, and 16-bit PCM would clip the ~5% of recordings that exceed |1.0|; changed 2026-12-05) plus an optional full-recording player. Caching: the reference store, one engine per (index, build parameters, window or pooled vectors) and Perch are `@st.cache_resource`; mean and hausdorff share the window engine, and the aggregation, k, m and search-time parameters (`ef_search`, `nprobe`) are set on it per query under a lock, so moving those sliders never rebuilds. A query is embedded once per audio (hash in `st.session_state`, via `SearchEngine.search_embedded`) and re-searched on every rerun. Perch loads lazily on the first audio query (≈30 s including the XLA warm-up); from then on the app holds the GPU, so `pytest -m model`, `embed_dataset.py` or `query_audio.py` cannot run alongside it. Verified 2026-12-02: uploading XC737729.mp3 gives the same vote (57.3% Passer domesticus), top 10 and 5,079 distance computations as `scripts/query_audio.py`. The server listens on localhost only (`server.address`).

Registry names (`birdid.search.registry.INDEXES`): `sequential`, `faiss_flat`, `faiss_hnsw`, `faiss_ivf`; `make_index(name, **params)`. The registry is the only place that declares an index's parameters (`ParamSpec`: integer default, valid range or choices, help; `None` allowed only where it is the default). `make_index` / `check_params` raise `ValueError` for an unknown index, an unknown parameter or an invalid value, and the message lists the valid ones; `describe_indexes()` prints the table and is the epilog of `--help` in `query.py`, `evaluate_retrieval.py` and `evaluate_indexes.py`, which check parameters before loading any data and exit with a usage error. `Index.set_search_params` checks only the names; its callers (sweeps, GUI sliders) keep values inside the registry ranges. Tests: `tests/test_registry.py`.

`results/` is gitignored (local only, owner's decision 2026-11-30); the scripts recreate it, and the key numbers are recorded in this file. `evaluate_retrieval.py`, `evaluate_indexes.py` and `rank_indexes.py` refuse `--split test` without `--final` (output files are tagged with the split): **the test split has been evaluated (2026-12-03, `docs/test_results.md`); do not re-run it with changed settings**, or the test numbers stop being unbiased.

The fast tests cover audio framing, the store, metadata, the distance functions, the index contract (`tests/test_index_contract.py`: every registry index must pass it; approximate ones also need recall@10 ≥ 0.9 and fewer than N distances on clustered synthetic data, and `faiss_flat` must match `SequentialScan` exactly), `SequentialScan`, the split, aggregation, metrics and the engine on synthetic data, plus checks over all real windows and the real split if they exist; `tests/test_dataset.py` checks the real dataset and skips if it is absent. `tests/test_model.py` (`-m model`) needs the GPU free: TensorFlow takes the whole 4 GB card, so it cannot run while another TF process (e.g. `embed_dataset.py`) is running.

When adding dependencies, dry-run first (`pip install --dry-run ...`): TensorFlow 2.21 breaks if numpy or protobuf move. Re-run the smoke test afterwards and pin the versions in `requirements.txt`.

**Do not download any datasets.** Work only with the datasets already in `datasets/` (owner's decision, 2026-11-26). Do not run `scripts/download_xeno_canto.py` or fetch audio from anywhere else; the notes below only document how the existing data was made.

All project paths and constants live in `src/birdid/config.py`, including the download's API URL, `.env` path, request pause, timeouts, retries, metadata fields and CLI defaults (`XC_*`); scripts import them instead of defining their own. The xeno-canto download writes `datasets/xeno-canto/audio/XC<id>.<mp3|wav>` and appends to `datasets/xeno-canto/metadata.csv` (licence, recordist, upload date, background species `also`); it resumes by skipping known ids. The API lists newest uploads first, so the script fetches all matches (`area:europe len:5-60`, quality A then B), shuffles them with a fixed seed and takes at most `--per-recordist` (default 3) per recordist and species, relaxing the cap only when a species has too few recordists. `datasets/xeno-canto-blackbird-test/` is an earlier unbalanced test download (44 of 50 from one recordist); do not mix it in. The tag `since:YYYY-MM-DD` filters by upload date and is how to select post-model-release test recordings; `uploaded:` is rejected by API v3. API v3 has no strict rate limit (per its docs), but responses can take 25–35 s each, so a full 50×50 download runs for many hours; the script retries failed requests with backoff. `per_page` accepts 50–500. Restricted species have `file` redacted and are skipped. The API docs ask not to publish the key: it lives only in the gitignored `.env`.

Current dataset (`datasets/xeno-canto/`, verified complete on 2026-10-28): the 50 species in `scripts/species_central_europe_50.txt` × 50 recordings = 2,500 files, 4.3 GB, 22 h of audio (5–59 s each, median 31 s). It has 2,205 quality-A and 295 quality-B recordings, 2,092 mp3 and 408 wav files (decode both), and 29–42 recordists per species. It is both the reference collection and the source of test queries (decided; no separate test download). Only 303 recordings were uploaded after August 2025, unevenly spread across species.

Known data defects (found 2026-11-27): XC1149759 (Song Thrush, 24-bit wav) is noise only at about −77 dBFS: every window falls under the silence threshold, and Perch's classifier gives unrelated species for each, so it has no windows and Song Thrush has 49 usable recordings. XC132642 is a damaged mp3: libsndfile stops at 42.8 s while ffmpeg decodes 55.8 s, so 2 windows are lost. XC657517's file is 19.4 s although the metadata says 32 s. XC721683 is an exact audio duplicate of XC721682 (Eurasian Reed Warbler, same recordist, identical decoded samples, files differ only in tags), so its windows tie at distance 0 and the duplicate wins by smaller id; the split must keep the two together (grouping by recordist does). No other near-duplicate windows across recordings (distance < 0.01). About ten mp3s make mpg123 print resync/"Illegal Audio-MPEG-Header" notes but decode.

### Embeddings

`scripts/embed_dataset.py` writes to `datasets/embeddings/` (built 2026-11-27 in 352 s on the GTX 1050):
- `perch_v2.npz`: `vectors` [14,829 × 1536] float32 unit length, `window_rec` (row in `rec_ids`), `window_start_s`, `raw_norm` (2.56–5.40, median 3.55), `rec_ids` (2,499 xeno-canto ids). Load with `EmbeddingStore.load(StorePaths.for_name("perch_v2"))`; it checks the manifest against `birdid.config`.
- `perch_v2.json`: manifest with model name, Kaggle handle/version, device, perch-hoplite/TensorFlow versions, target peak, batch size, sample rate, window, hop, silence threshold, date, counts, silent windows, recordings without windows, failed decodes, `complete`, and a digest of the selected ids (used to skip re-merging).
- `perch_v2_logits.npy`: [14,829 × 14,795] float32 logits of Perch's classifier (837 MB), row-aligned with the vectors; memory-map it with `load_logits()` and index by `EmbeddingStore.file_row`. Class names in `perch_v2_classes.txt`. Stored in case Perch's classifier is wanted later; retrieval does not use them.
- `perch_v2_parts/XC<id>.npz`: per-recording parts (934 MB), kept so runs resume and later re-merges are cheap.

Windows: 1–12 per recording (median 6); 17 silent windows dropped (peak after mean removal ≤ 1e-4) in 3 recordings. Sanity checks (`experiments/inspect_embeddings.py`): mean cosine of neighbouring windows 0.70, same species in other recordings 0.40, random pairs 0.14; leave-one-recording-out 1-NN species accuracy 86.3% per window and 94.0% per recording by majority vote (86.1% / 93.8% when the whole recordist is excluded), chance 2%. Perch's own classifier top-1 matched the label for 82% of windows on the first 20 recordings.

### Search

`birdid.search` (NumPy only, no TensorFlow):
- `distance.py`: `l2_normalize` (the only normalisation function in the project; raises on zero or non-finite vectors), `DistanceCounter`, and `l2` / `l2_to_many` / `l2_pairwise`, which count 1 / N / Q×N. Distances use ‖q−x‖ = √max(0, 2 − 2·q·x) in float32: exact enough for ranking (error ~1e-6 at d ≈ 0.5), but near 0 the error is up to ~1e-3 (measured self-distance max 9.8e-4), so tests use tolerances and nothing relies on exact zeros.
- `base.py`: `SearchStats(distance_computations, time_s, extra)` with `+`/`sum()`, `top_k` (deterministic tie-breaking by smaller id, also at the k-th boundary), and the `Index` base class. Subclasses implement `_build(vectors, counter)` and `_knn(query, k, counter)` (optionally `_knn_batch`); the public `build`/`knn`/`knn_batch` validate input (float32 [N, D] unit vectors), clamp k to N, create a fresh `DistanceCounter` per call (thread-safe for Streamlit) and time the call.
- `sequential.py`: `SequentialScan`, the exact ground truth; nothing precomputed, N distances per query.

Baseline on the real store (`experiments/sequential_baseline.py`, 2026-11-28): 14,829 distance computations per query window; one `knn` call takes 5.7 ms median (memory-bound: it streams all 91 MB of vectors), while `knn_batch` amortises that to 5.2 / 0.73 / 0.38 ms per window for batches of 6 / 64 / 500; all 14,829 windows as queries take 5.9 s (2.2·10⁸ distances).

### Split

`datasets/splits/split.json` (created 2026-11-30 by `scripts/make_split.py`, seed `config.SEED` = 20261126): the 2,499 recordings with windows, split by recording and **grouped by recordist across all species** (all of a recordist's recordings on one side; this also keeps XC721682/XC721683 together), stratified by species towards 30/10/10 of 50. Greedy: recordists shuffled with the seed, placed largest first on the side that least increases the squared deviation of per-species counts from their targets. Result: reference 1,507 recordings (8,929 windows, 147 recordists), val 501 (2,950 windows, 142), test 491 (2,950 windows, 144); per species 28–33 / 9–11 / 8–11, max deviation from target 3 (Carduelis carduelis). XC1149759 is listed as excluded. The file also stores per-species counts; load with `Split.load()`, ids with `split.ids("reference" | "val" | "test")`.

### Retrieval

- `birdid.search.aggregation`: per-window kNN hits → ranked recordings. `mean` (default) approximates the mean-of-nearest-window set distance: for each query window, a recording's distance is its nearest window in that window's k-list, or the window's k-th distance if absent (the cap, a lower bound); scores are the mean over query windows. `hausdorff` takes the max. `pooled`: each recording and the query become one normalized mean vector, searched in a second index. None of these set distances is a metric; only the window distance inside the index needs to be. `species_vote`: weight 1/rank over the top m recordings, shares sum to 1, ties go to the species ranked earlier.
- `birdid.engine.SearchEngine(store, index, metadata, aggregation, k_windows=200, vote_m=10, max_results=100)`: builds the index on the reference store (for `pooled`, an index of the same type on pooled vectors) and `search_vectors(query_windows)` returns a `SearchResult` (ranked xeno-canto ids, scores, species vote, window hits, summed stats). Every aggregation returns at most `max_results` = 100 recordings, so truncated metrics are comparable across aggregations. `search_audio(audio, embedder)` embeds a clip and searches (`search_embedded` for already embedded `WindowEmbeddings`; raises `ValueError` if every window is silent; fills `query_start_s` and `n_silent`); `active_index`, `set_search_params`, `scan_cost(W)` and `best_window_pair` serve the GUI. The engine imports no TensorFlow; the embedder is passed in.
- `birdid.evaluation.metrics`: a result is relevant if it has the query's species (main label only; background species `also` are ignored, a possible extension). R = relevant recordings in the whole reference set (~30). AP is truncated and divided by R, so never-retrieved relevant recordings count as misses; P@k counts missing ranks as misses; R-precision, reciprocal rank, 11-point interpolated PR (levels beyond the reached recall get 0), top-k species accuracy, per-species means and a confusion matrix.

First validation results (2026-11-30, `SequentialScan`, 501 queries vs 1,507 reference recordings; `results/retrieval_val_summary.json`, `pr_val.png`, `map_vs_k_val.png`). **Caveat: Perch was trained largely on xeno-canto, so these absolute numbers are likely inflated.**

| aggregation | mAP | P@1 | P@10 | R-prec | species top-1 / top-3 | distances per query |
|---|---|---|---|---|---|---|
| mean, k=200 | 0.753 | 0.932 | 0.894 | 0.719 | 0.946 / 0.974 | 52,576 (≈ 5.9 windows × 8,929) |
| hausdorff, k=200 | 0.623 | 0.822 | 0.756 | 0.612 | 0.852 / 0.918 | 52,576 |
| pooled | 0.767 | 0.932 | 0.899 | 0.727 | 0.938 / 0.974 | 1,507 |
| random ranking | ≈ 0.020 | | | | 0.020 | |

- `k_windows` limits recall, not precision: mean-aggregation mAP is 0.247 / 0.387 / 0.528 / 0.673 / 0.753 / 0.755 at k = 10 / 25 / 50 / 100 / 200 / 500, while P@1 and species accuracy hardly change. With k = 50 only a few dozen recordings become candidates, so k = 200 (saturated) is the default.
- Pooled matches mean aggregation (slightly higher mAP, slightly lower species top-1) with ~35× fewer distance computations. Hausdorff is clearly worse: one noisy query window dominates the max.
- Weakest species (mean, AP): Columba palumbus 0.46, Passer montanus and Coccothraustes coccothraustes 0.56; most frequent confusion Passer montanus → Passer domesticus (3 queries). One-window queries: mAP 0.73 vs 0.77 for ≥ 6 windows.
- No single primary aggregation was frozen; all three are reported on test (pooled ≥ mean ≫ hausdorff on both splits).

### Indexes

`birdid.search.faiss_indexes` (FAISS is imported only there) wraps `FaissFlat` (IndexFlatL2, exact), `FaissHNSW` (IndexHNSWFlat: `M`, `ef_construction`, `ef_search`) and `FaissIVF` (IndexIVFFlat over a flat quantizer: `nlist`, default round(√N), so 94 cells on the reference windows and 39 on the pooled recordings; `nprobe`). Wrapper rules: square root of FAISS's squared L2 (clipped at 0); FAISS padding (id −1, distance 3.4e38) is stripped, so **approximate indexes return at most k results** (exact ones exactly min(k, N); `knn_batch` pads ragged rows with −1/inf and `aggregate_windows` ignores them); every row is re-sorted by (distance, id), and `FaissFlat` asks for 8 extra results so ties at the k-th place break like `SequentialScan`; each search plus its stats read runs under one module-level lock, because FAISS's statistics are process-global. `Index.set_search_params(ef_search=…|nprobe=…)` changes search-time parameters without rebuilding (for sweeps and GUI sliders); `SearchStats.extra` carries `hops` (HNSW) or `lists_visited` (IVF).

Distance computations per query (verified with faiss 1.16, 2026-12-01): HNSW = `hnsw_stats.ndis` + 1 (ndis covers the greedy descent through the upper layers plus the level-0 search, which add up exactly; the first distance, to the entry point, is not counted by FAISS); IVF = `indexIVF_stats.ndis` + nlist (ndis counts only the vectors in the probed lists, not the centroid distances); flat = N. FAISS does not count build distances, so `build_stats.distance_computations` is −1 ("not available"). In faiss 1.16 the HNSW search effort depends only on `ef_search`, not on k: with ef_search < k it still returns k results, but recall@k drops (ef 50: recall@200 0.80).

Index evaluation (`scripts/evaluate_indexes.py`, 2026-12-01; database = 8,929 reference windows, queries = 2,950 val windows, ground truth = `SequentialScan`; everything single-threaded: `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS` = 1 before NumPy loads, `faiss.omp_set_num_threads(1)`):

| setting | recall@10 | recall@200 | distances per window | single query |
|---|---|---|---|---|
| sequential / faiss_flat | 1 | 1 | 8,929 (N) | 2.7 / 2.9 ms |
| HNSW M=16, ef 50 / 100 / **200** / 400 / 800 | 0.996 / 0.999 / 1.000 / 1 / 1 | 0.769 / 0.916 / **0.989** / 0.999 / 1.000 | 523 / 854 / **1,526** / 2,721 / 4,402 | 0.2 / 0.3 / **0.6** / 1.1 / 2.0 ms |
| HNSW M=32, ef 200 | 1.000 | 0.993 | 1,815 | 0.7 ms |
| IVF nprobe 2 / 8 / 16 / **32** / 64 (of 94) | 0.917 / 0.979 / 0.993 / 0.998 / 1.000 | 0.636 / 0.853 / 0.933 / **0.977** / 0.997 | 345 / 1,095 / 2,055 / **3,946** / 7,131 | 0.1 / 0.4 / 0.7 / **1.4** / 2.4 ms |

Final defaults (registry): the cheapest setting with recall@200 ≥ 0.95, i.e. **HNSW M=16, ef_search=200** and **IVF nprobe=32**. At N ≈ 9k and k = 200 the savings are modest (HNSW needs ef ≥ k, so ~0.17 N), and single-threaded the scan takes only ~2.7 ms; savings grow with N and shrink with k. Sequential recall@200 is 0.999997 rather than 1 because the ground truth comes from a batched matrix product and single queries from a matrix–vector product, whose float32 rounding flips a few near-ties at rank 200.

Recording level (val, `results/indexes_val_retrieval.csv`): HNSW (M=16 or 32, ef 200 or 400) gives exactly the exact-search mAP (mean 0.753, pooled 0.767) and species top-1, with 8,985 instead of 52,576 distances per query for mean aggregation (4.0 vs 10.6 ms). IVF gives a *higher* mAP than exact search at small nprobe (nprobe 2: mean 0.775, pooled 0.809; nprobe 8: 0.773 / 0.776; nprobe 32: 0.756 / 0.767). Verified not a bug: the IVF ranking is an order-preserving subsequence of the exact ranking in all 501 queries, and down to the depth it reaches it keeps 92% of the relevant but only 14% of the non-relevant recordings. The k-means cells correlate with species, so probing few cells acts as a cluster filter (the cluster hypothesis). It also holds on the test split (see Final test results).

Full analysis and ranking (re-run 2026-12-03, same distance counts): `docs/index_evaluation.md`. Order by distance computations at any recall target: HNSW M=16 > HNSW M=32 (wins at recall@200 ≥ 0.99) > IVF > exact; by batch time (2,950 queries in one BLAS product) the exact scan is fastest; by val mAP IVF with small nprobe is best (cluster effect above).

Not done yet: the hop-2.5 scaling experiment (~30k windows; deferred to Phase 7/8) and a compressed-distance index (PQ).

### Final test results

Run once on 2026-12-03 (`evaluate_retrieval.py`, `evaluate_indexes.py`, `rank_indexes.py`, all `--split test --final`), 491 test recordings vs the 1,507 reference recordings, same settings as validation; full analysis in `docs/test_results.md` (index analysis on val: `docs/index_evaluation.md`). Same training-data caveat as above.

| aggregation (exact) | mAP [95% CI] | P@1 | P@10 | R-prec | species top-1 / top-3 | distances |
|---|---|---|---|---|---|---|
| mean, k=200 | 0.739 [0.717, 0.760] | 0.923 | 0.875 | 0.705 | 0.933 / 0.969 | 53,647 |
| hausdorff, k=200 | 0.655 [0.628, 0.681] | 0.841 | 0.785 | 0.633 | 0.866 / 0.929 | 53,647 |
| pooled | 0.756 [0.734, 0.777] | 0.914 | 0.887 | 0.718 | 0.927 / 0.971 | 1,507 |

Validation → test drops ≤ 0.02 mAP and ≈ 0.01 top-1 (hausdorff rises). Paired bootstrap on test: pooled − mean mAP +0.017 [+0.011, +0.023], top-1 difference not significant. Indexes on test: same ranking as val (HNSW-16 ef 200: recall@200 0.990 at 0.17 N; HNSW-32 ef 200: 0.994 at 0.20 N; IVF nprobe 32: 0.978 at 0.44 N); HNSW gives exactly the exact-search mAP; IVF nprobe 2 again beats exact mAP (mean 0.771, pooled 0.790), so the cluster effect holds on unseen queries.

GPU quirks on this machine (GTX 1050, 4 GB, compute capability 6.1, driver 550 / CUDA 12.4):
- TensorFlow 2.21's wheel runpath omits `nvidia/cusolver/lib`, so TF skips the GPU and `perch_v2` silently loads the CPU variant. `birdid.embedding.gpu` preloads `libcusolver.so.*` with `ctypes.CDLL` on import; import it before TensorFlow in every script that should use the GPU. Keep `birdid/embedding/__init__.py` free of TensorFlow imports, or the preload comes too late.
- perch-hoplite's `zoo_interface.py` peak-normalizes frames with `np.divide(..., where=peak > 0)` and no `out`, so an all-zero (silent) window holds uninitialized memory instead of zeros (numpy warns about the pattern on every call, silent or not; the tests filter that warning). `birdid.embedding.model` therefore drops windows whose peak after mean removal is ≤ `config.SILENCE_PEAK` (1e-4, −80 dBFS) before embedding, and counts them in the manifest.
- cuDNN 9.27 fails conv autotuning on Pascal ("No valid config found"); `requirements.txt` pins `nvidia-cudnn-cu12==9.3.0.75`.
- Every new batch size triggers a fresh XLA compilation (12 s for 1–3 windows, 15–26 s for 4–32, 61 s for 64), measured 2026-11-27. `PerchEmbedder` therefore always calls the model with `config.EMBED_BATCH` = 16 windows (padding with copies of a real window, never zeros), so it compiles once per process (~23 s); after that 16 windows take ~0.28 s. Variable recording lengths cause no recompilation.

## Planned pipeline

A possible code layout (package, scripts, app, tests, data files) with module responsibilities and a build order is in `docs/project_structure_plan.md`. It is a proposal, not adopted yet; consult it before creating modules.

```
recordings ──▶ split into ~5 s windows ──▶ pretrained audio model ──▶ window embeddings (L2-normalized)
                                                                              │
query audio ──▶ same windowing + model ──▶ query vector(s) ──▶ index kNN ◀────┘
                                                                  │
                         ranked recordings + species vote ──▶ web GUI
```

- **Model**: one pretrained bioacoustics model, used frozen (no training). The first choice is Perch 2.0 (Google), the fallback is BirdNET. Do not add a multi-model comparison; the owner explicitly does not want one.
  - Do **not** depend on the `google-research/perch` repository: its own README says it is partly outdated and `pip install` is unlikely to work.
  - For inference use **`perch-hoplite`** (installed via `requirements.txt`; `perch-hoplite[tf]` is the CPU-only alternative). Its `zoo` module wraps Perch and BirdNET behind a common embedding interface; its `agile/01_embed_audio.ipynb` notebook shows the embedding workflow.
  - Load with `model_configs.load_model_by_name('perch_v2')`. It picks the Kaggle variation `google/bird-vocalization-classifier/tensorFlow2/perch_v2` (version 2) on GPU or `perch_v2_cpu` without one, and caches the 392 MB download in `~/.cache/kagglehub`. Verified: 32 kHz mono input, 5 s windows with 5 s hop, 1536-dim embeddings (raw L2 norm varies with the input, ≈2.7–4.8 seen so far, so normalize them). `model.embed(audio)` returns `embeddings` shaped `[windows, 1, 1536]`; a trailing partial window is dropped (12 s → 2 windows).
  - Logits: key `label`, shaped `[windows, 14795]` (no channel axis, unlike the embeddings), 14,795 classes named in `assets/labels.csv` (scientific names plus some non-bird labels). The eBird-code class list fails to load in hoplite (duplicate `no_ebird_code`), which is harmless.
  - Licence of the weights is still unverified: check the Kaggle page for the `perch_v2` variation.
  - perch-hoplite's `db` module also has exact and approximate vector search. It is one candidate for the library-index option below, but our own index code must not depend on its storage format.
- **Data**: xeno-canto recordings of Central European species (currently 50, see above), plus the owner's own recordings as clean test queries. Each recording has its own Creative Commons licence (mostly CC BY-NC-SA 4.0: 1,683 of 2,500; then BY-NC-ND 4.0/2.5/3.0, BY-NC-SA 3.0, a few CC0/BY/BY-SA), so keep the recording ids and licence metadata for attribution. Audio, embeddings and built indexes live under the gitignored `datasets/`.
- **Windows and recordings**: a recording is a set of window vectors, and its species label is weak (it applies to the whole recording, not each window). Similarity between recordings is either a set distance (e.g. the mean of nearest-window distances, Hausdorff-like) or a pooled single vector. Keep this aggregation separate from the index, which works on window vectors.
- **Distance**: Euclidean (L2) on L2-normalized vectors. It ranks results exactly like cosine similarity, but unlike cosine distance it is a metric, so the pivot lower bounds used by metric indexes stay valid. Normalize every vector, including query vectors. All distance evaluations go through `birdid.search.distance`, which also counts distance computations, the main cost measure for comparing indexes. FAISS reports squared L2, so its wrappers must take the square root.
- **Indexes**: decided: the indexes come from a library (implemented: `sequential`, `faiss_flat`, `faiss_hnsw`, `faiss_ivf`; see Indexes above), each wrapped behind our own small interface (`birdid.search.base.Index`): `build(vectors)`, `knn(query, k) -> (ids, distances, stats)` and `knn_batch(queries, k)`, where ids are row positions in the built vectors (not xeno-canto ids; the engine maps them to recordings), distances are ascending with ties broken by id, and `stats` holds the distance computation count and the time. Excluding results (e.g. the query's own recording) is the engine's or evaluation's job, not the index's. Range queries are not part of the interface yet; they can be added later. The interface is the extension point: a hand-written index (e.g. LAESA pivot table, permutation index, D-file/D-cache) can be added later by implementing it, with no change to the GUI selector, the evaluation or the tests, which work with any index. Sequential scan is always present: it is the exact reference that index tests compare against.
- **No relevance feedback** (owner's decision, 2026-12-01): the app is one-shot. The user chooses the parameters (index and its parameters, aggregation, k), uploads an audio file, and gets a species estimate with the most similar reference recordings. Do not add Rocchio, 👍/👎 buttons, a simulated user or feedback-round evaluation.
- **GUI**: Streamlit, `app/streamlit_app.py` (see GUI above). It reruns the whole script on every interaction, so the model, embeddings and indexes live in `@st.cache_resource` and the current query's embeddings in `st.session_state`.

## Evaluation rules

- **Retrieval quality** uses species labels: P@k, mAP, precision-recall curves, and top-k species accuracy.
- **Index quality** uses the sequential-scan kNN as ground truth, not the labels: recall vs. exact kNN, distance computations per query, query time.
- **Split train/test by recording**, grouped by recordist (done: `datasets/splits/split.json`, reference/val/test). Windows from one recording must never be on both sides. The test split was evaluated once, on 2026-12-03 (`--final`); see Final test results.
- **Test data come from the local dataset** (`datasets/xeno-canto/`), split off by recording as above (decided). Known caveat: Perch and BirdNET were trained largely on xeno-canto, so most of these recordings were probably seen by the model and absolute retrieval numbers are likely inflated. State this when reporting results. It matters less for index quality, which is measured against the exact kNN rather than the labels.
- Tune parameters (aggregation, k, index parameters, number of pivots) on a validation set of queries, and report final numbers on separate test queries.
