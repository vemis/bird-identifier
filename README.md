# Bird identifier

A browser app that identifies a bird species from a sound recording.
You upload an audio file; the app finds the most similar recordings in a reference collection, lets you listen to them, and estimates the species from what it found.


## How it works

```
reference recordings ──▶ 5 s windows ──▶ Perch 2.0 ──▶ window vectors (1536-dim, L2-normalized) ──▶ index
                                                                                                    │
your recording ──▶ 5 s windows ──▶ Perch 2.0 ──▶ query vectors ──▶ kNN of every query window ◀──────┘
                                                                          │
                                         aggregation: window hits ──▶ ranked recordings
                                                                          │
                                         species vote of the top m recordings ──▶ GUI
```

1. **Windows.** Audio is decoded to 32 kHz mono and cut into 5 s windows. Silent windows are dropped.
2. **Embeddings.** Each window becomes a 1536-dimensional vector from
   [Perch 2.0](https://www.kaggle.com/models/google/bird-vocalization-classifier) (Google's bird sound
   model, used frozen via [perch-hoplite](https://github.com/google-research/perch-hoplite)). Vectors
   are L2-normalized.
3. **Distance.** Euclidean (L2) distance between normalized vectors.
4. **Index.** An index answers "the k nearest reference windows to this query window". Available:
   - `sequential`: sequential scan, exact, compares with every vector;
   - `faiss_flat`: FAISS brute force, exact;
   - `faiss_hnsw`: FAISS HNSW graph, approximate;
   - `faiss_ivf`: FAISS inverted file over k-means cells, approximate.
5. **Aggregation.** A recording is a *set* of window vectors, so window hits are turned into a
   distance between recordings:
   - `mean`: for each query window, the distance to the recording's nearest window; averaged;
   - `hausdorff`: the same, but the maximum instead of the mean;
   - `pooled`: each recording (and the query) becomes one mean vector; one kNN over recordings.
6. **Species vote.** The top m recordings vote for their species with weight 1/rank.

## Data

- **Reference collection:** 2,500 [xeno-canto](https://xeno-canto.org) recordings of 50 Central
  European species (50 each, quality A/B, 5–60 s, 22 h of audio).
- **Split** by recording and grouped by recordist (no recordist on both sides): reference 1,507
  recordings (8,929 windows), validation 501, test 491. The app searches the reference split.
  Parameters are tuned on validation; the test split is used once, for the final numbers.
- **Licences:** each recording has its own Creative Commons licence (mostly CC BY-NC-SA 4.0). The app
  shows the licence and a link for every result. The audio, the embeddings and built indexes are not
  part of this repository (`datasets/` is gitignored).

<!---
## Results so far (validation split)

Recording-level retrieval, 501 validation queries against 1,507 reference recordings, exact search:

| aggregation | mAP | P@10 | species top-1 | distances per query |
|---|---|---|---|---|
| mean, k = 200 | 0.753 | 0.894 | 0.946 | 52,576 |
| hausdorff, k = 200 | 0.623 | 0.756 | 0.852 | 52,576 |
| pooled | 0.767 | 0.899 | 0.938 | 1,507 |
| random ranking | ≈ 0.020 | | 0.020 | |

HNSW (M = 16, `ef_search` = 200) gives the same mAP as exact search for the mean aggregation with
8,985 instead of 52,576 distance computations per query. **Caveat:** Perch was trained largely on
xeno-canto, so it has probably heard many of these recordings, and the absolute numbers are likely
inflated. Index quality (recall against the exact kNN) does not depend on this.
-->

## Installation and running

Tested on Debian13, Python 3.13; `libsndfile1` and `ffmpeg` required. An NVIDIA GPU is recommended for
embedding; without one Perch runs on the CPU (slower).

```bash
sudo apt-get install libsndfile1 ffmpeg
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # pinned versions (TensorFlow, perch-hoplite, FAISS, Streamlit), ~7.5 GB
.venv/bin/pip install -e .                    # the birdid package
```

### Downloading recordings from xeno-canto

The audio is not part of this repository. `scripts/download_xeno_canto.py` downloads recordings and
their metadata from [xeno-canto](https://xeno-canto.org) through its
[API v3](https://xeno-canto.org/explore/api), for any species and any number of recordings.
This project's dataset was made with the default settings below: 50 species × 50 recordings.

#### 1. API key

The API needs a personal key. Create a xeno-canto account, copy the key from your account page and
put it into a file `.env` in the repository root (gitignored), or export it as an environment variable:

```bash
echo "XC_API_KEY=your-key" > .env        # or: export XC_API_KEY=your-key
```

Keep the key private; the xeno-canto API terms ask not to publish it.

#### 2. Choose the species

Species are given by their scientific name, exactly as xeno-canto writes it (IOC taxonomy, e.g.
`Poecile palustris`, not `Parus palustris`); only the first two words (genus and species) are used.
Give them on the command line or in a text file, one name per line; lines starting with `#` are
comments:

```text
# my_species.txt
Turdus merula
Erithacus rubecula
Fringilla coelebs
```

`scripts/species_central_europe_50.txt` is the list used in this project. Any number of species works:
the app, the split and the evaluation take the species from the downloaded metadata. Perch 2.0 knows
about 15,000 classes, so practically every bird species can be used without changing the model. A name
xeno-canto does not know gives 0 candidates and downloads nothing, so check the printed counts.

#### 3. Choose the number of recordings

`--max N` is the number of recordings per species (default 50). The total is roughly species × N; one
recording is about 1.7 MB and 30 s on average (with the default filters), so 2,500 recordings are
about 4.3 GB. If a species has fewer matching recordings than N, all of them are taken.

`--max` counts the recordings you already have: running again with a higher `--max` tops every species
up to the new number, and a species that already has enough is skipped. Species may end up with
different numbers of recordings; the split is stratified per species, so that is fine.

For the split into reference / validation / test (60/20/20 per species, all recordings of one recordist
on the same side), give each species at least about 15–20 recordings from several recordists.
A species with very few recordists can end up entirely in validation or test, and the app then never
finds it, because it searches the reference part only.

#### 4. Choose which recordings (filters and quality)

| option | default | meaning |
|---|---|---|
| `--filters` | `"area:europe len:5-60"` | xeno-canto search tags added to every query; replaces the default, so repeat the tags you want to keep |
| `--qualities` | `A,B` | quality tiers in order of preference; a later tier only fills species that lack recordings of the earlier ones |
| `--per-recordist` | `3` | at most this many recordings per recordist and species, relaxed only if a species has too few recordists |
| `--seed` | `0` | seed of the shuffle that picks among the candidates |
| `--out` | `datasets/xeno-canto` | output directory |

The filters use the xeno-canto search syntax (see the search help on xeno-canto), for example
`area:europe` (also `africa`, `america`, `asia`, `australia`), `len:5-60` (length in seconds),
`cnt:"Czech Republic"` (country), `type:song` (sound type) or `since:2025-08-01` (uploaded on or after a date).

The API lists the newest uploads first, so the script fetches all matching recordings, shuffles them
with the seed and then applies the per-recordist cap. This keeps one prolific or recent recordist from
dominating a species. Recordings of restricted species (e.g. some endangered birds) have no file link
and are skipped.

#### 5. Run the download

```bash
# this project's dataset: 50 species x 50 recordings, default filters
.venv/bin/python scripts/download_xeno_canto.py --species-file scripts/species_central_europe_50.txt --max 50

# your own list, 100 recordings per species, quality A only
.venv/bin/python scripts/download_xeno_canto.py --species-file my_species.txt --max 100 --qualities A

# two species from the command line, songs from the Czech Republic only
.venv/bin/python scripts/download_xeno_canto.py "Turdus merula" "Parus major" --max 30 \
    --filters 'cnt:"Czech Republic" type:song len:5-60'

.venv/bin/python scripts/download_xeno_canto.py --help    # all options
```

Audio files are saved as `datasets/xeno-canto/audio/XC<id>.<mp3|wav>`; their metadata (species,
recordist, country, date, quality, sound type, background species, licence, URL, …) is appended to
`datasets/xeno-canto/metadata.csv`. For each species the script prints how many candidates it found
and how many recordings it downloads, from how many recordists.

The download is slow: API responses can take 25–35 s each, so 2,500 recordings take many hours.
Failed requests are retried with a pause, and an interrupted run can simply be started again with the
same command: recordings already in `metadata.csv` are skipped. To add species later, run the script
with the new names; the existing recordings stay.

The rest of the pipeline reads `datasets/xeno-canto/` (`XC_DIR` in `src/birdid/config.py`). To build
a completely different dataset, move the old `datasets/xeno-canto/`, `datasets/embeddings/` and
`datasets/splits/` away first (the metadata file is appended to, not replaced), or download with
`--out` elsewhere and point `XC_DIR` to it.

xeno-canto keeps growing, so even the same command selects from a different pool later and will not
give exactly the recordings used in this project; the embeddings, the split and the evaluation
results then differ accordingly.

#### 6. After the download

Continue with the next section: embed the recordings and make the split. With new or more recordings:

- `scripts/embed_dataset.py` embeds only the recordings that are not embedded yet, then rebuilds the
  merged vector file. Embedding takes about 6 minutes per 2,500 recordings on a GTX 1050.
- `scripts/make_split.py` refuses to overwrite an existing split; use `--force` to make a new one. A new
  split reassigns all recordings (recordists are grouped across species), so earlier evaluation results
  and tuned parameters no longer apply: rerun `scripts/evaluate_retrieval.py` and `scripts/evaluate_indexes.py`.
- `tests/test_dataset.py` checks this project's dataset (exactly 50 species × 50 recordings) and fails
  for a different one; the other tests do not depend on the dataset size.

### Embedding, split and the app

With the recordings in `datasets/xeno-canto/` (audio + `metadata.csv`):

```bash
.venv/bin/python scripts/embed_dataset.py     # embed all recordings -> datasets/embeddings/ (once, resumable)
.venv/bin/python scripts/make_split.py        # reference/val/test split -> datasets/splits/split.json (once)
.venv/bin/streamlit run app/streamlit_app.py  # the app: http://localhost:8501
```

The first query loads Perch and compiles it (about 30 s, once per app start). While the app is
running it holds the GPU, so other TensorFlow processes (embedding, `pytest -m model`) cannot run
alongside it.

Command-line tools and evaluation:

```bash
.venv/bin/python scripts/query.py --id XC737729 --index faiss_hnsw --compare-exact   # one stored query
.venv/bin/python scripts/evaluate_retrieval.py                 # P@k, mAP, PR curves on validation -> results/
.venv/bin/python scripts/evaluate_indexes.py                   # recall vs distance computations -> results/
.venv/bin/pytest                                               # tests (without the slow model tests)
.venv/bin/ruff check                                           # lint
```

## Project layout

```
src/birdid/
  config.py              paths and constants (sample rate, window, seed, ...)
  data/                  metadata, audio decoding and framing, the reference/val/test split
  embedding/             Perch wrapper (the only TensorFlow code) and the embedding store
  search/
    distance.py          L2 distance with a distance-computation counter
    base.py              the Index interface and SearchStats
    sequential.py        sequential scan (exact ground truth)
    faiss_indexes.py     FAISS wrappers (flat, HNSW, IVF)
    registry.py          all indexes by name, with their parameters
    aggregation.py       window hits -> ranked recordings; species vote
  engine.py              SearchEngine: query vectors or audio -> result (used by the app and the evaluation)
  evaluation/            P@k, AP/mAP, R-precision, PR curves, confusion matrix
app/streamlit_app.py     the GUI
scripts/                 embedding, split, query and evaluation command-line tools
tests/                   pytest; tests/test_index_contract.py checks every registered index
docs/                    project plan
```

## Adding another index

Every index implements one small interface (`birdid.search.base.Index`) and is listed in one
registry (`birdid.search.registry.INDEXES`). Everything else finds it there: the GUI's index selector
and parameter sliders, `make_index`, the `--index` option of the scripts, and the contract tests.
Adding an index therefore takes two steps and no change to the GUI.

### 1. Implement the index

Create a module in `src/birdid/search/`, subclass `Index` and implement two methods:

- `_build(vectors, counter)`: build the structure over `vectors`, a float32 `[N, D]` array of unit vectors.
- `_knn(query, k, counter)`: return `(ids, distances)` of the k nearest vectors to one unit `query`:
  `ids` int64 row positions in `vectors` (not xeno-canto ids), `distances` float32 ascending,
  ties broken by the smaller id. `k` is already clamped to N.

The public `build`, `knn` and `knn_batch` methods of the base class validate the input, time the call
and turn the counter into `SearchStats`; do not override them. Rules:

- Compute every distance with the functions in `birdid.search.distance` (`l2`, `l2_to_many`,
  `l2_pairwise`) and pass them the `counter` you were given, so the distance computations are counted.
  A library that computes distances internally must add its own count with `counter.add(n)`, or set
  `build_distances_counted = False` if it cannot report build distances.
- Set the class attributes `name` and `exact` (`True` only if the results always equal the
  sequential scan). An approximate index may return fewer than k results.
- Take every parameter as a keyword argument of `__init__` and pass all of them to
  `super().__init__(...)`, which stores them in `self.params`. The engine re-creates the index from
  `self.params` for the pooled aggregation.
- Parameters that can change without a rebuild go into the class attribute `search_params` (a tuple
  of names); implement `_apply_search_params()` to push `self.params` into the built structure.
- Optionally override `_knn_batch(queries, k, counter)` for speed (the default calls `_knn` per row).
  `SearchStats.extra` can carry index-specific numbers via `counter.add_extra({...})`.

Example: LAESA, an exact metric index with a pivot table. The distances from every vector to a few
pivots are computed once at build time; at query time the triangle inequality gives a lower bound
`max_p |d(q, p) − d(x, p)| ≤ d(q, x)`, and a vector whose lower bound exceeds the current k-th
distance can be skipped without computing its distance.

```python
# src/birdid/search/laesa.py
import numpy as np

from birdid import config
from birdid.search.base import Index, top_k
from birdid.search.distance import DistanceCounter, l2_pairwise, l2_to_many

CHUNK = 256  # candidates checked per step
EPS = 1e-3   # slack for float32 rounding of the distances (see birdid.search.distance)


class Laesa(Index):
    """LAESA: exact kNN with a pivot table and triangle-inequality lower bounds."""

    name = "laesa"
    exact = True

    def __init__(self, n_pivots: int = 16):
        super().__init__(n_pivots=n_pivots)

    def _build(self, vectors: np.ndarray, counter: DistanceCounter) -> None:
        rng = np.random.default_rng(config.SEED)
        pivots = rng.choice(len(vectors), min(self.params["n_pivots"], len(vectors)), replace=False)
        self._vectors, self._pivots = vectors, vectors[pivots]
        self._table = l2_pairwise(vectors, self._pivots, counter)  # [N, p] distances, counted as build cost

    def _knn(self, query: np.ndarray, k: int, counter: DistanceCounter) -> tuple[np.ndarray, np.ndarray]:
        # |d(q, p) - d(x, p)| <= d(q, x) for every pivot p, so the max over pivots is a lower bound.
        lower = np.abs(self._table - l2_to_many(query, self._pivots, counter)).max(axis=1)
        order = np.argsort(lower, kind="stable")
        checked, dist = np.empty(0, np.int64), np.empty(0, np.float32)
        for start in range(0, self.n, CHUNK):
            if len(dist) >= k and lower[order[start]] > np.partition(dist, k - 1)[k - 1] + EPS:
                break  # no unchecked vector can be closer than the current k-th
            chunk = order[start:start + CHUNK]
            checked = np.concatenate([checked, chunk])
            dist = np.concatenate([dist, l2_to_many(query, self._vectors[chunk], counter)])
        by_id = np.argsort(checked)  # top_k breaks ties by position, so order the candidates by id first
        pos, d = top_k(dist[by_id], k)
        return checked[by_id][pos], d
```

This example is exact (same results as the sequential scan on the real data), but on the 1536-dimensional
Perch vectors it prunes almost nothing: the pivot lower bounds are far below the k-th distance, so it
computes about N + p distances per query. That is the curse of dimensionality that metric indexes face
on high-dimensional data; better pivot selection or more pivots help only a little.

### 2. Register it

Add one entry to `INDEXES` in `src/birdid/search/registry.py`:

```python
from birdid.search.laesa import Laesa

INDEXES = {
    ...
    "laesa": IndexSpec(Laesa, "LAESA: exact, pivot table + triangle-inequality lower bounds", {
        "n_pivots": ParamSpec(16, 1, 256, help="number of pivots; more = tighter bounds; needs a rebuild"),
    }),
}
```

Each `ParamSpec` gives the default, the valid range (or `choices=`) and a help text. Parameters are
integers; `None` is allowed only as a default meaning "automatic". The range is both the validity check
(`make_index` and `check_params` reject other values) and the range of the GUI slider; the help text is
the slider's tooltip. Whether a slider is labelled "search-time" or "needs a rebuild" comes from the
class's `search_params`.

### 3. What you get without further changes

- **GUI:** the index appears in the sidebar selector with its description and one slider per parameter.
- **Scripts:** `scripts/query.py --index laesa --index-param n_pivots=32` and
  `scripts/evaluate_retrieval.py --index laesa` work; `--help` lists the index and its parameters.
- **Tests:** `tests/test_index_contract.py` runs the whole contract against the new index (shapes,
  ordering, true distances, ties, k > N, batch = single queries, determinism, input validation). An
  approximate index must also reach recall@10 ≥ 0.9 with fewer than N distance computations on
  clustered synthetic data. `tests/test_app.py` checks that the app builds it.

Run `.venv/bin/pytest` and `.venv/bin/ruff check`. The parameter sweeps in `scripts/evaluate_indexes.py`
(recall vs. distance computations) are written per index; add a sweep there to include the new index
in those plots.

## Licence

The code is under the MIT licence (see `LICENSE`). The xeno-canto recordings are under their own
Creative Commons licences and are not distributed with this repository.
