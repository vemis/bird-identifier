# Index evaluation: which index is best?

Measured 2026-12-03 on the **validation split**. The settings were chosen here; the test split was then evaluated
once with them (see "Test split" at the end and `docs/test_results.md`).

## Setup

| | |
|---|---|
| database | 8,929 window embeddings of the 1,507 reference recordings (Perch 2.0, 1536-d, L2-normalized) |
| queries | 2,950 windows of the 501 validation recordings |
| distance | Euclidean on unit vectors (a metric, ranks like cosine) |
| ground truth | exact kNN by `SequentialScan`; species labels are **not** used for index quality |
| quality | recall@k = share of the exact k nearest windows that the index returns, k = 10 and k = 200 (200 is what the engine uses for mean aggregation) |
| cost | distance computations per query window (main measure, machine independent), median single-query time, time per query in one batch of 2,950; build time and memory |
| threads | everything single-threaded (OpenMP, OpenBLAS, FAISS), so times are comparable |
| machine | Intel i5-7300HQ (4 cores, used single-threaded), faiss-cpu 1.16 |

Indexes (registry names): `sequential` (our exact scan), `faiss_flat` (FAISS exact scan), `faiss_hnsw`
(graph, M ∈ {16, 32}, ef_construction 200, ef_search ∈ {10 … 800}), `faiss_ivf` (k-means cells, nlist = round(√N) = 94,
nprobe ∈ {1 … 64}).

Reproduce:

```bash
.venv/bin/python scripts/evaluate_indexes.py     # ~5 min -> results/indexes_val.csv, indexes_val_retrieval.csv, recall_vs_*_val.png
.venv/bin/python scripts/rank_indexes.py         # rankings -> results/indexes_val_ranking.csv, indexes_val_pareto.csv
.venv/bin/python scripts/rank_indexes.py --targets 0.95 --cost time_batch_ms_per_query   # other criteria
```

The distance counts are deterministic and identical to the run of 2026-12-01; times vary by up to ~10% between runs.

## "Best" needs a criterion

No index is best on every measure, and each index is really a family of settings (HNSW at ef = 10 and at
ef = 800 are far apart). The rankings below therefore fix a criterion first:

1. **fixed quality**: the cheapest measured setting of each index that reaches a recall target, ranked by cost;
2. **Pareto front**: settings that no other setting beats on both recall and cost;
3. **recording level**: what the index does to species retrieval (mAP, species top-1).

## 1. Ranking at a recall target (cost = distance computations)

The engine's operating point is k = 200; the provisional rule is recall@200 ≥ 0.95.

**recall@200 ≥ 0.95**

| rank | index | cheapest setting | recall@200 | distances / query | share of scan | single query | batched |
|---|---|---|---|---|---|---|---|
| 1 | HNSW M=16 | ef_search=200 | 0.989 | 1,526 | 0.17 N | 0.66 ms | 0.62 ms |
| 2 | HNSW M=32 | ef_search=200 | 0.993 | 1,815 | 0.20 N | 0.76 ms | 0.72 ms |
| 3 | IVF | nprobe=32 | 0.977 | 3,946 | 0.44 N | 1.47 ms | 1.42 ms |
| 4 | exact (sequential = faiss_flat) | – | 1.000 | 8,929 | 1 N | 2.3 / 3.1 ms | 0.38 / 0.37 ms |

The order is the same for every target tried:

| criterion | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| recall@10 ≥ 0.90 | HNSW-16 ef 10 (0.024 N) | HNSW-32 ef 10 (0.029 N) | IVF nprobe 2 (0.039 N) | exact (1 N) |
| recall@10 ≥ 0.95 | HNSW-16 ef 20 (0.034 N) | HNSW-32 ef 20 (0.040 N) | IVF nprobe 4 (0.067 N) | exact |
| recall@10 ≥ 0.99 | HNSW-16 ef 50 (0.059 N) | HNSW-32 ef 50 (0.070 N) | IVF nprobe 16 (0.230 N) | exact |
| recall@200 ≥ 0.90 | HNSW-16 ef 100 (0.096 N) | HNSW-32 ef 100 (0.114 N) | IVF nprobe 16 (0.230 N) | exact |
| recall@200 ≥ 0.95 | HNSW-16 ef 200 (0.171 N) | HNSW-32 ef 200 (0.203 N) | IVF nprobe 32 (0.442 N) | exact |
| recall@200 ≥ 0.99 | **HNSW-32 ef 200** (0.203 N) | HNSW-16 ef 400 (0.305 N) | IVF nprobe 64 (0.799 N) | exact |

The only swap is at the strictest target: M=16 at ef 200 misses 0.99 by a hair (0.989), so it needs ef 400,
while the denser M=32 graph gets there at ef 200. The sweep is discrete (ef doubles), so "cheapest" means
cheapest *measured*; between grid points the two HNSW variants are practically equal, M=16 slightly cheaper
for the same recall in almost the whole range (see `recall_vs_distances_val.png`).

IVF needs 2–4× more distance computations than HNSW for the same recall once recall@200 should exceed ~0.8.
Its recall grows slowly because neighbours of a query near a cell border sit in many cells; HNSW's
graph walk follows them directly.

## 2. Pareto front (recall vs distance computations)

- **k = 10**: only HNSW settings are on the front (M=16 and M=32 alternate); IVF is dominated everywhere and the
  exact scan is dominated by HNSW ef ≥ 200, which already reaches recall@10 = 1.000 at 0.17 N.
- **k = 200**: at very small budgets (≤ 0.04 N) IVF nprobe 1 and 2 are on the front (recall 0.48 and 0.64,
  beating HNSW ef 10/20), because a few whole cells contain more of the 200 neighbours than a short graph walk
  reaches. These recalls are too low to be useful as kNN. From recall 0.77 up the front is HNSW only, and it
  reaches 1.000 at ef = 800 (0.49 N); the exact scan is the last point.

## 3. Time tells a different story than distance counts

Distance computations are a machine-independent cost; time also includes how the computations are done.

- **Single queries**: same ranking as above (HNSW-16 ef 200: 0.66 ms, IVF nprobe 32: 1.47 ms, scan: 2.3 ms).
  HNSW's saving in time (3.4×) is smaller than in distances (5.9×): a graph hop touches scattered memory,
  while the scan streams the 52 MB matrix sequentially. HNSW at ef 800 computes half as many distances as the
  scan but takes about as long (2.19 vs 2.25 ms).
- **All 2,950 queries in one batch**: the exact scan becomes a single matrix product (BLAS) and costs
  0.38 ms per query, faster than every setting with recall@200 ≥ 0.95 (HNSW 0.62 ms, IVF 1.42 ms). Ranked by
  batch time, the order at recall@200 ≥ 0.95 is **exact > HNSW-16 > HNSW-32 > IVF**. FAISS's HNSW and IVF
  do not gain from batching (one graph walk / list scan per query).
- **In the engine** (one recording = about 6 windows per batch, mean aggregation): sequential 10.0 ms,
  HNSW-16 ef 200 4.3 ms, IVF nprobe 32 9.1 ms per query recording. Small batches do not amortise the scan, so
  HNSW wins here. For **pooled** aggregation (one vector, 1,507 recordings) the scan takes 0.63 ms and HNSW
  0.76 ms: at that size an index does not pay off in time at all.

So at N ≈ 9k the time ranking depends on the batch size; in the app's regime (one recording at a time) it
matches the distance ranking. Indexes pay off more as N grows (the hop-2.5 scaling experiment, ~30k windows,
is still open).

## 4. Worst queries, result counts, build cost, memory

| setting | mean recall@200 | worst query | build | memory |
|---|---|---|---|---|
| HNSW M=16 ef 200 | 0.989 | 0.805 | 6.2 s | 53.5 MiB |
| HNSW M=32 ef 200 | 0.993 | 0.865 | 6.7 s | 54.6 MiB |
| IVF nprobe 32 | 0.977 | 0.640 | 0.5 s | 52.9 MiB |
| IVF nprobe 64 | 0.997 | 0.885 | 0.5 s | 52.9 MiB |
| exact | 1.000 | 0.995 | 0 s | 52.3 MiB |

- IVF has a heavier tail: at a similar mean recall a few queries lose over a third of their neighbours (a query near
  many cell borders). HNSW's worst case is better.
- At low settings, approximate indexes return **fewer than k** results (HNSW ef 10: 153 of 200 on average,
  IVF nprobe 1: 125), which recall counts as misses. With ef_search ≥ k this does not happen.
- At k = 10 several low settings have a worst-case recall of 0 (IVF nprobe ≤ 4, HNSW M=16 ef 10, HNSW M=32 ef ≤ 50): single
  queries whose neighbourhood the search does not reach at all.
- Memory is dominated by the vectors (52.3 MiB) in every index; the HNSW graph adds 1.2 / 2.3 MiB (M = 16 / 32),
  IVF only its 94 centroids. HNSW builds 12× slower than IVF (6 s vs 0.5 s), which is irrelevant here (built
  once, cached in the app) but would matter for a frequently changing collection.

## 5. Recording level: effect on species retrieval

`results/indexes_val_retrieval.csv`: 501 validation recordings as queries against the reference recordings,
k_windows = 200, vote m = 10, at most 100 results. mAP and top-1 use the species labels, so they carry the
caveat that Perch was trained largely on xeno-canto and the absolute values are likely inflated.

| index | mean agg. mAP | top-1 | distances / query | ms | pooled mAP | top-1 | distances | ms |
|---|---|---|---|---|---|---|---|---|
| exact (sequential) | 0.753 | 0.946 | 52,576 | 10.0 | 0.767 | 0.938 | 1,507 | 0.63 |
| HNSW M=16 ef 200 | 0.753 | 0.946 | 8,985 | 4.3 | 0.767 | 0.938 | 1,054 | 0.76 |
| HNSW M=32 ef 200 | 0.753 | 0.946 | 10,689 | 4.9 | 0.767 | 0.938 | 1,117 | 0.79 |
| HNSW M=32 ef 400 | 0.753 | 0.946 | 18,670 | 8.5 | 0.767 | 0.938 | 1,383 | 1.03 |
| IVF nprobe 32 | 0.756 | 0.946 | 23,236 | 9.1 | 0.767 | 0.938 | 1,400 | 0.81 |
| IVF nprobe 8 | 0.773 | 0.948 | 6,448 | 3.1 | 0.776 | 0.936 | 556 | 0.50 |
| IVF nprobe 2 | **0.775** | 0.940 | 2,031 | 1.3 | **0.809** | 0.938 | 168 | 0.33 |

- **HNSW is retrieval-neutral**: with ef 200 its mAP and species accuracy equal exact search to three decimals,
  at 17% of the distance computations (mean aggregation). The 1.1% of missed window neighbours sit at the tail
  of the k = 200 lists, where they no longer change the recording ranking.
- **IVF with few probes is *better* than exact search on mAP** (pooled: +0.042 at nprobe 2, with 9× fewer
  distances), while species top-1 stays about the same (mean aggregation at nprobe 2: −0.006). This is not a
  bug (checked 2026-12-01: the IVF ranking is an order-preserving subsequence of the exact ranking in all 501
  queries). The k-means cells correlate with species, so probing only the nearest cells drops non-relevant
  recordings from the list (cluster hypothesis): down to the depth IVF reaches, it keeps 92% of the relevant
  recordings but only 14% of the non-relevant ones. As nprobe grows, the mAP converges to the exact value.

So **index quality and retrieval quality rank IVF differently**: as a kNN approximation IVF is the worst of
the three, as a species retriever at small nprobe it is the best measured. This gain is a property of the
data, not of the index, and was found by looking at validation results; the test split later confirmed that it
holds on unseen queries (`docs/test_results.md`).

## Conclusion: ordering from best to worst

**As an approximation of exact kNN** (what an index is supposed to do; criterion recall@200 ≥ 0.95, cost in
distance computations, the app's single-recording regime):

1. **HNSW, M=16, ef_search=200**: recall@200 0.989 at 17% of a scan; 2.3–3.4× faster than the scan per query;
   identical mAP and species accuracy to exact search. Best overall.
2. **HNSW, M=32, ef_search=200**: very close second; slightly more distances but higher recall and a better
   worst case. Best if the target is recall@200 ≥ 0.99.
3. **IVF, nprobe=32**: needs 2.6× the distances of HNSW for lower mean recall and a much worse tail; only its
   build is faster.
4. **Exact scan** (`sequential`, `faiss_flat`): recall 1 at full cost. It stays the ground truth, and it is the
   fastest choice when thousands of queries come in one batch or the collection is small (pooled vectors).

**As a species retriever** (mAP on validation): IVF with small nprobe (2–8) > exact = HNSW. This reverses the
order for IVF (confirmed on test).

The registry defaults (HNSW M=16 ef_search=200, IVF nprobe=32) are confirmed by this run as the
cheapest settings that reach recall@200 ≥ 0.95.

## Caveats

- **Validation only.** All numbers here informed decisions, so they are optimistic. In particular the IVF mAP
  gain and the choice "cheapest setting just above 0.95" were selection effects to verify on test; both held (`docs/test_results.md`).
- **Small collection.** N = 8,929 windows (1,507 for pooled). At this size the exact scan is cheap
  (2.3 ms, 0.4 ms batched), so absolute savings are small; distance-count ratios are more informative than times.
  Savings should grow with N (not measured yet).
- **Discrete parameter grid**: ef and nprobe double between points; settings between them were not measured.
- **Single run, single machine**, single-threaded; times are medians over 2,950 queries, but not repeated.
- **FAISS cost accounting**: HNSW distances = `hnsw_stats.ndis` + 1, IVF = `indexIVF_stats.ndis` + nlist
  (centroids), flat = N; build distances are not available from FAISS.

## Test split

Evaluated once on 2026-12-03 (`evaluate_indexes.py --split test --final`, `rank_indexes.py --split test --final`);
results in `docs/test_results.md`. The ranking is the same as on validation (HNSW M=16 > HNSW M=32 > IVF > exact at
recall@200 ≥ 0.95), HNSW again matches the exact-search mAP, and the IVF mAP gain at small nprobe also holds on test.
