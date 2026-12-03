# Final results on the test split

Run once on 2026-12-03, after all parameters were fixed on the validation split (no further tuning phase; the
settings below are the ones the project ends with). Do not re-run these commands with changed settings: the test
numbers are only unbiased while nothing is chosen on them.

```bash
.venv/bin/python scripts/evaluate_retrieval.py --split test --final       # all aggregations, exact scan
.venv/bin/python scripts/evaluate_indexes.py --split test --final         # index sweep + mAP per index
.venv/bin/python scripts/rank_indexes.py --split test --final             # rankings
```

Outputs in `results/` (local only): `retrieval_test_summary.json`, `retrieval_test_<aggregation>.csv` (per
query), `_species.csv`, `_confusion.csv`, `pr_test.png`, `indexes_test.csv`, `indexes_test_retrieval.csv`,
`indexes_test_ranking.csv`, `indexes_test_pareto.csv`, `recall_vs_distances_test.png`, `recall_vs_time_test.png`.

## Setup

| | |
|---|---|
| queries | 491 test recordings (2,950 windows, 144 recordists), none of whose recordists appear in the reference set |
| database | 1,507 reference recordings (8,929 windows); the validation recordings are not added |
| relevance | same main species label as the query (background species ignored); R ≈ 30 relevant recordings per query |
| fixed settings | k_windows = 200 (mean, hausdorff), vote over the top m = 10 recordings, at most 100 results per query; retrieval quality with the exact scan; index defaults HNSW M=16 ef_search=200, IVF nlist=√N nprobe=32 |
| baseline | random ranking: mAP ≈ 0.020, species top-1 ≈ 0.020 (50 species) |

**Caveat.** Perch 2.0 was trained largely on xeno-canto, so most of these recordings were probably heard by the
model during training. The absolute mAP and species accuracy are therefore likely inflated; the comparisons
between aggregations and indexes, and the index measurements against exact search, are not affected by this.

## 1. Retrieval quality per aggregation (exact search)

| aggregation | mAP [95% CI] | P@1 | P@5 | P@10 | R-prec | MRR | species top-1 | top-3 | distances / query |
|---|---|---|---|---|---|---|---|---|---|
| mean, k=200 | 0.739 [0.717, 0.760] | 0.923 | 0.899 | 0.875 | 0.705 | 0.943 | **0.933** | 0.969 | 53,647 |
| hausdorff, k=200 | 0.655 [0.628, 0.681] | 0.841 | 0.819 | 0.785 | 0.633 | 0.882 | 0.866 | 0.929 | 53,647 |
| pooled | **0.756** [0.734, 0.777] | 0.914 | **0.905** | **0.887** | **0.718** | 0.940 | 0.927 | **0.971** | **1,507** |

CI: percentile bootstrap over the 491 queries (10,000 resamples).

Validation, for comparison (the numbers the settings were chosen on):

| aggregation | mAP | P@1 | P@10 | R-prec | species top-1 | top-3 |
|---|---|---|---|---|---|---|
| mean, k=200 | 0.753 | 0.932 | 0.894 | 0.719 | 0.946 | 0.974 |
| hausdorff, k=200 | 0.623 | 0.822 | 0.756 | 0.612 | 0.852 | 0.918 |
| pooled | 0.767 | 0.932 | 0.899 | 0.727 | 0.938 | 0.974 |

Findings:

- **Test confirms validation.** mean and pooled lose 0.01–0.02 in mAP and about 0.01 in species top-1 from
  validation to test, the expected small optimism of numbers that were looked at while choosing. Hausdorff
  is slightly better on test (0.655 vs 0.623), within the variation of two different query sets.
- **The ordering of aggregations is the same on both splits**: pooled ≥ mean ≫ hausdorff for ranking quality.
  Paired differences on test (bootstrap 95% CI): pooled − mean mAP **+0.017 [+0.011, +0.023]**, significant;
  species top-1 −0.006 [−0.022, +0.010], not significant. mean − hausdorff mAP +0.083 [+0.066, +0.102] and top-1
  +0.067 [+0.043, +0.094], both significant (validation: +0.130 and +0.094).
- **Pooled is the best trade-off**: the best mAP, P@10 and R-precision at 1,507 distance computations per query,
  about 36× fewer than mean aggregation (which compares each of the ~6 query windows with all 8,929 windows),
  and the same species accuracy within noise.
- **Hausdorff is clearly worst**: the max over query windows lets a single noisy or silent-ish window decide.
- **Precision is high at the top, recall is limited.** About 9 of the first 10 results have the right species,
  but R-precision is ~0.71: roughly 30% of a species' recordings are not within its first R results
  (11-point PR, pooled: precision 0.95 at recall 0, 0.85 at recall 0.5, 0.48 at recall 0.9).
- **Short queries are weaker.** The 36 one-window test queries (5–10 s audio) have mAP 0.59 with mean
  aggregation, against 0.77 for queries with ≥ 6 windows (validation: 0.73 vs 0.77).

Per species (test, mean aggregation; 8–10 queries each, so single species are noisy): weakest Coccothraustes
coccothraustes (AP 0.44), Turdus viscivorus 0.48, Dendrocopos major 0.55, Curruca curruca 0.55, Passer montanus
0.59; best Emberiza citrinella 0.96, Carduelis carduelis 0.96, Corvus cornix 0.94. Species top-1 errors: 33 of
491; the only repeated confusion is Passer montanus → Passer domesticus (2), the same pair as on validation.

## 2. Indexes on test (against exact search)

Same sweep as on validation (`docs/index_evaluation.md`), 2,950 test windows against 8,929 reference windows,
single-threaded.

| setting | recall@10 | recall@200 | worst query @200 | distances / window | share of scan | single query |
|---|---|---|---|---|---|---|
| exact (sequential) | 1 | 1 | 1 | 8,929 | 1 | 2.6 ms |
| **HNSW M=16 ef 200** (default) | 1.000 | **0.990** | 0.805 | **1,513** | **0.17** | 0.9 ms |
| HNSW M=32 ef 200 | 1.000 | 0.994 | 0.750 | 1,799 | 0.20 | 0.8 ms |
| IVF nprobe 32 (default) | 0.998 | 0.978 | 0.595 | 3,951 | 0.44 | 1.6 ms |
| IVF nprobe 64 | 1.000 | 0.997 | 0.855 | 7,147 | 0.80 | 2.8 ms |

- **The index ranking is the same as on validation**: at recall@200 ≥ 0.95, by distance computations,
  HNSW M=16 > HNSW M=32 > IVF > exact scan; recall and distance counts differ from validation by at most
  0.01 and 1%. The only change: HNSW M=16 ef 200 now reaches 0.990, so it also wins at the stricter
  recall@200 ≥ 0.99 target (on validation it was 0.989 and M=32 won there).
- **Single-query times on test are up to ~35% higher** than in the validation run for the same distance counts
  (e.g. HNSW M=16 ef 200: 0.89 vs 0.66 ms), so M=16 even comes out slower than M=32 (0.79 ms) despite fewer
  distance computations. That is run-to-run machine noise, which is why distance computations are the primary
  cost measure.
- IVF again has the heavier tail (worst query 0.60 of its 200 neighbours at nprobe 32, HNSW 0.75–0.81).

## 3. Indexes inside the engine (species retrieval)

| index | mean agg. mAP | top-1 | distances | pooled mAP | top-1 | distances |
|---|---|---|---|---|---|---|
| exact (sequential) | 0.739 | 0.933 | 53,647 | 0.756 | 0.927 | 1,507 |
| HNSW M=16 ef 200 | 0.739 | 0.933 | 9,093 | 0.756 | 0.927 | 1,045 |
| HNSW M=32 ef 200 | 0.739 | 0.933 | 10,806 | 0.756 | 0.927 | 1,109 |
| HNSW M=32 ef 400 | 0.739 | 0.933 | 18,882 | 0.756 | 0.927 | 1,379 |
| IVF nprobe 32 | 0.742 | 0.931 | 23,737 | 0.756 | 0.927 | 1,400 |
| IVF nprobe 8 | 0.756 | 0.933 | 6,543 | 0.764 | 0.927 | 554 |
| IVF nprobe 2 | **0.771** | 0.933 | 2,064 | **0.790** | 0.921 | 166 |

- **HNSW is retrieval-neutral on test as well**: identical mAP and species top-1 to exact search, with 17% of
  its distance computations for mean aggregation.
- **The IVF cluster effect holds on unseen queries.** With nprobe 2, mAP is +0.032 (mean) and +0.034 (pooled)
  above exact search (validation: +0.022 and +0.042) at 4% / 11% of the distance computations; species top-1 is
  unchanged (mean) or 0.006 lower (pooled). Probing only the nearest k-means cells acts as a species filter
  (cluster hypothesis): it removes more non-relevant than relevant recordings from the ranking. This was found on
  validation, and the test split confirms it is a property of the data, not an artefact of the validation queries.
  It is still an approximate search: as a kNN approximation IVF nprobe 2 has recall@200 of only 0.64.

## Summary for presentation

- Content-based retrieval with frozen Perch 2.0 embeddings, L2 distance on 5 s windows, works well on held-out
  recordists: **pooled mAP 0.756, P@10 0.887, species top-1 0.927 / top-3 0.971** (mean aggregation: mAP 0.739,
  top-1 0.933), against 0.020 for a random ranking, with the training-data caveat above.
- **Aggregation**: pooled ≥ mean ≫ hausdorff; pooled is also ~36× cheaper.
- **Indexes**: HNSW M=16 ef_search=200 reproduces exact retrieval exactly at 17% of the distance computations;
  IVF needs about 2.6× as many for lower recall; ranking HNSW-16 > HNSW-32 > IVF > exact scan holds on both splits.
- **Side finding**: IVF with few probed cells improves mAP over exact search (cluster hypothesis), confirmed on test.
- All validation → test differences are small (≤ 0.02 mAP, ≤ 0.01 top-1, ≤ 0.01 recall), so the choices made on
  validation generalise.
