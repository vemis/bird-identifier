"""Reference numbers for the exact search (Phase 4 compares indexes against these).

Usage:
    .venv/bin/python experiments/sequential_baseline.py [--queries 500] [--k 10]

Reports time and distance computations per query for SequentialScan.knn (one window) and
knn_batch, the brute-force time over all windows, whether every window finds itself first,
and near-duplicate windows (distance < 1e-2 to a window of another recording).
"""

import argparse
import time

import numpy as np

from birdid import config
from birdid.data.metadata import load_metadata
from birdid.embedding.store import EmbeddingStore, StorePaths
from birdid.search.sequential import SequentialScan

p = argparse.ArgumentParser()
p.add_argument("--queries", type=int, default=500)
p.add_argument("--k", type=int, default=10)
args = p.parse_args()

store = EmbeddingStore.load(StorePaths.for_name("perch_v2"))
scan = SequentialScan()
scan.build(store.vectors)
n = store.n_windows
print(f"SequentialScan over {n} windows x {store.vectors.shape[1]} dims, k={args.k};"
      f" build {scan.build_time_s * 1e3:.2f} ms, {scan.build_stats.distance_computations} distances")

rng = np.random.default_rng(config.SEED)
sample = rng.choice(n, args.queries, replace=False)
queries = store.vectors[sample]

for _ in range(20):  # warm-up (BLAS threads, caches)
    scan.knn(queries[0], args.k)
times, counts = [], []
for q in queries:
    _, _, stats = scan.knn(q, args.k)
    times.append(stats.time_s)
    counts.append(stats.distance_computations)
times = np.array(times) * 1e3
print(f"\nknn (one window): median {np.median(times):.2f} ms, p95 {np.percentile(times, 95):.2f} ms,"
      f" distance computations {set(counts)} per query")

for q_per_batch in (6, 64, len(queries)):
    t = time.perf_counter()
    for s in range(0, len(queries), q_per_batch):
        _, _, stats = scan.knn_batch(queries[s:s + q_per_batch], args.k)
    per_query = (time.perf_counter() - t) / len(queries) * 1e3
    print(f"knn_batch of {q_per_batch:3d} windows: {per_query:.2f} ms per window"
          f" ({stats.distance_computations // len(queries[s:s + q_per_batch])} distances each)")

t = time.perf_counter()
ids, dists, stats = scan.knn_batch(store.vectors, 2)
total = time.perf_counter() - t
print(f"\nall {n} windows as queries: {total:.1f} s, {stats.distance_computations:,} distance computations")
self_first = ids[:, 0] == np.arange(n)
print(f"every window finds itself first: {self_first.all()} ({(~self_first).sum()} exceptions);"
      f" self-distance max {dists[self_first, 0].max():.1e}")

# Near-duplicates: nearest *other* window is (almost) identical.
other = np.where(self_first, ids[:, 1], ids[:, 0])
other_d = np.where(self_first, dists[:, 1], dists[:, 0])
dup = np.flatnonzero(other_d < 1e-2)
md = load_metadata()
rec = store.window_rec_ids
cross = [(rec[i], rec[other[i]]) for i in dup if rec[i] != rec[other[i]]]
pairs = sorted({tuple(sorted(map(int, pr))) for pr in cross})
print(f"windows with a near-identical other window (d < 1e-2): {len(dup)},"
      f" {len(dup) - len(cross)} within one recording, {len(pairs)} recording pairs across recordings")
for a, b in pairs[:20]:
    print(f"   XC{a} ({md.loc[a, 'species']}, {md.loc[a, 'recordist']})"
          f" ~ XC{b} ({md.loc[b, 'species']}, {md.loc[b, 'recordist']})")
