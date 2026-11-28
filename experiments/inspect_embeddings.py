"""Sanity checks on datasets/embeddings/perch_v2.* (no index, no search engine).

Usage:
    .venv/bin/python experiments/inspect_embeddings.py [--hop 5.0]

1. every vector is unit length and finite;
2. windows per recording match floor(duration / hop) from the metadata length (rounded to 1 s);
3. neighbouring windows of one recording are more similar than random pairs;
4. leave-one-recording-out 1-NN species accuracy (brute force), a preview of Phase 3 —
   also with all windows of the same recordist excluded, as the Phase 3 split will do.
"""

import argparse
import time

import numpy as np

from birdid import config
from birdid.data.metadata import load_metadata
from birdid.embedding.store import EmbeddingStore, StorePaths

p = argparse.ArgumentParser()
p.add_argument("--hop", type=float, default=config.HOP_S)
args = p.parse_args()

paths = StorePaths.for_name(config.embeddings_name(args.hop))
store = EmbeddingStore.load(paths, hop_s=args.hop)
md = load_metadata()
m = store.manifest
print(f"{paths.vectors.name}: {store.n_recordings} recordings, {store.n_windows} windows, complete={m['complete']},"
      f" silent dropped {m['n_silent_windows']}, failed {len(m['failed'])}, no windows {m['recordings_without_windows']}")

# 1. Norms
norms = np.linalg.norm(store.vectors, axis=1)
finite = np.isfinite(store.vectors).all()
print(f"\n1. finite={finite}, |norm - 1| max {np.abs(norms - 1).max():.2e}"
      f" -> {'OK' if finite and np.allclose(norms, 1, atol=1e-5) else 'FAIL'}")
print(f"   raw norms: min {store.raw_norm.min():.2f}, median {np.median(store.raw_norm):.2f},"
      f" max {store.raw_norm.max():.2f}")

# 2. Window counts vs metadata length
length_s = md.loc[store.rec_ids, "length"].map(lambda s: sum(int(x) * 60**i for i, x in enumerate(s.split(":")[::-1])))
expected = np.maximum(1, 1 + np.floor((length_s.to_numpy() - config.WINDOW_S) / args.hop)).astype(int)
actual = np.bincount(store.window_rec, minlength=store.n_recordings)
diff = actual - expected
print(f"\n2. windows per recording: {actual.min()}-{actual.max()} (median {np.median(actual):.0f});"
      f" vs metadata length: exact {np.mean(diff == 0):.1%}, off by 1 {np.mean(np.abs(diff) == 1):.1%},"
      f" more {np.sum(np.abs(diff) > 1)} -> {'OK' if np.all(np.abs(diff) <= 1) else 'CHECK'}")
for i in np.flatnonzero(np.abs(diff) > 1)[:10]:
    print(f"   XC{store.rec_ids[i]}: {actual[i]} windows, metadata length {length_s.iloc[i]} s")

# 3. Similarities (cosine = dot product of unit vectors)
v = store.vectors
same_rec_next = np.flatnonzero(store.window_rec[1:] == store.window_rec[:-1])
rng = np.random.default_rng(config.SEED)
a, b = rng.integers(0, len(v), 20_000), rng.integers(0, len(v), 20_000)
species = md.loc[store.window_rec_ids, "species"].to_numpy()
diff_rec = store.window_rec[a] != store.window_rec[b]
same_sp = diff_rec & (species[a] == species[b])
cos = lambda i, j: np.sum(v[i] * v[j], axis=1)  # noqa: E731
c_next, c_rand = cos(same_rec_next, same_rec_next + 1), cos(a[diff_rec], b[diff_rec])
c_sp = cos(a[same_sp], b[same_sp])
print(f"\n3. mean cosine: neighbouring windows {c_next.mean():.3f}, same species other recording {c_sp.mean():.3f}"
      f" (n={same_sp.sum()}), random pairs {c_rand.mean():.3f} -> {'OK' if c_next.mean() > c_rand.mean() else 'FAIL'}")

# 4. Leave-one-recording-out 1-NN, brute force in chunks
recordist = md.loc[store.window_rec_ids, "recordist"].to_numpy()
rec_codes = np.unique(recordist, return_inverse=True)[1]
t = time.perf_counter()
nn_rec, nn_recordist = np.empty(len(v), int), np.empty(len(v), int)
for s in range(0, len(v), 2048):
    sims = v[s:s + 2048] @ v.T
    sims_rec = sims.copy()
    sims_rec[store.window_rec[s:s + 2048, None] == store.window_rec[None, :]] = -np.inf
    nn_rec[s:s + 2048] = sims_rec.argmax(axis=1)
    sims[rec_codes[s:s + 2048, None] == rec_codes[None, :]] = -np.inf
    nn_recordist[s:s + 2048] = sims.argmax(axis=1)
for name, nn in (("other recordings", nn_rec), ("other recordists", nn_recordist)):
    hit = species[nn] == species
    votes = {}
    for r, sp_guess in zip(store.window_rec, species[nn]):
        votes.setdefault(r, []).append(sp_guess)
    rec_species = md.loc[store.rec_ids, "species"].to_numpy()
    rec_acc = np.mean([max(set(g), key=g.count) == rec_species[r] for r, g in votes.items()])
    print(f"\n4. 1-NN among {name}: window accuracy {hit.mean():.1%}, recording majority vote {rec_acc:.1%}")
print(f"   (brute force over {len(v)} windows: {time.perf_counter() - t:.1f} s; chance = 2%)")
