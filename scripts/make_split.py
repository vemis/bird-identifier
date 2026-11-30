"""Create the reference / val / test split of the embedded recordings (once).

Usage:
    .venv/bin/python scripts/make_split.py            # writes datasets/splits/split.json
    .venv/bin/python scripts/make_split.py --force    # overwrite (invalidates earlier results!)

Recordists are kept on one side across all species; see birdid.data.split.
"""

import argparse

from birdid import config
from birdid.data.metadata import load_metadata
from birdid.data.split import DEFAULT_PATH, SIDES, make_split
from birdid.embedding.store import EmbeddingStore, StorePaths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = p.parse_args()
    if DEFAULT_PATH.exists() and not args.force:
        raise SystemExit(f"{DEFAULT_PATH} exists; changing the split invalidates earlier results (--force)")

    md = load_metadata()
    store = EmbeddingStore.load(StorePaths.for_name(config.embeddings_name()))
    split = make_split(store.rec_ids, md, seed=args.seed, excluded=store.manifest["recordings_without_windows"])
    split.save(DEFAULT_PATH, metadata=md, force=args.force)

    counts, targets = split.counts(md), split.targets(md)
    print(f"Wrote {DEFAULT_PATH} (seed {args.seed}); excluded (no windows): {split.excluded}")
    for side in SIDES:
        dev = counts[side] - targets[side]
        recordists = md.loc[split.ids(side), "recordist"].nunique()
        print(f"  {side:9s} {len(split.ids(side)):5d} recordings, {recordists} recordists,"
              f" per species {counts[side].min()}-{counts[side].max()} (target {targets[side].min():g}-"
              f"{targets[side].max():g}, max deviation {abs(dev).max():.1f})")
    worst = (counts - targets).abs().max(axis=1).sort_values(ascending=False).head(5)
    print("  largest deviations:", ", ".join(f"{s} {v:.1f}" for s, v in worst.items()))


if __name__ == "__main__":
    main()
