"""Run one query recording through the search engine and show the result.

Usage:
    .venv/bin/python scripts/query.py --list                              # query recordings of the val split
    .venv/bin/python scripts/query.py --list "Turdus merula"              # ... of one species
    .venv/bin/python scripts/query.py --id XC1090502                      # a specific recording
    .venv/bin/python scripts/query.py --species "Parus major"             # a random recording of a species
    .venv/bin/python scripts/query.py                                     # a random recording
    .venv/bin/python scripts/query.py --id 1090502 --index faiss_hnsw --index-param ef_search=50 --compare-exact
    .venv/bin/python scripts/query.py --aggregation pooled --index faiss_ivf --index-param nprobe=2 --top 20

The query is a recording's stored window embeddings (no model needed); it is searched against the
reference split. The default split is val: the test split is reserved for the final evaluation
(Phase 9), so looking at test results is allowed with --split test but invites tuning on them.
"""

import argparse
import sys

import numpy as np

from birdid import config
from birdid.data.metadata import attribution, load_metadata
from birdid.data.split import Split
from birdid.embedding.store import EmbeddingStore, StorePaths
from birdid.engine import AGGREGATIONS, SearchEngine
from birdid.evaluation import metrics
from birdid.search.registry import INDEXES, check_params, describe_indexes, list_indexes, make_index


def parse_id(text: str) -> int:
    return int(text.upper().removeprefix("XC"))


def parse_param(text: str):
    key, _, value = text.partition("=")
    if not value:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    for convert in (int, float):
        try:
            return key, convert(value)
        except ValueError:
            pass
    return key, None if value == "None" else value


def fmt_time(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def list_queries(md, queries: EmbeddingStore, species: str | None) -> None:
    rows = md.loc[queries.rec_ids, ["species", "en", "recordist", "q"]].assign(
        windows=[len(queries.windows_of(i)) for i in queries.rec_ids])
    if species:
        rows = rows[rows["species"].str.lower() == species.lower()]
        if rows.empty:
            sys.exit(f"no query recordings of {species!r} in this split")
    for xc_id, r in rows.sort_values(["species", "recordist"]).iterrows():
        print(f"XC{xc_id:<8d} {r['species']:30s} {r['en']:28s} {r['windows']:2d} windows  q{r['q']}  {r['recordist']}")
    print(f"{len(rows)} recordings")


def best_window_match(result, store: EmbeddingStore, rec_row: int):
    """(query window, reference window row, distance) of the closest hit on this recording."""
    best = None
    for w, (ids, dists) in enumerate(zip(result.window_ids, result.window_dists)):
        for i, d in zip(ids, dists):
            if i >= 0 and store.window_rec[i] == rec_row and (best is None or d < best[2]):
                best = (w, int(i), float(d))
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="indexes and their parameters (--index NAME --index-param KEY=VALUE):\n"
                                       + describe_indexes())
    choose = p.add_mutually_exclusive_group()
    choose.add_argument("--id", type=parse_id, help="query recording, e.g. XC1090502 or 1090502")
    choose.add_argument("--species", help="pick a random query recording of this species")
    choose.add_argument("--list", nargs="?", const="", metavar="SPECIES", help="list query recordings and exit")
    p.add_argument("--split", choices=("val", "test"), default="val", help="where queries come from")
    p.add_argument("--seed", type=int, help="seed for the random pick (default: a new one each run)")
    p.add_argument("--index", choices=list_indexes(), default="sequential")
    p.add_argument("--index-param", type=parse_param, action="append", default=[], metavar="KEY=VALUE",
                   help="override an index parameter, e.g. ef_search=50 (repeatable; valid ones listed below)")
    p.add_argument("--aggregation", choices=AGGREGATIONS, default="mean")
    p.add_argument("--k-windows", type=int, default=200)
    p.add_argument("--vote-m", type=int, default=10)
    p.add_argument("--top", type=int, default=10, help="results to show (default: %(default)s)")
    p.add_argument("--compare-exact", action="store_true", help="also run the sequential scan and compare")
    args = p.parse_args()
    index_params = dict(args.index_param)
    try:
        check_params(args.index, index_params)
    except ValueError as e:
        p.error(str(e))

    md = load_metadata()
    split = Split.load()
    store = EmbeddingStore.load(StorePaths.for_name(config.embeddings_name()))
    queries = store.subset(split.ids(args.split))
    if args.split == "test":
        print("Note: the test split is reserved for the final evaluation (Phase 9); do not tune on what you see.\n")

    if args.list is not None:
        list_queries(md, queries, args.list or None)
        return

    rng = np.random.default_rng(args.seed)
    if args.id is not None:
        if args.id not in set(queries.rec_ids.tolist()):
            side = split.assignment.get(args.id, "not in the dataset (or without windows)")
            sys.exit(f"XC{args.id} is not a {args.split} recording (it is: {side})")
        xc_id = args.id
    else:
        pool = queries.rec_ids
        if args.species:
            pool = pool[md.loc[pool, "species"].str.lower().to_numpy() == args.species.lower()]
            if len(pool) == 0:
                sys.exit(f"no {args.split} recordings of {args.species!r}; see --list")
        xc_id = int(rng.choice(pool))

    q = md.loc[xc_id]
    windows = queries.windows_of(xc_id)
    print(f"Query  XC{xc_id}  {q['species']} ({q['en']}, {q['type']})  {len(windows)} windows of 5 s")
    print(f"       {attribution(md, xc_id)}; {q['cnt']}, {q['date']}")

    reference = store.subset(split.ids("reference"))
    index = make_index(args.index, **index_params)
    engine = SearchEngine(reference, index, md, aggregation=args.aggregation, k_windows=args.k_windows,
                          vote_m=args.vote_m)
    used = engine.pooled_index if args.aggregation == "pooled" else engine.index
    print(f"Index  {used!r}: {INDEXES[args.index].description}")
    print(f"       built over {used.n} {'pooled recordings' if args.aggregation == 'pooled' else 'reference windows'}"
          f" in {used.build_time_s:.2f} s; aggregation {args.aggregation}"
          + (f", k_windows {args.k_windows}" if args.aggregation != "pooled" else ""))

    result = engine.search_vectors(queries.vectors[windows])
    print(f"\nSpecies vote (top {args.vote_m} recordings, weight 1/rank):")
    for sp, share in result.species[:5]:
        mark = "  <- correct" if sp == q["species"] else ""
        print(f"  {share:5.1%}  {sp}{mark}")

    print(f"\nTop {min(args.top, len(result.rec_ids))} of {len(result.rec_ids)} ranked recordings"
          " (score = aggregated distance, lower is closer; + = same species as the query):")
    rec_row = {int(r): i for i, r in enumerate(reference.rec_ids)}
    for rank, (rid, score) in enumerate(zip(result.rec_ids[:args.top], result.scores), 1):
        r = md.loc[rid]
        line = (f"  {rank:3d}. {score:.4f}  {'+' if r['species'] == q['species'] else ' '} XC{rid:<8d}"
                f" {r['species']:28s} {r['recordist'][:22]:22s}")
        if result.window_ids is not None:
            match = best_window_match(result, reference, rec_row[int(rid)])
            if match:
                w, ref_row, d = match
                qs, rs = queries.window_start_s[windows[w]], reference.window_start_s[ref_row]
                line += f"  best: query {fmt_time(qs)} ~ ref {fmt_time(rs)} (d {d:.3f})"
        print(line)

    rel = md.loc[result.rec_ids, "species"].to_numpy() == q["species"]
    n_relevant = int((md.loc[reference.rec_ids, "species"] == q["species"]).sum())
    print(f"\nThis query: AP {metrics.average_precision(rel, n_relevant):.3f}, P@10"
          f" {metrics.precision_at_k(rel, 10):.2f}, R-precision {metrics.r_precision(rel, n_relevant):.2f}"
          f" (R = {n_relevant} {q['species']} recordings in the reference set)")
    n_scan = used.n * (1 if args.aggregation == "pooled" else len(windows))
    print(f"Cost:      {result.stats.distance_computations:,} distance computations"
          f" ({result.stats.distance_computations / n_scan:.1%} of a sequential scan's {n_scan:,}),"
          f" {result.stats.time_s * 1e3:.2f} ms index time" + (f", extra {result.stats.extra}" if result.stats.extra else ""))

    if args.compare_exact and args.index != "sequential":
        exact = SearchEngine(reference, make_index("sequential"), md, aggregation=args.aggregation,
                             k_windows=args.k_windows, vote_m=args.vote_m).search_vectors(queries.vectors[windows])
        k = min(args.top, len(exact.rec_ids))
        overlap = len(set(exact.rec_ids[:k].tolist()) & set(result.rec_ids[:k].tolist())) / k
        rel_e = md.loc[exact.rec_ids, "species"].to_numpy() == q["species"]
        print(f"\nExact search: top-{k} recordings overlap {overlap:.0%}, AP"
              f" {metrics.average_precision(rel_e, n_relevant):.3f}, predicted {exact.predicted_species},"
              f" {exact.stats.distance_computations:,} distances, {exact.stats.time_s * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
