"""Index quality against exact search: recall@k vs distance computations and time.

Usage:
    .venv/bin/python scripts/evaluate_indexes.py                     # default sweeps, val windows
    .venv/bin/python scripts/evaluate_indexes.py --ef 50 200 800 --nprobe 2 8 32 --no-retrieval
    .venv/bin/python scripts/evaluate_indexes.py --split test --final   # Phase 9 only!

Database: the reference windows (8,929); queries: the windows of the chosen split (default val,
2,950 windows), i.e. the setting the engine uses. Ground truth is SequentialScan (labels are not
used for index quality). Everything runs single-threaded (FAISS OpenMP and OpenBLAS), so times
are comparable.

Writes to results/ (local only), <split> = val or test:
    indexes_<split>.csv                 one row per index, parameter setting and k
    indexes_<split>_retrieval.csv       recording-level mAP / species accuracy with a few settings
    recall_vs_distances_<split>.png     recall@k against distance computations per query (k=10, k=200)
    recall_vs_time_<split>.png          recall@k against single-query time
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"  # before NumPy/FAISS load their thread pools

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from birdid import config
from birdid.data.metadata import load_metadata
from birdid.data.split import Split
from birdid.embedding.store import EmbeddingStore, StorePaths
from birdid.engine import SearchEngine
from birdid.evaluation.retrieval import evaluate_queries
from birdid.search.faiss_indexes import set_single_thread
from birdid.search.registry import check_params, describe_indexes, make_index
from birdid.search.sequential import SequentialScan

# Recording-level check: (index, params) run through the engine with mean and pooled aggregation.
RETRIEVAL_SETTINGS = [
    ("faiss_hnsw", {"M": 32, "ef_search": 200}),
    ("faiss_hnsw", {"M": 32, "ef_search": 400}),
    ("faiss_hnsw", {"M": 16, "ef_search": 200}),
    ("faiss_ivf", {"nprobe": 2}),
    ("faiss_ivf", {"nprobe": 8}),
    ("faiss_ivf", {"nprobe": 32}),
]

# Chart styling (dataviz reference palette, light mode): colour follows the series, fixed order.
SERIES = {"sequential": ("#257de0", "D"), "faiss_hnsw M=16": ("#f47230", "o"),
          "faiss_hnsw M=32": ("#00b894", "s"), "faiss_ivf": ("#f2a600", "^")}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"
# Selective direct labels (the series converge at recall 1, so only unambiguous points are labelled):
# series -> text offset in points per k (the first point of each series is labelled; the low ends are
# ordered differently at k=10 and k=200); the legend and markers carry identity.
POINT_LABELS = {"sequential": {10: (-62, 7), 200: (-62, 7)},
                "faiss_hnsw M=32": {10: (-8, 9), 200: (-6, -16)},
                "faiss_ivf": {10: (7, -13), 200: (-36, 9)}}


def recall(approx_ids: list[np.ndarray], exact_ids: np.ndarray, k: int) -> np.ndarray:
    return np.array([len(set(a[:k].tolist()) & set(e[:k].tolist())) / k for a, e in zip(approx_ids, exact_ids)])


def measure(index, queries, exact_ids, k, n_db):
    """Single-query loop (per-query recall, distances, time) plus one batched call."""
    ids, dist_counts, times, returned = [], [], [], []
    for q in queries:
        i, _, stats = index.knn(q, k)
        ids.append(i)
        dist_counts.append(stats.distance_computations)
        times.append(stats.time_s)
        returned.append(len(i))
    _, _, batch = index.knn_batch(queries, k)
    r = recall(ids, exact_ids, k)
    d = np.array(dist_counts)
    return {
        "k": k, "recall": r.mean(), "recall_min": r.min(), "returned_mean": np.mean(returned),
        "distances_mean": d.mean(), "distances_median": np.median(d), "distances_p95": np.percentile(d, 95),
        "distances_ratio": d.mean() / n_db,
        "time_single_ms_median": np.median(times) * 1e3, "time_single_ms_p95": np.percentile(times, 95) * 1e3,
        "time_batch_ms_per_query": batch.time_s / len(queries) * 1e3,
    }


def series_of(row) -> str:
    return f"faiss_hnsw M={int(row['M'])}" if row["index"] == "faiss_hnsw" else row["index"]


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0, which="both")
    ax.grid(color=GRID, linewidth=0.8, which="major")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_recall(df, x_col, x_label, path, title, ks):
    """Small multiples (one panel per k, one y-axis each); parameter labels only at series ends."""
    fig, axes = plt.subplots(1, len(ks), figsize=(6.0 * len(ks), 4.6), dpi=150)
    for ax, k in zip(np.atleast_1d(axes), ks):
        sub = df[(df["k"] == k) & (df["index"] != "faiss_flat")]
        for series, (color, marker) in SERIES.items():
            s = sub[sub["series"] == series].sort_values(x_col)
            if s.empty:
                continue
            ax.plot(s[x_col], s["recall"], color=color, marker=marker, markersize=6, linewidth=2, label=series)
            if series in POINT_LABELS:
                offsets = POINT_LABELS[series]
                offset = offsets.get(k, next(iter(offsets.values())))
                row = s.iloc[0]
                text = "sequential scan" if series == "sequential" else row["param_label"]
                ax.annotate(text, (row[x_col], row["recall"]), xytext=offset, textcoords="offset points",
                            color=TEXT, fontsize=8)
        style_axes(ax, f"recall@{k} against exact search", x_label, f"recall@{k}")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(min(0.0, sub["recall"].min() - 0.05) if len(sub) else 0, 1.03)
        ax.legend(frameon=False, labelcolor=TEXT, loc="lower right", fontsize=8)
    fig.suptitle(title + "\npoints left to right: HNSW ef_search = " + ", ".join(map(str, sorted(df.loc[df["index"] == "faiss_hnsw", "search_param"].dropna().astype(int).unique())))
                 + "; IVF nprobe = " + ", ".join(map(str, sorted(df.loc[df["index"] == "faiss_ivf", "search_param"].dropna().astype(int).unique()))),
                 color=TEXT, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="indexes and their parameters:\n" + describe_indexes())
    p.add_argument("--k", nargs="+", type=int, default=[10, 200])
    p.add_argument("--hnsw-m", nargs="+", type=int, default=[16, 32])
    p.add_argument("--ef", nargs="+", type=int, default=[10, 20, 50, 100, 200, 400, 800])
    p.add_argument("--nlist", type=int, default=None, help="IVF cells (default: round(sqrt(N)))")
    p.add_argument("--nprobe", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--no-retrieval", action="store_true", help="skip the recording-level mAP check")
    p.add_argument("--split", choices=("val", "test"), default="val", help="query split (default val)")
    p.add_argument("--final", action="store_true", help="required for --split test (Phase 9 only)")
    args = p.parse_args()
    if args.split == "test" and not args.final:
        p.error("the test split is reserved for the final evaluation (Phase 9): add --final")

    # (index name, build params, list of search-param settings); checked before any data is loaded
    plan = [("sequential", {}, [{}]), ("faiss_flat", {}, [{}])]
    plan += [("faiss_hnsw", {"M": m}, [{"ef_search": ef} for ef in args.ef]) for m in args.hnsw_m]
    plan += [("faiss_ivf", {"nlist": args.nlist}, [{"nprobe": n} for n in args.nprobe])]
    try:
        for name, build_params, search_settings in plan:
            for search in search_settings:
                check_params(name, {**build_params, **search})
    except ValueError as e:
        p.error(str(e))
    set_single_thread()

    md = load_metadata()
    split = Split.load()
    store = EmbeddingStore.load(StorePaths.for_name(config.embeddings_name()))
    reference = store.subset(split.ids("reference"))
    queries = store.subset(split.ids(args.split)).vectors
    n_db, k_max = reference.n_windows, max(args.k)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    print(f"database: {n_db} reference windows; queries: {len(queries)} {args.split} windows; k = {args.k};"
          f" single-threaded")

    scan = SequentialScan()
    scan.build(reference.vectors)
    t = time.perf_counter()
    exact_ids, _, _ = scan.knn_batch(queries, k_max)
    print(f"ground truth (exact top-{k_max}) in {time.perf_counter() - t:.1f} s")

    rows = []
    for name, build_params, search_settings in plan:
        index = make_index(name, **build_params)
        index.build(reference.vectors)
        memory = index.memory_bytes() if hasattr(index, "memory_bytes") else reference.vectors.nbytes
        build_d = index.build_stats.distance_computations
        print(f"{name} {build_params or ''}: built in {index.build_time_s:.1f} s, {memory / 2**20:.0f} MiB,"
              f" build distances {'n/a' if build_d < 0 else build_d}")
        for search in search_settings:
            if search:
                index.set_search_params(**search)
            for k in args.k:
                m = measure(index, queries, exact_ids, k, n_db)
                param = next(iter(search.values()), None)
                label = f"ef={param}" if name == "faiss_hnsw" else f"nprobe={param}" if name == "faiss_ivf" else ""
                rows.append({"index": name, **index.params, "k": k, "param_label": label,
                             "search_param": param, "build_s": index.build_time_s,
                             "build_distances": build_d if build_d >= 0 else np.nan,
                             "memory_mib": memory / 2**20, **m})
                print(f"   {label or name:12s} k={k:3d}  recall {m['recall']:.3f}"
                      f"  distances {m['distances_mean']:8.0f} ({m['distances_ratio']:.3f} N)"
                      f"  single {m['time_single_ms_median']:.2f} ms  batch {m['time_batch_ms_per_query']:.2f} ms")

    df = pd.DataFrame(rows)
    df["series"] = df.apply(series_of, axis=1)
    df["nlist"] = df.get("nlist")
    df.to_csv(config.RESULTS_DIR / f"indexes_{args.split}.csv", index=False, float_format="%.6g")
    plot_recall(df, "distances_mean", "distance computations per query window (log)",
                config.RESULTS_DIR / f"recall_vs_distances_{args.split}.png",
                f"Approximate search cost vs quality, {len(queries)} {args.split} windows against {n_db}", args.k)
    plot_recall(df, "time_single_ms_median", "median time per query window, ms (log, single thread)",
                config.RESULTS_DIR / f"recall_vs_time_{args.split}.png",
                f"Approximate search time vs quality, {len(queries)} {args.split} windows against {n_db}", args.k)

    if not args.no_retrieval:
        query_store = store.subset(split.ids(args.split))
        settings = [("sequential", {})] + RETRIEVAL_SETTINGS
        out = []
        for name, params in settings:
            for aggregation in ("mean", "pooled"):
                engine = SearchEngine(reference, make_index(name, **params), md, aggregation=aggregation)
                results, _ = evaluate_queries(engine, query_store)
                out.append({"index": name, "params": " ".join(f"{k}={v}" for k, v in params.items()),
                            "aggregation": aggregation, "map": results["ap"].mean(),
                            "p_at_10": results["p_at_10"].mean(), "top1_species": results["top1_species"].mean(),
                            "distances_per_query": results["distance_computations"].mean(),
                            "ms_per_query": results["time_s"].mean() * 1e3})
                o = out[-1]
                print(f"retrieval {name:10s} {o['params']:22s} {aggregation:6s} mAP {o['map']:.3f}"
                      f"  top-1 {o['top1_species']:.3f}  {o['distances_per_query']:8.0f} distances"
                      f"  {o['ms_per_query']:.1f} ms")
        ret = pd.DataFrame(out)
        base = ret[ret["index"] == "sequential"].set_index("aggregation")
        ret["map_change"] = ret["map"] - ret["aggregation"].map(base["map"])
        ret["top1_change"] = ret["top1_species"] - ret["aggregation"].map(base["top1_species"])
        ret.to_csv(config.RESULTS_DIR / f"indexes_{args.split}_retrieval.csv", index=False, float_format="%.6g")
    print(f"Wrote results/indexes_{args.split}*.csv and recall plots")


if __name__ == "__main__":
    main()
