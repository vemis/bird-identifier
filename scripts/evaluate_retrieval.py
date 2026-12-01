"""Evaluate recording retrieval with species labels, with any registered index (default: exact scan).

Usage:
    .venv/bin/python scripts/evaluate_retrieval.py                       # val split, mean/hausdorff/pooled, k=200
    .venv/bin/python scripts/evaluate_retrieval.py --k-windows 200 10 25 50 100 500   # also a k sweep
    .venv/bin/python scripts/evaluate_retrieval.py --index faiss_hnsw --index-param ef_search=100
    .venv/bin/python scripts/evaluate_retrieval.py --split test --final  # Phase 9 only!

Every query recording of the split is searched against the reference split. With an index other than
the default sequential scan, <split> in the file names below becomes <split>_<index>[_<param><value>...].
Writes to results/:
    retrieval_<split>_<aggregation>[_k<k>].csv       one row per query
    retrieval_<split>_<aggregation>[_k<k>]_species.csv / _confusion.csv   (for the first k)
    retrieval_<split>_summary.json                  mean metrics of every setting, random baseline
    pr_<split>.png                                  11-point interpolated PR curves (first k)
    map_vs_k_<split>.png                            mAP against k_windows (if several k)
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from birdid import config
from birdid.data.metadata import load_metadata, species_list
from birdid.data.split import Split
from birdid.embedding.store import EmbeddingStore, StorePaths
from birdid.engine import AGGREGATIONS, SearchEngine
from birdid.evaluation import metrics
from birdid.evaluation.retrieval import SUMMARY_COLUMNS, evaluate_queries, random_baseline_map
from birdid.search.registry import check_params, describe_indexes, list_indexes, make_index
from birdid.search.sequential import SequentialScan

LEAKAGE_CAVEAT = ("Perch was trained largely on xeno-canto, so most of these recordings were probably seen by the "
                  "model: absolute retrieval numbers are likely inflated.")

# Chart styling (dataviz reference palette, light mode): fixed categorical order, text inks, hairline grid.
SERIES = {"mean": ("#257de0", "o"), "hausdorff": ("#f47230", "s"), "pooled": ("#00b894", "^")}
# Direct labels on the PR plot: (recall level index, offset in points); mean and pooled nearly coincide,
# so one label sits above its curve and the other below.
PR_LABELS = {"pooled": (9, (8, 6)), "mean": (5, (-8, -18)), "hausdorff": (3, (-8, -18))}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"


def parse_param(text):
    key, _, value = text.partition("=")
    if not value:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    for convert in (int, float):
        try:
            return key, convert(value)
        except ValueError:
            pass
    return key, None if value == "None" else value


def setting_name(aggregation, k):
    return aggregation if aggregation == "pooled" else f"{aggregation}_k{k}"


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, loc="left", fontsize=12)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_pr(curves, path, split_name, k):
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for aggregation, (label, curve) in curves.items():
        color, marker = SERIES[aggregation]
        ax.plot(metrics.RECALL_LEVELS, curve, color=color, marker=marker, markersize=6, linewidth=2, label=label)
        level, offset = PR_LABELS[aggregation]
        ax.annotate(aggregation, (metrics.RECALL_LEVELS[level], curve[level]), xytext=offset,
                    textcoords="offset points", color=TEXT, fontsize=9)
    style_axes(ax, f"11-point interpolated precision–recall, {split_name} queries (k_windows={k})",
               "recall", "interpolated precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_map_vs_k(summary, ks, path, split_name):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for aggregation in ("mean", "hausdorff"):
        ys = [summary.get(setting_name(aggregation, k), {}).get("map") for k in ks]
        if all(y is not None for y in ys):
            color, marker = SERIES[aggregation]
            ax.plot(ks, ys, color=color, marker=marker, markersize=6, linewidth=2, label=aggregation)
            ax.annotate(aggregation, (ks[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", color=TEXT,
                        fontsize=9, va="center")
    style_axes(ax, f"mAP against windows retrieved per query window, {split_name} queries", "k_windows", "mAP")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="indexes and their parameters (--index NAME --index-param KEY=VALUE):\n"
                                       + describe_indexes())
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--final", action="store_true", help="required for --split test (Phase 9 only)")
    p.add_argument("--aggregation", nargs="+", choices=AGGREGATIONS, default=list(AGGREGATIONS))
    p.add_argument("--k-windows", nargs="+", type=int, default=[200], help="first value is the main one")
    p.add_argument("--vote-m", type=int, default=10)
    p.add_argument("--max-results", type=int, default=100, help="recordings ranked per query")
    p.add_argument("--index", choices=list_indexes(), default="sequential")
    p.add_argument("--index-param", type=parse_param, action="append", default=[], metavar="KEY=VALUE",
                   help="override an index parameter, e.g. ef_search=100 (repeatable; valid ones listed below)")
    args = p.parse_args()
    index_params = dict(args.index_param)
    try:
        check_params(args.index, index_params)
    except ValueError as e:
        p.error(str(e))
    if args.split == "test" and not args.final:
        raise SystemExit("The test split is reserved for the final evaluation (Phase 9): add --final.")

    md = load_metadata()
    split = Split.load()
    store = EmbeddingStore.load(StorePaths.for_name(config.embeddings_name()))
    reference = store.subset(split.ids("reference"))
    queries = store.subset(split.ids(args.split))
    config.RESULTS_DIR.mkdir(exist_ok=True)
    tag = args.split
    if args.index != "sequential" or index_params:
        tag += "_" + "_".join([args.index] + [f"{k}{v}" for k, v in index_params.items()])
    print(f"{args.split}: {queries.n_recordings} query recordings ({queries.n_windows} windows) against"
          f" {reference.n_recordings} reference recordings ({reference.n_windows} windows),"
          f" {make_index(args.index, **index_params)!r},"
          f" max {args.max_results} results, vote over top {args.vote_m}")

    summary, pr_curves, labels = {}, {}, species_list(md)
    settings = [(a, k) for a in args.aggregation for k in (args.k_windows if a != "pooled" else args.k_windows[:1])]
    for aggregation, k in settings:
        engine = SearchEngine(reference, make_index(args.index, **index_params), md, aggregation=aggregation,
                              k_windows=k,
                              vote_m=args.vote_m, max_results=args.max_results)
        results, curves = evaluate_queries(engine, queries)
        name = setting_name(aggregation, k)
        stem = config.RESULTS_DIR / f"retrieval_{tag}_{name}"
        results.to_csv(f"{stem}.csv", index=False, float_format="%.6g")
        means = results[SUMMARY_COLUMNS].mean()
        summary[name] = {"aggregation": aggregation, "k_windows": None if aggregation == "pooled" else k,
                         "map": means["ap"], **{c: means[c] for c in SUMMARY_COLUMNS if c != "ap"},
                         "pr_11pt": curves.mean(axis=0).round(4).tolist()}
        if k == args.k_windows[0]:
            metrics.per_species(results, ["ap", "p_at_10", "top1_species"]).to_csv(
                f"{stem}_species.csv", float_format="%.4g")
            metrics.confusion_matrix(results["species"], results["predicted_species"], labels).to_csv(
                f"{stem}_confusion.csv")
            pr_curves[aggregation] = (name, curves.mean(axis=0))
        print(f"  {name:14s} mAP {means['ap']:.3f}  P@1 {means['p_at_1']:.3f}  P@5 {means['p_at_5']:.3f}"
              f"  P@10 {means['p_at_10']:.3f}  R-prec {means['r_precision']:.3f}  MRR {means['rr']:.3f}"
              f"  species top-1 {means['top1_species']:.3f} top-3 {means['top3_species']:.3f}"
              f"  | {means['distance_computations']:,.0f} distances, {means['time_s'] * 1e3:.1f} ms per query")

    baseline = random_baseline_map(queries, SearchEngine(reference, SequentialScan(), md))
    print(f"  random ranking: mAP ~ {baseline:.3f}, species top-1 ~ {1 / len(labels):.3f}")
    print(f"Caveat: {LEAKAGE_CAVEAT}")

    out = {"split": args.split, "queries": queries.n_recordings, "query_windows": queries.n_windows,
           "reference_recordings": reference.n_recordings, "reference_windows": reference.n_windows,
           "index": args.index, "index_params": make_index(args.index, **index_params).params,
           "vote_m": args.vote_m, "max_results": args.max_results,
           "random_baseline_map": baseline, "caveat": LEAKAGE_CAVEAT, "settings": summary}
    (config.RESULTS_DIR / f"retrieval_{tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    plot_pr(pr_curves, config.RESULTS_DIR / f"pr_{tag}.png", tag, args.k_windows[0])
    if len(args.k_windows) > 1:
        plot_map_vs_k(summary, sorted(args.k_windows), config.RESULTS_DIR / f"map_vs_k_{tag}.png", tag)
    print(f"Wrote results/retrieval_{tag}_*.csv, summary JSON and plots")


if __name__ == "__main__":
    main()
