"""Rank indexes from the output of evaluate_indexes.py (no new measurements).

Usage:
    .venv/bin/python scripts/rank_indexes.py                          # val, targets 0.90 0.95 0.99
    .venv/bin/python scripts/rank_indexes.py --targets 0.95 --cost time_single_ms_median
    .venv/bin/python scripts/rank_indexes.py --split test --final     # Phase 9 only!

"Best" needs a criterion, so the script uses three:
  1. fixed quality: for each k and recall target, the cheapest setting of each index that reaches
     recall@k >= target; indexes are ranked by that cost (an index that never reaches it ranks last);
  2. Pareto front: per k, the settings that no other setting beats on both recall and cost;
  3. recording level: mAP / species top-1 per index setting and aggregation (indexes_<split>_retrieval.csv).
Costs: distances_mean (default), time_single_ms_median or time_batch_ms_per_query.
The sweep is discrete, so "cheapest that reaches the target" is the cheapest *measured* setting.

Reads results/indexes_<split>.csv (and _retrieval.csv); writes results/indexes_<split>_ranking.csv
and results/indexes_<split>_pareto.csv.
"""

import argparse

import pandas as pd

from birdid import config

COSTS = ("distances_mean", "time_single_ms_median", "time_batch_ms_per_query")


def setting_name(row) -> str:
    return f"{row['series']} {row['param_label']}".strip()


def rank_at_target(df: pd.DataFrame, k: int, target: float, cost: str) -> pd.DataFrame:
    sub = df[df["k"] == k]
    rows = []
    for series, s in sub.groupby("series", sort=False):
        ok = s[s["recall"] >= target]
        if ok.empty:
            best = s.loc[s["recall"].idxmax()]
            rows.append({"series": series, "setting": "(none reaches target)", "recall": best["recall"],
                         "distances_mean": float("nan"), "distances_ratio": float("nan"),
                         "time_single_ms_median": float("nan"), "time_batch_ms_per_query": float("nan")})
            continue
        best = ok.loc[ok[cost].idxmin()]
        rows.append({"series": series, "setting": best["param_label"] or "-", **{c: best[c] for c in
                     ("recall", "distances_mean", "distances_ratio", "time_single_ms_median",
                      "time_batch_ms_per_query")}})
    out = pd.DataFrame(rows).sort_values(cost, na_position="last").reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    out.insert(1, "k", k)
    out.insert(2, "target", target)
    out.insert(3, "cost", cost)
    return out


def pareto(df: pd.DataFrame, k: int, cost: str) -> pd.DataFrame:
    """Settings not dominated on (lower cost, higher recall); faiss_flat duplicates sequential."""
    sub = df[(df["k"] == k) & (df["index"] != "faiss_flat")].sort_values([cost, "recall"], ascending=[True, False])
    front, best_recall = [], -1.0
    for _, r in sub.iterrows():
        if r["recall"] > best_recall:
            front.append({"k": k, "cost": cost, "setting": setting_name(r), "recall": r["recall"],
                          "distances_mean": r["distances_mean"], "distances_ratio": r["distances_ratio"],
                          "time_single_ms_median": r["time_single_ms_median"],
                          "time_batch_ms_per_query": r["time_batch_ms_per_query"]})
            best_recall = r["recall"]
    return pd.DataFrame(front)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--final", action="store_true", help="required for --split test (Phase 9 only)")
    p.add_argument("--targets", nargs="+", type=float, default=[0.90, 0.95, 0.99])
    p.add_argument("--cost", choices=COSTS, default="distances_mean")
    args = p.parse_args()
    if args.split == "test" and not args.final:
        p.error("the test split is reserved for the final evaluation (Phase 9): add --final")

    path = config.RESULTS_DIR / f"indexes_{args.split}.csv"
    if not path.exists():
        p.error(f"{path} not found: run scripts/evaluate_indexes.py --split {args.split} first")
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df["param_label"] = df["param_label"].fillna("")
    pd.set_option("display.width", 160)
    fmt = {"recall": "{:.3f}".format, "distances_mean": "{:.0f}".format, "distances_ratio": "{:.3f}".format,
           "time_single_ms_median": "{:.2f}".format, "time_batch_ms_per_query": "{:.2f}".format}

    rankings, fronts = [], []
    for k in sorted(df["k"].unique()):
        for target in args.targets:
            r = rank_at_target(df, k, target, args.cost)
            rankings.append(r)
            print(f"\nrecall@{k} >= {target:g}, ranked by {args.cost}:")
            print(r.drop(columns=["k", "target", "cost"]).to_string(index=False, formatters=fmt))
        f = pareto(df, k, args.cost)
        fronts.append(f)
        print(f"\nPareto front at k={k} (cost {args.cost}):")
        print(f.drop(columns=["k", "cost"]).to_string(index=False, formatters=fmt))

    pd.concat(rankings).to_csv(config.RESULTS_DIR / f"indexes_{args.split}_ranking.csv", index=False,
                               float_format="%.6g")
    pd.concat(fronts).to_csv(config.RESULTS_DIR / f"indexes_{args.split}_pareto.csv", index=False,
                             float_format="%.6g")

    ret_path = config.RESULTS_DIR / f"indexes_{args.split}_retrieval.csv"
    if ret_path.exists():
        ret = pd.read_csv(ret_path, keep_default_na=False, na_values=[""])
        ret["params"] = ret["params"].fillna("")
        print("\nRecording level, sorted by mAP within each aggregation:")
        print(ret.sort_values(["aggregation", "map"], ascending=[True, False]).to_string(index=False))
    print(f"\nWrote results/indexes_{args.split}_ranking.csv and _pareto.csv")


if __name__ == "__main__":
    main()
