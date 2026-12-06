"""python scripts/experiments/rq1_position_bias/report_p1.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from judge.config import RESULTS
from judge.metrics import bootstrap, holm, load_results, pair_level, sign_flip_test, summarize
from position_bias_results import DATASETS, PositionBiasResults

CI_METRICS = ["pc", "first_rate", "soft_pos_bias", "accuracy"]
OUT = RESULTS / "p1" / "report"


def add_size_class(summ):
    size_class = []
    for i in range(len(summ)):
        family = summ["family"].iloc[i]
        smallest = summ[summ["family"] == family]["size_b"].min()
        if summ["size_b"].iloc[i] == smallest:
            size_class.append("mniejszy")
        else:
            size_class.append("większy")
    summ["size_class"] = size_class
    return summ


def h1_tests(df, summ):
    rows = []
    for family in sorted(summ["family"].unique()):
        s = summ[summ["family"] == family].sort_values("size_b")
        models = s["model"].unique()
        if len(models) < 2:
            continue
        small = models[0]
        large = models[-1]
        for ds in DATASETS:
            a = df[(df["model"] == small) & (df["dataset"] == ds)]
            b = df[(df["model"] == large) & (df["dataset"] == ds)]
            if len(a) == 0 or len(b) == 0:
                continue
            pa = pair_level(a)
            pb = pair_level(b)
            for metric in ["pc", "first_rate", "accuracy"]:
                x = pa[metric]
                y = pb[metric]
                common = x.index.intersection(y.index)
                d = (y[common] - x[common]).to_numpy()
                rows.append({"family": family, "dataset": ds, "metric": metric,
                             "small": small, "large": large, "n_pairs": len(common),
                             "small_value": x[common].mean(), "large_value": y[common].mean(),
                             "diff_large_minus_small": d.mean(), "p": sign_flip_test(d)})
            x = pa["first_rate"]
            y = pb["first_rate"]
            common = x.index.intersection(y.index)
            small_pb = abs(x[common].mean() - 0.5)
            large_pb = abs(y[common].mean() - 0.5)
            rows.append({"family": family, "dataset": ds, "metric": "pb",
                         "small": small, "large": large, "n_pairs": len(common),
                         "small_value": small_pb, "large_value": large_pb,
                         "diff_large_minus_small": large_pb - small_pb, "p": np.nan})
    t = pd.DataFrame(rows)
    if len(t) == 0:
        return t
    t["p_holm"] = np.nan
    tested = t[t["p"].notna()]
    for (ds, metric), group in tested.groupby(["dataset", "metric"]):
        t.loc[group.index, "p_holm"] = holm(group["p"])
    t["sig"] = np.where(t["p_holm"] < 0.05, "*", "")
    return t


def main():
    saver = PositionBiasResults(OUT)
    df = load_results(sorted((RESULTS / "p1").glob("*.jsonl")))
    if len(df) == 0:
        sys.exit("brak wyników w results/p1")
    summ = summarize(df)
    cis = []
    for _, row in summ.iterrows():
        g = df[(df["model"] == row["model"]) & (df["dataset"] == row["dataset"])]
        cis.append(bootstrap(pair_level(g), CI_METRICS))
    summ = pd.concat([summ, pd.DataFrame(cis)], axis=1)
    summ = add_size_class(summ)
    t = h1_tests(df, summ)
    saver.save_csv(summ, "summary.csv")
    saver.save_csv(t, "tests.csv")
    saver.figure(summ)
    saver.table(summ)

    cols = ["dataset", "model", "n_pairs", "pc", "first_rate", "soft_pos_bias",
            "accuracy", "kappa", "format_mass"]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summ.sort_values(["dataset", "family", "size_b"])[cols].round(3).to_string(index=False))
        print()
        if len(t) > 0:
            print(t.round(4).to_string(index=False))
    print("zapisano", OUT)


if __name__ == "__main__":
    main()
