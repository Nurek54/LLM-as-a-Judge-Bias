"""python scripts/experiments/rq2_quantization/report_p2.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from judge.config import CONFIGS, RESULTS
from judge.metrics import holm, load_results, pair_level, sign_flip_test, summarize
from quantization_results import DATASETS, QUANTS, QuantizationResults

OUT = RESULTS / "p2" / "report"


def bpw_table():
    path = CONFIGS / "models_info.json"
    if not path.exists():
        sys.exit("brak configs/models_info.json: uruchom `python scripts/models.py info`")
    info = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    return info[["model", "quant", "bpw"]]


def tests(df):
    rows = []
    for model in sorted(df["model"].unique()):
        for ds in DATASETS:
            base = df[(df["model"] == model) & (df["dataset"] == ds) & (df["quant"] == "BF16")]
            if len(base) == 0:
                continue
            for q in QUANTS[1:]:
                cur = df[(df["model"] == model) & (df["dataset"] == ds) & (df["quant"] == q)]
                if len(cur) == 0:
                    continue
                pa = pair_level(base)
                pb = pair_level(cur)
                for name in ["accuracy", "pc", "first_rate", "longer_rate"]:
                    a = pa[name]
                    b = pb[name]
                    common = a.index.intersection(b.index)
                    d = (b[common] - a[common]).to_numpy()
                    rows.append({"model": model, "dataset": ds, "quant": q, "metric": name,
                                 "n_pairs": len(common), "bf16": a[common].mean(),
                                 "value": b[common].mean(), "diff": d.mean(),
                                 "p": sign_flip_test(d)})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for key, group in t.groupby(["model", "dataset", "metric"]):
        t.loc[group.index, "p_holm"] = holm(group["p"])
    t["sig"] = np.where(t["p_holm"] < 0.05, "*", "")
    return t


def main():
    saver = QuantizationResults(OUT)
    df = load_results(sorted((RESULTS / "p2").glob("*.jsonl")))
    if len(df) == 0:
        sys.exit("brak wyników w results/p2")
    summ = summarize(df)
    summ = summ.merge(bpw_table(), on=["model", "quant"], how="left")
    t = tests(df)
    saver.save_csv(summ, "summary.csv")
    saver.save_csv(t, "tests.csv")
    saver.figure(summ)
    saver.table(summ, t)

    show = t.copy()
    show[["bf16", "value", "diff"]] = show[["bf16", "value", "diff"]].round(3)
    show[["p", "p_holm"]] = show[["p", "p_holm"]].round(4)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(show.to_string(index=False))
    print("zapisano", OUT)


if __name__ == "__main__":
    main()
