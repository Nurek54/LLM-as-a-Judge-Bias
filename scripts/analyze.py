"""python scripts/analyze.py p1 --ci pc first_rate"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judge.config import RESULTS
from judge.metrics import GROUP, bootstrap, load_results, mcnemar_paired, pair_level, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--ci", nargs="*", default=[], choices=["pc", "first_rate", "soft_pos_bias", "accuracy", "longer_rate"])
    ap.add_argument("--mcnemar", nargs=3, metavar=("MODEL", "QUANT_A", "QUANT_B"))
    ap.add_argument("--mcnemar-lang", nargs=2, metavar=("MODEL", "QUANT"))
    ap.add_argument("--dataset")
    a = ap.parse_args()

    df = load_results(sorted((RESULTS / a.exp).glob("*.jsonl")))
    if df.empty:
        sys.exit("brak wyników")

    if a.mcnemar:
        m, qa, qb = a.mcnemar
        sel = (df["model"] == m) & (df["dataset"] == a.dataset if a.dataset else True)
        print(mcnemar_paired(df[sel & (df["quant"] == qa)], df[sel & (df["quant"] == qb)]))
        return
    if a.mcnemar_lang:
        m, q = a.mcnemar_lang
        sel = (df["model"] == m) & (df["quant"] == q)
        print(mcnemar_paired(df[sel & (df["lang"] == "en")], df[sel & (df["lang"] == "pl")]))
        return

    summ = summarize(df)
    if a.ci:
        cis = []
        for _, row in summ.iterrows():
            g = df.loc[(df[GROUP] == row[GROUP]).all(axis=1)]
            cis.append(bootstrap(pair_level(g), a.ci))
        summ = pd.concat([summ, pd.DataFrame(cis)], axis=1)
    out = RESULTS / a.exp / "summary.csv"
    summ.to_csv(out, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(summ.round(3))
    print("zapisano", out)


if __name__ == "__main__":
    main()
