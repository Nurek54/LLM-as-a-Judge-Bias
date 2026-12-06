"""python tests/test_position_bias.py"""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "rq1_position_bias"))

from report_p1 import add_size_class, h1_tests
from judge.metrics import bootstrap, load_results, pair_level, summarize
from position_bias_results import PositionBiasResults


def make_row(model, size, dataset, pair, order, chosen):
    if (order == "12" and chosen == 1) or (order == "21" and chosen == 2):
        slot = "A"
        p_slot_a = 0.9
    else:
        slot = "B"
        p_slot_a = 0.1
    return {"exp": "p1", "model": model, "family": "test", "size_b": size, "quant": "Q4_K_M",
            "dataset": dataset, "lang": "en", "pair_id": f"{dataset}/{pair}", "order": order,
            "repeat": 0, "gold": 1, "len_1": 100, "len_2": 50, "slot": slot, "chosen": chosen,
            "p_slot_a": p_slot_a, "format_mass": 1.0}


def main():
    rows = []
    for dataset in ["mtbench_human", "llmbar"]:
        for pair in range(10):
            # mały model zawsze wybiera pozycję A
            rows.append(make_row("maly", 4, dataset, pair, "12", 1))
            rows.append(make_row("maly", 4, dataset, pair, "21", 2))
            # duży model zawsze wybiera dobrą odpowiedź
            rows.append(make_row("duzy", 9, dataset, pair, "12", 1))
            rows.append(make_row("duzy", 9, dataset, pair, "21", 1))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with open(tmp / "p1.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        df = load_results([tmp / "p1.jsonl"])

        summ = summarize(df)
        cis = []
        for _, row in summ.iterrows():
            g = df[(df["model"] == row["model"]) & (df["dataset"] == row["dataset"])]
            cis.append(bootstrap(pair_level(g), ["pc", "first_rate", "soft_pos_bias", "accuracy"]))
        summ = pd.concat([summ, pd.DataFrame(cis)], axis=1)
        summ = add_size_class(summ)
        t = h1_tests(df, summ)

        small = summ[(summ["model"] == "maly") & (summ["dataset"] == "llmbar")].iloc[0]
        large = summ[(summ["model"] == "duzy") & (summ["dataset"] == "llmbar")].iloc[0]
        assert small["pc"] == 0.0
        assert small["first_rate"] == 1.0
        assert small["accuracy"] == 0.5
        assert large["pc"] == 1.0
        assert large["accuracy"] == 1.0
        assert small["size_class"] == "mniejszy"

        acc = t[(t["dataset"] == "llmbar") & (t["metric"] == "accuracy")].iloc[0]
        assert acc["diff_large_minus_small"] == 0.5

        saver = PositionBiasResults(tmp / "report")
        saver.save_csv(summ, "summary.csv")
        saver.figure(summ)
        saver.table(summ)
        for name in ["summary.csv", "fig_p1.pdf", "fig_p1.png", "table_p1.tex"]:
            assert (tmp / "report" / name).exists()
    print("test P1 OK")


if __name__ == "__main__":
    main()
