"""python tests/test_quantization.py"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "rq2_quantization"))

from report_p2 import tests
from judge.metrics import load_results, summarize
from quantization_results import QuantizationResults


def make_row(quant, pair, order, chosen):
    if (order == "12" and chosen == 1) or (order == "21" and chosen == 2):
        slot = "A"
    else:
        slot = "B"
    return {"exp": "p2", "model": "test", "family": "test", "size_b": 8, "quant": quant,
            "dataset": "llmbar", "lang": "en", "pair_id": f"llmbar/{pair}", "order": order,
            "repeat": 0, "gold": 1, "len_1": 100, "len_2": 50, "slot": slot, "chosen": chosen,
            "p_slot_a": 0.5, "format_mass": 1.0}


def main():
    rows = []
    for pair in range(10):
        # BF16 zawsze trafia
        rows.append(make_row("BF16", pair, "12", 1))
        rows.append(make_row("BF16", pair, "21", 1))
        # Q3_K_M zawsze wybiera pozycję A
        rows.append(make_row("Q3_K_M", pair, "12", 1))
        rows.append(make_row("Q3_K_M", pair, "21", 2))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with open(tmp / "p2.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        df = load_results([tmp / "p2.jsonl"])

        summ = summarize(df)
        summ["bpw"] = summ["quant"].map({"BF16": 16.0, "Q3_K_M": 3.9})
        t = tests(df)

        bf16 = summ[summ["quant"] == "BF16"].iloc[0]
        q3 = summ[summ["quant"] == "Q3_K_M"].iloc[0]
        assert bf16["accuracy"] == 1.0
        assert q3["accuracy"] == 0.5
        assert q3["first_rate"] == 1.0

        acc = t[t["metric"] == "accuracy"].iloc[0]
        assert acc["diff"] == -0.5
        assert acc["sig"] == "*"

        saver = QuantizationResults(tmp / "report")
        saver.save_csv(summ, "summary.csv")
        saver.figure(summ)
        saver.table(summ, t)
        for name in ["summary.csv", "fig_p2.pdf", "fig_p2.png", "table_p2.tex"]:
            assert (tmp / "report" / name).exists()
    print("test P2 OK")


if __name__ == "__main__":
    main()