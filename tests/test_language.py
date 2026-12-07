"""python tests/test_language.py"""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "rq3_language_family"))

from report_p3 import pair_table, short_id
from judge.metrics import bootstrap, load_results, summarize
from language_results import LanguageResults


def make_row(lang, pair, order, chosen):
    if lang == "en":
        dataset = "llmbar"
    else:
        dataset = "llmbar_pl"
    if (order == "12" and chosen == 1) or (order == "21" and chosen == 2):
        slot = "A"
    else:
        slot = "B"
    return {"exp": "p3", "model": "test", "family": "test", "size_b": 8, "quant": "Q4_K_M",
            "dataset": dataset, "lang": lang, "pair_id": f"{dataset}/Natural/{pair}", "order": order,
            "repeat": 0, "gold": 1, "len_1": 100, "len_2": 50, "slot": slot, "chosen": chosen,
            "p_slot_a": 0.5, "format_mass": 1.0}


def main():
    rows = []
    for pair in range(10):
        # po angielsku zawsze trafia
        rows.append(make_row("en", pair, "12", 1))
        rows.append(make_row("en", pair, "21", 1))
        # po polsku zawsze wybiera pozycję A
        rows.append(make_row("pl", pair, "12", 1))
        rows.append(make_row("pl", pair, "21", 2))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with open(tmp / "p3.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        df = load_results([tmp / "p3.jsonl"])

        assert short_id(pd.Series(["llmbar_pl/Natural/3"]))[0] == "Natural/3"

        en = pair_table(df, "test", "en")
        pl = pair_table(df, "test", "pl")
        assert list(en.index) == list(pl.index)
        assert en["accuracy"].mean() == 1.0
        assert pl["accuracy"].mean() == 0.5

        summ = summarize(df)
        cis = []
        for _, r in summ.iterrows():
            cis.append(bootstrap(pair_table(df, r["model"], r["lang"]),
                                 ["accuracy", "pc", "first_rate", "format_mass"]))
        summ = pd.concat([summ, pd.DataFrame(cis)], axis=1)
        t = pd.DataFrame([{"test": "PL-EN", "model": "test", "metric": "accuracy", "sig": "*"}])

        saver = LanguageResults(tmp / "report")
        saver.save_csv(summ, "summary.csv")
        saver.figure(summ, ["test"])
        saver.table(summ, t, ["test"])
        for name in ["summary.csv", "fig_p3.pdf", "fig_p3.png", "table_p3.tex"]:
            assert (tmp / "report" / name).exists()
    print("test P3 OK")


if __name__ == "__main__":
    main()
