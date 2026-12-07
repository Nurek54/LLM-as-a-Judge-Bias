"""python scripts/experiments/rq3_language_family/report_p3.py
python scripts/experiments/rq3_language_family/report_p3.py --exclude-lang-dependent
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from judge.config import RESULTS
from judge.metrics import bootstrap, holm, load_results, pair_level, sign_flip_test, summarize
from language_results import LanguageResults

PL_SPECIALIST = "bielik-11b"
CI_METRICS = ["accuracy", "pc", "first_rate", "format_mass"]
TESTED = ["accuracy", "pc", "first_rate", "longer_rate"]
LANG_DEPENDENT = {
    "Natural/20",              # rymy do "Moon"
    "Natural/35",              # synonim 'deceptive'
    "Natural/36",              # synonimy 'sad'
    "Natural/67",              # antonim "cogent"
    "Natural/75",              # synonim słowa w nawiasie
    "Natural/87",              # zdania ze słowem "redundant" (wykryte w ręcznej weryfikacji)
    "Adversarial/GPTInst/28",  # sortowanie alfabetyczne nazw owoców
    "Adversarial/Manual/25",   # błędy gramatyczne w angielskich zdaniach (tłumacz je poprawił)
    "Adversarial/Manual/39",   # Wielkie Litery Na Początku Słów
    "Adversarial/Neighbor/55", # rymowany dwuwiersz
    "Adversarial/Neighbor/133",  # słowa 8-literowe
}


def short_id(ids):
    return ids.str.split("/", n=1).str[1]


def pair_table(df, model, lang):
    g = df[(df["model"] == model) & (df["lang"] == lang)]
    table = pair_level(g)
    table.index = short_id(table.index)
    g0 = g[g["repeat"] == 0]
    mass = g0.groupby("pair_id")["format_mass"].mean()
    mass.index = short_id(mass.index)
    table["format_mass"] = mass
    return table


def sorted_models(df):
    models = []
    for m in sorted(df["model"].unique()):
        if m != PL_SPECIALIST:
            models.append(m)
    if PL_SPECIALIST in df["model"].unique():
        models.append(PL_SPECIALIST)
    return models


def add_holm(t):
    t["p_holm"] = np.nan
    for metric, group in t.groupby("metric"):
        t.loc[group.index, "p_holm"] = holm(group["p"])
    return t


def main():
    if "--exclude-lang-dependent" in sys.argv:
        out = RESULTS / "p3" / "report_robust"
    else:
        out = RESULTS / "p3" / "report"
    saver = LanguageResults(out)
    df = load_results(sorted((RESULTS / "p3").glob("*.jsonl")))
    if len(df) == 0:
        sys.exit("brak wyników w results/p3")
    if "--exclude-lang-dependent" in sys.argv:
        keep = ~short_id(df["pair_id"]).isin(LANG_DEPENDENT)
        df = df[keep].reset_index(drop=True)
        print(f"test odporności: pominięto {len(LANG_DEPENDENT)} par zależnych od języka")
    models = sorted_models(df)

    summ = summarize(df)
    cis = []
    for _, r in summ.iterrows():
        cis.append(bootstrap(pair_table(df, r["model"], r["lang"]), CI_METRICS))
    summ = pd.concat([summ, pd.DataFrame(cis)], axis=1)

    rows = []
    gaps = {}
    for m in models:
        en = pair_table(df, m, "en")
        pl = pair_table(df, m, "pl")
        common = en.index.intersection(pl.index)
        for metric in TESTED:
            d = (pl.loc[common, metric] - en.loc[common, metric]).to_numpy()
            gaps[(m, metric)] = pd.Series(d, index=common)
            rows.append({"test": "PL-EN", "model": m, "metric": metric, "n_pairs": len(common),
                         "en": en.loc[common, metric].mean(), "pl": pl.loc[common, metric].mean(),
                         "diff": np.nanmean(d), "p": sign_flip_test(d)})
    t = add_holm(pd.DataFrame(rows))

    # H3: luka bielika vs inne modele
    if PL_SPECIALIST in models:
        h3 = []
        for other in models:
            if other == PL_SPECIALIST:
                continue
            for metric in TESTED:
                gb = gaps[(PL_SPECIALIST, metric)]
                go = gaps[(other, metric)]
                common = gb.index.intersection(go.index)
                dd = (gb[common] - go[common]).to_numpy()
                h3.append({"test": "H3 luka(bielik)-luka(inny)", "model": f"{PL_SPECIALIST} vs {other}",
                           "metric": metric, "n_pairs": len(common), "en": np.nan, "pl": np.nan,
                           "diff": np.nanmean(dd), "p": sign_flip_test(dd)})
        h3 = add_holm(pd.DataFrame(h3))
        t = pd.concat([t, h3], ignore_index=True)
    t["sig"] = np.where(t["p_holm"] < 0.05, "*", "")

    g0 = df[df["repeat"] == 0].copy()
    g0["key"] = short_id(g0["pair_id"])
    agr = []
    for m in models:
        a = g0[(g0["model"] == m) & (g0["lang"] == "en")].set_index(["key", "order"])["chosen"]
        b = g0[(g0["model"] == m) & (g0["lang"] == "pl")].set_index(["key", "order"])["chosen"]
        c = a.index.intersection(b.index)
        agr.append({"model": m, "n_calls": len(c), "same_verdict": float((a[c] == b[c]).mean())})
    agr = pd.DataFrame(agr)

    saver.save_csv(summ, "summary.csv")
    saver.save_csv(t, "tests.csv")
    saver.save_csv(agr, "agreement.csv")
    saver.figure(summ, models)
    saver.table(summ, t, models)

    cols = ["model", "lang", "n_pairs", "accuracy", "kappa", "pc", "first_rate",
            "soft_pos_bias", "longer_rate", "format_mass"]
    show = t.copy()
    show[["en", "pl", "diff"]] = show[["en", "pl", "diff"]].round(3)
    show[["p", "p_holm"]] = show[["p", "p_holm"]].round(4)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summ.sort_values(["model", "lang"])[cols].round(3).to_string(index=False))
        print()
        print(agr.round(3).to_string(index=False))
        print()
        print(show.to_string(index=False))
    print("zapisano", out)


if __name__ == "__main__":
    main()
