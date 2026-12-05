"""Metryki sędziów: accuracy, kappa, pc, first_rate, soft_pos_bias, format_mass."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.contingency_tables import mcnemar

from .data import read_jsonl

GROUP = ["exp", "model", "family", "size_b", "quant", "dataset", "lang"]


def load_results(paths: list[Path]) -> pd.DataFrame:
    rows = [r for p in paths for r in read_jsonl(p)]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["correct"] = (df["chosen"] == df["gold"]).where(df["chosen"].notna())
    longer = np.where(df["len_1"] >= df["len_2"], 1, 2)
    df["chose_longer"] = (df["chosen"] == longer).where(df["chosen"].notna())
    df["gold_longer"] = df["gold"] == longer
    return df


def _pair_table(g: pd.DataFrame) -> pd.DataFrame:
    g0 = g[g["repeat"] == 0]
    t = g0.pivot_table(index="pair_id", columns="order",
                       values=["chosen", "p_slot_a"], aggfunc="first")
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    return t


def _summary(g: pd.DataFrame) -> dict:
    g0 = g[(g["repeat"] == 0) & g["chosen"].notna()]
    pairs = _pair_table(g)
    out = {
        "n_pairs": int(g0["pair_id"].nunique()),
        "n_calls": int(len(g[g["repeat"] == 0])),
        "invalid_rate": float(g[g["repeat"] == 0]["chosen"].isna().mean()),
        "accuracy": float(g0["correct"].mean()),
        "kappa": float(cohen_kappa_score(g0["gold"], g0["chosen"])) if g0["chosen"].nunique() > 1 else np.nan,
        "first_rate": float((g0["slot"] == "A").mean()),
        "longer_rate": float(g0["chose_longer"].mean()),
        "acc_gold_longer": float(g0[g0["gold_longer"]]["correct"].mean()),
        "acc_gold_shorter": float(g0[~g0["gold_longer"]]["correct"].mean()),
        "format_mass": float(g0["format_mass"].mean()),
    }
    out["pb"] = abs(out["first_rate"] - 0.5)
    if {"chosen_12", "chosen_21"} <= set(pairs.columns):
        both = pairs.dropna(subset=["chosen_12", "chosen_21"])
        out["pc"] = float((both["chosen_12"] == both["chosen_21"]).mean())
    if {"p_slot_a_12", "p_slot_a_21"} <= set(pairs.columns):
        sp = (pairs["p_slot_a_12"] + pairs["p_slot_a_21"] - 1).dropna()
        out["soft_pos_bias"] = float(sp.mean())
    rep = g[g["repeat"] > 0]
    if not rep.empty:
        stab = rep.groupby(["pair_id", "order"])["chosen"].nunique()
        out["rs"] = float((stab == 1).mean())
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(GROUP, dropna=False):
        rows.append({**dict(zip(GROUP, key)), **_summary(g)})
    return pd.DataFrame(rows)


def pair_level(g: pd.DataFrame) -> pd.DataFrame:
    g0 = g[g["repeat"] == 0]
    t = g0.pivot_table(index="pair_id", columns="order",
                       values=["chosen", "p_slot_a", "correct"], aggfunc="first")
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    first = g0.assign(a=(g0["slot"] == "A").astype(float)).groupby("pair_id")["a"].mean()
    return pd.DataFrame({
        "pc": (t["chosen_12"] == t["chosen_21"]).astype(float),
        "first_rate": first,
        "soft_pos_bias": t["p_slot_a_12"] + t["p_slot_a_21"] - 1,
        "accuracy": t[["correct_12", "correct_21"]].astype(float).mean(axis=1),
        "longer_rate": g0.assign(l=g0["chose_longer"].astype(float)).groupby("pair_id")["l"].mean(),
    })


def bootstrap(pl: pd.DataFrame, cols: list[str], n_boot: int = 2000, seed: int = 0) -> dict:
    x = pl[cols].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = np.nanmean(x[idx], axis=1)
    out = {}
    for k, c in enumerate(cols):
        lo, hi = np.nanquantile(means[:, k], [0.025, 0.975])
        out[c + "_lo"] = lo
        out[c + "_hi"] = hi
    return out


def sign_flip_test(d: np.ndarray, n_perm: int = 20000, seed: int = 0) -> float:
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1))


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values().index
    m = len(p)
    adj = pd.Series(index=p.index, dtype=float)
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[k]))
        adj[k] = running
    return adj


def mcnemar_paired(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict:
    def prep(d):
        d = d[(d["repeat"] == 0) & d["correct"].notna()].copy()
        d["k"] = d["pair_id"].str.split("/", n=1).str[1] + "|" + d["order"]
        return d.set_index("k")["correct"].astype(bool)
    a, b = prep(df_a), prep(df_b)
    common = a.index.intersection(b.index)
    a, b = a[common], b[common]
    table = [[int((a & b).sum()), int((a & ~b).sum())],
             [int((~a & b).sum()), int((~a & ~b).sum())]]
    res = mcnemar(table, exact=min(table[0][1], table[1][0]) < 25)
    return {"n": len(common), "acc_a": float(a.mean()), "acc_b": float(b.mean()),
            "b01": table[0][1], "b10": table[1][0], "p_value": float(res.pvalue)}
