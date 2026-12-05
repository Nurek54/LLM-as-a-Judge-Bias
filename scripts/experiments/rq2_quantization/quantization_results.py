import matplotlib.pyplot as plt
import pandas as pd

from judge.results_saver import BLUE, INK, MUTED, ORANGE, ResultsSaver

QUANTS = ["BF16", "Q8_0", "Q6_K", "Q4_K_M", "Q3_K_M"]
DATASETS = ["llmbar", "judgebench", "evalbiasbench"]
DS_LABEL = {"llmbar": "LLMBar", "judgebench": "JudgeBench", "evalbiasbench": "EvalBiasBench"}
METRICS = [
    ("accuracy", "Trafność", None),
    ("pc", "Spójność po zamianie (PC)", None),
    ("first_rate", "Odsetek wyborów pozycji A", 0.5),
    ("format_mass", "Masa P(A)+P(B)", None),
]
COLORS = [BLUE, ORANGE]
MARKERS = ["o", "s"]


class QuantizationResults(ResultsSaver):
    def figure(self, summ):
        models = sorted(summ["model"].unique())
        fig, axes = plt.subplots(len(METRICS), len(DATASETS), figsize=(11, 11), sharex=True)
        for r in range(len(METRICS)):
            col, label, ref = METRICS[r]
            for c in range(len(DATASETS)):
                ds = DATASETS[c]
                ax = axes[r, c]
                for i in range(len(models)):
                    m = models[i]
                    s = summ[(summ["model"] == m) & (summ["dataset"] == ds)].sort_values("bpw")
                    if len(s) == 0:
                        continue
                    ax.plot(s["bpw"], s[col], color=COLORS[i % 2], lw=2, marker=MARKERS[i % 2],
                            ms=7, mec="white", mew=1.5, label=m, zorder=3)
                if ref is not None:
                    ax.axhline(ref, color=MUTED, lw=1, ls="--", zorder=1)
                ax.set_xscale("log", base=2)
                ax.set_xticks([4, 5, 6.5, 8.5, 16])
                ax.set_xticklabels(["4", "5", "6,5", "8,5", "16"])
                self.style_axis(ax, grid_axis="both")
                if r == 0:
                    ax.set_title(DS_LABEL[ds], color=INK, fontsize=11)
                if c == 0:
                    ax.set_ylabel(label, color=INK, fontsize=10)
                if r == len(METRICS) - 1:
                    ax.set_xlabel("bity na wagę (BF16 → Q3_K_M)", color=INK, fontsize=9)
        axes[0, 0].invert_xaxis()  # BF16 po lewej
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False,
                   fontsize=10, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        self.save_figure(fig, "fig_p2")

    def table(self, summ, t):
        sig = {}
        for _, row in t.iterrows():
            sig[(row["model"], row["dataset"], row["quant"], row["metric"])] = row["sig"]
        blocks = []
        for m in sorted(summ["model"].unique()):
            for ds in DATASETS:
                s = summ[(summ["model"] == m) & (summ["dataset"] == ds)].copy()
                s["quant"] = pd.Categorical(s["quant"], QUANTS)
                block = []
                for _, r in s.sort_values("quant").iterrows():
                    cells = []
                    for metric in ["accuracy", "pc", "first_rate", "longer_rate"]:
                        cells.append(self.num(r[metric]) + sig.get((m, ds, r["quant"], metric), ""))
                    quant = r["quant"].replace("_", "\\_")
                    bpw = self.num(r["bpw"], 1)
                    block.append(f"{m} & {DS_LABEL[ds]} & {quant} ({bpw}) & " + " & ".join(cells)
                                 + f" & {self.num(r['format_mass'])} " + r"\\")
                blocks.append(block)
        self.save_latex("llrrrrrr",
                        r"Model & Zbiór & Poziom (bpw) & Trafność & PC & Pozycja A & Dłuższa & Masa A+B",
                        blocks, "table_p2.tex")
