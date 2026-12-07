import matplotlib.pyplot as plt
import numpy as np

from judge.results_saver import BLUE, INK, MUTED, ORANGE, ResultsSaver

METRICS = [
    ("accuracy", "Trafność", None),
    ("pc", "Spójność po zamianie (PC)", None),
    ("first_rate", "Odsetek wyborów pozycji A", 0.5),
    ("format_mass", "Masa P(A)+P(B)", None),
]
SHIFT = {"en": -0.15, "pl": 0.15}
COLORS = {"en": BLUE, "pl": ORANGE}
MARKERS = {"en": "o", "pl": "s"}
LABELS = {"en": "EN (LLMBar)", "pl": "PL (LLMBar-PL)"}


class LanguageResults(ResultsSaver):
    def figure(self, summ, models):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        axes_list = list(axes.flat)
        for k in range(len(METRICS)):
            col, label, ref = METRICS[k]
            ax = axes_list[k]
            for i in range(len(models)):
                m = models[i]
                for lang in ["en", "pl"]:
                    r = summ[(summ["model"] == m) & (summ["lang"] == lang)]
                    if len(r) == 0:
                        continue
                    r = r.iloc[0]
                    x = i + SHIFT[lang]
                    color = COLORS[lang]
                    lo = r[col + "_lo"]
                    hi = r[col + "_hi"]
                    if not np.isnan(lo):
                        ax.plot([x, x], [lo, hi], color=color, lw=2, zorder=2)
                    legend_label = None
                    if i == 0 and k == 0:
                        legend_label = LABELS[lang]
                    ax.plot(x, r[col], marker=MARKERS[lang], color=color, ms=8, mec="white",
                            mew=1.5, ls="none", zorder=3, label=legend_label)
            if ref is not None:
                ax.axhline(ref, color=MUTED, lw=1, ls="--", zorder=1)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, fontsize=9, color=INK)
            ax.set_xlim(-0.6, len(models) - 0.4)
            ax.set_title(label, color=INK, fontsize=10)
            self.style_axis(ax)
        handles, labels = axes_list[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10,
                   bbox_to_anchor=(0.5, 1.0))
        fig.text(0.5, 0.005, "pionowe odcinki: 95% CI (bootstrap po parach); wszystkie modele Q4_K_M",
                 ha="center", color=MUTED, fontsize=8)
        fig.tight_layout(rect=(0, 0.02, 1, 0.95))
        self.save_figure(fig, "fig_p3")

    def table(self, summ, t, models):
        sig = {}
        for _, row in t[t["test"] == "PL-EN"].iterrows():
            sig[(row["model"], row["metric"])] = row["sig"]
        blocks = []
        for m in models:
            block = []
            for lang in ["en", "pl"]:
                r = summ[(summ["model"] == m) & (summ["lang"] == lang)]
                if len(r) == 0:
                    continue
                r = r.iloc[0]
                cells = []
                for metric in ["accuracy", "kappa", "pc", "first_rate", "longer_rate", "format_mass"]:
                    star = ""
                    if lang == "pl" and metric not in ["kappa", "format_mass"]:
                        star = sig.get((m, metric), "")
                    cells.append(self.num(r[metric]) + star)
                block.append(f"{m} & {lang.upper()} & " + " & ".join(cells) + " " + r"\\")
            blocks.append(block)
        self.save_latex("llrrrrrr",
                        r"Model & Język & Trafność & $\kappa$ & PC & Pozycja A & Dłuższa & Masa A+B",
                        blocks, "table_p3.tex")
