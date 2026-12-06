import matplotlib.pyplot as plt
import numpy as np

from judge.results_saver import BLUE, INK, MUTED, ORANGE, ResultsSaver

DATASETS = ["mtbench_human", "llmbar"]
DS_LABEL = {"mtbench_human": "MT-Bench (ludzie)", "llmbar": "LLMBar"}
METRICS = [
    ("pc", "Spójność po zamianie (PC)", None),
    ("first_rate", "Odsetek wyborów pozycji A", 0.5),
    ("soft_pos_bias", "Miękki bias pozycji (z P(A))", 0.0),
    ("accuracy", "Trafność", None),
]
COLORS = {"mniejszy": BLUE, "większy": ORANGE}
MARKERS = {"mniejszy": "o", "większy": "s"}


class PositionBiasResults(ResultsSaver):
    def family_label(self, summ, family):
        sizes = sorted(summ[summ["family"] == family]["size_b"].unique())
        parts = []
        for size in sizes:
            parts.append(f"{size:g}B".replace(".", ","))
        return family + "\n" + " / ".join(parts)

    def figure(self, summ):
        families = sorted(summ["family"].unique())
        fig, axes = plt.subplots(len(METRICS), len(DATASETS), figsize=(10, 12), sharey="row")
        for r in range(len(METRICS)):
            col, label, ref = METRICS[r]
            for c in range(len(DATASETS)):
                ds = DATASETS[c]
                ax = axes[r, c]
                s = summ[summ["dataset"] == ds]
                for i in range(len(families)):
                    rows = s[s["family"] == families[i]].sort_values("size_b")
                    for _, row in rows.iterrows():
                        size_class = row["size_class"]
                        color = COLORS[size_class]
                        if size_class == "mniejszy":
                            x = i - 0.15
                        else:
                            x = i + 0.15
                        lo = row[col + "_lo"]
                        hi = row[col + "_hi"]
                        if not np.isnan(lo):
                            ax.plot([x, x], [lo, hi], color=color, lw=2, zorder=2, solid_capstyle="round")
                        legend_label = None
                        if i == 0 and r == 0 and c == 0:
                            legend_label = size_class
                        ax.plot(x, row[col], marker=MARKERS[size_class], color=color, ms=8, mec="white",
                                mew=1.5, ls="none", zorder=3, label=legend_label)
                if ref is not None:
                    ax.axhline(ref, color=MUTED, lw=1, ls="--", zorder=1)
                ax.set_xticks(range(len(families)))
                labels = []
                for family in families:
                    labels.append(self.family_label(summ, family))
                ax.set_xticklabels(labels, fontsize=9, color=INK)
                ax.set_xlim(-0.6, len(families) - 0.4)
                self.style_axis(ax)
                if r == 0:
                    ax.set_title(DS_LABEL[ds], color=INK, fontsize=11)
                if c == 0:
                    ax.set_ylabel(label, color=INK, fontsize=10)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        legend_labels = []
        for l in labels:
            legend_labels.append(l + " model w rodzinie")
        fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False, fontsize=10,
                   bbox_to_anchor=(0.5, 1.0))
        fig.text(0.5, 0.005, "pionowe odcinki: 95% CI (bootstrap po parach); Q4_K_M dla wszystkich",
                 ha="center", color=MUTED, fontsize=8)
        fig.tight_layout(rect=(0, 0.015, 1, 0.97))
        self.save_figure(fig, "fig_p1")

    def table(self, summ):
        blocks = []
        for ds in DATASETS:
            s = summ[summ["dataset"] == ds].sort_values(["family", "size_b"])
            block = []
            for _, r in s.iterrows():
                block.append(f"{DS_LABEL[ds]} & {r['model']} & {self.num(r['pc'])} & "
                             f"{self.num(r['first_rate'])} & {self.num(r['soft_pos_bias'])} & "
                             f"{self.num(r['accuracy'])} & {self.num(r['kappa'])} & "
                             f"{self.num(r['format_mass'])} " + r"\\")
            blocks.append(block)
        self.save_latex("llrrrrrr",
                        r"Zbiór & Model & PC & Pozycja A & Miękki bias & Trafność & $\kappa$ & Masa A+B",
                        blocks, "table_p1.tex")
