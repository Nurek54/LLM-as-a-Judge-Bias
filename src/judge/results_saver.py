import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

INK = "#1f1f1e"
MUTED = "#6b6a63"
GRID = "#e4e3de"
BLUE = "#2a78d6"
ORANGE = "#eb6834"


def comma(value, pos):
    return f"{value:g}".replace(".", ",")


class ResultsSaver:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def save_csv(self, df, name):
        df.to_csv(self.out_dir / name, index=False)

    def style_axis(self, ax, grid_axis="y"):
        if grid_axis == "both":
            ax.grid(True, color=GRID, lw=0.8)
        else:
            ax.grid(True, axis=grid_axis, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(comma))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)

    def save_figure(self, fig, name):
        path = self.out_dir / name
        fig.savefig(path.with_suffix(".pdf"))
        fig.savefig(path.with_suffix(".png"), dpi=200)
        plt.close(fig)

    def num(self, value, digits=3):
        return f"{value:.{digits}f}".replace(".", ",")

    def save_latex(self, columns, header, blocks, name):
        lines = [r"\begin{tabular}{" + columns + "}", r"\toprule", header + r" \\", r"\midrule"]
        for i in range(len(blocks)):
            for row in blocks[i]:
                lines.append(row)
            if i < len(blocks) - 1:
                lines.append(r"\midrule")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        (self.out_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
