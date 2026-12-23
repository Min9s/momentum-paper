"""Draw the empty shell of the core figure. No data are read; positions are placeholders."""
from pathlib import Path
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

SIZE, DIRECTION, INK, GREY = "#1F5A9E", "#C8641B", "#222222", "#8A8A8A"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Palatino", "TeX Gyre Pagella", "DejaVu Serif"],
    "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})
horizons = ["15", "30", "60", "120", "240"]
fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.75), sharey=True)
for ax, name, colour, marker in (
    (axes[0], "Size", SIZE, "o"), (axes[1], "Direction", DIRECTION, "D")):
    ax.axhline(0, color="#555555", lw=0.8)
    ax.axhline(0.45, color=GREY, lw=0.7, ls=(0, (4, 3)))
    for i in range(len(horizons)):
        # Every slot has the same height in both panels, so nothing about a result is implied.
        for dx, face in ((-0.13, "white"), (0.13, colour)):
            ax.errorbar(i + dx, 1.0, yerr=0.28, fmt=marker, ms=5, mfc=face, mec=colour,
                        mew=1.1, ecolor=colour, elinewidth=1.0, capsize=0)
    ax.set_xticks(range(len(horizons)), horizons)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-0.6, 2.0)
    ax.set_yticks([-0.5, 0, 0.5, 1.0, 1.5], ["", "0", "", "", ""])
    ax.tick_params(length=2.5, width=0.6)
    ax.text(0.0, 1.04, name, transform=ax.transAxes, fontsize=10)
    ax.text(0.5, 0.93, "empty shell: positions carry no data", transform=ax.transAxes,
            ha="center", fontsize=8, style="italic", color="#666666")
axes[0].annotate("2022–24", (-0.13, 1.28), (-0.50, 1.50), fontsize=8,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
axes[0].annotate("2025–26", (0.13, 1.28), (0.62, 1.50), fontsize=8,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
axes[1].text(4.55, 0.40, "smallest gain that matters", fontsize=8, color="#666666", ha="right", va="top")
axes[0].set_ylabel("Gain from adding the trend\n(log-score units)")
fig.supxlabel("Forecast horizon (minutes)", fontsize=9, y=0.03, va="bottom")
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 1), w_pad=2)
fig.savefig(Path(__file__).with_name("shell_figure.pdf"))
