"""Write Figure 2 and Table 3 for 2022-24 from saved results. No number is typed by hand."""
import sys, pickle, json
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("pdf"); import matplotlib.pyplot as plt
import inference as inf, model
SIZE, DIR, INK, GREY = "#1F5A9E", "#C8641B", "#222222", "#8A8A8A"; K = 1e3; P = R / "paper"; HS = [15, 30, 60, 120, 240]
rec = []
for h in HS:
    b, S, _ = pickle.load(open(R / f"data/est_all30_{h}.pkl", "rb")); sg = np.sqrt(b[f"y{h}"]).median()
    for s in ("strong", "range"):
        x = inf.daily(b, S[s]); r = {"h": h, "stage": s, "dS": .005 * K * x["loss"].mean(), "dD": .5 * K * (2e-4 / sg) ** 2, "pct": 200 * x["size"].mean() / x["loss"].mean()}
        for c in ("size", "direction", "flip"):
            e, lo, hi, se = inf.interval(x[c], level=.95); r |= {c: K * e, c + "_L": K * lo, c + "_U": K * hi}
        rec.append(r)
F = pd.DataFrame(rec); F.to_csv(R / "results/figure2.csv", index=False); print(F.round(3).to_string())
plt.rcParams.update({"font.family": "serif", "font.serif": ["Palatino", "DejaVu Serif"], "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.unicode_minus": True})
fig, ax = plt.subplots(1, 2, figsize=(6.1, 2.9), sharey=True)
for a, c, col, mk, th in ((ax[0], "size", SIZE, "o", "dS"), (ax[1], "direction", DIR, "D", "dD")):
    a.axhline(0, color="#555555", lw=.8)
    for s, dx, face in (("strong", -.14, "white"), ("range", .14, col)):
        f = F[F.stage == s]; i = np.arange(5)
        a.errorbar(i + dx, f[c], yerr=[f[c] - f[c + "_L"], f[c + "_U"] - f[c]], fmt=mk, ms=5, mfc=face, mec=col, mew=1.1, ecolor=col, elinewidth=1)
    f = F[F.stage == "range"]; a.hlines(f[th], np.arange(5) - .33, np.arange(5) + .33, color=GREY, lw=.9, ls=(0, (3, 2)))
    a.set_xticks(range(5), HS); a.set_xlim(-.6, 4.6); a.tick_params(length=2.5, width=.6); a.text(0, 1.04, c.capitalize(), transform=a.transAxes, fontsize=10)
fig._F = F
ax[0].set_ylabel("Gain from adding the trend\n(log-score units × 10$^{3}$)"); fig.supxlabel("Forecast horizon (minutes)", fontsize=9, y=.03, va="bottom")
import figure2_labels as fl; fl.label(ax, F)
fig.tight_layout(pad=.3, w_pad=2); fig.savefig(P / "figure2.pdf")
def cell(v, d): return f"${v:.{d}f}$"
out = []
for which, name in (("all30", "Panel A. Thirty most traded contracts, chosen monthly"), ("ten", "Panel B. Ten contracts used in earlier work")):
    T = pd.read_csv(R / f"results/{which}/table3.csv"); out.append(r"\multicolumn{7}{@{}l}{\textit{%s}}\\[2pt]" % name)
    for r in T.itertuples():
        out.append(" & ".join([model.LABEL[r.stage], cell(r.loss, 3), cell(r.size, 2), cell(r.size_pct, 2), cell(r.direction, 3), cell(r.flip, 3), cell(100 * r.assets_pos, 0)]) + r"\\")
        out.append(" & ".join(["", "", f"({r.size_se:.2f})", f"[{r.pct_L:.2f}, {r.pct_U:.2f}]".replace("-", "$-$"), f"({r.direction_se:.3f})", f"({r.flip_se:.3f})", ""]) + r"\\[1pt]")
    if which == "all30": out.append(r"\midrule")
(P / "table3_body.tex").write_text("\n".join(out)); print("\n".join(out))
th = [json.loads((R / f"results/{w}/thresholds.json").read_text())["flip"] for w in ("all30", "ten")]
(P / "table3_note.tex").write_text(r"\newcommand{\FLIPNOTE}{the smallest value that matters is %.2f in Panel A and %.2f in Panel B}" % tuple(th))
