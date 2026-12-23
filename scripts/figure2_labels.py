"""Direct labels for Figure 2, placed from the data."""
GREY = "#8A8A8A"
def label(ax, F):
    a = ax[0]; w, r = (F[(F.stage == s) & (F.h == 15)].iloc[0] for s in ("strong", "range")); top = a.get_ylim()[1]
    a.annotate("without range", (-.14, w["size_U"] - .06 * top), (.45, w["size_U"] - .10 * top), fontsize=8, arrowprops=dict(arrowstyle="-", lw=.5, color=GREY))
    a.annotate("with range", (.14, r["size_U"]), (.45, r["size_U"] + .07 * top), fontsize=8, arrowprops=dict(arrowstyle="-", lw=.5, color=GREY))
    d = F[(F.stage == "range")].dD.iloc[0]
    ax[1].text(4.55, d + .05 * top, "dashes: smallest gain that matters", fontsize=8, color="#666666", ha="right")
