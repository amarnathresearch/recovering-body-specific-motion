import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
T = pd.read_csv("cf_headline.csv")
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"B": "#2a78d6", "C": "#eb6834", "D": "#1baf7a"}
MK = {"B": "o", "C": "s", "D": "D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
lab = {"B_5.0_0.0": "B pixel, weak", "B_20.0_0.0": "B pixel, medium", "B_80.0_0.0": "B pixel, strong",
       "C_0.0_2.5": "C latent, weak", "C_0.0_10.0": "C latent, medium", "C_0.0_40.0": "C latent, strong", "D_20.0_10.0": "D both"}
y = np.arange(len(T))[::-1]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, facecolor=BG)
for ax in (a, b):
    ax.set_facecolor(BG); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.axvline(0, color=INK2, lw=0.9)
# jump gain CI from hierarchical bootstrap
for yi, r in zip(y, T.itertuples()):
    k = r.config[0]
    a.plot([r.ci_low, r.ci_high], [yi, yi], color=COL[k], lw=2, solid_capstyle="round")
    a.scatter(r.jump_gain_diff, yi, color=COL[k], marker=MK[k], s=40, edgecolor=BG, linewidth=1, zorder=3)
    star = "  *" if r.p_holm < 0.05 else ""
    a.text(r.ci_high + 0.01, yi, star, va="center", color=INK, fontsize=10)
    lo, hi = [float(v) for v in r.colour_ci.split(" to ")]
    b.plot([lo, hi], [yi, yi], color=COL[k], lw=2, solid_capstyle="round")
    b.scatter(r.colour_diff, yi, color=COL[k], marker=MK[k], s=40, edgecolor=BG, linewidth=1, zorder=3)
a.set_yticks(y); a.set_yticklabels([lab[c] for c in T.config])
a.set_xlabel("Change in jump gain vs arm A"); b.set_xlabel("Change in colour-only swap shift (px)")
a.set_title("A  Twin jump difference recovered", loc="left", fontsize=10, color=INK, fontweight="bold")
b.set_title("B  Reaction to colour alone", loc="left", fontsize=10, color=INK, fontweight="bold")
a.set_ylim(-1.2, len(T) - 0.5); a.text(0.99, 0.015, "* Holm-adjusted p < 0.05", transform=a.transAxes, ha="right", fontsize=7.5, color=INK2)
b.text(0.02, 0.015, "left of 0 = less colour shortcut (all p < 0.05, Holm)", transform=b.transAxes, fontsize=7.5, color=INK2)
fig.text(0.01, -0.02, "18 held-out units, 3 seeds averaged per unit; 95% CIs from a body-plan-level bootstrap.", fontsize=7.5, color=INK2)
fig.tight_layout(w_pad=1.5)
fig.savefig("fig_cf.png", dpi=220, facecolor=BG, bbox_inches="tight"); fig.savefig("fig_cf.pdf", facecolor=BG, bbox_inches="tight")
