import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
T = pd.read_csv("fx_headline.csv"); A = pd.read_csv("fx_units_absolute.csv")
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SER = {"F0": "#8a8984", "F1": "#2a78d6", "F2": "#eb6834", "F3": "#1baf7a"}
MK = {"F1": "o", "F2": "s", "F3": "D"}
LAB = {"F0": "F0 baseline", "F1": "F1 learns rank", "F2": "F2 uses predicted rank", "F3": "F3 true rank (oracle)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw=dict(width_ratios=[0.8, 1.2]), facecolor=BG)
for ax in (a, b): ax.set_facecolor(BG); ax.set_axisbelow(True)
a.grid(axis="x", color=GRID, lw=0.8); a.axvline(0, color=INK2, lw=0.9)
y = np.arange(len(T))[::-1]
for yi, r in zip(y, T.itertuples()):
    a.plot([r.lo, r.hi], [yi, yi], color=SER[r.arm], lw=2, solid_capstyle="round")
    a.scatter(r.jump_diff, yi, color=SER[r.arm], marker=MK[r.arm], s=42, edgecolor=BG, linewidth=1, zorder=3)
    a.text(r.hi + 0.02, yi, "*" if r.p_holm < 0.05 else "", va="center", fontsize=10, color=INK)
a.set_yticks(y); a.set_yticklabels([LAB[x] for x in T.arm]); a.set_ylim(-0.7, len(T) - 0.4)
a.set_xlabel("Change in jump gain vs F0"); a.set_title("A  Gain over baseline", loc="left", fontsize=10, fontweight="bold", color=INK)
a.text(0.99, 0.02, "* Holm p < 0.05", transform=a.transAxes, ha="right", fontsize=7.5, color=INK2)
# B: per body plan, ordered by true twin gap (small -> large)
order = ["limbless", "multilimb", "biped", "disjointed", "quadruped", "blob"]
M = A.groupby("morph")[["F0", "F1", "F2", "F3"]].mean().loc[order]
x = np.arange(len(order)); w = 0.2
b.grid(axis="y", color=GRID, lw=0.8); b.axhline(0, color=INK2, lw=0.9); b.axhline(1, color=INK2, lw=0.8, ls=":")
for i, arm in enumerate(["F0", "F1", "F2", "F3"]):
    b.bar(x + (i - 1.5) * w, M[arm], width=w * 0.92, color=SER[arm], label=LAB[arm], edgecolor=BG, linewidth=0.6)
b.set_xticks(x); b.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
b.set_ylabel("Jump gain (1 = full twin difference)"); b.set_title("B  By body plan (smallest gap left)", loc="left", fontsize=10, fontweight="bold", color=INK)
b.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
b.set_ylim(-0.25, 1.65)
fig.text(0.01, -0.03, "18 held-out units, 3 seeds averaged per unit; 95% CIs from a body-plan-level bootstrap.", fontsize=7.5, color=INK2)
fig.tight_layout(w_pad=1.5)
fig.savefig("fig_fx.png", dpi=220, facecolor=BG, bbox_inches="tight"); fig.savefig("fig_fx.pdf", facecolor=BG, bbox_inches="tight")
