import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = pd.read_csv("steps.csv"); U = pd.read_csv("units_final.csv")
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1]), facecolor=BG)
for ax in (a, b):
    ax.set_facecolor(BG); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
# ---- A: share of the true twin difference kept at each stage, per rollout step (mean +- sd over 15 runs)
st = S[S.step.between(6, 12)]
series = [("gain_S0", "Encoder, true frames", "-"), ("gain_S3_dec_on_true_latent", "Decoder, true latents", "--"),
          ("gain_S2", "Predicted latent", "-"), ("gain_S3", "Decoded prediction", "-.")]
for (col, lab, ls), c in zip(series, SER[:4]):
    g = st.groupby("step")[col]; m, sd = g.mean(), g.std()
    a.fill_between(m.index, m - sd, m + sd, color=c, alpha=0.13, lw=0)
    a.plot(m.index, m, ls, color=c, lw=2, marker="o", ms=4.5, mec=BG, mew=1)
a.axhline(1, color=INK2, lw=0.8, ls=":"); a.axhline(0, color=INK2, lw=0.8)
from matplotlib.lines import Line2D
a.legend(handles=[Line2D([0], [0], color=c, ls=ls, lw=2, marker="o", ms=4) for (col, lab, ls), c in zip(series, SER[:4])], labels=[lab for _, lab, _ in series], loc="lower left", fontsize=7, frameon=False, ncol=2, handlelength=2.6)
a.set_ylim(-0.55, 1.35); a.set_xticks(range(6, 13))
a.set_xlabel("Rollout step (jump peak at steps 8–10)"); a.set_ylabel("Share of true twin difference kept")
a.set_title("A  Where the twin difference is lost", loc="left", fontsize=10, color=INK, fontweight="bold")
a.set_xlim(5.8, 12.2)
a.text(5.9, 1.04, "full difference", fontsize=7.5, color=INK2)
# ---- B: per unit, decoded jump gain vs the true twin gap, by body plan
marks = ["o", "s", "^", "D", "v", "P"]
order = U.groupby("morph").twin_true_px.mean().sort_values().index
for (mo, c, mk) in zip(order, SER, marks):
    d = U[U.morph == mo]
    b.scatter(d.twin_true_px, d.jump_gain, s=38, color=c, marker=mk, edgecolor=BG, linewidth=1, zorder=3, label=mo)
b.axhline(1, color=INK2, lw=0.8, ls=":"); b.axhline(0, color=INK2, lw=0.8)
b.set_xlabel("True twin jump gap (px, 64-px render)"); b.set_ylabel("Jump gain in decoded frames")
b.set_title("B  Smaller body effects are lost", loc="left", fontsize=10, color=INK, fontweight="bold")
b.set_ylim(-0.75, 1.55); b.set_xlim(1.2, 3.45)
b.legend(loc="lower right", fontsize=7, frameon=False, ncol=2, handletextpad=0.2, columnspacing=0.8)
b.text(1.25, 1.45, "18 units (5 seeds averaged each)\nSpearman \u03c1 = 0.87", fontsize=7.5, color=INK2, va="top")
fig.tight_layout(w_pad=2)
fig.savefig("fig_main.png", dpi=220, facecolor=BG); fig.savefig("fig_main.pdf", facecolor=BG)
