import pandas as pd, numpy as np
from scipy.stats import wilcoxon
C = pd.read_csv("cfclips.csv"); R = pd.read_csv("cfruns.csv")
print("clip rows", len(C), "| runs", len(R), "| configs", C.config.nunique(), "| units", C.unit.nunique())
def slope(a, b): return float((a * b).sum() / (b ** 2).sum())
g = C.groupby(["config", "fold", "seed", "morph", "unit"]).apply(lambda d: pd.Series(dict(
    jump_gain=slope(d.decoded_peak_c, d.peak_c), swap=slope(d.swap_shift, d.swap_true_gap),
    colour=d.appearance_swap_shift.abs().mean(), selfswap=d.self_swap_shift.abs().mean()))).reset_index()
A = g[g.config.str.startswith("A")].set_index(["fold", "seed", "unit"])
rng = np.random.default_rng(0)
def hboot(Ud, col, n=10000):
    ms = Ud.morph.unique(); v = []
    for _ in range(n):
        pick = rng.choice(ms, len(ms)); v.append(np.mean([rng.choice(Ud[Ud.morph == m][col].values, 3).mean() for m in pick]))
    return np.percentile(v, [2.5, 97.5])
out = []
order = ["B_5.0_0.0", "B_20.0_0.0", "B_80.0_0.0", "C_0.0_2.5", "C_0.0_10.0", "C_0.0_40.0", "D_20.0_10.0"]
units_d = {}
for cfg in order:
    x = g[g.config == cfg].set_index(["fold", "seed", "unit"])
    d = (x[["jump_gain", "swap", "colour"]] - A[["jump_gain", "swap", "colour"]]).join(x[["morph"]]).reset_index()
    U = d.groupby(["morph", "unit"])[["jump_gain", "swap", "colour"]].mean().reset_index()   # seeds averaged within unit
    units_d[cfg] = U
    lo, hi = hboot(U, "jump_gain"); clo, chi = hboot(U, "colour")
    p = wilcoxon(U.jump_gain).pvalue; pc = wilcoxon(U.colour).pvalue
    out.append(dict(config=cfg, jump_gain_diff=U.jump_gain.mean(), ci_low=lo, ci_high=hi, units_better=(U.jump_gain > 0).sum(), p=p,
                    colour_diff=U.colour.mean(), colour_ci=f"{clo:.2f} to {chi:.2f}", colour_units_better=(U.colour < 0).sum(), p_colour=pc))
T = pd.DataFrame(out)
# Holm over the 7 primary comparisons
o = np.argsort(T.p.values); m = len(T); adj = np.empty(m); run = 0
for r, i in enumerate(o): run = max(run, min(1, (m - r) * T.p.values[i])); adj[i] = run
T["p_holm"] = adj
o = np.argsort(T.p_colour.values); adjc = np.empty(m); run = 0
for r, i in enumerate(o): run = max(run, min(1, (m - r) * T.p_colour.values[i])); adjc[i] = run
T["p_colour_holm"] = adjc
pd.set_option("display.width", 250)
print("\nUnit level (18 units, seeds averaged within unit), paired against arm A:")
print(T.round(3).to_string(index=False)); T.to_csv("cf_headline.csv", index=False)
# arm A absolute and D absolute at unit level, and v4 comparison by unit
Ua = g[g.config.str.startswith("A")].groupby(["morph", "unit"]).jump_gain.mean().reset_index()
Ud = g[g.config == "D_20.0_10.0"].groupby(["morph", "unit"]).jump_gain.mean().reset_index()
Ub = g[g.config == "B_80.0_0.0"].groupby(["morph", "unit"]).jump_gain.mean().reset_index()
V4 = pd.read_csv("units_final.csv")[["unit", "jump_gain"]].rename(columns={"jump_gain": "v4"})
M = Ua.rename(columns={"jump_gain": "A"}).merge(Ud.rename(columns={"jump_gain": "D"}), on=["morph", "unit"]).merge(
    Ub.rename(columns={"jump_gain": "B80"}), on=["morph", "unit"]).merge(V4, on="unit")
print("\nUnit-level jump gain (absolute): A %.3f | B80 %.3f | D %.3f | v4 baseline %.3f" % (M.A.mean(), M.B80.mean(), M.D.mean(), M.v4.mean()))
for col in ["A", "D", "B80"]:
    d = M[col] - M.v4; print(f"  {col} - v4: mean {d.mean():+.3f}, units better {(d > 0).sum()}/18, Wilcoxon p {wilcoxon(d).pvalue:.3f}")
print("\nPer body plan (unit-level jump gain): ")
print(M.groupby("morph")[["v4", "A", "B80", "D"]].mean().round(2).to_string())
# B strong vs C strong, paired by unit
d = units_d["B_80.0_0.0"].jump_gain.values - units_d["C_0.0_40.0"].jump_gain.values
print(f"\nB strong - C strong (jump gain gain over A): mean {d.mean():+.3f}, p {wilcoxon(d).pvalue:.3f}")
d = units_d["D_20.0_10.0"].jump_gain.values - units_d["B_80.0_0.0"].jump_gain.values
print(f"D - B strong: mean {d.mean():+.3f}, p {wilcoxon(d).pvalue:.3f}")
M.to_csv("cf_units_absolute.csv", index=False)
# IoU per config vs A (run level)
iou = R.pivot_table(index=["fold", "seed"], columns="config", values="iou")
print("\nIoU change vs A (run level, mean and worst):")
for cfg in order: dd = iou[cfg] - iou["A_0.0_0.0"]; print(f"  {cfg}: {dd.mean():+.3f} (worst {dd.min():+.3f})")
