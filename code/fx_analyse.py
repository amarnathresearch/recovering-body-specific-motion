import pandas as pd, numpy as np
from scipy.stats import wilcoxon
C = pd.read_csv("fxclips.csv"); R = pd.read_csv("fxruns.csv")
print("clips", len(C), "runs", len(R), "arms", sorted(C.arm.unique()), "units", C.unit.nunique())
def slope(a, b): return float((a * b).sum() / (b ** 2).sum())
g = C.groupby(["arm", "fold", "seed", "morph", "unit"]).apply(lambda d: pd.Series(dict(
    jump_gain=slope(d.decoded_peak_c, d.peak_c), swap=slope(d.swap_shift, d.swap_true_gap),
    colour=d.appearance_swap_shift.abs().mean()))).reset_index()
rng = np.random.default_rng(0)
def hboot(U, col, n=10000):
    ms = U.morph.unique(); v = []
    for _ in range(n):
        pick = rng.choice(ms, len(ms)); v.append(np.mean([rng.choice(U[U.morph == m][col].values, 3).mean() for m in pick]))
    return np.percentile(v, [2.5, 97.5])
def unit_diff(a, b):
    xa = g[g.arm == a].set_index(["fold", "seed", "unit"]); xb = g[g.arm == b].set_index(["fold", "seed", "unit"])
    d = (xa[["jump_gain", "swap", "colour"]] - xb[["jump_gain", "swap", "colour"]]).join(xa[["morph"]]).reset_index()
    return d.groupby(["morph", "unit"])[["jump_gain", "swap", "colour"]].mean().reset_index()
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj
rows = []
for arm in ["F1", "F2", "F3"]:
    U = unit_diff(arm, "F0"); lo, hi = hboot(U, "jump_gain"); slo, shi = hboot(U, "swap"); clo, chi = hboot(U, "colour")
    rows.append(dict(arm=arm, jump_diff=U.jump_gain.mean(), lo=lo, hi=hi, units_better=int((U.jump_gain > 0).sum()), p=wilcoxon(U.jump_gain).pvalue,
                     swap_diff=U.swap.mean(), swap_ci=f"{slo:.2f} to {shi:.2f}", colour_diff=U.colour.mean(), colour_ci=f"{clo:.2f} to {chi:.2f}",
                     colour_units_better=int((U.colour < 0).sum()), p_colour=wilcoxon(U.colour).pvalue))
T = pd.DataFrame(rows); T["p_holm"] = holm(T.p); T["p_colour_holm"] = holm(T.p_colour)
pd.set_option("display.width", 250); print("\nUnit level vs F0 (18 units, 3 seeds averaged per unit):"); print(T.round(4).to_string(index=False))
T.to_csv("fx_headline.csv", index=False)
print("\nBetween arms (unit level, jump gain):")
for a, b in [("F1", "F3"), ("F2", "F3"), ("F1", "F2")]:
    U = unit_diff(a, b); lo, hi = hboot(U, "jump_gain")
    print(f"  {a} - {b}: {U.jump_gain.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], {a} better in {(U.jump_gain > 0).sum()}/18, p {wilcoxon(U.jump_gain).pvalue:.3f}")
# absolute unit-level + v4
A = g.groupby(["arm", "morph", "unit"]).jump_gain.mean().unstack("arm").reset_index()
V4 = pd.read_csv("units_final.csv")[["unit", "jump_gain"]].rename(columns={"jump_gain": "v4"})
A = A.merge(V4, on="unit")
print("\nUnit-level jump gain (absolute):", {c: round(A[c].mean(), 3) for c in ["v4", "F0", "F1", "F2", "F3"]})
for c in ["F0", "F1", "F2", "F3"]:
    d = A[c] - A.v4; print(f"  {c} - v4: {d.mean():+.3f}, better in {(d > 0).sum()}/18, p {wilcoxon(d).pvalue:.3f}")
print("\nBy body plan:"); print(A.groupby("morph")[["v4", "F0", "F1", "F2", "F3"]].mean().round(2).to_string())
A.to_csv("fx_units_absolute.csv", index=False)
# run-level paired (9) for secondary measures
cols = ["jump_gain", "peak_pair_norm_ratio", "peak_pair_cos", "S3_decoded_gain", "iou", "twin_match", "rank_probe_all4", "appearance_swap_shift_px", "self_swap_shift_px"]
B = R[R.arm == "F0"].set_index(["fold", "seed"])
print("\nRun level, paired vs F0 (mean diff, wins/9, Wilcoxon p):")
out = []
for arm in ["F1", "F2", "F3"]:
    x = R[R.arm == arm].set_index(["fold", "seed"])
    for c in cols:
        d = x[c] - B[c]; p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        out.append(dict(arm=arm, measure=c, diff=d.mean(), higher=int((d > 0).sum()), p=p))
O = pd.DataFrame(out); O.to_csv("fx_paired_runs.csv", index=False)
print(O.pivot(index="measure", columns="arm", values="diff").round(3).to_string())
print(O.pivot(index="measure", columns="arm", values="higher").to_string())
print(O.pivot(index="measure", columns="arm", values="p").round(3).to_string())
print("\nAbsolute run means:"); print(R.groupby("arm")[cols + ["rank_head_all4"]].agg(["mean", "std"]).round(3).T.to_string())
# F0 replicates v4? same fold & seeds 0-2
v4r = pd.read_csv("runs.csv"); v4r = v4r[v4r.seed.isin([0, 1, 2])].set_index(["fold", "seed"])
for c in ["jump_gain", "iou", "twin_match"]:
    d = B[c] - v4r[c]; print(f"F0 - v4 (same 9 runs) {c}: {d.mean():+.3f}, p {wilcoxon(d).pvalue:.3f}")
