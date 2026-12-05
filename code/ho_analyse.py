import pandas as pd, numpy as np
from scipy.stats import wilcoxon
C = pd.read_csv("ho_clips_seeds0-1-2.csv"); H = pd.read_csv("ho_heads_seeds0-1-2.csv"); R = pd.read_csv("ho_runs_seeds0-1-2.csv")
def slope(a, b): return float((a * b).sum() / (b ** 2).sum()) if (b ** 2).sum() > 0 else np.nan
def between(d, col, key):
    p = d.pivot_table(index=key, columns="material", values=col, aggfunc="mean").dropna()
    f, s, b = p["m2_firm"], p["m3_soft"], p["m4_bouncy"]
    return float(((f < s) & (s < b)).mean()), float(((s - f) / (b - f)).median())
rows = []
for (arm, fold, seed, morph, unit), d in C.groupby(["arm", "fold", "seed", "morph", "unit"]):
    bd, pd_ = between(d, "decoded_peak_c", "set"); bt, pt = between(d, "peak_c", "set")
    so, se = d[d.material == "m3_soft"], d[d.material != "m3_soft"]
    row = dict(arm=arm, fold=fold, seed=seed, morph=morph, unit=unit, jump=slope(d.decoded_peak_c, d.peak_c),
               jump_soft=slope(so.decoded_peak_c, so.peak_c), jump_seen=slope(se.decoded_peak_c, se.peak_c),
               between_dec=bd, pos_dec=pd_, between_true=bt, pos_true=pt)
    h = H[(H.arm == arm) & (H.fold == fold) & (H.seed == seed) & (H.unit == unit)]
    if arm == "F1" and len(h):
        row["between_head"], row["pos_head"] = between(h, "head_c", "look")
        for m in ["m1_stiff", "m2_firm", "m3_soft", "m4_bouncy"]:
            row[f"head_{m}"] = h[h.material == m].head_c.mean()
    rows.append(row)
G = pd.DataFrame(rows)
rng = np.random.default_rng(0)
def hboot(U, col, n=10000):
    ms = U.morph.unique(); by = {m: U[U.morph == m][col].values for m in ms}; v = []
    for _ in range(n):
        pick = rng.choice(ms, len(ms)); v.append(np.mean([rng.choice(by[m], len(by[m])).mean() for m in pick]))
    return np.percentile(v, [2.5, 97.5])
U = G.groupby(["arm", "morph", "unit"]).mean(numeric_only=True).reset_index()
U.to_csv("ho_units_absolute.csv", index=False)
cols = ["jump", "jump_soft", "jump_seen", "between_dec", "pos_dec", "between_true", "pos_true", "between_head", "pos_head",
        "head_m1_stiff", "head_m2_firm", "head_m3_soft", "head_m4_bouncy"]
print("Unit-level absolute values (18 units, seeds averaged), mean [95% body-plan bootstrap CI]:")
for arm in ["F0", "F1"]:
    for c in cols:
        x = U[U.arm == arm]
        if x[c].notna().any():
            lo, hi = hboot(x, c); print(f"  {arm} {c:15s} {x[c].mean():7.3f} [{lo:7.3f}, {hi:7.3f}]")
a, b = U[U.arm == "F1"].set_index("unit"), U[U.arm == "F0"].set_index("unit")
D = (a[["jump", "jump_soft", "jump_seen", "between_dec", "pos_dec"]] - b[["jump", "jump_soft", "jump_seen", "between_dec", "pos_dec"]]).join(a[["morph"]]).reset_index()
D.to_csv("ho_units_paired.csv", index=False)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for k, i in enumerate(o): run = max(run, (len(p) - k) * p[i]); adj[i] = min(1, run)
    return adj
out = []
for c, name in [("jump", "jump gain, all 4 materials"), ("jump_soft", "jump gain, unseen soft twins"), ("between_dec", "soft placed between firm and bouncy (predicted jump)")]:
    lo, hi = hboot(D, c); out.append(dict(test=f"F1 - F0: {name}", diff=D[c].mean(), lo=lo, hi=hi, better=f"{(D[c] > 0).sum()}/18", p=wilcoxon(D[c]).pvalue))
S = pd.DataFrame(out); S["p_holm"] = holm(S.p); print("\nPrimary paired tests (unit level, Holm over 3):"); print(S.round(4).to_string(index=False))
f1 = U[U.arm == "F1"]
for c, chance in [("between_head", 1 / 6), ("between_dec", 1 / 6)]:
    x = f1[c] - chance; print(f"F1 {c} vs chance 1/6: mean {f1[c].mean():.3f}, units above {int((x > 0).sum())}/18, p {wilcoxon(x).pvalue:.2g}")
x = U[U.arm == "F0"].between_dec - 1 / 6; print(f"F0 between_dec vs chance: mean {U[U.arm=='F0'].between_dec.mean():.3f}, p {wilcoxon(x).pvalue:.2g}")
print("\nBy body plan:"); print(U.pivot_table(index="morph", columns="arm", values=["jump", "jump_soft", "between_dec"]).round(2).to_string())
print("\nRuns where F1 > F0 (jump gain, all):", int((R[R.arm=='F1'].set_index(['fold','seed']).jump_gain > R[R.arm=='F0'].set_index(['fold','seed']).jump_gain).sum()), "/ 9")
# comparison with exp12 (soft seen in training): same folds, seeds, unit definition
X = pd.read_csv("fxclips.csv")
g12 = X.groupby(["arm", "fold", "seed", "morph", "unit"]).apply(lambda d: pd.Series(dict(jump=slope(d.decoded_peak_c, d.peak_c),
        jump_soft=slope(d[d.material == "m3_soft"].decoded_peak_c, d[d.material == "m3_soft"].peak_c)))).reset_index()
U12 = g12.groupby(["arm", "morph", "unit"]).mean(numeric_only=True).reset_index()
print("\nexp12 (soft SEEN) vs exp13 (soft UNSEEN), unit level:")
for arm in ["F0", "F1"]:
    s12, s13 = U12[U12.arm == arm].set_index("unit"), U[U.arm == arm].set_index("unit")
    for c in ["jump", "jump_soft"]:
        d = (s13[c] - s12[c]).dropna(); dd = d.to_frame("x").join(s13[["morph"]]).reset_index(); lo, hi = hboot(dd, "x")
        print(f"  {arm} {c:9s} exp12 {s12[c].mean():.3f} | exp13 {s13[c].mean():.3f} | diff {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] p {wilcoxon(d).pvalue:.3f}")
