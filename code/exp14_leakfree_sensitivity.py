import pandas as pd, numpy as np
from scipy.stats import wilcoxon
C = pd.read_csv("e14_clips.csv")
LEAK = ["canieLTT", "huskydog3T", "foxWDFS", "pumaRW"]
def units(C):
    rows = []
    for (v, g, fam, f, s), d in C.groupby(["variant", "group", "family", "fold", "seed"]):
        r = dict(variant=v, group=g, family=fam, seed=s, calib=d.cal_xt.sum() / d.true_ss.sum(),
                 own=d.own_xt.sum() / d.true_ss.sum(), lat=d.own_lat.mean() / d.lat_true.mean(),
                 iou=d.own_iou.mean())
        dd = d[d.swap_xt.notna()]
        if len(dd): r["swap"] = dd.swap_xt.sum() / dd.true_ss.sum()
        rows.append(r)
    return pd.DataFrame(rows).groupby(["variant", "group", "family"]).mean(numeric_only=True).reset_index()
rng = np.random.default_rng(0)
def boot(df, col, n=10000):
    fams = df.family.unique(); by = {f: df[df.family == f][col].dropna().values for f in fams}; m = []
    for _ in range(n):
        m.append(np.concatenate([rng.choice(by[f], len(by[f])) for f in rng.choice(fams, len(fams))]).mean())
    return np.percentile(m, [2.5, 97.5])
for name, CC in [("ALL (as run, 24 groups)", C), ("LEAK-FREE (4 animals that share animations across families removed)", C[~C.character.isin(LEAK)])]:
    U = units(CC); b = U[U.variant == "infonce"].set_index("group"); n = U[U.variant == "no_body"].set_index("group")
    print("\n==", name, "| groups:", len(b))
    for col in ["calib", "own", "swap", "lat", "iou"]:
        lo, hi = boot(b.reset_index(), col); print(f"  body-code model {col:6s} {b[col].mean():.3f} [{lo:.3f}, {hi:.3f}]")
    lo, hi = boot(n.reset_index(), "own"); print(f"  no-body model   own    {n.own.mean():.3f} [{lo:.3f}, {hi:.3f}]")
    D = pd.DataFrame(dict(family=b.family, pred_minus_calib=b.own - b.calib, kept_share=b.own / b.calib,
                          body_minus_nobody=b.own - n.own, own_minus_swap=b.own - b.swap, lat_minus_1=b.lat - 1))
    ps = []
    for col in ["pred_minus_calib", "body_minus_nobody", "own_minus_swap", "lat_minus_1"]:
        lo, hi = boot(D.reset_index(), col); p = wilcoxon(D[col]).pvalue; ps.append(p)
        print(f"  {col:18s} {D[col].mean():+.3f} [{lo:+.3f}, {hi:+.3f}] above0 {(D[col] > 0).sum()}/{len(D)} p {p:.2g}")
    o = np.argsort(ps); adj = np.empty(4); run = 0
    for k, i in enumerate(o): run = max(run, (4 - k) * ps[i]); adj[i] = min(1, run)
    print("  Holm:", dict(zip(["pred_minus_calib", "body_minus_nobody", "own_minus_swap", "lat_minus_1"], adj.round(4))))
    print("  share of calibration kept by predictor:", round(b.own.mean() / b.calib.mean(), 3))
    fm = D.groupby("family")[["pred_minus_calib", "body_minus_nobody"]].mean(); print(fm.round(3).to_string())
