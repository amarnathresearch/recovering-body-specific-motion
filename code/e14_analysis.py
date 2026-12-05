# ===== exp14 statistics: unit = motion group (seeds averaged), two-level bootstrap (family -> group) =====
import glob, zipfile
import numpy as np, pandas as pd

U = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("e14_runs/*__units.csv"))], ignore_index=True)
C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("e14_runs/*__clips.csv"))], ignore_index=True)
U.to_csv("e14_units_by_run.csv", index=False); C.to_csv("e14_clips.csv", index=False)
cols = [c for c in U.columns if c not in ("group", "family", "variant", "fold", "seed", "n_clips")]
A = U.groupby(["variant", "group", "family"])[cols].mean().reset_index()
A.to_csv("e14_units.csv", index=False)
nb, bd = A[A.variant == "no_body"].set_index("group"), A[A.variant == "infonce"].set_index("group")
g = sorted(set(nb.index) & set(bd.index))
D = pd.DataFrame(dict(family=bd.loc[g, "family"],
                      pred_minus_calib=bd.loc[g, "own_gain"] - bd.loc[g, "calib_gain"],
                      latratio_minus_1=bd.loc[g, "own_latratio"] - 1,
                      body_minus_nobody=bd.loc[g, "own_gain"] - nb.loc[g, "own_gain"],
                      own_minus_swap=bd.loc[g, "own_gain"] - bd.loc[g, "swap_gain"]), index=g)
tests = [("Predicted gain minus decoder calibration (body-code model)", "pred_minus_calib"),
         ("Latent ratio minus 1 (body-code model)", "latratio_minus_1"),
         ("Body-code model minus no-body model (predicted gain)", "body_minus_nobody"),
         ("Own body code minus swapped code (predicted gain)", "own_minus_swap")]
rows = []
for name, col in tests:
    m, lo, hi = boot2(D.reset_index(), col)
    rows.append(dict(test=name, mean=m, ci_lo=lo, ci_hi=hi, units_below_0=int((D[col] < 0).sum()),
                     n_units=int(D[col].notna().sum()), p_wilcoxon=wilcox(D[col])))
S = pd.DataFrame(rows); S["p_holm"] = holm(S.p_wilcoxon.values)
S.to_csv("e14_summary.csv", index=False)
print("Absolute values (mean over units, 95% two-level bootstrap CI):")
for v, d in A.groupby("variant"):
    for col in ["calib_gain", "own_gain", "swap_gain", "own_latratio", "own_iou"]:
        if col in d and d[col].notna().any():
            m, lo, hi = boot2(d, col)
            print(f"  {v:8s} {col:13s} {m:6.3f} [{lo:6.3f}, {hi:6.3f}]")
m, lo, hi = boot2(bd.loc[g].assign(x=bd.loc[g, "own_gain_loo"] - bd.loc[g, "calib_gain_loo"]).reset_index(), "x")
print(f"  sensitivity, leave-one-out centring: predicted minus calibration {m:.3f} [{lo:.3f}, {hi:.3f}]")
print("\nPaired tests over", len(D), "motion groups (Holm over the four):")
print(S.round(4).to_string(index=False))
R = U[U.variant == "infonce"]
print(f"\nRuns with latent ratio below 1: {(R.groupby(['fold', 'seed']).own_latratio.mean() < 1).sum()} / "
      f"{R.groupby(['fold', 'seed']).ngroups}")
print("\nBy family (body-code model):")
print(A[A.variant == "infonce"].groupby("family")[["calib_gain", "own_gain", "own_latratio"]].mean().round(3).to_string())
print("\nBy moment (body-code model, predicted gain | decoder calibration):")
for name in MOMENTS:
    print(f"  {name:4s} {A[A.variant == 'infonce'][f'own_gain_{name}'].mean():6.3f} | "
          f"{A[A.variant == 'infonce'][f'calib_gain_{name}'].mean():6.3f}")
Cb = C[(C.variant == "infonce") & C.own_xt.notna()]
print("\nBy action (body-code model, clips pooled):")
print(Cb.groupby("action").apply(lambda d: pd.Series(dict(
    calib_gain=d.cal_xt.sum() / d.true_ss.sum(), pred_gain=d.own_xt.sum() / d.true_ss.sum(),
    latent_ratio=d.own_lat.mean() / d.lat_true.mean(), clips=len(d)))).round(3).to_string())
with zipfile.ZipFile("exp14_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["e14_config.json", "e14_summary.csv", "e14_units.csv", "e14_units_by_run.csv", "e14_clips.csv"] + \
             sorted(glob.glob("e14_runs/*__hist.csv")):
        z.write(f)
print("\nSaved exp14_results.zip: attach it in the chat.")
