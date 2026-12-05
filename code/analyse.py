import pandas as pd, numpy as np, json
C = pd.read_csv("clips.csv"); S = pd.read_csv("steps.csv"); R = pd.read_csv("runs.csv")
def slope(a, b): return float((a * b).sum() / (b ** 2).sum())
# ---- per unit x seed, then average seeds within unit (as in the ToonTwins statistics)
def per_us(g):
    return pd.Series(dict(
        jump_gain=slope(g.decoded_peak_c, g.peak_c),
        dec_true_latent_gain=slope(g.decoded_peak_c_from_true_latent, g.peak_c),
        twin_swap_slope=slope(g.swap_shift, g.swap_true_gap),
        self_swap_px=g.self_swap_shift.abs().mean(),
        appearance_swap_px=g.appearance_swap_shift.abs().mean(),
        nontwin_swap_px=g.nontwin_swap_shift.abs().mean(),
        nontwin_true_px=g.nontwin_true_gap.abs().mean(),
        twin_true_px=g.swap_true_gap.abs().mean(), twin_swap_px=g.swap_shift.abs().mean()))
US = C.groupby(["morph", "unit", "seed"]).apply(per_us).reset_index()
U = US.groupby(["morph", "unit"]).mean(numeric_only=True).drop(columns="seed").reset_index()
U["nontwin_ratio"] = U.nontwin_swap_px / U.nontwin_true_px
U["appearance_over_self"] = U.appearance_swap_px / U.self_swap_px
# ---- hierarchical bootstrap: resample body plans (6), then shapes within each (3)
rng = np.random.default_rng(0); morphs = U.morph.unique()
def hboot(col, n=10000):
    v = []
    for _ in range(n):
        ms = rng.choice(morphs, len(morphs))
        vals = [rng.choice(U[U.morph == m][col].values, 3).mean() for m in ms]
        v.append(np.mean(vals))
    return np.percentile(v, [2.5, 97.5])
metrics = ["jump_gain", "dec_true_latent_gain", "twin_swap_slope", "self_swap_px", "appearance_swap_px",
           "appearance_over_self", "twin_swap_px", "twin_true_px", "nontwin_swap_px", "nontwin_true_px", "nontwin_ratio"]
out = []
for m in metrics:
    lo, hi = hboot(m); out.append(dict(metric=m, mean=U[m].mean(), ci_low=lo, ci_high=hi))
T = pd.DataFrame(out); T.to_csv("headline_hboot.csv", index=False)
print("Headline (18 units, seeds averaged within unit; 95% CI from body-plan-level bootstrap):")
print(T.round(3).to_string(index=False))
# appearance vs self: paired within unit, sign test over 18 units
d = U.appearance_swap_px - U.self_swap_px
print(f"\nappearance > self swap in {(d > 0).sum()}/18 units")
print("\nPer body plan (mean of its 3 shapes):")
M = U.groupby("morph")[["jump_gain", "dec_true_latent_gain", "twin_swap_slope", "twin_true_px", "nontwin_ratio", "appearance_over_self"]].mean()
print(M.round(2).to_string()); M.to_csv("per_bodyplan.csv")
U.to_csv("units_final.csv", index=False)
# ---- per-step curves across 15 runs
cols = ["gain_S0", "gain_S2", "gain_S3", "gain_S3_dec_on_true_latent", "pair_err", "pair_norm_ratio", "pair_cos", "latent_pred_err", "latent_twin_spread", "r2_S2"]
G = S.groupby("step")[cols].agg(["mean", "min", "max"])
print("\nPer step, mean over 15 runs (steps 6-12):")
print(S[S.step.between(6, 12)].groupby("step")[cols].mean().round(2).to_string())
S.groupby("step")[cols].agg(["mean", "std"]).to_csv("steps_summary.csv")
# share of runs where the predicted twin difference is shrunk at the jump peak (steps 8-10)
pk = S[S.step.between(8, 10)].groupby(["fold", "seed"])[["pair_norm_ratio", "pair_cos", "pair_err", "gain_S3_dec_on_true_latent", "gain_S3"]].mean()
print(f"\nJump peak (steps 8-10), per run: size ratio < 1 in {(pk.pair_norm_ratio < 1).sum()}/15 runs; "
      f"ratio mean {pk.pair_norm_ratio.mean():.2f} (min {pk.pair_norm_ratio.min():.2f}, max {pk.pair_norm_ratio.max():.2f}); "
      f"cos mean {pk.pair_cos.mean():.2f}; E_pair mean {pk.pair_err.mean():.2f}")
print(f"decoder on true latents gain at peak: mean {pk.gain_S3_dec_on_true_latent.mean():.2f} (min {pk.gain_S3_dec_on_true_latent.min():.2f}); "
      f"on predicted: {pk.gain_S3.mean():.2f}")
pk.to_csv("peak_per_run.csv")
# ---- material pairs (6 distinct)
pairs = [("m1_stiff", "m2_firm"), ("m2_firm", "m3_soft"), ("m3_soft", "m4_bouncy"), ("m1_stiff", "m3_soft"), ("m2_firm", "m4_bouncy"), ("m1_stiff", "m4_bouncy")]
print("\nSwap slope by material pair (mean, min, max over 15 runs):")
for a, b in pairs:
    v = R[f"swap_slope_{a}_to_{b}"]; print(f"  {a:9s} <-> {b:10s}: {v.mean():.2f} ({v.min():.2f} to {v.max():.2f})")
print("\nBody code: linear R2 trained %.2f +- %.2f vs random %.2f; MLP trained %.2f vs random %.2f; trained < random (MLP) in %d/15 runs" % (
    R.S1_code_linear_r2.mean(), R.S1_code_linear_r2.std(), R.S1_code_linear_r2_rand.mean(), R.S1_code_mlp_r2.mean(), R.S1_code_mlp_r2_rand.mean(),
    (R.S1_code_mlp_r2 < R.S1_code_mlp_r2_rand).sum()))
print("pred-latent R2 < 0 in %d/15 runs" % (R.S2_pred_latent_r2 < 0).sum())
