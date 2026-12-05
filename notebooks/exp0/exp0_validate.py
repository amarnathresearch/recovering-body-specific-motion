# Experiment 0: validate the twin jump-height difference against the renderer's ground truth.
exec(open('/home/claude/nb/setup_env.py').read())
import numpy as np, pandas as pd, torch, json
import toonbench_d as tb
set_actions()
U8, META = build_dataset(n_intents=N_INTENTS, size=64, workers=2, cache="toonbench_d.npz")
CLIPS = to_tensors(U8); TAB = make_table(META)
K = 15
intents = {it["intent_id"]: it for it in tb.sample_intents("jump", N_INTENTS)}
R2P64 = 64 / 128                                   # renderer canvas (128 px) -> 64-px render units

def top_height(fr, thr=0.5, ground_frac=0.84):
    """Silhouette top boundary rise relative to frame 0 (64-px units); sub-pixel via the column max profile."""
    S = fr.shape[-1]; f = fr.clone(); f[:, int(S * ground_frac):, :] = 0
    tops = []
    for t in range(len(f)):
        rows = (f[t] > thr).any(1).nonzero()
        tops.append(rows.min().item() if len(rows) else np.nan)
    tops = np.array(tops, float)
    return (tops[0] - tops) * (64 / S)

rows = []
for r in TAB[TAB.action == "jump"].itertuples():
    st = tb.states("jump", intents[r.intent], r.morph, r.material)[:K + 1]
    ry = np.array([s["y"] for s in st]) * R2P64
    sq = np.array([s["sq"] for s in st])
    fr = CLIPS[r.idx][:K + 1]
    ch = centroid_height(fr).numpy(); th = top_height(fr)
    rows.append(dict(look=r.look, intent=r.intent, material=r.material, unit=r.unit, morph=r.morph,
                     renderer_peak=ry.max(), centroid_peak=ch.max(), top_peak=np.nanmax(th),
                     renderer_at_centroid_peak=ry[ch.argmax()], squash_at_peak=sq[ry.argmax()]))
D = pd.DataFrame(rows)
meas = ["renderer_peak", "top_peak", "centroid_peak"]
print("Mean peak rise by material (64-px render units; x0.75 for the 48-px model input):")
print(D.groupby("material")[meas].mean().round(2).to_string())
P = {m: D.pivot_table(index=["look", "intent"], columns="material", values=m) for m in meas}
out = {}
for m in meas:
    g = P[m]["m4_bouncy"] - P[m]["m1_stiff"]
    ordered = (P[m][["m1_stiff", "m2_firm", "m3_soft", "m4_bouncy"]].diff(axis=1).iloc[:, 1:] > 0).all(1).mean()
    out[m] = dict(gap_mean_64=g.mean(), gap_mean_48=g.mean() * 0.75, gap_min_64=g.min(), frac_pos=(g > 0).mean(), all4_ordered=ordered)
print("\nStiff-to-bouncy gap per twin set:")
print(pd.DataFrame(out).T.round(3).to_string())
# agreement between image measures and the renderer, on twin-centred values (what the probes use)
D["set"] = D.look + "|" + D.intent.astype(str)
for m in meas:
    D[m + "_c"] = D[m] - D.groupby("set")[m].transform("mean")
for m in ["top_peak", "centroid_peak"]:
    c = np.corrcoef(D[m + "_c"], D["renderer_peak_c"])[0, 1]
    slope = (D[m + "_c"] * D["renderer_peak_c"]).sum() / (D["renderer_peak_c"] ** 2).sum()
    print(f"{m} vs renderer (twin-centred): r = {c:.3f}, slope = {slope:.3f}")
print(f"\nsquash at the renderer's peak frame: mean {D.squash_at_peak.mean():.3f}, max {D.squash_at_peak.abs().max():.3f}")
print("gap by body plan (centroid vs renderer, 64-px units):")
D2 = D.groupby(["morph", "material"])[["renderer_peak", "centroid_peak", "top_peak"]].mean().unstack("material")
for m in ["renderer_peak", "centroid_peak", "top_peak"]:
    print(m, (D2[m]["m4_bouncy"] - D2[m]["m1_stiff"]).round(2).to_dict())
D.to_csv("exp0_validation.csv", index=False)
json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in out.items()}, open("exp0_validation.json", "w"), indent=1)
