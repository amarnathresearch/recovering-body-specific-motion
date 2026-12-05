# ===== exp14: does the predictor wash out animal-specific motion on DeformingThings4D? =====
# Same question as the ToonTwins diagnosis (v4), on a second, independent animation dataset.
# There are no twins here, so "animal-specific motion" = how THIS animal's pose changes during an action,
# minus the average change of the other held-out animals doing the same action (action-centred, like
# twin-centred on ToonTwins). Measured on soft silhouette moments: area, centre x/y, spread x/y.
#   true   : the real frames
#   calib  : the decoder applied to the TRUE latents (what the decoder can show at best)
#   pred   : the decoder applied to the PREDICTED latents (open-loop rollout from the first frame)
# gain = slope of (pred or calib) action-centred change on the true action-centred change (1 = all kept).
# Latent ratio = size of the action-centred predicted latent change / size of the true one (1 = all kept).
import json
import numpy as np, pandas as pd, torch, torch.nn.functional as F

MOMENTS = ["area", "cx", "cy", "sx", "sy"]

# Independent motion groups: animals that share animations stay together. These are the 21 groups of the first
# paper's final version: bear3EP/bear84Q/bear9AK and bunnyQ/rabbit7L6 share animations; the deer cluster linked
# through deerLO1 is one unit; and the second re-skin check (7 Nov) found that canieLTT, huskydog3T (identical
# vertex motion), foxWDFS and pumaRW (correlation 0.93-0.98) share animations ACROSS families (pumaRW is in the
# cat/raccoon/hog family). 32 animals -> 21 groups.
_MERGE = [["bear3EP", "bear84Q", "bear9AK"], ["bunnyQ", "rabbit7L6"],
          ["deerLO1", "deerFEL", "deerOMG", "moose1DOG", "moose45D", "moose6OK9"],
          ["canieLTT", "huskydog3T", "foxWDFS", "pumaRW"]]
_ALL = ["bear3EP", "bear84Q", "bear9AK", "bearPDD", "bearVGG", "bucksYJL", "bunnyQ", "canieLTT", "deer2MB",
        "deerA4K", "deerFEL", "deerLO1", "deerOMG", "deerSPL", "doggieMN5", "elkML", "foxWDFS", "foxYSY",
        "foxZED", "grizzRSS", "hogRD", "huskydog3T", "moose1DOG", "moose45D", "moose6OK9", "procySTEM",
        "pumaRW", "rabbit7L6", "rabbitFKP", "rabbitJM6", "raccoonVGG", "tigerD8H"]
GROUPS_DT4D = {c: c for c in _ALL}
for g in _MERGE:
    for c in g:
        GROUPS_DT4D[c] = g[0]
FAMILIES = ["bear", "deer", "canine", "rabbit", "cat_raccoon_hog"]



def moments(x):
    """Soft silhouette moments of frames x (N, S, S) in [0, 1] (body bright): area share, centre, spread."""
    N, S, _ = x.shape
    yy, xx = torch.meshgrid(torch.arange(S, device=x.device, dtype=x.dtype),
                            torch.arange(S, device=x.device, dtype=x.dtype), indexing="ij")
    a = x.sum((1, 2)).clamp_min(1e-6)
    cx = (x * xx).sum((1, 2)) / a; cy = (x * yy).sum((1, 2)) / a
    sx = ((x * (xx - cx[:, None, None]) ** 2).sum((1, 2)) / a).sqrt()
    sy = ((x * (yy - cy[:, None, None]) ** 2).sum((1, 2)) / a).sqrt()
    return torch.stack([a / (S * S), cx / S, cy / S, sx / S, sy / S], 1)


def other_char(te, r):
    """A held-out animal from a DIFFERENT motion group with actions other than this one (deterministic pick)."""
    sw = te[(te.group != r.group) & (te.action != r.action)]
    if not len(sw):
        return None
    cs = sorted(sw.character.unique())
    oc = cs[sum(map(ord, r.character)) % len(cs)]
    return list(sw[sw.character == oc].idx)


@torch.no_grad()
def rollout_records(W, variant, clips, tab, test_groups, dev):
    """Open-loop rollout of every held-out clip from its first frame (as in training with from_start=True).
    Returns per clip: true/calib/pred moment changes (T-1, 5) and true/pred latent changes (T-1, d)."""
    te = tab[tab.group.isin(test_groups)]
    zero = torch.zeros(W.zdim, device=dev)
    out = []
    for _, r in te.iterrows():
        others = list(te[(te.character == r.character) & (te.action != r.action)].idx)
        if not others:
            continue
        seq = clips[r.idx].to(dev); T = seq.shape[0]
        e = W.enc(seq)
        a = torch.tensor([A2I[r.action]], device=dev)
        conds = {"own": zero if variant == "no_body" else body_code(W, clips, others, dev)}
        if variant != "no_body":
            sw = other_char(te, r)
            if sw:
                conds["swap"] = body_code(W, clips, sw, dev)
        m_true = moments(seq); m_cal = moments(W.dec(e))
        rec = dict(idx=int(r.idx), character=r.character, group=r.group, family=r.family, action=r.action,
                   T=T, d_true=(m_true[1:] - m_true[:1]).cpu().numpy(),
                   d_cal=(m_cal[1:] - m_cal[:1]).cpu().numpy(),
                   l_true=(e[1:] - e[:1]).cpu().numpy())
        for cname, z in conds.items():
            ep = ec = e[0:1]; P = []
            for k in range(T - 1):
                en = W.pred(ec, ep, z[None], a); P.append(en); ep, ec = ec, en
            P = torch.cat(P)
            img = W.dec(P)
            m_pred = moments(img)
            rec[f"d_pred_{cname}"] = (m_pred - m_cal[:1]).cpu().numpy()      # change from the decoded first frame
            rec[f"l_pred_{cname}"] = (P - e[:1]).cpu().numpy()
            rec[f"iou_{cname}"] = float(np.mean([iou(img[k], seq[k + 1]) for k in range(T - 1)]))
        out.append(rec)
    return out


def _centre(recs, key, loo=False):
    """Action-centred values: subtract, at each step, the mean over the held-out clips of the same action, the
    clip itself included (as the twin-centring on ToonTwins). loo=True subtracts the mean of the OTHER clips only
    (sensitivity check). Actions with clips from fewer than 2 motion groups are dropped."""
    out = {}
    df = pd.DataFrame([(i, r["action"], r["group"]) for i, r in enumerate(recs)], columns=["i", "action", "group"])
    for act, d in df.groupby("action"):
        if d.group.nunique() < 2:
            continue
        ii = [i for i in d.i if key in recs[i]]
        if len(ii) < 2:
            continue
        X = np.stack([recs[i][key] for i in ii]); S_ = X.sum(0); n = len(ii)
        for j, i in enumerate(ii):
            out[i] = X[j] - ((S_ - X[j]) / (n - 1) if loo else S_ / n)
    return out


def score_records(recs, conds=("own", "swap")):
    """Per-clip scores. Moments are scaled by the SD of the true action-centred change in this fold, so the
    five moments count equally."""
    ct = _centre(recs, "d_true"); cc = _centre(recs, "d_cal")
    lt = _centre(recs, "l_true")
    if not ct:
        return pd.DataFrame()
    sd = np.concatenate([v for v in ct.values()]).std(0) + 1e-9
    CP = {c: (_centre(recs, f"d_pred_{c}"), _centre(recs, f"l_pred_{c}")) for c in conds}
    LT, LC, LP = (_centre(recs, "d_true", loo=True), _centre(recs, "d_cal", loo=True),
                  _centre(recs, "d_pred_own", loo=True))          # leave-one-out centring (sensitivity)
    rows = []
    for i, v in ct.items():
        r = recs[i]; t = v / sd
        row = dict(idx=r["idx"], character=r["character"], group=r["group"], family=r["family"],
                   action=r["action"], true_ss=float((t ** 2).sum()))
        row["cal_xt"] = float(((cc[i] / sd) * t).sum()) if i in cc else np.nan
        if i in LT:
            tl = LT[i] / sd
            row["loo_true_ss"] = float((tl ** 2).sum())
            row["loo_cal_xt"] = float(((LC[i] / sd) * tl).sum()) if i in LC else np.nan
            row["loo_own_xt"] = float(((LP[i] / sd) * tl).sum()) if i in LP else np.nan
        row["lat_true"] = float(np.linalg.norm(lt[i], axis=1).mean()) if i in lt else np.nan
        for m, name in enumerate(MOMENTS):
            row[f"true_ss_{name}"] = float((t[:, m] ** 2).sum())
            row[f"cal_xt_{name}"] = float(((cc[i] / sd)[:, m] * t[:, m]).sum()) if i in cc else np.nan
        for c in conds:
            cp, lp = CP[c]
            if i in cp:
                p = cp[i] / sd
                row[f"{c}_xt"] = float((p * t).sum())
                row[f"{c}_pp"] = float((p ** 2).sum())
                for m, name in enumerate(MOMENTS):
                    row[f"{c}_xt_{name}"] = float((p[:, m] * t[:, m]).sum())
            if i in lp:
                row[f"{c}_lat"] = float(np.linalg.norm(lp[i], axis=1).mean())
            if f"iou_{c}" in r:
                row[f"{c}_iou"] = r[f"iou_{c}"]
        rows.append(row)
    return pd.DataFrame(rows)


def unit_table(C):
    """Pool clips into motion-group units: gain = sum(x*t) / sum(t*t), latent ratio = mean pred / mean true."""
    rows = []
    for (g, fam), d in C.groupby(["group", "family"]):
        row = dict(group=g, family=fam, n_clips=len(d))
        row["calib_gain"] = d.cal_xt.sum() / d.true_ss.sum()
        row["calib_gain_loo"] = d.loo_cal_xt.sum() / d.loo_true_ss.sum()
        row["own_gain_loo"] = d.loo_own_xt.sum() / d.loo_true_ss.sum()
        for c in ("own", "swap"):
            if f"{c}_xt" in d and d[f"{c}_xt"].notna().any():
                dd = d[d[f"{c}_xt"].notna()]
                row[f"{c}_gain"] = dd[f"{c}_xt"].sum() / dd.true_ss.sum()
                row[f"{c}_latratio"] = dd[f"{c}_lat"].mean() / dd.lat_true.mean()
                row[f"{c}_iou"] = dd[f"{c}_iou"].mean()
        for name in MOMENTS:
            row[f"calib_gain_{name}"] = d[f"cal_xt_{name}"].sum() / d[f"true_ss_{name}"].sum()
            if f"own_xt_{name}" in d:
                row[f"own_gain_{name}"] = d[f"own_xt_{name}"].sum() / d[f"true_ss_{name}"].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_dyn(W, variant, clips, tab, test_groups, dev):
    recs = rollout_records(W, variant, clips, tab, test_groups, dev)
    C = score_records(recs, conds=("own",) if variant == "no_body" else ("own", "swap"))
    return C, unit_table(C) if len(C) else pd.DataFrame()


# ------------------------------------------------------------------ statistics
def boot2(df, col, n=10000, seed=0):
    """Two-level bootstrap of the mean of col over units: resample families, then groups within them."""
    d = df[["family", col]].dropna()
    fams = sorted(d.family.unique()); by = {f: d[d.family == f][col].values for f in fams}
    rng = np.random.default_rng(seed); means = np.empty(n)
    for b in range(n):
        v = np.concatenate([rng.choice(by[f], len(by[f])) for f in rng.choice(fams, len(fams))])
        means[b] = v.mean()
    return float(d[col].mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def wilcox(x):
    from scipy.stats import wilcoxon
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2 or np.all(x == 0):
        return np.nan
    return float(wilcoxon(x).pvalue)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj
