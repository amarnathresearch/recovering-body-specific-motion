# ===== Probe library: three-stage probe + code-swap test (runs after the exp3 cells) =====
# Target: twin-centred jump height (minus the mean of the four-twin set), so look, effort, onset and intent cancel.
# S0 encoder on TRUE frames; S1 body code; S2 PREDICTED latent read with the probe fit on S0; S3 decoded frames.
# Floors: shuffled labels; the same pipeline on a randomly initialised model. Probes fit on training characters,
# scored on held-out shapes. Swap test on decoded peaks: twin, self (other context clips), appearance-only, non-twin.
import numpy as np, pandas as pd, torch
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PK = 15


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))


def run_probe(W, AV, CLIPS, TAB, train_u, test_u, dev, n_boot=2000, run_seed=0):
    K = PK
    W = W.to(dev).eval()
    torch.manual_seed(123 + run_seed); W0 = world_model_intent(AV)().to(dev).eval()   # a fresh random floor per run
    J = TAB[TAB.action == "jump"].copy()
    HT = np.stack([centroid_height(CLIPS[i][:K + 1]).numpy() for i in J.idx])
    J["peak"] = HT.max(1); J["set"] = J.look + "|" + J.intent.astype(str)
    keep = (J.groupby("set").idx.transform("count") == 4).values
    J = J[keep].reset_index(drop=True); HT = HT[keep]
    J["peak_c"] = J.peak - J.groupby("set").peak.transform("mean")
    bych = {c: g for c, g in TAB.groupby("character")}
    sets = J["set"].values
    tr = J.unit.isin(train_u).values; te = J.unit.isin(test_u).values; y = J.peak_c.values
    # ---- validity checks (fail loudly instead of producing a wrong table)
    assert not set(train_u) & set(test_u), "train and test units overlap"
    assert (tr | te).all() and not (tr & te).any(), "every jump clip must be in exactly one split"
    assert J.groupby("set").unit.nunique().max() == 1, "a twin set spans two units"
    assert (J.groupby("set").material.nunique() == 4).all(), "a twin set does not hold four materials"
    for c in J.character.unique()[:50]:
        assert all(TAB.loc[TAB.idx == i, "action"].item() != "jump" for i in context_idx(bych[c], "jump")), "context holds the query action"

    @torch.no_grad()
    def features(M, code_override=None, ctx_seed=0):
        z = codes_for(M, CLIPS, [context_idx(bych[c], "jump", seed=ctx_seed) for c in J.character], dev) \
            if code_override is None else code_override.to(dev)
        seq = torch.stack([CLIPS[i][:K + 1] for i in J.idx])
        flat = seq.flatten(0, 1)
        E = torch.cat([M.enc(flat[j:j + 1024].to(dev)) for j in range(0, len(flat), 1024)]).view(len(J), K + 1, -1)
        act = torch.tensor(list(J.idx), device=dev)
        ep = ec = E[:, 0]; lat, img = [], []
        for k in range(K):
            en = M.pred(ec, ep, z, act); ep, ec = ec, en
            lat.append(en); img.append(M.dec(en).cpu())
        lat = torch.stack(lat, 1); img = torch.stack(img, 1)
        hc = torch.stack([centroid_height(torch.cat([seq[i, :1], img[i]]))[1:] for i in range(len(J))])
        # decoder calibration: the same decoder applied to the encoder's latents of the TRUE frames
        imt = torch.stack([M.dec(E[:, k + 1]).cpu() for k in range(K)], 1)
        hct = torch.stack([centroid_height(torch.cat([seq[i, :1], imt[i]]))[1:] for i in range(len(J))])
        return dict(code=z.cpu().numpy(), true_lat=E[:, 1:].cpu().numpy(), roll_lat=lat.cpu().numpy(),
                    frames=hc.numpy(), frames_truelat=hct.numpy())

    def centre(X):
        X = X.reshape(len(J), -1)
        return X - pd.DataFrame(X).groupby(sets).transform("mean").values

    def r2(p, t):
        return float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())

    def probe(X, kind="ridge", shuffle=False):
        Xc = centre(X); ytr = y[tr].copy()
        if shuffle:
            ytr = np.random.default_rng(0).permutation(ytr)
        m = _ridge() if kind == "ridge" else make_pipeline(
            StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=600, early_stopping=True, random_state=0))
        m.fit(Xc[tr], ytr)
        return r2(m.predict(Xc[te]), y[te])

    def pair_metrics(FX, k, eps=1e-8):
        # Twin differences: centre latents within each four-twin set (generalises z_A - z_B to four twins).
        # Error common to all twins cancels, so these measure only whether the BODY difference is preserved.
        dz = centre(FX["true_lat"][:, k])[te]; dp = centre(FX["roll_lat"][:, k])[te]
        nz = np.linalg.norm(dz, axis=1); npr = np.linalg.norm(dp, axis=1); ok = nz > 1e-6
        e = np.linalg.norm(dp - dz, axis=1)[ok] / (nz[ok] + eps)
        cos = (dp * dz).sum(1)[ok] / (npr[ok] * nz[ok] + eps)
        return dict(pair_err=float(np.median(e)),                      # E_pair: 0 = twin difference preserved
                    pair_norm_ratio=float(np.median(npr[ok] / nz[ok])),  # <1 = differences shrunk, >1 = inflated
                    pair_cos=float(np.mean(cos)))                       # direction: 1 = same, 0 = unrelated

    def per_step(FX):
        Hc = centre(HT[:, 1:]); out = []
        for k in range(K):
            yk = Hc[:, k]
            if np.var(yk[tr]) < 1e-8:
                continue
            m = _ridge().fit(centre(FX["true_lat"][:, k])[tr], yk[tr])
            pt = m.predict(centre(FX["true_lat"][:, k])[te]); pp = m.predict(centre(FX["roll_lat"][:, k])[te])
            hd = centre(FX["frames"][:, k])[te, 0]; yt = yk[te]
            hdt = centre(FX["frames_truelat"][:, k])[te, 0]
            md = _ridge().fit(centre(FX["roll_lat"][:, k])[tr], yk[tr]); pdir = md.predict(centre(FX["roll_lat"][:, k])[te])
            g = lambda p: float((p * yt).sum() / (yt * yt).sum())
            tl, pl = FX["true_lat"][te, k], FX["roll_lat"][te, k]
            out.append(dict(step=k + 1, r2_S0=r2(pt, yt), gain_S0=g(pt), r2_S2=r2(pp, yt), gain_S2=g(pp),
                            r2_S3=r2(hd, yt), gain_S3=g(hd),
                            r2_S3_dec_on_true_latent=r2(hdt, yt), gain_S3_dec_on_true_latent=g(hdt),   # decoder calibration
                            r2_S2_direct_probe=r2(pdir, yt),           # probe fit on predicted latents (readable at all?)
                            latent_pred_err=float(((pl - tl) ** 2).sum(1).mean()),          # how far predictions are from the truth
                            latent_twin_spread=float((centre(FX["true_lat"][:, k])[te] ** 2).sum(1).mean()),
                            **pair_metrics(FX, k)))
        return pd.DataFrame(out)

    FT = features(W); F0 = features(W0)
    Z = torch.from_numpy(FT["code"])
    pos = {(r.look, r.intent, r.material): i for i, r in J.iterrows()}
    mats = sorted(J.material.unique())
    partners = {o: [pos[(r.look, r.intent, mats[(mats.index(r.material) + o) % 4])] for r in J.itertuples()] for o in (1, 2, 3)}
    twin = partners[3]
    app, non = [], []
    for r in J.itertuples():
        c1 = J[(J.unit == r.unit) & (J.look != r.look) & (J.intent == r.intent) & (J.material == r.material)].index
        c2 = J[(J.morph != r.morph) & J.unit.isin(test_u) & (J.intent == r.intent) & (J.material == r.material)].index
        app.append(int(c1[0]) if len(c1) else r.Index); non.append(int(c2[0]) if len(c2) else r.Index)
    t = J.loc[twin].reset_index(drop=True)
    assert (t.look.values == J.look.values).all() and (t.intent.values == J.intent.values).all(), "swap partner is not a twin"
    assert (t.material.values != J.material.values).all(), "swap partner has the same material"
    a_ = J.loc[app].reset_index(drop=True); n_ = J.loc[non].reset_index(drop=True)
    assert ((a_.unit.values == J.unit.values) & (a_.material.values == J.material.values)).all(), "appearance swap changed the body"
    assert (n_.morph.values[te] != J.morph.values[te]).all(), "non-twin swap kept the same body plan"
    Fpart = {o: features(W, code_override=Z[partners[o]]) for o in (1, 2, 3)}
    Fsw = Fpart[3]
    Fselfs = [features(W, ctx_seed=s_) for s_ in (7, 8, 9, 10, 11)]; Fself = Fselfs[0]
    Fapp = features(W, code_override=Z[app]); Fnt = features(W, code_override=Z[non])

    pk = lambda FX: FX["frames"].max(1)
    pkc = lambda FX: (pk(FX) - pd.Series(pk(FX)).groupby(sets).transform("mean").values)
    gap = J.peak.values[twin] - J.peak.values; shift = pk(Fsw) - pk(FT)
    ute = J.unit.values[te]; us = np.unique(ute)

    def boot(fn):
        rng = np.random.default_rng(0); v = []
        for _ in range(n_boot):
            m = np.concatenate([np.where(ute == u)[0] for u in rng.choice(us, len(us))]); v.append(fn(m))
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    swap_slope = lambda m: float((shift[te][m] * gap[te][m]).sum() / (gap[te][m] ** 2).sum())
    jgain = lambda m: float((pkc(FT)[te][m] * y[te][m]).sum() / (y[te][m] ** 2).sum())
    allm = np.arange(te.sum())
    P = per_step(FT); P0 = per_step(F0)
    mid = lambda D, c: float(D[D.step.between(6, 12)][c].mean())
    res = dict(
        S0_true_latent_r2=mid(P, "r2_S0"), S0_true_latent_r2_rand=mid(P0, "r2_S0"),
        S1_code_linear_r2=probe(FT["code"]), S1_code_mlp_r2=probe(FT["code"], "mlp"),
        S1_code_linear_r2_rand=probe(F0["code"]), S1_code_mlp_r2_rand=probe(F0["code"], "mlp"),
        S1_code_linear_r2_shuffled=probe(FT["code"], shuffle=True),
        S2_pred_latent_r2=mid(P, "r2_S2"), S2_pred_latent_gain=mid(P, "gain_S2"),
        S3_decoded_r2=mid(P, "r2_S3"), S3_decoded_gain=mid(P, "gain_S3"),
        jump_gain=jgain(allm), twin_swap_slope=swap_slope(allm),
        twin_swap_shift_px=float(np.abs(shift)[te].mean()), twin_true_gap_px=float(np.abs(gap)[te].mean()),
        self_swap_shift_px=float(np.mean([np.abs(pk(F_) - pk(FT))[te].mean() for F_ in Fselfs])),
        self_swap_shift_px_sd_over_resamples=float(np.std([np.abs(pk(F_) - pk(FT))[te].mean() for F_ in Fselfs])),
        appearance_swap_shift_px=float(np.abs(pk(Fapp) - pk(FT))[te].mean()),
        nontwin_swap_shift_px=float(np.abs(pk(Fnt) - pk(FT))[te].mean()),
        nontwin_true_gap_px=float(np.abs(J.peak.values[non] - J.peak.values)[te].mean()),
        n_test_clips=int(te.sum()), n_test_units=int(len(us)))
    for o in (1, 2, 3):
        gp = J.peak.values[partners[o]] - J.peak.values; sp = pk(Fpart[o]) - pk(FT)
        for a in mats:
            msk = te & (J.material.values == a)
            b = mats[(mats.index(a) + o) % 4]
            res[f"swap_slope_{a}_to_{b}"] = float((sp[msk] * gp[msk]).sum() / (gp[msk] ** 2).sum())
    res["height_units"] = "64-px render units (x0.75 for 48-px model input)"
    if n_boot:
        res["jump_gain_ci"] = boot(jgain); res["twin_swap_slope_ci"] = boot(swap_slope)
    # per-clip table (test clips): lets the paper average within units first, as in the ToonTwins statistics
    lin = _ridge().fit(centre(FT["code"])[tr], y[tr])
    Hc = centre(HT[:, 1:]); S3c = centre(FT["frames"])
    C = J.loc[te, ["idx", "character", "look", "unit", "morph", "material", "intent", "set", "peak", "peak_c"]].reset_index(drop=True)
    C["s1_code_linear_pred"] = lin.predict(centre(FT["code"])[te])
    C["decoded_peak_c"] = pkc(FT)[te]; C["decoded_peak_c_rand"] = pkc(F0)[te]
    C["swap_partner_material"] = J.material.values[twin][te]; C["swap_true_gap"] = gap[te]; C["swap_shift"] = shift[te]
    for o in (1, 2, 3):
        C[f"partner{o}_material"] = J.material.values[partners[o]][te]
        C[f"partner{o}_true_gap"] = (J.peak.values[partners[o]] - J.peak.values)[te]
        C[f"partner{o}_shift"] = (pk(Fpart[o]) - pk(FT))[te]
    C["decoded_peak_c_from_true_latent"] = pkc({"frames": FT["frames_truelat"]})[te]
    C["self_swap_shift"] = np.mean([(pk(F_) - pk(FT))[te] for F_ in Fselfs], 0); C["appearance_swap_shift"] = (pk(Fapp) - pk(FT))[te]
    C["nontwin_swap_shift"] = (pk(Fnt) - pk(FT))[te]; C["nontwin_true_gap"] = (J.peak.values[non] - J.peak.values)[te]
    for k in range(5, 12):                                   # steps 6-12: true and decoded twin-centred height
        C[f"true_h_c_step{k + 1}"] = Hc[te, k]; C[f"decoded_h_c_step{k + 1}"] = S3c[te, k]
    return res, P, C
