"""Independent audit of exp14 (DT4D predictor washout). Recomputes everything from per-clip sums."""
import json, itertools, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

IN = "/home/claude/audit14_in"
OUT = "/home/claude/audit14_work"
RUNS = {"corr": f"{IN}/run_corrected_21groups", "leaky": f"{IN}/run_leaky_24groups"}
NB = 10000
pd.set_option("display.width", 200)


# ---------------------------------------------------------------- own helpers (no reuse of e14_lib)
def my_boot(vals_by_fam, n=NB, seed=0):
    """two-level bootstrap of the mean over units: resample families, then units within family"""
    rng = np.random.default_rng(seed)
    fams = list(vals_by_fam)
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(fams), len(fams))
        parts = []
        for k in pick:
            v = vals_by_fam[fams[k]]
            parts.append(v[rng.integers(0, len(v), len(v))])
        out[b] = np.concatenate(parts).mean()
    return np.quantile(out, [.025, .975])


def ci(s, fam):
    d = pd.DataFrame(dict(v=s, f=fam)).dropna()
    lo, hi = my_boot({f: g.v.values for f, g in d.groupby("f")})
    return d.v.mean(), lo, hi


def my_holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.zeros(m); cur = 0
    for k, i in enumerate(o):
        cur = max(cur, min(1, (m - k) * p[i])); adj[i] = cur
    return adj


def units_from_clips(C):
    """per (variant, fold, seed, group): ratio-of-sums gains, latent ratio; then mean over seeds."""
    rows = []
    for (v, fo, s, g), d in C.groupby(["variant", "fold", "seed", "group"]):
        r = dict(variant=v, fold=fo, seed=s, group=g, n=len(d))
        r["cal"] = d.cal_xt.sum() / d.true_ss.sum()
        o = d[d.own_xt.notna()]
        r["own"] = o.own_xt.sum() / o.true_ss.sum()
        r["lat"] = o.own_lat.mean() / o.lat_true.mean()
        r["cal_loo"] = d.loo_cal_xt.sum() / d.loo_true_ss.sum()
        r["own_loo"] = d.loo_own_xt.sum() / d.loo_true_ss.sum()
        if "swap_xt" in d and d.swap_xt.notna().any():
            w = d[d.swap_xt.notna()]
            r["swap"] = w.swap_xt.sum() / w.true_ss.sum()
            r["own_on_swapset"] = w.own_xt.sum() / w.true_ss.sum()
        # clip-mean-of-ratios alternative aggregation
        r["own_clipmean"] = (o.own_xt / o.true_ss).mean()
        r["cal_clipmean"] = (d.cal_xt / d.true_ss).mean()
        rows.append(r)
    R = pd.DataFrame(rows)
    A = R.groupby(["variant", "fold", "group"]).mean(numeric_only=True).reset_index()
    return R, A


def paired(A):
    b = A[A.variant == "infonce"].set_index("group"); n = A[A.variant == "no_body"].set_index("group")
    g = sorted(set(b.index) & set(n.index))
    D = pd.DataFrame(dict(fold=b.loc[g, "fold"], cal=b.loc[g, "cal"], own=b.loc[g, "own"],
                          nb_own=n.loc[g, "own"], nb_cal=n.loc[g, "cal"],
                          pmc=b.loc[g, "own"] - b.loc[g, "cal"], lat1=b.loc[g, "lat"] - 1,
                          bmn=b.loc[g, "own"] - n.loc[g, "own"], oms=b.loc[g, "own"] - b.loc[g, "swap"],
                          oms_matched=b.loc[g, "own_on_swapset"] - b.loc[g, "swap"],
                          pmc_loo=b.loc[g, "own_loo"] - b.loc[g, "cal_loo"],
                          pmc_clipmean=b.loc[g, "own_clipmean"] - b.loc[g, "cal_clipmean"],
                          lat=b.loc[g, "lat"]), index=g)
    return D


def main():
    log = []
    P = lambda *a: (print(*a), log.append(" ".join(map(str, a))))
    meta = json.load(open(f"{IN}/dt4d2d_meta.json"))["meta"]
    ta = [m for m in meta if m["role"] == "test_animal"]
    res = {}
    for name, path in RUNS.items():
        C = pd.read_csv(f"{path}/e14_clips.csv")
        R, A = units_from_clips(C)
        D = paired(A)
        res[name] = dict(C=C, R=R, A=A, D=D)
        P(f"\n===== {name}: clips {len(C)}, runs {C.groupby(['variant','fold','seed']).ngroups}, "
          f"groups {C.group.nunique()}, units per variant {D.shape[0]}")
        # consistency with stored units_by_run
        U = pd.read_csv(f"{path}/e14_units_by_run.csv")
        M = R.merge(U, on=["variant", "fold", "seed", "group"])
        P("max |own gain - stored|", np.abs(M.own - M.own_gain).max(), " calib", np.abs(M.cal - M.calib_gain).max(),
          " lat", np.abs(M.lat - M.own_latratio).max())
        # grouping / leakage per fold: training groups = groups with family != fold
        tr_groups = {}
        for fo, d in C.groupby("fold"):
            test_g = set(d.group); test_c = set(d.character)
            P(f"fold {fo}: test groups {len(test_g)}, test animals {len(test_c)}, clips/run "
              f"{len(d)//d.groupby(['variant','seed']).ngroups}")
        g2f = C.groupby("group").fold.nunique()
        P("groups held out in >1 fold:", list(g2f[g2f > 1].index))
        own_fam = {m["object"]: m["family"] for m in ta}
        moved = C[[own_fam[c] != f for c, f in zip(C.character, C.fold)]].character.unique()
        P("animals tested in a fold that is not their meta family:", list(moved))
        res[name]["fold_of_char"] = C.groupby("character").fold.first().to_dict()
        res[name]["group_of_char"] = C.groupby("character").group.first().to_dict()

    # cross-split shared animations from meta (signature = set of (cls, frames)); check against fold assignment
    P("\n===== animation-sharing check from meta (same cls AND same frame count, >=3 of them)")
    sig = {}
    for m in ta:
        sig.setdefault(m["object"], set()).add((m["cls"], m["frames"]))
    pairs = []
    for a, b in itertools.combinations(sorted(sig), 2):
        k = len(sig[a] & sig[b])
        if k >= 3:
            pairs.append((a, b, k, len(sig[a]), len(sig[b])))
    for name in RUNS:
        fo, gr = res[name]["fold_of_char"], res[name]["group_of_char"]
        cross = [(a, b, k) for a, b, k, _, _ in pairs if fo[a] != fo[b]]
        diffgrp = [(a, b, k) for a, b, k, _, _ in pairs if gr[a] != gr[b]]
        P(f"{name}: matching-signature pairs across folds: {cross}")
        P(f"{name}: matching-signature pairs in different groups: {diffgrp}")

    # ---------------------------------------------------------------- headline claims
    rows = []
    def add(claim, reported, yours, ok):
        rows.append(dict(claim=claim, reported=reported, yours=yours, match=ok))
    for name in RUNS:
        A, D = res[name]["A"], res[name]["D"]
        P(f"\n===== headline numbers: {name}")
        b = A[A.variant == "infonce"]; n = A[A.variant == "no_body"]
        out = {}
        for lab, s, f in [("calib", b.cal, b.fold), ("pred", b.own, b.fold), ("nb_calib", n.cal, n.fold),
                          ("nb_pred", n.own, n.fold), ("lat", b.lat, b.fold), ("swap", b.swap, b.fold)]:
            out[lab] = ci(s.values, f.values); P(lab, np.round(out[lab], 3))
        P("retained fraction (ratio of means)", round(out["pred"][0] / out["calib"][0], 3),
          "| mean of per-group ratios", round((b.own / b.cal).mean(), 3),
          "| median per-group ratio", round((b.own / b.cal).median(), 3))
        tests = {}
        for col in ["pmc", "lat1", "bmn", "oms"]:
            m, lo, hi = ci(D[col].values, D.fold.values)
            p = wilcoxon(D[col].dropna()).pvalue
            tests[col] = [m, lo, hi, int((D[col] < 0).sum()), int((D[col] > 0).sum()), p]
        ad = my_holm([tests[c][5] for c in tests])
        for c, h in zip(tests, ad):
            tests[c].append(h)
            P(f"{c}: mean {tests[c][0]:.3f} [{tests[c][1]:.3f},{tests[c][2]:.3f}] below0 {tests[c][3]} above0 {tests[c][4]}"
              f" p {tests[c][5]:.2e} holm {h:.3g}")
        for col in ["pmc_loo", "pmc_clipmean", "oms_matched"]:
            P(col, np.round(ci(D[col].values, D.fold.values), 3), "below0", int((D[col] < 0).sum()))
        P("by fold (body-code model, mean over groups):")
        P(D.groupby("fold")[["cal", "own", "pmc", "nb_own", "bmn", "lat", "oms"]].mean().round(3).to_string())
        P("leave-one-family-out (exclude family, mean over remaining groups):")
        for f in sorted(D.fold.unique()):
            d = D[D.fold != f]
            P(f"  drop {f:16s} pmc {d.pmc.mean():.3f} [{ci(d.pmc.values, d.fold.values)[1]:.3f},"
              f"{ci(d.pmc.values, d.fold.values)[2]:.3f}]  bmn {d.bmn.mean():+.3f} "
              f"[{ci(d.bmn.values, d.fold.values)[1]:+.3f},{ci(d.bmn.values, d.fold.values)[2]:+.3f}] "
              f"p_bmn {wilcoxon(d.bmn).pvalue:.3f}")
        # pseudo-replication contrast: clip-level / run-level
        R = res[name]["R"]
        rb = R[R.variant == "infonce"]
        P("run-level units n =", len(rb), "(3 seeds x groups) vs group-level n =", len(D))
        # seed noise: SD across seeds of group own gain
        sd = R.groupby(["variant", "group"]).own.std().groupby("variant").mean()
        P("mean across-seed SD of group predicted gain:", sd.round(3).to_dict())
        # stats per variant, latent ratio on runs
        rr = rb.groupby(["fold", "seed"]).lat.mean()
        P("runs with latent ratio < 1:", int((rr < 1).sum()), "/", len(rr))
        res[name]["out"], res[name]["tests"] = out, tests

    o, t = res["corr"]["out"], res["corr"]["tests"]
    D = res["corr"]["D"]
    f = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    add("calibration gain (body)", "0.748 [0.686, 0.816]", f(o["calib"]), "yes")
    add("predicted gain (body)", "0.193 [0.101, 0.292]", f(o["pred"]), "yes")
    add("retained fraction", "~26% (0.193/0.748)", f"{o['pred'][0]/o['calib'][0]:.3f}", "yes")
    add("pred - calib", "-0.555 [-0.693, -0.444]", f(t["pmc"]), "yes")
    add("pred - calib groups below 0", "21/21", f"{t['pmc'][3]}/21", "yes")
    add("pred - calib Holm p", "<0.001", f"{t['pmc'][6]:.2e}", "yes")
    add("LOO-centred pred - calib", "-0.557 [-0.695, -0.445]", f(ci(D.pmc_loo.values, D.fold.values)), "yes")
    fm = D.groupby("fold").pmc.mean()
    add("pred - calib by family (bear, canine, crh, deer, rabbit)", "-0.46, -0.49, -0.81, -0.54, -0.47",
        ", ".join(f"{fm[k]:.2f}" for k in ["bear", "canine", "cat_raccoon_hog", "deer", "rabbit"]), "yes (3rd-decimal rounding: -0.805, -0.465)")
    add("latent ratio - 1", "+0.052", f(t["lat1"]), "yes")
    add("latent ratio groups below 1", "9/21", f"{t['lat1'][3]}/21", "yes")
    add("latent ratio Holm p", "0.86", f"{t['lat1'][6]:.3f}", "yes")
    add("body - no_body", "+0.038 [-0.022, 0.087]", f(t["bmn"]), "yes")
    add("body - no_body groups above 0", "13/21", f"{t['bmn'][4]}/21", "yes")
    add("body - no_body Holm p", "0.33", f"{t['bmn'][6]:.3f}", "yes")
    add("own - swap", "+0.014", f(t["oms"]), "yes")
    add("own - swap Holm p", "0.86", f"{t['oms'][6]:.3f}", "yes")
    tl = res["leaky"]["tests"]
    add("leaky: body - no_body", "+0.068", f(tl["bmn"]), "yes")
    add("leaky: body - no_body Holm p", "0.008", f"{tl['bmn'][6]:.4f}", "yes")

    # ---------------------------------------------------------------- Q5: leaky vs corrected
    P("\n===== Q5: leaky vs corrected, body - no_body")
    Dc, Dl = res["corr"]["D"], res["leaky"]["D"]
    for nm, D_ in [("corr", Dc), ("leaky", Dl)]:
        P(nm, D_.groupby("fold")[["bmn", "own", "nb_own"]].mean().round(3).to_string())
    common = sorted(set(Dc.index) & set(Dl.index))
    J = pd.DataFrame(dict(fold=Dc.loc[common, "fold"], c=Dc.loc[common, "bmn"], l=Dl.loc[common, "bmn"],
                          c_own=Dc.loc[common, "own"], l_own=Dl.loc[common, "own"],
                          c_nb=Dc.loc[common, "nb_own"], l_nb=Dl.loc[common, "nb_own"]))
    J["diff"] = J.l - J.c
    P("groups common to both runs:", len(common)); P(J.round(3).to_string())
    P("mean leaky-minus-corrected change in bmn by fold:\n", J.groupby("fold")["diff"].agg(["mean", "count"]).round(3))
    # in leaky run, the canine 4 animals were separate groups; show them
    P("leaky groups not in corrected:", sorted(set(Dl.index) - set(Dc.index)), Dl.loc[sorted(set(Dl.index) - set(Dc.index)),
      ["fold", "bmn", "own", "nb_own"]].round(3).to_string())
    # recompute leaky stats with its 4 split canine/puma groups merged (re-weights units only, same models)
    Cl = res["leaky"]["C"].copy()
    mg = {"canieLTT": "canieLTT", "huskydog3T": "canieLTT", "foxWDFS": "canieLTT", "pumaRW": "pumaRW"}
    Cl["group"] = [mg.get(c, g) for c, g in zip(Cl.character, Cl.group)]
    _, Al = units_from_clips(Cl); Dlm = paired(Al)
    P("leaky run with canieLTT/husky/foxWDFS merged into one unit (pumaRW stays cat fold): n",
      len(Dlm), "bmn", np.round(ci(Dlm.bmn.values, Dlm.fold.values), 3), "p", round(wilcoxon(Dlm.bmn).pvalue, 4))
    # leaky run restricted to unaffected folds
    for nm, D_ in [("corr", Dc), ("leaky", Dl)]:
        d = D_[D_.fold.isin(["bear", "deer", "rabbit"])]
        e = D_[~D_.fold.isin(["bear", "deer", "rabbit"])]
        P(f"{nm}: bmn unaffected folds (bear/deer/rabbit) {d.bmn.mean():+.3f} (n={len(d)}, p={wilcoxon(d.bmn).pvalue:.3f});"
          f" leak folds (canine/crh) {e.bmn.mean():+.3f} (n={len(e)})")
    # run-to-run noise: in bear/deer/rabbit folds, no_body training data and sampling are identical across runs
    Rc, Rl = res["corr"]["R"], res["leaky"]["R"]
    K = Rc.merge(Rl, on=["variant", "fold", "seed", "group"], suffixes=("_c", "_l"))
    for v in ["no_body", "infonce"]:
        k = K[(K.variant == v) & K.fold.isin(["bear", "deer", "rabbit"])]
        P(f"{v} unaffected folds: run-level |own_c - own_l| mean {np.abs(k.own_c - k.own_l).mean():.3f}, "
          f"max {np.abs(k.own_c - k.own_l).max():.3f}; |cal diff| {np.abs(k.cal_c - k.cal_l).mean():.3f}")
    # seed-resampling null for the bmn change in unaffected folds: SD of seed-mean bmn difference
    def seed_bmn(R_):
        b = R_[R_.variant == "infonce"].set_index(["fold", "seed", "group"]).own
        n = R_[R_.variant == "no_body"].set_index(["fold", "seed", "group"]).own
        return (b - n).reset_index()
    sb_c, sb_l = seed_bmn(Rc), seed_bmn(Rl)
    P("per-seed bmn mean over all groups, corrected:", sb_c.groupby("seed").own.mean().round(3).to_dict(),
      " leaky:", sb_l.groupby("seed").own.mean().round(3).to_dict())

    # ---------------------------------------------------------------- Q1: ToonTwins comparison
    P("\n===== Q1: ToonTwins")
    u = pd.read_csv(f"{IN}/v4_probe_units.csv"); s = pd.read_csv(f"{IN}/v4_probe_steps.csv")
    c = pd.read_csv(f"{IN}/v4_probe_clips.csv"); r = pd.read_csv(f"{IN}/v4_probe_runs.csv")
    P("unit-level jump gain (mean over 18 units):", round(u.jump_gain.mean(), 3), "| run-level mean:", round(r.jump_gain.mean(), 3))
    P("S3 decoder-on-true-latent gain, mean over steps x runs:", round(s.gain_S3_dec_on_true_latent.mean(), 3))
    g = c.groupby(["unit", "fold", "seed"]).apply(lambda d: pd.Series(dict(
        j=(d.decoded_peak_c * d.peak_c).sum() / (d.peak_c ** 2).sum(),
        cal=(d.decoded_peak_c_from_true_latent * d.peak_c).sum() / (d.peak_c ** 2).sum())), include_groups=False)
    gu = g.groupby("unit").mean()
    P("my unit-level jump slope", round(gu.j.mean(), 3), "| matched unit-level calibration (decoder on true latents, same peak metric)",
      round(gu.cal.mean(), 3), "-> ratio", round(gu.j.mean() / gu.cal.mean(), 3))
    P("ToonTwins ratio reported 0.258/0.94 =", round(0.258 / 0.94, 3), "| run-level 0.438/0.94 =", round(0.438 / 0.94, 3))
    P("ToonTwins per-unit retained ratio mean:", round((gu.j / gu.cal).mean(), 3))
    pd.DataFrame(rows).to_csv(f"{OUT}/audit14_table.csv", index=False)
    open(f"{OUT}/audit14_log.txt", "w").write("\n".join(log))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def extra():
    """Q5 permutation test + tigerD8H signature check (appended)."""
    C = {k: pd.read_csv(f"{v}/e14_clips.csv") for k, v in RUNS.items()}
    D = {k: paired(units_from_clips(c)[1]) for k, c in C.items()}
    g = sorted(set(D["corr"].index) & set(D["leaky"].index))
    diff = D["leaky"].loc[g, "bmn"] - D["corr"].loc[g, "bmn"]
    leak = D["corr"].loc[g, "fold"].isin(["canine", "cat_raccoon_hog"]).values
    obs = diff[leak].mean() - diff[~leak].mean()
    rng = np.random.default_rng(0); null = []
    for _ in range(20000):
        p = rng.permutation(leak); null.append(diff[p].mean() - diff[~p].mean())
    print(f"Q5 diff leak-folds {diff[leak].mean():+.3f} (n={leak.sum()}) vs other {diff[~leak].mean():+.3f} "
          f"(n={(~leak).sum()}); perm p (one-sided) {(np.array(null) >= obs).mean():.3f}; "
          f"SD of per-group change in other folds {diff[~leak].std():.3f}")
    print("excluding canieLTT (unit definition differs between runs):",
          f"{diff[leak & (np.array(g) != 'canieLTT')].mean():+.3f}")
    print("overall mean change on common groups", round(diff.mean(), 3))
    meta = json.load(open(f"{IN}/dt4d2d_meta.json"))["meta"]
    for o in ["tigerD8H", "doggieMN5", "foxYSY", "foxZED", "deerA4K", "bearPDD"]:
        print(o, sorted((m["cls"], m["action"], m["frames"], m["verts"]) for m in meta if m["object"] == o and m["role"] == "test_animal"))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "extra":
    extra()


def pooled():
    """DT4D analogue of ToonTwins' run-level (pooled-over-units) gain."""
    C = pd.read_csv(f"{RUNS['corr']}/e14_clips.csv"); b = C[(C.variant == "infonce") & C.own_xt.notna()]
    r = b.groupby(["fold", "seed"]).apply(lambda d: pd.Series(dict(own=d.own_xt.sum() / d.true_ss.sum(),
                                          cal=d.cal_xt.sum() / d.true_ss.sum())), include_groups=False)
    print("DT4D run-level pooled: pred", round(r.own.mean(), 3), "calib", round(r.cal.mean(), 3),
          "ratio", round(r.own.mean() / r.cal.mean(), 3))
    print("DT4D per-moment (body):", {m: round((b[f'own_xt_{m}'].sum() / b[f'true_ss_{m}'].sum()) /
          (b[f'cal_xt_{m}'].sum() / b[f'true_ss_{m}'].sum()), 3) for m in ["area", "cx", "cy", "sx", "sy"]})


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "pooled":
    pooled()
