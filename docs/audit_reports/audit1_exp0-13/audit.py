"""Independent audit of headline numbers (ToonTwins experiments).
Reads only /home/claude/audit_in (read-only). Writes audit_table.csv here."""
import numpy as np, pandas as pd, json
from scipy.stats import wilcoxon, spearmanr, pearsonr

D = '/home/claude/audit_in/'
OUT = '/home/claude/audit_work/'
NB = 10000
rows = []


def add(exp, claim, report, mine, match, note=''):
    rows.append(dict(exp=exp, claim=claim, report=report, mine=mine, match=match, note=note))
    print(f'[{exp}] {claim}: report={report} | mine={mine} | {match} {note}')


def slope(y, x):
    return float((y * x).sum() / (x ** 2).sum())


def morph_of(u):
    return u.rsplit('_', 1)[0]


def boot_ci(unit_series, nb=NB, seed=0):
    """two-level bootstrap: resample body plans, then units within each sampled plan."""
    s = unit_series.dropna()
    groups = {}
    for u, v in s.items():
        groups.setdefault(morph_of(u), []).append(v)
    keys = list(groups)
    arrs = [np.array(groups[k]) for k in keys]
    rng = np.random.default_rng(seed)
    out = np.empty(nb)
    for b in range(nb):
        pick = rng.integers(0, len(keys), len(keys))
        vals = []
        for p in pick:
            a = arrs[p]
            vals.append(a[rng.integers(0, len(a), len(a))])
        out[b] = np.concatenate(vals).mean()
    return np.percentile(out, [2.5, 97.5])


def wil(x):
    x = np.asarray(x)
    return float(wilcoxon(x).pvalue)


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps)
    adj = np.empty(n); run = 0
    for i, k in enumerate(o):
        run = max(run, min(1, (n - i) * ps[k])); adj[k] = run
    return adj


def fmt_ci(ci):
    return f'[{ci[0]:.3f}, {ci[1]:.3f}]'


def run_unit(df, keys, fn):
    """per run x unit metric -> DataFrame with keys+unit, value"""
    return df.groupby(keys + ['unit']).apply(fn).rename('v').reset_index()


def unit_mean(ru):
    return ru.groupby('unit').v.mean()


def gain_fn(col='decoded_peak_c'):
    return lambda d: slope(d[col], d.peak_c)


def paired(ru, armcol, a, b, keys):
    """paired diff a-b per run x unit (same fold, seed), averaged per unit"""
    A = ru[ru[armcol] == a].set_index(keys + ['unit']).v
    B = ru[ru[armcol] == b].set_index(keys + ['unit']).v
    d = (A - B).dropna().reset_index()
    assert len(d) == len(A) == len(B), 'pairing incomplete'
    return d.groupby('unit').v.mean()


def summ(du):
    ci = boot_ci(du)
    return du.mean(), ci, int((du > 0).sum()), wil(du.values)


# ------------------------------------------------------------------ exp0
e0 = pd.read_csv(D + 'exp0_validation.csv')
r, _ = pearsonr(e0.renderer_peak_c, e0.centroid_peak_c)
sl = slope(e0.centroid_peak_c, e0.renderer_peak_c)
sl_ols = np.polyfit(e0.renderer_peak_c, e0.centroid_peak_c, 1)[0]
add('exp0', 'twin-centred r', 0.998, round(r, 4), r'match' if abs(r - .998) < .0015 else 'DIFF')
add('exp0', 'slope', 1.00, f'{sl:.3f} (origin); {sl_ols:.3f} (OLS)', 'match' if abs(sl - 1) < .006 else 'DIFF')
piv_c = e0.pivot_table(index='set', columns='material', values='centroid_peak')
piv_r = e0.pivot_table(index='set', columns='material', values='renderer_peak')
nc = int((piv_c.m4_bouncy > piv_c.m1_stiff).sum()); nr = int((piv_r.m4_bouncy > piv_r.m1_stiff).sum())
add('exp0', 'bouncy > stiff sets', '432/432', f'centroid {nc}/{len(piv_c)}; renderer {nr}/{len(piv_r)}',
    'match' if nc == nr == 432 else 'DIFF')
ordc = int(((piv_c.m1_stiff < piv_c.m2_firm) & (piv_c.m2_firm < piv_c.m3_soft) & (piv_c.m3_soft < piv_c.m4_bouncy)).sum())
print('  (info) full monotone stiff<firm<soft<bouncy, centroid:', ordc, '/', len(piv_c))

# ------------------------------------------------------------------ v4
v = pd.read_csv(D + 'v4_probe_clips.csv'); vr = pd.read_csv(D + 'v4_probe_runs.csv'); vs = pd.read_csv(D + 'v4_probe_steps.csv')
K4 = ['fold', 'seed']
print('  (info) v4 runs:', v.groupby(K4).ngroups, '; units per fold:', v.groupby('fold').unit.nunique().tolist(),
      '; folds per unit:', v.groupby('unit').fold.nunique().max())
# encoder gain: no per-clip true-latent probe column exists; only step/run aggregates
g0_all = vs.gain_S0.mean(); g0_pk = vs[vs.step.between(8, 10)].gain_S0.mean()
add('v4', 'encoder twin gain (S0)', 1.00, f'{g0_all:.3f} (mean all steps x runs); {g0_pk:.3f} (steps 8-10)',
    'match (run/step level only)', 'no clip-level column: unit-level CI not checkable')
v4_gain_ru = run_unit(v, K4, gain_fn()); v4_gain = unit_mean(v4_gain_ru)
dtl = unit_mean(run_unit(v, K4, gain_fn('decoded_peak_c_from_true_latent')))
m, ci, _, _ = dtl.mean(), boot_ci(dtl), 0, 0
add('v4', 'decoder on true latents gain', '0.94 (0.84-1.07)', f'{m:.3f} {fmt_ci(ci)}',
    'match' if abs(m - .94) < .006 and abs(ci[0] - .84) < .02 and abs(ci[1] - 1.07) < .02 else 'CHECK')
pk = vs[vs.step.between(8, 10)].groupby(K4).pair_norm_ratio.mean()
add('v4', 'peak pair size ratio (steps 8-10)', '0.34; <1 in 15/15', f'{pk.mean():.3f}; <1 in {(pk < 1).sum()}/{len(pk)}',
    'match' if abs(pk.mean() - .34) < .006 and (pk < 1).all() else 'DIFF')
# twin gap per unit: several candidate definitions
gap_sd = v[(v.fold == v.fold) & (v.seed == v.seed.min())].groupby('unit').peak_c.apply(lambda x: np.sqrt((x ** 2).mean()))
gap_bs = v.drop_duplicates('idx' if False else ['unit', 'set', 'material']).pivot_table(index=['unit', 'set'], columns='material', values='peak').eval('m4_bouncy - m1_stiff').groupby('unit').mean()
gap_abs = v.drop_duplicates(['unit', 'set', 'material']).groupby('unit').peak_c.apply(lambda x: x.abs().mean())
for nm, gp in [('rms peak_c', gap_sd), ('mean |peak_c|', gap_abs), ('bouncy-stiff gap', gap_bs)]:
    rho = spearmanr(v4_gain, gp.reindex(v4_gain.index)).correlation
    add('v4', f'Spearman(unit gain, twin gap: {nm})', 0.87, round(rho, 3), 'match' if abs(rho - .87) < .006 else 'DIFF')
app = unit_mean(run_unit(v, K4, lambda d: d.appearance_swap_shift.abs().mean()))
slf = unit_mean(run_unit(v, K4, lambda d: d.self_swap_shift.abs().mean()))
ratio_u = app / slf
ratio_ru = run_unit(v, K4, lambda d: d.appearance_swap_shift.abs().mean() / d.self_swap_shift.abs().mean())
rr = unit_mean(ratio_ru)
add('v4', 'appearance/self swap ratio', '4.3x (2.3-6.4); 15/18',
    f'mean of unit ratios (ratio of unit means) {ratio_u.mean():.2f} {fmt_ci(boot_ci(ratio_u))}; '
    f'mean of per-run ratios {rr.mean():.2f} {fmt_ci(boot_ci(rr))}; ratio of grand means {app.mean() / slf.mean():.2f}; '
    f'units app>self: {(app > slf).sum()}/18', 'see note',
    'which ratio definition the report uses decides the match')
add('v4', 'unit-level jump gain', 0.258, round(v4_gain.mean(), 3), 'match' if abs(v4_gain.mean() - .258) < .0015 else 'DIFF',
    f'pooled run-level mean = {vr.jump_gain.mean():.3f} (very different)')
pu = pd.read_csv(D + 'v4_probe_units.csv').set_index('unit')
print('  (info) max |my unit gain - v4_probe_units.csv|:', float((pu.jump_gain - v4_gain).abs().max()))
print('  (info) max |my unit app shift - file|:', float((pu.appearance_swap_shift_px - app).abs().max()),
      ' self:', float((pu.self_swap_shift_px - slf).abs().max()))

# ------------------------------------------------------------------ exp11
c11 = pd.read_csv(D + 'exp11_cf_clips.csv')
K = ['fold', 'seed']
g11 = run_unit(c11, ['config'] + K, gain_fn())
a11 = run_unit(c11, ['config'] + K, lambda d: d.appearance_swap_shift.abs().mean())
cfgs = sorted(c11.config.unique()); print('  (info) exp11 configs:', cfgs)
A = 'A_0.0_0.0'; others = [x for x in cfgs if x != A]
dA = {x: paired(g11, 'config', x, A, K) for x in others}
pA = {x: wil(dA[x].values) for x in others}
hA = dict(zip(others, holm([pA[x] for x in others])))
for x in others:
    print(f'  (info) exp11 {x} - A gain: {dA[x].mean():+.3f}, {int((dA[x] > 0).sum())}/18, raw p={pA[x]:.4f}, Holm7 p={hA[x]:.4f}')
dD = dA['D_20.0_10.0']; m, ci, n, p = summ(dD)
add('exp11', 'D vs A jump gain', '+0.22 (0.08-0.34); 14/18; Holm p=0.003',
    f'{m:+.3f} {fmt_ci(ci)}; {n}/18; raw p={p:.4f}; Holm(7 vs A)={hA["D_20.0_10.0"]:.4f}',
    'see note', 'Holm family not stated; check whether 0.003 is raw or Holm')
# strongest pixel vs strongest latent: by weight and by effect
Bs = [x for x in others if x.startswith('B')]; Cs = [x for x in others if x.startswith('C')]
bw = max(Bs, key=lambda x: float(x.split('_')[1])); cw = max(Cs, key=lambda x: float(x.split('_')[2]))
be = max(Bs, key=lambda x: dA[x].mean()); ce = max(Cs, key=lambda x: dA[x].mean())
for lab, b, cc in [('by weight', bw, cw), ('by effect', be, ce)]:
    d = paired(g11, 'config', b, cc, K)
    add('exp11', f'strongest pixel - strongest latent ({lab}: {b} vs {cc})', '+0.02 (p=0.64)',
        f'{d.mean():+.3f}; p={wil(d.values):.3f}', 'see note')
dapp = {x: paired(a11, 'config', x, A, K) for x in others}
papp = [wil(dapp[x].values) for x in others]; happ = holm(papp)
add('exp11', 'colour shortcut change vs A (7 losses)', '-0.17 to -0.43 px; all Holm p<=0.021',
    f'{min(dapp[x].mean() for x in others):+.3f} to {max(dapp[x].mean() for x in others):+.3f}; max Holm p={happ.max():.4f}',
    'see note', '; '.join(f'{x}:{dapp[x].mean():+.3f}/p{h:.4f}' for x, h in zip(others, happ)))
gA = unit_mean(g11[g11.config == A]); gD = unit_mean(g11[g11.config == 'D_20.0_10.0'])
d = (gA - v4_gain)
add('exp11', 'A vs v4 (unit-paired)', '0.10 vs 0.26; p=0.038', f'{gA.mean():.3f} vs {v4_gain.mean():.3f}; diff {d.mean():+.3f}; {(d<0).sum()}/18 lower; p={wil(d.values):.4f}', 'see note')
d = (gD - v4_gain)
add('exp11', 'D vs v4 (unit-paired)', '+0.06; 12/18; p=0.28', f'{d.mean():+.3f}; {(d>0).sum()}/18; p={wil(d.values):.3f}', 'see note')

# ------------------------------------------------------------------ exp12
c12 = pd.read_csv(D + 'exp12_flex_clips.csv'); r12 = pd.read_csv(D + 'exp12_flex_runs.csv'); s12 = pd.read_csv(D + 'exp12_flex_steps.csv')
g12 = run_unit(c12, ['arm'] + K, gain_fn())
a12 = run_unit(c12, ['arm'] + K, lambda d: d.appearance_swap_shift.abs().mean())
rep = {'F1': ('+0.243 [0.130, 0.365]', '17/18', '<0.001'), 'F2': ('+0.163 [-0.004, 0.307]', '14/18', '0.027'),
       'F3': ('+0.410 [0.157, 0.676]', '15/18', '<0.001')}
res = {}
for a in ['F1', 'F2', 'F3']:
    res[a] = summ(paired(g12, 'arm', a, 'F0', K))
hh = holm([res[a][3] for a in ['F1', 'F2', 'F3']])
for a, h in zip(['F1', 'F2', 'F3'], hh):
    m, ci, n, p = res[a]
    add('exp12', f'{a} - F0 jump gain', ' '.join(rep[a]), f'{m:+.3f} {fmt_ci(ci)}; {n}/18; raw p={p:.5f}; Holm3 p={h:.5f}', 'see note')
for a in ['F1', 'F2']:
    d = paired(g12, 'arm', a, 'F3', K)
    add('exp12', f'{a} - F3', {'F1': '-0.167 (p=0.048)', 'F2': '-0.247 (p=0.002)'}[a], f'{d.mean():+.3f}; p={wil(d.values):.4f}', 'see note')
u12 = {a: unit_mean(g12[g12.arm == a]) for a in ['F0', 'F1', 'F2', 'F3']}
add('exp12', 'F0 unit-level jump gain', '0.271 (v4 0.258)', f'{u12["F0"].mean():.3f}', 'match' if abs(u12['F0'].mean() - .271) < .0015 else 'DIFF')
d = u12['F1'] - v4_gain
add('exp12', 'F1 vs v4 (unit-paired)', '+0.256 (p=0.003)', f'{d.mean():+.3f}; {(d>0).sum()}/18; p={wil(d.values):.4f}', 'see note')
pk12 = s12[s12.step.between(8, 10)].groupby(['arm'] + K).pair_norm_ratio.mean().unstack('arm')
txt = '; '.join(f'{a} {pk12[a].mean():.3f} up {(pk12[a] > pk12.F0).sum()}/9' for a in ['F1', 'F2', 'F3'])
add('exp12', 'peak pair size ratio', '0.337 -> 0.584/0.582/0.685; up 9/9 each', f'F0 {pk12.F0.mean():.3f}; ' + txt, 'see note')
limb = [u for u in v4_gain.index if u.startswith('limbless')]
add('exp12', 'limbless units gain', 'v4 -0.15 -> F1 0.52, F3 0.68',
    f'v4 {v4_gain[limb].mean():.3f}; F0 {u12["F0"][limb].mean():.3f}; F1 {u12["F1"][limb].mean():.3f}; F2 {u12["F2"][limb].mean():.3f}; F3 {u12["F3"][limb].mean():.3f}', 'see note')
cs = []
for a in ['F1', 'F2', 'F3']:
    d = paired(a12, 'arm', a, 'F0', K); cs.append((a, d.mean(), wil(d.values)))
hcs = holm([x[2] for x in cs])
add('exp12', 'colour shift vs F0', 'not significantly changed',
    '; '.join(f'{a} {m:+.3f} raw p={p:.3f} Holm={h:.3f}' for (a, m, p), h in zip(cs, hcs)), 'see note')

# ------------------------------------------------------------------ exp13
c13 = pd.read_csv(D + 'exp13_ho_clips_seeds0-1-2.csv'); r13 = pd.read_csv(D + 'exp13_ho_runs_seeds0-1-2.csv')
h13 = pd.read_csv(D + 'exp13_ho_heads_seeds0-1-2.csv')
g13 = run_unit(c13, ['arm'] + K, gain_fn())
g13s = run_unit(c13[c13.material == 'm3_soft'], ['arm'] + K, gain_fn())


def between_share(d):
    p = d.pivot_table(index='set', columns='material', values='decoded_peak_c')
    return float(((p.m2_firm < p.m3_soft) & (p.m3_soft < p.m4_bouncy)).mean())


b13 = run_unit(c13, ['arm'] + K, between_share)
rs = [summ(paired(x, 'arm', 'F1', 'F0', K)) for x in (g13, g13s, b13)]
h3 = holm([x[3] for x in rs])
labs = [('all materials', '+0.207 [0.110, 0.306]; 17/18; Holm<0.001'), ('soft only', '+0.091 [-0.223, 0.396]; 11/18; Holm 0.42'),
        ('share firm<soft<bouncy (F1-F0)', '+0.156 [-0.007, 0.316]; 13/18; Holm 0.11')]
for (lab, rp), (m, ci, n, p), h in zip(labs, rs, h3):
    add('exp13', f'F1-F0 {lab}', rp, f'{m:+.3f} {fmt_ci(ci)}; {n}/18; raw p={p:.4f}; Holm3={h:.4f}', 'see note')
ub = {a: unit_mean(b13[b13.arm == a]) for a in ['F0', 'F1']}
add('exp13', 'share firm<soft<bouncy levels', 'F1 0.670 vs F0 0.514', f'F1 {ub["F1"].mean():.3f} vs F0 {ub["F0"].mean():.3f}', 'see note')
hf1 = h13[h13.arm == 'F1']
hp = hf1.pivot_table(index=['fold', 'seed', 'unit', 'look'], columns='material', values='head_c').reset_index()
hp['btw'] = (hp.m2_firm < hp.m3_soft) & (hp.m3_soft < hp.m4_bouncy)
hu = hp.groupby('unit').btw.mean()
add('exp13', 'F1 rank head soft between firm & bouncy', '0.944; 18/18 units > 1/6',
    f'{hp.btw.mean():.3f} (looks pooled); unit mean {hu.mean():.3f}; units>1/6: {(hu > 1 / 6).sum()}/18; n looks={len(hp)}', 'see note',
    'unit of the share is a look (character x material head output), not a set of look|intent')
hm = hf1.groupby('material').head_c.mean()
add('exp13', 'F1 head_c means', 'stiff -0.66, firm -0.34, soft +0.24, bouncy +0.76', ', '.join(f'{k} {v:+.2f}' for k, v in hm.items()), 'see note')
u13 = unit_mean(g13[g13.arm == 'F1'])
add('exp13', 'exp13 F1 unit gain vs exp12 F1', '0.515 vs 0.514', f'{u13.mean():.3f} vs {u12["F1"].mean():.3f}', 'see note')
add('exp13', 'frame IoU exp13 F1 vs exp12 F1', '0.481 vs 0.480',
    f'exp13 F1 {r13[r13.arm == "F1"].iou.mean():.3f} / exp12 F1 {r12[r12.arm == "F1"].iou.mean():.3f}; '
    f'exp13 F0 {r13[r13.arm == "F0"].iou.mean():.3f} / exp12 F0 {r12[r12.arm == "F0"].iou.mean():.3f}', 'see note')

pd.DataFrame(rows).to_csv(OUT + 'audit_table.csv', index=False)

# ------------------------------------------------------------------ auditor verdicts (set after inspecting output)
V = {
 'Spearman(unit gain, twin gap: bouncy-stiff gap)': 'match (0.866 rounds to 0.87; same for any |gap| def. using swap/partner gaps)',
 'Spearman(unit gain, twin gap: rms peak_c)': 'alt definition (not the report one)',
 'Spearman(unit gain, twin gap: mean |peak_c|)': 'alt definition (not the report one)',
 'appearance/self swap ratio': 'match if ratio = mean over units of (unit mean |appearance shift| / unit mean |self shift|)',
 'D vs A jump gain': 'match (Holm over the 7 arms vs A)',
 'strongest pixel - strongest latent (by weight: B_80.0_0.0 vs C_0.0_40.0)': 'match ("strongest" = largest weight)',
 'strongest pixel - strongest latent (by effect: B_80.0_0.0 vs C_0.0_10.0)': 'alt definition (not the report one)',
 'colour shortcut change vs A (7 losses)': 'match (Holm over 7)',
 'A vs v4 (unit-paired)': 'match', 'D vs v4 (unit-paired)': 'match',
 'F1 - F0 jump gain': 'match', 'F2 - F0 jump gain': 'match', 'F3 - F0 jump gain': 'match (CI within bootstrap noise)',
 'F1 - F3': 'match (uncorrected p)', 'F2 - F3': 'match (uncorrected p)',
 'F1 vs v4 (unit-paired)': 'match (uncorrected p)', 'peak pair size ratio': 'match', 'limbless units gain': 'match',
 'colour shift vs F0': 'match (none significant; underpowered)',
 'F1-F0 all materials': 'match', 'F1-F0 soft only': 'match',
 'F1-F0 share firm<soft<bouncy (F1-F0)': 'PARTIAL: estimate/CI/count match; Holm p 0.097 not 0.11',
 'share firm<soft<bouncy levels': 'match',
 'F1 rank head soft between firm & bouncy': 'match (but the 0.944 is over looks, not sets)',
 'F1 head_c means': 'match', 'exp13 F1 unit gain vs exp12 F1': 'match',
 'frame IoU exp13 F1 vs exp12 F1': 'MISMATCH: 0.481/0.480 are exp13 F0/exp13 F1; exp12 F1 IoU is 0.462',
}
T = pd.DataFrame(rows)
T['match'] = [V.get(c, m) for c, m in zip(T.claim, T.match)]
T.to_csv(OUT + 'audit_table.csv', index=False)
