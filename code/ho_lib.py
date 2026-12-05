# ===== exp13: held-out material. Is the model learning a stiff-to-bouncy SCALE, or four labels? =====
# The soft material (m3_soft) is removed from training completely: no soft character is ever seen, as target or
# as context. F1's rank head is trained on stiff = -1, firm = -1/3, bouncy = +1 only; the value soft would have
# (+1/3) is never shown. At test, the held-out shapes contain all four materials, soft included.
# If the model has learned a scale, an unseen soft body should land BETWEEN firm and bouncy:
#   (a) in the rank head (F1): firm < soft < bouncy within each look-alike set
#   (b) in the predicted jump: the decoded jump of the soft twin lies between the firm and bouncy twins
# and the jump difference of the soft twin (twin-centred) should be recovered, as for the seen materials.
HO_MAT = "m3_soft"


@torch.no_grad()
def head_by_material(W, clips, tab, test_u, dev):
    """Rank-head output (F1) for every held-out jump character, from context clips only (jump excluded).
    Returns one row per character with the twin-centred head value."""
    J = tab[(tab.action == "jump") & tab.unit.isin(test_u)].drop_duplicates("character").reset_index(drop=True)
    bych = {c: g for c, g in tab.groupby("character")}
    ctx = [context_idx(bych[c], "jump", seed=0) for c in J.character]
    hs = []
    for i in range(0, len(ctx), 64):
        chunk = ctx[i:i + 64]; flat = [j for lst in chunk for j in lst]
        xs = torch.stack([clips[j][np.linspace(0, clips[j].shape[0] - 1, 12).round().astype(int)] for j in flat]).to(dev)
        hs.append(W.body.head(W.body.inner(xs, [len(l) for l in chunk]))[:, 0])
    J["rank_head"] = torch.cat(hs).cpu().numpy()
    J["head_c"] = J["rank_head"] - J.groupby("look")["rank_head"].transform("mean")
    return J[["character", "look", "unit", "morph", "material", "rank_head", "head_c"]]


def between(df, col, key):
    """Share of sets (key) in which firm < soft < bouncy on col, and the soft position on the firm-to-bouncy line
    (0 = at firm, 1 = at bouncy; the true material order puts it in between)."""
    piv = df.pivot_table(index=key, columns="material", values=col, aggfunc="mean").dropna()
    f, s, b = piv["m2_firm"], piv[HO_MAT], piv["m4_bouncy"]
    ok = ((f < s) & (s < b)).mean()
    pos = ((s - f) / (b - f).where((b - f).abs() > 1e-6)).median()
    return float(ok), float(pos), int(len(piv))


def soft_readout(C, H=None):
    """Summaries for the held-out material from the probe's per-clip table C (jump clips of the test shapes)."""
    out = {}
    out["soft_between_decoded"], out["soft_pos_decoded"], out["n_sets"] = between(C, "decoded_peak_c", "set")
    out["soft_between_true"], out["soft_pos_true"], _ = between(C, "peak_c", "set")
    for name, d in (("soft", C[C.material == HO_MAT]), ("seen", C[C.material != HO_MAT])):
        out[f"jump_gain_{name}"] = float((d.decoded_peak_c * d.peak_c).sum() / (d.peak_c ** 2).sum())
    if H is not None:
        out["soft_between_head"], out["soft_pos_head"], out["n_looks"] = between(H, "head_c", "look")
        for m in sorted(H.material.unique()):
            out[f"head_c_{m}"] = float(H[H.material == m].head_c.mean())
    return out
