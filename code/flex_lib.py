# ===== exp12: material rank ("how stiff or bouncy") as an explicit variable =====
# F0  original model (as v4: original twin sampler, contrastive body code)
# F1  F0 + auxiliary loss: a linear head on the body code predicts the material rank (target only, never an input)
# F2  F1 + the PREDICTED rank (from the context clips) is appended to the body code fed to the predictor
# F3  the TRUE rank is appended to the body code fed to the predictor, in training and at test (oracle)
# The rank is the generator's material order stiff < firm < soft < bouncy, scaled to -1, -1/3, 1/3, 1. All material
# parameters move together along this order, so it is one stiff-to-bouncy scale, not separate physical quantities.
MATS_ORDER = ["m1_stiff", "m2_firm", "m3_soft", "m4_bouncy"]
LAM_RANK = 1.0        # weight of the auxiliary rank loss (F1, F2). Set before the main run: in a 300-step pilot
                      # (fold 0, seed 0) the head did not learn at 0.1 (loss stayed at the target variance, twin order
                      # 50%) and did at 1.0 (twin order 100%); at 1.0 the term is comparable to the contrastive term.


def rank_of_idx(tab):
    r = tab.sort_values("idx").material.map({m: (i - 1.5) / 1.5 for i, m in enumerate(MATS_ORDER)}).values
    return torch.tensor(r, dtype=torch.float32)


class RankBody(nn.Module):
    """Wraps the original body encoder. Returns the 32-d code (F0, F1) or [code, rank] (F2: predicted, F3: true).
    For F3 the true rank is looked up from the context clip indices (all from the same character), never from
    the query clip."""
    def __init__(self, inner, mode, ranks, zdim=32):
        super().__init__()
        self.inner, self.mode = inner, mode
        self.head = nn.Linear(zdim, 1)
        self.register_buffer("ranks", ranks)
        self._idx = None; self._rank = None

    def forward(self, xs, n):
        z = self.inner(xs, n)
        if self.mode in ("F0", "F1"):
            return z
        if self.mode == "F2":
            return torch.cat([z, self.head(z)], 1)
        if self._rank is not None:
            r = self._rank
        else:
            assert self._idx is not None, "oracle rank needs the context clip indices"
            first = torch.tensor([lst[0] for lst in self._idx], device=z.device)
            r = self.ranks.to(z.device)[first][:, None]
            for lst in self._idx:
                assert len(set(self.ranks[torch.tensor(lst)].tolist())) == 1, "context clips from different materials"
        return torch.cat([z, r], 1)


def world_model_flex(AV, mode, ranks):
    def make():
        W = world_model_intent(AV)()
        W.body = RankBody(W.body, mode, ranks)
        if mode in ("F2", "F3"):
            W.pred = IntentPredictor(AV, zdim=33); W.zdim = 33
        return W
    return make


_codes_for_original = codes_for
def codes_for(W, clips, idx_lists, dev, L=12, bs=64):
    """Same as the original, but tells a RankBody which context clips each code comes from (for the F3 oracle)."""
    if not isinstance(getattr(W, "body", None), RankBody):
        return _codes_for_original(W, clips, idx_lists, dev, L=L, bs=bs)
    out = []
    for i in range(0, len(idx_lists), bs):
        chunk = idx_lists[i:i + bs]
        flat = [j for lst in chunk for j in lst]
        xs = torch.stack([clips[j][np.linspace(0, clips[j].shape[0] - 1, L).round().astype(int)] for j in flat]).to(dev)
        W.body._idx = chunk
        out.append(W.body(xs, [len(l) for l in chunk]))
        W.body._idx = None
    return torch.cat(out)


def train_world_flex(clips, tab, train_groups, dev, sampler, model_fn, mode, ranks, steps=3000, B=16, L=12,
                     lam_nce=0.5, lam_sig=0.1, seed=0, log=print):
    """train_world (variant 'infonce', loss_kw from_start=True) plus the rank pathway. With mode F0 it is
    the same computation as train_world."""
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    W = model_fn().to(dev)
    opt = torch.optim.AdamW(W.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=max(0.05, 3 / steps))
    cidx, cgroup = char_index(tab, train_groups)
    R = ranks.to(dev); hist = []; t0 = time.time()
    for step in range(steps):
        cA, nA, cB, nB, tgt, act, grp = sampler(clips, cidx, cgroup, B, L, rng, dev, need_two=True)
        zA = W.body.inner(cA, nA); zB = W.body.inner(cB, nB)
        l_nce = infonce(zA, zB, grp)
        r_true = R[act][:, None]                          # the target character's rank (same for its context)
        r_hat = W.body.head(zA)
        l_rank = F.mse_loss(r_hat, r_true) if mode in ("F1", "F2") else torch.zeros((), device=dev)
        z = zA if mode in ("F0", "F1") else torch.cat([zA, r_hat if mode == "F2" else r_true], 1)
        l_one, l_roll, l_sig, l_dec = world_losses(W, tgt, z, act, from_start=True)
        loss = l_one + 0.5 * l_roll + lam_sig * l_sig + l_dec + lam_nce * l_nce + LAM_RANK * l_rank
        loss.backward(); nn.utils.clip_grad_norm_(W.parameters(), 1.0); opt.step(); opt.zero_grad(); sched.step()
        if step % 25 == 0 or step == steps - 1:
            hist.append((step, l_one.item(), l_roll.item(), l_sig.item(), l_dec.item(), l_nce.item(), l_rank.item()))
        if step % max(1, steps // 5) == 0 or step == steps - 1:
            log(f"    {mode} step {step:5d} one {l_one.item():.4f} roll {l_roll.item():.4f} dec {l_dec.item():.4f} "
                f"nce {l_nce.item():.3f} rank {l_rank.item():.3f} {time.time()-t0:.0f}s")
    W.hist = hist
    return W.eval()


@torch.no_grad()
def rank_readout(W, clips, tab, train_u, test_u, dev):
    """How well the model knows the material rank of held-out characters, from context clips only (query action
    excluded). Twin-centred ordering of the four look-alike twins: (a) a ridge probe on the 32-d code (all arms),
    (b) the model's own rank head (F1, F2)."""
    from scipy.stats import spearmanr
    J = tab[tab.action == "jump"].drop_duplicates("character").reset_index(drop=True)
    bych = {c: g for c, g in tab.groupby("character")}
    ctx = [context_idx(bych[c], "jump", seed=0) for c in J.character]
    xs_codes = []
    for i in range(0, len(ctx), 64):
        chunk = ctx[i:i + 64]; flat = [j for lst in chunk for j in lst]
        xs = torch.stack([clips[j][np.linspace(0, clips[j].shape[0] - 1, 12).round().astype(int)] for j in flat]).to(dev)
        xs_codes.append(W.body.inner(xs, [len(l) for l in chunk]))
    Z = torch.cat(xs_codes); head = W.body.head(Z)[:, 0].cpu().numpy(); Z = Z.cpu().numpy()
    y = J.material.map({m: i for i, m in enumerate(MATS_ORDER)}).values.astype(float)
    tr = J.unit.isin(train_u).values; te = J.unit.isin(test_u).values; looks = J.look.values
    cen = lambda X: X - pd.DataFrame(X).groupby(looks).transform("mean").values
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))).fit(cen(Z)[tr], cen(y[:, None])[tr, 0])
    probe = m.predict(cen(Z)[te])
    def order(p):
        L = np.unique(looks[te]); yt = y[te]; lk = looks[te]
        rho = np.nanmean([spearmanr(p[lk == l], yt[lk == l])[0] for l in L])
        exact = np.mean([np.array_equal(np.argsort(p[lk == l]), np.argsort(yt[lk == l])) for l in L])
        return float(rho), float(exact)
    out = {}
    out["rank_probe_rho"], out["rank_probe_all4"] = order(probe)
    out["rank_head_rho"], out["rank_head_all4"] = order(head[te]) if W.body.mode in ("F1", "F2") else (np.nan, np.nan)
    return out
