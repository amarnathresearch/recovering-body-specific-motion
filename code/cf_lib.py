# ===== Counterfactual (twin-difference) supervision: matched-pair sampler, losses, training =====
# Arms: A = original losses; B = + pixel-space twin-difference loss; C = + latent-space twin-difference loss;
# D = + both. All arms use the SAME matched-pair sampler, so only the loss differs between arms.
# Twin differences are taken by centring within each four-twin group (the four-twin form of z_A - z_B), so any
# error shared by all four twins cancels and only the body-specific difference is supervised.
from torch.func import functional_call


def matched_twin_sampler(tab, per_look=4):
    """Like twin_sampler, but the four twins of a look share ONE target action and ONE intent, so they get the
    same first frame and the same action command; only the body differs. Context clips (other actions) are
    drawn per twin as before."""
    look_of = tab.drop_duplicates("character").set_index("character").look.to_dict()
    key = {(r.character, r.action, r.intent): r.idx for r in tab.itertuples()}
    ints = {a: sorted(g.intent.unique()) for a, g in tab.groupby("action")}

    def sample(clips, cidx, cgroup, B, L, rng, dev, need_two=True):
        looks = {}
        for c in cidx:
            looks.setdefault(look_of[c], []).append(c)
        full = [l for l, cs in looks.items() if len(cs) == per_look]
        pick_looks = rng.choice(full, size=max(1, B // per_look), replace=len(full) < B // per_look)
        ctxA, nA, ctxB, nB, tgt, act, grp, pair = [], [], [], [], [], [], [], []
        for gi, l in enumerate(pick_looks):
            cs = sorted(looks[l])
            a_t = rng.choice(sorted(cidx[cs[0]]))                 # shared target action
            it = rng.choice(ints[a_t])                            # shared intent
            for c in cs:
                rest = [a for a in cidx[c] if a != a_t]; rng.shuffle(rest)
                k = max(1, len(rest) // 2)
                for lst, n_l, acts_ in ((ctxA, nA, rest[:k]), (ctxB, nB, rest[k:])):
                    for a in acts_:
                        lst.append(window(pick_view(clips, rng.choice(cidx[c][a]), rng), L, rng))
                    n_l.append(len(acts_))
                ti = key[(c, a_t, it)]
                tgt.append(clips[ti]); act.append(int(ti)); grp.append(cgroup[c]); pair.append(gi)
        st = lambda x: torch.stack(x).to(dev)
        return st(ctxA), nA, st(ctxB), nB, st(tgt), torch.tensor(act, device=dev), grp, torch.tensor(pair, device=dev)
    return sample


def check_matched_batch(sampler, clips, cidx, cgroup, AV, rng, dev, tab, B=16, L=12):
    """Validity checks on real batches: within each group of four twins, the look, target action and intent are
    shared, the four materials are all different, and the first frames and action commands are identical."""
    by_idx = tab.set_index("idx")
    for _ in range(20):
        *_, tgt, act, grp, pair = sampler(clips, cidx, cgroup, B, L, rng, dev)
        for g in pair.unique():
            m = pair == g
            assert (tgt[m][:, 0] - tgt[m][0, 0]).abs().max().item() == 0, "twins do not share the first frame"
            av = AV[act[m].cpu()]
            assert (av - av[0]).abs().max().item() == 0, "twins do not share the action command"
            assert m.sum().item() == 4, "group is not four twins"
            rows = by_idx.loc[act[m].cpu().numpy()]
            assert rows.look.nunique() == 1, "twins do not share the look"
            assert rows.action.nunique() == 1, "twins do not share the target action"
            assert rows.intent.nunique() == 1, "twins do not share the intent"
            assert rows.material.nunique() == 4, "the four twins do not have four different materials"
    return True


def centre_groups(X, pair):
    """X (B, ...) -> X minus the mean of its four-twin group."""
    G = int(pair.max().item()) + 1
    flat = X.reshape(X.shape[0], -1)
    mean = torch.zeros(G, flat.shape[1], device=X.device).index_add_(0, pair, flat)
    cnt = torch.bincount(pair, minlength=G).clamp_min(1).to(X.dtype)[:, None]
    return (flat - (mean / cnt)[pair]).view_as(X)


def world_losses_cf(W, tgt, z, act, pair, lam_pix=0.0, lam_lat=0.0):
    """The original world losses (from_start=True, as in exp3), plus the twin-difference losses.
    Latent: predicted vs true twin differences (MSE, as the rollout loss), true latents detached (fixed target).
    Pixel:  decoded predictions vs true frames, twin differences; the decoder is used as a FIXED lens for this
            term (its weights get no gradient from it), so the term can only change the encoder/predictor/body
            code, as the latent term does. Per-pixel MSE, as the decoder loss."""
    B, L = tgt.shape[:2]
    e = W.enc(tgt.reshape(B * L, *tgt.shape[2:])).view(B, L, -1)
    zz = z[:, None].expand(B, L - 2, z.shape[1]).reshape(-1, z.shape[1])
    aa = act[:, None].expand(B, L - 2).reshape(-1)
    pred1 = W.pred(e[:, 1:-1].reshape(-1, e.shape[2]), e[:, :-2].reshape(-1, e.shape[2]), zz, aa)
    l_one = F.mse_loss(pred1, e[:, 2:].reshape(-1, e.shape[2]))
    ep = ec = e[:, 0]; l_roll = 0.0; preds = []
    for k in range(L - 1):
        en = W.pred(ec, ep, z, act)
        l_roll = l_roll + F.mse_loss(en, e[:, k + 1]) / (L - 1)
        preds.append(en); ep, ec = ec, en
    l_sig = sigreg(e.reshape(-1, e.shape[2]))
    rec = W.dec(e.reshape(-1, e.shape[2]).detach())
    y = tgt.reshape(-1, *tgt.shape[2:])
    l_dec = ((1 + 4 * (y > 0.05).float()) * (rec - y) ** 2).mean()
    P = torch.stack(preds, 1)                                             # (B, L-1, D)
    zero = torch.zeros((), device=tgt.device)
    l_lat = l_pix = zero
    if lam_lat > 0:
        dz = centre_groups(e[:, 1:].detach(), pair); dp = centre_groups(P, pair)
        l_lat = F.mse_loss(dp, dz)                       # same units as the rollout loss
    if lam_pix > 0:
        frozen = {n: p.detach() for n, p in W.dec.named_parameters()}
        xh = functional_call(W.dec, frozen, (P.reshape(-1, P.shape[-1]),)).view(B, L - 1, *tgt.shape[2:])
        dx = centre_groups(tgt[:, 1:], pair); dxh = centre_groups(xh, pair)
        l_pix = F.mse_loss(dxh, dx)                      # same units as the decoder loss (per pixel)
    return l_one, l_roll, l_sig, l_dec, l_lat, l_pix


def train_world_cf(clips, tab, train_groups, dev, sampler, model_fn, steps=3000, B=16, L=12, lam_nce=0.5,
                   lam_sig=0.1, lam_pix=0.0, lam_lat=0.0, seed=0, log=print):
    """train_world (variant 'infonce') with the matched sampler and the twin-difference losses."""
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    W = model_fn().to(dev)
    opt = torch.optim.AdamW(W.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=max(0.05, 3 / steps))
    cidx, cgroup = char_index(tab, train_groups)
    hist = []; t0 = time.time()
    for step in range(steps):
        cA, nA, cB, nB, tgt, act, grp, pair = sampler(clips, cidx, cgroup, B, L, rng, dev)
        z = W.body(cA, nA); l_nce = infonce(z, W.body(cB, nB), grp)
        l_one, l_roll, l_sig, l_dec, l_lat, l_pix = world_losses_cf(W, tgt, z, act, pair, lam_pix, lam_lat)
        loss = l_one + 0.5 * l_roll + lam_sig * l_sig + l_dec + lam_nce * l_nce + lam_lat * l_lat + lam_pix * l_pix
        loss.backward(); nn.utils.clip_grad_norm_(W.parameters(), 1.0); opt.step(); opt.zero_grad(); sched.step()
        if step % 25 == 0 or step == steps - 1:
            hist.append((step, l_one.item(), l_roll.item(), l_sig.item(), l_dec.item(), l_nce.item(), l_lat.item(), l_pix.item()))
        if step % max(1, steps // 5) == 0 or step == steps - 1:
            log(f"    step {step:5d} one {l_one.item():.4f} roll {l_roll.item():.4f} dec {l_dec.item():.4f} "
                f"nce {l_nce.item():.3f} lat {l_lat.item():.3f} pix {l_pix.item():.3f} {time.time()-t0:.0f}s")
    W.hist = hist
    return W.eval()
