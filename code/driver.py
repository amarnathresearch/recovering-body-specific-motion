# ===== Run: train the pixel world model on every shape fold and seed, then probe it =====
RUN_VARIANT = "infonce"          # the contrastive-code pixel model; add "naive" to compare
RUN_FOLDS = [0, 1, 2]
RUN_SEEDS = [0, 1, 2, 3, 4]
RUN_STEPS = STEPS                # 3000, as in the paper
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)
json.dump(dict(notebook="exp10_twin_probe v4 (frozen baseline)", variant=RUN_VARIANT, folds=RUN_FOLDS, seeds=RUN_SEEDS,
               steps=RUN_STEPS, batch=BATCH, clip_len=CLIP_LEN, n_intents=N_INTENTS, loss_kw=dict(from_start=True),
               height_units="64-px render units; x0.75 for the 48-px model input", torch=torch.__version__, device=DEV),
          open("probe_config.json", "w"), indent=1)

set_actions()
U8, META = build_dataset(n_intents=N_INTENTS, size=64, workers=4, cache="toonbench_d.npz")
CLIPS = to_tensors(U8); TAB = make_table(META); AV = action_vectors(TAB)
TWIN = twin_sampler(TAB, act_is_idx=True); MAKE = world_model_intent(AV)
F_ = folds(TAB, "shape")

rows, steps_all, clips_all = [], [], []
for k in RUN_FOLDS:
    test_u = F_[k]; train_u = [u for j, f in enumerate(F_) if j != k for u in f]
    for seed in RUN_SEEDS:
        t0 = time.time()
        W = train_world(RUN_VARIANT, CLIPS, TAB, groups_of(TAB, train_u), DEV, steps=RUN_STEPS, B=BATCH, L=CLIP_LEN,
                        seed=seed, log=lambda *a: None, model_fn=MAKE, sampler=TWIN, loss_kw=dict(from_start=True))
        W.eval()
        summ, _ = evaluate_twins(W, "body", CLIPS, TAB, train_u, test_u, DEV, seed=seed, act_is_idx=True, bs=256)
        res, P, C = run_probe(W, AV, CLIPS, TAB, train_u, test_u, DEV, run_seed=100 * k + seed)
        res.update(fold=k, seed=seed, variant=RUN_VARIANT, test_units="|".join(test_u), minutes=(time.time() - t0) / 60,
                   twin_match=float(summ["twin_match_own_noturn"]), iou=float(summ["iou_own"]),
                   iou_copy_first=float(summ["iou_persist"]))
        rows.append(res); P["fold"] = k; P["seed"] = seed; steps_all.append(P)
        C["fold"] = k; C["seed"] = seed; clips_all.append(C)
        pd.concat(clips_all).to_csv("probe_clips.csv", index=False)
        torch.save(W.state_dict(), f"probe_model_{RUN_VARIANT}_f{k}_s{seed}.pt")
        pd.DataFrame(rows).to_csv("probe_runs.csv", index=False)
        pd.concat(steps_all).to_csv("probe_steps.csv", index=False)
        print(f"fold {k} seed {seed}: {res['minutes']:.1f} min | twin match {res['twin_match']:.3f} | "
              f"code lin {res['S1_code_linear_r2']:.2f} (rand {res['S1_code_linear_r2_rand']:.2f}) | "
              f"pred-latent R2 {res['S2_pred_latent_r2']:.2f} gain {res['S2_pred_latent_gain']:.2f} | "
              f"decoded gain {res['S3_decoded_gain']:.2f} | swap slope {res['twin_swap_slope']:.2f}", flush=True)

# ===== Summary across all folds and seeds =====
R = pd.DataFrame(rows)
# unit-level view (as in the ToonTwins paper): average seeds within each unit first, then summarise the 18 units
CA = pd.concat(clips_all)
def _slope(g, a, b): return float((g[a] * g[b]).sum() / (g[b] ** 2).sum())
US = CA.groupby(["unit", "fold", "seed"]).apply(lambda g: pd.Series(dict(
    jump_gain=_slope(g, "decoded_peak_c", "peak_c"), twin_swap_slope=_slope(g, "swap_shift", "swap_true_gap"),
    appearance_swap_shift_px=g.appearance_swap_shift.abs().mean(), self_swap_shift_px=g.self_swap_shift.abs().mean(),
    nontwin_swap_shift_px=g.nontwin_swap_shift.abs().mean()))).reset_index()
US.to_csv("probe_units_by_seed.csv", index=False)                 # one row per unit x seed
U = US.drop(columns=["fold", "seed"]).groupby("unit").mean()        # average seeds within each unit
U.to_csv("probe_units.csv"); print("unit-level (n = %d units):" % len(U)); print(U.agg(["mean", "std", "min", "max"]).round(3).to_string())
cols = ["twin_match", "iou", "iou_copy_first", "S0_true_latent_r2", "S1_code_linear_r2", "S1_code_linear_r2_rand",
        "S1_code_mlp_r2", "S1_code_mlp_r2_rand", "S2_pred_latent_r2", "S2_pred_latent_gain", "S3_decoded_r2",
        "S3_decoded_gain", "jump_gain", "twin_swap_slope", "self_swap_shift_px", "appearance_swap_shift_px",
        "nontwin_swap_shift_px", "nontwin_true_gap_px"]
S = R[cols].agg(["mean", "std", "min", "max"]).T.round(3)
S.to_csv("probe_summary.csv")
print(S.to_string())
