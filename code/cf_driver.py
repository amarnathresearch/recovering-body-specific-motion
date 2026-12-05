# ===== exp11: where should counterfactual supervision act? =====
# No weight is selected (selecting on any shape would leak a test fold): every loss is run at all three weights,
# which also gives the dose-response. All arms use the matched-pair sampler, so only the loss differs.
#   A  original losses, matched-pair sampler (the comparison baseline; NOT the v4 run, which used another sampler)
#   B  + pixel-space twin-difference loss,  weight in LAMS_PIX
#   C  + latent-space twin-difference loss, weight in LAMS_LAT
#   D  + both, at the middle weight (fixed in advance)
# Shape folds 0-2 x seeds in SEEDS. 8 configurations x 9 runs = 72 runs (~6-7 h on a T4).
# To add seeds 3-4 later, run again with SEEDS = [3, 4]; results are tagged by seed.
# Weights fixed in advance from loss sizes on a trained baseline (pilot, fold 0 seed 0): at weight 1 the latent
# twin-difference loss is 0.20 x the weighted rollout loss and the pixel one 0.09 x the decoder loss. These weights
# make each term 0.5x, 2x and 8x its sibling loss, so B and C get the same relative push.
LAMS_PIX = [5.0, 20.0, 80.0]
LAMS_LAT = [2.5, 10.0, 40.0]
FOLDS = [0, 1, 2]
SEEDS = [0, 1, 2]
CF_STEPS = STEPS
CONFIGS = [("A", 0.0, 0.0)] + [("B", l, 0.0) for l in LAMS_PIX] + [("C", 0.0, l) for l in LAMS_LAT] + [("D", LAMS_PIX[1], LAMS_LAT[1])]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)

set_actions()
U8, META = build_dataset(n_intents=N_INTENTS, size=64, workers=4, cache="toonbench_d.npz")
CLIPS = to_tensors(U8); TAB = make_table(META); AV = action_vectors(TAB)
MAKE = world_model_intent(AV); MATCHED = matched_twin_sampler(TAB)
F_ = folds(TAB, "shape")
for k in FOLDS:
    ci, cg = char_index(TAB, groups_of(TAB, [u for j, f in enumerate(F_) if j != k for u in f]))
    check_matched_batch(MATCHED, CLIPS, ci, cg, AV, np.random.default_rng(k), DEV, TAB)
print("matched-pair sampler checks passed: within every group of four twins the look, action and intent are shared, "
      "the four materials differ, and first frames and action commands are identical")
json.dump(dict(notebook="exp11_counterfactual_supervision v1",
               arm_A="matched-sampler baseline (same sampler as B-D; not the v4 baseline, which used the original twin sampler)",
               materials=sorted(TAB.material.unique()), configs=CONFIGS, folds=FOLDS, seeds=SEEDS, steps=CF_STEPS,
               batch=BATCH, clip_len=CLIP_LEN, decoder_fixed_for_pixel_term=True, latent_target_detached=True,
               height_units="64-px render units; x0.75 for the 48-px model input", torch=torch.__version__, device=DEV),
          open(f"cf_config_seeds{'-'.join(map(str, SEEDS))}.json", "w"), indent=1)

sfx = f"seeds{'-'.join(map(str, SEEDS))}"
rows, steps_all, clips_all = [], [], []
for k in FOLDS:
    test_u = F_[k]; train_u = [u for j, f in enumerate(F_) if j != k for u in f]
    for seed in SEEDS:
        for arm, lp, ll in CONFIGS:
            t0 = time.time()
            W = train_world_cf(CLIPS, TAB, groups_of(TAB, train_u), DEV, MATCHED, MAKE, steps=CF_STEPS, B=BATCH, L=CLIP_LEN,
                               lam_pix=lp, lam_lat=ll, seed=seed, log=lambda *a: None)
            summ, _ = evaluate_twins(W, "body", CLIPS, TAB, train_u, test_u, DEV, seed=seed, act_is_idx=True, bs=256)
            res, P, C = run_probe(W, AV, CLIPS, TAB, train_u, test_u, DEV, run_seed=100 * k + seed)
            pk = P[P.step.between(8, 10)]
            tag = dict(arm=arm, lam_pix=lp, lam_lat=ll, config=f"{arm}_{lp}_{ll}", fold=k, seed=seed)
            res.update(tag, test_units="|".join(test_u), minutes=(time.time() - t0) / 60,
                       twin_match=float(summ["twin_match_own_noturn"]), iou=float(summ["iou_own"]),
                       iou_copy_first=float(summ["iou_persist"]),
                       peak_pair_norm_ratio=float(pk.pair_norm_ratio.mean()), peak_pair_cos=float(pk.pair_cos.mean()),
                       peak_pair_err=float(pk.pair_err.mean()), final_l_lat=W.hist[-1][6], final_l_pix=W.hist[-1][7])
            rows.append(res)
            for D_ in (P, C):
                for a_, v_ in tag.items(): D_[a_] = v_
            steps_all.append(P); clips_all.append(C)
            torch.save(W.state_dict(), f"cf_model_{arm}_p{lp}_l{ll}_f{k}_s{seed}.pt")
            pd.DataFrame(rows).to_csv(f"cf_runs_{sfx}.csv", index=False)
            pd.concat(steps_all).to_csv(f"cf_steps_{sfx}.csv", index=False)
            pd.concat(clips_all).to_csv(f"cf_clips_{sfx}.csv", index=False)
            print(f"fold {k} seed {seed} {arm} pix {lp} lat {ll}: {res['minutes']:.1f} min | jump gain {res['jump_gain']:.2f} | "
                  f"swap slope {res['twin_swap_slope']:.2f} | peak size ratio {res['peak_pair_norm_ratio']:.2f} | "
                  f"IoU {res['iou']:.3f} | appearance swap {res['appearance_swap_shift_px']:.2f}px", flush=True)

# ---------------- Summary: each configuration, and its paired difference from arm A (same fold and seed)
R = pd.DataFrame(rows)
cols = ["jump_gain", "twin_swap_slope", "peak_pair_norm_ratio", "peak_pair_cos", "S2_pred_latent_gain", "S3_decoded_gain",
        "iou", "twin_match", "appearance_swap_shift_px", "self_swap_shift_px"]
print(R.groupby("config")[cols].mean().round(3).T.to_string())
A_ = R[R.arm == "A"].set_index(["fold", "seed"])[cols]
diffs = []
for cfg in R.config.unique():
    if cfg.startswith("A"): continue
    d = R[R.config == cfg].set_index(["fold", "seed"])[cols] - A_
    d["config"] = cfg; diffs.append(d.reset_index())
DF = pd.concat(diffs); DF.to_csv(f"cf_paired_vs_A_{sfx}.csv", index=False)
print("\nPaired difference from arm A (mean over fold x seed; positive = higher than A):")
print(DF.groupby("config")[cols].mean().round(3).T.to_string())
