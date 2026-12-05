# ===== exp12 run: F0-F3 on shape folds 0-2 x seeds 0-2 (36 runs, ~3 h on a T4) =====
# All arms: the ORIGINAL twin sampler (as v4; exp11 showed the matched sampler weakens the baseline and no pair
# loss is used here), same splits, steps, seeds and evaluation. F0 repeats the v4 setup.
ARMS = ["F0", "F1", "F2", "F3"]
FOLDS = [0, 1, 2]
SEEDS = [0, 1, 2]
FX_STEPS = STEPS
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)

set_actions()
U8, META = build_dataset(n_intents=N_INTENTS, size=64, workers=4, cache="toonbench_d.npz")
CLIPS = to_tensors(U8); TAB = make_table(META); AV = action_vectors(TAB)
RANKS = rank_of_idx(TAB); TWIN = twin_sampler(TAB, act_is_idx=True)
F_ = folds(TAB, "shape")
# checks: rank follows the material order; every character has one rank; context never holds the query action
assert np.allclose(np.unique(RANKS.numpy()), [(i - 1.5) / 1.5 for i in range(4)], atol=1e-6), "rank values"
assert (TAB.groupby("character").material.nunique() == 1).all()
print("rank checks passed")
sfx = f"seeds{'-'.join(map(str, SEEDS))}"
json.dump(dict(notebook="exp12_material_rank v1", arms=ARMS, lam_rank=LAM_RANK, lam_rank_note="1.0 chosen after a 300-step pilot on fold 0 seed 0 in which 0.1 did not learn", folds=FOLDS, seeds=SEEDS, steps=FX_STEPS,
               batch=BATCH, clip_len=CLIP_LEN, sampler="original twin_sampler (as v4)", rank="material order stiff<firm<soft<bouncy -> -1,-1/3,1/3,1",
               height_units="64-px render units; x0.75 for the 48-px model input", torch=torch.__version__, device=DEV),
          open(f"flex_config_{sfx}.json", "w"), indent=1)

rows, steps_all, clips_all = [], [], []
for k in FOLDS:
    test_u = F_[k]; train_u = [u for j, f in enumerate(F_) if j != k for u in f]
    for seed in SEEDS:
        for arm in ARMS:
            t0 = time.time()
            W = train_world_flex(CLIPS, TAB, groups_of(TAB, train_u), DEV, TWIN, world_model_flex(AV, arm, RANKS), arm, RANKS,
                                 steps=FX_STEPS, B=BATCH, L=CLIP_LEN, seed=seed, log=lambda *a: None)
            summ, _ = evaluate_twins(W, "body", CLIPS, TAB, train_u, test_u, DEV, seed=seed, act_is_idx=True, bs=256)
            res, P, C = run_probe(W, AV, CLIPS, TAB, train_u, test_u, DEV, run_seed=100 * k + seed)
            res.update(rank_readout(W, CLIPS, TAB, train_u, test_u, DEV))
            pk = P[P.step.between(8, 10)]
            tag = dict(arm=arm, fold=k, seed=seed)
            res.update(tag, test_units="|".join(test_u), minutes=(time.time() - t0) / 60,
                       twin_match=float(summ["twin_match_own_noturn"]), iou=float(summ["iou_own"]),
                       iou_copy_first=float(summ["iou_persist"]), peak_pair_norm_ratio=float(pk.pair_norm_ratio.mean()),
                       peak_pair_cos=float(pk.pair_cos.mean()), peak_pair_err=float(pk.pair_err.mean()), final_l_rank=W.hist[-1][6])
            rows.append(res)
            for D_ in (P, C):
                for a_, v_ in tag.items(): D_[a_] = v_
            steps_all.append(P); clips_all.append(C)
            torch.save(W.state_dict(), f"flex_model_{arm}_f{k}_s{seed}.pt")
            pd.DataFrame(rows).to_csv(f"flex_runs_{sfx}.csv", index=False)
            pd.concat(steps_all).to_csv(f"flex_steps_{sfx}.csv", index=False)
            pd.concat(clips_all).to_csv(f"flex_clips_{sfx}.csv", index=False)
            print(f"fold {k} seed {seed} {arm}: {res['minutes']:.1f} min | jump gain {res['jump_gain']:.2f} | swap slope {res['twin_swap_slope']:.2f} | "
                  f"peak size ratio {res['peak_pair_norm_ratio']:.2f} | IoU {res['iou']:.3f} | rank order (probe/head) "
                  f"{res['rank_probe_all4']:.2f}/{res['rank_head_all4']:.2f} | appearance swap {res['appearance_swap_shift_px']:.2f}px", flush=True)

R = pd.DataFrame(rows)
cols = ["jump_gain", "twin_swap_slope", "peak_pair_norm_ratio", "peak_pair_cos", "S3_decoded_gain", "iou", "twin_match",
        "rank_probe_all4", "rank_head_all4", "appearance_swap_shift_px", "self_swap_shift_px"]
print(R.groupby("arm")[cols].mean().round(3).T.to_string())
B_ = R[R.arm == "F0"].set_index(["fold", "seed"])[cols]
diffs = []
for arm in ARMS[1:]:
    d = R[R.arm == arm].set_index(["fold", "seed"])[cols] - B_; d["arm"] = arm; diffs.append(d.reset_index())
DF = pd.concat(diffs); DF.to_csv(f"flex_paired_vs_F0_{sfx}.csv", index=False)
print("\nPaired difference from F0 (mean over fold x seed; positive = higher than F0):")
print(DF.groupby("arm")[cols].mean().round(3).T.to_string())
