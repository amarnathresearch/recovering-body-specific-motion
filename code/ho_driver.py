# ===== exp13 run: F0 and F1 trained WITHOUT the soft material; tested on all four (18 runs, ~1.5 h on a T4) =====
ARMS = ["F0", "F1"]
FOLDS = [0, 1, 2]
SEEDS = [0, 1, 2]
HO_STEPS = STEPS
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)

set_actions()
U8, META = build_dataset(n_intents=N_INTENTS, size=64, workers=4, cache="toonbench_d.npz")
CLIPS = to_tensors(U8); TAB = make_table(META); AV = action_vectors(TAB)
RANKS = rank_of_idx(TAB)                         # soft keeps its value in the buffer, but no soft clip is ever trained on
TAB_TR = TAB[TAB.material != HO_MAT]             # training table: soft characters removed
TWIN = twin_sampler(TAB_TR, act_is_idx=True)     # sets of 3 look-alike twins (stiff, firm, bouncy)
F_ = folds(TAB, "shape")
assert HO_MAT not in set(TAB_TR.material) and TAB_TR.material.nunique() == 3
assert np.allclose(sorted(np.unique(RANKS[torch.tensor(TAB_TR.idx.values)].numpy())), [-1, -1 / 3, 1], atol=1e-6)
print("held-out checks passed: training sees", sorted(TAB_TR.material.unique()))
sfx = f"seeds{'-'.join(map(str, SEEDS))}"
json.dump(dict(notebook="exp13_heldout_material v1", arms=ARMS, held_out=HO_MAT, lam_rank=LAM_RANK, folds=FOLDS,
               seeds=SEEDS, steps=HO_STEPS, batch=BATCH, clip_len=CLIP_LEN,
               sampler="original twin_sampler on the table without soft (3 twins per look)",
               rank_seen="stiff -1, firm -1/3, bouncy +1 (soft +1/3 never shown)", torch=torch.__version__, device=DEV),
          open(f"ho_config_{sfx}.json", "w"), indent=1)

rows, clips_all, heads_all = [], [], []
for k in FOLDS:
    test_u = F_[k]; train_u = [u for j, f in enumerate(F_) if j != k for u in f]
    for seed in SEEDS:
        for arm in ARMS:
            t0 = time.time()
            W = train_world_flex(CLIPS, TAB_TR, groups_of(TAB_TR, train_u), DEV, TWIN, world_model_flex(AV, arm, RANKS),
                                 arm, RANKS, steps=HO_STEPS, B=BATCH, L=CLIP_LEN, seed=seed, log=lambda *a: None)
            summ, _ = evaluate_twins(W, "body", CLIPS, TAB, train_u, test_u, DEV, seed=seed, act_is_idx=True, bs=256)
            res, P, C = run_probe(W, AV, CLIPS, TAB, train_u, test_u, DEV, run_seed=100 * k + seed)
            H = head_by_material(W, CLIPS, TAB, test_u, DEV)
            res.update(soft_readout(C, H if arm == "F1" else None))
            pk = P[P.step.between(8, 10)]
            tag = dict(arm=arm, fold=k, seed=seed)
            res.update(tag, minutes=(time.time() - t0) / 60, iou=float(summ["iou_own"]),
                       peak_pair_norm_ratio=float(pk.pair_norm_ratio.mean()), final_l_rank=W.hist[-1][6])
            rows.append(res)
            for D_ in (C, H):
                for a_, v_ in tag.items(): D_[a_] = v_
            clips_all.append(C); heads_all.append(H)
            pd.DataFrame(rows).to_csv(f"ho_runs_{sfx}.csv", index=False)
            pd.concat(clips_all).to_csv(f"ho_clips_{sfx}.csv", index=False)
            pd.concat(heads_all).to_csv(f"ho_heads_{sfx}.csv", index=False)
            print(f"fold {k} seed {seed} {arm}: {res['minutes']:.1f} min | jump gain all {res['jump_gain']:.2f} "
                  f"soft {res['jump_gain_soft']:.2f} seen {res['jump_gain_seen']:.2f} | soft between firm and bouncy: "
                  f"decoded {res['soft_between_decoded']:.2f}"
                  + (f", head {res['soft_between_head']:.2f}" if arm == "F1" else "") + f" | IoU {res['iou']:.3f}", flush=True)

R = pd.DataFrame(rows)
cols = ["jump_gain", "jump_gain_soft", "jump_gain_seen", "soft_between_decoded", "soft_pos_decoded",
        "soft_between_true", "peak_pair_norm_ratio", "iou", "soft_between_head", "soft_pos_head",
        "head_c_m1_stiff", "head_c_m2_firm", "head_c_m3_soft", "head_c_m4_bouncy"]
cols = [c for c in cols if c in R]
print(R.groupby("arm")[cols].mean().round(3).T.to_string())
D_ = (R[R.arm == "F1"].set_index(["fold", "seed"])[cols] - R[R.arm == "F0"].set_index(["fold", "seed"])[cols])
D_.reset_index().to_csv(f"ho_paired_F1_minus_F0_{sfx}.csv", index=False)
print("\nF1 minus F0 (mean over fold x seed):")
print(D_.mean().round(3).to_string())
import zipfile
with zipfile.ZipFile("exp13_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in [f"ho_config_{sfx}.json", f"ho_runs_{sfx}.csv", f"ho_clips_{sfx}.csv", f"ho_heads_{sfx}.csv",
              f"ho_paired_F1_minus_F0_{sfx}.csv"]:
        z.write(f)
print("Saved exp13_results.zip: attach it in the chat.")
