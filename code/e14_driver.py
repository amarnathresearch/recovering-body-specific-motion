# ===== exp14 run: 2 models x 5 held-out families x 3 seeds (30 runs, about 2 h on a T4) =====
# no_body : predictor gets the action only
# infonce : + body code from the animal's OTHER actions (contrastive body encoder, as in v4)
# Training: open-loop rollout from the first frame (from_start=True), as in v4. Folds hold out one animal
# family at a time, so re-skins that share animations never cross a split.
VARIANTS_14 = ["no_body", "infonce"]
FOLD_FAMS = FAMILIES                 # one held-out family per fold
SEEDS_14 = [0, 1, 2]                 # use [0, 1] to save a third of the time
STEPS_14 = 3000
TRACK = "body"                       # camera follows the body: pose change only (as in the first paper)
import glob, json, os, time, platform
import pandas as pd

npz = sorted(glob.glob(f"{INPUT_ROOT}/**/dt4d2d.npz", recursive=True))
meta_f = sorted(glob.glob(f"{INPUT_ROOT}/**/dt4d2d_meta.json", recursive=True))
if not npz or not meta_f:
    raise SystemExit("dt4d2d.npz not found. Add Input -> Your Work -> your dt4d_build notebook, then run again.")
clips, tab = load_data(npz[0], meta_f[0], GROUPS_DT4D, track=TRACK, size=48)
assert len(tab) == 169 and tab.character.nunique() == 32, (len(tab), tab.character.nunique())
assert tab.group.nunique() == 21, tab.group.nunique()
assert set(tab.family) == set(FAMILIES), sorted(tab.family.unique())
assert all(v.shape == (16, 48, 48) for vs in clips.views for v in vs)
# Folds hold out one family at a time, but by MOTION GROUP: a group that spans two families goes, whole, to the
# fold of its majority family (pumaRW goes with the canine group it shares animations with). So no animation is
# ever on both sides of a split. "family" below = the fold family; the animal's own family is kept as family_own.
FOLD_OF = tab.groupby("group").family.agg(lambda s: s.value_counts().index[0])
tab["family_own"] = tab.family; tab["family"] = tab.group.map(FOLD_OF)
moved = tab[tab.family != tab.family_own].character.unique()
print("animals placed in another family's fold (shared animations):", list(moved))
assert (tab.groupby("group").family.nunique() == 1).all()
GROUP_SOURCE = "built-in 21 motion groups (first paper, final version)"
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, "| groups", tab.group.nunique(), "| clips per family", tab.family.value_counts().to_dict())

os.makedirs("e14_runs", exist_ok=True)
cfg = dict(variants=VARIANTS_14, folds=FOLD_FAMS, seeds=SEEDS_14, steps=STEPS_14, track=TRACK, batch=BATCH,
           clip_len=CLIP_LEN, from_start=True, group_source=GROUP_SOURCE, lam_nce=0.5, lam_sig=0.1, torch=torch.__version__,
           python=platform.python_version(), n_groups=int(tab.group.nunique()))
json.dump(cfg, open("e14_config.json", "w"), indent=1)

t_all = time.time()
for seed in SEEDS_14:
    for fam in FOLD_FAMS:
        test_groups = sorted(tab[tab.family == fam].group.unique())
        train_groups = sorted(tab[tab.family != fam].group.unique())
        for variant in VARIANTS_14:
            tag = f"{variant}__{fam}__s{seed}"
            if os.path.exists(f"e14_runs/{tag}__units.csv"):
                print("done already:", tag); continue
            print(f"== {tag}  ({(time.time() - t_all) / 60:.0f} min so far)")
            W = train_world(variant, clips, tab, train_groups, dev, steps=STEPS_14, B=BATCH, L=CLIP_LEN,
                            seed=seed, loss_kw=dict(from_start=True))
            C, U = evaluate_dyn(W, variant, clips, tab, test_groups, dev)
            for D in (C, U):
                D["variant"], D["fold"], D["seed"] = variant, fam, seed
            C.to_csv(f"e14_runs/{tag}__clips.csv", index=False)
            pd.DataFrame(W.hist, columns=["step", "one", "roll", "sig", "dec", "nce"]).to_csv(
                f"e14_runs/{tag}__hist.csv", index=False)
            U.to_csv(f"e14_runs/{tag}__units.csv", index=False)
            print(f"   units {len(U)} | calib gain {U.calib_gain.mean():.3f} | pred gain {U.own_gain.mean():.3f}"
                  f" | latent ratio {U.own_latratio.mean():.3f} | IoU {U.own_iou.mean():.3f}")
            del W
            if dev == "cuda":
                torch.cuda.empty_cache()
print(f"all runs finished in {(time.time() - t_all) / 60:.0f} min")
