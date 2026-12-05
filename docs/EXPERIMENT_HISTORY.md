# Experiment history (frozen 2026-11-25)

Results in this archive are frozen. Nothing below is to be re-run or re-tuned for the paper. Superseded outputs are kept, clearly marked, not deleted.

## Experiments

| Exp | Notebook | Runs | Question | Headline (unit level) |
|---|---|---|---|---|
| exp0 | notebooks/exp0/exp0_validate.py | – | Is the ToonTwins centroid jump measure valid? | twin-centred r = 0.998 with the renderer, slope 1.00 |
| exp10 (v4) | notebooks/exp10/exp10_twin_probe.ipynb | 15 (3 folds × 5 seeds) | Where is the twin jump difference lost? | encoder gain 1.00; decoder on true latents 0.945; prediction 0.258; latent pair size at jump peak 0.34 of true (15/15 runs < 1) |
| exp11 | notebooks/exp11/exp11_counterfactual_supervision.ipynb | 72 | Do counterfactual pixel / latent twin-difference losses fix it? | best (D, combined) vs its baseline A +0.22, Holm p = 0.003; vs v4 +0.06, p = 0.28 (A used a matched sampler that weakened it) |
| exp12 | notebooks/exp12/exp12_material_rank.ipynb | 36 | Does a material-rank objective help? | F1 (rank head) +0.243 vs F0, 17/18 units, Holm p < 0.001; +0.256 vs v4; F3 oracle +0.410; 6/6 body plans |
| exp13 | notebooks/exp13/exp13_heldout_material.ipynb | 18 | Is it a scale or four labels? (soft never trained) | F1 vs F0 +0.207, 17/18, Holm p < 0.001, 6/6 body plans; rank head places unseen soft between firm and bouncy in 94% of looks; soft-only jump gain +0.09 n.s. |
| exp14 | notebooks/exp14/exp14_dt4d_diagnosis.ipynb | 30 | Does the bottleneck appear on DeformingThings4D? | decoder on true latents 0.748; prediction 0.193; difference −0.555, 21/21 groups, Holm p < 0.001; body code +0.04 n.s. |

Units: ToonTwins = 18 body plan × shape units; DT4D = 21 motion groups. Seeds averaged within unit. 95% CIs: two-level bootstrap (body plan or family, then unit), 10,000 draws. Wilcoxon over units, Holm within each experiment's stated family of tests.

## Corrections and superseded results

1. **DT4D motion groups: 24 → 21 (exp14).**
   - The first exp14 run used a 24-group list rebuilt from an early message. A later re-skin check (7 Nov) had found that canieLTT, huskydog3T (identical vertex motion), foxWDFS and pumaRW (correlation 0.93–0.98) share animations across the canine and cat/raccoon/hog families. With family folds, pumaRW's copy of those animations was in training when the canine animals were tested, and vice versa.
   - Corrected version: these four form one group (21 groups total); folds are made by group, and pumaRW is tested in the canine fold. The notebook asserts exactly 21 groups and that no group crosses a split.
   - The original `motion_groups.json` could not be found. The 21 groups are RECONSTRUCTED from the first paper's re-skin checks and match its final count of 21. Say so in the methods.
   - Superseded: `raw_results/exp14_superseded_24groups/`, `configs/exp14_config_24groups_SUPERSEDED.json`, `logs/exp14_SUPERSEDED_24groups.log`, `notebooks/exp14/superseded/`.
   - Effect: the decoder-vs-prediction gap is unchanged (−0.54 vs −0.56). The body-code gain went from +0.068 (Holm p = 0.008) to +0.038 (Holm p = 0.33). The audit found this consistent with run-to-run noise plus a possible modest leak contribution; leakage is not proven as the cause.
2. **exp14 wording of centring.** First description said "minus the other animals"; the code subtracts the mean of all held-out clips of the action, the clip itself included (as ToonTwins twin-centring). Wording corrected; leave-one-out centring reported as a sensitivity check (−0.557, unchanged).
3. **exp13 report values.** Placement-test Holm p corrected 0.11 → 0.10. Rank-head share is counted over looks (108), not jump sets.
4. **exp12 rank weight.** LAM_RANK set to 1.0 after a 300-step pilot on fold 0 seed 0 (0.1 did not learn). Disclosed in the notebook and config.
5. **exp11 normalised latent loss.** Replaced by plain MSE after the pilot exploded (value 124); weights set from loss magnitudes on the pilot; all three strengths reported, none selected.

## Claims that must NOT be made (from the audits)

- The DT4D 26% and ToonTwins 27% retained fractions are not one quantity measured twice (different metrics: one jump peak vs 15 steps × 5 moments; twin-centred vs action-centred). Use them as a qualitative parallel.
- The DT4D latent-norm ratio (≈1.05) is not a retention measure (norms only, no direction; drift inflates it). Do not claim "right size, wrong content" from it.
- On DT4D the decoder is trained on true latents only; part of the gap may be decoder sensitivity to predicted latents. On ToonTwins the latent pair size (0.34) shows the loss before decoding.
- "Material-rank improves jump prediction for an UNSEEN material" is not established (soft-only +0.09, CI −0.22 to 0.40).
- The material-rank fix is shown on ToonTwins only (DT4D has no material labels).

## Known limits

- Each ToonTwins unit is tested in one fold only (shape s_k in fold k).
- Comparisons with v4 cross experiments (paired by unit only; v4 has 5 seeds, others 3).
- DT4D: evaluation rolls out 15 steps, training windows had 11.
- DT4D: tigerD8H and the doggieMN5/foxYSY/foxZED trio have matching frame counts with other animals; not merged. Sensitivity excluding tigerD8H and the canine/puma group: −0.549, 19/19 groups, unchanged.

## Not in this archive

- **Model checkpoints.** They were written to the Kaggle notebook outputs (exp12 saves them; exp13 and exp14 do not). A qualitative-figure notebook (Fig. 5) needs checkpoints: either download the exp12 ones from Kaggle, or retrain the frozen configuration with the same seed purely for illustration (stated as such).
- DeformingThings4D data (licence: not redistributable). `dt4d2d.npz` is produced by the user's private `dt4d_build` Kaggle notebook.
- Hashes confirm the notebooks as sent. That each Kaggle run used exactly these files is confirmed from log content for exp13 and exp14; for exp10–exp12 it is assumed from the matching outputs.

## Script-to-file note

The analysis scripts read the short local names they were run with: `clips.csv`, `steps.csv`, `runs.csv` (exp10), `cfclips.csv`, `cfruns.csv`, `cfsteps.csv` (exp11), `fxclips.csv`, `fxruns.csv`, `fxsteps.csv` (exp12), and the exp13/exp14 names as stored. Copy or rename the raw files accordingly before re-running.
