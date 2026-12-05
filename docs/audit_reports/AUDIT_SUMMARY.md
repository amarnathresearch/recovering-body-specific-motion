# Independent audits

Both audits were run by a separate agent that had not seen the analysis, working from the raw CSV files with its own code. Code and tables are in the two subfolders.

## Audit 1: exp0, exp10 (v4), exp11, exp12, exp13

- 33 of 34 headline claims recomputed; 31 reproduce exactly or within bootstrap noise.
- Corrected: exp13 placement test Holm p = 0.097 (report had 0.11). A labelling slip in the audit request (IoU) was the requester's, not the report's.
- Definitions now stated: jump gain = unit-level mean of per-run slopes (v4 0.258; pooled per-run slope 0.438); colour/self ratio 4.3× = mean over units of unit ratios (per-run 4.95, ratio of grand means 3.70); exp11 "strongest" arms = largest weights.
- Concerns raised:
  - units sit in 6 body plans, so Wilcoxon over 18 units is anti-conservative. Follow-up exact sign-flip test over the 6 body-plan means: exp12 F1 and exp13 F1 improve in 6/6 body plans (p = 0.031, the smallest possible).
  - each unit is tested in one fold; Holm families are per experiment; comparisons with v4 cross experiments.
  - the rank-head chance level is 1/3 once firm < bouncy is given (untrained F0 head: 0.32).

## Audit 2: exp14 (DeformingThings4D)

- All claims reproduce. Per-run units match the stored files to ~1e-16.
- Tests and CIs are at motion-group level; no clip-level pseudo-replication.
- Leave-one-family-out: prediction minus calibration stays between −0.50 and −0.58, with every CI excluding 0.
- Groups: 21 confirmed. In the corrected run no group crosses a split. The superseded run's cross-split shared animations are confirmed from the metadata.
- Body-code drop (+0.068 → +0.038): consistent with run-to-run noise (GPU nondeterminism) plus a possible modest leak contribution in the canine fold; not proven to be leakage. Unaffected folds still show +0.055 (uncorrected p = 0.027).
- No code bug biasing prediction or calibration was found. Caveats:
  - the latent-norm ratio is not a retention measure;
  - the decoder is trained on true latents only;
  - evaluation uses 15 steps vs 11 in training;
  - the 26% DT4D and 27% ToonTwins fractions use different metrics.
- New flag: tigerD8H (cat fold) matches the canine/puma cluster's frame counts on three actions. The sensitivity run excluding it and that group gives the same result (−0.549, 19/19).
