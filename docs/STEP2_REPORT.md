# Step 2 – Validation design and first models

Reproduce: `python src/run_step2.py` (needs `data/assessment_train.csv`; about 2 min on one CPU). Code: `src/features.py` (quote-time features only), `src/validation.py` (dating, split, metrics), `src/run_step2.py`. Results: `outputs/step2/`.

## Validation design
- **Split by policy and time.** Train = policies starting before 2023-10-01 (17,563 policies, 195,838 rows). Validation = policies starting on/after 2023-10-01 (9,483 policies, 64,328 rows). No policy is in both (asserted in code).
- **Strict "as-of the decision date" training.** Training rows are only slices that started before the cutoff, so the model never sees experience from after the validation period begins. A relaxed variant (later slices of old policies allowed, `2r_`) is run as a sensitivity check.
- **Maturity.** Slices ending in the last 6 months before the estimated valuation date (2025-07-02) are excluded everywhere, because their claims are not yet reported (Step 1).
- **Policy-level scoring.** Row predictions (annual rate) x exposure are summed per policy, then compared with summed `ultimate_loss`. Main metric = exposure-weighted normalised Gini at policy level, plus decile lift, actual/expected (A/E) and row-level Tweedie deviance on loss amounts. Uncertainty = 300 policy bootstraps.
- **Tuning** uses 3-fold policy-grouped CV inside the training window only (3 LightGBM configs); validation was never used for selection.
- Fields: only quote-time fields; `incurred_loss`, `earned_premium` and `earned_exposure_years` are never features (exposure is the offset/weight).

## Models
0. Coverage mean loss cost (floor).  0b. Incumbent `written_premium_per_year` used as the score (benchmark).
1. Tweedie GLM (p=1.5, log link) per coverage, ridge, with licence/age transforms.
2. LightGBM Tweedie (p=1.5), exposure as log offset plus a per-coverage base rate, losses capped at the coverage's 98th claim percentile for training only, heavy regularisation, categorical smoothing, rare levels grouped.
3. Same as 2 plus `written_premium_per_year`.

## Results (validation, policy level)
| Model | Policy Gini (95% CI) | Row Gini | Row Tweedie dev | A/E |
|---|---|---|---|---|
| Coverage mean | 0.003 | 0.125 | 58.91 | 1.18 |
| Incumbent premium only | 0.165 (0.08-0.23) | 0.210 | 59.07 | 0.65 |
| GLM Tweedie | 0.138 (0.05-0.22) | 0.117 | 155.8 | 1.09 |
| LightGBM, no premium | 0.133 (0.05-0.21) | 0.164 | 58.48 | 1.11 |
| **LightGBM + premium** | **0.150 (0.07-0.23)** | 0.185 | **58.10** | 1.05 |
| LightGBM, relaxed training | 0.094 | 0.144 | 58.48 | 1.12 |

Ablations (LightGBM, no premium): without producer 0.139, without licence status 0.142, without producer + licence + vehicle_model 0.122. None is clearly better or worse once noise is considered, so I kept all three fields for now but I treat `vehicle_model` and `producer` with suspicion (they rank at the top of gain importance although they have hundreds of levels).

Decile lift (LightGBM, no premium): predicted loss cost 157 (lowest decile) -> 459 (highest); actual 256 -> 499. The top three deciles are well ordered and calibrated (A/E ~1.0-1.1); the bottom two are under-predicted (A/E 1.5-1.6), so the model is not separating the best risks well.

## Honest read
1. **Signal is weak and noisy.** Only ~1.3% of rows carry a loss; the bootstrap intervals on policy Gini (~0.15 wide) overlap across all models. I cannot claim that LightGBM beats the GLM or even the incumbent premium.
2. **The incumbent premium alone ranks as well as my best model** (0.165 vs 0.150). The model's value is mainly in complementing it: premium + model has the best deviance and calibration (A/E 1.05).
3. **COMP and COLL are not working.** Only ~500 validation policies have them; policy Gini is negative for both. BI and PD (about 0.13 and 0.17) carry the result. Coverages should be modelled separately and COMP/COLL need more regularisation or a simpler model.
4. **GLM deviance (156) is unstable**: a few rows get exploding predictions despite clipping; not production-ready.
5. Training on strict as-of data scores higher than the relaxed variant, but that gap is also inside the noise.

## Next step (3) – proposed
Per-coverage frequency x severity models (capped severity), use premium as an offset / ratio feature rather than a raw feature, drop or smooth `vehicle_model`/`producer` via out-of-fold target encoding, monotone constraints on age/licence months, paired bootstrap tests between models, then calibration and the reusable scoring script.

## AI-use log
Claude wrote the code. Issues found by checking output rather than accepting it: (a) LightGBM's init_score disables boost-from-average, which made the first model under-predict by ~60%; fixed with a per-coverage base rate; (b) the first Tweedie deviance was dominated by tiny-exposure rows, so I redefined it on loss amounts; (c) the first GLM did not converge.
