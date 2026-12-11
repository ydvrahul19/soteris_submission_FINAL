# Step 4 – Final model, calibration, scoring code

Reproduce: `python src/run_step4.py` (validation experiments), `python src/train_final.py` (refit on all mature data -> `models/model.pkl`), `python score.py --input X.csv --output preds.csv`, `python tests/smoke_test.py data/assessment_train.csv`.

## Final model
- **BI and PD:** per-coverage LightGBM Tweedie (p=1.5) correcting an incumbent-premium offset k x premium^alpha (alpha 0.8) x exposure. 5 and 23 boosting rounds (heavily regularised; the incumbent premium carries most of the signal).
- **COMP and COLL:** premium x scalar only (alpha 0.4 for COMP, 0.8 for COLL), no trees. On validation the trees helped COLL not at all (Gini -0.05 vs +0.02 for the fallback) and COMP only within noise (0.40 vs 0.30, ~500 policies), so I took the lower-variance choice.
- **Calibration:** per-coverage scalar so predictions match actuals over the **last 12 months of mature data**, then a tail cap at the 99.5th percentile of training predictions. In validation, scalar calibration moved A/E from 0.91 to 0.95 with no loss of ranking; the cap barely changed anything but protects against extreme premium values.
- **Backup model without premium** (BI/PD trees, COMP/COLL constants) is used automatically when `written_premium_per_year` is absent or mostly empty. It is much weaker (policy Gini 0.127 vs 0.180).
- Final refit uses all 325k mature rows (27,046 policies), not just the earlier split.

## Validation of the pipeline (fit on pre-2023-10 only; 9,483 unseen policies)
| Variant | Policy Gini | Row Gini | Row dev | A/E |
|---|---|---|---|---|
| Incumbent premium | 0.165 | 0.209 | 59.07 | 0.65 |
| Trees on all 4 coverages, raw | 0.183 | 0.243 | 57.84 | 0.91 |
| BI/PD trees + COMP/COLL fallback, raw | 0.180 | 0.242 | 57.86 | 0.91 |
| + scalar (all train) | 0.179 | 0.247 | 57.80 | 0.92 |
| **+ scalar (last 12 m), cap p99.5 (chosen)** | **0.180** | **0.247** | 57.82 | **0.95** |
| No-premium backup | 0.127 | 0.149 | 58.46 | 1.13 |

Gini by coverage for the chosen setup: BI 0.165, PD 0.246, COMP 0.25, COLL 0.016. All differences between the first five rows are within noise (Step 3: CI ~ +/-0.08); the point of the table is that calibration and the safer fallbacks cost nothing.

## Scoring contract (tested in `tests/smoke_test.py`)
- Output has exactly `row_id,prediction`, one row per input row, same order; every value finite and >= 0.
- Prediction = **annual** ultimate loss cost per exposure-year. If Soteris wants loss over the row's exposure, run with `--mode expected_loss`.
- Works on the **quote-time schema**: predictions are identical whether or not the outcome/earning columns (`earned_exposure_years`, `earned_premium`, `incurred_loss`, `ultimate_loss`) are present (asserted), tolerates unseen vehicle makes, unknown coverage names, missing values, and driver_age given in years instead of days.
- 366,536 rows score in about 4 seconds.

## Known weaknesses (to say out loud in the interview)
1. **Top decile still over-predicted** (A/E ~0.71 in validation): the highest-premium policies cost less than the premium relationship implies. Not fixed; a smarter premium transform or a cap on the premium relativity is a next step.
2. **Calibration is a bet on the recent loss ratio persisting.** Scalars are 1.10 (BI), 0.89 (PD), 0.78 (COMP), 0.82 (COLL). Over the full history the model's A/E per coverage is 0.87-1.20, so if loss ratios revert upward the model under-predicts, and if the downward drift continues it over-predicts. The later-period holdout will show which.
3. **Everything depends on the incumbent premium.** If the holdout premium is on a different rate level or from a different rating plan, the offset and calibration are wrong; the no-premium backup is weaker.
4. **Dates are reconstructed**, not given (slice start from cumulative exposure; valuation date estimated), and the 6-month maturity cut is a judgement. There is no pure-IBNR in the target, so recent periods look better than they are.
5. COMP/COLL have little data (~20-30 claims per validation sample).

## AI-use log (additions)
Claude wrote the code. I checked the scoring contract with tests rather than trusting it, and rejected two things it suggested: keeping COLL trees (negative validation Gini) and calibrating on validation data (would leak).
