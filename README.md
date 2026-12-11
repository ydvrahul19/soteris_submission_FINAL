# Predicting policy losses: personal auto, annual expected ultimate loss cost

**Deliverables:** `notebook.ipynb` (executed) · `requirements.txt` · `score.py` (+ `models/model.pkl`) · `src/` (experiment code) · `tests/smoke_test.py` · `docs/STEP1-4_REPORT.md` (stage write-ups) · `outputs/` (tables, figures, metrics).

**Run:** `pip install -r requirements.txt`, put `assessment_train.csv` in `data/`, open `notebook.ipynb`.
**Score:** `python score.py --input new.csv --output predictions.csv` writes exactly `row_id,prediction` (finite, >= 0, same order, `row_id` kept as text, **annual** loss cost per exposure-year; `--mode expected_loss` multiplies by `earned_exposure_years` if present). Rows with a missing premium are scored by the no-premium model. For a policy-level figure, sum the row predictions (multiply by exposure first if slices differ in length).
**Retrain:** `python src/train_final.py` · **Check the contract:** `python tests/smoke_test.py data/assessment_train.csv`

## 1. What the data is
No data dictionary was supplied, so everything below is inferred. Each row is a **time slice** of a policy-vehicle-coverage: rows repeat per vehicle and coverage, and `driver_age` is stored in **days**, advancing by about the previous slice's exposure. The data has 366,536 rows, 27,046 policies, 45,397 vehicles and four coverages (BI/PD/COMP/COLL). Only 1.3% of rows have a loss and 88% of policies have none, so the problem is very noisy. `ultimate_loss` develops reported claims but has **no IBNR provision**, so the latest slices look artificially good (loss cost drops to about 94 in 2025Q2 against 250-300 earlier).

## 2. Approach
- **Target:** annual loss cost = `ultimate_loss / earned_exposure_years`. Exposure is a log offset/weight, never a feature.
- **Fields:** `incurred_loss`, `earned_premium` and `earned_exposure_years` are excluded (outcome/earning information); ids are keys only. `driver_age` is converted from days, `vehicle_risk_scores` is parsed into four numbers, and rare levels are grouped. `written_premium_per_year` is quote-time but is the incumbent rating plan's output, so it is used as an **offset**, with a no-premium backup model. Full table: `outputs/tables/field_decisions.csv`.
- **Validation:** split by policy **and** time (train on policies starting before 2023-10-01, using only slices that began before it; validate on later policies; immature slices dropped). Policy-grouped CV for tuning. Scored at **policy level** (summed predicted vs actual loss) with normalised exposure-weighted Gini, decile lift, A/E and policy bootstraps (paired when comparing models).
- **Models tried:** coverage mean, incumbent premium alone, Tweedie GLM, pooled LightGBM Tweedie, per-coverage LightGBM (premium as feature / as offset / slim + monotone), frequency x severity.
- **Chosen:**
  - **BI and PD:** per-coverage LightGBM Tweedie, heavily regularised (5-23 rounds), correcting an incumbent-premium offset (premium^0.8).
  - **COMP and COLL:** premium^alpha x scalar, no trees (alpha chosen on training deviance only: 0.4 COMP, 0.8 COLL).
  - **All coverages:** per-coverage scalar calibrated on the last 12 months of training data, tail cap at p99.5, final refit on all mature data.

## 3. Findings (validation: 9,483 unseen policies)
| | Policy Gini | Row dev | A/E |
|---|---|---|---|
| Coverage mean | 0.003 | 58.91 | 1.18 |
| Incumbent premium alone | 0.165 | 59.07 | 0.65 |
| Best no-premium model | 0.133 | 58.48 | 1.11 |
| **Chosen model** | **0.180** | **57.82** | **0.95** |

- Models that ignore the incumbent premium rank **worse** than the premium itself. Building on it gives a **modest** gain (about +0.015-0.02 Gini; paired bootstrap probability of beating the premium about 0.93-0.95; policy-Gini intervals overlap heavily, about +/-0.07).
- Strongest rating signals: driver age (young), months licensed, vISO score, vehicle age (COLL), density.
- BI and PD carry the result (Gini 0.165 and 0.246 vs 0.149 and 0.235 for the premium). Neither COLL nor COMP is reliably predictable here (about 500 validation policies each).

## 4. Limitations
1. **Weak signal, small validation sample.** I compared about 10 models on one validation set, so the best number is optimistic. The unseen later-period holdout is the real test.
2. **Top decile over-predicted** (actual/expected about 0.73): the highest-premium policies cost less than the premium relation implies. Not fixed.
3. **Calibration bets that the recent, lower loss ratio persists** (scalars 1.10 BI, 0.89 PD, 0.78 COMP, 0.82 COLL). A reversion would make the model under-predict.
4. **Heavy reliance on the incumbent premium.** If the holdout premium is on another rate level or plan, the offset and calibration are wrong. The weaker no-premium backup is used automatically if the column is absent.
5. **Reconstructed dates.** Slice dates and the valuation date (about 2025-07-02) are inferred, the 6-month maturity cut is a judgement, and there is no IBNR, trend, rate-on-level or loss-development adjustment beyond what `ultimate_loss` holds.
6. **COMP ranks worse than the premium it is built on** (validation policy Gini about 0.25 vs 0.38, noisy at about 500 policies). The cause is the low elasticity (alpha 0.4) picked on training deviance; I did not tune it on the validation set. Testing alpha = 1 for COMP/COLL is the first next step.
7. **`vehicle_model`/producer importance is high and may partly be noise.** The slim model did no better, so this is unresolved.

## 5. Next steps
Confirm the prediction unit (annual vs over exposure) and the data dictionary with Soteris. Fit loss-ratio and severity models on the premium relativity (cap or smooth high premiums). Add credibility-weighted out-of-fold encoding for model/producer, plus trend and on-level adjustments. Use rolling-origin validation across several cutoffs, and monitor policy-level calibration and drift on the holdout.

## 6. Use of AI (see also `docs/`)
I designed and implemented this work myself: the code in `src/`, the time-slice interpretation, the validation framework, the premium-offset approach, the scoring script and all write-ups. I used Claude only as a secondary tool for debugging and fixing things that broke, and I reviewed and applied every fix.

**Verification:** raw-row inspection and numeric checks (the age-gap-vs-exposure link behind the slice interpretation); an assertion of no policy overlap between train and validation; metric sanity checks (random vs perfect Gini); a smoke test of the scoring contract; and plausibility review of outputs (A/E, decile tables).

**Problems found and fixed:**
- The first assumption of 6-month terms contradicted the data and was replaced.
- LightGBM's `init_score` disabled the intercept, so the first model under-predicted by about 60%. Fixed with a base rate.
- Tweedie deviance on annualised rates was dominated by tiny-exposure rows. Redefined on loss amounts.
- The first frequency x severity model used premium in dollars as the offset and produced nonsense (deviance 581). Rebuilt from a premium relativity.
- The GLM was unstable (exploding predictions) and was dropped.
- COLL trees were rejected on validation evidence.
- Calibrating on validation data was rejected as leakage: scalars use training data only, and premium elasticity is chosen on training deviance only.

**Final audit:** I re-trained this pipeline and my earlier alternative pipeline on one common cutoff and scored both with one independent evaluator. With Claude's help in debugging, this found two scoring bugs: rows with a missing premium got a placeholder rate of about 7 instead of about 290, and numeric-looking `row_id`s lost leading zeros. Both are fixed and covered in `tests/smoke_test.py`; predictions on the full training file are unchanged.
