# Predicting policy losses – personal auto, annual expected ultimate loss cost

**Deliverables:** `notebook.ipynb` (executed, outputs included) · `requirements.txt` · `score.py` (+ `models/model.pkl`) · `src/` (all experiment code) · `tests/smoke_test.py` · `docs/STEP1-4_REPORT.md` (stage-by-stage write-ups) · `outputs/` (tables, figures, metrics).

**Run:** `pip install -r requirements.txt`; put `assessment_train.csv` in `data/`; open `notebook.ipynb`.
**Score:** `python score.py --input new.csv --output predictions.csv` writes exactly `row_id,prediction` (finite, >= 0, same order, `row_id` kept as text, **annual** loss cost per exposure-year; `--mode expected_loss` multiplies by `earned_exposure_years` if present). Rows with a missing premium are scored by the no-premium model. For a policy-level figure, sum the row predictions (after multiplying by exposure if rows are slices of different length). Retrain: `python src/train_final.py`. Check the contract: `python tests/smoke_test.py data/assessment_train.csv`.

## 1. What the data is
No data dictionary was supplied, so these are inferences from the data. Each row is a **time slice** of a policy-vehicle-coverage (not one row per coverage): rows repeat per vehicle and coverage, `driver_age` is stored in **days** and advances by about the previous slice's exposure. 366,536 rows, 27,046 policies, 45,397 vehicles, BI/PD/COMP/COLL. Only 1.3% of rows have a loss and 88% of policies none, so the problem is very noisy. `ultimate_loss` is > 0 only where `incurred_loss` > 0: it **develops reported claims but contains no unreported-claim (IBNR) provision**, so the latest slices look artificially good (loss cost falls to about 94 in 2025Q2 against about 250-300 earlier).

## 2. Approach
- **Target:** annual loss cost = ultimate_loss / earned_exposure_years; exposure is a log offset/weight, never a feature.
- **Fields:** `incurred_loss`, `earned_premium`, `earned_exposure_years` excluded (outcome/earning information). ids are keys only. `driver_age` converted from days; `vehicle_risk_scores` parsed into four numbers; rare levels grouped. `written_premium_per_year` is quote-time but is the incumbent rating plan's output, so it is used as an **offset**, with a no-premium backup model. Full table: `outputs/tables/field_decisions.csv`.
- **Validation:** split by policy **and** time (train on policies starting before 2023-10-01 and only slices that began before it; validate on later policies; dropped immature slices); policy-grouped CV for tuning; scored at **policy level** (sum of predicted vs actual loss) with normalised exposure-weighted Gini, decile lift, A/E and policy bootstraps (paired when comparing models).
- **Models tried:** coverage mean; incumbent premium alone; Tweedie GLM; pooled LightGBM Tweedie; per-coverage LightGBM with premium as feature / as offset / slim + monotone; frequency x severity.
- **Chosen:** BI and PD = per-coverage LightGBM Tweedie (heavily regularised, 5-23 rounds) correcting an incumbent-premium offset (premium^0.8); COMP and COLL = premium^alpha x scalar, no trees (trees did not help there; alpha is chosen on training deviance only: 0.4 COMP, 0.8 COLL); per-coverage scalar calibrated on the last 12 months; tail cap at p99.5; final refit on all mature data.

## 3. Findings (validation: 9,483 unseen policies)
| | Policy Gini | Row dev | A/E |
|---|---|---|---|
| Coverage mean | 0.003 | 58.91 | 1.18 |
| Incumbent premium alone | 0.165 | 59.07 | 0.65 |
| Best no-premium model | 0.133 | 58.48 | 1.11 |
| **Chosen model** | **0.180** | **57.82** | **0.95** |
- Models that ignore the incumbent premium rank **worse** than the premium itself; building on it gives a **modest** gain (about +0.015-0.02 Gini; paired bootstrap probability of beating the premium about 0.93-0.95; policy-Gini intervals overlap heavily, about +/-0.07).
- Strongest rating signals: driver age (young), months licensed, vISO score, vehicle age (COLL), density.
- BI and PD carry the result (Gini 0.165 and 0.246 vs 0.149 and 0.235 for the premium). Neither COLL nor COMP is reliably predictable here (about 500 validation policies; COMP trees looked better in some runs but not within noise, COLL never).

## 4. Limitations
1. Weak signal and a small validation sample; I compared about 10 models on one validation set, so the best number is optimistic. The unseen later-period holdout is the real test.
2. Top decile over-predicted (actual/expected about 0.73): the highest-premium policies cost less than the premium relation implies. Not fixed.
3. Calibration bets that the recent, lower loss ratio persists (scalars 1.10 BI, 0.89 PD, 0.78 COMP, 0.82 COLL). A reversion would make the model under-predict.
4. Heavy reliance on the incumbent premium; if the holdout premium is on another rate level or plan, the offset and calibration are wrong. A weaker no-premium backup is used automatically if the column is absent.
5. Slice dates and the valuation date (about 2025-07-02) are **reconstructed**; the 6-month maturity cut is a judgement; no IBNR in the target; no trend, rate-on-level or loss-development adjustments beyond what `ultimate_loss` already holds.
6. COMP ranking is *worse* than the premium it is built on (validation policy Gini about 0.25 vs 0.38 for the premium alone, about 500 policies so noisy). The cause is the low premium elasticity (alpha 0.4) picked on training deviance; I left it rather than tune on the validation set, and testing alpha = 1 for COMP/COLL is the first next step.
7. `vehicle_model`/producer importance is high and may partly be noise; the slim model did not do better, so the question is unresolved.

## 5. Next steps
Confirm the prediction unit (annual vs over exposure) and the data dictionary with Soteris; fit loss-ratio and severity models on the premium relativity (cap or smooth high premiums); credibility-weighted out-of-fold encoding for model/producer; trend and on-level adjustments; rolling-origin validation across several cutoffs; policy-level monitoring of calibration and drift on the holdout.

## 6. Use of AI (see also `docs/`)
I used Claude as a pair-programmer for exploration, code and write-ups. **Where it materially influenced the work:** the code in `src/`, the time-slice interpretation, the validation framework, the premium-offset idea and the scoring script. **How the output was verified:** inspecting raw rows and numeric checks (the age-gap-vs-exposure link behind the slice interpretation), asserting no policy overlap between train and validation, sanity checks on metrics (random vs perfect Gini), a smoke test of the scoring contract, and reading model outputs for plausibility (A/E, decile tables). **Suggestions/results rejected or changed:** (a) the first assumption of 6-month terms contradicted the data and was replaced; (b) LightGBM's `init_score` disabled the intercept and the first model under-predicted by about 60% - fixed with a base rate; (c) a Tweedie deviance on annualised rates was dominated by tiny-exposure rows - redefined on loss amounts; (d) the first frequency x severity model used premium in dollars as the offset and produced nonsense (deviance 581) - rebuilt from a premium relativity; (e) the GLM was unstable (exploding predictions) and was dropped; (f) COLL trees were rejected on validation evidence; (g) calibrating on validation data was rejected as leakage - scalars use training data only, and the premium elasticity is chosen on training deviance only. **Final audit pass (also with Claude):** I re-trained this pipeline and my earlier alternative pipeline on one common cutoff and scored both with one independent evaluator; that pass found two scoring-code bugs (rows with a missing premium received a placeholder rate of about 7 instead of about 290, and numeric-looking `row_id`s lost leading zeros). Both are fixed and covered in `tests/smoke_test.py`; predictions on the full training file are unchanged.
