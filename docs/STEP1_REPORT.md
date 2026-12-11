# Step 1 – Data audit and understanding (Soteris take-home)

Reproduce: `python src/step1_eda.py data/assessment_train.csv` (writes `outputs/tables`, `outputs/figures`, `outputs/step1_log.txt`).

## 1. What the data actually is
- 366,536 rows, 27,046 policies, 45,397 vehicles. `row_id` unique; every vehicle belongs to one policy.
- A row is **not** a policy-vehicle-coverage. It is a **time slice** of one: rows for the same vehicle and coverage repeat (up to ~31x) and `driver_age` (in **days**, not years) advances by about the prior slice's exposure (62% of consecutive slices within 3 days; the rest are gaps or driver changes on a re-used vehicle_id).
- Coverages: BI 147.5k rows, PD 147.5k, COMP 35.7k, COLL 35.7k (COMP/COLL exist only on ~24% of vehicles).
- `earned_exposure_years` spans 0.003-0.504; median 0.18. `earned_premium` = `written_premium_per_year` x exposure (max relative error 1e-4), so it adds no information beyond exposure.
- No data dictionary was in the upload (only the CSV). Field meanings below are inferred; worth asking Soteris to confirm.

## 2. Target
- `ultimate_loss` is 0 for 98.7% of rows (4,769 claim rows). Heavy tail: BI claim mean ~17.5k (max 45.3k), PD ~2.9k, COLL ~4.6k, COMP ~4.1k.
- Proposed target: **annual loss cost = ultimate_loss / earned_exposure_years**, fitted with exposure as weight (equivalent to modelling the pure premium). Rolled up to policy level by summing exposure-weighted predictions.
- Observed loss cost per exposure-year: BI 282, PD 231, COMP 149, COLL 690. Loss ratios (ultimate / earned premium): BI 0.78, PD 0.56, COMP 0.59, COLL 0.86.
- 88% of policies have zero ultimate loss over their life; the median policy loss cost is 0 and the 99th percentile is ~10.4k/yr. Policy-level ranking will be noisy, so use lift/Gini on aggregated data and not R^2.

## 3. Ultimate vs incurred (development)
- Ultimate > 0 only where incurred > 0 (zero rows break this), so ultimate only **develops known claims**. It contains **no pure IBNR (unreported claims)**.
- Median development factor by months since the slice earned: BI 1.31 (<90 days) -> 1.12 (181-365) -> 1.00 (>3 yrs); PD 1.10 -> 1.06 -> 1.00; COMP/COLL ~1.00.
- Consequence: the most recent exposure is under-stated. Loss cost by slice-start quarter is stable around 235-350 until 2024Q4 but drops to 233 (2025Q1) and 94 (2025Q2). These slices have not yet reported their claims. **Treat the last ~2 quarters as immature**: exclude them from training or down-weight them, and don't read them as improvement.

## 4. Time axis
- No term date exists, so I rebuilt it: slice start = `policy_start_date` + cumulative prior exposure of that vehicle-coverage. Estimated valuation date ~**2025-07-02** (approximate; 84 vehicle chains have a driver change that makes dating less reliable).
- Policy start dates run 2021-01-01 -> 2024-05-25; volume is thin in 2021 (~10k rows/quarter) and peaks in 2023 (up to ~59k). 2023Q2 has an oddly low count (11k): possible gap or a book change; worth asking.
- Loss cost by period is noisy in 2021 (a 1.64 loss ratio in 2021Q2 from few policies), steadier from 2022.

## 5. Signal seen in one-way tables (exposure-weighted loss cost)
- Driver age: strongest effect. COLL falls from ~978 (18-26) to ~520 (58+); PD 381 -> ~190.
- Months licensed: BI 369 (0-9 months) -> ~215 (24-31 months).
- Vehicle age: COLL falls with age (870 -> 217); BI/PD more mixed.
- vISO score s1: BI 212 -> 335 and COLL 389 -> 982 across bins. Monotone.
- Written premium: loss cost rises ~7x from the lowest to the highest decile (90 -> 674), but the loss ratio falls 0.73 -> 0.59: the incumbent plan is directionally right but too flat.
- Population density: weaker; low density (<1000) is cheaper for BI/PD.
- License status: `invalid`/`suspended` ~ valid for BI, higher for COLL; **missing** is extreme (BI 888 vs 279). Possibly entered after loss; ablate.

## 6. Data quality
- Missing: vehicle_cost_new 89.5%, deductible 80.5% (structural, BI/PD), limit_2 59.8% (structural), zipcode density 18.4%, limit_1 19.5% (structural), make 9.1%, marital 1.8%, vehicle_count 1.8%.
- vehicle_risk_scores parse cleanly (0 failures); s3/s4 missing in 26% of rows.
- 4 negative incurred rows (to be floored at 0); `vehicle_count` disagrees with the real number of vehicles on some policies.
- COMP/COLL ultimate occasionally < incurred (down to 0.52x): salvage/subrogation style. Not a concern for modelling.
- Outliers: vehicle_cost_new from 13.9 to 243,000; `driver_age` 18-97 years; `written_premium_per_year` up to 10,772.

## 7. Which fields to use
See `outputs/tables/field_decisions.csv`. Summary: **target** `ultimate_loss/exposure`; **weight** `earned_exposure_years`; **exclude** `incurred_loss`, `earned_premium`, `earned_exposure_years` as features; **keys only** `row_id/policy_id/vehicle_id`; all other quote-time fields are candidates, with `written_premium_per_year`, `driver_license_status` and `producer_code` flagged for ablation.

## 8. Decisions for Step 2 (validation design)
1. Split by **policy** and **time**: train on earlier slice-start dates, validate on later, and keep an untouched later-period block. Policy-grouped CV inside the training window (a policy appears in many rows).
2. Drop or down-weight slices in the final ~2 quarters before the valuation date.
3. Evaluate on policy-level aggregates: Gini / lift by decile, calibration (A/E), plus row-level Tweedie deviance.
4. Candidate models: GLM Tweedie baseline, then LightGBM Tweedie per coverage vs pooled; compare with and without premium.

## 9. Questions worth emailing Soteris
- Should predictions be the annualised loss cost per row or the expected loss over the row's exposure? (I assume annual, as the brief says.)
- Will the holdout include `written_premium_per_year`?
- A data dictionary for `vehicle_risk_scores`, `excess_driver_count`, and the meaning of the slices.

## 10. AI-use log (for the final README)
Claude drafted the exploration code; I verified the slice interpretation by inspecting raw rows and checking the age-gap/exposure link numerically, and corrected an early assumption (6-month terms) that the data contradicted.
