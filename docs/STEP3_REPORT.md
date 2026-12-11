# Step 3 – Better models: per-coverage, premium as offset, frequency x severity

Reproduce: `python src/run_step3.py` (about 2 min, one CPU). Code: `src/modeling.py`, `src/run_step3.py`. Results in `outputs/step3/` (metrics, per-coverage Gini, decile table, lift plot, CV info). Same split, maturity filter and policy-level scoring as Step 2.

## What changed
1. **One model per coverage** (BI, PD, COMP, COLL), each with its own CV-tuned rounds and a small, heavily regularised tree.
2. **Incumbent premium as a rating offset** instead of a raw feature: expected loss = k x premium^alpha x exposure x exp(tree). The model learns only the correction to the existing plan. alpha (premium elasticity) is chosen per coverage on training data only (0.8 for BI/PD/COLL, 0.4 for COMP), because loss cost rises less than proportionally with premium (Step 1: loss ratio falls with premium).
3. **Frequency x severity** variant: Poisson frequency (premium offset) times a heavily regularised gamma severity (capped at the 98th claim percentile).
4. **Slim + monotone** variant: drops `vehicle_model` and `producer_agency`, forces loss to fall with months licensed and rise with risk score s1.
5. **Paired bootstrap** (300 policy resamples, same draw for every model) gives P(model better than the incumbent) and P(better than the no-premium baseline).

## Results (validation, policy level, 9,483 policies)
| Model | Policy Gini (95% CI) | Row Gini | Row Tweedie dev | A/E | P(beats incumbent) |
|---|---|---|---|---|---|
| Incumbent premium only | 0.165 (0.08-0.26) | 0.209 | 59.07 | 0.65 | - |
| A  per-coverage Tweedie, no premium | 0.121 (0.05-0.20) | 0.115 | 58.89 | 1.15 | 0.18 |
| B  premium as feature | 0.160 (0.08-0.24) | 0.173 | 58.11 | 1.04 | 0.44 |
| **C  premium offset (selected)** | **0.186 (0.11-0.27)** | **0.242** | 57.85 | 0.91 | **0.95** |
| H  offset + premium feature | 0.180 (0.10-0.27) | 0.243 | 57.86 | 0.91 | 0.92 |
| D  offset, slim + monotone | 0.173 (0.10-0.27) | 0.238 | 57.83 | 0.89 | 0.78 |
| F  freq x severity, offset | 0.183 (0.11-0.27) | 0.244 | **57.79** | 0.94 | 0.93 |
| E/G  slim / freq-sev without premium | 0.116 / 0.111 | 0.142 / 0.150 | 58.60 / 58.71 | 1.10 / 1.17 | 0.14 / 0.11 |

By coverage (policy Gini): C = BI 0.165, PD 0.246, COMP 0.393, COLL -0.050; incumbent = 0.149, 0.235, 0.383, 0.021.

## What I take from it
- **The premium offset is the real gain.** Models that ignore the incumbent plan (A, E, G) rank worse than the plan alone; models that build on it (C, F, H) beat it by about 0.02 Gini, with ~93-95% bootstrap probability. This is a modest, but consistent, improvement, not a large one.
- **C, F, H, D are statistically indistinguishable** from each other. I selected **C** because it is the simplest and has the best Gini; F is a good second and a useful sanity check. I did not pick on one decimal place of deviance.
- **Dropping `vehicle_model`/`producer` did not help** (D vs C) and lowers Gini slightly, so the suspicion about them is unresolved. Not proven overfit. They stay in, flagged.
- **Calibration: the model over-predicts by ~9% (A/E 0.91).** The validation loss ratio is lower than in training, which is a level shift that no feature can fix. The top decile is over-predicted (662 predicted vs 472 actual loss cost), so the high-premium tail is too expensive. Step 4 adds calibration.
- **COLL is still not working** (Gini <= 0 in every model) and COMP is unstable (about 500 policies, ~20 claims). For these two coverages the safest answer is probably the incumbent premium itself with a simple scalar.
- **Selection caveat.** I compared ~8 models on one validation set, so the 0.186 is optimistic. The final holdout in the interview will be the true test; Step 4 retrains on all mature data.

## Next (Step 4)
Calibrate level by coverage and cap the high-premium tail; fall back to premium x scalar for COLL/COMP; refit the chosen model on train + validation; write `score.py` (reads the CSV, writes `row_id,prediction`, finite and non-negative, annual loss cost), a smoke test, and a score file for the training data.

## AI-use log (additions)
Claude wrote the code. Caught by reading the numbers: the first frequency x severity model had a deviance of 581 and A/E of 0.002 because its offset used premium in dollars instead of a relative rating factor, so I rebuilt it from a normalised premium relativity. I also stopped myself from picking alpha on validation: it is chosen by training deviance only.
