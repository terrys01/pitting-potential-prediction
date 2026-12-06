# Epit Prediction Project Summary

As of 2026-12-03

**Main finding:** in whole-paper cross-validation, no model beat a simple PREN line on papers it had never seen. XGBoost's error rose 82% when whole papers were held out instead of random rows. On the 6 reserved test papers, the selected PREN line scored 253 mV MAE. A follow-up sweep (Section 7) found that XGBoost beats the line in cross-validation only when PREN is its only input (225 mV with nested tuning). An isotonic fit on PREN does as well, and the gain did not hold on the test papers.

## 1. Overview

The project asks two questions. Can XGBoost predict the pitting potential (Epit) of stainless steels in chloride solutions from composition and test conditions? And does that prediction transfer to studies the model has never seen?

The data is the [CRA database](https://doi.org/10.6084/m9.figshare.13038257) from Nyby et al. (2021). It lists 810 Epit measurements, all in mV vs SCE.

![Project workflow](figures/1_workflow.png)

The key design choice is the split. Whole papers are held out, so a model is always tested on a lab, an alloy set and a method it has not seen.

## 2. Building the dataset

`train.py` reads the workbook directly. It finds columns by their header names, checks that Epit is in mV vs SCE, and attaches each row's paper DOI as its group for splitting. Every rejected row goes to `exclusion_log.csv` with a reason. No values are converted, imputed or zero-filled.

![Cohort funnel](figures/2_cohort_funnel.png)

- **Rules:** Fe alloys only, at least 10.5 wt% Cr with Fe as the main element, chloride (not bromide) solutions, a numeric average Epit, and reported Cr, Mo and N.
- **Excluded Epit values:** 8 censored values (`>800`, `Transpassive`) and 6 that were reported only as a max/min range.
- **Missing N:** this is the largest single loss: 198 of the 215 rows dropped at the last step lack N. `curation/missing_N_checklist.csv` lists the 215 rows (15 papers) to check by hand; Pessall & Nurminen (1974) alone accounts for 53 of them. `curation/apply_recovered.py` copies only measured values into `data/raw/CRA_database_recovered.xlsx`. The papers checked so far give nominal compositions or no N, so no rows were recovered and the cohort is unchanged.

`make_demo_data.py` writes a synthetic workbook in the same layout, with six rows planted to break one rule each. All six are rejected for the right reason. `inspect_data.py` prints the exclusion counts and writes per-paper and missing-value summaries.

## 3. How it was tested

Of the 30 papers, 6 are reserved as a final test set and 24 (197 rows) are used for development. Every model is scored twice on the development data with 5-fold cross-validation:

- **Random rows held out:** rows from one paper can be in both training and validation. This is the common approach.
- **Whole papers held out:** each validation fold contains only papers the model never trained on.

![Random vs paper-held-out error](figures/3_split_leakage.png)

The flexible models look best on random rows and lose that advantage on new papers. XGBoost's R² goes from 0.58 to −0.58 (averaged over folds). Model selection uses only the paper-held-out folds, and it picks the PREN line.

## 4. Physics-informed models

I added two changes based on corrosion physics:

- **log₁₀[Cl⁻] as a feature,** because Epit falls roughly linearly with log chloride. For Ridge, this cut the error on unseen papers from 294 to 268 mV.
- **Monotone constraints on XGBoost.** Epit may only rise with Cr, Mo and N, and only fall with temperature and chloride. Ni, pH and scan rate are left unconstrained.

The constraints barely changed the error on unseen papers (279 to 277 mV), well within the fold-to-fold spread. They make the model physically plausible but don't fix the cross-paper problem.

## 5. Uncertainty

Each prediction gets a 90% conformal interval: the prediction ± q, where q comes from the model's errors on held-out papers. Coverage is checked in a nested loop. Inside each training fold, q is calibrated either on whole papers or on random rows, then tested on the held-out papers.

![Conformal coverage](figures/4_conformal_coverage.png)

Intervals calibrated on random rows cover as few as 67% of new-paper measurements, against a 90% target. Calibrating on whole papers keeps coverage near 90%. The catch is width: about ±450 to ±600 mV, wider than the spread of Epit itself (standard deviation about 340 mV). For an unseen paper, these models can't yet make a useful prediction.

Coverage also varies a lot between papers. For the PREN line, one paper is covered only 37.5% of the time, which suggests a systematic offset between labs.

## 6. Feature importance

Permutation importance measures how much the error rises when one feature is shuffled. It is computed on development validation folds only, under both split types. TreeSHAP values are also recorded for the XGBoost models.

![Feature importance](figures/5_feature_importance.png)

- **Mo and N matter most** in every model. That fits PREN, where they carry the large weights.
- **Random splits inflate the environment features:** log chloride (23 vs 2 mV), pH (24 vs 5 mV) and Cr (21 vs 1 mV). A likely reason is that these values are often fixed within a paper, so they let the model recognise which paper a row came from. This hasn't been tested yet.
- **SHAP and permutation importance disagree on Cr.** TreeSHAP gives Cr about 52 mV, so the model relies on it, but shuffling Cr barely changes the error on new papers.

Most importances on unseen papers can't be distinguished from zero, given the fold-to-fold spread.

## 7. Follow-up: can a tuned XGBoost beat the PREN line?

Reviewers found it surprising that XGBoost lost to a straight line. To test this, `experiments/xgb_vs_pren.py` scored 1,475 settings on the 24 development papers using the same whole-paper folds. The test papers were not used. The settings covered:

- XGBoost on four input sets (PREN only, composition, composition + PREN, all inputs), with and without monotone constraints. The grid varied the number of trees, depth (1–3), learning rate, `min_child_weight` and `reg_lambda`.
- A linear booster (`gblinear`).
- A hybrid that starts from the PREN line and lets XGBoost fit only the residual.

| Model (whole papers held out) | MAE (mV) |
|---|---|
| PREN line | 253 ± 68 |
| XGBoost, original settings, all inputs | 279 |
| Best XGBoost, all inputs | 271 |
| Best hybrid (PREN line + XGBoost residual) | 250 |
| Best XGBoost, composition + PREN | 247 |
| Best XGBoost, PREN only (250 stumps, monotone) | 221 ± 58 |
| XGBoost tuned by nested grouped CV | 225 ± 56 |
| Isotonic regression on PREN (no ML) | 227 ± 56 |

The best value of many settings is optimistic, because it is chosen on the same folds. Nested CV avoids this by tuning on inner folds of the training papers only. Its 225 mV is the fair number, and it beats the PREN line on 4 of 5 folds.

- **XGBoost wins only with PREN as its only input.** Nested tuning chose a PREN-only model in all 5 folds, and 225 of its 270 PREN-only settings beat the line. Adding raw Cr, Ni, Mo, N or test conditions always made it worse.
- **The gain comes from the curve's shape, not from XGBoost.** An isotonic fit on PREN reaches 227 mV. XGBoost and isotonic learn nearly the same step-shaped curve: a plateau near 250 mV for PREN 19–35, then a rise to about 900 mV.

![Epit-PREN curves](figures/6_pren_curves.png)

- **It did not hold on the test papers.** `experiments/pren_shape.py` fits each model once on all development papers and scores it on the 6 frozen test papers. This is an exploratory second use of the test set, and nothing was tuned on it. The PREN line scored 253 mV, XGBoost on PREN 262 mV and isotonic 267 mV. With 6 papers and a fold spread of about 60 mV, these differences are within noise.
- **Paper offsets dominate.** About 75% of the PREN line's error is the mean offset of each paper, which no composition-based model can remove.

In short, XGBoost can match or slightly beat the PREN line in cross-validation, but only when it is reduced to a monotone curve on PREN. That gain did not hold on the test papers, so the main conclusion is unchanged.

## 8. Interactive demo

[Epit Blind Test](https://terrys01.github.io/pitting-potential-prediction/) is a two-tab page built from the development predictions. It opens on "Beat the model" and is published with GitHub Pages from `docs/index.html`.

1. **Beat the model:** a 5-round game against XGBoost and the PREN line, shown like a sports broadcast. You guess Epit for a real measurement; the closest guess wins the round. A pinned scoreboard shows rounds won, average error and a round-by-round strip, and a "full time" result ends the game.
2. **How was it tested?** Three cards compare the tests that matter: XGBoost with random rows held out (153 mV), XGBoost with whole papers held out (279 mV) and the PREN line with whole papers held out (253 mV). Picking a card shows which measurements are held out, and the points slide to the new predictions. One line below the cards gives the same gap for Ridge and XGBoost + physics.

## 9. Limitations and next steps

- **Small cohort:** 241 rows from 30 papers. Checking the remaining papers in the missing-N checklist is the cheapest way to grow it.
- **Mixed test methods:** solutions, surface preparation and scan rates differ between labs, and none of these are fully captured as features.
- **Associations, not causes:** importance shows what a model relies on, not what causes pitting.
- **Test-set status:** the final test (`results_1/final`, pinned test papers, frozen cohort) gives PREN line MAE 253 mV, R² −0.56, 90% interval coverage 86% on 6 papers (44 rows). The same papers had already been scored on 2026-11-23, before the cohort was frozen: once during a code check in a scratch folder (output deleted unread) and once in `results_1/prior_test_2026-11-23` (PREN line, MAE 253 mV). The selected model and the score did not change.
- **Next:** check how much each environment variable varies within papers, check the remaining missing-N papers, and add a residual analysis per paper.

## Files

| What | Where |
|---|---|
| Training, workbook import, all evaluations | `train.py` |
| Data audit | `inspect_data.py` |
| Synthetic test workbook | `make_demo_data.py` |
| Missing-N checklist, recovery script, frozen test papers | `curation/` |
| Current runs (development and final test) | `results_1/experiment_01`, `results_1/experiment_02`, `results_1/final` |
| Follow-up: tuned XGBoost vs PREN line | `experiments/`, `results_1/xgb_experiments`, `results_1/pren_shape` |
| Earlier test evaluation (disclosed) | `results_1/prior_test_2026-11-23` |
| This summary and its figures | `report/project_summary.md`, `report/figures/` |
| Figure script | `report/make_figures.py` |
| Interactive demo (GitHub Pages) | `docs/index.html` |
| Poster | `Pitting-Potential-Poster.pptx` |
