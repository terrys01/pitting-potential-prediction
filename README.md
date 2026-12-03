# pitting-potential-prediction

MASC 520 final project (Fall 2026). Can composition and test conditions predict the
pitting potential (Epit) of stainless steels in chloride for a study the model has never
seen, and does machine learning beat the simple PREN index there?

**Answer so far:** no. With whole papers held out, no model beat a PREN line
(Cr + 3.3 Mo + 16 N fitted to Epit). XGBoost's error rose from 153 to 279 mV MAE when
validation switched from random rows to whole papers. On the 6 reserved test papers the
selected PREN line scored 253 mV MAE (R² −0.56, 90% interval coverage 86%).

## Data

The [CRA database](https://doi.org/10.6084/m9.figshare.13038257) from Nyby et al. (2021),
*Sci. Data* 8, 58, has 810 Epit records, all in mV vs SCE. It is the
`CRA_database_Scientific_Data_Publication_12102020.xlsx` file in this folder, unchanged.

`train.py` reads the workbook directly and keeps rows that are:

- Fe alloys with Cr ≥ 10.5 wt% and Fe as the balance element
- tested in chloride (not bromide) solutions
- given a numeric average Epit (censored `>800` and `Transpassive` values are excluded)
- reported with Cr, Mo and N

**Logging and conversions:** every other row goes to `exclusion_log.csv` with a reason.
Nothing is converted, imputed or zero-filled (see `data_dictionary.md`).

**The cohort:** 241 rows from 30 papers. Of the 215 rows lost at the last step, 198 lack
N. `curation/missing_N_checklist.csv` lists them for a check against the source papers.
The papers checked so far report no measured N, so the cohort is unchanged.

## Setup

Python 3.14:

```bash
python3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS, XGBoost needs OpenMP: `brew install libomp`.

## Reproduce the results

```bash
# 1. Data audit: exclusion counts, missingness, rows per paper
python inspect_data.py --out results_1/data_audit

# 2. Apply hand-checked values from the checklist to a copy of the workbook
#    (only value_type == "measured"; writes data/raw/CRA_database_recovered.xlsx
#    and curation/recovery_log.csv; the original workbook is never modified)
python curation/apply_recovered.py

# 3. Development run (cross-validation only)
python train.py --data data/raw/CRA_database_recovered.xlsx \
    --test-sources curation/frozen_test_papers.txt --out results_1/experiment_02

# 4. Final test, once, after the cohort, features and models are frozen
python train.py --data data/raw/CRA_database_recovered.xlsx \
    --test-sources curation/frozen_test_papers.txt --out results_1/final --evaluate-test
```

**How the test papers are chosen:** `--test-sources` pins the 6 test papers listed in
`curation/frozen_test_papers.txt`. Without it, `train.py` holds out 20% of papers with a
seeded `GroupShuffleSplit`, which can change when rows are added. Other options:
`--alpha` (interval miscoverage, default 0.1 for 90%), `--skip-xgboost`.

**Test-set disclosure:** `results_1/prior_test_2026-11-23` (originally `results/final`) scored the same 6 papers once, before
the cohort was frozen. The selected model and the score did not change afterwards. Keep
that folder: the poster cites it.

## What `train.py` does

1. **Split:** 6 of 30 papers are held back as the test set. The other 24 papers (197 rows)
   are used for development.
2. **Two cross-validations:** 5-fold cross-validation on the development rows, run twice
   with the same models:
   - **whole papers held out** (`GroupKFold` by paper DOI), used for model selection
   - **random rows held out** (`KFold`), to measure how much a split that shares papers
     overstates accuracy

   The results go to `split_leakage_comparison.csv`.
3. **Models:**

   | Model | Inputs |
   |---|---|
   | Mean baseline | none |
   | PREN line | PREN = Cr + 3.3 Mo + 16 N, linear fit |
   | Ridge, composition / all inputs / log chloride | Cr, Ni, Mo, N (+ pH, temperature, chloride or log10 chloride, scan rate) |
   | XGBoost, composition / all inputs | same inputs |
   | XGBoost + physics | log10 chloride; Epit non-decreasing in Cr, Mo, N and non-increasing in temperature and chloride (monotone constraints) |

   For Ridge, imputation and scaling are fit inside each training fold. Paper and alloy
   IDs are never used as features.
4. **Uncertainty:** 90% conformal intervals, prediction ± q.
   - q is calibrated inside each outer training fold with inner whole-paper cross-validation
     (random-row calibration is run for comparison).
   - Coverage is scored on the held-out papers (`conformal_coverage*.csv`).
5. **Feature importance:** permutation importance on held-out folds under both splits, plus
   TreeSHAP for XGBoost (`feature_importance*.csv`, `feature_importance.png`).
6. **Selection and the final test:** the model with the lowest whole-paper MAE is refit on
   all development data (`model.joblib`, `run.json`). `--evaluate-test` scores it on the
   test papers (`test_predictions.csv`).

Each output folder also holds `cv_folds.csv`, `cv_predictions.csv`, `cv_summary.csv`,
`curated_input.csv`, `split_manifest.csv`, and package versions plus a data hash in
`run.json`.

## Figures and Q&A

```bash
python report/make_figures.py results_1/final report/figures data/raw/CRA_database_recovered.xlsx
python report/qa/qa_analysis.py results_1/final . report/qa       # per-fold metrics, no-N sensitivity
python report/qa/qa_controlled.py results_1/final report/qa       # with vs without N, same rows and folds
```

## Interactive demo (GitHub Pages)

The interactive demo, *Epit Blind Test*, is at https://terrys01.github.io/pitting-potential-prediction/. Its source is
`docs/index.html`, one self-contained page with its data inlined; it loads nothing except
Google Fonts. It opens on the first of its two tabs:

1. **Beat the model:** guess Epit for 10 real measurements against XGBoost and the PREN line; the closest guess wins each round.
2. **How was it tested?** Pick one of three tests (XGBoost on random rows, XGBoost on whole papers, the PREN line on whole papers) and see which measurements are held out and how the predictions change.

GitHub Pages publishes the `docs/` folder (**Settings → Pages → Deploy from a branch**,
branch `main`, folder `/docs`), so `docs/` holds only the demo and `.nojekyll`. Everything
else is in `report/`, which Pages does not publish. The poster's QR code points to the
GitHub Pages address.

## Software check on synthetic data

```bash
python make_demo_data.py            # data/demo/SYNTHETIC_ONLY.xlsx, with 6 planted bad rows
python inspect_data.py --data data/demo/SYNTHETIC_ONLY.xlsx --out results_1/demo_audit
python train.py --data data/demo/SYNTHETIC_ONLY.xlsx --out results_1/demo
```

Synthetic data only checks that the code runs. Its metrics say nothing about corrosion.

## Layout

| Path | Contents |
|---|---|
| `train.py`, `inspect_data.py`, `make_demo_data.py` | workbook import, training and evaluation; data audit; synthetic workbook |
| `data_dictionary.md`, `data/processed/template.csv` | input contract for a curated CSV |
| `curation/` | missing-N checklist, `apply_recovered.py`, recovery log, frozen test papers |
| `data/raw/` | the recovered workbook copy (generated) |
| `results_1/` | all runs: `experiment_01` (original workbook), `experiment_02` (recovered copy), `final` (with test), `prior_test_2026-11-23` (earlier test evaluation, kept for disclosure), `data_audit` |
| `docs/` | interactive demo only (`index.html`, `.nojekyll`), published by GitHub Pages |
| `report/project_summary.md`, `report/figures/` | written summary and its figures |
| `report/qa/` | Q&A notes and backing CSVs |
| `Pitting-Potential-Poster.pptx`, `Pitting-Potential-Poster-preview.pdf` | poster and its PDF preview |

## Limitations

- **Small cohort:** 241 rows from 30 papers. Rows without N are dropped, so
  dilute-chloride and high-temperature tests are under-covered.
- **Lab differences:** labs differ in solution, surface finish and method, and none of
  these are features.
- **Approximate intervals:** conformal coverage assumes papers are exchangeable.
- **Only one test evaluation:** the test papers were scored before the cohort was frozen
  (see above).
- **Unseen studies, not unseen alloys:** holding out papers tests transfer to new
  studies, not necessarily to new alloys.
