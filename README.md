# Can ML Predict Stainless-Steel Pitting Potential for Unseen Studies?

MASC 520 final project (Fall 2026) · Terry Kim

**▶ [Try the interactive demo](https://terrys01.github.io/pitting-potential-prediction/)** · [Poster (PDF)](Pitting-Potential-Poster-preview.pdf) · [Project summary](report/project_summary.md)

## Key result

**No.** When whole papers are held out, no ML model beats a simple PREN line.

| Average error (MAE) | Random rows held out | Whole papers held out |
|---|---|---|
| XGBoost | 153 mV | **279 mV** (+82%) |
| PREN line (Cr + 3.3 Mo + 16 N) | 236 mV | **253 mV** |

Final test on 6 reserved papers: PREN line, **253 mV** MAE.
Random-row validation overstates how well models transfer to a new study.

## Follow-up: can a tuned XGBoost beat the PREN line?

1,475 settings were tried on the 24 development papers, scored with whole-paper cross-validation (`experiments/xgb_vs_pren.py`).

| Model (whole papers held out) | MAE |
|---|---|
| PREN line | 253 mV |
| XGBoost, original settings, all inputs | 279 mV |
| Best XGBoost, all inputs | 271 mV |
| Best XGBoost, composition + PREN | 247 mV |
| **Best XGBoost, PREN only** (stumps, monotone) | **221 mV** (4 of 5 folds better) |
| XGBoost tuned by nested CV (honest) | **225 mV** |
| Isotonic fit on PREN (no ML) | 227 mV |

- XGBoost beats the line only when **PREN is its only input**. Nested tuning picked a PREN-only model in all 5 folds. Raw composition and test conditions always made it worse.
- The gain is the **shape** of the Epit–PREN curve, not XGBoost itself. An isotonic fit does as well, and both learn a plateau near 250 mV for PREN 19–35 that rises above it (`experiments/pren_shape.py`).
- On the 6 test papers (an exploratory second check), the gain did **not** hold: XGBoost on PREN scored 262 mV and isotonic 267 mV, against 253 mV for the PREN line.
- About 75% of the PREN line's error is a constant offset per paper, which no composition model can remove.

## Data

- **Source:** [CRA database](https://doi.org/10.6084/m9.figshare.13038257) (Nyby et al., *Sci. Data* 2021), 810 Epit records in mV vs SCE
- **Cohort:** 241 rows from 30 papers: stainless steels in chloride, numeric Epit, Cr/Mo/N reported
- **No guessing:** every excluded row is logged with a reason; nothing is imputed or zero-filled

## Method

1. Hold back 6 of 30 papers as the final test set.
2. Score 8 models (mean, PREN line, Ridge, XGBoost, XGBoost + physics constraints) with 5-fold cross-validation, **twice**: random rows held out vs whole papers held out.
3. Choose the model on whole-paper folds only.
4. Add 90% conformal intervals and permutation / SHAP feature importance.

## Quick start

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS: brew install libomp (for XGBoost)

python train.py --test-sources curation/frozen_test_papers.txt --out results_1/my_run
```

Add `--evaluate-test` only once, after the cohort and models are frozen.

## Repository

| Path | What's there |
|---|---|
| `train.py` | data import, cross-validation, models, intervals, importance |
| `inspect_data.py` | data audit |
| `curation/` | missing-N checklist, frozen test papers |
| `experiments/` | follow-up: tuned XGBoost vs the PREN line |
| `results_1/` | all runs (`final` = the reported result; `xgb_experiments`, `pren_shape` = follow-up) |
| `report/` | summary and figures |
| `docs/` | the interactive demo (GitHub Pages) |

## Limitations

- Small cohort (241 rows); rows without N are dropped.
- Labs differ in solution, surface finish and method.
- The test papers were scored once before the cohort was frozen (`results_1/prior_test_2026-11-23`); the result did not change.

<details>
<summary><b>Full commands and details</b></summary>

**Reproduce every step**

```bash
python inspect_data.py --out results_1/data_audit          # exclusions, missingness, rows per paper
python curation/apply_recovered.py                        # hand-checked values -> data/raw/CRA_database_recovered.xlsx
python train.py --data data/raw/CRA_database_recovered.xlsx \
    --test-sources curation/frozen_test_papers.txt --out results_1/experiment_02
python train.py --data data/raw/CRA_database_recovered.xlsx \
    --test-sources curation/frozen_test_papers.txt --out results_1/final --evaluate-test
python report/make_figures.py results_1/final report/figures data/raw/CRA_database_recovered.xlsx
python experiments/xgb_vs_pren.py   # XGBoost sweep, ~1,475 settings
python experiments/pren_shape.py   # shape controls + exploratory test check
```

**`train.py` options:** `--data` (workbook or curated CSV), `--test-sources` (pin test papers), `--evaluate-test`.

**Outputs per run:** `cv_summary.csv`, `cv_folds.csv`, `cv_predictions.csv`, `split_leakage_comparison.csv`, `conformal_coverage*.csv`, `feature_importance*.csv`, `exclusion_log.csv`, `split_manifest.csv`, `model.joblib`, `run.json`.

**Software check on synthetic data:** `python make_demo_data.py`, then run `inspect_data.py` and `train.py` with `--data data/demo/SYNTHETIC_ONLY.xlsx`.

**Demo hosting:** GitHub Pages serves `docs/` (Settings → Pages → branch `main`, folder `/docs`).

</details>
