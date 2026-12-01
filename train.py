"""Compare fixed baselines with XGBoost using study-grouped validation.

Input is either the CRA workbook (Nyby et al. 2021, .xlsx) or a curated CSV
following data_dictionary.md. The workbook is filtered to a stainless-steel,
aqueous-chloride cohort; every excluded row is logged with a reason.
"""
import argparse
import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COMPOSITION = ['Cr_wt', 'Ni_wt', 'Mo_wt', 'N_wt']
ENVIRONMENT = ['pH', 'temperature_C', 'chloride_M', 'scan_rate_mV_s']
# Epit falls roughly linearly with log[Cl-]; derived in validate().
ENVIRONMENT_LOG = ['pH', 'temperature_C', 'log10_chloride_M', 'scan_rate_mV_s']
# Physics-informed direction of each feature's effect on Epit for constrained
# XGBoost: +1 = non-decreasing, -1 = non-increasing, 0 = unconstrained.
# Cr, Mo, N raise pitting resistance (the PREN elements); higher temperature and
# chloride lower Epit. Ni, pH and scan rate are left free (effects are weaker or
# depend on alloy family / test regime).
MONOTONE = {'Cr_wt': 1, 'Ni_wt': 0, 'Mo_wt': 1, 'N_wt': 1, 'pH': 0,
            'temperature_C': -1, 'log10_chloride_M': -1, 'scan_rate_mV_s': 0}
TARGET = 'Epit_mV'
ID_COLUMNS = ['record_id', 'source_id', 'alloy_id', 'target_reference', 'target_kind']

DEFAULT_DATA = 'CRA_database_Scientific_Data_Publication_12102020.xlsx'
EPIT_SHEET = 'Pitting Potential'
REF_SHEET = 'References'
COMPOSITION_HEADER = 'Composition, wt.%'
# Cohort definition for the workbook importer.
MATERIAL_CLASS = 'Fe Alloy'
MIN_CR_STAINLESS = 10.5  # wt%; Fe must also be the largest element.
REQUIRED_ELEMENTS = ['Cr', 'Mo', 'N']  # needed for PREN; never zero-filled.


# --------------------------------------------------------------------------
# Workbook import
# --------------------------------------------------------------------------
def _clean(value):
    return '' if pd.isna(value) else str(value).replace('﻿', '').strip()


def read_epit_sheet(path):
    """Return the Pitting Potential sheet with columns located by header label."""
    raw = pd.read_excel(path, sheet_name=EPIT_SHEET, header=None)
    top = raw.iloc[0].ffill().map(_clean)
    sub = raw.iloc[1].map(_clean)
    body = raw.iloc[2:].reset_index(drop=True)
    body = body[body.notna().sum(axis=1) > 1].reset_index(drop=True)

    def col(top_label, sub_label=''):
        hits = [i for i in range(raw.shape[1])
                if top[i].startswith(top_label) and sub[i] == sub_label]
        if len(hits) != 1:
            raise ValueError(f'Expected one column "{top_label}/{sub_label}", found {len(hits)}.')
        return body.iloc[:, hits[0]]

    epit_header = next(t for t in top if t.startswith('Epit'))
    unit = re.match(r'Epit,\s*(\w+)\s*\((\w+)\)', epit_header)
    if unit is None or unit.group(1) != 'mV':
        raise ValueError(f'Unexpected Epit header "{epit_header}"; verify units.')
    elements = {sub[i]: body.iloc[:, i] for i in range(raw.shape[1])
                if top[i] == COMPOSITION_HEADER}
    sheet = pd.DataFrame({
        'workbook_no': col('', 'No.'),
        **{f'{el}_wt': pd.to_numeric(v, errors='coerce') for el, v in elements.items()},
        'Epit_avg_raw': col('Epit', 'Avg.'),
        'Epit_max_mV': pd.to_numeric(col('Epit', 'Max'), errors='coerce'),
        'Epit_min_mV': pd.to_numeric(col('Epit', 'Min'), errors='coerce'),
        'temperature_C': pd.to_numeric(col('Test Temp.', 'oC'), errors='coerce'),
        'solution': col('Test Solution').map(_clean),
        'chloride_M': pd.to_numeric(col('[Cl-]', 'M'), errors='coerce'),
        'pH': pd.to_numeric(col('[Cl-]', 'pH'), errors='coerce'),
        'test_method': col('[Cl-]', 'Test Method').map(_clean),
        'scan_rate_raw': col('Scan Rate', 'mV/s'),
        'heat_treatment': col('Heat treatment').map(_clean),
        'microstructure': col('Microstructures').map(_clean),
        'comments': col('Comments').map(_clean),
        'reference_no': pd.to_numeric(col('Reference'), errors='coerce'),
        'material_class': col('Material class').map(_clean),
    })
    sheet['scan_rate_mV_s'] = pd.to_numeric(sheet.scan_rate_raw, errors='coerce')
    sheet['target_reference'] = unit.group(2)
    return sheet, list(elements)


def read_references(path):
    refs = pd.read_excel(path, sheet_name=REF_SHEET)
    refs.columns = [_clean(c) for c in refs.columns]
    refs = refs.rename(columns={'No': 'reference_no', 'References': 'reference', 'DOI': 'doi'})
    refs['reference_no'] = pd.to_numeric(refs.reference_no, errors='coerce')
    refs['doi'] = refs.doi.map(_clean)
    refs['reference'] = refs.reference.map(_clean)
    return refs[['reference_no', 'reference', 'doi']].dropna(subset=['reference_no'])


def exclusion_reason(row, elements):
    """First failing cohort criterion, or '' if the row is kept."""
    if row.material_class != MATERIAL_CLASS:
        return f'material class is {row.material_class or "blank"}'
    comp = row[[f'{el}_wt' for el in elements]].astype(float)
    if not (row.Cr_wt >= MIN_CR_STAINLESS):
        return f'Cr below {MIN_CR_STAINLESS} wt% or unreported (not stainless)'
    if not (row.Fe_wt >= comp.drop('Fe_wt').max()):
        return 'Fe is not the balance element (not stainless steel)'
    if not (row.chloride_M > 0) or re.search(r'br\b|bromide', row.solution, re.I):
        return 'not a chloride solution (no Cl- or bromide electrolyte)'
    raw = _clean(row.Epit_avg_raw)
    if raw.startswith(('>', '<')) or 'transpass' in raw.lower():
        return f'censored Epit ("{raw}")'
    if pd.isna(pd.to_numeric(raw, errors='coerce')):
        return 'Epit average missing (only max/min range reported)' if pd.notna(
            row.Epit_max_mV) else 'Epit missing'
    missing = [el for el in REQUIRED_ELEMENTS if pd.isna(row[f'{el}_wt'])]
    if missing:
        return f'unreported {"/".join(missing)} (not zero-filled)'
    return ''


def load_workbook(path):
    """Curate the workbook into the data_dictionary.md schema.

    Returns (curated, exclusions). No electrode, unit, or composition values
    are converted or imputed; only rows meeting the cohort definition are kept.
    """
    sheet, elements = read_epit_sheet(path)
    refs = read_references(path)
    sheet = sheet.merge(refs, on='reference_no', how='left', validate='many_to_one')
    if sheet.reference_no.isna().any():
        raise ValueError('Rows without a reference number; cannot group by source.')
    sheet['reason'] = sheet.apply(exclusion_reason, axis=1, elements=elements)
    sheet['record_id'] = 'CRA_Epit_' + sheet.workbook_no.astype(str)
    sheet['source_id'] = np.where(sheet.doi != '', 'doi:' + sheet.doi,
                                  'CRA_ref_' + sheet.reference_no.astype(int).astype(str))
    comp_cols = [f'{el}_wt' for el in elements]
    signature = sheet[comp_cols].round(4).astype(str).agg('|'.join, axis=1)
    sheet['alloy_id'] = 'comp_' + signature.map(
        lambda s: hashlib.sha1(s.encode()).hexdigest()[:10])
    sheet['target_kind'] = 'observed'
    sheet[TARGET] = pd.to_numeric(sheet.Epit_avg_raw, errors='coerce')

    exclusions = sheet.loc[sheet.reason != '', [
        'record_id', 'workbook_no', 'reference_no', 'material_class', 'Cr_wt',
        'Mo_wt', 'N_wt', 'solution', 'chloride_M', 'Epit_avg_raw', 'reason']]
    extra = [c for c in comp_cols if c not in COMPOSITION] + [
        'Epit_max_mV', 'Epit_min_mV', 'solution', 'test_method', 'scan_rate_raw',
        'heat_treatment', 'microstructure', 'comments', 'reference_no', 'doi',
        'reference', 'workbook_no']
    curated = sheet.loc[sheet.reason == '', ID_COLUMNS + COMPOSITION + ENVIRONMENT
                        + [TARGET] + extra].reset_index(drop=True)
    return curated, exclusions.reset_index(drop=True)


# --------------------------------------------------------------------------
# Validation shared by workbook and CSV input
# --------------------------------------------------------------------------
def validate(df):
    required = COMPOSITION + ENVIRONMENT + [TARGET] + ID_COLUMNS
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    if df.empty:
        raise ValueError('No usable rows. Add curated measurements or relax the cohort.')
    df = df.copy()
    for col in ID_COLUMNS:
        if df[col].isna().any() or df[col].astype(str).str.strip().eq('').any():
            raise ValueError(f'{col} contains missing identifiers/metadata.')
        df[col] = df[col].astype(str).str.strip()
    if df.record_id.duplicated().any():
        raise ValueError('record_id must be unique.')
    if df.target_reference.nunique() != 1:
        raise ValueError('Harmonize reference electrodes before training.')
    if not df.target_kind.eq('observed').all():
        raise ValueError('Use observed numeric Epit only; log other kinds separately.')
    for col in COMPOSITION + ENVIRONMENT + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors='raise')
        if np.isinf(df[col]).any():
            raise ValueError(f'Infinite values in {col}.')
    if df[[TARGET, 'Cr_wt', 'Mo_wt', 'N_wt']].isna().any().any():
        raise ValueError('Epit, Cr, Mo and N must be known for this comparison.')
    if df[COMPOSITION + ENVIRONMENT].isna().all().any():
        raise ValueError('An entire feature is missing; revise the feature lists.')
    if ((df[COMPOSITION] < 0) | (df[COMPOSITION] > 100)).any().any():
        raise ValueError('Compositions must be wt% between 0 and 100.')
    if (df[COMPOSITION].sum(axis=1) > 100.5).any():
        raise ValueError('Selected element percentages sum to more than 100%.')
    if (df.chloride_M < 0).any() or (df.scan_rate_mV_s <= 0).any():
        raise ValueError('Chloride must be nonnegative; scan rate must be positive.')
    if df.source_id.nunique() < 5:
        raise ValueError('Use at least five independent sources for this workflow.')
    df['PREN'] = df.Cr_wt + 3.3 * df.Mo_wt + 16 * df.N_wt
    # Zero chloride has no logarithm; leave it missing rather than invent a value.
    df['log10_chloride_M'] = np.log10(df.chloride_M.where(df.chloride_M > 0))
    return df


def load_data(path):
    """Return (validated rows, exclusion log or None) from .xlsx or .csv."""
    path = Path(path)
    if path.suffix.lower() in ('.xlsx', '.xlsm', '.xls'):
        curated, exclusions = load_workbook(path)
        return validate(curated), exclusions
    return validate(pd.read_csv(path)), None


# --------------------------------------------------------------------------
# Modeling
# --------------------------------------------------------------------------
def metrics(y, pred):
    return dict(MAE_mV=float(mean_absolute_error(y, pred)),
                RMSE_mV=float(np.sqrt(mean_squared_error(y, pred))),
                R2=float(r2_score(y, pred)) if len(y) > 1 and np.var(y) > 0 else None)


def candidates(include_xgb):
    def prep(est):
        return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True,
                                           add_indicator=True), StandardScaler(), est)
    models = {
        'mean_baseline': (['PREN'], DummyRegressor(strategy='mean')),
        'PREN_linear': (['PREN'], LinearRegression()),
        'ridge_composition': (COMPOSITION, prep(Ridge(alpha=10))),
        'ridge_full': (COMPOSITION + ENVIRONMENT, prep(Ridge(alpha=10))),
        'ridge_full_logCl': (COMPOSITION + ENVIRONMENT_LOG, prep(Ridge(alpha=10))),
    }
    if include_xgb:
        from xgboost import XGBRegressor

        def xgb(**extra):
            return XGBRegressor(
                objective='reg:squarederror', n_estimators=250, max_depth=3,
                learning_rate=0.03, subsample=0.8, colsample_bytree=0.9,
                reg_lambda=5, tree_method='hist', n_jobs=2, random_state=42, **extra)
        physics_cols = COMPOSITION + ENVIRONMENT_LOG
        models['xgb_composition'] = (COMPOSITION, xgb())
        models['xgb_full'] = (COMPOSITION + ENVIRONMENT, xgb())
        # Trees are invariant to the monotone log transform, so xgb_physics vs
        # xgb_full isolates the effect of the monotone constraints alone.
        models['xgb_physics'] = (physics_cols, xgb(
            monotone_constraints=tuple(MONOTONE[c] for c in physics_cols)))
    return models


def conformal_quantile(residuals, alpha):
    """Finite-sample conformal quantile of absolute residuals (inf if too few)."""
    residuals = np.sort(np.asarray(residuals, dtype=float))
    k = int(np.ceil((len(residuals) + 1) * (1 - alpha)))
    return float(residuals[k - 1]) if k <= len(residuals) else float('inf')


def oof_residuals(estimator, cols, data, grouped, n_splits=5):
    """Absolute out-of-fold residuals within `data`, by source groups or random rows."""
    if grouped:
        splitter = GroupKFold(n_splits=min(n_splits, data.source_id.nunique()))
        folds = splitter.split(data, groups=data.source_id)
    else:
        folds = KFold(n_splits=n_splits, shuffle=True, random_state=42).split(data)
    residuals = np.empty(len(data))
    for tr, va in folds:
        model = clone(estimator).fit(data.iloc[tr][cols], data.iloc[tr][TARGET])
        residuals[va] = np.abs(data.iloc[va][TARGET] - model.predict(data.iloc[va][cols]))
    return residuals


def fold_importance(model, cols, valid):
    """Permutation importance (and TreeSHAP for XGBoost) on one validation fold.

    Permutation importance = increase in validation MAE (mV) when a feature is
    shuffled; negative means the model did better without it on unseen rows.
    """
    perm = permutation_importance(model, valid[cols], valid[TARGET],
                                  scoring='neg_mean_absolute_error', n_repeats=20,
                                  random_state=42)
    out = pd.DataFrame({'feature': cols, 'perm_MAE_increase_mV': perm.importances_mean})
    if hasattr(model, 'get_booster'):
        from xgboost import DMatrix
        contribs = model.get_booster().predict(DMatrix(valid[cols]), pred_contribs=True)
        out['mean_abs_shap_mV'] = np.abs(contribs[:, :-1]).mean(axis=0)
    return out


def cross_validate(models, dev, folds, scheme, alpha=None, importance=False):
    """Score every model on fixed folds; returns (scores, predictions, importances).

    With `alpha`, also runs a nested conformal check: inside each training
    fold, residuals from inner source-grouped CV (and, for comparison, inner
    random-row CV) set an interval half-width, and coverage is measured on the
    outer validation fold. Validation data never influence their own interval.
    With `importance`, computes feature importance on each validation fold for
    models with more than one feature.
    """
    rows, predictions, importances = [], [], []
    for name, (cols, estimator) in models.items():
        for fold, (tr, va) in enumerate(folds):
            train, valid = dev.iloc[tr], dev.iloc[va]
            model = clone(estimator)
            model.fit(train[cols], train[TARGET])
            pred = model.predict(valid[cols])
            row = dict(scheme=scheme, model=name, fold=fold, **metrics(valid[TARGET], pred))
            frame = pd.DataFrame(dict(
                scheme=scheme, model=name, fold=fold,
                record_id=valid.record_id.to_numpy(), source_id=valid.source_id.to_numpy(),
                observed_mV=valid[TARGET].to_numpy(), predicted_mV=pred))
            if alpha is not None:
                abs_err = np.abs(frame.observed_mV - frame.predicted_mV)
                for cal in ['grouped', 'random']:
                    q = conformal_quantile(
                        oof_residuals(estimator, cols, train, grouped=cal == 'grouped'), alpha)
                    covered = abs_err <= q
                    row[f'coverage_{cal}_cal'] = float(covered.mean())
                    row[f'width_{cal}_cal_mV'] = 2 * q
                    frame[f'halfwidth_{cal}_cal_mV'] = q
                    frame[f'covered_{cal}_cal'] = covered
            if importance and len(cols) > 1:
                imp = fold_importance(model, cols, valid)
                imp.insert(0, 'fold', fold)
                imp.insert(0, 'model', name)
                imp.insert(0, 'scheme', scheme)
                importances.append(imp)
            rows.append(row)
            predictions.append(frame)
    return pd.DataFrame(rows), predictions, importances


def plot_importance(table, path):
    """Small multiples: permutation importance by split scheme, one panel per model."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'grouped_by_source': '#2a78d6', 'random_rows': '#eb6834'}
    labels = {'grouped_by_source': 'Unseen papers (grouped CV)',
              'random_rows': 'Random rows (study overlap)'}
    models = list(dict.fromkeys(table.model))
    ncols = min(3, len(models))
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.2 * nrows),
                             squeeze=False, facecolor='#fcfcfb')
    for ax in axes.ravel()[len(models):]:
        ax.set_visible(False)
    height = 0.36
    for ax, name in zip(axes.ravel(), models):
        sub = table[table.model == name].set_index('feature')
        features = list(sub.index.unique())
        y = np.arange(len(features))
        for k, scheme in enumerate(colors):
            s = sub[sub.scheme == scheme].reindex(features)
            ax.barh(y + (k - 0.5) * (height + 0.04), s['mean'], height=height,
                    xerr=s['std'], color=colors[scheme], label=labels[scheme],
                    error_kw=dict(ecolor='#5f5e5a', lw=1, capsize=0))
        ax.axvline(0, color='#5f5e5a', lw=1)
        ax.set_yticks(y, [f.replace('_wt', '').replace('_', ' ') for f in features])
        ax.invert_yaxis()
        ax.set_title(name, fontsize=10, color='#1f1e1c', loc='left')
        ax.set_facecolor('#fcfcfb')
        ax.grid(axis='x', color='#e4e3df', lw=0.8)
        ax.set_axisbelow(True)
        for side in ['top', 'right', 'left']:
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#b5b4ad')
        ax.tick_params(colors='#5f5e5a', labelsize=8, length=0)
    for ax in axes[-1]:
        ax.set_xlabel('MAE increase when shuffled (mV)', fontsize=8, color='#5f5e5a')
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper right', ncol=2, frameon=False, fontsize=9)
    fig.suptitle('Permutation importance on development validation folds '
                 '(bars: mean, whiskers: fold std; < 0 = model better without it)',
                 x=0.01, ha='left', fontsize=10, color='#1f1e1c')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=DEFAULT_DATA,
                        help='CRA workbook (.xlsx) or curated CSV.')
    parser.add_argument('--out', default='results_1/first_run')
    parser.add_argument('--skip-xgboost', action='store_true')
    parser.add_argument('--evaluate-test', action='store_true',
                        help='Use only after freezing all modeling decisions.')
    parser.add_argument('--alpha', type=float, default=0.1,
                        help='Conformal miscoverage; 0.1 targets 90%% prediction intervals.')
    parser.add_argument('--test-sources', metavar='PATH',
                        help='Text file of source_id values (one per line) to use as the test set, '
                             'e.g. curation/frozen_test_papers.txt. Keeps the test papers fixed when '
                             'the cohort changes; papers not listed go to development.')
    args = parser.parse_args()
    if not 0 < args.alpha < 1:
        raise ValueError('--alpha must be between 0 and 1.')
    df, exclusions = load_data(args.data)
    out = Path(args.out)
    if out.exists():
        raise ValueError('Output folder exists. Choose a new --out to preserve runs.')
    groups = df.source_id
    if args.test_sources:
        pinned = {line.strip() for line in Path(args.test_sources).read_text().splitlines()
                  if line.strip() and not line.startswith('#')}
        missing = pinned - set(groups)
        if missing:
            raise ValueError(f'Test papers not in the cohort: {sorted(missing)}')
        is_test = groups.isin(pinned).to_numpy()
        dev_idx, test_idx = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    else:
        dev_idx, test_idx = next(GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=42).split(df, groups=groups))
    dev, test = df.iloc[dev_idx], df.iloc[test_idx]
    n_splits = min(5, dev.source_id.nunique())
    grouped_folds = list(GroupKFold(n_splits=n_splits).split(dev, groups=dev.source_id))
    # Comparison only: random row-level folds let rows from one paper sit in
    # both training and validation (shared alloys, lab, method). The gap between
    # schemes estimates how optimistic a random split would be. Never used for
    # model selection.
    random_folds = list(KFold(n_splits=n_splits, shuffle=True,
                              random_state=42).split(dev))
    models = candidates(not args.skip_xgboost)
    grouped_scores, predictions, grouped_imp = cross_validate(
        models, dev, grouped_folds, 'grouped_by_source', alpha=args.alpha, importance=True)
    grouped_pred = pd.concat(predictions, ignore_index=True)
    conformal = grouped_pred.groupby('model').agg(
        coverage_grouped_cal=('covered_grouped_cal', 'mean'),
        coverage_random_cal=('covered_random_cal', 'mean'),
        mean_width_grouped_cal_mV=('halfwidth_grouped_cal_mV', lambda s: 2 * s.mean()),
        mean_width_random_cal_mV=('halfwidth_random_cal_mV', lambda s: 2 * s.mean()))
    # Equal weight per paper: coverage a typical new study would see.
    per_source = grouped_pred.groupby(['model', 'source_id'])[
        ['covered_grouped_cal', 'covered_random_cal']].mean()
    conformal['source_avg_coverage_grouped_cal'] = per_source.groupby(
        'model').covered_grouped_cal.mean()
    conformal['worst_source_coverage_grouped_cal'] = per_source.groupby(
        'model').covered_grouped_cal.min()
    conformal.insert(0, 'target_coverage', 1 - args.alpha)
    conformal = conformal.sort_values('mean_width_grouped_cal_mV')
    random_scores, random_predictions, random_imp = cross_validate(
        models, dev, random_folds, 'random_rows', importance=True)
    predictions += random_predictions
    importance_folds = pd.concat(grouped_imp + random_imp, ignore_index=True)
    stats = (importance_folds.groupby(['model', 'feature', 'scheme'], sort=False)
             .perm_MAE_increase_mV.agg(['mean', 'std']).reset_index())
    importance = stats.pivot_table(index=['model', 'feature'], columns='scheme',
                                   values=['mean', 'std'], sort=False)
    importance.columns = [f'perm_{scheme}_{stat}_mV' for stat, scheme in importance.columns]
    if 'mean_abs_shap_mV' in importance_folds:
        shap = (importance_folds[importance_folds.scheme == 'grouped_by_source']
                .groupby(['model', 'feature'], sort=False).mean_abs_shap_mV.mean())
        importance['mean_abs_shap_grouped_mV'] = shap
    importance = importance[sorted(importance.columns)]
    scores = pd.concat([grouped_scores, random_scores], ignore_index=True)
    summary = grouped_scores.groupby('model')[['MAE_mV', 'RMSE_mV', 'R2']].agg(['mean', 'std'])
    means = scores.groupby(['model', 'scheme'])[['MAE_mV', 'R2']].mean().unstack('scheme')
    gap = pd.DataFrame({
        'MAE_grouped_mV': means['MAE_mV', 'grouped_by_source'],
        'MAE_random_mV': means['MAE_mV', 'random_rows'],
        'R2_grouped': means['R2', 'grouped_by_source'],
        'R2_random': means['R2', 'random_rows']})
    gap['MAE_increase_mV'] = gap.MAE_grouped_mV - gap.MAE_random_mV
    gap['MAE_increase_pct'] = 100 * gap.MAE_increase_mV / gap.MAE_random_mV
    gap = gap.sort_values('MAE_grouped_mV')
    winner = grouped_scores.groupby('model').MAE_mV.mean().idxmin()
    cols, estimator = models[winner]
    fitted = clone(estimator).fit(dev[cols], dev[TARGET])
    # Final interval: conformal quantile of the winner's source-grouped
    # out-of-fold residuals over all development data.
    winner_oof = grouped_pred[grouped_pred.model == winner]
    halfwidth = conformal_quantile(
        np.abs(winner_oof.observed_mV - winner_oof.predicted_mV), args.alpha)
    # Create artifacts only after validation and successful model fitting.
    out.mkdir(parents=True)
    scores.to_csv(out / 'cv_folds.csv', index=False)
    summary.to_csv(out / 'cv_summary.csv')
    gap.to_csv(out / 'split_leakage_comparison.csv')
    conformal.to_csv(out / 'conformal_coverage.csv')
    importance_folds.to_csv(out / 'feature_importance_folds.csv', index=False)
    importance.to_csv(out / 'feature_importance.csv')
    plot_importance(stats, out / 'feature_importance.png')
    per_source.rename(columns=lambda c: c.replace('covered', 'coverage')).to_csv(
        out / 'conformal_coverage_by_source.csv')
    pd.concat(predictions, ignore_index=True).to_csv(out / 'cv_predictions.csv', index=False)
    split = df[['record_id', 'source_id']].copy()
    split['split'] = 'development'
    split.loc[test_idx, 'split'] = 'test'
    split.to_csv(out / 'split_manifest.csv', index=False)
    df.to_csv(out / 'curated_input.csv', index=False)
    if exclusions is not None:
        exclusions.to_csv(out / 'exclusion_log.csv', index=False)
    joblib.dump(dict(model=fitted, features=cols,
                     target_reference=df.target_reference.iloc[0],
                     conformal_alpha=args.alpha, conformal_halfwidth_mV=halfwidth),
                out / 'model.joblib')
    versions = {}
    for package in ['numpy', 'pandas', 'scikit-learn', 'joblib', 'xgboost', 'xgboost-cpu',
                    'openpyxl']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    metadata = dict(selected_model=winner, features=cols, seed=42,
                    input=str(args.data), rows=len(df),
                    excluded_rows=None if exclusions is None else len(exclusions),
                    sources=df.source_id.nunique(),
                    development_sources=dev.source_id.nunique(),
                    test_sources=test.source_id.nunique(),
                    test_source_ids=sorted(test.source_id.unique()),
                    test_split='pinned: ' + args.test_sources if args.test_sources
                               else 'GroupShuffleSplit(test_size=0.2, random_state=42)',
                    versions=versions,
                    data_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
                    target_reference=df.target_reference.iloc[0],
                    cv_folds=n_splits, monotone_constraints=MONOTONE,
                    conformal=dict(alpha=args.alpha, halfwidth_mV=halfwidth,
                                   calibration='source-grouped out-of-fold residuals '
                                               'of the selected model on development data'),
                    note='Selected by mean source-grouped development-fold MAE; '
                         'fold std is not a CI. Random-row CV is reported only to '
                         'quantify split leakage and is never used for selection.')
    if args.evaluate_test:
        pred = fitted.predict(test[cols])
        metadata['test_metrics'] = metrics(test[TARGET], pred)
        result = test[['record_id', 'source_id', TARGET]].copy()
        result['predicted_mV'] = pred
        result['lower_mV'] = pred - halfwidth
        result['upper_mV'] = pred + halfwidth
        covered = (result[TARGET] - result.predicted_mV).abs() <= halfwidth
        metadata['test_metrics']['interval_coverage'] = float(covered.mean())
        metadata['test_metrics']['interval_width_mV'] = 2 * halfwidth
        result.to_csv(out / 'test_predictions.csv', index=False)
    (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'{len(df)} rows from {df.source_id.nunique()} sources'
          + ('' if exclusions is None else f' ({len(exclusions)} workbook rows excluded)'))
    print('\nSource-grouped CV (used for selection):')
    print(summary.round(3).to_string())
    print('\nSplit leakage: grouped vs random-row CV (development data only):')
    print(gap.round(3).to_string())
    print(f'\nConformal {100 * (1 - args.alpha):.0f}% intervals, nested check on unseen papers:')
    print(conformal.round(3).to_string())
    print(f'\nSelected: {winner}, interval = prediction ± {halfwidth:.0f} mV. Saved to {out}.')
    if args.evaluate_test:
        print('Final held-out test:', metadata['test_metrics'])
    else:
        print('Test sources reserved; their performance has not been evaluated.')


if __name__ == '__main__':
    main()
