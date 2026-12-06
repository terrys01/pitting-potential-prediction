import json
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import TARGET, load_data

warnings.filterwarnings('ignore')
matplotlib.use('Agg')
DATA = 'data/raw/CRA_database_recovered.xlsx'
TEST_SOURCES = 'curation/frozen_test_papers.txt'
OUT = Path('results_1/pren_shape')

XGB_PREN = dict(objective='reg:squarederror', tree_method='hist', n_jobs=4, random_state=42,
                n_estimators=250, learning_rate=0.03, max_depth=1, min_child_weight=1,
                reg_lambda=10, subsample=0.8, colsample_bytree=0.9, monotone_constraints=(1,))

MODELS = {
    'PREN line': lambda: LinearRegression(),
    'PREN quadratic': lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), LinearRegression()),
    'PREN cubic': lambda: make_pipeline(StandardScaler(), PolynomialFeatures(3), LinearRegression()),
    'PREN isotonic': lambda: IsotonicRegression(increasing=True, out_of_bounds='clip'),
    'XGBoost on PREN': lambda: XGBRegressor(**XGB_PREN),
}


def fit_predict(make, train, test):
    m = make()
    xtr, xte = train[['PREN']].to_numpy(), test[['PREN']].to_numpy()
    if isinstance(m, IsotonicRegression):
        xtr, xte = xtr.ravel(), xte.ravel()
    m.fit(xtr, train[TARGET].to_numpy())
    return m.predict(xte)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, _ = load_data(DATA)
    pinned = {s.strip() for s in Path(TEST_SOURCES).read_text().splitlines()
              if s.strip() and not s.startswith('#')}
    is_test = df.source_id.isin(pinned)
    dev, test = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    folds = list(GroupKFold(n_splits=5).split(dev, groups=dev.source_id))

    rows = []
    for name, make in MODELS.items():
        fold_mae = [mean_absolute_error(dev[TARGET].iloc[va], fit_predict(make, dev.iloc[tr], dev.iloc[va]))
                    for tr, va in folds]
        pt = fit_predict(make, dev, test)
        rows.append(dict(model=name, cv_fold_MAE_mean=np.mean(fold_mae), cv_fold_MAE_std=np.std(fold_mae),
                         **{f'cv_fold{k + 1}': v for k, v in enumerate(fold_mae)},
                         test_MAE=mean_absolute_error(test[TARGET], pt), test_R2=r2_score(test[TARGET], pt)))
    res = pd.DataFrame(rows)
    line = res.iloc[0]
    res['cv_folds_beating_line'] = [int(sum(r[f'cv_fold{k}'] < line[f'cv_fold{k}'] for k in range(1, 6)))
                                    for _, r in res.iterrows()]
    res.to_csv(OUT / 'pren_shape_results.csv', index=False)
    print(res[['model', 'cv_fold_MAE_mean', 'cv_fold_MAE_std', 'cv_folds_beating_line',
               'test_MAE', 'test_R2']].round(2).to_string(index=False))

    grid = pd.DataFrame({'PREN': np.linspace(dev.PREN.min(), dev.PREN.max(), 300)})
    fig, ax = plt.subplots(figsize=(5.0, 3.2), dpi=250)
    ax.scatter(dev.PREN, dev[TARGET], s=10, color='0.6', label='development data', zorder=1)
    styles = {'PREN line': ('k', '--'), 'PREN isotonic': ('tab:blue', '-'),
              'XGBoost on PREN': ('tab:red', '-')}
    for name, (c, ls) in styles.items():
        ax.plot(grid.PREN, fit_predict(MODELS[name], dev, grid), color=c, ls=ls, lw=2, label=name, zorder=2)
    ax.set_xlabel('PREN = Cr + 3.3 Mo + 16 N (wt%)')
    ax.set_ylabel('Epit (mV vs SCE)')
    ax.legend(frameon=False, fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / 'pren_curves.png')
    (OUT / 'note.json').write_text(json.dumps({
        'test_use': 'exploratory, post-hoc second use of the frozen test papers; '
                    'no model here was tuned on them',
        'xgb_params': {k: v for k, v in XGB_PREN.items() if k != 'monotone_constraints'}}, indent=2))


if __name__ == '__main__':
    main()
