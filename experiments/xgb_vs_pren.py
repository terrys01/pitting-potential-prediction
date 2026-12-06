import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import COMPOSITION, ENVIRONMENT_LOG, TARGET, load_data

warnings.filterwarnings('ignore')
DATA = 'data/raw/CRA_database_recovered.xlsx'
TEST_SOURCES = 'curation/frozen_test_papers.txt'
OUT = Path('results_1/xgb_experiments')
SEED = 42
FULL = COMPOSITION + ENVIRONMENT_LOG
MONO = {'Cr_wt': 1, 'Ni_wt': 0, 'Mo_wt': 1, 'N_wt': 1, 'PREN': 1, 'pH': 0,
        'temperature_C': -1, 'log10_chloride_M': -1, 'scan_rate_mV_s': 0}
BASE = dict(objective='reg:squarederror', tree_method='hist', n_jobs=4, random_state=SEED)
ORIGINAL = dict(n_estimators=250, max_depth=3, learning_rate=0.03, subsample=0.8,
                colsample_bytree=0.9, reg_lambda=5)


class Model:
    def __init__(self, kind, cols, params=None, mono=False, shrink=1.0):
        self.kind, self.cols, self.params = kind, list(cols), dict(params or {})
        self.mono, self.shrink = mono, shrink

    def _xgb(self):
        p = {**BASE, **self.params}
        if self.mono and p.get('booster', 'gbtree') != 'gblinear':
            p['monotone_constraints'] = tuple(MONO[c] for c in self.cols)
        return XGBRegressor(**p)

    def fit(self, d):
        y = d[TARGET].to_numpy()
        if self.kind in ('line', 'hybrid'):
            self.line = LinearRegression().fit(d[['PREN']], y)
        if self.kind == 'xgb':
            self.xgb = self._xgb().fit(d[self.cols], y)
        if self.kind == 'hybrid':
            self.xgb = self._xgb().fit(d[self.cols], y, base_margin=self.line.predict(d[['PREN']]))
        return self

    def predict(self, d):
        if self.kind == 'line':
            return self.line.predict(d[['PREN']])
        if self.kind == 'xgb':
            return self.xgb.predict(d[self.cols])
        base = self.line.predict(d[['PREN']])
        full = self.xgb.predict(d[self.cols], base_margin=base)
        return base + self.shrink * (full - base)


def grouped_folds(d, k):
    return list(GroupKFold(n_splits=min(k, d.source_id.nunique())).split(d, groups=d.source_id))


def cv(model_fn, d, folds):
    pred = np.empty(len(d))
    fold_mae = []
    for tr, va in folds:
        pred[va] = model_fn().fit(d.iloc[tr]).predict(d.iloc[va])
        fold_mae.append(mean_absolute_error(d[TARGET].iloc[va], pred[va]))
    return pred, np.array(fold_mae)


def grid():
    g = {'PREN line': lambda: Model('line', ['PREN'])}
    trees = dict(n_estimators=[25, 50, 100, 250, 500], learning_rate=[0.03, 0.1],
                 max_depth=[1, 2, 3], min_child_weight=[1, 5, 20], reg_lambda=[1, 10, 100])
    for fam, cols, mono in [('xgb PREN-only', ['PREN'], True),
                            ('xgb composition', COMPOSITION, True),
                            ('xgb composition+PREN', COMPOSITION + ['PREN'], True),
                            ('xgb full', FULL, False),
                            ('xgb full mono', FULL, True)]:
        for vals in itertools.product(*trees.values()):
            p = dict(zip(trees, vals))
            name = f'{fam} | ' + ','.join(f'{k}={v}' for k, v in p.items())
            p.update(subsample=0.8, colsample_bytree=0.9)
            g[name] = lambda c=cols, p=p, m=mono: Model('xgb', c, p, m)
    for fam, cols in [('gblinear PREN-only', ['PREN']), ('gblinear composition', COMPOSITION),
                      ('gblinear full', FULL)]:
        for n, lam in itertools.product([50, 200, 1000], [0, 1, 10]):
            p = dict(booster='gblinear', n_estimators=n, learning_rate=0.3, reg_lambda=lam,
                     updater='coord_descent')
            g[f'{fam} | n_estimators={n},reg_lambda={lam}'] = lambda c=cols, p=p: Model('xgb', c, p)
    for fam, cols in [('hybrid composition', COMPOSITION), ('hybrid full', FULL)]:
        for n, depth, lam, s in itertools.product([10, 25, 50, 100], [1, 2], [10, 100],
                                                  [0.25, 0.5, 1.0]):
            p = dict(n_estimators=n, learning_rate=0.05, max_depth=depth, reg_lambda=lam,
                     min_child_weight=5, subsample=0.8)
            g[f'{fam} | n_estimators={n},max_depth={depth},reg_lambda={lam},shrink={s}'] = (
                lambda c=cols, p=p, s=s: Model('hybrid', c, p, True, s))
    g['xgb full | ORIGINAL train.py settings'] = lambda: Model('xgb', FULL, ORIGINAL)
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, _ = load_data(DATA)
    pinned = {s.strip() for s in Path(TEST_SOURCES).read_text().splitlines()
              if s.strip() and not s.startswith('#')}
    dev = df[~df.source_id.isin(pinned)].reset_index(drop=True)
    y = dev[TARGET].to_numpy()
    folds = grouped_folds(dev, 5)
    print(f'development: {len(dev)} rows, {dev.source_id.nunique()} papers')

    g = grid()
    rows, oof = [], {}
    for i, (name, fn) in enumerate(g.items()):
        pred, fm = cv(fn, dev, folds)
        oof[name] = pred
        rows.append(dict(model=name, family=name.split(' | ')[0], MAE_mV=mean_absolute_error(y, pred),
                         fold_MAE_mean=fm.mean(), fold_MAE_std=fm.std(),
                         **{f'fold{k + 1}_MAE': v for k, v in enumerate(fm)}))
        if i % 200 == 0:
            print(f'  {i}/{len(g)} configs')
    res = pd.DataFrame(rows).sort_values('fold_MAE_mean')
    res.to_csv(OUT / 'all_configs.csv', index=False)
    pren = res.set_index('model').loc['PREN line']
    best_per_family = res.groupby('family', sort=False).head(1).sort_values('fold_MAE_mean')
    best_per_family = best_per_family.assign(
        delta_vs_PREN_mV=best_per_family.fold_MAE_mean - pren.fold_MAE_mean,
        folds_beating_PREN=[int(sum(r[f'fold{k}_MAE'] < pren[f'fold{k}_MAE'] for k in range(1, 6)))
                            for _, r in best_per_family.iterrows()])
    best_per_family.to_csv(OUT / 'best_per_family.csv', index=False)

    nested = {}
    families = {
        'xgb (all tree families)': [n for n in g if n.startswith('xgb') and 'ORIGINAL' not in n],
        'gblinear': [n for n in g if n.startswith('gblinear')],
        'hybrid PREN line + XGB residual': [n for n in g if n.startswith('hybrid')],
    }
    for fam, names in families.items():
        pred, chosen, fm = np.empty(len(dev)), [], []
        for tr, va in folds:
            inner_d = dev.iloc[tr].reset_index(drop=True)
            inner = grouped_folds(inner_d, 4)
            scores = {n: cv(g[n], inner_d, inner)[1].mean() for n in names}
            best = min(scores, key=scores.get)
            chosen.append(best)
            pred[va] = g[best]().fit(dev.iloc[tr]).predict(dev.iloc[va])
            fm.append(mean_absolute_error(y[va], pred[va]))
        nested[fam] = dict(fold_MAE_mean=float(np.mean(fm)), fold_MAE_std=float(np.std(fm)),
                           folds=[float(v) for v in fm], chosen=chosen)
        print(f'  nested {fam}: {np.mean(fm):.0f} mV')

    best_xgb = best_per_family[best_per_family.family.str.startswith('xgb')].iloc[0].model
    per_paper = pd.DataFrame({'source_id': dev.source_id, 'y': y,
                              'PREN line': oof['PREN line'], 'best xgb': oof[best_xgb],
                              'original xgb': oof['xgb full | ORIGINAL train.py settings']})
    pp = per_paper.groupby('source_id').apply(lambda d: pd.Series({
        'rows': len(d),
        'MAE_PREN': mean_absolute_error(d.y, d['PREN line']),
        'MAE_best_xgb': mean_absolute_error(d.y, d['best xgb']),
        'MAE_original_xgb': mean_absolute_error(d.y, d['original xgb']),
        'mean_offset_PREN': float((d.y - d['PREN line']).mean())}), include_groups=False)
    pp.to_csv(OUT / 'per_paper.csv')

    summary = dict(
        dev_rows=len(dev), dev_papers=int(dev.source_id.nunique()), configs=len(g),
        PREN_line=dict(fold_MAE_mean=float(pren.fold_MAE_mean), fold_MAE_std=float(pren.fold_MAE_std),
                       folds=[float(pren[f'fold{k}_MAE']) for k in range(1, 6)]),
        original_xgb=float(res.set_index('model').loc['xgb full | ORIGINAL train.py settings'].fold_MAE_mean),
        configs_beating_PREN_naive=int((res.fold_MAE_mean < pren.fold_MAE_mean).sum()),
        best_xgb_config=best_xgb,
        nested=nested,
        papers_where_best_xgb_beats_PREN=int((pp.MAE_best_xgb < pp.MAE_PREN).sum()),
        share_of_PREN_error_from_paper_offset=float(
            (pp.mean_offset_PREN.abs() * pp.rows).sum() / (pp.MAE_PREN * pp.rows).sum()),
    )
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    pd.set_option('display.width', 200, 'display.max_colwidth', 90)
    print(best_per_family[['model', 'fold_MAE_mean', 'fold_MAE_std', 'delta_vs_PREN_mV',
                           'folds_beating_PREN']].to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != 'nested'}, indent=2))


if __name__ == '__main__':
    main()
