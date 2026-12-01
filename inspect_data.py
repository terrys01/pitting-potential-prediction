"""Produce data-quality summaries before modeling (workbook or curated CSV)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from train import (COMPOSITION, DEFAULT_DATA, ENVIRONMENT, TARGET, load_data,
                   read_epit_sheet)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', default=DEFAULT_DATA,
                    help='CRA workbook (.xlsx) or curated CSV.')
parser.add_argument('--out', default='results_1/data_audit')
parser.add_argument('--export-csv', metavar='PATH',
                    help='Also write the curated cohort here, e.g. data/processed/pitting.csv')
args = parser.parse_args()
df, exclusions = load_data(args.data)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
features = COMPOSITION + ENVIRONMENT

df.to_csv(out / 'curated_cohort.csv', index=False)
if args.export_csv:
    Path(args.export_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.export_csv, index=False)
df[features + ['PREN', TARGET]].describe().T.to_csv(out / 'summary.csv')
df[features + [TARGET]].isna().mean().rename('missing_fraction').to_csv(
    out / 'missingness.csv')
src_cols = ['source_id'] + [c for c in ['reference_no', 'reference'] if c in df]
per_source = (df.groupby(src_cols, dropna=False)
              .agg(rows=(TARGET, 'size'), Epit_mean_mV=(TARGET, 'mean'),
                   **{f'{c}_missing': (c, lambda s: s.isna().mean()) for c in ENVIRONMENT})
              .sort_values('rows', ascending=False))
per_source.to_csv(out / 'rows_per_source.csv')
df[df.duplicated(features + [TARGET], keep=False)].sort_values(features).to_csv(
    out / 'possible_duplicate_measurements.csv', index=False)

if exclusions is not None:
    exclusions.to_csv(out / 'exclusion_log.csv', index=False)
    funnel = (exclusions.reason.str.replace(r' \(".*"\)$', '', regex=True)
              .value_counts().rename('rows_excluded'))
    funnel.to_csv(out / 'exclusion_summary.csv')
    sheet, _ = read_epit_sheet(args.data)
    print(f'Workbook: {len(sheet)} rows; material classes '
          f'{sheet.material_class.value_counts().to_dict()}')
    print('Excluded:')
    print(funnel.to_string())

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
axes = axes.ravel()
axes[0].hist(df[TARGET], bins=30, edgecolor='white')
axes[0].set(xlabel=f'Epit (mV vs {df.target_reference.iloc[0]})', ylabel='Rows')
axes[1].scatter(df.PREN, df[TARGET], alpha=0.6, s=14)
axes[1].set(xlabel='PREN = Cr + 3.3Mo + 16N', ylabel='Epit (mV)')
for ax, col, log in [(axes[2], 'chloride_M', True), (axes[3], 'temperature_C', False),
                     (axes[4], 'pH', False)]:
    ax.scatter(df[col], df[TARGET], alpha=0.6, s=14)
    ax.set(xlabel=col, ylabel='Epit (mV)', xscale='log' if log else 'linear')
counts = df.source_id.value_counts()
axes[5].barh(range(len(counts)), counts.to_numpy())
axes[5].set(xlabel='Rows', ylabel='Source (ranked)', yticks=[])
fig.suptitle('All rows (whole-dataset integrity check, not a modeling result)')
fig.tight_layout()
fig.savefig(out / 'overview.png', dpi=160)
print(f'\nCohort: {len(df)} rows, {df.source_id.nunique()} sources, '
      f'{df.alloy_id.nunique()} distinct compositions. Audit: {out}')
print('Missing fraction:', df[features].isna().mean().round(2).to_dict())
