import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

"""Summary figures for report/project_summary.md.

Usage (from the project folder):
    python report/make_figures.py results_1/final report/figures data/raw/CRA_database_recovered.xlsx
"""
res = Path(sys.argv[1]); out = Path(sys.argv[2]); wb = sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train import load_workbook
INK, INK2, MUTED, GRID, AXIS = '#1f1e1c', '#4a535c', '#7a848d', '#e5e9ec', '#b5b4ad'
RANDOM, UNSEEN, GREY = '#eb6834', '#2a78d6', '#a7b0b8'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10, 'axes.edgecolor': AXIS,
                     'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': INK2,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white'})
NAMES = {'xgb_full': 'XGBoost', 'xgb_physics': 'XGBoost + physics', 'xgb_composition': 'XGBoost, composition',
         'ridge_full': 'Ridge, all features', 'ridge_full_logCl': 'Ridge, log chloride',
         'ridge_composition': 'Ridge, composition', 'PREN_linear': 'PREN line', 'mean_baseline': 'Mean baseline'}

def style(ax, grid_axis='x'):
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)

def title(fig, main, sub):
    fig.text(0.01, 0.97, main, fontsize=13, fontweight='bold', color=INK, va='top')
    fig.text(0.01, 0.905, sub, fontsize=9.5, color=MUTED, va='top')

# 1. workflow
fig, ax = plt.subplots(figsize=(10, 3.6)); fig.subplots_adjust(0, 0, 1, 1); ax.set_xlim(0, 100); ax.set_ylim(1, 39); ax.axis('off')
boxes = [(17, 27, 'CRA workbook', '810 pitting-potential rows\nNyby et al. 2021', False),
         (50, 27, 'Cohort filter', 'Stainless, chloride, mV vs SCE\n241 rows from 30 papers', False),
         (83, 27, 'Split by paper', '24 papers for development\n6 papers kept for final test', True),
         (17, 8, 'Compare 8 models', 'Random rows vs whole papers\n5-fold cross-validation', False),
         (50, 8, 'Intervals and importance', 'Conformal 90% intervals\nPermutation and TreeSHAP', False),
         (83, 8, 'Epit Blind Test', 'Two-tab interactive demo\nDevelopment data only', False)]
for x, y, name, body, hi in boxes:
    ax.add_patch(FancyBboxPatch((x - 15, y - 5.6), 30, 11.2, boxstyle='round,pad=0,rounding_size=1.2',
                                fc='#e3eefb' if hi else 'white', ec=UNSEEN if hi else AXIS, lw=2 if hi else 1.2))
    ax.text(x, y + 2.4, name, ha='center', va='center', fontsize=10.5, fontweight='bold', color=INK)
    ax.text(x, y - 2.0, body, ha='center', va='center', fontsize=8.8, color=INK2, linespacing=1.4)
arrow = dict(arrowstyle='-|>', color=MUTED, lw=1.2, shrinkA=0, shrinkB=0)
for a, b in [(32, 35), (65, 68)]:
    ax.annotate('', (b, 27), (a, 27), arrowprops=arrow); ax.annotate('', (b, 8), (a, 8), arrowprops=arrow)
ax.plot([83, 83, 17], [21.4, 17.5, 17.5], color=MUTED, lw=1.2); ax.annotate('', (17, 13.6), (17, 17.5), arrowprops=arrow)
ax.text(2, 38.5, 'Every model is judged on papers it never saw', fontsize=13, fontweight='bold', color=INK, va='top')
fig.savefig(out / '1_workflow.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# 2. cohort funnel
_, ex = load_workbook(wb)
r = ex.reason
steps = [('All workbook rows', 0),
         ('Fe alloys', r.str.startswith('material class').sum()),
         ('Stainless (Cr ≥ 10.5 wt%, Fe balance)', r.str.contains('stainless').sum()),
         ('Chloride, not bromide', r.str.startswith('not a chloride').sum()),
         ('Numeric average Epit', r.str.startswith(('censored', 'Epit')).sum()),
         ('Cr, Mo and N reported', r.str.startswith('unreported').sum())]
n = 810; counts = []
for label, drop in steps: n -= drop; counts.append((label, n, drop))
fig, ax = plt.subplots(figsize=(10, 4.2))
for i, (label, c, drop) in enumerate(counts):
    last = i == len(counts) - 1
    ax.barh(i, c, color=UNSEEN if last else GREY, height=0.62)
    ax.text(c + 8, i, f'{c}', va='center', fontsize=10, fontweight='bold', color=INK)
    if drop: ax.text(c + 50, i, f'−{drop}', va='center', fontsize=9, color=MUTED)
ax.set_yticks(range(len(counts)), [c[0] for c in counts]); ax.invert_yaxis()
ax.set_xlim(0, 900); ax.set_xticks([]); style(ax); ax.grid(False); ax.spines['bottom'].set_visible(False)
title(fig, '241 of 810 rows survive the cohort filter', 'Rows left after each rule; the biggest single loss is 198 stainless rows with no reported nitrogen')
fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(out / '2_cohort_funnel.png', dpi=200); plt.close(fig)

# 3. leakage dumbbell
gap = pd.read_csv(res / 'split_leakage_comparison.csv').sort_values('MAE_grouped_mV', ascending=False)
fig, ax = plt.subplots(figsize=(10, 4.6))
for i, row in enumerate(gap.itertuples()):
    ax.plot([row.MAE_random_mV, row.MAE_grouped_mV], [i, i], color='#d3d9de', lw=3, solid_capstyle='round', zorder=1)
    ax.scatter(row.MAE_random_mV, i, s=70, color=RANDOM, zorder=2, edgecolor='white', lw=1.5)
    ax.scatter(row.MAE_grouped_mV, i, s=70, color=UNSEEN, zorder=2, edgecolor='white', lw=1.5)
    ax.text(row.MAE_random_mV - 7, i, f'{row.MAE_random_mV:.0f}', ha='right', va='center', fontsize=8.5, color=MUTED)
    ax.text(row.MAE_grouped_mV + 7, i, f'{row.MAE_grouped_mV:.0f}  (+{row.MAE_increase_pct:.0f}%)', va='center', fontsize=8.5, color=INK2)
ax.set_yticks(range(len(gap)), [NAMES[m] for m in gap.model]); ax.set_xlim(100, 360)
ax.set_xlabel('Average error, MAE (mV)'); style(ax)
ax.scatter([], [], color=RANDOM, s=50, label='Random rows held out'); ax.scatter([], [], color=UNSEEN, s=50, label='Whole papers held out')
ax.legend(loc='lower right', bbox_to_anchor=(1, 1.0), ncol=2, frameon=False, fontsize=9)
title(fig, 'Held-out papers raise XGBoost error by 82%; the PREN line by 7%', 'Development data, 197 rows from 24 papers, 5-fold cross-validation; lower is better')
ax.set_ylim(-0.6, len(gap) - 0.2); fig.tight_layout(rect=(0, 0, 1, 0.82)); fig.savefig(out / '3_split_leakage.png', dpi=200); plt.close(fig)

# 4. conformal coverage
cov = pd.read_csv(res / 'conformal_coverage.csv')
cov = cov.set_index('model').loc[gap.model].reset_index()
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.axvline(90, color=INK2, lw=1.2, ls='--', zorder=0); ax.text(90.4, len(gap) - 0.55, '90% target', fontsize=8.5, color=INK2)
for i, row in enumerate(cov.itertuples()):
    a, b = 100 * row.coverage_random_cal, 100 * row.coverage_grouped_cal
    ax.plot([a, b], [i, i], color='#d3d9de', lw=3, solid_capstyle='round', zorder=1)
    ax.scatter(a, i, s=70, color=RANDOM, zorder=2, edgecolor='white', lw=1.5)
    ax.scatter(b, i, s=70, color=UNSEEN, zorder=2, edgecolor='white', lw=1.5)
    lo, hi = min(a, b), max(a, b)
    ax.text(lo - 0.6, i, f'{lo:.0f}%', ha='right', va='center', fontsize=8.5, color=MUTED)
    ax.text(hi + 0.6, i, f'{hi:.0f}%', va='center', fontsize=8.5, color=INK2)
ax.set_yticks(range(len(cov)), [NAMES[m] for m in cov.model]); ax.set_xlim(60, 100)
ax.set_xlabel('Share of measurements from unseen papers inside the interval (%)'); style(ax)
ax.scatter([], [], color=RANDOM, s=50, label='Calibrated on random rows'); ax.scatter([], [], color=UNSEEN, s=50, label='Calibrated on whole papers')
ax.legend(loc='lower right', bbox_to_anchor=(1, 1.0), ncol=2, frameon=False, fontsize=9)
title(fig, 'Random-row calibration covers as few as 67% of new-paper measurements', 'Nested check on development folds; intervals calibrated on whole papers stay near the 90% target')
ax.set_ylim(-0.6, len(gap) - 0.2); fig.tight_layout(rect=(0, 0, 1, 0.82)); fig.savefig(out / '4_conformal_coverage.png', dpi=200); plt.close(fig)

# 5. importance, xgb_physics
imp = pd.read_csv(res / 'feature_importance.csv')
imp = imp[imp.model == 'xgb_physics'].sort_values('perm_random_rows_mean_mV')
labels = {'Cr_wt': 'Cr', 'Ni_wt': 'Ni', 'Mo_wt': 'Mo', 'N_wt': 'N', 'pH': 'pH', 'temperature_C': 'Temperature',
          'log10_chloride_M': 'log₁₀ [Cl⁻]', 'scan_rate_mV_s': 'Scan rate'}
fig, ax = plt.subplots(figsize=(10, 4.6)); y = np.arange(len(imp)); h = 0.36
ax.barh(y + h / 2 + 0.02, imp.perm_random_rows_mean_mV, h, color=RANDOM, label='Random rows held out')
ax.barh(y - h / 2 - 0.02, imp.perm_grouped_by_source_mean_mV, h, color=UNSEEN, label='Whole papers held out')
for yi, a, b in zip(y, imp.perm_random_rows_mean_mV, imp.perm_grouped_by_source_mean_mV):
    ax.text(max(a, 0) + 1.2, yi + h / 2 + 0.02, f'{a:.0f}', va='center', fontsize=8.5, color=MUTED)
    ax.text(max(b, 0) + 1.2, yi - h / 2 - 0.02, f'{b:.0f}', va='center', fontsize=8.5, color=INK2)
ax.axvline(0, color=AXIS, lw=1)
ax.set_yticks(y, [labels[f] for f in imp.feature]); ax.set_xlabel('Increase in MAE when the feature is shuffled (mV)'); style(ax)
ax.legend(loc='lower right', frameon=False, fontsize=9)
title(fig, 'On new papers, Mo and N carry most of the importance', 'XGBoost + physics, permutation importance averaged over 5 development folds; whiskers omitted, fold spread is large')
fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(out / '5_feature_importance.png', dpi=200); plt.close(fig)
print([c for c in counts])
