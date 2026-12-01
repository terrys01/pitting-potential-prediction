"""Apply recovered N / Mo values from the checklist to a COPY of the CRA workbook.

Usage (from the project folder):
    python curation/apply_recovered.py
    python train.py --data data/raw/CRA_database_recovered.xlsx \
        --test-sources curation/frozen_test_papers.txt --out results_1/experiment_02

Only rows whose value_type is "measured" are applied. Nominal grades, upper bounds ("<0.01"),
combined values ("C+N") and "not reported" stay excluded. The original workbook is never
modified; every edit is written to curation/recovery_log.csv.

The workbook stores some columns as formulas (Fe = 100 - SUM(other elements), chloride, scan
rate). The copy is written from Excel's cached values, so those cells become plain numbers;
where Fe was the balance formula, Fe is lowered by the recovered amount, as Excel would do.
"""
import argparse
from datetime import date
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHEET = 'Pitting Potential'
LIMITS = {'N': (0, 2), 'Mo': (0, 20)}           # plausible wt% for stainless steels

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--workbook', default=ROOT / 'CRA_database_Scientific_Data_Publication_12102020.xlsx')
ap.add_argument('--checklist', default=ROOT / 'curation/missing_N_checklist.csv')
ap.add_argument('--out', default=ROOT / 'data/raw/CRA_database_recovered.xlsx')
ap.add_argument('--log', default=ROOT / 'curation/recovery_log.csv')
ap.add_argument('--force', action='store_true', help='Overwrite an existing output workbook.')
args = ap.parse_args()
out = Path(args.out)
if out.exists() and not args.force:
    raise SystemExit(f'{out} exists; pass --force to rebuild it.')

chk = pd.read_csv(args.checklist)
kind = chk.value_type.fillna('').str.strip().str.lower()
edits, skipped = [], []
for el, col in [('N', 'N_found_wt'), ('Mo', 'Mo_found_wt')]:
    val = pd.to_numeric(chk[col], errors='coerce')
    has = chk[col].notna()
    for i in chk.index[has]:
        row = chk.loc[i]
        if kind[i] != 'measured':
            skipped.append((row.workbook_no, el, row[col], f'value_type is "{row.value_type}", not measured'))
        elif pd.isna(val[i]) or not LIMITS[el][0] <= val[i] <= LIMITS[el][1]:
            skipped.append((row.workbook_no, el, row[col], f'not a number in {LIMITS[el]} wt%'))
        else:
            edits.append(dict(workbook_no=int(row.workbook_no), element=el, new_wt=float(val[i]),
                              page_or_table=row.page_or_table, checked_by=row.checked_by,
                              date_checked=row.date_checked, reference_no=row.reference_no))

wb = openpyxl.load_workbook(args.workbook, data_only=True)          # cached values, written as numbers
ws = wb[SHEET]
ws_formula = openpyxl.load_workbook(args.workbook)[SHEET]             # to see which Fe cells are balances
header = {str(c.value).strip(): c.column for c in ws[2] if c.value is not None}
cols = {el: header[el] for el in ('N', 'Mo', 'Fe')}  # element names sit in the second header row
row_of = {int(r[0].value): r[0].row for r in ws.iter_rows(min_row=3) if isinstance(r[0].value, (int, float))}
for e in edits:
    cell = ws.cell(row=row_of[e['workbook_no']], column=cols[e['element']])
    e['old_value'] = cell.value
    blank = cell.value is None or str(cell.value).strip().upper() in ('', 'NA', 'N/A', 'NAN', '-')
    if not blank and float(cell.value) != e['new_wt']:
        raise SystemExit(f"Row {e['workbook_no']} already has {e['element']} = {cell.value}; refusing to overwrite.")
    cell.value = e['new_wt']
    r = row_of[e['workbook_no']]
    fe_formula = str(ws_formula.cell(row=r, column=cols['Fe']).value or '')
    fe = ws.cell(row=r, column=cols['Fe'])
    if fe_formula.startswith('=100-SUM') and isinstance(fe.value, (int, float)):
        fe.value = round(fe.value - (e['new_wt'] - (0.0 if blank else float(e['old_value']))), 6)
out.parent.mkdir(parents=True, exist_ok=True)
wb.save(out)
log = pd.DataFrame(edits, columns=['workbook_no', 'reference_no', 'element', 'old_value', 'new_wt',
                                   'page_or_table', 'checked_by', 'date_checked'])
log.insert(0, 'applied_on', date.today().isoformat())
log.to_csv(args.log, index=False)
print(f'Applied {len(edits)} measured values from {log.reference_no.nunique()} papers -> {out}')
print(f'Edit log: {args.log}')
for s in skipped:
    print('  skipped row {}: {} = {!r} ({})'.format(*s))
