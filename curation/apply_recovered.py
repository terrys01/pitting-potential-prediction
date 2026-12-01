from datetime import date
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / 'CRA_database_Scientific_Data_Publication_12102020.xlsx'
CHECKLIST = ROOT / 'curation/missing_N_checklist.csv'
OUT = ROOT / 'data/raw/CRA_database_recovered.xlsx'
LOG = ROOT / 'curation/recovery_log.csv'
SHEET = 'Pitting Potential'
LIMITS = {'N': (0, 2), 'Mo': (0, 20)}

chk = pd.read_csv(CHECKLIST)
kind = chk.value_type.fillna('').str.strip().str.lower()
edits, skipped = [], []
for el, col in [('N', 'N_found_wt'), ('Mo', 'Mo_found_wt')]:
    val = pd.to_numeric(chk[col], errors='coerce')
    for i in chk.index[chk[col].notna()]:
        row = chk.loc[i]
        if kind[i] != 'measured':
            skipped.append((row.workbook_no, el, row[col], f'value_type is "{row.value_type}", not measured'))
        elif pd.isna(val[i]) or not LIMITS[el][0] <= val[i] <= LIMITS[el][1]:
            skipped.append((row.workbook_no, el, row[col], f'not a number in {LIMITS[el]} wt%'))
        else:
            edits.append(dict(workbook_no=int(row.workbook_no), element=el, new_wt=float(val[i]),
                              page_or_table=row.page_or_table, checked_by=row.checked_by,
                              date_checked=row.date_checked, reference_no=row.reference_no))

wb = openpyxl.load_workbook(WORKBOOK, data_only=True)
ws = wb[SHEET]
ws_formula = openpyxl.load_workbook(WORKBOOK)[SHEET]
header = {str(c.value).strip(): c.column for c in ws[2] if c.value is not None}
cols = {el: header[el] for el in ('N', 'Mo', 'Fe')}
row_of = {int(r[0].value): r[0].row for r in ws.iter_rows(min_row=3) if isinstance(r[0].value, (int, float))}
for e in edits:
    r = row_of[e['workbook_no']]
    cell = ws.cell(row=r, column=cols[e['element']])
    e['old_value'] = cell.value
    blank = cell.value is None or str(cell.value).strip().upper() in ('', 'NA', 'N/A', 'NAN', '-')
    if not blank and float(cell.value) != e['new_wt']:
        raise SystemExit(f"Row {e['workbook_no']} already has {e['element']} = {cell.value}; refusing to overwrite.")
    cell.value = e['new_wt']
    fe = ws.cell(row=r, column=cols['Fe'])
    if str(ws_formula.cell(row=r, column=cols['Fe']).value or '').startswith('=100-SUM') \
            and isinstance(fe.value, (int, float)):
        fe.value = round(fe.value - (e['new_wt'] - (0.0 if blank else float(e['old_value']))), 6)
OUT.parent.mkdir(parents=True, exist_ok=True)
wb.save(OUT)
log = pd.DataFrame(edits, columns=['workbook_no', 'reference_no', 'element', 'old_value', 'new_wt',
                                   'page_or_table', 'checked_by', 'date_checked'])
log.insert(0, 'applied_on', date.today().isoformat())
log.to_csv(LOG, index=False)
print(f'Applied {len(edits)} measured values from {log.reference_no.nunique()} papers -> {OUT}')
for s in skipped:
    print('  skipped row {}: {} = {!r} ({})'.format(*s))
