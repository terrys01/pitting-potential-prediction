"""Generate a SYNTHETIC workbook in the CRA layout; never scientific evidence.

The file mimics the two-row header of the 'Pitting Potential' and 'References'
sheets so the same importer used on the real workbook is exercised. It also
plants rows that the cohort filter must reject (non-Fe alloy, low Cr, bromide,
censored '>800', range-only Epit, unreported N).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ELEMENTS = ['Fe', 'Cr', 'Ni', 'Mo', 'W', 'N', 'Nb', 'C', 'Si', 'Mn', 'Cu', 'P', 'S',
            'Al', 'V', 'Ta', 'Re', 'Ce', 'Ti', 'Co', 'B', 'Mg', 'Y', 'Gd']
TOP = (['', 'Composition, wt.%'] + [None] * (len(ELEMENTS) - 1)
       + ['Epit, mV (SCE)', None, None, 'Test Temp.', 'Test Solution', '[Cl-]', None, None,
          'Scan Rate', 'Heat treatment', 'Microstructures', 'Comments', 'Reference',
          'Material class'])
SUB = (['No.'] + ELEMENTS + ['Avg.', 'Max', 'Min', 'oC', None, 'M', 'pH', 'Test Method',
                             'mV/s', None, None, None, None, None])

rng = np.random.default_rng(42)
n, n_sources = 240, 12
comp = pd.DataFrame(0.0, index=range(n), columns=ELEMENTS)
comp['Cr'] = rng.uniform(16, 25, n)
comp['Ni'] = rng.uniform(7, 16, n)
comp['Mo'] = rng.uniform(0, 5, n)
comp['N'] = rng.uniform(0.02, 0.3, n)
comp['Mn'] = rng.uniform(0.5, 2, n)
comp['Fe'] = 100 - comp.drop(columns='Fe').sum(axis=1)
chloride = 10 ** rng.uniform(-3, 0, n)
env = pd.DataFrame({'pH': rng.uniform(2, 10, n), 'temp': rng.uniform(20, 80, n),
                    'Cl': chloride, 'scan': rng.choice([0.1, 0.5, 1.0], n)})
# Artificial relationship chosen solely to exercise the software.
epit = (20 * comp.Cr + 35 * comp.Mo + 200 * comp.N + 10 * env.pH - 3 * env.temp
        - 75 * np.log10(env.Cl) + rng.normal(0, 40, n)).round(0).astype(object)
solution = [f'{c:.3g} M NaCl (SYNTHETIC)' for c in chloride]
material = ['Fe Alloy'] * n
ref = np.repeat(np.arange(1, n_sources + 1), n // n_sources)
epit_max = [None] * n
epit_min = [None] * n

# Rows the importer must exclude, one per filter rule.
comp.loc[0, ['Fe', 'Al']] = [2.0, 70.0]; material[0] = 'Al Alloy'
comp.loc[1, ['Cr', 'Fe']] = [5.0, comp.Fe[1] + comp.Cr[1] - 5]
solution[2] = '0.6M NaBr (SYNTHETIC)'; env.loc[2, 'Cl'] = 0
epit[3] = '>800'
epit[4] = None; epit_max[4], epit_min[4] = 300, 250
comp.loc[5, 'N'] = np.nan

rows = []
for i in range(n):
    rows.append([i + 1, *comp.iloc[i].round(4).tolist(), epit[i], epit_max[i], epit_min[i],
                 env.temp[i].round(1), solution[i], env.Cl[i], env.pH[i].round(2),
                 'Potentiodynamic Polarization (SYNTHETIC)', env.scan[i], None, None,
                 'SYNTHETIC ROW', int(ref[i]), material[i]])
sheet = pd.DataFrame([TOP, SUB, *rows])
refs = pd.DataFrame({'No': range(1, n_sources + 1),
                     'References': [f'FAKE STUDY {k} (synthetic)' for k in range(1, n_sources + 1)],
                     'DOI': [f'10.0000/fake.{k}' if k % 3 else None
                             for k in range(1, n_sources + 1)]})

path = Path('data/demo/SYNTHETIC_ONLY.xlsx')
path.parent.mkdir(parents=True, exist_ok=True)
with pd.ExcelWriter(path) as writer:
    sheet.to_excel(writer, sheet_name='Pitting Potential', header=False, index=False)
    refs.to_excel(writer, sheet_name='References', index=False)
print(f'Created {path}; these are invented values, not corrosion measurements.')
print('Rows 1-6 are planted to test cohort exclusions.')
