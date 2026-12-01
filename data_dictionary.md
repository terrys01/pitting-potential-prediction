# First-version data contract

One row represents one independent reported measurement or reported mean.
Do not treat a mean, its minimum, and its maximum as three independent tests.
The project targets stainless steels in comparable aqueous chloride tests.
`train.py` builds these columns itself from the CRA workbook; this contract applies
when a curated CSV is passed with `--data` instead.

| Column | Meaning | Requirement |
|---|---|---|
| record_id | Unique row identifier | Required, unique |
| source_id | Original paper DOI or study identifier | Required; used for splitting, never a feature |
| alloy_id | Alloy/specimen identifier | Required for provenance; never a feature |
| target_reference | Common reference basis, e.g. SCE | Required; exactly one basis per curated CSV |
| target_kind | `observed` for a numeric measured pitting onset | Required; script rejects other kinds |
| Cr_wt, Ni_wt, Mo_wt, N_wt | Elemental weight percent (18 means 18 wt%) | Cr, Mo, N complete for PREN comparison; Ni may be missing |
| pH | Bulk solution pH | Numeric; blank allowed |
| temperature_C | Test temperature in degrees Celsius | Numeric; blank allowed |
| chloride_M | Chloride ion molarity, mol/L | Numeric; blank allowed; `train.py` adds log10_chloride_M for some models |
| scan_rate_mV_s | Polarization scan rate in mV/s | Numeric; blank allowed |
| Epit_mV | Pitting potential in mV on the stated common reference basis | Required numeric target |

Keep original values, units, electrode details, paper/table/page, alloy class,
surface finish, heat treatment, electrolyte chemistry, test method, target
definition, and conversion notes in a separate extraction sheet or extra columns.
Extra columns are ignored by the models. Filter to a comparable cohort before
training: the draft does not verify alloy class, solution chemistry, or methods.
If a variable is entirely unreported, revise the explicit feature lists instead
of inventing values. Never replace an unreported composition with zero without
support from the source. Document exclusions and resulting missingness bias.

Verify V versus mV against source values, not only spreadsheet headings.
Convert mixed electrodes only with a documented conversion appropriate to the
electrode filling solution and temperature. This script deliberately performs
no electrode conversions. For the first run, keep a single verified basis.

`No pitting up to X`, `>X`, transpassivity, and missing Epit are not exact
numeric pitting targets. Retain them in the raw/exclusion log; omit them from
this initial regression. Excluding censored results limits the population to
observed onsets and may bias results; survival models are a later extension.

Repeated measurements from one source stay together. If duplicate experiments
were republished in several sources, merge their split groups before training.
Holding out sources assesses transfer to new studies, not necessarily new alloys.
Use alloy-level or connected source/alloy groups for a claim about unseen alloys.
