# Study data

No study results or patient data are stored in this repository yet.

## Publishing results

`results.json` holds **group totals only**. Every value is `null` until the study team approves its release. The web page is built from this file: once the four counts are filled in, it works out sensitivity, specificity, their 95% confidence intervals and Fisher's exact test.

| Field | Meaning |
|---|---|
| `chl_cases`, `nlphl_cases` | number of cases in each group |
| `gata3_positive_chl`, `gata3_positive_nlphl` | GATA3-positive cases in each group |
| `positive_cutoff` | the rule for "positive", in words |
| `model`, `validation`, `model_auc` | model type, how it was tested, AUC |

## Private case table

`template.csv` is a suggested layout for the private table: one row per case. **A filled copy must never be committed.** `.gitignore` blocks other tables, slides and patient images in this folder.

| Column | Meaning |
|---|---|
| `case` | a code such as `case_001`; the key to the names stays in the hospital |
| `diagnosis` | `CHL` or `NLPHL`, final diagnosis by the pathologists |
| `age_group`, `sex` | ten-year age group, `F` or `M` |
| `gata3_percent`, `gata3_strength` | positive tumour cells 0 to 100, staining strength 0 to 3 |
| `cd30`, `cd15`, `cd20` | `positive`, `negative` or `not done` |

Do not add names, hospital numbers, dates, exact ages or slide labels.
