# Prediction of new-onset atrial fibrillation after surgery in intensive care: analysis code

Analysis code for the manuscript "Prediction of new-onset atrial fibrillation in patients admitted to intensive care after
surgery: development and external validation in two Korean hospitals and MIMIC-IV".

**This repository contains code only. It contains no patient data, no report text and no patient-level output.**
The data of the Korean hospitals cannot be shared because of institutional and legal restrictions. MIMIC-IV is available
from PhysioNet to credentialed users under its data use agreement.

## Scripts and what they produce

| Step | Script | Output | Used in the paper for |
|---|---|---|---|
| 1 | `build_af_dataset.py` | ECG interpretation statements per patient | outcome and baseline ECG findings |
| 2 | `build_echo.py` | one row per echocardiography report | baseline echocardiogram predictors |
| 3 | `build_scmp.py` | index-surgery descriptors | surgical group, urgency |
| 4 | `analysis/01_build_cohort.py`, `analysis/01b_added_predictors.py` | `derived/cohort.csv`, `results/flow.json` | cohort, exclusions, predictors (Fig. 1a) |
| 5 | `analysis/02_models.py` | `results/metrics.json`, predictions | full models (81 predictors) |
| 6 | `analysis/03_tables_figures.py` | sensitivity tables, decision curve of the full models | Supplementary tables, Fig. S1 |
| 7 | `analysis/05_reduced_model.py` | `results/reduced_metrics.json`, fitted reduced models | reduced models (63 predictors) |
| 8 | `mimic/01_build_cohort.py` | MIMIC-IV cohort and harmonised predictors, `mimic/results/flow.json` | Fig. 1b |
| 9 | `mimic/02_validate.py` | `mimic/results/metrics.json` | validation of the reduced models in MIMIC-IV |
| 10 | `mimic/03_posthoc.py` | `mimic/results/posthoc_metrics.json` | 2008-2019 groups, ECG wording matched to MIMIC-IV |
| 11 | `mimic/04_explain.py` | `mimic/results/explain_metrics.json` | six-predictor model, CHA2DS2-VASc, factor analysis, case mix |
| 12 | `analysis/06_reduced_shap.py`, `analysis/07_importance_stability.py` | SHAP importance, bootstrap rank stability | Fig. 4, Supplementary table |
| 13 | `analysis/10_outcomes_recalibration.py` | `results/outcomes_recalibration.json` | clinical course, broader outcome, recalibration, thresholds, decision curves |
| 14 | `analysis/08_paper_tables_figures.py` | Table 1, Table 2, Fig. 1-4, Fig. S2 | main tables and figures |

`run_all.py` runs the steps in order. `mimic/or_procedure_rule.py` holds the rule that classifies procedure codes as operations.

## Design in brief

- Day 0 is the calendar day of the first operation followed by transfer to intensive care (Korean hospitals) or the day of
  intensive care admission (MIMIC-IV).
- Predictors: information dated on or before day 0. Outcome: atrial fibrillation in the stored interpretation of a 12-lead
  ECG on days 1-30.
- Models are developed in one hospital and applied unchanged to the second hospital and to MIMIC-IV; the hospital is not a
  predictor. Preprocessing is fitted in the development data only.
- Random seed `20261111`.

## Requirements

Python 3.12 and the packages in `requirements.txt` (versions pinned to those used for the analysis).

```bash
pip install -r requirements.txt
python -X utf8 run_all.py
```

The raw hospital extracts (not provided) are expected in the repository root with the file names used in the scripts.
MIMIC-IV v3.1 (`hosp`, `icu`), MIMIC-IV-ECG v1.0 (`machine_measurements.csv`, `record_list.csv`) and MIMIC-IV-Echo v1.0.1
(structured measurements) are expected under `mimic/`.

## Note on development

The code was written with the assistance of a generative AI tool (Claude, Anthropic) and reviewed by the authors.
