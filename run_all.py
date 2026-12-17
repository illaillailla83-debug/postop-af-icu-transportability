"""Rebuild the derived files, result files, tables and figures from the raw extracts, in order.

Steps marked MIMIC need the MIMIC-IV files under mimic/ (see README). The raw data are not provided.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "build_af_dataset.py", "build_echo.py", "build_scmp.py",
    "analysis/01_build_cohort.py", "analysis/01b_added_predictors.py",
    "analysis/02_models.py", "analysis/03_tables_figures.py",
    "analysis/05_reduced_model.py",
    "mimic/01_build_cohort.py", "mimic/02_validate.py", "mimic/03_posthoc.py", "mimic/04_explain.py",   # MIMIC
    "analysis/06_reduced_shap.py", "analysis/07_importance_stability.py",                                # MIMIC
    "analysis/10_outcomes_recalibration.py", "analysis/08_paper_tables_figures.py",                      # MIMIC
]
for step in STEPS:
    print(f"== {step}", flush=True)
    script = ROOT / step
    subprocess.run([sys.executable, "-X", "utf8", str(script)], check=True, cwd=script.parent)
print("done")
