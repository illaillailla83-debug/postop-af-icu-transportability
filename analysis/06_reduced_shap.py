"""Shapley additive explanation values of the reduced gradient boosting model (63 predictors, analysis/05_reduced_model.py).

Computed in three data sets with the unchanged model: Seoul (development), Mokdong (validation) and the pre-specified
MIMIC-IV cohort. Descriptive only; nothing here feeds back into the model.

Outputs: results/reduced_shap_importance.csv, results/reduced_shap_mokdong.png
"""
import importlib.util
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reduced", ROOT / "analysis" / "05_reduced_model.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
art = joblib.load(ROOT / "derived" / "reduced_model.joblib")
feats, gbm = art["feats"], art["main"]["gbm"]

e = pd.read_csv(ROOT / "derived" / "cohort.csv")
e = e[e["included"] == 1].copy()
e["surg_group"] = e["surg_group"].replace({"transplant": "general", "other": "general"})
e = R.harmonise(e)
m = pd.read_csv(ROOT / "mimic" / "derived" / "cohort.csv")
m = R.harmonise(m[m["included"] == 1].reset_index(drop=True))
sets = {"Seoul": e[e["hospital"] == "Seoul"], "Mokdong": e[e["hospital"] == "Mokdong"], "MIMIC-IV": m}

ex = shap.TreeExplainer(gbm)
out = pd.DataFrame({"feature": feats})
for name, d in sets.items():
    sv = ex.shap_values(d[feats])
    sv = sv[1] if isinstance(sv, list) else sv
    out[f"mean_abs_shap_{name}"] = np.abs(sv).mean(0)
    out[f"rank_{name}"] = out[f"mean_abs_shap_{name}"].rank(ascending=False).astype(int)
    if name == "Mokdong":
        shap.summary_plot(sv, d[feats], max_display=15, show=False, plot_size=(6.3, 4.6), cmap="cividis")
        plt.xlabel("SHAP value (log-odds of atrial fibrillation)")
        plt.tight_layout()
        plt.savefig(ROOT / "results" / "reduced_shap_mokdong.png", dpi=300)
        plt.close()
out = out.sort_values("mean_abs_shap_Mokdong", ascending=False).reset_index(drop=True)
out.to_csv(ROOT / "results" / "reduced_shap_importance.csv", index=False)
pd.set_option("display.width", 200)
print("n:", {k: len(v) for k, v in sets.items()})
print(out.head(20).round(3).to_string(index=False))
r = out[[c for c in out.columns if c.startswith("mean_abs")]].corr(method="spearman").round(2)
print("Spearman correlation of importance:\n", r.to_string())
