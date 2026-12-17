"""Post hoc analysis in MIMIC-IV (section 9 of mimic/사전계획서_외부검증.md; added after the pre-specified result was seen).

Two data defects are corrected, nothing else:
  (a) patients in the 2020-2022 anchor-year group are removed (MIMIC-IV-ECG holds no ECG for them);
  (b) baseline ECG findings are rebuilt with patterns that fit the MIMIC-IV-ECG wording (ecgm_* columns).
The model is the unchanged reduced model developed in the Seoul hospital.

Output: mimic/results/posthoc_metrics.json
"""
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("reduced", ROOT / "analysis" / "05_reduced_model.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
art = joblib.load(ROOT / "derived" / "reduced_model.joblib")

c = pd.read_csv(HERE / "derived" / "cohort.csv")
c = R.harmonise(c[(c["included"] == 1) & (c["anchor_year_group"] != "2020 - 2022")].reset_index(drop=True))
fixed = c.copy()
for col in [x for x in c.columns if x.startswith("ecgm_")]:
    fixed[col.replace("ecgm_", "ecg_")] = c[col]


def predict(df, tag):
    feats = art["feats"] if tag == "main" else art["feats_no_troponin"]
    a = art[tag]
    X = R.lr_matrix(df, a["medians"], feats)[a["lr_columns"]]
    return {"lr": a["lr"].predict_proba(X)[:, 1], "gbm": a["gbm"].predict_proba(df[feats])[:, 1]}


def run(y, p, mask=None):
    y, p = np.asarray(y), np.asarray(p)
    if mask is not None:
        y, p = y[np.asarray(mask)], p[np.asarray(mask)]
    if y.sum() < 100:
        return {"n": int(len(y)), "events": int(y.sum()), "note": "fewer than 100 events, not evaluated"}
    return R.evaluate(y, p)


y1, y2 = c["af_post"].values, c["af_post_any"].values
Pa, Pb, Pb_nt = predict(c, "main"), predict(fixed, "main"), predict(fixed, "no_troponin")
M = {"n": int(len(c)), "events_primary": int(y1.sum()), "events_secondary": int(y2.sum()),
     "ecg_finding_prevalence": {col: [round(float(c[col].mean()), 4), round(float(fixed[col].mean()), 4)]
                                for col in R.BIN if col.startswith("ecg_") and col != "ecg_pre"}}
for mn in ("lr", "gbm"):
    M[mn] = {"a_period_only": run(y1, Pa[mn]), "b_period_and_wording": run(y1, Pb[mn]),
             "b_no_troponin": run(y1, Pb_nt[mn]), "b_secondary_outcome": run(y2, Pb[mn]),
             "b_ecg_post": run(y1, Pb[mn], c["ecg_post"] == 1)}
(HERE / "results" / "posthoc_metrics.json").write_text(json.dumps(M, indent=2), encoding="utf-8")
print("n", M["n"], "events", M["events_primary"], "secondary", M["events_secondary"])
print("ECG finding prevalence (pre-specified pattern, MIMIC wording):")
for k, v in M["ecg_finding_prevalence"].items():
    print(f"  {k:24} {100 * v[0]:5.1f}  {100 * v[1]:5.1f}")
for mn in ("lr", "gbm"):
    print(mn.upper())
    for k, r in M[mn].items():
        if "auroc" not in r:
            print(f"  {k:24} n={r['n']} events={r['events']} ({r['note']})")
            continue
        print(f"  {k:24} n={r['n']} events={r['events']} AUROC {r['auroc'][0]:.3f} ({r['auroc'][1]:.3f}-{r['auroc'][2]:.3f}) "
              f"AUPRC {r['auprc'][0]:.3f} CITL {r['citl'][0]:.2f} slope {r['slope'][0]:.2f} O:E {r['oe'][0]:.2f}")
