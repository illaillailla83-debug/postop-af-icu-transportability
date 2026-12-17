"""Apply the reduced model (developed in the Seoul hospital, analysis/05_reduced_model.py) to MIMIC-IV without change.

Analyses are those listed in mimic/사전계획서_외부검증.md section 6. Analyses with fewer than 100 events are not
evaluated; only the counts are reported.

Outputs: mimic/results/metrics.json, mimic/results/predictor_comparison.csv, mimic/results/calibration_deciles.csv,
         mimic/derived/predictions.csv
"""
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("reduced", ROOT / "analysis" / "05_reduced_model.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

art = joblib.load(ROOT / "derived" / "reduced_model.joblib")
c = pd.read_csv(HERE / "derived" / "cohort.csv")
c = R.harmonise(c[c["included"] == 1].reset_index(drop=True))
COMORB = ["hypertension", "diabetes", "heart_failure", "ischaemic_heart_disease", "valvular_disease",
          "cerebrovascular_disease", "copd", "ckd", "thyroid_disease"]
prior_only = c.copy()
for col in COMORB:
    prior_only[col] = prior_only[f"{col}_prior"]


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


P = {tag: predict(c, tag) for tag in ("main", "no_troponin")}
P_prior = predict(prior_only, "main")
y1, y2 = c["af_post"].values, c["af_post_any"].values
SUB = {"all": None, "ecg_post": c["ecg_post"] == 1, "cardiac_aortic": c["surg_cardiac"] == 1,
       "other_surgery": c["surg_cardiac"] == 0, "emergency": c["emergency"] == 1, "non_emergency": c["emergency"] == 0,
       "female": c["female"] == 1, "male": c["female"] == 0}
M = {"n": int(len(c)), "events_primary": int(y1.sum()), "events_secondary": int(y2.sum())}
for mn in ("lr", "gbm"):
    r = {"primary": {k: run(y1, P["main"][mn], m) for k, m in SUB.items()},
         "secondary_outcome": run(y2, P["main"][mn]),
         "no_troponin": run(y1, P["no_troponin"][mn]),
         "prior_admission_comorbidities": run(y1, P_prior[mn])}
    lp = R.logit(P["main"][mn]).reshape(-1, 1)
    rc = LogisticRegression(C=1e9, max_iter=1000).fit(lp, y1)
    p_rc = rc.predict_proba(lp)[:, 1]
    r["recalibrated_in_mimic"] = {"intercept": float(rc.intercept_[0]), "slope": float(rc.coef_[0, 0]),
                                  "brier_before": float(brier_score_loss(y1, P["main"][mn])),
                                  "brier_after": float(brier_score_loss(y1, p_rc)),
                                  "note": "updating step; estimated and evaluated in the same data"}
    M[mn] = r
    d = pd.DataFrame({"y": y1, "p": P["main"][mn]})
    d["decile"] = pd.qcut(d["p"], 10, labels=False, duplicates="drop")
    cal = d.groupby("decile").agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean")).round(4)
    cal.insert(0, "model", mn)
    M.setdefault("_cal", []).append(cal.reset_index())
pd.concat(M.pop("_cal")).to_csv(HERE / "results" / "calibration_deciles.csv", index=False)
(HERE / "results" / "metrics.json").write_text(json.dumps(M, indent=2), encoding="utf-8")
pd.DataFrame({"subject_id": c["subject_id"], "af_post": y1, "af_post_any": y2, "p_lr": P["main"]["lr"], "p_gbm": P["main"]["gbm"],
              "p_lr_no_troponin": P["no_troponin"]["lr"], "p_gbm_no_troponin": P["no_troponin"]["gbm"]}
             ).to_csv(HERE / "derived" / "predictions.csv", index=False)

# predictor distributions in the three data sets (missing fraction and median, or prevalence)
e = pd.read_csv(ROOT / "derived" / "cohort.csv")
e = e[e["included"] == 1].copy()
e["surg_group"] = e["surg_group"].replace({"transplant": "general", "other": "general"})
e = R.harmonise(e)
sets = {"Seoul": e[e["hospital"] == "Seoul"], "Mokdong": e[e["hospital"] == "Mokdong"], "MIMIC-IV": c}
rows = []
raw_num = [x.replace("log_", "") if x.startswith("log_") else x for x in R.NUM]
for col in raw_num:
    row = {"predictor": col, "type": "median (missing %)"}
    for k, d in sets.items():
        row[k] = f"{d[col].median():.2f} ({100 * d[col].isna().mean():.0f})"
    rows.append(row)
for col in R.BIN + R.CAT + ["af_post"]:
    row = {"predictor": col, "type": "%"}
    for k, d in sets.items():
        row[k] = f"{100 * d[col].mean():.1f}"
    rows.append(row)
comp = pd.DataFrame(rows)
comp.to_csv(HERE / "results" / "predictor_comparison.csv", index=False, encoding="utf-8-sig")


def line(name, r):
    if "auroc" not in r:
        print(f"  {name:32} n={r['n']} events={r['events']}  ({r['note']})")
        return
    print(f"  {name:32} n={r['n']} events={r['events']} AUROC {r['auroc'][0]:.3f} ({r['auroc'][1]:.3f}-{r['auroc'][2]:.3f}) "
          f"AUPRC {r['auprc'][0]:.3f} Brier {r['brier'][0]:.3f} CITL {r['citl'][0]:.2f} slope {r['slope'][0]:.2f} O:E {r['oe'][0]:.2f}")


for mn in ("lr", "gbm"):
    print(mn.upper())
    for k, r in M[mn]["primary"].items():
        line(k, r)
    for k in ("secondary_outcome", "no_troponin", "prior_admission_comorbidities"):
        line(k, M[mn][k])
    rc = M[mn]["recalibrated_in_mimic"]
    print(f"  recalibration: intercept {rc['intercept']:.2f} slope {rc['slope']:.2f} Brier {rc['brier_before']:.4f} -> {rc['brier_after']:.4f}")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(comp.to_string(index=False))
