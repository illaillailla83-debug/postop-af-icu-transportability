"""Add the predictors obtained in the second HRS extract (2026-11-12) to derived/cohort.csv.

  vital signs        : dt_175[1-8]_임상관찰_*.csv, measurements on the calendar day of surgery (k = 0)
  laboratory values  : dt_1750_검사_*.csv, latest value in -90 <= k <= 0
  body size          : weight (latest, -90..0), height (latest, any time up to day 0), BMI
  admission history  : dt_1743_과거력_*.csv (nursing admission history, k <= 0)
  smoking            : dt_1743_흡연력_*.csv (latest record, k <= 0)

It also adds one exclusion: atrial fibrillation written in the free-text admission history on or before day 0.
Run after 01_build_cohort.py. Re-running gives the same result (01 rewrites cohort.csv first in run_all.py;
run on its own, this script drops the columns it owns before adding them again).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER, RES = ROOT / "derived", ROOT / "results"


def raw(name):
    hits = sorted(ROOT.glob(name))
    if not hits:
        raise SystemExit(f"missing raw file: {name}")
    return hits


def pkey(s):
    return s.str.split("-").str[0]


c = pd.read_csv(DER / "cohort.csv", dtype={"p": str}, parse_dates=["index_date"])
OWN = ["hr_max", "hr_mean", "sbp_min", "sbp_mean", "dbp_mean", "rr_max", "temp_max", "spo2_min", "vitals_day0",
       "weight", "height", "bmi", "creatinine", "egfr", "bun", "haemoglobin", "wbc", "platelet", "sodium", "albumin",
       "lactate", "hx_recorded", "hx_heart_disease", "hx_lung_disease", "hx_cancer", "hx_af_text", "smoker",
       "smoking_recorded", "excl_history_af"]
c = c.drop(columns=[x for x in OWN if x in c.columns])
for col in ("hypertension", "diabetes", "cerebrovascular_disease", "ckd", "thyroid_disease"):
    if f"{col}_code" in c.columns:            # restore the diagnosis-code-only version before recombining
        c[col] = c[f"{col}_code"]
idx = c.set_index("p")["index_date"]
ids = set(c["p"])

# ---------------------------------------------------------------- vital signs and body size
RANGE = {"SBP": (40, 300), "DBP": (20, 200), "PR": (20, 250), "RR": (4, 70), "BT": (30, 43), "SpO2": (50, 100),
         "몸무게": (25, 300), "키": (120, 220)}
day0, body = [], []
n_rows = 0
for f in raw("dt_175[1-8]_임상관찰_*.csv"):
    for ch in pd.read_csv(f, dtype=str, usecols=["환자식별자", "측정일자", "측정일시", "항목명", "측정값(숫자)"], chunksize=1_000_000):
        n_rows += len(ch)
        ch["p"] = pkey(ch["환자식별자"])
        ch["k"] = (pd.to_datetime(ch["측정일자"], errors="coerce") - ch["p"].map(idx)).dt.days
        ch = ch[ch["k"] <= 0]
        ch["v"] = pd.to_numeric(ch["측정값(숫자)"], errors="coerce")
        lo = ch["항목명"].map(lambda n: RANGE.get(n, (np.nan, np.nan))[0])
        hi = ch["항목명"].map(lambda n: RANGE.get(n, (np.nan, np.nan))[1])
        ch = ch[(ch["v"] >= lo) & (ch["v"] <= hi)]
        is_body = ch["항목명"].isin(["몸무게", "키"])
        body.append(ch.loc[is_body, ["p", "k", "측정일시", "항목명", "v"]])
        day0.append(ch.loc[~is_body & (ch["k"] == 0), ["p", "항목명", "v"]])
v0 = pd.concat(day0)
g = v0.groupby(["p", "항목명"])["v"].agg(["min", "max", "mean"])


def vit(item, stat):
    return c["p"].map(g.xs(item, level="항목명")[stat])


c["hr_max"], c["hr_mean"] = vit("PR", "max"), vit("PR", "mean").round(1)
c["sbp_min"], c["sbp_mean"] = vit("SBP", "min"), vit("SBP", "mean").round(1)
c["dbp_mean"] = vit("DBP", "mean").round(1)
c["rr_max"], c["temp_max"], c["spo2_min"] = vit("RR", "max"), vit("BT", "max"), vit("SpO2", "min")
c["vitals_day0"] = c["p"].isin(set(v0["p"])).astype(int)

b = pd.concat(body).sort_values(["k", "측정일시"])
w = b[(b["항목명"] == "몸무게") & (b["k"] >= -90)].groupby("p")["v"].last()
h = b[b["항목명"] == "키"].groupby("p")["v"].last()
c["weight"], c["height"] = c["p"].map(w), c["p"].map(h)
c["bmi"] = (c["weight"] / (c["height"] / 100) ** 2).round(1)
c.loc[~c["bmi"].between(10, 70), "bmi"] = np.nan

# ---------------------------------------------------------------- laboratory values (latest, -90..0)
LAB = {
    "creatinine": ["Creatinine"], "egfr": ["eGFR-CKD-EPI"], "bun": ["BUN", "Blood Urea Nitrogen"],
    "haemoglobin": ["Hemoglobin"], "wbc": ["WBC"], "platelet": ["Platelet"],
    "sodium": ["Na (sodium)", "Sodium"], "albumin": ["Albumin"], "lactate": ["Lactate (stat)"],
}
lab_of = {n: k for k, v in LAB.items() for n in v}
parts = []
for ch in pd.read_csv(raw("dt_1750_검사_*.csv")[0], dtype=str, chunksize=1_000_000,
                      usecols=["환자식별자", "시행일자", "검사명", "결과등록일시", "검사결과(숫자)"]):
    parts.append(ch[ch["검사명"].isin(lab_of)])
lab = pd.concat(parts)
lab["p"] = pkey(lab["환자식별자"])
lab["lab"] = lab["검사명"].map(lab_of)
lab["v"] = pd.to_numeric(lab["검사결과(숫자)"], errors="coerce")
lab["k"] = (pd.to_datetime(lab["시행일자"].str[:10], errors="coerce") - lab["p"].map(idx)).dt.days
lab["t"] = pd.to_datetime(lab["결과등록일시"], errors="coerce")
lab = lab[lab["k"].between(-90, 0) & lab["v"].notna() & (lab["v"] > 0)]
last = lab.sort_values(["k", "t"]).groupby(["p", "lab"])["v"].last().unstack()
for col in LAB:
    c[col] = c["p"].map(last[col])

# ---------------------------------------------------------------- nursing admission history (k <= 0)
# Code meanings are not supplied in the extract; they were inferred from overlap with diagnosis codes
# (see CLAUDE.md) and must be confirmed against the hospital form before submission.
hx = pd.read_csv(raw("dt_1743_과거력_*.csv")[0], dtype=str)
hx["p"] = pkey(hx["환자식별자"])
hx["k"] = (pd.to_datetime(hx["입력일자"], errors="coerce") - hx["p"].map(idx)).dt.days
hx = hx[hx["k"] <= 0]
hx["code"] = hx["병력코드"].fillna("").str.split("^").str[0]


def has(*codes):
    return c["p"].isin(set(hx.loc[hx["code"].isin(codes), "p"])).astype(int)


c["hx_recorded"] = c["p"].isin(set(hx["p"])).astype(int)
for col, code in {"hypertension": "31044", "diabetes": "31136", "cerebrovascular_disease": "33087", "ckd": "31873",
                  "thyroid_disease": "33089"}.items():
    c[f"{col}_code"] = c[col]                     # diagnosis code only (first analysis)
    c[col] = ((c[col] == 1) | (has(code) == 1)).astype(int)   # diagnosis code or admission history
c["hx_heart_disease"] = has("31440", "33086")
c["hx_lung_disease"] = has("31030")
c["hx_cancer"] = has("31462")
detail = hx["병력 상세내용"].fillna("")
af = detail.str.contains(r"a\.?\s?fib|atrial fib|심방\s?세동|\bAF\b|\bPAF\b", case=False, regex=True)
neg = detail.str.contains(r"(?:\bno\b|없|r/o|rule out)[^,;\n]{0,15}(?:a\.?\s?fib|atrial fib|심방\s?세동|\bAF\b)", case=False, regex=True)
c["hx_af_text"] = c["p"].isin(set(hx.loc[af & ~neg, "p"])).astype(int)

sm = pd.read_csv(raw("dt_1743_흡연력_*.csv")[0], dtype=str)
sm["p"] = pkey(sm["환자식별자"])
sm["k"] = (pd.to_datetime(sm["입력일자"], errors="coerce") - sm["p"].map(idx)).dt.days
sm = sm[sm["k"] <= 0].sort_values("k").groupby("p")["흡연상태"].last()
c["smoking_recorded"] = c["p"].isin(sm.index).astype(int)
c["smoker"] = (c["p"].map(sm) == "흡연").astype(int)

# ---------------------------------------------------------------- exclusions (history AF added as a fourth step)
c["excl_history_af"] = c["hx_af_text"] == 1
flow = json.loads((RES / "flow.json").read_text(encoding="utf-8"))
remaining = pd.Series(True, index=c.index)
for col in ["excl_age", "excl_followup", "excl_prior_af", "excl_history_af"]:
    flow[col] = int((remaining & c[col].astype(bool)).sum())
    remaining &= ~c[col].astype(bool)
c["included"] = remaining.astype(int)
inc = c[c["included"] == 1]
flow["included"] = int(len(inc))
for hname in ("Seoul", "Mokdong"):
    sub = inc[inc["hospital"] == hname]
    flow[hname] = {"n": int(len(sub)), "af_post": int(sub["af_post"].sum()), "ecg_post": int(sub["ecg_post"].sum())}
flow["history_af_negated_patients"] = int(c["p"].isin(set(hx.loc[af & neg, "p"])).sum())
flow["vital_rows_read"] = int(n_rows)

assert len(c) == 12881 and c["p"].is_unique
c.to_csv(DER / "cohort.csv", index=False)
(RES / "flow.json").write_text(json.dumps(flow, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(flow, indent=2, ensure_ascii=False))
new = ["hr_max", "sbp_min", "rr_max", "temp_max", "spo2_min", "bmi", "creatinine", "egfr", "bun", "haemoglobin", "wbc",
       "platelet", "sodium", "albumin", "lactate"]
print("missing by hospital:")
print(inc.groupby("hospital")[new].agg(lambda s: s.isna().mean()).round(3).T.to_string())
print("medians:")
print(inc.groupby("hospital")[new].median().round(1).T.to_string())
print(inc.groupby("hospital")[["hypertension", "hypertension_code", "diabetes", "diabetes_code", "ckd", "hx_heart_disease",
                               "hx_lung_disease", "hx_cancer", "hx_recorded", "smoker", "smoking_recorded", "vitals_day0"]].mean().round(3).T.to_string())
