"""Build the analysis cohort (one row per patient) from the raw HRS extracts.

Design: landmark at the end of the calendar day of surgery (day 0).
  predictors : information dated on or before day 0 (k <= 0)
  outcome    : atrial fibrillation on a 12-lead ECG on days 1-30 (1 <= k <= 30)
Covariates in FT467_result.csv are NOT used: their time windows include post-operative
records (see decisions.md), so comorbidities and drugs are re-derived here from the raw tables.

Inputs  (project root): af_dataset.csv, ecg_long.csv, dt_1743_*.csv
Outputs : derived/cohort.csv, results/flow.json
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "derived"
RES = ROOT / "results"
DER.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


def raw(name):
    hits = sorted(ROOT.glob(name))
    if not hits:
        raise SystemExit(f"missing raw file: {name}")
    return hits[0]


def pkey(s):
    return s.str.split("-").str[0]


# ---------------------------------------------------------------- index surgery
surg = pd.read_csv(raw("dt_1743_수술_시술_*.csv"), dtype=str)
surg = surg[(surg["수술후퇴실장소"] == "중환자실") & surg["수술/시술 시작일자"].notna()]
surg = surg.sort_values(["수술/시술 시작일자", "수술/시술 시작일시"]).drop_duplicates("환자식별자")
surg["p"] = pkey(surg["환자식별자"])
c = pd.DataFrame({"p": surg["p"].values})
c["hospital"] = surg["의료기관"].map({"서울병원": "Seoul", "목동병원": "Mokdong"}).values
c["index_date"] = pd.to_datetime(surg["수술/시술 시작일자"].str[:10]).values
start = pd.to_datetime(surg["수술/시술 시작일시"], errors="coerce")
end = pd.to_datetime(surg["수술/시술 종료일시"], errors="coerce")
dur = ((end - start).dt.total_seconds() / 60).values
c["op_minutes"] = np.where((dur > 0) & (dur < 24 * 60), dur, np.nan)
c["emergency"] = (surg["접수구분"] == "응급수술").astype(int).values
asa = pd.to_numeric(surg["ASA Score"], errors="coerce").clip(upper=5)
c["asa"] = asa.values
c["general_anaesthesia"] = (surg["마취종류/방법"] == "전신").astype(int).values
dept = surg["집도과"].fillna("")
name = surg["수술/시술명"].fillna("")


def group(d):
    if "대동맥혈관" in d:
        return "aortic_vascular"
    if d in ("심장혈관흉부외과(암센터)", "심장혈관흉부외과(폐센터)"):
        return "thoracic"
    if "심장혈관" in d:
        return "cardiac"
    if "신경외과" in d:
        return "neurosurgery"
    if "정형외과" in d:
        return "orthopaedic"
    if "장기이식" in d:
        return "transplant"
    if d.startswith("외과"):
        return "general"
    return "other"


c["surg_group"] = [group(d) for d in dept]
c["surg_cardiac"] = c["surg_group"].isin(["aortic_vascular", "cardiac"]).astype(int)
c["endovascular"] = name.str.contains(r"EVAR|TEVAR|embolization|endovascular", case=False).astype(int).values
visit_id = surg["내원식별자"].values
idx = c.set_index("p")["index_date"]

vis = pd.read_csv(raw("dt_1743_내원_*.csv"), dtype=str, usecols=["내원식별자", "내원최초도착경로"])
route = vis.drop_duplicates("내원식별자").set_index("내원식별자")["내원최초도착경로"]
c["er_admission"] = pd.Series(visit_id).map(route).fillna("").str.contains("응급실").astype(int).values

# ---------------------------------------------------------------- demographics
pt = pd.read_csv(raw("dt_1743_환자_*.csv"), dtype=str)
pt["p"] = pkey(pt["환자식별자"])
pt = pt.drop_duplicates("p").set_index("p")
birth = pd.to_datetime(c["p"].map(pt["생년월일"]), errors="coerce")
c["age"] = ((c["index_date"] - birth).dt.days / 365.25).round(1)
c["female"] = c["p"].map(pt["성별"]).map({"F": 1, "M": 0})

# ---------------------------------------------------------------- comorbidities (k <= 0)
dx = pd.read_csv(raw("dt_1743_진단_*.csv"), dtype=str, usecols=["환자식별자", "진단등록일자", "KCD9 진단코드"])
dx["p"] = pkey(dx["환자식별자"])
dx["k"] = (pd.to_datetime(dx["진단등록일자"], errors="coerce") - dx["p"].map(idx)).dt.days
dx = dx[dx["k"] <= 0]
code = dx["KCD9 진단코드"].fillna("")
DX = {
    "hypertension": r"^I1[0-5]", "diabetes": r"^E1[0-4]", "heart_failure": r"^I50",
    "ischaemic_heart_disease": r"^I2[0-5]", "valvular_disease": r"^I0[5-8]|^I3[4-9]",
    "cerebrovascular_disease": r"^I6|^G45", "copd": r"^J4[34]", "ckd": r"^N18",
    "thyroid_disease": r"^E0[0-7]", "dx_af": r"^I48",
}
for col, pat in DX.items():
    c[col] = c["p"].isin(set(dx.loc[code.str.contains(pat), "p"])).astype(int)

# ---------------------------------------------------------------- drugs
rx = pd.read_csv(raw("dt_1743_약품_*.csv"), dtype=str, usecols=["환자식별자", "투약시작일자", "ATC 코드"])
rx["p"] = pkey(rx["환자식별자"])
rx["k"] = (pd.to_datetime(rx["투약시작일자"], errors="coerce") - rx["p"].map(idx)).dt.days
atc = rx["ATC 코드"].fillna("")
pre = rx["k"].between(-90, -1)            # chronic drugs: strictly before the day of surgery
RX = {"beta_blocker": r"^C07", "amiodarone": r"^C01BD01", "digoxin": r"^C01AA05", "diltiazem": r"^C08DB01"}
for col, pat in RX.items():
    c[col] = c["p"].isin(set(rx.loc[pre & atc.str.contains(pat), "p"])).astype(int)
vaso = atc.str.contains(r"^C01CA|^H01BA01") & rx["k"].between(-2, 0)
c["vasoactive_day0"] = c["p"].isin(set(rx.loc[vaso, "p"])).astype(int)

# ---------------------------------------------------------------- laboratory values (latest, -90..0)
LAB = {
    "potassium": ["K (potassium)", "Potassium", "Potassium, arterial (RP500)", "Potassium, arterial (NOVA)",
                  "Potasium (i-STAT)", "Potassium, vein (RP500)", "Potassium, vein (NOVA)"],
    "magnesium": ["Magnesium"],
    "troponin_t": ["High-sensitivity troponin T (stat)"],
    "nt_probnp": ["NT-proBNP (stat)", "NT-ProBNP (stat)"],
    "tsh": ["Thyroid-stimulating hormone (TSH)", "TSH"],
}
lab_of = {n: k for k, v in LAB.items() for n in v}
parts = []
cols = ["환자식별자", "시행일자", "검사명", "검사유형", "결과등록일시", "검사결과(숫자)"]
for ch in pd.read_csv(raw("dt_1743_검사_*.csv"), dtype=str, usecols=cols, chunksize=500_000):
    ch = ch[(ch["검사유형"] == "진단검사") & ch["검사명"].isin(lab_of)]
    parts.append(ch)
lab = pd.concat(parts)
lab["p"] = pkey(lab["환자식별자"])
lab["lab"] = lab["검사명"].map(lab_of)
lab["v"] = pd.to_numeric(lab["검사결과(숫자)"], errors="coerce")
lab["k"] = (pd.to_datetime(lab["시행일자"].str[:10], errors="coerce") - lab["p"].map(idx)).dt.days
lab["t"] = pd.to_datetime(lab["결과등록일시"], errors="coerce")
lab = lab[lab["k"].between(-90, 0) & lab["v"].notna() & (lab["v"] > 0)]
last = lab.sort_values(["k", "t"]).groupby(["p", "lab"])["v"].last().unstack()
for col in LAB:
    c[col] = c["p"].map(last[col]) if col in last else np.nan

# ---------------------------------------------------------------- ECG: outcome, baseline AF, baseline findings
ecg = pd.read_csv(ROOT / "ecg_long.csv", dtype=str, usecols=["p", "k", "txt"])
ecg["k"] = pd.to_numeric(ecg["k"], errors="coerce")
low = ecg["txt"].fillna("").str.lower()
ecg["af"] = low.str.contains(r"atrial fibr?il")
neg = low.str.contains(r"(?:\bno\b|\bnot\b|without|rule out|r/o|history of|previous|resolved)[^\n\r]{0,40}atrial fibr?il")
ecg["af_refined"] = ecg["af"] & ~neg
c["ecg_af_pre"] = c["p"].isin(set(ecg.loc[ecg["af_refined"] & (ecg["k"] <= 0), "p"])).astype(int)
post = ecg["k"].between(1, 30)
c["ecg_post"] = c["p"].isin(set(ecg.loc[post, "p"])).astype(int)
c["af_post"] = c["p"].isin(set(ecg.loc[post & ecg["af_refined"], "p"])).astype(int)
c["af_post_raw"] = c["p"].isin(set(ecg.loc[post & ecg["af"], "p"])).astype(int)
first = ecg.loc[post & ecg["af_refined"]].groupby("p")["k"].min()
c["af_day"] = c["p"].map(first)

base = ecg[ecg["k"].between(-90, 0)].copy()
base = base[base["k"] == base.groupby("p")["k"].transform("max")]
btxt = base.groupby("p")["txt"].agg(lambda s: "\n".join(s.fillna(""))).str.lower()
ECG = {
    "ecg_sinus_tachycardia": r"sinus tachycardia", "ecg_sinus_bradycardia": r"sinus bradycardia",
    "ecg_pac": r"premature atrial|premature supraventricular|atrial premature",
    "ecg_pvc": r"premature ventricular|ventricular premature",
    "ecg_la_abnormality": r"left atrial (?:enlargement|abnormality)",
    "ecg_lvh": r"left ventricular hypertrophy|\blvh\b", "ecg_rbbb": r"(?<!incomplete )right bundle branch block",
    "ecg_lbbb": r"left bundle branch block", "ecg_av_block": r"av block",
    "ecg_long_qt": r"prolonged qt", "ecg_st_t": r"st (?:&|and) t wave abnormality|t wave abnormality|st abnormality|ischemia",
    "ecg_infarct": r"infarct", "ecg_low_voltage": r"low voltage", "ecg_paced": r"paced",
    "ecg_flutter": r"atrial flutter",
}
c["ecg_pre"] = c["p"].isin(btxt.index).astype(int)
for col, pat in ECG.items():
    c[col] = c["p"].map(btxt.str.contains(pat)).fillna(False).astype(int)

# ---------------------------------------------------------------- echo, text and earlier labels
keep = ["p", "prioraf", "ecg_txt_pre", "echo_pre", "echo_pre_k", "echo_pre_lvef", "echo_pre_lvedd", "echo_pre_lvesd",
        "echo_pre_la_ap", "echo_pre_la_vol_index", "echo_pre_e_over_e", "echo_pre_rvsp", "echo_pre_rwma",
        "echo_pre_mr", "echo_txt_pre", "echo_post", "echo_post_lvef_min", "echo_txt_post", "echo_scmp_post",
        "new_af", "Outcome_27518_o_status", "Outcome_27662_o_status"]
a = pd.read_csv(ROOT / "af_dataset.csv", dtype=str, usecols=keep)
c = c.merge(a, on="p", how="left", validate="one_to_one")
for col in ["echo_pre_lvef", "echo_pre_lvedd", "echo_pre_lvesd", "echo_pre_la_ap", "echo_pre_la_vol_index",
            "echo_pre_e_over_e", "echo_pre_rvsp", "echo_post_lvef_min"]:
    c[col] = pd.to_numeric(c[col], errors="coerce")
c.loc[~c["echo_pre_lvef"].between(10, 90), "echo_pre_lvef"] = np.nan
c["echo_pre"] = (c["echo_pre"] == "1").astype(int)
c["echo_post"] = (c["echo_post"] == "1").astype(int)
c["echo_pre_rwma_yes"] = (c["echo_pre_rwma"] == "Yes").astype(int)
c["echo_pre_mr_mod"] = c["echo_pre_mr"].fillna("").str.contains(r"G\s?II|G\s?III|G\s?IV|moderate|severe", case=False).astype(int)

# ---------------------------------------------------------------- SCMP candidate (timing-safe comorbidities)
basis = np.where((c["echo_pre_lvef"] >= 50) & (c["echo_pre_rwma"] != "Yes"), "A",
                 np.where((c["echo_pre"] == 0) & (c["heart_failure"] == 0) & (c["ischaemic_heart_disease"] == 0), "B", ""))
low_ef = (c["echo_post_lvef_min"] < 50) | c["echo_txt_post"].fillna("").str.contains(r"global\s+(?:LV\s+)?hypokinesi", case=False)
c["scmp_basis"] = basis
c["scmp"] = ((basis != "") & low_ef & (c["surg_cardiac"] == 0)).astype(int)

# ---------------------------------------------------------------- exclusions
data_end = c["index_date"].max()  # last index surgery in the extract; need 30 days of follow-up after it
c["excl_age"] = (c["age"] < 18) | c["age"].isna()
c["excl_followup"] = c["index_date"] > data_end - pd.Timedelta(days=30)
c["excl_prior_af"] = (c["prioraf"] == "Y") | (c["dx_af"] == 1) | (c["ecg_af_pre"] == 1)
order = ["excl_age", "excl_followup", "excl_prior_af"]
flow = {"source": int(len(c))}
remaining = pd.Series(True, index=c.index)
for col in order:
    flow[col] = int((remaining & c[col]).sum())
    remaining &= ~c[col]
c["included"] = remaining.astype(int)
inc = c[c["included"] == 1]
flow["included"] = int(len(inc))
for h in ("Seoul", "Mokdong"):
    sub = inc[inc["hospital"] == h]
    flow[h] = {"n": int(len(sub)), "af_post": int(sub["af_post"].sum()), "ecg_post": int(sub["ecg_post"].sum())}
flow["data_end"] = str(data_end.date())
flow["af_statements_total"] = int(ecg["af"].sum())
flow["af_statements_negated"] = int((ecg["af"] & neg).sum())
flow["legacy_new_af_all"] = int((c["new_af"] == "1").sum())
flow["scmp_all"] = {k: int(v) for k, v in c[c["scmp"] == 1]["scmp_basis"].value_counts().items()}

assert len(c) == 12881 and c["p"].is_unique
c.drop(columns=["prioraf"]).to_csv(DER / "cohort.csv", index=False)
(RES / "flow.json").write_text(json.dumps(flow, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(flow, indent=2, ensure_ascii=False))
print(inc.groupby("hospital")[["age", "female", "emergency", "surg_cardiac", "af_post"]].mean().round(3))
print("missing:", inc[["asa", "op_minutes", "potassium", "magnesium", "troponin_t", "nt_probnp", "tsh", "echo_pre_lvef"]].isna().mean().round(3).to_dict())
