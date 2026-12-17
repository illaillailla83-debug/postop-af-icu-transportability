"""MIMIC-IV cohort, outcome and reduced-model predictors (one row per patient).

Follows mimic/사전계획서_외부검증.md (fixed 2026-12-01). Definitions mirror analysis/01_build_cohort.py and
analysis/01b_added_predictors.py; day 0 is the calendar day of intensive care unit admission.
Prints aggregates only. The large tables are filtered once and cached in mimic/derived/_*.pkl.

Outputs: mimic/derived/cohort.csv, mimic/results/flow.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from or_procedure_rule import is_or_procedure  # noqa: E402

H, I = HERE / "mimic-iv-3.1" / "hosp", HERE / "mimic-iv-3.1" / "icu"
DER, RES = HERE / "derived", HERE / "results"
DER.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
flow = {}

# ---------------------------------------------------------------- cohort
SURG = ["CSURG", "VSURG", "TSURG", "NSURG", "SURG", "ORTHO", "TRAUM", "PSURG", "GU", "GYN", "ENT"]
icu = pd.read_csv(I / "icustays.csv.gz", parse_dates=["intime", "outtime"])
flow["icu_stays"] = int(len(icu))
svc = pd.read_csv(H / "services.csv.gz", parse_dates=["transfertime"])
m = icu[["stay_id", "hadm_id", "intime"]].merge(svc[["hadm_id", "transfertime", "curr_service"]], on="hadm_id")
m = m[m["transfertime"] <= m["intime"]].sort_values("transfertime").groupby("stay_id").tail(1)
icu["service"] = icu["stay_id"].map(m.set_index("stay_id")["curr_service"])
flow["icu_stays_service_known"] = int(icu["service"].notna().sum())
icu["day0"] = icu["intime"].dt.normalize()
s = icu[icu["service"].isin(SURG)].copy()
flow["surgical_service"] = int(len(s))

pr = pd.read_csv(H / "procedures_icd.csv.gz", dtype={"icd_code": str, "icd_version": str}, parse_dates=["chartdate"])
pr = pr[[is_or_procedure(c, v) for c, v in zip(pr["icd_code"], pr["icd_version"])]]
j = s[["stay_id", "hadm_id", "day0"]].merge(pr[["hadm_id", "chartdate"]], on="hadm_id")
gap = (j["day0"] - j["chartdate"]).dt.days
s = s[s["stay_id"].isin(set(j.loc[gap.isin([0, 1]), "stay_id"]))]
flow["with_or_procedure"] = int(len(s))

pt = pd.read_csv(H / "patients.csv.gz").set_index("subject_id")
s["age"] = s["subject_id"].map(pt["anchor_age"]) + s["intime"].dt.year - s["subject_id"].map(pt["anchor_year"])
s = s[s["age"] >= 18]
flow["adult"] = int(len(s))
c = s.sort_values("intime").drop_duplicates("subject_id").reset_index(drop=True)
flow["first_stay_per_patient"] = int(len(c))
c["female"] = (c["subject_id"].map(pt["gender"]) == "F").astype(int)
adm = pd.read_csv(H / "admissions.csv.gz", parse_dates=["admittime"])
a = adm.set_index("hadm_id")
c["emergency"] = c["hadm_id"].map(a["admission_type"]).isin(["EW EMER.", "DIRECT EMER.", "URGENT"]).astype(int)
c["er_admission"] = (c["hadm_id"].map(a["admission_location"]) == "EMERGENCY ROOM").astype(int)
c["surg_group"] = c["service"].map({"CSURG": "cardiac", "VSURG": "aortic_vascular", "TSURG": "thoracic", "NSURG": "neurosurgery",
                                    "ORTHO": "orthopaedic"}).fillna("general")
c["surg_cardiac"] = c["surg_group"].isin(["cardiac", "aortic_vascular"]).astype(int)
day0 = c.set_index("subject_id")["day0"]
ids = set(day0.index)


def kday(df, col):
    return (pd.to_datetime(df[col], errors="coerce").dt.normalize() - df["subject_id"].map(day0)).dt.days


def has(subjects):
    return c["subject_id"].isin(set(subjects)).astype(int)


# ---------------------------------------------------------------- comorbidities (index and earlier admissions)
dx = pd.read_csv(H / "diagnoses_icd.csv.gz", dtype={"icd_code": str, "icd_version": str})
dx = dx[dx["subject_id"].isin(ids)].merge(adm[["hadm_id", "admittime"]], on="hadm_id")
idx_admit = c.set_index("subject_id")["hadm_id"].map(a["admittime"])
dx["prior"] = dx["admittime"] < dx["subject_id"].map(idx_admit)
dx = dx[dx["prior"] | (dx["hadm_id"] == dx["subject_id"].map(c.set_index("subject_id")["hadm_id"]))]
DX10 = {"hypertension": r"^I1[0-5]", "diabetes": r"^E0[89]|^E1[0-3]", "heart_failure": r"^I50",
        "ischaemic_heart_disease": r"^I2[0-5]", "valvular_disease": r"^I0[5-8]|^I3[4-9]",
        "cerebrovascular_disease": r"^I6|^G45", "copd": r"^J4[34]", "ckd": r"^N18", "thyroid_disease": r"^E0[0-7]",
        "dx_af": r"^I48"}
DX9 = {"hypertension": r"^40[1-5]", "diabetes": r"^250", "heart_failure": r"^428", "ischaemic_heart_disease": r"^41[0-4]",
       "valvular_disease": r"^39[4-7]|^424", "cerebrovascular_disease": r"^43[0-8]", "copd": r"^492|^496|^4912",
       "ckd": r"^585", "thyroid_disease": r"^24[0-6]", "dx_af": r"^42731"}
v10 = dx["icd_version"] == "10"
for col in DX10:
    hit = (v10 & dx["icd_code"].str.contains(DX10[col])) | (~v10 & dx["icd_code"].str.contains(DX9[col]))
    c[f"{col}_prior"] = has(dx.loc[hit & dx["prior"], "subject_id"])
    if col != "dx_af":
        c[col] = has(dx.loc[hit, "subject_id"])
c["prior_admission"] = has(dx.loc[dx["prior"], "subject_id"])

# ---------------------------------------------------------------- ECG: outcome, baseline AF, baseline findings
AF = r"atrial fibr?il"
NEG = r"(?:\bno\b|\bnot\b|without|rule out|r/o|history of|previous|resolved)[^\n\r]{0,40}atrial fibr?il"
rep = [f"report_{i}" for i in range(18)]
ecg = pd.read_csv(HERE / "mimic-iv-ecg-1.0" / "machine_measurements.csv", dtype=str, usecols=["subject_id", "ecg_time"] + rep)
ecg["subject_id"] = ecg["subject_id"].astype(int)
ecg = ecg[ecg["subject_id"].isin(ids)].reset_index(drop=True)
ecg["k"] = kday(ecg, "ecg_time")
af = pd.Series(False, index=ecg.index)
af_ref = pd.Series(False, index=ecg.index)
for r in rep:
    low = ecg[r].fillna("").str.lower()
    hit = low.str.contains(AF)
    af |= hit
    af_ref |= hit & ~low.str.contains(NEG)
flow["ecg_af_statements"] = int(af.sum())
flow["ecg_af_statements_negated_only"] = int((af & ~af_ref).sum())
c["ecg_af_pre"] = has(ecg.loc[af_ref & (ecg["k"] <= 0), "subject_id"])
post = ecg["k"].between(1, 30)
c["ecg_post"] = has(ecg.loc[post, "subject_id"])
c["af_post"] = has(ecg.loc[post & af_ref, "subject_id"])
c["af_day"] = c["subject_id"].map(ecg.loc[post & af_ref].groupby("subject_id")["k"].min())
base = ecg[ecg["k"].between(-90, 0)].copy()
base = base[base["k"] == base.groupby("subject_id")["k"].transform("max")]
base["txt"] = base[rep].fillna("").agg("\n".join, axis=1)
btxt = base.groupby("subject_id")["txt"].agg("\n".join).str.lower()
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
c["ecg_pre"] = c["subject_id"].isin(btxt.index).astype(int)
for col, pat in ECG.items():
    c[col] = c["subject_id"].map(btxt.str.contains(pat)).fillna(False).astype(int)
# Post hoc (section 9 of the pre-specification): the same findings with patterns that fit the MIMIC-IV-ECG wording.
# Written from statement-level counts only; stored in separate columns (ecgm_*) so the pre-specified ones are unchanged.
ECG_MIMIC = {
    "ecg_sinus_tachycardia": r"sinus tachycardia", "ecg_sinus_bradycardia": r"sinus bradycardia",
    "ecg_pac": r"premature atrial|premature supraventricular|atrial premature|supraventricular premature|\bpacs?\b",
    "ecg_pvc": r"premature ventricular|ventricular premature|\bpvcs?\b",
    "ecg_la_abnormality": r"left atrial (?:enlargement|abnormality)|\blae\b|biatrial (?:enlargement|abnormality)",
    "ecg_lvh": r"left ventricular hypertrophy|\blvh\b",
    "ecg_rbbb": r"(?<!incomplete )right bundle branch block|(?<!incomplete )\brbbb\b",
    "ecg_lbbb": r"left bundle branch block|\blbbb\b", "ecg_av_block": r"a-?v block",
    "ecg_long_qt": r"prolonged qt|long qt",
    "ecg_st_t": r"st[- ]t (?:wave )?(?:change|abnormal)|st (?:&|and) t wave abnormal|t wave (?:change|abnormal)|st (?:change|abnormal)|ischemia",
    "ecg_infarct": r"infarct", "ecg_low_voltage": r"low voltage|low qrs voltage", "ecg_paced": r"paced|pacing|pacemaker",
    "ecg_flutter": r"atrial flutter",
}
for col, pat in ECG_MIMIC.items():
    c[col.replace("ecg_", "ecgm_")] = c["subject_id"].map(btxt.str.contains(pat)).fillna(False).astype(int)
c["anchor_year_group"] = c["subject_id"].map(pt["anchor_year_group"])

# ---------------------------------------------------------------- chartevents: vital signs, body size, charted rhythm
VIT = {220045: "PR", 220050: "SBP", 220179: "SBP", 220051: "DBP", 220180: "DBP", 220210: "RR", 223762: "BT", 223761: "BTF",
       220277: "SpO2", 226512: "WT", 226730: "HT", 226707: "HTIN"}
cache = DER / "_chart.pkl"
if cache.exists():
    ch_all = pd.read_pickle(cache)
else:
    parts, want = [], set(VIT) | {220048}
    for ch in pd.read_csv(I / "chartevents.csv.gz", usecols=["subject_id", "charttime", "itemid", "value", "valuenum"],
                          dtype={"value": str}, chunksize=5_000_000):
        ch = ch[ch["itemid"].isin(want) & ch["subject_id"].isin(ids)]
        ch = ch.assign(k=kday(ch, "charttime"))
        body = ch["itemid"].isin([226512, 226730, 226707]) & (ch["k"] <= 0)
        rhythm = (ch["itemid"] == 220048) & ch["k"].between(0, 30)
        parts.append(ch[body | rhythm | ((ch["k"] == 0) & (ch["itemid"] != 220048))])
    ch_all = pd.concat(parts)
    ch_all.to_pickle(cache)
flow["chart_rows_kept"] = int(len(ch_all))
rh = ch_all[ch_all["itemid"] == 220048]
rh_af = rh["value"].fillna("").str.contains(AF, case=False)
flow["rhythm_values_counted_as_af"] = {k: int(v) for k, v in rh.loc[rh_af, "value"].value_counts().items()}
c["rhythm_af_day0"] = has(rh.loc[rh_af & (rh["k"] == 0), "subject_id"])
c["rhythm_af_post"] = has(rh.loc[rh_af & rh["k"].between(1, 30), "subject_id"])
c["rhythm_post"] = has(rh.loc[rh["k"].between(1, 30), "subject_id"])

v = ch_all[ch_all["itemid"] != 220048].copy()
v["item"] = v["itemid"].map(VIT)
v["v"] = pd.to_numeric(v["valuenum"], errors="coerce")
f = v["item"] == "BTF"
v.loc[f, "v"] = (v.loc[f, "v"] - 32) / 1.8
v.loc[f, "item"] = "BT"
f = v["item"] == "HTIN"
v.loc[f, "v"] = v.loc[f, "v"] * 2.54
v.loc[f, "item"] = "HT"
RANGE = {"SBP": (40, 300), "DBP": (20, 200), "PR": (20, 250), "RR": (4, 70), "BT": (30, 43), "SpO2": (50, 100),
         "WT": (25, 300), "HT": (120, 220)}
v = v[(v["v"] >= v["item"].map(lambda n: RANGE[n][0])) & (v["v"] <= v["item"].map(lambda n: RANGE[n][1]))]
is_body = v["item"].isin(["WT", "HT"])
g = v[~is_body & (v["k"] == 0)].groupby(["subject_id", "item"])["v"].agg(["min", "max", "mean"])


def vit(item, stat):
    return c["subject_id"].map(g.xs(item, level="item")[stat])


c["hr_max"], c["hr_mean"] = vit("PR", "max"), vit("PR", "mean").round(1)
c["sbp_min"], c["sbp_mean"] = vit("SBP", "min"), vit("SBP", "mean").round(1)
c["dbp_mean"] = vit("DBP", "mean").round(1)
c["rr_max"], c["temp_max"], c["spo2_min"] = vit("RR", "max"), vit("BT", "max").round(1), vit("SpO2", "min")
c["vitals_day0"] = has(v.loc[~is_body & (v["k"] == 0), "subject_id"])
b = v[is_body].sort_values(["k", "charttime"])
w = b[(b["item"] == "WT") & (b["k"] >= -90)].groupby("subject_id")["v"].last()
h = b[b["item"] == "HT"].groupby("subject_id")["v"].last()
c["weight"], c["height"] = c["subject_id"].map(w), c["subject_id"].map(h)
c["bmi"] = (c["weight"] / (c["height"] / 100) ** 2).round(1)
c.loc[~c["bmi"].between(10, 70), "bmi"] = np.nan
flow["bmi_from_chart"] = int(c["bmi"].notna().sum())

# body mass index from the outpatient record when the chart gives none (-90..0)
omr = pd.read_csv(H / "omr.csv.gz", dtype={"result_value": str})
omr = omr[omr["subject_id"].isin(ids)].copy()
omr["k"] = kday(omr, "chartdate")
omr["v"] = pd.to_numeric(omr["result_value"], errors="coerce")
omr = omr[(omr["k"] <= 0) & omr["v"].notna()].sort_values(["k", "seq_num"])
recent = omr[omr["k"] >= -90]
o_bmi = recent[recent["result_name"].isin(["BMI (kg/m2)", "BMI"])].groupby("subject_id")["v"].last()
o_w = recent[recent["result_name"] == "Weight (Lbs)"].groupby("subject_id")["v"].last() * 0.45359237
o_h = omr[omr["result_name"] == "Height (Inches)"].groupby("subject_id")["v"].last() * 2.54
o_w, o_h = o_w[o_w.between(25, 300)], o_h[o_h.between(120, 220)]
alt = c["subject_id"].map(o_bmi)
alt = alt.where(alt.between(10, 70))
alt2 = (c["weight"].fillna(c["subject_id"].map(o_w)) / (c["height"].fillna(c["subject_id"].map(o_h)) / 100) ** 2).round(1)
alt2 = alt2.where(alt2.between(10, 70))
c["bmi"] = c["bmi"].fillna(alt2).fillna(alt)
flow["bmi_total"] = int(c["bmi"].notna().sum())

# ---------------------------------------------------------------- vasoactive infusion (-2..0)
cache = DER / "_vaso.pkl"
if cache.exists():
    vaso = pd.read_pickle(cache)
else:
    parts, want = [], {221906, 221289, 229617, 221662, 221653, 221749, 229630, 229631, 229632, 222315}
    for ch in pd.read_csv(I / "inputevents.csv.gz", usecols=["subject_id", "starttime", "itemid"], chunksize=3_000_000):
        ch = ch[ch["itemid"].isin(want) & ch["subject_id"].isin(ids)]
        parts.append(ch.assign(k=kday(ch, "starttime")))
    vaso = pd.concat(parts)
    vaso.to_pickle(cache)
c["vasoactive_day0"] = has(vaso.loc[vaso["k"].between(-2, 0), "subject_id"])

# ---------------------------------------------------------------- laboratory values (latest, -90..0)
LAB = {50912: "creatinine", 51006: "bun", 51222: "haemoglobin", 51301: "wbc", 51265: "platelet", 50983: "sodium",
       50971: "potassium", 50960: "magnesium", 50862: "albumin", 50963: "nt_probnp", 50993: "tsh", 51003: "troponin_t"}
cache = DER / "_lab.pkl"
if cache.exists():
    lab = pd.read_pickle(cache)
else:
    parts = []
    for ch in pd.read_csv(H / "labevents.csv.gz", usecols=["subject_id", "itemid", "charttime", "value", "valuenum", "comments"],
                          dtype={"value": str, "comments": str}, chunksize=5_000_000):
        ch = ch[ch["itemid"].isin(LAB) & ch["subject_id"].isin(ids)]
        ch = ch.assign(k=kday(ch, "charttime"))
        parts.append(ch[ch["k"].between(-90, 0)])
    lab = pd.concat(parts)
    lab.to_pickle(cache)
lab["lab"] = lab["itemid"].map(LAB)
lab["v"] = pd.to_numeric(lab["valuenum"], errors="coerce")
# troponin T below the reporting limit is stored as text ("<0.01"); the pre-specified floor is 0.01 ng/mL
txt = (lab["value"].fillna("") + " " + lab["comments"].fillna("")).str.lower()
below = (lab["lab"] == "troponin_t") & lab["v"].isna() & txt.str.contains(r"<\s*0?\.01|less than\s*0?\.01")
flow["troponin_rows"] = int((lab["lab"] == "troponin_t").sum())
flow["troponin_rows_below_limit_text"] = int(below.sum())
flow["troponin_rows_unusable"] = int(((lab["lab"] == "troponin_t") & lab["v"].isna() & ~below).sum())
lab.loc[below, "v"] = 0.01
lab = lab[lab["v"].notna() & (lab["v"] > 0)]
last = lab.sort_values(["k", "charttime"]).groupby(["subject_id", "lab"])["v"].last().unstack()
for col in LAB.values():
    c[col] = c["subject_id"].map(last[col])

# ---------------------------------------------------------------- baseline echocardiography (TTE, -365..0, nearest)
WM = ["wm_ant_apex", "wm_ant_base", "wm_ant_lat_base", "wm_ant_lat_mid", "wm_ant_mid", "wm_ant_sept_base", "wm_ant_sept_mid",
      "wm_apical_cap", "wm_inf_apex", "wm_inf_base", "wm_inf_lat_base", "wm_inf_lat_mid", "wm_inf_mid", "wm_inf_sept_base",
      "wm_inf_sept_mid", "wm_lat_apex", "wm_sept_apex"]
NEED = ["lvef", "biplane_lvef", "lvedd", "la_dimen", "mean_E_to_eprime", "mitral_regurg"] + WM
cache = DER / "_echo.pkl"
if cache.exists():
    e = pd.read_pickle(cache)
else:
    parts = []
    for ch in pd.read_csv(HERE / "mimic-iv-echo-1.0.1" / "structured-measurement.csv.gz", dtype=str, chunksize=2_000_000,
                          usecols=["subject_id", "measurement_id", "measurement_datetime", "test_type", "measurement", "result"]):
        ch["subject_id"] = ch["subject_id"].astype(int)
        parts.append(ch[(ch["test_type"] == "tte") & ch["subject_id"].isin(ids)])
    e = pd.concat(parts)
    e.to_pickle(cache)
e["k"] = kday(e, "measurement_datetime")
st = e.drop_duplicates("measurement_id")[["subject_id", "measurement_id", "measurement_datetime", "k"]]
st = st[st["k"].between(-365, 0)].sort_values(["k", "measurement_datetime"]).groupby("subject_id").tail(1)
e = e[e["measurement_id"].isin(set(st["measurement_id"])) & e["measurement"].isin(NEED) & e["result"].notna()]
wide = e.drop_duplicates(["subject_id", "measurement"]).pivot(index="subject_id", columns="measurement", values="result")
wide = wide.reindex(columns=NEED)
num = wide[["lvef", "biplane_lvef", "lvedd", "la_dimen", "mean_E_to_eprime"]].apply(pd.to_numeric, errors="coerce")
c["echo_pre"] = c["subject_id"].isin(set(st["subject_id"])).astype(int)
lvef = c["subject_id"].map(num["lvef"].fillna(num["biplane_lvef"]))
c["echo_pre_lvef"] = lvef.where(lvef.between(10, 90))
c["echo_pre_lvedd"] = (c["subject_id"].map(num["lvedd"]) * 10).round(1)          # cm -> mm
c["echo_pre_la_ap"] = (c["subject_id"].map(num["la_dimen"]) * 10).round(1)
c["echo_pre_e_over_e"] = c["subject_id"].map(num["mean_E_to_eprime"]).round(2)
rwma = wide[WM].isin(["Hypokinetic", "Akinetic", "Dyskinetic"]).any(axis=1)
c["echo_pre_rwma_yes"] = c["subject_id"].map(rwma).fillna(False).astype(int)
# moderate or worse; "Mild-moderate" is included because the rule used in the development data matches the word "moderate"
mr = wide["mitral_regurg"].isin(["Mild-moderate (1-2+)", "Mod [2+]", "Moderate-severe (3+)", "Severe (4+)"])
c["echo_pre_mr_mod"] = c["subject_id"].map(mr).fillna(False).astype(int)

# ---------------------------------------------------------------- exclusions
remaining = pd.Series(True, index=c.index)
for name, col in (("excl_dx_af_prior_admission", c["dx_af_prior"] == 1), ("excl_ecg_af_pre", c["ecg_af_pre"] == 1),
                  ("excl_rhythm_af_day0", c["rhythm_af_day0"] == 1)):
    flow[name] = int((remaining & col).sum())
    remaining &= ~col
c["included"] = remaining.astype(int)
c["af_post_any"] = ((c["af_post"] == 1) | (c["rhythm_af_post"] == 1)).astype(int)
inc = c[c["included"] == 1]
flow["included"] = int(len(inc))
flow["af_post"] = int(inc["af_post"].sum())
flow["af_post_any"] = int(inc["af_post_any"].sum())
flow["ecg_post"] = int(inc["ecg_post"].sum())
flow["rhythm_post"] = int(inc["rhythm_post"].sum())
flow["surg_group"] = {k: int(n) for k, n in inc["surg_group"].value_counts().items()}
flow["service"] = {k: int(n) for k, n in inc["service"].value_counts().items()}

assert c["subject_id"].is_unique
c.drop(columns=["intime", "outtime"]).to_csv(DER / "cohort.csv", index=False)
(RES / "flow.json").write_text(json.dumps(flow, indent=2), encoding="utf-8")
print(json.dumps(flow, indent=2))
num_cols = ["age", "bmi", "hr_max", "sbp_min", "rr_max", "temp_max", "spo2_min", "creatinine", "bun", "haemoglobin", "wbc",
            "platelet", "sodium", "potassium", "magnesium", "albumin", "troponin_t", "nt_probnp", "tsh", "echo_pre_lvef",
            "echo_pre_lvedd", "echo_pre_la_ap", "echo_pre_e_over_e"]
print(pd.DataFrame({"missing": inc[num_cols].isna().mean().round(3), "median": inc[num_cols].median().round(2)}).to_string())
bin_cols = ["female", "emergency", "er_admission", "vasoactive_day0", "hypertension", "diabetes", "heart_failure",
            "ischaemic_heart_disease", "valvular_disease", "cerebrovascular_disease", "copd", "ckd", "thyroid_disease",
            "prior_admission", "ecg_pre", "echo_pre", "echo_pre_rwma_yes", "echo_pre_mr_mod", "vitals_day0", "af_post",
            "af_post_any", "ecg_post"]
print(inc[bin_cols].mean().round(3).to_string())
