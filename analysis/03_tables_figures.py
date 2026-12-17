"""Tables (CSV), figures (TIFF 600 dpi + PDF) and the label-review sample.

Reads derived/cohort.csv, derived/predictions.csv, results/*.json|csv.
Writes results/table*.csv, submission/figures/*, derived/label_review.csv (contains report text; never shared).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.metrics import roc_curve

SEED = 20261111
ROOT = Path(__file__).resolve().parents[1]
DER, RES, FIG = ROOT / "derived", ROOT / "results", ROOT / "submission" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#666666"

c = pd.read_csv(DER / "cohort.csv", parse_dates=["index_date"])
inc = c[c["included"] == 1].copy()
M = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
flow = json.loads((RES / "flow.json").read_text(encoding="utf-8"))
pred = pd.read_csv(DER / "predictions.csv")
val = pred[pred["set"] == "validation"]

LABEL = {
    "age": "Age", "op_minutes": "Duration of surgery", "asa": "ASA physical status", "potassium": "Potassium",
    "magnesium": "Magnesium", "log_troponin_t": "High-sensitivity troponin T (log)", "log_nt_probnp": "NT-proBNP (log)",
    "log_tsh": "Thyroid-stimulating hormone (log)", "echo_pre_lvef": "LV ejection fraction", "echo_pre_lvedd": "LV end-diastolic dimension",
    "echo_pre_la_ap": "Left atrial dimension", "echo_pre_e_over_e": "E/e' ratio", "echo_pre_rvsp": "RV systolic pressure",
    "female": "Female sex", "emergency": "Emergency surgery", "general_anaesthesia": "General anaesthesia",
    "er_admission": "Admission via emergency department", "endovascular": "Endovascular procedure", "hypertension": "Hypertension",
    "diabetes": "Diabetes mellitus", "heart_failure": "Heart failure", "ischaemic_heart_disease": "Ischaemic heart disease",
    "valvular_disease": "Valvular heart disease", "cerebrovascular_disease": "Cerebrovascular disease", "copd": "COPD",
    "ckd": "Chronic kidney disease", "thyroid_disease": "Thyroid disease", "beta_blocker": "Beta-blocker",
    "amiodarone": "Amiodarone", "digoxin": "Digoxin", "diltiazem": "Diltiazem", "vasoactive_day0": "Vasoactive drug by day 0",
    "ecg_pre": "Baseline ECG available", "ecg_sinus_tachycardia": "ECG: sinus tachycardia", "ecg_sinus_bradycardia": "ECG: sinus bradycardia",
    "ecg_pac": "ECG: premature atrial complexes", "ecg_pvc": "ECG: premature ventricular complexes",
    "ecg_la_abnormality": "ECG: left atrial abnormality", "ecg_lvh": "ECG: LV hypertrophy", "ecg_rbbb": "ECG: right bundle branch block",
    "ecg_lbbb": "ECG: left bundle branch block", "ecg_av_block": "ECG: atrioventricular block", "ecg_long_qt": "ECG: prolonged QT",
    "ecg_st_t": "ECG: ST-T abnormality", "ecg_infarct": "ECG: infarct pattern", "ecg_low_voltage": "ECG: low voltage",
    "ecg_paced": "ECG: paced rhythm", "ecg_flutter": "ECG: atrial flutter", "echo_pre": "Baseline echocardiogram available",
    "echo_pre_rwma_yes": "Regional wall motion abnormality", "echo_pre_mr_mod": "Mitral regurgitation, moderate or greater",
    "grp_aortic_vascular": "Aortic or vascular surgery", "grp_cardiac": "Cardiac surgery", "grp_thoracic": "Thoracic surgery",
    "grp_neurosurgery": "Neurosurgery", "grp_orthopaedic": "Orthopaedic surgery", "grp_transplant": "Transplant surgery",
    "grp_general": "General surgery",
    "hr_max": "Highest heart rate, day 0", "hr_mean": "Mean heart rate, day 0", "sbp_min": "Lowest systolic pressure, day 0",
    "sbp_mean": "Mean systolic pressure, day 0", "dbp_mean": "Mean diastolic pressure, day 0",
    "rr_max": "Highest respiratory rate, day 0", "temp_max": "Highest temperature, day 0", "spo2_min": "Lowest SpO2, day 0",
    "bmi": "Body mass index", "creatinine": "Creatinine", "egfr": "Estimated GFR", "bun": "Urea nitrogen",
    "haemoglobin": "Haemoglobin", "wbc": "White cell count", "platelet": "Platelet count", "sodium": "Sodium", "albumin": "Albumin",
    "hx_recorded": "Admission history recorded", "hx_heart_disease": "History of heart disease",
    "hx_lung_disease": "History of lung disease", "hx_cancer": "History of cancer", "smoker": "Current smoker",
    "smoking_recorded": "Smoking status recorded",
}
(RES / "feature_labels.json").write_text(json.dumps(LABEL, indent=1), encoding="utf-8")


def save(fig, name):
    fig.savefig(FIG / f"{name}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Table 1
def npct(s):
    return f"{int(s.sum())} ({100 * s.mean():.1f})"


def med(s):
    s = s.dropna()
    return f"{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})" if len(s) else "-"


def table1(df, by, levels):
    rows = []

    def add(label, fn, col=None, kind=None):
        row = {"Characteristic": label}
        for lv in levels:
            sub = df[df[by] == lv]
            row[str(lv)] = fn(sub)
        if col is not None:
            a, b = df[df[by] == levels[0]][col].dropna(), df[df[by] == levels[1]][col].dropna()
            if kind == "num":
                smd = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
            else:
                p1, p2 = a.mean(), b.mean()
                smd = (p1 - p2) / np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2) if 0 < (p1 + p2) / 2 < 1 else 0.0
            row["SMD"] = f"{abs(smd):.2f}"
        rows.append(row)

    add("Patients, n", lambda s: str(len(s)))
    add("Age, yr", lambda s: med(s["age"]), "age", "num")
    add("Female", lambda s: npct(s["female"]), "female", "bin")
    add("Male", lambda s: npct(1 - s["female"]))
    for g, lab in [("aortic_vascular", "Aortic or vascular"), ("cardiac", "Cardiac"), ("thoracic", "Thoracic"), ("neurosurgery", "Neurosurgery"),
                   ("general", "General"), ("orthopaedic", "Orthopaedic"), ("transplant", "Transplant"), ("other", "Other")]:
        df[f"_g_{g}"] = (df["surg_group"] == g).astype(int)
        add(f"Surgery: {lab}", lambda s, g=g: npct(s[f"_g_{g}"]), f"_g_{g}", "bin")
    add("Emergency surgery", lambda s: npct(s["emergency"]), "emergency", "bin")
    add("General anaesthesia", lambda s: npct(s["general_anaesthesia"]), "general_anaesthesia", "bin")
    df["_asa34"] = np.where(df["asa"].isna(), np.nan, (df["asa"] >= 3).astype(float))
    add("ASA physical status 3 or higher (of recorded)", lambda s: f"{int(s['_asa34'].sum())} ({100 * s['_asa34'].mean():.1f})", "_asa34", "bin")
    add("Duration of surgery, min", lambda s: med(s["op_minutes"]), "op_minutes", "num")
    for col in ["hypertension", "diabetes", "heart_failure", "ischaemic_heart_disease", "valvular_disease", "cerebrovascular_disease",
                "copd", "ckd", "thyroid_disease", "hx_heart_disease", "hx_cancer", "smoker", "beta_blocker", "vasoactive_day0"]:
        add(LABEL[col], lambda s, col=col: npct(s[col]), col, "bin")
    for col, lab in [("bmi", "Body mass index, kg m-2"), ("hr_max", "Highest heart rate on day 0, beats min-1"),
                     ("sbp_min", "Lowest systolic pressure on day 0, mm Hg"), ("rr_max", "Highest respiratory rate on day 0, bpm"),
                     ("temp_max", "Highest temperature on day 0, C"), ("spo2_min", "Lowest SpO2 on day 0, %"),
                     ("creatinine", "Creatinine, mg dl-1"), ("egfr", "Estimated GFR, ml min-1 1.73 m-2"),
                     ("haemoglobin", "Haemoglobin, g dl-1"), ("albumin", "Albumin, g dl-1"), ("potassium", "Potassium, mmol litre-1"), ("magnesium", "Magnesium, mg dl-1"), ("troponin_t", "High-sensitivity troponin T, ng ml-1"),
                     ("nt_probnp", "NT-proBNP, pg ml-1"), ("echo_pre_lvef", "LV ejection fraction, %")]:
        add(f"{lab} [n with value]", lambda s, col=col: (f"{s[col].median():.3g} ({s[col].quantile(.25):.3g}-{s[col].quantile(.75):.3g}) [{s[col].notna().sum()}]"), col, "num")
    add("Baseline ECG available", lambda s: npct(s["ecg_pre"]), "ecg_pre", "bin")
    add("Baseline echocardiogram available", lambda s: npct(s["echo_pre"]), "echo_pre", "bin")
    add("ECG recorded on days 1-30", lambda s: npct(s["ecg_post"]), "ecg_post", "bin")
    add("New-onset atrial fibrillation", lambda s: npct(s["af_post"]), "af_post", "bin")
    add("Day of first atrial fibrillation ECG", lambda s: med(s["af_day"]))
    return pd.DataFrame(rows)


t1 = table1(inc, "hospital", ["Seoul", "Mokdong"]).rename(columns={"Seoul": "Development (Seoul)", "Mokdong": "Validation (Mokdong)"})
t1.to_csv(RES / "table1.csv", index=False)

# ------------------------------------------------------------------ Table 2 (performance)
def ci(v, d=3):
    return f"{v[0]:.{d}f} ({v[1]:.{d}f}-{v[2]:.{d}f})"


rows = []
names = {"internal_cv": "Internal (5-fold cross-validation, Seoul)", "temporal": "Temporal (latest 25% of Seoul)", "geographic": "Geographic (Mokdong)"}
for k, lab in names.items():
    for mk, ml in (("lr", "Penalised logistic regression"), ("gbm", "Gradient boosting")):
        r = M["performance"][k][mk]
        rows.append({"Validation": lab, "Model": ml, "n": r["n"], "Events": r["events"], "AUROC": ci(r["auroc"]), "AUPRC": ci(r["auprc"]),
                     "Brier score": ci(r["brier"]), "Calibration-in-the-large": ci(r["citl"], 2), "Calibration slope": ci(r["slope"], 2),
                     "Observed:expected": ci(r["oe"], 2)})
for mk, ml in (("lr_recalibrated", "Penalised logistic regression, recalibrated"), ("gbm_recalibrated", "Gradient boosting, recalibrated")):
    r = M["performance"]["geographic"][mk]
    rows.append({"Validation": "Geographic (Mokdong), after recalibration", "Model": ml, "n": r["n"], "Events": r["events"], "AUROC": ci(r["auroc"]),
                 "AUPRC": ci(r["auprc"]), "Brier score": ci(r["brier"]), "Calibration-in-the-large": ci(r["citl"], 2),
                 "Calibration slope": ci(r["slope"], 2), "Observed:expected": ci(r["oe"], 2)})
pd.DataFrame(rows).to_csv(RES / "table2.csv", index=False)

# supplementary: sensitivity analyses
rows = []
sn = {"ecg_post_only": "Patients with an ECG on days 1-30", "non_cardiac": "Non-cardiac surgery", "cardiac_aortic": "Cardiac or aortic surgery",
      "emergency": "Emergency surgery", "elective": "Elective surgery", "female": "Female", "male": "Male",
      "raw_label": "Outcome without negation rule", "swapped_hospitals": "Developed in Mokdong, validated in Seoul"}
for k, lab in sn.items():
    v = M["sensitivity"][k]
    if "gbm" not in v:
        rows.append({"Analysis": lab, "Model": "-", "n": v["n"], "Events": v["events"], "AUROC": "not evaluated (<20 events)"})
        continue
    for mk, ml in (("lr", "Penalised logistic regression"), ("gbm", "Gradient boosting")):
        r = v[mk]
        rows.append({"Analysis": lab, "Model": ml, "n": r["n"], "Events": r["events"], "AUROC": ci(r["auroc"]), "AUPRC": ci(r["auprc"]),
                     "Calibration slope": ci(r["slope"], 2), "Observed:expected": ci(r["oe"], 2)})
for k, lab in (("text_only", "Report text only"), ("gbm_plus_text", "Gradient boosting plus report text")):
    r = M["text"][k]
    rows.append({"Analysis": lab, "Model": "-", "n": r["n"], "Events": r["events"], "AUROC": ci(r["auroc"]), "AUPRC": ci(r["auprc"]),
                 "Calibration slope": ci(r["slope"], 2), "Observed:expected": ci(r["oe"], 2)})
pd.DataFrame(rows).to_csv(RES / "table_s_sensitivity.csv", index=False)

# supplementary: missingness, coefficients
miss = inc.groupby("hospital")[["asa", "op_minutes", "potassium", "magnesium", "troponin_t", "nt_probnp", "tsh", "echo_pre_lvef",
                                "echo_pre_lvedd", "echo_pre_la_ap", "echo_pre_e_over_e", "echo_pre_rvsp", "hr_max", "sbp_min",
                                "dbp_mean", "rr_max", "temp_max", "spo2_min", "bmi", "creatinine", "egfr", "bun", "haemoglobin",
                                "wbc", "platelet", "sodium", "albumin", "lactate"]].agg(lambda s: f"{s.isna().sum()} ({100 * s.isna().mean():.1f})").T
miss.to_csv(RES / "table_s_missing.csv")

# ------------------------------------------------------------------ SCMP (descriptive only)
adult = c[(c["excl_age"] == False) & (c["excl_followup"] == False)].copy()
rows = []
for h in ("Seoul", "Mokdong", "All"):
    s = adult if h == "All" else adult[adult["hospital"] == h]
    nc = s[s["surg_cardiac"] == 0]
    for basis, lab in (("A", "Primary definition (normal baseline echocardiogram)"), ("AB", "Broad definition (primary or no baseline echocardiogram and no cardiac history)")):
        el = nc[nc["scmp_basis"].isin(list(basis))]
        ev = el["scmp"].sum()
        ech = el["echo_post"].sum()
        lo, hi = stats.binomtest(int(ev), len(el)).proportion_ci(method="wilson") if len(el) else (np.nan, np.nan)
        rows.append({"Hospital": h, "Definition": lab, "Eligible, n": len(el), "Echocardiogram on days 1-30, n (%)": f"{ech} ({100 * ech / len(el):.1f})",
                     "Candidates, n": int(ev), "Per 100 eligible (95% CI)": f"{100 * ev / len(el):.2f} ({100 * lo:.2f}-{100 * hi:.2f})",
                     "Per 100 with echocardiogram": f"{100 * ev / ech:.1f}" if ech else "-"})
pd.DataFrame(rows).to_csv(RES / "table_s_scmp_incidence.csv", index=False)
el = adult[(adult["surg_cardiac"] == 0) & adult["scmp_basis"].isin(["A", "B"]) & (adult["echo_post"] == 1)].copy()
el["grp"] = np.where(el["scmp"] == 1, "Candidate", "No candidate")
rows = []
for lab, fn in [("Patients, n", lambda s: str(len(s))), ("Age, yr", lambda s: med(s["age"])), ("Female", lambda s: npct(s["female"])),
                ("Emergency surgery", lambda s: npct(s["emergency"])), ("Neurosurgery", lambda s: npct(s["surg_group"] == "neurosurgery")),
                ("General surgery", lambda s: npct(s["surg_group"] == "general")), ("Vasoactive drug by day 0", lambda s: npct(s["vasoactive_day0"])),
                ("Hypertension", lambda s: npct(s["hypertension"])), ("Diabetes mellitus", lambda s: npct(s["diabetes"])),
                ("Cerebrovascular disease", lambda s: npct(s["cerebrovascular_disease"])),
                ("Lowest LV ejection fraction on days 1-30, %", lambda s: med(s["echo_post_lvef_min"])),
                ("Atrial fibrillation on ECG, days 1-30", lambda s: npct(s["af_post"])),
                ("Report mentions stress cardiomyopathy", lambda s: npct(s["echo_scmp_post"].astype(str) == "1"))]:
    rows.append({"Characteristic": lab, "Candidate": fn(el[el["grp"] == "Candidate"]), "No candidate": fn(el[el["grp"] == "No candidate"])})
pd.DataFrame(rows).to_csv(RES / "table_s_scmp_characteristics.csv", index=False)

# ------------------------------------------------------------------ Figure 1: flow
fig, ax = plt.subplots(figsize=(7.0, 6.2))
ax.axis("off")


def box(x, y, w, h, text):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc="white", ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black"))


box(0.02, 0.88, 0.68, 0.09, f"Patients admitted to intensive care after surgery\nat two hospitals, 2019-2026 (n={flow['source']})")
ex = [("excl_age", "Younger than 18 yr"), ("excl_followup", "Fewer than 30 days between surgery\nand end of data extract"),
      ("excl_prior_af", "Atrial fibrillation on or before the\nday of surgery (diagnosis code or ECG)"),
      ("excl_history_af", "Atrial fibrillation in the\nadmission history")]
y = 0.755
for key, lab in ex:
    box(0.55, y, 0.44, 0.06, f"Excluded: {lab}\n(n={flow[key]})")
    arrow(0.36, y + 0.03, 0.55, y + 0.03)
    y -= 0.095
arrow(0.36, 0.88, 0.36, 0.41)
box(0.02, 0.32, 0.68, 0.09, f"Analysis cohort (n={flow['included']})")
arrow(0.25, 0.32, 0.25, 0.22)
arrow(0.55, 0.32, 0.75, 0.22)
s, m = flow["Seoul"], flow["Mokdong"]
box(0.02, 0.07, 0.46, 0.15, f"Development: Seoul hospital\n(n={s['n']})\nNew-onset atrial fibrillation: {s['af_post']} ({100 * s['af_post'] / s['n']:.1f}%)")
box(0.52, 0.07, 0.46, 0.15, f"Geographic validation: Mokdong hospital\n(n={m['n']})\nNew-onset atrial fibrillation: {m['af_post']} ({100 * m['af_post'] / m['n']:.1f}%)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
save(fig, "figure1_flow")

# ------------------------------------------------------------------ Figure 2: ROC and calibration (validation hospital)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
for k, lab, col in (("lr", "Penalised logistic regression", BLUE), ("gbm", "Gradient boosting", ORANGE)):
    fpr, tpr, _ = roc_curve(val["af_post"], val[f"p_{k}"])
    a = M["performance"]["geographic"][k]["auroc"]
    axes[0].plot(fpr, tpr, color=col, lw=1.4, label=f"{lab}\nAUROC {a[0]:.2f} ({a[1]:.2f}-{a[2]:.2f})")
axes[0].plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=":")
axes[0].set_xlabel("1 - specificity"); axes[0].set_ylabel("Sensitivity"); axes[0].legend(frameon=False, fontsize=7, loc="lower right")
axes[0].set_title("a", loc="left", fontweight="bold")
cal = pd.read_csv(RES / "calibration.csv")
for k, lab, col, mk in (("lr", "Penalised logistic regression", BLUE, "o"), ("gbm", "Gradient boosting", ORANGE, "s")):
    g = cal[cal["model"] == k]
    se = np.sqrt(g["obs"] * (1 - g["obs"]) / g["n"])
    axes[1].errorbar(g["pred"], g["obs"], yerr=1.96 * se, color=col, marker=mk, ms=4, lw=1, capsize=2, label=lab)
lim = max(cal["pred"].max(), cal["obs"].max()) * 1.15
axes[1].plot([0, lim], [0, lim], color=GREY, lw=0.7, ls=":")
axes[1].set_xlim(0, lim); axes[1].set_ylim(0, lim)
axes[1].set_xlabel("Predicted probability"); axes[1].set_ylabel("Observed proportion"); axes[1].legend(frameon=False, fontsize=7, loc="upper left")
axes[1].set_title("b", loc="left", fontweight="bold")
fig.tight_layout()
save(fig, "figure2_roc_calibration")

# ------------------------------------------------------------------ Figure 3: decision curve
dca = pd.read_csv(RES / "dca.csv")
fig, ax = plt.subplots(figsize=(4.6, 3.5))
ax.plot(dca["threshold"], dca["lr"], color=BLUE, lw=1.4, label="Penalised logistic regression")
ax.plot(dca["threshold"], dca["gbm"], color=ORANGE, lw=1.4, label="Gradient boosting")
ax.plot(dca["threshold"], dca["treat_all"], color=GREY, lw=1, ls="--", label="Treat all")
ax.plot(dca["threshold"], dca["treat_none"], color="black", lw=1, ls=":", label="Treat none")
ax.set_ylim(-0.01, max(dca[["lr", "gbm"]].max().max(), 0.01) * 1.25)
ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit"); ax.legend(frameon=False, fontsize=7)
save(fig, "figure3_decision_curve")

# ------------------------------------------------------------------ Figure 4: SHAP summary
sv = np.load(DER / "shap_values.npy")
X = pd.read_csv(DER / "shap_features.csv")
Xl = X.rename(columns=LABEL)
shap.summary_plot(sv, Xl, max_display=15, show=False, plot_size=(6.3, 4.6), cmap="cividis")
fig = plt.gcf()
plt.xlabel("SHAP value (log-odds of atrial fibrillation)")
save(fig, "figure4_shap")

# ------------------------------------------------------------------ label review sample (text stays local)
ecg = pd.read_csv(ROOT / "ecg_long.csv", dtype=str, usecols=["p", "k", "txt"])
ecg["k"] = pd.to_numeric(ecg["k"], errors="coerce")
ecg = ecg[ecg["k"].between(1, 30) & ecg["p"].isin(set(inc["p"].astype(str)))]
low = ecg["txt"].fillna("").str.lower()
ecg["rule_af"] = low.str.contains(r"atrial fibr?il").astype(int)
samp = pd.concat([ecg[ecg["rule_af"] == 1].sample(100, random_state=SEED), ecg[ecg["rule_af"] == 0].sample(100, random_state=SEED)])
samp = samp.sample(frac=1, random_state=SEED).reset_index(drop=True)
samp.insert(0, "review_id", range(1, len(samp) + 1))
samp["reviewer_af (1/0)"] = ""
samp["comment"] = ""
if not (DER / "label_review.csv").exists():   # never overwrite: the file holds the reviewer's entries once it has been reviewed
    samp[["review_id", "txt", "rule_af", "reviewer_af (1/0)", "comment"]].to_csv(DER / "label_review.csv", index=False, encoding="utf-8-sig")
print(t1.to_string(index=False))
print(pd.read_csv(RES / "table_s_scmp_incidence.csv").to_string(index=False))
print(pd.read_csv(RES / "table_s_scmp_characteristics.csv").to_string(index=False))
print(M["thresholds_gbm_validation"])
