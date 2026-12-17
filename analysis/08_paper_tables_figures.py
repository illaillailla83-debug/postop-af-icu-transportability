"""Tables and figures for the three-data-set manuscript (Seoul, Mokdong, MIMIC-IV).

Nothing is re-estimated except the six-predictor logistic model of mimic/04_explain.py, which is refitted with the
same code to draw its curves (deterministic). All reported numbers are read from the result files.
Needs the MIMIC-IV derived cohort, so it is not part of run_all.py.

Outputs: results/paper_table1.csv, results/paper_table2.csv, submission/figures_v2/figure1..4 (TIFF 600 dpi + PDF)
"""
import importlib.util
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
DER, RES, MIM = ROOT / "derived", ROOT / "results", ROOT / "mimic"
FIG = ROOT / "submission" / "figures_v2"
FIG.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("reduced", ROOT / "analysis" / "05_reduced_model.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
art = joblib.load(DER / "reduced_model.joblib")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#E69F00", "#009E73", "#666666"
LABEL = json.loads((RES / "feature_labels.json").read_text(encoding="utf-8"))
LABEL["log_troponin_t"] = "Troponin T (log)"
J = lambda p: json.loads(p.read_text(encoding="utf-8"))
MF, MR, MM, MP, ME = (J(RES / "metrics.json"), J(RES / "reduced_metrics.json"), J(MIM / "results" / "metrics.json"),
                      J(MIM / "results" / "posthoc_metrics.json"), J(MIM / "results" / "explain_metrics.json"))
flow_e, flow_m = J(RES / "flow.json"), J(MIM / "results" / "flow.json")
Y = "af_post"

e = pd.read_csv(DER / "cohort.csv")
e = e[e["included"] == 1].copy()
e["surg_group"] = e["surg_group"].replace({"transplant": "general", "other": "general"})
e = R.harmonise(e)
seoul = e[e["hospital"] == "Seoul"].reset_index(drop=True)
mok = e[e["hospital"] == "Mokdong"].reset_index(drop=True)
mim = pd.read_csv(MIM / "derived" / "cohort.csv")
mim = R.harmonise(mim[mim["included"] == 1].reset_index(drop=True))
SETS = {"Seoul (development)": seoul, "Mokdong (validation)": mok, "MIMIC-IV (validation)": mim}


def save(fig, name):
    fig.savefig(FIG / f"{name}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Table 1
def npct(s):
    return f"{int(s.sum())} ({100 * s.mean():.1f})"


def g3(x):
    """Three significant figures, never in scientific notation (1770, not 1.77e+03)."""
    s = f"{x:.3g}"
    return f"{float(s):.0f}" if "e+" in s else s


rows = []


def add(label, fn):
    rows.append({"Characteristic": label, **{k: fn(d) for k, d in SETS.items()}})


add("Patients, n", lambda d: str(len(d)))
add("Age, yr", lambda d: f"{d['age'].median():.0f} ({d['age'].quantile(.25):.0f}-{d['age'].quantile(.75):.0f})")
add("Female", lambda d: npct(d["female"]))
add("Male", lambda d: npct(1 - d["female"]))
for g, lab in [("aortic_vascular", "Aortic or vascular"), ("cardiac", "Cardiac"), ("thoracic", "Thoracic"),
               ("neurosurgery", "Neurosurgery"), ("orthopaedic", "Orthopaedic"), ("general", "General or other")]:
    add(f"Surgery: {lab}", lambda d, g=g: npct(d["surg_group"] == g))
add("Emergency surgery or admission", lambda d: npct(d["emergency"]))
for col in ["hypertension", "diabetes", "heart_failure", "ischaemic_heart_disease", "valvular_disease",
            "cerebrovascular_disease", "copd", "ckd", "vasoactive_day0"]:
    add(LABEL[col], lambda d, col=col: npct(d[col]))
for col, lab in [("bmi", "Body mass index, kg m-2"), ("hr_max", "Highest heart rate on day 0, beats min-1"),
                 ("sbp_min", "Lowest systolic pressure on day 0, mm Hg"), ("spo2_min", "Lowest SpO2 on day 0, %"),
                 ("creatinine", "Creatinine, mg dl-1"), ("haemoglobin", "Haemoglobin, g dl-1"), ("albumin", "Albumin, g dl-1"),
                 ("magnesium", "Magnesium, mg dl-1"), ("troponin_t", "Troponin T, ng ml-1"), ("nt_probnp", "NT-proBNP, pg ml-1"),
                 ("echo_pre_lvef", "LV ejection fraction, %")]:
    add(f"{lab} [% with value]", lambda d, col=col: f"{g3(d[col].median())} ({g3(d[col].quantile(.25))}-{g3(d[col].quantile(.75))}) "
                                                     f"[{100 * d[col].notna().mean():.0f}]")
add("Baseline ECG available", lambda d: npct(d["ecg_pre"]))
add("Baseline echocardiogram available", lambda d: npct(d["echo_pre"]))
add("12-lead ECG recorded on days 1-30", lambda d: npct(d["ecg_post"]))
add("New-onset atrial fibrillation on ECG, days 1-30", lambda d: npct(d[Y]))
t1 = pd.DataFrame(rows)
t1.to_csv(RES / "paper_table1.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Table 2
ci = lambda v, d=3: f"{v[0]:.{d}f} ({v[1]:.{d}f}-{v[2]:.{d}f})"
rows = []


def perf(model, spec_, data, r):
    row = {"Model": model, "Specification": spec_, "Data": data, "n": r["n"], "Events": r["events"], "AUROC": ci(r["auroc"])}
    for k, lab, d in (("auprc", "AUPRC", 3), ("brier", "Brier score", 3), ("citl", "Calibration-in-the-large", 2),
                      ("slope", "Calibration slope", 2), ("oe", "Observed:expected", 2)):
        row[lab] = ci(r[k], d) if k in r else "-"
    rows.append(row)


for mk, ml in (("lr", "logistic regression"), ("gbm", "gradient boosting")):
    perf(f"Full model (81 predictors), {ml}", "pre-specified", "Seoul, cross-validation", MF["performance"]["internal_cv"][mk])
    perf(f"Full model (81 predictors), {ml}", "pre-specified", "Mokdong", MF["performance"]["geographic"][mk])
for mk, ml in (("lr", "logistic regression"), ("gbm", "gradient boosting")):
    perf(f"Reduced model (63 predictors), {ml}", "pre-specified", "Seoul, cross-validation", MR["main"]["internal_cv"][mk])
    perf(f"Reduced model (63 predictors), {ml}", "pre-specified", "Mokdong", MR["main"]["mokdong"][mk])
    perf(f"Reduced model (63 predictors), {ml}", "pre-specified", "MIMIC-IV", MM[mk]["primary"]["all"])
    perf(f"Reduced model (63 predictors), {ml}", "post hoc: ECG period and wording", "MIMIC-IV, 2008-2019 groups",
         MP[mk]["b_period_and_wording"])
S = ME["simple_model"]
for k, lab in (("seoul_internal_cv", "Seoul, cross-validation"), ("mokdong", "Mokdong"), ("mimic_prespecified", "MIMIC-IV"),
               ("mimic_posthoc", "MIMIC-IV, 2008-2019 groups")):
    perf("Six-predictor logistic regression", "post hoc", lab, S[k])
for k, lab in (("seoul", "Seoul"), ("mokdong", "Mokdong"), ("mimic_prespecified", "MIMIC-IV"),
               ("mimic_posthoc", "MIMIC-IV, 2008-2019 groups")):
    perf("CHA2DS2-VASc score", "post hoc", lab, ME["cha2ds2_vasc"][k])
t2 = pd.DataFrame(rows)
t2.to_csv(RES / "paper_table2.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Figure 1: flow (two panels)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.2))
FS, LH, PAD, XS = 6.2, 0.024, 0.026, 0.25          # font size, line height and box padding (axis units), x of the main line


def box(ax, xc, yc, w, text):
    h = (text.count("\n") + 1) * LH + PAD
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="square,pad=0", fc="white", ec="black", lw=0.7))
    ax.text(xc, yc, text, ha="center", va="center", fontsize=FS, linespacing=1.15)
    return yc + h / 2, yc - h / 2


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black",
                                                                  shrinkA=0, shrinkB=0, mutation_scale=7))


def line(ax, x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color="black", lw=0.7, solid_capstyle="butt")


def chain(ax, top, excl, cohort):
    _, top_bottom = box(ax, XS + 0.02, 0.94, 0.58, top)
    ys = np.linspace(0.81, 0.37, len(excl))
    for y, t in zip(ys, excl):
        box(ax, 0.71, y, 0.60, t)
        arrow(ax, XS, y, 0.41, y)
    cohort_top, cohort_bottom = box(ax, XS + 0.02, 0.225, 0.58, cohort)
    arrow(ax, XS, top_bottom, XS, cohort_top)
    return cohort_bottom


for ax in axes:
    ax.axis("off"); ax.set_xlim(-0.04, 1.03); ax.set_ylim(0, 1)
a = axes[0]
yb = chain(a, f"Patients admitted to intensive care\nafter surgery, two hospitals,\n2019-2026 (n={flow_e['source']})",
           [f"Younger than 18 yr (n={flow_e['excl_age']})", f"Fewer than 30 days of follow-up\n(n={flow_e['excl_followup']})",
            f"Atrial fibrillation by day 0:\ndiagnosis code or ECG (n={flow_e['excl_prior_af']})",
            f"Atrial fibrillation in the\nadmission history (n={flow_e['excl_history_af']})"],
           f"Analysis cohort (n={flow_e['included']})")
s, m = flow_e["Seoul"], flow_e["Mokdong"]
ts, _ = box(a, 0.235, 0.06, 0.50, f"Seoul hospital: development\n(n={s['n']})\nAtrial fibrillation {s['af_post']} ({100 * s['af_post'] / s['n']:.1f}%)")
box(a, 0.765, 0.06, 0.50, f"Mokdong hospital: validation\n(n={m['n']})\nAtrial fibrillation {m['af_post']} ({100 * m['af_post'] / m['n']:.1f}%)")
ym = (yb + ts) / 2
line(a, XS, yb, XS, ym); line(a, XS, ym, 0.765, ym)
arrow(a, XS, ym, XS, ts); arrow(a, 0.765, ym, 0.765, ts)
a.set_title("a", loc="left", fontweight="bold")
b = axes[1]
f = flow_m
yb = chain(b, f"MIMIC-IV: intensive care stays\n(n={f['icu_stays']})",
           [f"Not under a surgical service\n(n={f['icu_stays'] - f['surgical_service']})",
            f"No operating-room procedure on or\nthe day before admission (n={f['surgical_service'] - f['with_or_procedure']})",
            f"Not the first eligible stay\n(n={f['with_or_procedure'] - f['first_stay_per_patient']})",
            f"Atrial fibrillation code in an\nearlier admission (n={f['excl_dx_af_prior_admission']})",
            f"Atrial fibrillation on ECG\nby day 0 (n={f['excl_ecg_af_pre']})",
            f"Atrial fibrillation rhythm charted\non day 0 (n={f['excl_rhythm_af_day0']})"],
           f"Analysis cohort (n={f['included']})")
tb, _ = box(b, XS + 0.02, 0.06, 0.58, f"MIMIC-IV: validation\n(n={f['included']})\nAtrial fibrillation {f['af_post']} ({100 * f['af_post'] / f['included']:.1f}%)")
arrow(b, XS, yb, XS, tb)
b.set_title("b", loc="left", fontweight="bold")
save(fig, "figure1_flow")

# ------------------------------------------------------------------ predictions for the curves
def reduced(df):
    a_ = art["main"]
    X = R.lr_matrix(df, a_["medians"], art["feats"])[a_["lr_columns"]]
    return a_["lr"].predict_proba(X)[:, 1], a_["gbm"].predict_proba(df[art["feats"]])[:, 1]


SIMPLE = S["predictors"]


def sx(df, med):
    X = df[["age", "female", "emergency", "vasoactive_day0", "log_troponin_t", "grp_aortic_vascular"]].copy()
    X["log_troponin_t_missing"] = X["log_troponin_t"].isna().astype(int)
    X["log_troponin_t"] = X["log_troponin_t"].fillna(med)
    return X[SIMPLE]


smed = float(seoul["log_troponin_t"].median())
sm = LogisticRegression(C=1e9, max_iter=5000).fit(sx(seoul, smed), seoul[Y])
assert abs(sm.intercept_[0] - S["intercept"]) < 1e-6, "six-predictor model does not reproduce"
CUR = {}
for name, d in (("Mokdong", mok), ("MIMIC-IV", mim)):
    plr, pgb = reduced(d)
    CUR[name] = {"y": d[Y].values, "lr": plr, "gbm": pgb, "six": sm.predict_proba(sx(d, smed))[:, 1]}
AUC = {"Mokdong": {"lr": MR["main"]["mokdong"]["lr"]["auroc"], "gbm": MR["main"]["mokdong"]["gbm"]["auroc"], "six": S["mokdong"]["auroc"]},
       "MIMIC-IV": {"lr": MM["lr"]["primary"]["all"]["auroc"], "gbm": MM["gbm"]["primary"]["all"]["auroc"],
                    "six": S["mimic_prespecified"]["auroc"]}}
for name in CUR:      # the drawn curves must match the reported numbers
    from sklearn.metrics import roc_auc_score
    for k in ("lr", "gbm", "six"):
        assert abs(roc_auc_score(CUR[name]["y"], CUR[name][k]) - AUC[name][k][0]) < 5e-4, (name, k)
STY = {"lr": ("Reduced model, logistic regression", BLUE, "-", "o"), "gbm": ("Reduced model, gradient boosting", ORANGE, "-", "s"),
       "six": ("Six-predictor model", GREEN, "--", "^")}

# ------------------------------------------------------------------ Figure 2: ROC and calibration
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
for j, name in enumerate(("Mokdong", "MIMIC-IV")):
    c_ = CUR[name]
    ax = axes[0, j]
    for k, (lab, col, ls, _) in STY.items():
        fpr, tpr, _t = roc_curve(c_["y"], c_[k])
        v = AUC[name][k]
        ax.plot(fpr, tpr, color=col, lw=1.3, ls=ls, label=f"{lab}\nAUROC {v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})")
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls=":")
    ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity"); ax.legend(frameon=False, fontsize=6.3, loc="lower right")
    ax.set_title(f"{'ab'[j]}   {name}", loc="left", fontweight="bold")
    ax = axes[1, j]
    lim = 0
    for k, (lab, col, ls, mk) in STY.items():
        d = pd.DataFrame({"y": c_["y"], "p": c_[k]})
        d["q"] = pd.qcut(d["p"], 10, labels=False, duplicates="drop")
        g = d.groupby("q").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
        se = np.sqrt(g["obs"] * (1 - g["obs"]) / g["n"])
        ax.errorbar(g["pred"], g["obs"], yerr=1.96 * se, color=col, marker=mk, ms=3.5, lw=0.9, ls=ls, capsize=1.5, label=lab)
        lim = max(lim, g["pred"].max(), (g["obs"] + 1.96 * se).max())
    lim *= 1.08
    ax.plot([0, lim], [0, lim], color=GREY, lw=0.6, ls=":")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed proportion"); ax.legend(frameon=False, fontsize=6.3, loc="upper left")
    ax.set_title(f"{'cd'[j]}   {name}", loc="left", fontweight="bold")
fig.tight_layout()
save(fig, "figure2_roc_calibration")

# ------------------------------------------------------------------ Figure 3: neutralisation
FACT = [("base", "No change"), ("ecg_presence", "Baseline ECG set to available"), ("albumin", "Albumin set to measured, median"),
        ("troponin", "Troponin T set to measured, median"), ("magnesium", "Magnesium set to measured, median"),
        ("ntprobnp_tsh", "NT-proBNP and TSH set to measured, median"), ("echo", "Baseline echocardiogram set to absent"),
        ("all_measurement", "All six measurement factors together"), ("emergency", "Emergency status removed"),
        ("vasoactive", "Vasoactive drug removed")]
fig, ax = plt.subplots(figsize=(6.6, 3.9))
ypos = np.arange(len(FACT))[::-1]
for off, mk, lab, col, mrk in ((0.17, "lr", "Logistic regression", BLUE, "o"), (-0.17, "gbm", "Gradient boosting", ORANGE, "s")):
    v = np.array([ME["neutralisation"][mk][k]["auroc"] for k, _ in FACT])
    ax.errorbar(v[:, 0], ypos + off, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mrk, color=col, ms=4, lw=0.9, capsize=1.5, label=lab)
    ax.axvline(v[0, 0], color=col, lw=0.6, ls=":")
ax.set_yticks(ypos); ax.set_yticklabels([l for _, l in FACT])
ax.set_xlabel("AUROC in MIMIC-IV (95% CI)")
ax.legend(frameon=False, fontsize=7, loc="lower right")
save(fig, "figure3_neutralisation")

# ------------------------------------------------------------------ Figure 4: importance in three data sets and rank stability
imp = pd.read_csv(RES / "reduced_shap_importance.csv").set_index("feature")
stab = pd.read_csv(RES / "reduced_importance_stability.csv").set_index("feature")
top = list(stab.sort_values("gbm_rank").index[:10])
for extra in ("ecg_pre", "albumin"):       # the two predictors that moved most in MIMIC-IV
    if extra not in top:
        top.append(extra)
lab = [LABEL.get(f, f) for f in top]
yp = np.arange(len(top))[::-1]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
ax = axes[0]
for k, col, mk in (("Seoul", BLUE, "o"), ("Mokdong", ORANGE, "s"), ("MIMIC-IV", GREEN, "^")):
    ax.plot(imp.loc[top, f"mean_abs_shap_{k}"], yp, mk, color=col, ms=4.5, label=k)
ax.hlines(yp, imp.loc[top, [f"mean_abs_shap_{k}" for k in ("Seoul", "Mokdong", "MIMIC-IV")]].min(axis=1),
          imp.loc[top, [f"mean_abs_shap_{k}" for k in ("Seoul", "Mokdong", "MIMIC-IV")]].max(axis=1), color=GREY, lw=0.5)
ax.set_yticks(yp); ax.set_yticklabels(lab)
ax.set_xlabel("Mean absolute SHAP value, gradient boosting"); ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.set_title("a", loc="left", fontweight="bold")
ax = axes[1]
for off, pre, name, col, mk in ((0.17, "gbm", "Gradient boosting", ORANGE, "s"), (-0.17, "lr", "Logistic regression", BLUE, "o")):
    r, lo, hi = stab.loc[top, f"{pre}_rank"], stab.loc[top, f"{pre}_rank_lo"], stab.loc[top, f"{pre}_rank_hi"]
    ax.errorbar(r, yp + off, xerr=[r - lo, hi - r], fmt=mk, color=col, ms=4, lw=0.9, capsize=1.5, label=name)
ax.set_xlabel("Rank among 63 predictors\n(bars: 2.5th to 97.5th centile of 200 bootstrap refits)")
ax.set_xlim(0, None); ax.legend(frameon=False, fontsize=7, loc="upper right")
ax.set_title("b", loc="left", fontweight="bold")
fig.tight_layout()
save(fig, "figure4_importance")

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 60)
print(t1.to_string(index=False))
print(t2[["Model", "Specification", "Data", "n", "Events", "AUROC", "Calibration slope", "Observed:expected"]].to_string(index=False))
print("rank columns:", stab.loc[top, ["gbm_rank", "gbm_rank_lo", "gbm_rank_hi", "lr_rank", "lr_rank_lo", "lr_rank_hi"]].to_string())

# ------------------------------------------------------------------ Supplementary Figure S2: decision curves
# drawn from results/outcomes_recalibration.json (written by 10_outcomes_recalibration.py)
DC = J(RES / "outcomes_recalibration.json")["decision_curve"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
for ax, (site, lab), letter in zip(axes, (("mokdong", "Mokdong"), ("mimic", "MIMIC-IV")), "ab"):
    c = DC[site]
    th = c["threshold"]
    ax.plot(th, c["simple"], color=GREEN, lw=1.4, label="Six-predictor model")
    ax.plot(th, c["simple_recalibrated"], color=GREEN, lw=1.4, ls="--", label="Six-predictor model, recalibrated")
    ax.plot(th, c["reduced_lr"], color=BLUE, lw=1.1, label="Reduced model, logistic regression")
    ax.plot(th, c["reduced_gbm"], color=ORANGE, lw=1.1, label="Reduced model, gradient boosting")
    ax.plot(th, c["treat_all"], color=GREY, lw=1, ls="--", label="Treat all")
    ax.axhline(0, color="black", lw=0.8, ls=":", label="Treat none")
    ax.set_ylim(-0.02, 0.08)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(f"{letter}   {lab}", loc="left", fontweight="bold")
axes[1].legend(fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout()
save(fig, "figureS2_decision_curve")
