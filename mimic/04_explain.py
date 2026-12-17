"""Explanatory analyses (section 10 of mimic/사전계획서_외부검증.md; added after results were seen, run once).

10.1 Why the reduced model lost discrimination in MIMIC-IV: factor neutralisation, surgical-group mix.
10.2 Simple six-predictor logistic model developed in the Seoul hospital, applied unchanged elsewhere.
10.3 CHA2DS2-VASc as an existing-score baseline.
No model or definition used for the primary results is changed.

Output: mimic/results/explain_metrics.json
"""
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("reduced", ROOT / "analysis" / "05_reduced_model.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
art = joblib.load(ROOT / "derived" / "reduced_model.joblib")
SEED, NB = R.SEED, 1000
MED = art["main"]["medians"]["median"]          # Seoul medians of the numeric predictors

# ---------- data ----------
m_all = pd.read_csv(HERE / "derived" / "cohort.csv")
m_all = R.harmonise(m_all[m_all["included"] == 1].reset_index(drop=True))            # pre-specified cohort
m_fix = m_all[m_all["anchor_year_group"] != "2020 - 2022"].reset_index(drop=True)    # section 9 (b) cohort
for col in [x for x in m_fix.columns if x.startswith("ecgm_")]:
    m_fix[col.replace("ecgm_", "ecg_")] = m_fix[col]
e = pd.read_csv(ROOT / "derived" / "cohort.csv")
e = e[e["included"] == 1].copy()
e["surg_group"] = e["surg_group"].replace({"transplant": "general", "other": "general"})
e = R.harmonise(e)
seoul = e[e["hospital"] == "Seoul"].reset_index(drop=True)
mok = e[e["hospital"] == "Mokdong"].reset_index(drop=True)
Y = "af_post"


def predict(df):
    a = art["main"]
    X = R.lr_matrix(df, a["medians"], art["feats"])[a["lr_columns"]]
    return {"lr": a["lr"].predict_proba(X)[:, 1], "gbm": a["gbm"].predict_proba(df[art["feats"]])[:, 1]}


def auc_ci(y, p, w=None, base=None):
    """AUROC with bootstrap CI; if base is given, also the paired difference p - base."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    g = np.random.default_rng(SEED)
    est = roc_auc_score(y, p, sample_weight=w)
    bs, ds = [], []
    for _ in range(NB):
        i = g.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(i)):
            continue
        wi = None if w is None else w[i]
        a = roc_auc_score(y[i], p[i], sample_weight=wi)
        bs.append(a)
        if base is not None:
            ds.append(a - roc_auc_score(y[i], base[i], sample_weight=wi))
    out = {"n": int(len(y)), "events": int(y.sum()),
           "auroc": [float(est), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
    if base is not None:
        out["delta"] = [float(est - roc_auc_score(y, base, sample_weight=w)),
                        float(np.quantile(ds, 0.025)), float(np.quantile(ds, 0.975))]
    return out


M = {"n_posthoc_cohort": int(len(m_fix)), "events_posthoc_cohort": int(m_fix[Y].sum())}

# ---------- 10.1 neutralisation ----------
def neutral(df, which):
    d = df.copy()
    if which in ("troponin", "all_measurement"):
        d["log_troponin_t"] = MED["log_troponin_t"]
    if which in ("ecg_presence", "all_measurement"):
        d["ecg_pre"] = 1
    if which in ("albumin", "all_measurement"):
        d["albumin"] = MED["albumin"]
    if which in ("magnesium", "all_measurement"):
        d["magnesium"] = MED["magnesium"]
    if which in ("ntprobnp_tsh", "all_measurement"):
        d["log_nt_probnp"], d["log_tsh"] = MED["log_nt_probnp"], MED["log_tsh"]
    if which in ("echo", "all_measurement"):
        d["echo_pre"] = 0
        for col in ("echo_pre_lvef", "echo_pre_lvedd", "echo_pre_la_ap", "echo_pre_e_over_e"):
            d[col] = np.nan
        d["echo_pre_rwma_yes"], d["echo_pre_mr_mod"] = 0, 0
    if which == "vasoactive":
        d["vasoactive_day0"] = 0
    if which == "emergency":
        d["emergency"], d["er_admission"] = 0, 0
    return d


y = m_fix[Y].values
P0 = predict(m_fix)
FACTORS = ["troponin", "ecg_presence", "albumin", "magnesium", "ntprobnp_tsh", "echo", "vasoactive", "emergency",
           "all_measurement"]
M["neutralisation"] = {mn: {"base": {**auc_ci(y, P0[mn]), "oe": float(y.mean() / P0[mn].mean())}} for mn in ("lr", "gbm")}
for f in FACTORS:
    Pf = predict(neutral(m_fix, f))
    for mn in ("lr", "gbm"):
        M["neutralisation"][mn][f] = {**auc_ci(y, Pf[mn], base=P0[mn]), "oe": float(y.mean() / Pf[mn].mean())}

# surgical-group mix
GR = ["cardiac", "aortic_vascular", "thoracic", "neurosurgery", "orthopaedic", "general"]
share_s = seoul["surg_group"].value_counts(normalize=True)
share_m = m_fix["surg_group"].value_counts(normalize=True)
w = m_fix["surg_group"].map(lambda g: share_s.get(g, 0) / share_m[g]).values
M["case_mix"] = {"share_seoul": {g: round(float(share_s.get(g, 0)), 4) for g in GR},
                 "share_mimic": {g: round(float(share_m.get(g, 0)), 4) for g in GR},
                 "af_rate_seoul": {g: round(float(seoul.loc[seoul["surg_group"] == g, Y].mean()), 4) for g in GR},
                 "af_rate_mimic": {g: round(float(m_fix.loc[m_fix["surg_group"] == g, Y].mean()), 4) for g in GR}}
for mn in ("lr", "gbm"):
    r = {"reweighted_to_seoul_mix": auc_ci(y, P0[mn], w=w), "by_group": {}}
    for g in GR:
        k = (m_fix["surg_group"] == g).values
        r["by_group"][g] = auc_ci(y[k], P0[mn][k]) if y[k].sum() >= 100 else {"n": int(k.sum()), "events": int(y[k].sum())}
    M["case_mix"][mn] = r

# ---------- 10.2 simple model ----------
SIMPLE = ["age", "female", "emergency", "vasoactive_day0", "log_troponin_t", "log_troponin_t_missing", "grp_aortic_vascular"]


def sx(df, med):
    X = df[["age", "female", "emergency", "vasoactive_day0", "log_troponin_t", "grp_aortic_vascular"]].copy()
    X["log_troponin_t_missing"] = X["log_troponin_t"].isna().astype(int)
    X["log_troponin_t"] = X["log_troponin_t"].fillna(med)
    return X[SIMPLE]


def fit_simple(train):
    med = float(train["log_troponin_t"].median())
    return LogisticRegression(C=1e9, max_iter=5000).fit(sx(train, med), train[Y]), med


sm, smed = fit_simple(seoul)
p_cv = np.zeros(len(seoul))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(seoul, seoul[Y]):
    m_, md_ = fit_simple(seoul.iloc[tr])
    p_cv[te] = m_.predict_proba(sx(seoul.iloc[te], md_))[:, 1]
M["simple_model"] = {
    "predictors": SIMPLE, "troponin_median_log": smed, "intercept": float(sm.intercept_[0]),
    "coefficients": {k: float(v) for k, v in zip(SIMPLE, sm.coef_[0])},
    "odds_ratios": {k: float(np.exp(v)) for k, v in zip(SIMPLE, sm.coef_[0])},
    "seoul_internal_cv": R.evaluate(seoul[Y], p_cv),
    "mokdong": R.evaluate(mok[Y], sm.predict_proba(sx(mok, smed))[:, 1]),
    "mimic_prespecified": R.evaluate(m_all[Y], sm.predict_proba(sx(m_all, smed))[:, 1]),
    "mimic_posthoc": R.evaluate(m_fix[Y], sm.predict_proba(sx(m_fix, smed))[:, 1])}

# ---------- 10.3 CHA2DS2-VASc ----------
def cha(df):
    return (df["heart_failure"] + df["hypertension"] + 2 * (df["age"] >= 75) + df["diabetes"]
            + 2 * df["cerebrovascular_disease"] + df["ischaemic_heart_disease"]
            + ((df["age"] >= 65) & (df["age"] < 75)) + df["female"]).astype(float)


M["cha2ds2_vasc"] = {}
for name, d in (("seoul", seoul), ("mokdong", mok), ("mimic_prespecified", m_all), ("mimic_posthoc", m_fix)):
    s = cha(d)
    M["cha2ds2_vasc"][name] = {**auc_ci(d[Y].values, s.values), "median": float(s.median()),
                               "q1": float(s.quantile(0.25)), "q3": float(s.quantile(0.75))}

(HERE / "results" / "explain_metrics.json").write_text(json.dumps(M, indent=2), encoding="utf-8")

# ---------- print (aggregates only) ----------
f3 = lambda v: f"{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})"
print("post hoc cohort n", M["n_posthoc_cohort"], "events", M["events_posthoc_cohort"])
for mn in ("lr", "gbm"):
    print(f"NEUTRALISATION {mn.upper()}")
    for k, r in M["neutralisation"][mn].items():
        print(f"  {k:18} AUROC {f3(r['auroc'])}  delta {f3(r['delta']) if 'delta' in r else '-':28} O:E {r['oe']:.2f}")
    r = M["case_mix"][mn]
    print(f"  reweighted to Seoul mix AUROC {f3(r['reweighted_to_seoul_mix']['auroc'])}")
    for g, v in r["by_group"].items():
        print(f"    {g:16} n={v['n']} events={v['events']} " + (f"AUROC {f3(v['auroc'])}" if "auroc" in v else "(<100 events)"))
print("group share Seoul", M["case_mix"]["share_seoul"])
print("group share MIMIC", M["case_mix"]["share_mimic"])
print("AF rate Seoul", M["case_mix"]["af_rate_seoul"])
print("AF rate MIMIC", M["case_mix"]["af_rate_mimic"])
print("SIMPLE MODEL odds ratios", {k: round(v, 3) for k, v in M["simple_model"]["odds_ratios"].items()})
for k in ("seoul_internal_cv", "mokdong", "mimic_prespecified", "mimic_posthoc"):
    r = M["simple_model"][k]
    print(f"  {k:20} n={r['n']} events={r['events']} AUROC {f3(r['auroc'])} slope {r['slope'][0]:.2f} O:E {r['oe'][0]:.2f} "
          f"CITL {r['citl'][0]:.2f} Brier {r['brier'][0]:.4f}")
print("CHA2DS2-VASc")
for k, r in M["cha2ds2_vasc"].items():
    print(f"  {k:20} n={r['n']} events={r['events']} AUROC {f3(r['auroc'])} median {r['median']:.0f} ({r['q1']:.0f}-{r['q3']:.0f})")
