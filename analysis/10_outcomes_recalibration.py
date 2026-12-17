"""Model updating, clinical course by outcome, and a broader outcome definition.

1. Recalibration of the fixed models in each validation set (five-fold cross-validated: the update is estimated in four
   folds and applied to the fifth, so calibration after updating is not evaluated in the patients used to estimate it).
2. Length of stay and in-hospital death by new-onset atrial fibrillation (descriptive).
3. Korean hospitals: new intravenous amiodarone on days 1-30 as further evidence of atrial fibrillation; fixed models
   evaluated against the broader outcome. MIMIC-IV: six-predictor model against the charted-rhythm outcome.

No model is refitted on validation data except the stated recalibration. Aggregates only are printed.
Needs the MIMIC-IV derived cohort. Run: python.exe -X utf8 -E -P analysis/10_outcomes_recalibration.py
Output: results/outcomes_recalibration.json
"""
import glob
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reduced", ROOT / "analysis" / "05_reduced_model.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
art = joblib.load(ROOT / "derived" / "reduced_model.joblib")
ME = json.loads((ROOT / "mimic" / "results" / "explain_metrics.json").read_text(encoding="utf-8"))
SEED, Y = R.SEED, "af_post"
logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
expit = lambda x: 1 / (1 + np.exp(-x))

# ---------- data ----------
raw = pd.read_csv(ROOT / "derived" / "cohort.csv", parse_dates=["index_date"])
raw = raw[raw["included"] == 1].copy()
raw["surg_group"] = raw["surg_group"].replace({"transplant": "general", "other": "general"})
e = R.harmonise(raw)
for col in ("p", "index_date", "amiodarone"):
    if col not in e.columns:
        e[col] = raw[col].values
seoul = e[e["hospital"] == "Seoul"].reset_index(drop=True)
mok = e[e["hospital"] == "Mokdong"].reset_index(drop=True)
mraw = pd.read_csv(ROOT / "mimic" / "derived" / "cohort.csv")
mraw = mraw[mraw["included"] == 1].reset_index(drop=True)
mim = R.harmonise(mraw)
for col in ("hadm_id", "day0", "los", "af_post_any", "ecg_post"):
    if col not in mim.columns:
        mim[col] = mraw[col].values

SIMPLE = ME["simple_model"]["predictors"]


def sx(df, med):
    X = df[["age", "female", "emergency", "vasoactive_day0", "log_troponin_t", "grp_aortic_vascular"]].copy()
    X["log_troponin_t_missing"] = X["log_troponin_t"].isna().astype(int)
    X["log_troponin_t"] = X["log_troponin_t"].fillna(med)
    return X[SIMPLE]


smed = float(seoul["log_troponin_t"].median())
sm = LogisticRegression(C=1e9, max_iter=5000).fit(sx(seoul, smed), seoul[Y])
for k, v in zip(SIMPLE, sm.coef_[0]):                        # same model as mimic/04_explain.py
    assert abs(v - ME["simple_model"]["coefficients"][k]) < 1e-6, k


def predict(df):
    a = art["main"]
    X = R.lr_matrix(df, a["medians"], art["feats"])[a["lr_columns"]]
    return {"lr": a["lr"].predict_proba(X)[:, 1], "gbm": a["gbm"].predict_proba(df[art["feats"]])[:, 1],
            "simple": sm.predict_proba(sx(df, smed))[:, 1]}


P = {"mokdong": predict(mok), "mimic": predict(mim)}
D = {"mokdong": mok, "mimic": mim}
OUT = {}

# ---------- 1. recalibration ----------
def recal_cv(y, p, slope):
    """Cross-validated logistic recalibration. slope=False: intercept only."""
    lp, out, par = logit(p), np.zeros(len(y)), []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(lp, y):
        if slope:
            m = LogisticRegression(C=1e9, max_iter=5000).fit(lp[tr].reshape(-1, 1), y[tr])
            a, b = float(m.intercept_[0]), float(m.coef_[0][0])
        else:
            a, b = brentq(lambda t: expit(lp[tr] + t).mean() - y[tr].mean(), -10, 10), 1.0
        out[te] = expit(a + b * lp[te])
        par.append((a, b))
    return out, [float(np.mean([q[0] for q in par])), float(np.mean([q[1] for q in par]))]


OUT["recalibration"], PRC = {}, {}
for site in ("mokdong", "mimic"):
    y = D[site][Y].values
    OUT["recalibration"][site] = {}
    for mk in ("lr", "gbm", "simple"):
        r = {"original": R.evaluate(y, P[site][mk])}
        for nm, sl in (("intercept", False), ("intercept_slope", True)):
            pr, par = recal_cv(y, P[site][mk], sl)
            r[nm] = {**R.evaluate(y, pr), "mean_intercept": par[0], "mean_slope": par[1]}
            if sl:
                PRC.setdefault(site, {})[mk] = pr
        OUT["recalibration"][site][mk] = r

# ---------- 2. clinical course ----------
key = lambda s: s.str.split("-").str[0]
vis = pd.read_csv(glob.glob(str(ROOT / "dt_1743_내원_*.csv"))[0], dtype=str, encoding="utf-8-sig",
                  usecols=["환자식별자", "내원식별자", "내원시작일자", "내원종료일자", "내원유형", "퇴원형태"])
vis = vis[vis["내원유형"] == "입원"].copy()
vis["p"] = key(vis["환자식별자"])
vis["start"], vis["end"] = pd.to_datetime(vis["내원시작일자"]), pd.to_datetime(vis["내원종료일자"])
v = vis.merge(e[["p", "index_date"]].astype({"p": str}), on="p")
v = v[(v["start"] <= v["index_date"]) & (v["end"].isna() | (v["end"] >= v["index_date"]))]
v = v.sort_values("start").drop_duplicates("p", keep="last")
v["hosp_days"] = (v["end"] - v["index_date"]).dt.days
v["died"] = (v["퇴원형태"] == "사망").astype(float)
v.loc[v["end"].isna(), "died"] = np.nan
icu = pd.read_csv(glob.glob(str(ROOT / "dt_1743_중환자실*.csv"))[0], dtype=str, encoding="utf-8-sig",
                  usecols=["환자식별자", "내원식별자", "시작일시", "종료일시"])
icu["p"] = key(icu["환자식별자"])
icu["s"], icu["t"] = pd.to_datetime(icu["시작일시"]), pd.to_datetime(icu["종료일시"])
icu = icu.merge(v[["p", "내원식별자", "index_date"]], on=["p", "내원식별자"])
icu = icu[icu["t"] >= icu["index_date"]]                                   # stays that began before surgery count from day 0
icu["d"] = (icu["t"] - icu[["s", "index_date"]].max(axis=1)).dt.total_seconds() / 86400
icu_days = icu.groupby("p")["d"].sum(min_count=1).rename("icu_days")       # all intensive care days after surgery, index admission
cc = e.astype({"p": str}).merge(v[["p", "hosp_days", "died"]], on="p", how="left").merge(icu_days, on="p", how="left")

adm = pd.read_csv(ROOT / "mimic" / "mimic-iv-3.1" / "hosp" / "admissions.csv.gz",
                  usecols=["hadm_id", "dischtime", "hospital_expire_flag"], parse_dates=["dischtime"])
mc = mim.merge(adm, on="hadm_id", how="left")
mc["hosp_days"] = (mc["dischtime"].dt.normalize() - pd.to_datetime(mc["day0"])).dt.days
mc["died"], mc["icu_days"] = mc["hospital_expire_flag"].astype(float), mc["los"]     # MIMIC: first intensive care stay


def q(s):
    s = s.dropna()
    return [float(s.median()), float(s.quantile(0.25)), float(s.quantile(0.75)), int(len(s))]


def med_diff(d, col, nb=1000):
    g = np.random.default_rng(SEED)
    a, b = d.loc[d[Y] == 1, col].dropna().values, d.loc[d[Y] == 0, col].dropna().values
    bs = [np.median(g.choice(a, len(a))) - np.median(g.choice(b, len(b))) for _ in range(nb)]
    return [float(np.median(a) - np.median(b)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


ADJ = ["age", "female", "emergency", "vasoactive_day0", "grp_cardiac", "grp_aortic_vascular", "grp_thoracic",
       "grp_neurosurgery", "grp_orthopaedic"]


def death_or(d, nb=500):
    d = d[d["died"].notna()].reset_index(drop=True)
    for g_ in ("cardiac", "aortic_vascular", "thoracic", "neurosurgery", "orthopaedic"):
        if f"grp_{g_}" not in d.columns:
            d[f"grp_{g_}"] = (d["surg_group"] == g_).astype(int)
    cols = [Y] + [c for c in ADJ if d[c].nunique() > 1]
    X, yy = d[cols].astype(float).values, d["died"].astype(int).values
    X = (X - X.mean(0)) / X.std(0)
    sd_af = d[Y].std(ddof=0)
    f = lambda Xb, yb: LogisticRegression(C=1e9, max_iter=5000).fit(Xb, yb).coef_[0][0] / sd_af
    g, bs = np.random.default_rng(SEED), []
    for _ in range(nb):
        i = g.integers(0, len(yy), len(yy))
        bs.append(f(X[i], yy[i]))
    a1, a0 = yy[d[Y] == 1], yy[d[Y] == 0]
    crude = (a1.mean() / (1 - a1.mean())) / (a0.mean() / (1 - a0.mean()))
    return {"crude_or": float(crude), "adjusted_or": [float(np.exp(f(X, yy))), float(np.exp(np.quantile(bs, 0.025))),
                                                       float(np.exp(np.quantile(bs, 0.975)))], "adjusted_for": cols[1:]}


OUT["clinical_course"] = {}
for name, d in (("seoul", cc[cc["hospital"] == "Seoul"]), ("mokdong", cc[cc["hospital"] == "Mokdong"]), ("mimic", mc)):
    r = {"n": int(len(d)), "index_admission_found": int(d["hosp_days"].notna().sum() if name != "mimic" else d["dischtime"].notna().sum())}
    for lab, k in (("af", 1), ("no_af", 0)):
        s = d[d[Y] == k]
        r[lab] = {"n": int(len(s)), "hosp_days": q(s["hosp_days"]), "icu_days": q(s["icu_days"]),
                  "died": int(s["died"].sum()), "died_denominator": int(s["died"].notna().sum())}
    r["hosp_days_median_difference"] = med_diff(d, "hosp_days")
    r["icu_days_median_difference"] = med_diff(d, "icu_days")
    r["death"] = death_or(d)
    OUT["clinical_course"][name] = r

# ---------- 3. broader outcome ----------
drug = pd.read_csv(glob.glob(str(ROOT / "dt_1743_약품_*.csv"))[0], dtype=str, encoding="utf-8-sig",
                   usecols=["환자식별자", "투약시작일자", "ATC 코드", "제형분류"])
drug = drug[drug["ATC 코드"].fillna("").str.upper() == "C01BD01"].copy()
drug["p"] = key(drug["환자식별자"])
drug = drug.merge(e[["p", "index_date"]].astype({"p": str}), on="p")
drug["k"] = (pd.to_datetime(drug["투약시작일자"]) - drug["index_date"]).dt.days
before = set(drug.loc[(drug["k"] >= -90) & (drug["k"] <= 0), "p"])
after_iv = set(drug.loc[(drug["k"] >= 1) & (drug["k"] <= 30) & (drug["제형분류"] == "INJECTION"), "p"])
for d in (seoul, mok):
    ps = d["p"].astype(str)
    d["amio_new"] = (ps.isin(after_iv) & ~ps.isin(before)).astype(int)
    d["af_broad"] = ((d[Y] == 1) | (d["amio_new"] == 1)).astype(int)
OUT["broader_outcome"] = {}
for name, d in (("seoul", seoul), ("mokdong", mok)):
    OUT["broader_outcome"][name] = {
        "n": int(len(d)), "ecg_af": int(d[Y].sum()), "amiodarone_new_iv": int(d["amio_new"].sum()),
        "both": int(((d[Y] == 1) & (d["amio_new"] == 1)).sum()),
        "amiodarone_without_ecg_af": int(((d[Y] == 0) & (d["amio_new"] == 1)).sum()),
        "amiodarone_without_ecg_af_no_postop_ecg": int(((d[Y] == 0) & (d["amio_new"] == 1) & (d["ecg_post"] == 0)).sum())
        if "ecg_post" in d.columns else None,
        "broad_events": int(d["af_broad"].sum())}
OUT["broader_outcome"]["mokdong"]["models"] = {mk: R.evaluate(mok["af_broad"].values, P["mokdong"][mk]) for mk in ("lr", "gbm", "simple")}
k = (mim["ecg_post"] == 1).values
OUT["broader_outcome"]["mimic"] = {
    "n": int(len(mim)), "ecg_af": int(mim[Y].sum()), "broad_events": int(mim["af_post_any"].sum()),
    "models": {mk: R.evaluate(mim["af_post_any"].values, P["mimic"][mk]) for mk in ("lr", "gbm", "simple")},
    "simple_with_postop_ecg": R.evaluate(mim[Y].values[k], P["mimic"]["simple"][k])}

# ---------- 4. decision curves and classification at fixed thresholds (same thresholds as analysis/02_models.py) ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THS = np.round(np.arange(0.02, 0.41, 0.01), 2)
nb = lambda y_, p_, t: ((p_ >= t) & (y_ == 1)).sum() / len(y_) - ((p_ >= t) & (y_ == 0)).sum() / len(y_) * t / (1 - t)
OUT["decision_curve"], OUT["thresholds_simple"] = {}, {}
for site in ("mokdong", "mimic"):
    y = D[site][Y].values
    curves = {"treat_all": [float(y.mean() - (1 - y.mean()) * t / (1 - t)) for t in THS],
              "simple": [float(nb(y, P[site]["simple"], t)) for t in THS],
              "simple_recalibrated": [float(nb(y, PRC[site]["simple"], t)) for t in THS],
              "reduced_lr": [float(nb(y, P[site]["lr"], t)) for t in THS],
              "reduced_gbm": [float(nb(y, P[site]["gbm"], t)) for t in THS]}
    OUT["decision_curve"][site] = {"threshold": [float(t) for t in THS], **curves}
    OUT["thresholds_simple"][site] = {}
    for nm, pp in (("original", P[site]["simple"]), ("recalibrated", PRC[site]["simple"])):
        OUT["thresholds_simple"][site][nm] = {}
        for t in (0.05, 0.10, 0.20):
            pos = pp >= t
            tp, fp, fn, tn = (pos & (y == 1)).sum(), (pos & (y == 0)).sum(), (~pos & (y == 1)).sum(), (~pos & (y == 0)).sum()
            OUT["thresholds_simple"][site][nm][str(t)] = {
                "flagged": int(pos.sum()), "n": int(len(y)), "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
                "ppv": float(tp / max(tp + fp, 1)), "npv": float(tn / max(tn + fn, 1))}
# Supplementary Figure S2 is drawn from the saved curves by 08_paper_tables_figures.py
for site in ("mokdong", "mimic"):
    c = OUT["decision_curve"][site]
    for k in ("simple", "simple_recalibrated", "reduced_lr", "reduced_gbm"):
        ok = [t for t, a, b in zip(c["threshold"], c[k], c["treat_all"]) if a > b and a > 0]
        print(f"DCA {site:8} {k:20} better than treat-all and treat-none at {len(ok)}/{len(THS)} thresholds; range {min(ok) if ok else '-'} to {max(ok) if ok else '-'}")
    for nm, r in OUT["thresholds_simple"][site].items():
        for t, v in r.items():
            print(f"THR {site:8} {nm:12} t={t} flagged {v['flagged']}/{v['n']} sens {v['sensitivity']:.2f} spec {v['specificity']:.2f} ppv {v['ppv']:.2f} npv {v['npv']:.2f}")

(ROOT / "results" / "outcomes_recalibration.json").write_text(json.dumps(OUT, indent=2), encoding="utf-8")

# ---------- print ----------
f2 = lambda v_: f"{v_[0]:.2f} ({v_[1]:.2f} to {v_[2]:.2f})"
for site, rr in OUT["recalibration"].items():
    for mk, r in rr.items():
        for nm in ("original", "intercept", "intercept_slope"):
            x = r[nm]
            print(f"RECAL {site:8} {mk:6} {nm:16} AUROC {f2(x['auroc'])} slope {f2(x['slope'])} O:E {f2(x['oe'])} Brier {x['brier'][0]:.4f}")
for name, r in OUT["clinical_course"].items():
    print("COURSE", name, "n", r["n"], "admission found", r["index_admission_found"])
    for lab in ("af", "no_af"):
        s = r[lab]
        print(f"   {lab:6} n={s['n']} hosp {s['hosp_days'][:3]} (n={s['hosp_days'][3]}) icu {[round(x_, 1) for x_ in s['icu_days'][:3]]} (n={s['icu_days'][3]}) "
              f"died {s['died']}/{s['died_denominator']}")
    print("   diff hosp", f2(r["hosp_days_median_difference"]), "icu", f2(r["icu_days_median_difference"]),
          "death crude OR", round(r["death"]["crude_or"], 2), "adj OR", f2(r["death"]["adjusted_or"]))
for name, r in OUT["broader_outcome"].items():
    print("BROAD", name, {k_: v_ for k_, v_ in r.items() if not isinstance(v_, dict)})
    for mk, x in r.get("models", {}).items():
        print(f"   {mk:6} AUROC {f2(x['auroc'])} slope {f2(x['slope'])} O:E {f2(x['oe'])}")
print("   mimic simple, with postop ECG:", f2(OUT["broader_outcome"]["mimic"]["simple_with_postop_ecg"]["auroc"]))
