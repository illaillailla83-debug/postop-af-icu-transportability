"""Reduced model for external validation in MIMIC-IV (pre-specified in mimic/사전계획서_외부검증.md, fixed 2026-12-01).

Uses only predictors that can be built with the same meaning in the two Ewha hospitals and in MIMIC-IV.
Developed in the Seoul hospital with the same procedures, search space and seed as 02_models.py; applied unchanged to
the Mokdong hospital here and to MIMIC-IV in mimic/02_validate.py.

Outputs: derived/reduced_model.joblib (models, column order, imputation medians), results/reduced_metrics.json
"""
import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 20261111
ROOT = Path(__file__).resolve().parents[1]
DER, RES = ROOT / "derived", ROOT / "results"
rng = np.random.default_rng(SEED)
Y = "af_post"
TROP_FLOOR = 0.01            # ng/mL; harmonises high-sensitivity troponin T with the MIMIC-IV assay

NUM = ["age", "bmi", "hr_max", "hr_mean", "sbp_min", "sbp_mean", "dbp_mean", "rr_max", "temp_max", "spo2_min",
       "creatinine", "bun", "haemoglobin", "wbc", "platelet", "sodium", "potassium", "magnesium", "albumin",
       "log_troponin_t", "log_nt_probnp", "log_tsh",
       "echo_pre_lvef", "echo_pre_lvedd", "echo_pre_la_ap", "echo_pre_e_over_e"]
BIN = ["female", "emergency", "er_admission", "vasoactive_day0", "hypertension", "diabetes", "heart_failure",
       "ischaemic_heart_disease", "valvular_disease", "cerebrovascular_disease", "copd", "ckd", "thyroid_disease",
       "ecg_pre", "ecg_sinus_tachycardia", "ecg_sinus_bradycardia", "ecg_pac", "ecg_pvc", "ecg_la_abnormality", "ecg_lvh",
       "ecg_rbbb", "ecg_lbbb", "ecg_av_block", "ecg_long_qt", "ecg_st_t", "ecg_infarct", "ecg_low_voltage", "ecg_paced",
       "ecg_flutter", "echo_pre", "echo_pre_rwma_yes", "echo_pre_mr_mod"]
GROUPS = ["cardiac", "aortic_vascular", "thoracic", "neurosurgery", "orthopaedic"]      # reference: general or other
CAT = [f"grp_{g}" for g in GROUPS]
FEATS = NUM + BIN + CAT
NO_TROP = [f for f in FEATS if f != "log_troponin_t"]


def harmonise(df):
    """Derived columns shared by the Ewha and MIMIC-IV feature tables."""
    df = df.copy()
    df["log_troponin_t"] = np.log(df["troponin_t"].clip(lower=TROP_FLOOR))
    df["log_nt_probnp"] = np.log(df["nt_probnp"])
    df["log_tsh"] = np.log(df["tsh"])
    for g in GROUPS:
        df[f"grp_{g}"] = (df["surg_group"] == g).astype(int)
    return df


def lr_matrix(df, medians, feats):
    X = df[feats].copy()
    for col in [c for c in feats if c in NUM]:
        if col in medians["has_missing"]:
            X[f"{col}_missing"] = df[col].isna().astype(int)
        X[col] = df[col].fillna(medians["median"][col])
    return X


def medians_of(train, feats):
    num = [c for c in feats if c in NUM]
    return {"median": {c: float(train[c].median()) for c in num}, "has_missing": [c for c in num if train[c].isna().any()]}


def fit_lr(train, feats):
    med = medians_of(train, feats)
    m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 1, 15), cv=5, penalty="l2",
                                                             scoring="neg_log_loss", max_iter=5000, random_state=SEED))
    m.fit(lr_matrix(train, med, feats), train[Y])
    return m, med


def tune_lgb(train, feats):
    space = {"num_leaves": [4, 8, 16, 31], "learning_rate": [0.01, 0.02, 0.05], "n_estimators": [200, 400, 800],
             "min_child_samples": [20, 50, 100], "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.5, 0.7, 0.9],
             "reg_lambda": [0, 1, 5, 10]}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    best, best_loss = None, np.inf
    for p in ParameterSampler(space, n_iter=30, random_state=SEED):
        m = lgb.LGBMClassifier(**p, subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=-1)
        pr = cross_val_predict(m, train[feats], train[Y], cv=cv, method="predict_proba")[:, 1]
        loss = brier_score_loss(train[Y], pr)
        if loss < best_loss:
            best, best_loss = p, loss
    return best


def fit_lgb(train, feats, params):
    return lgb.LGBMClassifier(**params, subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=-1).fit(train[feats], train[Y])


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def point(y, p):
    lp = logit(p).reshape(-1, 1)
    slope = LogisticRegression(C=1e9, max_iter=1000).fit(lp, y).coef_[0, 0]
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp[:, 0])))
        a += (y - q).sum() / (q * (1 - q)).sum()
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "citl": a, "slope": slope, "oe": y.mean() / p.mean()}


def evaluate(y, p, n_boot=1000):
    y, p = np.asarray(y), np.asarray(p)
    est, boots = point(y, p), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(i)):
            continue
        boots.append(point(y[i], p[i]))
    b = pd.DataFrame(boots)
    out = {"n": int(len(y)), "events": int(y.sum())}
    for k, v in est.items():
        out[k] = [float(v), float(b[k].quantile(0.025)), float(b[k].quantile(0.975))]
    return out


if __name__ == "__main__":
    c = pd.read_csv(DER / "cohort.csv", parse_dates=["index_date"])
    c = c[c["included"] == 1].reset_index(drop=True)
    # six surgical groups: transplant is merged into general/other because MIMIC-IV has no transplant service
    c["surg_group"] = c["surg_group"].replace({"transplant": "general", "other": "general"})
    c = harmonise(c)
    dev = c[c["hospital"] == "Seoul"].reset_index(drop=True)
    val = c[c["hospital"] == "Mokdong"].reset_index(drop=True)
    M = {"design": {"dev_n": len(dev), "dev_events": int(dev[Y].sum()), "val_n": len(val), "val_events": int(val[Y].sum()),
                    "n_candidate_predictors": len(FEATS), "seed": SEED, "troponin_floor": TROP_FLOOR,
                    "troponin_below_floor_dev": float((dev["troponin_t"] < TROP_FLOOR).sum() / dev["troponin_t"].notna().sum())}}
    art, cv = {"feats": FEATS, "feats_no_troponin": NO_TROP}, StratifiedKFold(5, shuffle=True, random_state=SEED)
    for tag, feats in (("main", FEATS), ("no_troponin", NO_TROP)):
        params = tune_lgb(dev, feats)
        lr, med = fit_lr(dev, feats)
        gbm = fit_lgb(dev, feats, params)
        art[tag] = {"lr": lr, "medians": med, "gbm": gbm, "lgb_params": params,
                    "lr_columns": list(lr_matrix(dev, med, feats).columns)}
        p_lr_cv, p_gbm_cv = np.zeros(len(dev)), np.zeros(len(dev))
        for tr, te in cv.split(dev, dev[Y]):
            m, md = fit_lr(dev.iloc[tr], feats)
            p_lr_cv[te] = m.predict_proba(lr_matrix(dev.iloc[te], md, feats))[:, 1]
            p_gbm_cv[te] = fit_lgb(dev.iloc[tr], feats, params).predict_proba(dev.iloc[te][feats])[:, 1]
        p_lr = lr.predict_proba(lr_matrix(val, med, feats))[:, 1]
        p_gbm = gbm.predict_proba(val[feats])[:, 1]
        M[tag] = {"lgb_params": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in params.items()},
                  "lr_C": float(lr[-1].C_[0]), "lr_parameters": len(art[tag]["lr_columns"]),
                  "internal_cv": {"lr": evaluate(dev[Y], p_lr_cv), "gbm": evaluate(dev[Y], p_gbm_cv)},
                  "mokdong": {"lr": evaluate(val[Y], p_lr), "gbm": evaluate(val[Y], p_gbm)}}
        for k, v in (("internal_cv", M[tag]["internal_cv"]), ("mokdong", M[tag]["mokdong"])):
            for mn in ("lr", "gbm"):
                r = v[mn]
                print(f"{tag:11} {k:11} {mn:3} n={r['n']} ev={r['events']} AUROC {r['auroc'][0]:.3f} ({r['auroc'][1]:.3f}-{r['auroc'][2]:.3f}) "
                      f"slope {r['slope'][0]:.2f} O:E {r['oe'][0]:.2f}")
    joblib.dump(art, DER / "reduced_model.joblib")
    (RES / "reduced_metrics.json").write_text(json.dumps(M, indent=2), encoding="utf-8")
    print("predictors", len(FEATS), "| troponin below floor (dev, of measured):", round(M["design"]["troponin_below_floor_dev"], 3),
          "| troponin median (dev):", round(float(dev["troponin_t"].median()), 4))
