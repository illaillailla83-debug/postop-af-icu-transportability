"""Develop (Seoul) and validate (Mokdong) prediction models for new-onset postoperative AF.

Outputs: derived/predictions.csv, results/metrics.json, results/shap_importance.csv,
         results/lr_coefficients.csv, results/dca.csv, results/calibration.csv
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.feature_extraction.text import TfidfVectorizer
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

c = pd.read_csv(DER / "cohort.csv", parse_dates=["index_date"])
c = c[c["included"] == 1].reset_index(drop=True)
for col in ("troponin_t", "nt_probnp", "tsh"):
    c[f"log_{col}"] = np.log(c[col])

NUM = ["age", "op_minutes", "asa", "potassium", "magnesium", "log_troponin_t", "log_nt_probnp", "log_tsh",
       "echo_pre_lvef", "echo_pre_lvedd", "echo_pre_la_ap", "echo_pre_e_over_e", "echo_pre_rvsp",
       # added in the second extract (vital signs on day 0, body size, routine laboratory values)
       "hr_max", "hr_mean", "sbp_min", "sbp_mean", "dbp_mean", "rr_max", "temp_max", "spo2_min", "bmi",
       "creatinine", "egfr", "bun", "haemoglobin", "wbc", "platelet", "sodium", "albumin"]
BIN = ["female", "emergency", "general_anaesthesia", "er_admission", "endovascular", "hypertension", "diabetes",
       "heart_failure", "ischaemic_heart_disease", "valvular_disease", "cerebrovascular_disease", "copd", "ckd",
       "thyroid_disease", "beta_blocker", "amiodarone", "digoxin", "diltiazem", "vasoactive_day0", "ecg_pre",
       "ecg_sinus_tachycardia", "ecg_sinus_bradycardia", "ecg_pac", "ecg_pvc", "ecg_la_abnormality", "ecg_lvh",
       "ecg_rbbb", "ecg_lbbb", "ecg_av_block", "ecg_long_qt", "ecg_st_t", "ecg_infarct", "ecg_low_voltage",
       "ecg_paced", "ecg_flutter", "echo_pre", "echo_pre_rwma_yes", "echo_pre_mr_mod",
       "hx_recorded", "hx_heart_disease", "hx_lung_disease", "hx_cancer", "smoker", "smoking_recorded"]
GROUPS = ["aortic_vascular", "cardiac", "thoracic", "neurosurgery", "orthopaedic", "transplant", "general"]  # ref: other
for g in GROUPS:
    c[f"grp_{g}"] = (c["surg_group"] == g).astype(int)
CAT = [f"grp_{g}" for g in GROUPS]
FEATS = NUM + BIN + CAT
Y = "af_post"


def lr_matrix(df, ref):
    """Median imputation (reference medians) plus missing indicators for incompletely observed numerics."""
    X = df[FEATS].copy()
    for col in NUM:
        if ref[col].isna().any():
            X[f"{col}_missing"] = df[col].isna().astype(int)
        X[col] = df[col].fillna(ref[col].median())
    return X


def fit_lr(train):
    X = lr_matrix(train, train)
    m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 1, 15), cv=5, penalty="l2",
                                                             scoring="neg_log_loss", max_iter=5000, random_state=SEED))
    m.fit(X, train[Y])
    return m, list(X.columns)


def tune_lgb(train):
    space = {"num_leaves": [4, 8, 16, 31], "learning_rate": [0.01, 0.02, 0.05], "n_estimators": [200, 400, 800],
             "min_child_samples": [20, 50, 100], "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.5, 0.7, 0.9],
             "reg_lambda": [0, 1, 5, 10]}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    best, best_loss = None, np.inf
    for p in ParameterSampler(space, n_iter=30, random_state=SEED):
        m = lgb.LGBMClassifier(**p, subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=-1)
        pr = cross_val_predict(m, train[FEATS], train[Y], cv=cv, method="predict_proba")[:, 1]
        loss = brier_score_loss(train[Y], pr)
        if loss < best_loss:
            best, best_loss = p, loss
    return best


def fit_lgb(train, params):
    m = lgb.LGBMClassifier(**params, subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=-1)
    m.fit(train[FEATS], train[Y])
    return m


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib(y, p):
    lp = logit(p).reshape(-1, 1)
    slope_m = LogisticRegression(C=1e9, max_iter=1000).fit(lp, y)
    # calibration-in-the-large: intercept with slope fixed at 1 (Newton iterations)
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp[:, 0])))
        a += (y - q).sum() / (q * (1 - q)).sum()
    return a, slope_m.coef_[0, 0], slope_m.intercept_[0]


def point(y, p):
    a, slope, _ = calib(y, p)
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "citl": a, "slope": slope, "oe": y.mean() / p.mean()}


def evaluate(y, p, n_boot=1000):
    y, p = np.asarray(y), np.asarray(p)
    est = point(y, p)
    boots = []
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


def auc_diff(y, p1, p0, n_boot=1000):
    y, p1, p0 = map(np.asarray, (y, p1, p0))
    d = roc_auc_score(y, p1) - roc_auc_score(y, p0)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(i)):
            continue
        bs.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
    return [float(d), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def recalibrate(y_fit, p_fit):
    return LogisticRegression(C=1e9, max_iter=1000).fit(logit(p_fit).reshape(-1, 1), y_fit)


dev = c[c["hospital"] == "Seoul"].reset_index(drop=True)
val = c[c["hospital"] == "Mokdong"].reset_index(drop=True)
M = {"design": {"dev_n": len(dev), "dev_events": int(dev[Y].sum()), "val_n": len(val), "val_events": int(val[Y].sum()),
                "n_candidate_predictors": len(FEATS), "seed": SEED}}

# ---- main models -----------------------------------------------------------------------------
params = tune_lgb(dev)
M["lgb_params"] = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in params.items()}
lr, lr_cols = fit_lr(dev)
gbm = fit_lgb(dev, params)
val["p_lr"] = lr.predict_proba(lr_matrix(val, dev))[:, 1]
val["p_gbm"] = gbm.predict_proba(val[FEATS])[:, 1]

# internal validation: 5-fold cross-validated predictions in the development hospital
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
dev["p_lr_cv"], dev["p_gbm_cv"] = np.nan, np.nan
for tr, te in cv.split(dev, dev[Y]):
    m, _ = fit_lr(dev.iloc[tr])
    dev.loc[te, "p_lr_cv"] = m.predict_proba(lr_matrix(dev.iloc[te], dev.iloc[tr]))[:, 1]
    dev.loc[te, "p_gbm_cv"] = fit_lgb(dev.iloc[tr], params).predict_proba(dev.iloc[te][FEATS])[:, 1]

# temporal validation within the development hospital (first 75% vs last 25% by index date)
d2 = dev.sort_values("index_date").reset_index(drop=True)
cut = int(len(d2) * 0.75)
early, late = d2.iloc[:cut], d2.iloc[cut:].copy()
m, _ = fit_lr(early)
late["p_lr"] = m.predict_proba(lr_matrix(late, early))[:, 1]
late["p_gbm"] = fit_lgb(early, params).predict_proba(late[FEATS])[:, 1]
M["temporal_split_date"] = str(late["index_date"].min().date())

M["performance"] = {
    "internal_cv": {"lr": evaluate(dev[Y], dev["p_lr_cv"]), "gbm": evaluate(dev[Y], dev["p_gbm_cv"])},
    "temporal": {"lr": evaluate(late[Y], late["p_lr"]), "gbm": evaluate(late[Y], late["p_gbm"])},
    "geographic": {"lr": evaluate(val[Y], val["p_lr"]), "gbm": evaluate(val[Y], val["p_gbm"])},
}
M["performance"]["geographic"]["auroc_diff_gbm_minus_lr"] = auc_diff(val[Y], val["p_gbm"], val["p_lr"])

# recalibration in the validation hospital (intercept and slope), reported as an updating step
for k in ("lr", "gbm"):
    r = recalibrate(val[Y], val[f"p_{k}"])
    val[f"p_{k}_recal"] = r.predict_proba(logit(val[f"p_{k}"]).reshape(-1, 1))[:, 1]
    M["performance"]["geographic"][f"{k}_recalibrated"] = evaluate(val[Y], val[f"p_{k}_recal"])

# ---- sensitivity analyses in the validation hospital -----------------------------------------
subsets = {
    "ecg_post_only": val["ecg_post"] == 1, "non_cardiac": val["surg_cardiac"] == 0, "cardiac_aortic": val["surg_cardiac"] == 1,
    "emergency": val["emergency"] == 1, "elective": val["emergency"] == 0, "female": val["female"] == 1, "male": val["female"] == 0,
}
M["sensitivity"] = {}
for name, mask in subsets.items():
    sub = val[mask]
    if sub[Y].sum() >= 20:
        M["sensitivity"][name] = {"lr": evaluate(sub[Y], sub["p_lr"]), "gbm": evaluate(sub[Y], sub["p_gbm"])}
    else:
        M["sensitivity"][name] = {"n": int(len(sub)), "events": int(sub[Y].sum()), "note": "fewer than 20 events; not evaluated"}
M["sensitivity"]["raw_label"] = {"lr": evaluate(val["af_post_raw"], val["p_lr"]), "gbm": evaluate(val["af_post_raw"], val["p_gbm"])}

# swapped hospitals: develop in Mokdong, validate in Seoul
p_sw = tune_lgb(val)
m, _ = fit_lr(val)
sw_lr = m.predict_proba(lr_matrix(dev, val))[:, 1]
sw_gbm = fit_lgb(val, p_sw).predict_proba(dev[FEATS])[:, 1]
M["sensitivity"]["swapped_hospitals"] = {"lr": evaluate(dev[Y], sw_lr), "gbm": evaluate(dev[Y], sw_gbm)}

# ---- incremental value of report text ---------------------------------------------------------
def text_of(df):
    return (df["ecg_txt_pre"].fillna("") + " " + df["echo_txt_pre"].fillna("")).str.replace(r"-?\d+:", " ", regex=True)


tf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=20, max_features=5000, token_pattern=r"[A-Za-z]{2,}")
txt_model = make_pipeline(tf, LogisticRegression(C=0.5, max_iter=3000))
dev["text_score"] = cross_val_predict(txt_model, text_of(dev), dev[Y], cv=cv, method="predict_proba")[:, 1]
txt_model.fit(text_of(dev), dev[Y])
val["text_score"] = txt_model.predict_proba(text_of(val))[:, 1]
FE2 = FEATS + ["text_score"]
g2 = lgb.LGBMClassifier(**params, subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=-1).fit(dev[FE2], dev[Y])
val["p_gbm_text"] = g2.predict_proba(val[FE2])[:, 1]
M["text"] = {"text_only": evaluate(val[Y], val["text_score"]), "gbm_plus_text": evaluate(val[Y], val["p_gbm_text"]),
             "auroc_diff_plus_text_minus_gbm": auc_diff(val[Y], val["p_gbm_text"], val["p_gbm"])}

# ---- decision curve, calibration curve, risk groups ------------------------------------------
ths = np.round(np.arange(0.02, 0.41, 0.01), 2)
rows = []
y = val[Y].values
for t in ths:
    row = {"threshold": t, "treat_all": y.mean() - (1 - y.mean()) * t / (1 - t), "treat_none": 0.0}
    for k in ("lr", "gbm", "lr_recal", "gbm_recal"):
        pos = val[f"p_{k}"].values >= t
        row[k] = (pos & (y == 1)).sum() / len(y) - (pos & (y == 0)).sum() / len(y) * t / (1 - t)
    rows.append(row)
pd.DataFrame(rows).to_csv(RES / "dca.csv", index=False)

rows = []
for k in ("lr", "gbm"):
    q = pd.qcut(val[f"p_{k}"], 10, labels=False, duplicates="drop")
    g = val.groupby(q).agg(pred=(f"p_{k}", "mean"), obs=(Y, "mean"), n=(Y, "size"), events=(Y, "sum")).reset_index(drop=True)
    g["model"] = k
    rows.append(g)
pd.concat(rows).to_csv(RES / "calibration.csv", index=False)

thr = {}
for t in (0.05, 0.10, 0.20):
    pos = val["p_gbm"] >= t
    tp, fp, fn, tn = (pos & (y == 1)).sum(), (pos & (y == 0)).sum(), (~pos & (y == 1)).sum(), (~pos & (y == 0)).sum()
    thr[str(t)] = {"flagged": int(pos.sum()), "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
                   "ppv": float(tp / max(tp + fp, 1)), "npv": float(tn / max(tn + fn, 1))}
M["thresholds_gbm_validation"] = thr

# ---- explanations ------------------------------------------------------------------------------
sv = shap.TreeExplainer(gbm).shap_values(val[FEATS])
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.DataFrame({"feature": FEATS, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
imp.to_csv(RES / "shap_importance.csv", index=False)
np.save(DER / "shap_values.npy", sv)
val[FEATS].to_csv(DER / "shap_features.csv", index=False)
coef = pd.DataFrame({"feature": lr_cols, "std_coef": lr[-1].coef_[0]})
coef["odds_ratio_per_sd"] = np.exp(coef["std_coef"])
coef.sort_values("std_coef", key=np.abs, ascending=False).to_csv(RES / "lr_coefficients.csv", index=False)
M["lr_C"] = float(lr[-1].C_[0])

# ---- sample size (Riley et al. criteria for binary outcomes) --------------------------------
phi, n, P = dev[Y].mean(), len(dev), len(lr_cols)
lnl0 = n * (phi * np.log(phi) + (1 - phi) * np.log(1 - phi))
r2max = 1 - np.exp(2 * lnl0 / n)
r2 = 0.15 * r2max
S = 0.9
n1 = P / ((S - 1) * np.log(1 - r2 / S))
S2 = r2 / (r2 + 0.05 * r2max)
n2 = P / ((S2 - 1) * np.log(1 - r2 / S2))
n3 = (1.96 / 0.05) ** 2 * phi * (1 - phi)
M["sample_size"] = {"parameters": int(P), "outcome_proportion": float(phi), "max_r2_cs": float(r2max), "assumed_r2_cs": float(r2),
                    "n_shrinkage_0.9": float(n1), "n_optimism_0.05": float(n2), "n_intercept_0.05": float(n3),
                    "required_n": float(max(n1, n2, n3)), "available_n": int(n), "events_per_parameter": float(dev[Y].sum() / P)}

pd.concat([dev.assign(set="development")[["p", "set", Y, "p_lr_cv", "p_gbm_cv"]],
           val.assign(set="validation")[["p", "set", Y, "p_lr", "p_gbm", "p_lr_recal", "p_gbm_recal", "p_gbm_text", "text_score"]]]
          ).to_csv(DER / "predictions.csv", index=False)
(RES / "metrics.json").write_text(json.dumps(M, indent=2), encoding="utf-8")
for k, v in M["performance"].items():
    for mname in ("lr", "gbm"):
        r = v[mname]
        print(f"{k:11} {mname:3} n={r['n']} ev={r['events']} AUROC {r['auroc'][0]:.3f} ({r['auroc'][1]:.3f}-{r['auroc'][2]:.3f}) "
              f"AUPRC {r['auprc'][0]:.3f} Brier {r['brier'][0]:.3f} CITL {r['citl'][0]:.2f} slope {r['slope'][0]:.2f} O:E {r['oe'][0]:.2f}")
print("sens:", {k: (round(v['gbm']['auroc'][0], 3) if 'gbm' in v else v) for k, v in M["sensitivity"].items()})
print("text:", {k: (v['auroc'][0] if isinstance(v, dict) else v) for k, v in M["text"].items()})
print("sample size:", M["sample_size"])
print(imp.head(15).to_string(index=False))
