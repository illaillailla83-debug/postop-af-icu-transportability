"""Agreement between models and bootstrap stability of predictor importance (reduced model, 63 predictors).

  gradient boosting : mean absolute SHAP value in the Mokdong validation data
  logistic model    : absolute standardised coefficient (per 1 SD; missing indicators listed separately)
Stability: the development data (Seoul) are resampled with replacement B times, both models are refitted with the
hyperparameters fixed at the values chosen in 05_reduced_model.py, and importance ranks are recomputed.
Descriptive only; the models that are reported and validated are not changed.

Outputs: results/reduced_importance_stability.csv, results/reduced_importance_agreement.json
"""
import importlib.util
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

B = 200
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reduced", ROOT / "analysis" / "05_reduced_model.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
art = joblib.load(ROOT / "derived" / "reduced_model.joblib")
feats, a = art["feats"], art["main"]
rng = np.random.default_rng(R.SEED)

c = pd.read_csv(ROOT / "derived" / "cohort.csv")
c = c[c["included"] == 1].copy()
c["surg_group"] = c["surg_group"].replace({"transplant": "general", "other": "general"})
c = R.harmonise(c)
dev = c[c["hospital"] == "Seoul"].reset_index(drop=True)
val = c[c["hospital"] == "Mokdong"].reset_index(drop=True)


def shap_imp(model):
    sv = shap.TreeExplainer(model).shap_values(val[feats])
    sv = sv[1] if isinstance(sv, list) else sv
    return pd.Series(np.abs(sv).mean(0), index=feats)


def lr_coef(pipe, cols):
    return pd.Series(pipe[-1].coef_[0], index=cols)


# ---- fitted models
imp_gbm = shap_imp(a["gbm"])
coef = lr_coef(a["lr"], a["lr_columns"])
C = float(a["lr"][-1].C_[0])

# ---- bootstrap refits
ranks_g, ranks_l, coefs = [], [], []
for b in range(B):
    d = dev.iloc[rng.integers(0, len(dev), len(dev))].reset_index(drop=True)
    g = lgb.LGBMClassifier(**a["lgb_params"], subsample_freq=1, random_state=R.SEED + b, verbose=-1, n_jobs=-1).fit(d[feats], d[R.Y])
    ranks_g.append(shap_imp(g).rank(ascending=False))
    med = R.medians_of(d, feats)
    X = R.lr_matrix(d, med, feats).reindex(columns=a["lr_columns"], fill_value=0)
    p = make_pipeline(StandardScaler(), LogisticRegression(C=C, penalty="l2", max_iter=5000)).fit(X, d[R.Y])
    cb = lr_coef(p, a["lr_columns"])
    coefs.append(cb)
    ranks_l.append(cb[feats].abs().rank(ascending=False))
RG, RL, CB = pd.DataFrame(ranks_g), pd.DataFrame(ranks_l), pd.DataFrame(coefs)

out = pd.DataFrame({"feature": feats})
out["gbm_mean_abs_shap"] = imp_gbm.values
out["gbm_rank"] = imp_gbm.rank(ascending=False).astype(int).values
out["gbm_rank_lo"], out["gbm_rank_hi"] = RG.quantile(0.025).values, RG.quantile(0.975).values
out["gbm_top5_pct"], out["gbm_top10_pct"] = (100 * (RG <= 5).mean()).values, (100 * (RG <= 10).mean()).values
out["lr_std_coef"] = coef[feats].values
out["lr_or_per_sd"] = np.exp(coef[feats].values)
out["lr_coef_lo"], out["lr_coef_hi"] = CB[feats].quantile(0.025).values, CB[feats].quantile(0.975).values
out["lr_sign_same_pct"] = (100 * (np.sign(CB[feats]) == np.sign(coef[feats])).mean()).values
out["lr_rank"] = coef[feats].abs().rank(ascending=False).astype(int).values
out["lr_rank_lo"], out["lr_rank_hi"] = RL.quantile(0.025).values, RL.quantile(0.975).values
out["lr_top10_pct"] = (100 * (RL <= 10).mean()).values
miss = [x for x in a["lr_columns"] if x.endswith("_missing")]
out["lr_missing_indicator_coef"] = [coef.get(f"{f}_missing", np.nan) for f in feats]
out = out.sort_values("gbm_rank").reset_index(drop=True)
out.to_csv(ROOT / "results" / "reduced_importance_stability.csv", index=False)

rho = spearmanr(out["gbm_mean_abs_shap"], out["lr_std_coef"].abs()).correlation
top10_g, top10_l = set(out.nsmallest(10, "gbm_rank")["feature"]), set(out.nsmallest(10, "lr_rank")["feature"])
summary = {"bootstraps": B, "spearman_gbm_shap_vs_lr_abs_coef": float(rho), "top10_overlap": sorted(top10_g & top10_l),
           "top10_gbm_only": sorted(top10_g - top10_l), "top10_lr_only": sorted(top10_l - top10_g),
           "lr_C": C, "lr_missing_indicators": {k: float(coef[k]) for k in miss}}
(ROOT / "results" / "reduced_importance_agreement.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
pd.set_option("display.width", 250)
print(out.head(20).round(2).to_string(index=False))
print("\nLR top 12 by |standardised coefficient|:")
print(out.sort_values("lr_rank").head(12)[["feature", "lr_std_coef", "lr_or_per_sd", "lr_coef_lo", "lr_coef_hi", "lr_sign_same_pct",
                                              "lr_rank_lo", "lr_rank_hi", "gbm_rank"]].round(2).to_string(index=False))
print(json.dumps(summary, indent=2))
