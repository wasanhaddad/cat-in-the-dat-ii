import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# ensure src is in sys.path
this_dir = Path(__file__).resolve().parent
sys.path.append(str(this_dir))

# import feature_engineering output
import feature_engineering as fe

# local copies
X_train = fe.X_train.copy()
X_val   = fe.X_val.copy()
y_train = fe.y_train.copy()
y_val   = fe.y_val.copy()
X_test  = fe.test.copy()

PROJECT_ROOT = this_dir.parent

print("Shapes (final):")
print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)


# CV helper
def run_stratified_cv(model_cls, model_name, params=None, n_splits=5, random_state=42):
    print(f"\nRunning {model_name} CV (n_splits={n_splits}) ...")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_scores = []
    fold = 0

    for tr_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        model = model_cls(**params) if params else model_cls()

        model.fit(X_tr, y_tr)
        preds = model.predict_proba(X_va)[:, 1]

        score = roc_auc_score(y_va, preds)
        cv_scores.append(score)
        fold += 1
        print(f"  Fold {fold} AUC: {score:.5f}")

    mean_auc = float(np.mean(cv_scores))
    std_auc  = float(np.std(cv_scores))
    print(f"{model_name} CV AUC: {mean_auc:.5f} ± {std_auc:.5f}")
    return mean_auc, std_auc


# params
lgb_params = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "objective": "binary",
    "random_state": 42,
    "n_jobs": -1,
}

xgb_params = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "auc",
}

# CV
lgb_cv_mean, lgb_cv_std = run_stratified_cv(LGBMClassifier, "LightGBM", lgb_params)
xgb_cv_mean, xgb_cv_std = run_stratified_cv(XGBClassifier, "XGBoost", xgb_params)


# final models
def fit_and_eval(model_cls, params, name):
    print(f"\nTraining final {name} on X_train (no CV folds) ...")
    model = model_cls(**params)

    model.fit(X_train, y_train)
    val_preds = model.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_preds)
    print(f"{name} validation AUC: {val_auc:.5f}")
    return model, val_auc


lgb_model, lgb_val_auc = fit_and_eval(LGBMClassifier, lgb_params, "LightGBM")
xgb_model, xgb_val_auc = fit_and_eval(XGBClassifier, xgb_params, "XGBoost")


# pick best
if lgb_val_auc >= xgb_val_auc:
    best_model = lgb_model
    best_name = "LightGBM"
    best_val_auc = lgb_val_auc
else:
    best_model = xgb_model
    best_name = "XGBoost"
    best_val_auc = xgb_val_auc

print(f"\nBest model: {best_name} (validation AUC = {best_val_auc:.5f})")


# save models
models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(lgb_model, models_dir / "lgbm_model.pkl")
joblib.dump(xgb_model, models_dir / "xgb_model.pkl")
joblib.dump(best_model, models_dir / "best_model.pkl")
print("Saved models to models/")


# submission
test_ids = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")["id"]
print("Predicting test set with best model...")

test_preds = best_model.predict_proba(X_test)[:, 1]
sub = pd.DataFrame({"id": test_ids, "target": test_preds})

out_path = PROJECT_ROOT / "data" / "submission.csv"
sub.to_csv(out_path, index=False)

print(f"Saved submission to {out_path}")
print("\nDone.")
