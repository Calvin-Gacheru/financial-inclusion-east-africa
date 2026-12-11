"""Predict bank-account ownership: model comparison, held-out evaluation, error analysis.

Saves `models/inclusion_model.joblib`, `reports/metrics.json` and figures.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC, TARGET, load
from .tracking import log_run

warnings.filterwarnings("ignore", message="X does not have valid feature names")
MODEL_DIR, REPORT_DIR = Path("models"), Path("reports")
SEED = 42
FEATURES = NUMERIC + CATEGORICAL


def prep(scale: bool) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def candidates() -> dict[str, Pipeline]:
    return {
        "baseline_prior": Pipeline([("prep", prep(False)),
                                    ("clf", DummyClassifier(strategy="prior"))]),
        "logistic_regression": Pipeline([("prep", prep(True)),
                                         ("clf", LogisticRegression(C=1.0, max_iter=3000))]),
        "random_forest": Pipeline([("prep", prep(False)), ("clf", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, n_jobs=1, random_state=SEED))]),
        "lightgbm": Pipeline([("prep", prep(False)), ("clf", LGBMClassifier(
            n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            n_jobs=1, random_state=SEED, verbose=-1))]),
    }


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    df = load()
    X, y = df[FEATURES], df[TARGET]
    # Stratify on country x target so each country is represented in the same proportions.
    strata = df["country"] + "_" + y.astype(str)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=strata,
                                              random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    board = []
    for name, pipe in candidates().items():
        s = cross_validate(pipe, X_tr, y_tr, cv=cv, n_jobs=-1,
                           scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"})
        board.append({"model": name, "cv_roc_auc": s["test_roc_auc"].mean(),
                      "cv_roc_auc_std": s["test_roc_auc"].std(),
                      "cv_pr_auc": s["test_pr_auc"].mean()})
        print(f"{name:20s} ROC-AUC {board[-1]['cv_roc_auc']:.3f} "
              f"PR-AUC {board[-1]['cv_pr_auc']:.3f}")
    board = pd.DataFrame(board).sort_values("cv_pr_auc", ascending=False)
    best = board.iloc[0]["model"]

    # Decision threshold that maximises F1 on out-of-fold predictions (never on test).
    oof = cross_val_predict(candidates()[best], X_tr, y_tr, cv=cv, method="predict_proba",
                            n_jobs=-1)[:, 1]
    grid = np.linspace(0.05, 0.9, 86)
    thr = float(grid[np.argmax([f1_score(y_tr, oof >= t) for t in grid])])

    model = clone(candidates()[best]).fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    pred = (p >= thr).astype(int)
    te = X_te.assign(y=y_te.values, p=p, pred=pred)
    by_country = {c: {"n": int(len(g)), "banked_rate": round(float(g.y.mean()), 3),
                      "roc_auc": round(float(roc_auc_score(g.y, g.p)), 3),
                      "mean_predicted": round(float(g.p.mean()), 3)}
                  for c, g in te.groupby("country")}

    imp = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                 random_state=SEED, n_jobs=-1)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)

    metrics = {
        "best_model": best,
        "n_train": len(X_tr), "n_test": len(X_te),
        "test_banked_rate": round(float(y_te.mean()), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, p)), 4),
        "test_pr_auc": round(float(average_precision_score(y_te, p)), 4),
        "f1_threshold": round(thr, 3),
        "test_f1": round(float(f1_score(y_te, pred)), 4),
        "test_precision": round(float(y_te[pred == 1].mean()), 4),
        "test_recall": round(float(pred[y_te.values == 1].mean()), 4),
        "per_country": by_country,
        "worst_country_roc_auc": min(v["roc_auc"] for v in by_country.values()),
        "permutation_importance": importance.round(4).to_dict(),
        "leaderboard": board.round(4).to_dict(orient="records"),
    }
    joblib.dump({"pipeline": model, "threshold": thr, "metrics": metrics},
                MODEL_DIR / "inclusion_model.joblib")
    te.to_csv(MODEL_DIR / "test_predictions.csv", index=False)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for c, g in te.groupby("country"):
        RocCurveDisplay.from_predictions(g.y, g.p, name=c, ax=axes[0])
    axes[0].set_title("ROC by country (test set)")
    CalibrationDisplay.from_predictions(y_te, p, n_bins=10, ax=axes[1], name=best)
    axes[1].set_title("Calibration (test set)")
    top = importance[::-1]
    axes[2].barh(top.index, top.values, color="#2a9d8f")
    axes[2].set_title("Permutation importance (drop in ROC-AUC)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_evaluation.png", dpi=150)
    ref = X_tr.sample(min(5000, len(X_tr)), random_state=SEED)
    ref.assign(score=model.predict_proba(ref)[:, 1]).to_csv(
        MODEL_DIR / "reference_features.csv", index=False)
    log_run(
        experiment="financial-inclusion", run_name=best,
        params={"model": best, "features": FEATURES, "split": "80/20 stratified country x target",
                "cv_folds": 5, "seed": SEED, "threshold": round(thr, 3),
                **{f"clf.{k}": v for k, v in model.named_steps["clf"].get_params().items()
                   if isinstance(v, int | float | str) and v is not None}},
        metrics={k: v for k, v in metrics.items() if k != "leaderboard"},
        artifacts=[REPORT_DIR / "metrics.json", REPORT_DIR / "model_evaluation.png"],
        sk_model=model, registered_name="financial-inclusion-propensity",
    )
    print(json.dumps({k: v for k, v in metrics.items()
                      if k not in ("leaderboard", "permutation_importance")}, indent=2))


if __name__ == "__main__":
    main()
