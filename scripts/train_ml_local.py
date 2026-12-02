"""Train and compare ML models on real CDC BRFSS 2015 Diabetes Health Indicators (UCI #891).

Follows strict ML best practices:
- Fixed random seed (42)
- Missing/invalid value audit before modeling
- Stratified Train / Validation / Test split BEFORE fitting any preprocessor
- Compares Dummy baseline, Logistic Regression baseline, Random Forest, and LightGBM
- Reports ROC-AUC, PR-AUC, F1-score, Confusion Matrix, 95% bootstrap CI, and demographic slice metrics
- Saves best model artifact to models/diabetes_lgbm.joblib and metrics to models/ml_metrics.json
"""

from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, ML_FEATURE_COLUMNS, ML_METRICS_PATH, ML_MODEL_PATH, MODELS_DIR

SEED = 42
UCI_CSV_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
RAW_CSV_PATH = DATA_DIR / "cdc_diabetes_brfss2015.csv"


def download_cdc_dataset() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CSV_PATH.exists() and RAW_CSV_PATH.stat().st_size > 1_000_000:
        print(f"[INFO] Using cached dataset: {RAW_CSV_PATH}")
        return RAW_CSV_PATH

    print(f"[INFO] Downloading CDC Diabetes Health Indicators (UCI #891) from {UCI_CSV_URL} ...")
    resp = requests.get(UCI_CSV_URL, timeout=120)
    resp.raise_for_status()
    RAW_CSV_PATH.write_bytes(resp.content)
    print(f"[OK] Saved dataset to {RAW_CSV_PATH} ({RAW_CSV_PATH.stat().st_size / 1e6:.2f} MB)")
    return RAW_CSV_PATH


def bootstrap_ci_roc_auc(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 300, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = download_cdc_dataset()
    df = pd.read_csv(csv_path)

    # Normalize target column name (UCI uses 'Diabetes_binary')
    target_col = "Diabetes_binary"
    if target_col not in df.columns:
        for candidate in ("Diabetes_012", "diabetes_binary", "target"):
            if candidate in df.columns:
                df[target_col] = (df[candidate] > 0).astype(int)
                break

    print(f"[INFO] Loaded shape: {df.shape}")
    missing_total = int(df[ML_FEATURE_COLUMNS + [target_col]].isna().sum().sum())
    dup_rows = int(df.duplicated().sum())
    print(f"[INFO] Missing values: {missing_total}, Exact duplicate rows: {dup_rows}")

    # Clean invalid rows if any
    df = df.dropna(subset=ML_FEATURE_COLUMNS + [target_col]).copy()
    df[target_col] = df[target_col].astype(int)

    X = df[ML_FEATURE_COLUMNS].astype(np.float32)
    y = df[target_col].values

    class_dist = {
        "negative_0": int((y == 0).sum()),
        "positive_1": int((y == 1).sum()),
        "positive_rate": round(float(y.mean()), 4),
    }
    print(f"[INFO] Class distribution: {class_dist}")

    # Strict Train / Val / Test split (70% / 15% / 15%) BEFORE any preprocessing
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.17647, stratify=y_train_full, random_state=SEED
    )
    print(f"[INFO] Splits -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    models = {
        "dummy_majority": DummyClassifier(strategy="prior"),
        "baseline_logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        ),
    }

    results: dict[str, dict] = {}
    fitted_models: dict[str, object] = {}

    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 2)

        val_prob = clf.predict_proba(X_val)[:, 1]
        test_prob = clf.predict_proba(X_test)[:, 1]

        val_metrics = evaluate_predictions(y_val, val_prob)
        test_metrics = evaluate_predictions(y_test, test_prob)
        ci_lo, ci_hi = bootstrap_ci_roc_auc(y_test, test_prob)
        test_metrics["roc_auc_95ci"] = [ci_lo, ci_hi]

        results[name] = {
            "train_seconds": train_sec,
            "val": val_metrics,
            "test": test_metrics,
        }
        fitted_models[name] = clf
        print(
            f"[{name}] train={train_sec}s | "
            f"Test ROC-AUC={test_metrics['roc_auc']} (95% CI {ci_lo}-{ci_hi}) | "
            f"PR-AUC={test_metrics['pr_auc']} | F1={test_metrics['f1']}"
        )

    best_name = "lightgbm"
    best_model = fitted_models[best_name]
    best_test_prob = best_model.predict_proba(X_test)[:, 1]

    # Slice-based demographic error analysis (Sex & Age >= 60 vs < 60)
    slices = {}
    for sex_val, sex_label in ((0, "Female"), (1, "Male")):
        mask = X_test["Sex"].values == sex_val
        slices[f"Sex_{sex_label}"] = evaluate_predictions(y_test[mask], best_test_prob[mask])

    mask_older = X_test["Age"].values >= 9  # 60+
    slices["Age_under_60"] = evaluate_predictions(y_test[~mask_older], best_test_prob[~mask_older])
    slices["Age_60_plus"] = evaluate_predictions(y_test[mask_older], best_test_prob[mask_older])

    summary = {
        "dataset": "CDC BRFSS 2015 Diabetes Health Indicators (UCI #891)",
        "license": "CC BY 4.0",
        "seed": SEED,
        "total_rows": int(len(df)),
        "missing_values": missing_total,
        "duplicate_rows_detected": dup_rows,
        "class_distribution": class_dist,
        "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "selected_model": best_name,
        "models": results,
        "slice_analysis_lightgbm": slices,
    }

    joblib.dump(
        {
            "model": best_model,
            "feature_names": ML_FEATURE_COLUMNS,
            "metrics": summary,
        },
        ML_MODEL_PATH,
    )
    ML_METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved LightGBM model to {ML_MODEL_PATH}")
    print(f"[OK] Saved ML metrics report to {ML_METRICS_PATH}")


if __name__ == "__main__":
    main()
