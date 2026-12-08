"""Feature engineering, ML anomaly detection (LogReg, XGBoost, IsolationForest), and SHAP."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.invoice_generator import VENDORS, generate_invoice_record

FEATURE_COLS = [
    "subtotal",
    "tax",
    "total",
    "arithmetic_residual",
    "arithmetic_rel_err",
    "tax_rate_diff",
    "amount_zscore_vendor",
    "is_round_hundred",
    "is_weekend",
    "line_item_count",
    "avg_line_item",
    "duplicate_id_flag",
    "ocr_confidence",
]

FEATURE_LABELS = {
    "subtotal": "Invoice Subtotal ($)",
    "tax": "Tax Amount ($)",
    "total": "Stated Total ($)",
    "arithmetic_residual": "Arithmetic Mismatch ($)",
    "arithmetic_rel_err": "Arithmetic Mismatch (%)",
    "tax_rate_diff": "Tax Rate Deviation",
    "amount_zscore_vendor": "Vendor Amount Z-Score",
    "is_round_hundred": "Round-Hundred Amount Flag",
    "is_weekend": "Weekend Billing Flag",
    "line_item_count": "Line Item Count",
    "avg_line_item": "Avg Line Item ($)",
    "duplicate_id_flag": "Duplicate Invoice ID Flag",
    "ocr_confidence": "OCR Mean Confidence",
}

VENDOR_PRIORS = {v["name"]: v for v in VENDORS}


def engineer_invoice_features(
    subtotal: float,
    tax: float,
    total: float,
    vendor: str,
    is_weekend: int,
    line_item_count: int,
    duplicate_id_flag: int,
    ocr_confidence: float,
    vendor_stats: dict[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Compute leak-free numerical features for a single parsed invoice."""
    expected_total = subtotal + tax
    residual = abs(total - expected_total)
    rel_err = residual / max(abs(total), 1.0)

    prior = VENDOR_PRIORS.get(vendor)
    expected_tax_rate = prior["tax_rate"] if prior else 0.07
    if vendor_stats and vendor in vendor_stats:
        v_mean, v_std = vendor_stats[vendor]
    elif prior:
        v_mean, v_std = prior["mean_sub"], prior["std_sub"]
    else:
        v_mean, v_std = 1200.0, 400.0

    eff_tax_rate = tax / max(subtotal, 1.0)
    tax_rate_diff = abs(eff_tax_rate - expected_tax_rate)
    z_score = (subtotal - v_mean) / max(v_std, 1.0)
    is_round = int(abs(subtotal - round(subtotal)) < 1e-4 and round(subtotal) % 100 == 0)

    return {
        "subtotal": float(subtotal),
        "tax": float(tax),
        "total": float(total),
        "arithmetic_residual": float(residual),
        "arithmetic_rel_err": float(rel_err),
        "tax_rate_diff": float(tax_rate_diff),
        "amount_zscore_vendor": float(z_score),
        "is_round_hundred": float(is_round),
        "is_weekend": float(is_weekend),
        "line_item_count": float(line_item_count),
        "avg_line_item": float(subtotal / max(line_item_count, 1)),
        "duplicate_id_flag": float(duplicate_id_flag),
        "ocr_confidence": float(ocr_confidence),
    }


def build_invoice_dataset(n_samples: int = 1600, seed: int = 42) -> pd.DataFrame:
    """Create a realistic invoice dataset with OCR-calibrated noise and fraud labels."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    seen_ids: list[str] = []

    for i in range(n_samples):
        rec = generate_invoice_record(i, rng, seen_ids=seen_ids if len(seen_ids) > 10 else None)
        if not rec["is_fraud"]:
            seen_ids.append(rec["invoice_id"])
        # Simulate realistic RapidOCR confidence distribution (higher on clean scans)
        ocr_conf = float(np.clip(rng.normal(0.955, 0.025), 0.72, 0.998))
        if rec["is_fraud"] and rec["fraud_reason"] == "arithmetic_mismatch":
            ocr_conf = float(np.clip(ocr_conf - rng.uniform(0.01, 0.05), 0.70, 0.99))
        rec["ocr_confidence"] = ocr_conf
        records.append(rec)

    df = pd.DataFrame(records)
    # Causal duplicate ID detection (flag if invoice_id appeared earlier in stream)
    df["duplicate_id_flag"] = df.duplicated(subset=["invoice_id"], keep="first").astype(int)
    return df


def compute_vendor_stats_from_train(train_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Estimate vendor mean/std strictly from legitimate training invoices (zero leakage)."""
    legit = train_df[train_df["is_fraud"] == 0]
    stats: dict[str, tuple[float, float]] = {}
    for vendor, grp in legit.groupby("vendor"):
        stats[str(vendor)] = (float(grp["subtotal"].mean()), float(max(grp["subtotal"].std(ddof=1), 1.0)))
    return stats


def df_to_feature_matrix(
    df: pd.DataFrame, vendor_stats: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    rows = [
        engineer_invoice_features(
            subtotal=row["subtotal"],
            tax=row["tax"],
            total=row["total"],
            vendor=row["vendor"],
            is_weekend=row["is_weekend"],
            line_item_count=row["line_item_count"],
            duplicate_id_flag=row["duplicate_id_flag"],
            ocr_confidence=row["ocr_confidence"],
            vendor_stats=vendor_stats,
        )
        for _, row in df.iterrows()
    ]
    return pd.DataFrame(rows, columns=FEATURE_COLS)


def train_and_evaluate_models(seed: int = 42) -> dict[str, Any]:
    """Train LogReg, IsolationForest, and XGBoost on stratified splits + compute SHAP."""
    df = build_invoice_dataset(n_samples=1600, seed=seed)

    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["is_fraud"], random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["is_fraud"], random_state=seed)

    vendor_stats = compute_vendor_stats_from_train(train_df)
    X_train = df_to_feature_matrix(train_df, vendor_stats)
    y_train = train_df["is_fraud"].values
    X_val = df_to_feature_matrix(val_df, vendor_stats)
    y_val = val_df["is_fraud"].values
    X_test = df_to_feature_matrix(test_df, vendor_stats)
    y_test = test_df["is_fraud"].values

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = neg_count / max(pos_count, 1)

    # 1. Baseline: Logistic Regression (balanced)
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    lr_preds = (lr_probs >= 0.5).astype(int)

    # 2. Unsupervised Baseline: Isolation Forest (trained on normal/train invoices)
    iso = IsolationForest(contamination=pos_count / len(y_train), random_state=seed)
    iso.fit(X_train)
    # Negate decision_function so higher score = higher anomaly probability
    iso_raw = -iso.decision_function(X_test)
    iso_probs = (iso_raw - iso_raw.min()) / max(iso_raw.max() - iso_raw.min(), 1e-6)
    iso_preds = (iso.predict(X_test) == -1).astype(int)

    # 3. Main Model: XGBoost with early stopping on Validation PR-AUC
    xgb = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    # Tune threshold on Validation split for F1
    val_probs = xgb.predict_proba(X_val)[:, 1]
    best_th, best_val_f1 = 0.5, -1.0
    for th in np.linspace(0.25, 0.80, 12):
        f1_v = f1_score(y_val, (val_probs >= th).astype(int))
        if f1_v > best_val_f1:
            best_val_f1 = f1_v
            best_th = float(th)

    xgb_probs = xgb.predict_proba(X_test)[:, 1]
    xgb_preds = (xgb_probs >= best_th).astype(int)

    def _metrics(name: str, y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
        return {
            "model": name,
            "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
            "f1": round(float(f1_score(y_true, preds)), 4),
            "precision": round(float(precision_score(y_true, preds)), 4),
            "recall": round(float(recall_score(y_true, preds)), 4),
        }

    metrics_table = [
        _metrics("XGBoost (Tuned Threshold)", y_test, xgb_probs, xgb_preds),
        _metrics("Logistic Regression (Balanced)", y_test, lr_probs, lr_preds),
        _metrics("Isolation Forest (Unsupervised)", y_test, iso_probs, iso_preds),
    ]

    # SHAP global & per-invoice explainability
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_test)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = sorted(
        [
            {"feature": FEATURE_LABELS[col], "raw_col": col, "mean_abs_shap": round(float(val), 4)}
            for col, val in zip(FEATURE_COLS, mean_abs_shap)
        ],
        key=lambda r: r["mean_abs_shap"],
        reverse=True,
    )

    return {
        "dataset_rows": len(df),
        "fraud_rate": round(float(df["is_fraud"].mean()), 4),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "best_threshold": round(best_th, 3),
        "metrics_table": metrics_table,
        "shap_importance": shap_importance,
        "xgb_model": xgb,
        "vendor_stats": vendor_stats,
        "explainer": explainer,
    }
