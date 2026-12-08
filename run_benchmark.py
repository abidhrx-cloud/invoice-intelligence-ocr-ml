"""Run end-to-end OCR before/after evaluation + XGBoost/SHAP fraud model training."""

import json
import os
import time
import joblib
import numpy as np

from src.fraud_pipeline import train_and_evaluate_models
from src.invoice_generator import canonical_truth_text, generate_invoice_record, render_invoice_image
from src.preprocess_ocr import (
    compute_cer,
    compute_wer,
    parse_invoice_fields,
    preprocess_invoice_image,
    run_ocr,
)


def evaluate_ocr_before_after(n_images: int = 20, seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    raw_cer, clean_cer = [], []
    raw_wer, clean_wer = [], []
    raw_conf, clean_conf = [], []
    raw_total_ok, clean_total_ok = 0, 0
    raw_id_ok, clean_id_ok = 0, 0
    skew_errors = []

    t0 = time.perf_counter()
    for i in range(n_images):
        rec = generate_invoice_record(i, rng, is_fraud=(i % 5 == 0))
        truth_txt = canonical_truth_text(rec)
        degraded_bgr = render_invoice_image(rec, rng, degrade=True)

        # Before OpenCV preprocessing
        res_raw = run_ocr(degraded_bgr)
        fields_raw = parse_invoice_fields(res_raw["text"])
        raw_cer.append(compute_cer(res_raw["text"], truth_txt))
        raw_wer.append(compute_wer(res_raw["text"], truth_txt))
        raw_conf.append(res_raw["mean_confidence"])
        if fields_raw["total"] is not None and abs(fields_raw["total"] - rec["total"]) < 0.01:
            raw_total_ok += 1
        if fields_raw["invoice_id"] == rec["invoice_id"]:
            raw_id_ok += 1

        # After OpenCV preprocessing
        cleaned_bgr, skew = preprocess_invoice_image(degraded_bgr)
        res_clean = run_ocr(cleaned_bgr)
        fields_clean = parse_invoice_fields(res_clean["text"])
        clean_cer.append(compute_cer(res_clean["text"], truth_txt))
        clean_wer.append(compute_wer(res_clean["text"], truth_txt))
        clean_conf.append(res_clean["mean_confidence"])
        if fields_clean["total"] is not None and abs(fields_clean["total"] - rec["total"]) < 0.01:
            clean_total_ok += 1
        if fields_clean["invoice_id"] == rec["invoice_id"]:
            clean_id_ok += 1
        skew_errors.append(abs(skew))
        if (i + 1) % 5 == 0:
            print(f"  OCR progress: {i + 1}/{n_images} images", flush=True)

    elapsed_s = time.perf_counter() - t0
    return {
        "n_images": n_images,
        "elapsed_sec": round(elapsed_s, 2),
        "raw_cer": round(float(np.mean(raw_cer)), 4),
        "clean_cer": round(float(np.mean(clean_cer)), 4),
        "cer_reduction_pct": round((1 - np.mean(clean_cer) / max(np.mean(raw_cer), 1e-6)) * 100, 1),
        "raw_wer": round(float(np.mean(raw_wer)), 4),
        "clean_wer": round(float(np.mean(clean_wer)), 4),
        "raw_mean_conf": round(float(np.mean(raw_conf)), 4),
        "clean_mean_conf": round(float(np.mean(clean_conf)), 4),
        "raw_total_acc": round(raw_total_ok / n_images, 4),
        "clean_total_acc": round(clean_total_ok / n_images, 4),
        "raw_id_acc": round(raw_id_ok / n_images, 4),
        "clean_id_acc": round(clean_id_ok / n_images, 4),
    }


if __name__ == "__main__":
    os.makedirs("artifacts", exist_ok=True)
    print("1/2 Evaluating Before vs After OpenCV + RapidOCR on 20 degraded scans...", flush=True)
    ocr_metrics = evaluate_ocr_before_after(n_images=20)

    print("2/2 Training & evaluating Fraud ML models + SHAP...")
    ml_res = train_and_evaluate_models(seed=42)

    joblib.dump(
        {
            "xgb_model": ml_res["xgb_model"],
            "vendor_stats": ml_res["vendor_stats"],
            "threshold": ml_res["best_threshold"],
        },
        "artifacts/invoice_fraud_xgb.joblib",
    )

    summary = {
        "ocr_benchmark": ocr_metrics,
        "ml_benchmark": {
            "dataset_rows": ml_res["dataset_rows"],
            "fraud_rate": ml_res["fraud_rate"],
            "train_rows": ml_res["train_rows"],
            "val_rows": ml_res["val_rows"],
            "test_rows": ml_res["test_rows"],
            "best_threshold": ml_res["best_threshold"],
            "metrics_table": ml_res["metrics_table"],
            "shap_importance": ml_res["shap_importance"],
        },
    }
    with open("artifacts/benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
