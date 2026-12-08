import json
import os
import cv2
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from PIL import Image

from src.fraud_pipeline import (
    FEATURE_COLS,
    FEATURE_LABELS,
    engineer_invoice_features,
    train_and_evaluate_models,
)
from src.invoice_generator import generate_invoice_record, render_invoice_image
from src.preprocess_ocr import parse_invoice_fields, preprocess_invoice_image, run_ocr

ARTIFACT_MODEL = "artifacts/invoice_fraud_xgb.joblib"
ARTIFACT_METRICS = "artifacts/benchmark_metrics.json"


@st.cache_resource(show_spinner="Loading XGBoost fraud detector & SHAP explainer...")
def load_fraud_bundle():
    if os.path.exists(ARTIFACT_MODEL):
        bundle = joblib.load(ARTIFACT_MODEL)
    else:
        res = train_and_evaluate_models(seed=42)
        bundle = {
            "xgb_model": res["xgb_model"],
            "vendor_stats": res["vendor_stats"],
            "threshold": res["best_threshold"],
        }
    explainer = shap.TreeExplainer(bundle["xgb_model"])
    return bundle, explainer


def load_benchmark_json():
    if os.path.exists(ARTIFACT_METRICS):
        with open(ARTIFACT_METRICS, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _force_pattern_record(pattern: str, seed_offset: int) -> dict:
    rng = np.random.default_rng(1000 + seed_offset)
    if pattern == "Legitimate":
        return generate_invoice_record(seed_offset, rng, is_fraud=False)
    for attempt in range(40):
        rec = generate_invoice_record(
            seed_offset + attempt,
            rng,
            is_fraud=True,
            seen_ids=["INV-2025001", "INV-2025002"],
        )
        if rec["fraud_reason"] == pattern:
            return rec
    return generate_invoice_record(seed_offset, rng, is_fraud=True)


st.set_page_config(page_title="Invoice Intelligence: OCR + ML + SHAP", page_icon="🧾", layout="wide")
st.title("🧾 Automated Invoice Intelligence: OpenCV + OCR + Fraud ML")
st.caption("Computer Vision preprocessing (illumination normalization & deskewing), RapidOCR extraction, and SHAP-explained XGBoost anomaly scoring")

bundle, explainer = load_fraud_bundle()
bench = load_benchmark_json()

with st.sidebar:
    st.header("Audit Threshold & System Info")
    risk_threshold = st.slider(
        "Fraud Alert Threshold",
        min_value=0.15,
        max_value=0.90,
        value=float(bundle["threshold"]),
        step=0.05,
        help="Invoices scoring above this probability are flagged for AP audit.",
    )
    if bench:
        ocr_b = bench["ocr_benchmark"]
        ml_top = bench["ml_benchmark"]["metrics_table"][0]
        st.divider()
        st.subheader("Measured Benchmarks")
        st.metric("CER Reduction (OpenCV)", f"{ocr_b['cer_reduction_pct']}%", f"{ocr_b['raw_cer']:.3f} -> {ocr_b['clean_cer']:.3f}")
        st.metric("Total Extraction Accuracy", f"{ocr_b['clean_total_acc']:.1%}", f"Raw: {ocr_b['raw_total_acc']:.1%}")
        st.metric("XGBoost PR-AUC", f"{ml_top['pr_auc']:.4f}", f"F1: {ml_top['f1']:.4f}")

tab_live, tab_bench = st.tabs([
    "🔍 Live Invoice Scan & SHAP Audit",
    "📊 CV Before/After & ML Benchmarks",
])

with tab_live:
    col_in1, col_in2 = st.columns([1.2, 1])
    with col_in1:
        source_mode = st.radio(
            "Choose invoice source:",
            ["Generate realistic noisy scan", "Upload custom invoice (PNG/JPG)"],
            horizontal=True,
        )
    img_bgr = None
    gt_rec = None

    if source_mode == "Upload custom invoice (PNG/JPG)":
        up_file = st.file_uploader("Upload invoice image", type=["png", "jpg", "jpeg"])
        if up_file is not None:
            pil_img = Image.open(up_file).convert("RGB")
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    else:
        c1, c2 = st.columns([2, 1])
        with c1:
            scenario = st.selectbox(
                "Invoice test scenario:",
                ["arithmetic_mismatch", "price_outlier", "round_weekend", "duplicate_invoice", "Legitimate"],
                format_func=lambda x: {
                    "Legitimate": "Legitimate Weekday Invoice",
                    "arithmetic_mismatch": "Tampered Total (Arithmetic Mismatch)",
                    "price_outlier": "Inflated Vendor Amount (Price Outlier)",
                    "round_weekend": "Weekend Round-Hundred Padding",
                    "duplicate_invoice": "Duplicate Invoice ID Replay",
                }[x],
            )
        with c2:
            seed_val = st.number_input("Sample seed", min_value=1, max_value=999, value=7, step=1)
        gt_rec = _force_pattern_record(scenario, int(seed_val))
        img_bgr = render_invoice_image(gt_rec, np.random.default_rng(int(seed_val) + 50), degrade=True)

    if img_bgr is not None:
        cleaned_bgr, skew_deg = preprocess_invoice_image(img_bgr)
        ocr_raw = run_ocr(img_bgr)
        ocr_clean = run_ocr(cleaned_bgr)
        parsed = parse_invoice_fields(ocr_clean["text"])

        v_col1, v_col2 = st.columns(2)
        with v_col1:
            st.subheader("1. Raw Noisy / Skewed Scan")
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            st.caption(f"Raw OCR Mean Confidence: {ocr_raw['mean_confidence']:.1%}")
        with v_col2:
            st.subheader(f"2. OpenCV Cleaned & Deskewed ({skew_deg:+.2f}°)")
            st.image(cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            st.caption(f"Cleaned OCR Mean Confidence: {ocr_clean['mean_confidence']:.1%}")

        st.divider()
        st.subheader("3. Extracted Fields (Editable Human-in-the-Loop Audit)")
        e1, e2, e3, e4 = st.columns(4)
        sub_val = e1.number_input(
            "Subtotal ($)",
            value=float(parsed["subtotal"] if parsed["subtotal"] is not None else (gt_rec["subtotal"] if gt_rec else 0.0)),
            step=10.0,
        )
        tax_val = e2.number_input(
            "Tax ($)",
            value=float(parsed["tax"] if parsed["tax"] is not None else (gt_rec["tax"] if gt_rec else 0.0)),
            step=5.0,
        )
        tot_val = e3.number_input(
            "Total ($)",
            value=float(parsed["total"] if parsed["total"] is not None else (gt_rec["total"] if gt_rec else 0.0)),
            step=10.0,
        )
        vendor_val = e4.text_input(
            "Vendor",
            value=str(parsed["vendor"] or (gt_rec["vendor"] if gt_rec else "Apex Cloud Services")),
        )

        f1, f2, f3 = st.columns(3)
        dup_flag = int(f1.checkbox("Duplicate Invoice ID Detected", value=(gt_rec is not None and gt_rec["fraud_reason"] == "duplicate_invoice")))
        wknd_flag = int(f2.checkbox("Weekend Billing Date", value=(gt_rec is not None and bool(gt_rec["is_weekend"]))))
        item_cnt = int(f3.number_input("Line Item Count", min_value=1, max_value=20, value=int(gt_rec["line_item_count"] if gt_rec else 3)))

        feat_dict = engineer_invoice_features(
            subtotal=sub_val,
            tax=tax_val,
            total=tot_val,
            vendor=vendor_val,
            is_weekend=wknd_flag,
            line_item_count=item_cnt,
            duplicate_id_flag=dup_flag,
            ocr_confidence=ocr_clean["mean_confidence"],
            vendor_stats=bundle["vendor_stats"],
        )
        X_row = pd.DataFrame([feat_dict], columns=FEATURE_COLS)
        risk_prob = float(bundle["xgb_model"].predict_proba(X_row)[0, 1])
        shap_vals = explainer.shap_values(X_row)[0]

        st.subheader("4. Fraud Risk Score & SHAP Explanation")
        if risk_prob >= risk_threshold:
            st.error(f"🚨 **FLAGGED FOR AUDIT — Fraud Risk: {risk_prob:.1%}** (Threshold: {risk_threshold:.0%})")
        else:
            st.success(f"✅ **CLEARED — Fraud Risk: {risk_prob:.1%}** (Threshold: {risk_threshold:.0%})")

        shap_df = pd.DataFrame([
            {
                "Feature": FEATURE_LABELS[col],
                "Value": round(float(X_row.iloc[0][col]), 4),
                "SHAP Impact (Log-Odds)": round(float(sv), 4),
            }
            for col, sv in zip(FEATURE_COLS, shap_vals)
        ]).sort_values("SHAP Impact (Log-Odds)", key=lambda s: s.abs(), ascending=False)
        st.dataframe(shap_df.head(8), width="stretch", hide_index=True)

with tab_bench:
    if bench:
        ocr_b = bench["ocr_benchmark"]
        ml_b = bench["ml_benchmark"]

        st.subheader(f"Stage 1: OpenCV Preprocessing Impact ({ocr_b['n_images']} Degraded Scans)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Raw Scan CER", f"{ocr_b['raw_cer']:.4f}")
        m2.metric("Cleaned Scan CER", f"{ocr_b['clean_cer']:.4f}", f"-{ocr_b['cer_reduction_pct']}% error")
        m3.metric("Total Extraction Acc", f"{ocr_b['clean_total_acc']:.1%}", f"Raw: {ocr_b['raw_total_acc']:.1%}")
        m4.metric("Invoice ID Extraction Acc", f"{ocr_b['clean_id_acc']:.1%}", f"Raw: {ocr_b['raw_id_acc']:.1%}")

        st.divider()
        st.subheader(f"Stage 2: Fraud Detection Benchmark ({ml_b['dataset_rows']:,} Invoices, {ml_b['fraud_rate']:.1%} Fraud Rate)")
        st.dataframe(pd.DataFrame(ml_b["metrics_table"]), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Stage 3: Global SHAP Feature Importance")
        shap_imp_df = pd.DataFrame(ml_b["shap_importance"])
        st.bar_chart(shap_imp_df.set_index("feature")["mean_abs_shap"])
    else:
        st.info("Run `python run_benchmark.py` to generate `artifacts/benchmark_metrics.json`.")
