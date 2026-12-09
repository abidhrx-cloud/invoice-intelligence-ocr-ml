import html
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


def inject_forensics_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,600;6..72,700&family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
          --paper: #f4f1ea;
          --surface: #fcfbf7;
          --ink: #151922;
          --muted: #555b66;
          --rule: rgba(21, 25, 34, 0.16);
          --teal: #14555c;
          --oxblood: #8c2f22;
          --forest: #35592e;
        }

        html, body, [data-testid="stAppViewContainer"] {
          background-color: var(--paper);
          color: var(--ink);
          font-family: 'IBM Plex Sans', -apple-system, sans-serif;
        }
        [data-testid="stSidebar"] {
          background-color: #faf8f3;
          border-right: 1px solid var(--rule);
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { visibility: hidden; height: 0; }
        #MainMenu, footer { visibility: hidden; }

        h1, h2, h3 {
          font-family: 'Newsreader', Georgia, serif !important;
          color: var(--ink);
          letter-spacing: -0.015em;
        }

        .masthead {
          border-bottom: 2px solid var(--ink);
          padding-bottom: 0.9rem;
          margin-bottom: 1.25rem;
        }
        .kicker {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.72rem;
          letter-spacing: 0.18em;
          text-transform: uppercase;
          color: var(--teal);
          font-weight: 600;
          margin-bottom: 0.35rem;
        }
        .masthead-title {
          font-family: 'Newsreader', Georgia, serif;
          font-size: 2.05rem;
          font-weight: 700;
          line-height: 1.12;
          color: var(--ink);
          margin: 0 0 0.35rem 0;
        }
        .masthead-sub {
          color: var(--muted);
          font-size: 0.94rem;
          margin: 0;
        }

        [data-testid="stMetric"] {
          background: var(--surface);
          border: 1px solid var(--rule);
          border-radius: 2px;
          padding: 0.75rem 0.9rem;
        }
        [data-testid="stMetricLabel"] {
          font-family: 'JetBrains Mono', monospace !important;
          font-size: 0.7rem !important;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          color: var(--muted) !important;
        }
        [data-testid="stMetricValue"] {
          font-family: 'Newsreader', Georgia, serif !important;
          color: var(--ink) !important;
        }

        .audit-verdict {
          background: var(--surface);
          border: 1px solid var(--ink);
          border-left: 5px solid var(--forest);
          border-radius: 2px;
          padding: 0.9rem 1.1rem;
          margin: 0.75rem 0 1rem 0;
          box-shadow: 3px 3px 0 rgba(21, 25, 34, 0.12);
        }
        .audit-verdict.flagged { border-left-color: var(--oxblood); }
        .audit-tag {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.72rem;
          letter-spacing: 0.15em;
          text-transform: uppercase;
          font-weight: 600;
        }
        .audit-score {
          font-family: 'Newsreader', Georgia, serif;
          font-size: 1.35rem;
          font-weight: 700;
          margin: 0.2rem 0;
        }
        .audit-meta {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.78rem;
          color: var(--muted);
        }

        .panel-card {
          background: var(--surface);
          border: 1px solid var(--rule);
          border-radius: 2px;
          padding: 0.95rem 1.05rem;
          margin-bottom: 0.75rem;
        }
        .shap-row { margin-bottom: 0.58rem; }
        .shap-head {
          display: flex;
          justify-content: space-between;
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.76rem;
          margin-bottom: 0.2rem;
        }
        .shap-track {
          height: 8px;
          background: rgba(21, 25, 34, 0.08);
          border-radius: 1px;
          overflow: hidden;
        }
        .shap-fill { height: 100%; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_shap_panel(title: str, shap_df: pd.DataFrame):
    top_df = shap_df.head(8)
    max_abs = float(top_df["SHAP Impact (Log-Odds)"].abs().max()) or 1.0
    rows_html = []
    for _, row in top_df.iterrows():
        val = float(row["SHAP Impact (Log-Odds)"])
        pct = min(100.0, (abs(val) / max_abs) * 100.0)
        color = "#8c2f22" if val >= 0 else "#35592e"
        direction = "Risk +" if val >= 0 else "Safe "
        feat_txt = f"{row['Feature']} ({row['Value']})"
        rows_html.append(
            f'<div class="shap-row">'
            f'<div class="shap-head"><span>{html.escape(feat_txt)}</span><span>{direction}{val:+.4f}</span></div>'
            f'<div class="shap-track"><div class="shap-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="panel-card"><div class="kicker" style="margin-bottom:0.65rem;">{html.escape(title)}</div>{"".join(rows_html)}</div>',
        unsafe_allow_html=True,
    )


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


st.set_page_config(page_title="LedgerForensics — Invoice OCR & Fraud Audit", layout="wide")
inject_forensics_styles()

st.markdown(
    """
    <div class="masthead">
      <div class="kicker">Accounts Payable Forensics &middot; OpenCV + RapidOCR + XGBoost</div>
      <h1 class="masthead-title">Invoice Intelligence &amp; Audit Workbench</h1>
      <p class="masthead-sub">Illumination-normalized skew correction, structured OCR parsing, and SHAP-explained anomaly scoring.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle, explainer = load_fraud_bundle()
bench = load_benchmark_json()

with st.sidebar:
    st.markdown('<div class="kicker">Audit Policy Controls</div>', unsafe_allow_html=True)
    risk_threshold = st.slider(
        "Fraud Alert Threshold",
        min_value=0.15,
        max_value=0.90,
        value=float(bundle["threshold"]),
        step=0.05,
        help="Invoices scoring above this probability are flagged for manual AP audit.",
    )
    if bench:
        ocr_b = bench["ocr_benchmark"]
        ml_top = bench["ml_benchmark"]["metrics_table"][0]
        st.divider()
        st.markdown('<div class="kicker">Measured Benchmarks</div>', unsafe_allow_html=True)
        st.metric("CER Reduction (OpenCV)", f"{ocr_b['cer_reduction_pct']}%", f"{ocr_b['raw_cer']:.3f} -> {ocr_b['clean_cer']:.3f}")
        st.metric("Total Extraction Acc", f"{ocr_b['clean_total_acc']:.1%}", f"Raw: {ocr_b['raw_total_acc']:.1%}")
        st.metric("XGBoost PR-AUC", f"{ml_top['pr_auc']:.4f}", f"F1: {ml_top['f1']:.4f}")

tab_live, tab_bench = st.tabs([
    "Scan Inspection & SHAP Audit",
    "Pipeline & ML Benchmarks",
])

with tab_live:
    source_mode = st.radio(
        "Document input source",
        ["Generate realistic degraded scan", "Upload invoice image (PNG/JPG)"],
        horizontal=True,
    )
    img_bgr = None
    gt_rec = None

    if source_mode == "Upload invoice image (PNG/JPG)":
        up_file = st.file_uploader("Upload invoice scan", type=["png", "jpg", "jpeg"])
        if up_file is not None:
            pil_img = Image.open(up_file).convert("RGB")
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    else:
        c1, c2 = st.columns([2.2, 1])
        with c1:
            scenario = st.selectbox(
                "Invoice audit scenario",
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
            st.markdown('<div class="kicker">Stage 0 &middot; Raw Degraded Input</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            st.caption(f"Raw OCR mean confidence: {ocr_raw['mean_confidence']:.1%}")
        with v_col2:
            st.markdown(f'<div class="kicker">Stage 1 &middot; Deskewed ({skew_deg:+.2f} deg) &amp; 1.35x Upscaled</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            st.caption(f"Cleaned OCR mean confidence: {ocr_clean['mean_confidence']:.1%}")

        st.divider()
        st.markdown('<div class="kicker">Stage 2 &middot; Extracted Ledger Fields (Editable Audit)</div>', unsafe_allow_html=True)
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
        dup_flag = int(f1.checkbox("Duplicate Invoice ID", value=(gt_rec is not None and gt_rec["fraud_reason"] == "duplicate_invoice")))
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

        flagged = risk_prob >= risk_threshold
        verdict_cls = "flagged" if flagged else ""
        tag_col = "#8c2f22" if flagged else "#35592e"
        verdict_txt = "FLAGGED FOR MANUAL AUDIT" if flagged else "CLEARED — LOW ANOMALY RISK"
        residual = abs(tot_val - (sub_val + tax_val))

        st.markdown(
            f"""
            <div class="audit-verdict {verdict_cls}">
              <div class="audit-tag" style="color:{tag_col};">{verdict_txt}</div>
              <div class="audit-score">Fraud Risk Probability: {risk_prob:.1%}</div>
              <div class="audit-meta">Policy threshold: {risk_threshold:.0%} &middot; Arithmetic mismatch: ${residual:,.2f} &middot; Vendor Z-score: {feat_dict['amount_zscore_vendor']:+.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        shap_df = pd.DataFrame([
            {
                "Feature": FEATURE_LABELS[col],
                "Value": round(float(X_row.iloc[0][col]), 4),
                "SHAP Impact (Log-Odds)": round(float(sv), 4),
            }
            for col, sv in zip(FEATURE_COLS, shap_vals)
        ]).sort_values("SHAP Impact (Log-Odds)", key=lambda s: s.abs(), ascending=False)

        col_s1, col_s2 = st.columns([1.2, 1])
        with col_s1:
            render_shap_panel("Top Per-Invoice SHAP Risk Drivers", shap_df)
        with col_s2:
            st.markdown('<div class="kicker" style="margin-bottom:0.45rem;">Engineered Feature Audit Table</div>', unsafe_allow_html=True)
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
        m4.metric("Invoice ID Acc", f"{ocr_b['clean_id_acc']:.1%}", f"Raw: {ocr_b['raw_id_acc']:.1%}")

        st.divider()
        st.subheader(f"Stage 2: Fraud Detection Benchmark ({ml_b['dataset_rows']:,} Invoices, {ml_b['fraud_rate']:.1%} Fraud Rate)")
        st.dataframe(pd.DataFrame(ml_b["metrics_table"]), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Stage 3: Global SHAP Feature Importance")
        shap_imp_df = pd.DataFrame(ml_b["shap_importance"])
        st.bar_chart(shap_imp_df.set_index("feature")["mean_abs_shap"], color="#14555c")
    else:
        st.info("Run `python run_benchmark.py` to generate `artifacts/benchmark_metrics.json`.")
