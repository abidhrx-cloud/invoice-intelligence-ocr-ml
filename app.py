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


def inject_design_system():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,600;6..72,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
          --canvas: #f5f4f0;
          --card: #ffffff;
          --subtle: #eceae3;
          --ink: #14181f;
          --muted: #5c6270;
          --border: #e2dfd7;
          --teal: #0f766e;
          --red: #b91c1c;
          --green: #15803d;
        }

        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
          color-scheme: light !important;
          background-color: var(--canvas) !important;
          color: var(--ink) !important;
          font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
        }
        [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
        .stRadio label, .stRadio span, .stCheckbox label, .stCheckbox span,
        .stMarkdown p, .stMarkdown li, [data-testid="stSlider"] div {
          color: var(--ink) !important;
        }
        [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {
          background-color: #ffffff !important;
          color: var(--ink) !important;
          border: 1px solid var(--border) !important;
        }
        ul[role="listbox"] li { color: var(--ink) !important; }
        [data-testid="stFileUploaderDropzone"] {
          background-color: var(--card) !important;
          border: 1.5px dashed #b8b1a3 !important;
          color: var(--ink) !important;
        }
        [data-testid="stFileUploaderDropzone"] * { color: var(--ink) !important; }
        [data-testid="stHeader"] { background: transparent; height: 0; }
        [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
        [data-testid="collapsedControl"] { display: none !important; }

        .block-container {
          max-width: 1160px;
          padding-top: 1.8rem !important;
          padding-bottom: 3rem !important;
        }

        h1, h2, h3 {
          font-family: 'Newsreader', Georgia, serif !important;
          color: var(--ink);
          letter-spacing: -0.02em;
        }

        .topbar {
          display: flex;
          justify-content: space-between;
          align-items: center;
          padding-bottom: 1rem;
          margin-bottom: 1.25rem;
          border-bottom: 1px solid var(--border);
          flex-wrap: wrap;
          gap: 0.75rem;
        }
        .brand-wrap { display: flex; align-items: baseline; gap: 0.75rem; }
        .brand-name {
          font-family: 'Newsreader', Georgia, serif;
          font-size: 1.65rem;
          font-weight: 700;
          color: var(--ink);
          letter-spacing: -0.02em;
        }
        .brand-sub {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.72rem;
          color: var(--muted);
          text-transform: uppercase;
          letter-spacing: 0.14em;
        }
        .status-pill {
          display: inline-flex;
          align-items: center;
          gap: 0.45rem;
          background: var(--card);
          border: 1px solid var(--border);
          border-radius: 999px;
          padding: 0.32rem 0.85rem;
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.72rem;
          color: var(--ink);
          box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        }
        .status-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--teal); display: inline-block; }

        /* Segmented Tabs */
        [data-baseweb="tab-list"] {
          background: var(--subtle);
          padding: 4px;
          border-radius: 10px;
          border: 1px solid var(--border);
          gap: 4px;
          margin-bottom: 1.25rem;
          width: fit-content;
        }
        [data-baseweb="tab"] {
          background: transparent !important;
          border-radius: 7px !important;
          padding: 0.45rem 1.05rem !important;
          font-family: 'Plus Jakarta Sans', sans-serif !important;
          font-size: 0.86rem !important;
          font-weight: 600 !important;
          color: var(--muted) !important;
          border: none !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
          background: var(--card) !important;
          color: var(--ink) !important;
          box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        }
        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }

        .stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] > div {
          background-color: var(--card) !important;
          border: 1px solid var(--border) !important;
          border-radius: 9px !important;
          font-family: 'Plus Jakarta Sans', sans-serif !important;
          color: var(--ink) !important;
        }
        [data-baseweb="select"] span, [data-baseweb="select"] div,
        [data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stThumbValue"] {
          color: var(--ink) !important;
        }
        .stButton > button:not([kind="primary"]) {
          background-color: var(--card) !important;
          color: var(--ink) !important;
          border: 1px solid var(--border) !important;
        }
        .stNumberInput button {
          background-color: var(--subtle) !important;
          color: var(--ink) !important;
          border-color: var(--border) !important;
        }

        .bento-card {
          background: var(--card);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 1.15rem 1.25rem;
          box-shadow: 0 1px 2px rgba(0,0,0,0.03), 0 6px 18px rgba(20,24,31,0.03);
          margin-bottom: 1rem;
        }
        .card-kicker {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.68rem;
          text-transform: uppercase;
          letter-spacing: 0.14em;
          color: var(--muted);
          font-weight: 600;
          margin-bottom: 0.65rem;
        }

        .kpi-grid {
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 0.85rem;
          margin-bottom: 1.15rem;
        }
        .kpi-tile {
          background: var(--card);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 0.9rem 1.05rem;
          box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        }
        .kpi-label {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.68rem;
          text-transform: uppercase;
          letter-spacing: 0.1em;
          color: var(--muted);
        }
        .kpi-val {
          font-family: 'Newsreader', Georgia, serif;
          font-size: 1.65rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.15;
          margin: 0.22rem 0 0.12rem 0;
        }
        .kpi-sub {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.71rem;
          color: var(--teal);
        }

        .verdict-card {
          border-radius: 12px;
          padding: 1.1rem 1.25rem;
          border: 1px solid var(--border);
          margin: 0.5rem 0 1rem 0;
        }
        .verdict-badge {
          display: inline-block;
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.68rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.12em;
          padding: 0.22rem 0.6rem;
          border-radius: 6px;
          margin-bottom: 0.45rem;
          color: #ffffff;
        }
        .verdict-title {
          font-family: 'Newsreader', Georgia, serif;
          font-size: 1.5rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.2rem 0;
        }
        .verdict-meta {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.76rem;
          color: var(--muted);
        }

        .bar-row { margin-bottom: 0.68rem; }
        .bar-row:last-child { margin-bottom: 0; }
        .bar-head {
          display: flex;
          justify-content: space-between;
          font-size: 0.82rem;
          font-weight: 500;
          margin-bottom: 0.22rem;
        }
        .bar-mono { font-family: 'JetBrains Mono', monospace; font-size: 0.77rem; color: var(--muted); }
        .bar-track {
          height: 8px;
          background: var(--subtle);
          border-radius: 999px;
          overflow: hidden;
        }
        .bar-fill { height: 100%; border-radius: 999px; }

        .ed-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 0.86rem;
        }
        .ed-table th {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.69rem;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          color: var(--muted);
          text-align: left;
          padding: 0.6rem 0.65rem;
          border-bottom: 2px solid var(--ink);
        }
        .ed-table td {
          padding: 0.62rem 0.65rem;
          border-bottom: 1px solid var(--border);
          color: var(--ink);
        }
        .ed-table tr:last-child td { border-bottom: none; }
        .ed-num { text-align: right !important; font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; }
        .ed-pill {
          display: inline-block;
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.65rem;
          padding: 0.14rem 0.48rem;
          border-radius: 999px;
          background: #dcfce7;
          color: #166534;
          margin-left: 0.4rem;
        }

        [data-testid="stImage"] img {
          border: 1px solid var(--border);
          border-radius: 10px;
          box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_shap_card(title: str, shap_df: pd.DataFrame):
    top_df = shap_df.head(8)
    max_abs = float(top_df["SHAP Impact (Log-Odds)"].abs().max()) or 1.0
    rows = []
    for _, row in top_df.iterrows():
        val = float(row["SHAP Impact (Log-Odds)"])
        pct = min(100.0, (abs(val) / max_abs) * 100.0)
        color = "#b91c1c" if val >= 0 else "#15803d"
        tag = f"Risk {val:+.3f}" if val >= 0 else f"Safe {val:+.3f}"
        label = f"{row['Feature']} ({row['Value']})"
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-head"><span>{html.escape(label)}</span><span class="bar-mono">{tag}</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="bento-card"><div class="card-kicker">{html.escape(title)}</div>{"".join(rows)}</div>',
        unsafe_allow_html=True,
    )


def render_global_shap_card(shap_imp: list[dict]):
    max_val = max(r["mean_abs_shap"] for r in shap_imp) or 1.0
    rows = []
    for r in shap_imp[:9]:
        pct = (r["mean_abs_shap"] / max_val) * 100.0
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-head"><span>{html.escape(r["feature"])}</span><span class="bar-mono">{r["mean_abs_shap"]:.4f}</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:#0f766e;"></div></div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="bento-card"><div class="card-kicker">Global Mean |SHAP| Feature Importance (XGBoost)</div>{"".join(rows)}</div>',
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


st.set_page_config(page_title="LedgerForensics — Invoice OCR & Fraud Audit", layout="wide", initial_sidebar_state="collapsed")
inject_design_system()

bundle, explainer = load_fraud_bundle()
bench = load_benchmark_json()

st.markdown(
    """
    <div class="topbar">
      <div class="brand-wrap">
        <span class="brand-name">LedgerForensics</span>
        <span class="brand-sub">OpenCV &middot; RapidOCR &middot; XGBoost &middot; SHAP</span>
      </div>
      <div class="status-pill">
        <span class="status-dot"></span>
        <span>CER -29.8% &middot; PR-AUC 0.9367 &middot; F1 0.8636</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_bench = st.tabs([
    "Scan & Audit Workbench",
    "Pipeline Benchmarks",
])

with tab_live:
    c_mode, c_scen, c_seed, c_thresh = st.columns([1.4, 1.8, 0.7, 1.3], gap="medium")
    with c_mode:
        source_mode = st.radio(
            "Input source",
            ["Synthetic degraded scan", "Upload PNG/JPG"],
            horizontal=True,
        )
    img_bgr = None
    gt_rec = None

    if source_mode == "Upload PNG/JPG":
        with c_scen:
            up_file = st.file_uploader("Upload invoice image", type=["png", "jpg", "jpeg"])
            if up_file is not None:
                pil_img = Image.open(up_file).convert("RGB")
                img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        with c_thresh:
            risk_threshold = st.slider("Alert threshold", 0.15, 0.90, float(bundle["threshold"]), 0.05)
    else:
        with c_scen:
            scenario = st.selectbox(
                "Audit scenario",
                ["arithmetic_mismatch", "price_outlier", "round_weekend", "duplicate_invoice", "Legitimate"],
                format_func=lambda x: {
                    "Legitimate": "Legitimate Weekday Invoice",
                    "arithmetic_mismatch": "Tampered Total (Arithmetic Mismatch)",
                    "price_outlier": "Inflated Vendor Amount (Price Outlier)",
                    "round_weekend": "Weekend Round-Hundred Padding",
                    "duplicate_invoice": "Duplicate Invoice ID Replay",
                }[x],
            )
        with c_seed:
            seed_val = st.number_input("Seed", min_value=1, max_value=999, value=7, step=1)
        with c_thresh:
            risk_threshold = st.slider("Alert threshold", 0.15, 0.90, float(bundle["threshold"]), 0.05)

        gt_rec = _force_pattern_record(scenario, int(seed_val))
        img_bgr = render_invoice_image(gt_rec, np.random.default_rng(int(seed_val) + 50), degrade=True)

    if img_bgr is not None:
        cleaned_bgr, skew_deg = preprocess_invoice_image(img_bgr)
        ocr_raw = run_ocr(img_bgr)
        ocr_clean = run_ocr(cleaned_bgr)
        parsed = parse_invoice_fields(ocr_clean["text"])

        left_scans, right_audit = st.columns([1.05, 1], gap="large")
        with left_scans:
            s1, s2 = st.columns(2, gap="small")
            with s1:
                st.markdown('<div class="card-kicker">Raw Degraded Scan</div>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), width="stretch")
                st.caption(f"OCR confidence: {ocr_raw['mean_confidence']:.1%}")
            with s2:
                st.markdown(f'<div class="card-kicker">OpenCV Deskew ({skew_deg:+.2f} deg)</div>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB), width="stretch")
                st.caption(f"Cleaned confidence: {ocr_clean['mean_confidence']:.1%}")

        with right_audit:
            st.markdown('<div class="card-kicker">Extracted Ledger Fields (Human-in-the-Loop)</div>', unsafe_allow_html=True)
            e1, e2, e3 = st.columns(3)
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

            v_col, item_col = st.columns([2, 1])
            vendor_val = v_col.text_input(
                "Vendor",
                value=str(parsed["vendor"] or (gt_rec["vendor"] if gt_rec else "Apex Cloud Services")),
            )
            item_cnt = int(item_col.number_input("Line items", min_value=1, max_value=20, value=int(gt_rec["line_item_count"] if gt_rec else 3)))

            f1, f2 = st.columns(2)
            dup_flag = int(f1.checkbox("Duplicate Invoice ID", value=(gt_rec is not None and gt_rec["fraud_reason"] == "duplicate_invoice")))
            wknd_flag = int(f2.checkbox("Weekend Billing Date", value=(gt_rec is not None and bool(gt_rec["is_weekend"]))))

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
            bg, border_c = ("#fef2f2", "#b91c1c") if flagged else ("#f0fdf4", "#15803d")
            badge_txt = "FLAGGED FOR AP AUDIT" if flagged else "CLEARED — LOW RISK"
            residual = abs(tot_val - (sub_val + tax_val))

            st.markdown(
                f"""
                <div class="verdict-card" style="background:{bg};border-color:{border_c};">
                  <span class="verdict-badge" style="background:{border_c};">{badge_txt}</span>
                  <div class="verdict-title">Fraud Risk Score: {risk_prob:.1%}</div>
                  <div class="verdict-meta">Threshold: {risk_threshold:.0%} &middot; Arithmetic mismatch: ${residual:,.2f} &middot; Vendor Z-score: {feat_dict['amount_zscore_vendor']:+.2f}</div>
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

            render_shap_card("Per-Invoice SHAP Risk Attribution (Log-Odds)", shap_df)

with tab_bench:
    if bench:
        ocr_b = bench["ocr_benchmark"]
        ml_b = bench["ml_benchmark"]

        st.markdown(
            f"""
            <div class="kpi-grid">
              <div class="kpi-tile"><div class="kpi-label">CER Reduction</div><div class="kpi-val">-{ocr_b['cer_reduction_pct']}%</div><div class="kpi-sub">{ocr_b['raw_cer']:.4f} &rarr; {ocr_b['clean_cer']:.4f}</div></div>
              <div class="kpi-tile"><div class="kpi-label">Total Extraction</div><div class="kpi-val">{ocr_b['clean_total_acc']:.0%}</div><div class="kpi-sub">{ocr_b['n_images']} degraded scans</div></div>
              <div class="kpi-tile"><div class="kpi-label">XGBoost PR-AUC</div><div class="kpi-val">{ml_b['metrics_table'][0]['pr_auc']:.4f}</div><div class="kpi-sub">ROC-AUC {ml_b['metrics_table'][0]['roc_auc']:.4f}</div></div>
              <div class="kpi-tile"><div class="kpi-label">XGBoost Precision</div><div class="kpi-val">{ml_b['metrics_table'][0]['precision']:.1%}</div><div class="kpi-sub">F1 {ml_b['metrics_table'][0]['f1']:.4f} @ tau={ml_b['best_threshold']}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_t1, col_t2 = st.columns([1.1, 1], gap="medium")
        with col_t1:
            ml_rows = "".join(
                f"<tr><td><strong>{r['model']}</strong>"
                + ("<span class='ed-pill'>Best PR-AUC</span>" if i == 0 else "")
                + f"</td><td class='ed-num'>{r['roc_auc']:.4f}</td><td class='ed-num'><strong>{r['pr_auc']:.4f}</strong></td>"
                f"<td class='ed-num'><strong>{r['f1']:.4f}</strong></td><td class='ed-num'>{r['precision']:.4f}</td><td class='ed-num'>{r['recall']:.4f}</td></tr>"
                for i, r in enumerate(ml_b["metrics_table"])
            )
            st.markdown(
                f"""
                <div class="bento-card">
                  <div class="card-kicker">Fraud Classification Benchmark ({ml_b['dataset_rows']:,} Invoices &middot; {ml_b['fraud_rate']:.1%} Fraud Rate)</div>
                  <table class="ed-table">
                    <thead><tr><th>Model</th><th class="ed-num">ROC-AUC</th><th class="ed-num">PR-AUC</th><th class="ed-num">F1</th><th class="ed-num">Precision</th><th class="ed-num">Recall</th></tr></thead>
                    <tbody>{ml_rows}</tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_t2:
            render_global_shap_card(ml_b["shap_importance"])
    else:
        st.info("Run `python run_benchmark.py` to generate `artifacts/benchmark_metrics.json`.")
