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


def inject_swiss_ledger_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=IBM+Plex+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

        :root {
          --paper: #faf9f5;
          --sheet: #ffffff;
          --ink: #111827;
          --muted: #4b5563;
          --cobalt: #1d4ed8;
          --vermilion: #dc2626;
          --forest: #15803d;
        }

        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
          color-scheme: light !important;
          background-color: var(--paper) !important;
          color: var(--ink) !important;
          font-family: 'Inter', -apple-system, sans-serif;
        }
        [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
        .stRadio label, .stRadio span, .stCheckbox label, .stCheckbox span,
        .stMarkdown p, .stMarkdown li, [data-testid="stSlider"] div,
        [data-baseweb="select"] span, [data-baseweb="select"] div,
        [data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stThumbValue"] {
          color: var(--ink) !important;
        }
        [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {
          background-color: #ffffff !important;
          color: var(--ink) !important;
          border: 1.5px solid var(--ink) !important;
          border-radius: 0 !important;
        }
        ul[role="listbox"] li { color: var(--ink) !important; }
        [data-testid="stHeader"] { background: transparent; height: 0; }
        [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer, [data-testid="collapsedControl"] {
          display: none !important;
        }

        .block-container { max-width: 1260px; padding-top: 1.3rem !important; padding-bottom: 2.5rem !important; }

        /* Double-rule Swiss Masthead */
        .ledger-head {
          display: flex; justify-content: space-between; align-items: center;
          border-top: 3px solid var(--ink); border-bottom: 1.5px solid var(--ink);
          padding: 0.75rem 0; margin-bottom: 1rem; gap: 1rem; flex-wrap: wrap;
        }
        .ledger-title {
          font-family: 'DM Serif Display', Georgia, serif; font-size: 2rem; line-height: 1.05;
          color: var(--ink); margin: 0;
        }
        .ledger-meta {
          font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: var(--muted);
          text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.25rem;
        }
        .rubber-stamp {
          font-family: 'IBM Plex Mono', monospace; font-weight: 700; font-size: 0.85rem;
          text-transform: uppercase; letter-spacing: 0.14em;
          padding: 0.42rem 0.9rem; border: 2.5px solid var(--vermilion); color: var(--vermilion);
          transform: rotate(-2deg); background: #fef2f2;
        }
        .rubber-stamp.ok {
          border-color: var(--forest); color: var(--forest); background: #f0fdf4;
        }

        /* Sharp 0px Swiss inputs */
        .stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] > div {
          background: var(--sheet) !important;
          border: 1.5px solid var(--ink) !important;
          border-radius: 0 !important;
          color: var(--ink) !important;
          font-family: 'IBM Plex Mono', monospace !important;
          font-size: 0.82rem !important;
        }
        .stNumberInput button {
          background: #f3f4f6 !important; color: var(--ink) !important; border-radius: 0 !important;
        }

        .swiss-box {
          background: var(--sheet);
          border: 1.5px solid var(--ink);
          padding: 0.85rem 0.95rem;
          margin-bottom: 0.85rem;
        }
        .swiss-label {
          font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; font-weight: 700;
          text-transform: uppercase; letter-spacing: 0.12em; color: var(--cobalt);
          border-bottom: 1px solid #e5e7eb; padding-bottom: 0.35rem; margin-bottom: 0.65rem;
        }
        .audit-row {
          display: flex; justify-content: space-between;
          font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem;
          padding: 0.28rem 0; border-bottom: 1px dashed #e5e7eb;
        }
        .audit-row:last-child { border-bottom: none; }

        [data-testid="stImage"] img {
          border: 1.5px solid var(--ink);
          border-radius: 0 !important;
        }

        .swiss-table { width: 100%; border-collapse: collapse; font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; }
        .swiss-table th {
          text-align: left; padding: 0.48rem 0.5rem; border-bottom: 2px solid var(--ink);
          text-transform: uppercase; font-size: 0.66rem; color: var(--muted);
        }
        .swiss-table td { padding: 0.48rem 0.5rem; border-bottom: 1px solid #e5e7eb; }
        .sw-num { text-align: right !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_tornado_shap_svg(shap_df: pd.DataFrame):
    top_df = shap_df.head(7).iloc[::-1]
    w, h = 440, 235
    cx, pad_l, pad_r, row_h = 262, 184, 20, 27
    max_abs = float(top_df["SHAP Impact (Log-Odds)"].abs().max()) or 1.0
    half_span = min(cx - pad_l, w - cx - pad_r) - 10

    elems = [f'<line x1="{cx}" y1="10" x2="{cx}" y2="{h-22}" stroke="#111827" stroke-width="1.4"/>']
    for idx, (_, row) in enumerate(top_df.iterrows()):
        y = 18 + idx * row_h
        val = float(row["SHAP Impact (Log-Odds)"])
        bar_len = max(2.0, (abs(val) / max_abs) * half_span)
        col = "#dc2626" if val >= 0 else "#15803d"
        bx = cx if val >= 0 else cx - bar_len
        short_name = str(row["Feature"])[:26]
        elems.append(f'<text x="{pad_l - 8}" y="{y + 12}" text-anchor="end" font-size="9.5" fill="#111827" font-family="IBM Plex Mono,monospace">{html.escape(short_name)}</text>')
        elems.append(f'<rect x="{bx:.1f}" y="{y + 2}" width="{bar_len:.1f}" height="14" fill="{col}"/>')
        lx = (bx + bar_len + 4) if val >= 0 else (bx - 4)
        anc = "start" if val >= 0 else "end"
        elems.append(f'<text x="{lx:.1f}" y="{y + 12}" text-anchor="{anc}" font-size="8.5" fill="{col}" font-family="IBM Plex Mono,monospace">{val:+.2f}</text>')

    elems.append(f'<text x="{cx - 35}" y="{h - 6}" text-anchor="end" font-size="8" fill="#15803d" font-family="IBM Plex Mono,monospace">&larr; SAFER</text>')
    elems.append(f'<text x="{cx + 35}" y="{h - 6}" text-anchor="start" font-size="8" fill="#dc2626" font-family="IBM Plex Mono,monospace">HIGHER RISK &rarr;</text>')
    svg = f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;">{"".join(elems)}</svg>'
    st.markdown(f'<div class="swiss-box"><div class="swiss-label">Tornado SHAP Attribution (Log-Odds)</div>{svg}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading XGBoost audit model...")
def load_fraud_bundle():
    if os.path.exists(ARTIFACT_MODEL):
        bundle = joblib.load(ARTIFACT_MODEL)
    else:
        res = train_and_evaluate_models(seed=42)
        bundle = {"xgb_model": res["xgb_model"], "vendor_stats": res["vendor_stats"], "threshold": res["best_threshold"]}
    return bundle, shap.TreeExplainer(bundle["xgb_model"])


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
        rec = generate_invoice_record(seed_offset + attempt, rng, is_fraud=True, seen_ids=["INV-2025001", "INV-2025002"])
        if rec["fraud_reason"] == pattern:
            return rec
    return generate_invoice_record(seed_offset, rng, is_fraud=True)


st.set_page_config(page_title="LEDGERFORENSICS // AP Audit Sheet", layout="wide", initial_sidebar_state="collapsed")
inject_swiss_ledger_styles()

bundle, explainer = load_fraud_bundle()
bench = load_benchmark_json()
st.markdown(
    """
    <div class="ledger-head">
      <div>
        <h1 class="ledger-title">LEDGERFORENSICS</h1>
        <div class="ledger-meta">Accounts Payable Forensic Audit Sheet &middot; OpenCV Deskew + RapidOCR + XGBoost + TreeSHAP</div>
      </div>
      <div class="ledger-meta" style="text-align:right;">
        <div>FORM AP-402 // SWISS AUDIT LEDGER</div>
        <div style="color:#1d4ed8;font-weight:600;">ZERO-TRUST DOCUMENT &amp; LEDGER VERIFICATION</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top inline controls strip
c_mode, c_scen, c_seed, c_th = st.columns([1.2, 1.8, 0.7, 1.3], gap="medium")
with c_mode:
    source_mode = st.radio("Source", ["Synthetic degraded scan", "Upload PNG/JPG"], horizontal=True)

img_bgr = None
gt_rec = None
if source_mode == "Upload PNG/JPG":
    with c_scen:
        up_file = st.file_uploader("Upload invoice scan", type=["png", "jpg", "jpeg"])
        if up_file is not None:
            img_bgr = cv2.cvtColor(np.array(Image.open(up_file).convert("RGB")), cv2.COLOR_RGB2BGR)
    with c_th:
        risk_threshold = st.slider("Audit cutoff", 0.15, 0.90, float(bundle["threshold"]), 0.05)
else:
    with c_scen:
        scenario = st.selectbox(
            "Test scenario",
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
    with c_th:
        risk_threshold = st.slider("Audit cutoff", 0.15, 0.90, float(bundle["threshold"]), 0.05)
    gt_rec = _force_pattern_record(scenario, int(seed_val))
    img_bgr = render_invoice_image(gt_rec, np.random.default_rng(int(seed_val) + 50), degrade=True)

if img_bgr is not None:
    cleaned_bgr, skew_deg = preprocess_invoice_image(img_bgr)
    ocr_raw = run_ocr(img_bgr)
    ocr_clean = run_ocr(cleaned_bgr)
    parsed = parse_invoice_fields(ocr_clean["text"])

    col_scans, col_form, col_shap = st.columns([0.95, 1.0, 1.15], gap="medium")

    with col_form:
        st.markdown('<div class="swiss-label">02 / Extracted Ledger Fields</div>', unsafe_allow_html=True)
        sub_val = st.number_input("Subtotal ($)", value=float(parsed["subtotal"] if parsed["subtotal"] is not None else (gt_rec["subtotal"] if gt_rec else 0.0)), step=10.0)
        tax_val = st.number_input("Tax ($)", value=float(parsed["tax"] if parsed["tax"] is not None else (gt_rec["tax"] if gt_rec else 0.0)), step=5.0)
        tot_val = st.number_input("Stated Total ($)", value=float(parsed["total"] if parsed["total"] is not None else (gt_rec["total"] if gt_rec else 0.0)), step=10.0)
        vendor_val = st.text_input("Vendor", value=str(parsed["vendor"] or (gt_rec["vendor"] if gt_rec else "Apex Cloud Services")))
        item_cnt = int(st.number_input("Line items", min_value=1, max_value=20, value=int(gt_rec["line_item_count"] if gt_rec else 3)))
        dup_flag = int(st.checkbox("Duplicate Invoice ID", value=(gt_rec is not None and gt_rec["fraud_reason"] == "duplicate_invoice")))
        wknd_flag = int(st.checkbox("Weekend Billing Date", value=(gt_rec is not None and bool(gt_rec["is_weekend"]))))

    feat_dict = engineer_invoice_features(
        subtotal=sub_val, tax=tax_val, total=tot_val, vendor=vendor_val,
        is_weekend=wknd_flag, line_item_count=item_cnt, duplicate_id_flag=dup_flag,
        ocr_confidence=ocr_clean["mean_confidence"], vendor_stats=bundle["vendor_stats"],
    )
    X_row = pd.DataFrame([feat_dict], columns=FEATURE_COLS)
    risk_prob = float(bundle["xgb_model"].predict_proba(X_row)[0, 1])
    shap_vals = explainer.shap_values(X_row)[0]
    flagged = risk_prob >= risk_threshold
    expected_tot = sub_val + tax_val
    residual = abs(tot_val - expected_tot)

    # Render Swiss Masthead + Rubber Stamp right below control strip (placed in top container via anchor or cleanly above columns)
    stamp_cls = "" if flagged else "ok"
    stamp_txt = f"AUDIT REQUIRED · {risk_prob:.1%}" if flagged else f"CLEARED · {risk_prob:.1%}"

    with col_form:
        st.markdown(
            f"""
            <div class="swiss-box" style="margin-top:0.5rem;">
              <div class="swiss-label">Arithmetic Audit &amp; Stamp</div>
              <div class="audit-row"><span>Expected (Sub+Tax)</span><strong>${expected_tot:,.2f}</strong></div>
              <div class="audit-row"><span>Stated Total</span><strong>${tot_val:,.2f}</strong></div>
              <div class="audit-row"><span>Mismatch Residual</span><strong style="color:{'#dc2626' if residual > 2 else '#15803d'};">${residual:,.2f}</strong></div>
              <div class="audit-row"><span>Vendor Z-Score</span><strong>{feat_dict['amount_zscore_vendor']:+.2f} sigma</strong></div>
              <div style="margin-top:0.7rem;text-align:center;">
                <span class="rubber-stamp {stamp_cls}" style="display:inline-block;">{stamp_txt}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_scans:
        st.markdown('<div class="swiss-label">01 / Document Scan Comparison</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB), caption=f"OpenCV Deskewed ({skew_deg:+.2f} deg) & 1.35x · Conf {ocr_clean['mean_confidence']:.1%}", width="stretch")
        with st.expander("View Raw Unprocessed Scan"):
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption=f"Raw Scan · Conf {ocr_raw['mean_confidence']:.1%}", width="stretch")

    with col_shap:
        st.markdown('<div class="swiss-label">03 / Forensic SHAP &amp; Benchmark</div>', unsafe_allow_html=True)
        shap_df = pd.DataFrame([
            {"Feature": FEATURE_LABELS[col], "Value": round(float(X_row.iloc[0][col]), 4), "SHAP Impact (Log-Odds)": round(float(sv), 4)}
            for col, sv in zip(FEATURE_COLS, shap_vals)
        ]).sort_values("SHAP Impact (Log-Odds)", key=lambda s: s.abs(), ascending=False)
        render_tornado_shap_svg(shap_df)

        if bench:
            ocr_b = bench["ocr_benchmark"]
            ml_b = bench["ml_benchmark"]
            ml_rows = "".join(
                f"<tr><td>{r['model'].split('(')[0].strip()}</td>"
                f"<td class='sw-num'><strong>{r['pr_auc']:.4f}</strong></td>"
                f"<td class='sw-num'><strong>{r['f1']:.4f}</strong></td>"
                f"<td class='sw-num'>{r['precision']:.1%}</td></tr>"
                for r in ml_b["metrics_table"]
            )
            st.markdown(
                f"""
                <div class="swiss-box">
                  <div class="swiss-label">Pipeline Benchmarks (CER -{ocr_b['cer_reduction_pct']}% &middot; n={ml_b['dataset_rows']:,})</div>
                  <table class="swiss-table">
                    <thead><tr><th>Model</th><th class="sw-num">PR-AUC</th><th class="sw-num">F1</th><th class="sw-num">Prec</th></tr></thead>
                    <tbody>{ml_rows}</tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
