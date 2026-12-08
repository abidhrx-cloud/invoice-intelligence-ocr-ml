# Automated Invoice Intelligence: OpenCV + RapidOCR + Fraud ML (XGBoost & SHAP)

An end-to-end computer vision, OCR, and tabular anomaly-detection system that cleans skewed/shadowed invoice scans, extracts structured accounting fields, and scores Accounts Payable fraud risk with per-invoice SHAP explanations.

## Pipeline Architecture
1. **Computer Vision Preprocessing (`src/preprocess_ocr.py`):** Estimates skew angle from an illumination-normalized mask (`cv2.divide(gray, GaussianBlur)` + Otsu `minAreaRect`) so uneven scanner shadows don't fool thresholding, deskews the anti-aliased scan, and upscales `1.35×` via bicubic interpolation.
2. **OCR Extraction & Regex Post-Processing:** Runs `RapidOCR` (ONNX Runtime) and extracts `invoice_id`, `vendor`, `date`, `subtotal`, `tax`, and `total` while handling real-world OCR confusions (`$`/`S`, `.`/space).
3. **Leak-Free Feature Engineering (`src/fraud_pipeline.py`):** Computes arithmetic residuals, tax-rate deviation, vendor amount Z-scores (fit strictly on legitimate training rows), weekend billing, round-hundred retainers, causal duplicate-ID detection, and OCR mean confidence.
4. **Fraud Modeling & SHAP Explainability:** Benchmarks **XGBoost (`scale_pos_weight`)** against **Balanced Logistic Regression** and **Unsupervised Isolation Forest** on stratified `1120 / 240 / 240` splits, tuning decision threshold (`0.45`) on validation PR-AUC/F1.

## Measured Results
### Stage 1 — OpenCV Preprocessing Impact (`20` Degraded Scans: Skew ±3.5°–7.5°, Shadow Gradient, Blur, Noise)
| Pipeline | CER (lower=better) | Mean Confidence | Total Amount Acc | Invoice ID Acc |
|---|---:|---:|---:|---:|
| Raw Degraded Scan | `0.2285` | `0.9874` | `100.0%` | `100.0%` |
| **OpenCV Deskew + 1.35× Upscale** | **`0.1605` (-29.8%)** | **`0.9881`** | **`100.0%`** | **`100.0%`** |

### Stage 2 — Fraud Detection Benchmark (`1,600` Invoices, `10.31%` Fraud Rate, Test `n = 240`)
| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| **XGBoost (`threshold=0.45`)** | **0.9886** | **0.9367** | **0.8636** | **0.9500** | 0.7917 |
| Logistic Regression (Balanced) | 0.9861 | 0.9070 | 0.7143 | 0.6250 | **0.8333** |
| Isolation Forest (Unsupervised) | 0.9306 | 0.7243 | 0.6667 | 0.7143 | 0.6250 |

**Top SHAP Fraud Drivers (Mean `|SHAP|`):** `Vendor Amount Z-Score (2.42)` → `Weekend Billing Flag (1.39)` → `Duplicate Invoice ID (1.26)` → `Arithmetic Mismatch $ (0.90)` → `Arithmetic Mismatch % (0.70)`.

## Quickstart
### Run or Host the Interactive Streamlit App ([app.py](app.py))
Includes `packages.txt` (`libgl1`, `libglib2.0-0`) for one-click Streamlit Community Cloud deployment:
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Reproduce Benchmarks or Run the Notebook
```bash
python run_benchmark.py
jupyter notebook invoice_intelligence_ocr_ml.ipynb
```

## Resume Bullets
- *Built an end-to-end invoice OCR and AP fraud pipeline (OpenCV, RapidOCR, XGBoost, SHAP), estimating skew on illumination-normalized masks to cut Character Error Rate by **29.8%** (`0.2285 → 0.1605`) with **100%** total/ID field extraction.*
- *Engineered leak-free vendor Z-score, arithmetic residual, and causal duplicate-ID features across 1,600 imbalanced invoices (`10.3%` fraud), reaching **0.9367 PR-AUC** and **0.8636 F1** (`95.0%` precision) vs. `0.7143` F1 for Logistic Regression, with per-invoice SHAP audit explanations deployed on Streamlit.*
