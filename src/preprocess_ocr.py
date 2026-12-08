"""OpenCV preprocessing, RapidOCR extraction, field parsing, and CER/WER metrics."""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

_OCR_ENGINE: RapidOCR | None = None


def get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document skew angle in degrees from foreground pixel box."""
    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    # Remove tiny noise specks before fitting minimum area rectangle
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    dilated = cv2.dilate(inv, kernel, iterations=2)
    coords = np.column_stack(np.where(dilated > 0))
    if len(coords) < 100:
        return 0.0

    # cv2.minAreaRect expects (x, y) coordinates -> swap (row, col)
    pts = coords[:, ::-1].astype(np.float32)
    angle = cv2.minAreaRect(pts)[-1]
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    if abs(angle) < 0.4 or abs(angle) > 20.0:
        return 0.0
    return float(angle)


def preprocess_invoice_image(img_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate skew from illumination-normalized mask, deskew, and upscale for OCR."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Illumination normalization creates a shadow-free binary mask for skew estimation
    bg = cv2.GaussianBlur(gray, (61, 61), 0)
    norm = cv2.divide(gray, bg, scale=255.0)
    skew = estimate_skew_angle(norm)

    # Rotate the original image to preserve anti-aliased glyph & inter-word spacing
    h, w = img_bgr.shape[:2]
    deskewed = img_bgr
    if abs(skew) >= 0.4:
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), skew, 1.0)
        deskewed = cv2.warpAffine(
            img_bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )

    # Upscale 1.35x so small spaces and punctuation stay crisp for RapidOCR
    upscaled = cv2.resize(deskewed, None, fx=1.35, fy=1.35, interpolation=cv2.INTER_CUBIC)
    return upscaled, skew


def run_ocr(img_bgr: np.ndarray) -> dict[str, Any]:
    """Run RapidOCR on a BGR image and return text, line boxes, and mean confidence."""
    engine = get_ocr_engine()
    result, _ = engine(img_bgr)
    if not result:
        return {"text": "", "lines": [], "mean_confidence": 0.0}

    lines = []
    confs = []
    for item in result:
        box, text, conf = item[0], str(item[1]), float(item[2])
        lines.append({"box": box, "text": text, "conf": conf})
        confs.append(conf)

    return {
        "text": "\n".join(l["text"] for l in lines),
        "lines": lines,
        "mean_confidence": float(np.mean(confs)) if confs else 0.0,
    }


def _extract_money_after_keyword(text: str, keyword: str) -> float | None:
    pattern = rf"{keyword}\s*[:#.;,]?\s*[$S]?\s*([0-9,]+)[.\s](\d{{2}})"
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return float(f"{m.group(1).replace(',', '')}.{m.group(2)}")
    except ValueError:
        return None


def parse_invoice_fields(ocr_text: str) -> dict[str, Any]:
    """Extract structured invoice fields from raw OCR text."""
    inv_match = re.search(r"(INV[-–—.\s]?\d{4,8})", ocr_text, flags=re.IGNORECASE)
    date_match = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", ocr_text)
    vendor_match = re.search(r"Vendor\s*[:#.]?\s*([A-Za-z0-9 &.,'-]+)", ocr_text, flags=re.IGNORECASE)

    subtotal = _extract_money_after_keyword(ocr_text, r"Subtotal")
    tax = _extract_money_after_keyword(ocr_text, r"Tax")
    # Match standalone TOTAL (not Subtotal), tolerating `$`/`S` and `.`/space OCR confusion
    total_match = re.search(
        r"(?<!Sub)TOTAL\s*[:#.;,]?\s*[$S]?\s*([0-9,]+)[.\s](\d{2})",
        ocr_text,
        flags=re.IGNORECASE,
    )
    total = float(f"{total_match.group(1).replace(',', '')}.{total_match.group(2)}") if total_match else None

    return {
        "invoice_id": inv_match.group(1).replace(" ", "") if inv_match else None,
        "date": date_match.group(1).replace("/", "-") if date_match else None,
        "vendor": vendor_match.group(1).strip() if vendor_match else None,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
    }


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ca = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ca == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def compute_cer(pred_text: str, ref_text: str) -> float:
    """Character Error Rate (lower is better)."""
    p = re.sub(r"\s+", " ", pred_text.strip().lower())
    r = re.sub(r"\s+", " ", ref_text.strip().lower())
    if not r:
        return 0.0
    return _levenshtein(p, r) / len(r)


def compute_wer(pred_text: str, ref_text: str) -> float:
    """Word Error Rate (lower is better)."""
    pw = pred_text.strip().lower().split()
    rw = ref_text.strip().lower().split()
    if not rw:
        return 0.0
    return _levenshtein(pw, rw) / len(rw)
