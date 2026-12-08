"""Synthetic realistic invoice generator (images + ground-truth + tabular dataset)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VENDORS = [
    {"name": "Apex Cloud Services", "category": "SaaS", "mean_sub": 1250.0, "std_sub": 260.0, "tax_rate": 0.08},
    {"name": "Metro Logistics Freight", "category": "Shipping", "mean_sub": 680.0, "std_sub": 140.0, "tax_rate": 0.05},
    {"name": "Vanguard Office Supply", "category": "Supplies", "mean_sub": 310.0, "std_sub": 75.0, "tax_rate": 0.07},
    {"name": "Precision Hardware Co", "category": "Equipment", "mean_sub": 2400.0, "std_sub": 450.0, "tax_rate": 0.09},
    {"name": "Northstar Legal Group", "category": "Consulting", "mean_sub": 3200.0, "std_sub": 520.0, "tax_rate": 0.06},
]

LINE_ITEMS_BY_CAT = {
    "SaaS": ["Compute Cluster Tier-2", "Managed Database Seat", "API Gateway Bandwidth"],
    "Shipping": ["Priority LTL Freight", "Fuel Surcharge", "Pallet Handling Fee"],
    "Supplies": ["Ergonomic Desk Kit", "Laser Toner Pack", "Thermal Paper Rolls"],
    "Equipment": ["Workstation Dock Pro", "Calibration Sensor", "Rack UPS Module"],
    "Consulting": ["Contract Compliance Audit", "IP Filing Review", "Advisory Retainer"],
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if os.path.exists(candidate):
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def generate_invoice_record(
    idx: int,
    rng: np.random.Generator,
    is_fraud: bool | None = None,
    seen_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a single invoice ground-truth record with realistic anomaly patterns."""
    vendor_info = VENDORS[int(rng.integers(0, len(VENDORS)))]
    fraud = bool(rng.random() < 0.12) if is_fraud is None else bool(is_fraud)

    base_date = datetime(2025, 1, 1) + timedelta(days=int(rng.integers(0, 360)))
    # Legitimate invoices are mostly weekdays (~5% genuine weekend rush orders)
    if not fraud and base_date.weekday() >= 5 and rng.random() > 0.05:
        base_date -= timedelta(days=2)

    invoice_id = f"INV-{2025000 + idx}"
    n_items = int(rng.integers(2, 4))
    raw_weights = rng.dirichlet(np.ones(n_items))

    # Legitimate invoices have heavy-tailed occasional bulk orders + ~6% round retainers + minor rounding
    if not fraud and rng.random() < 0.06:
        subtotal = float(int(rng.integers(5, 25)) * 100)
    elif not fraud and rng.random() < 0.05:
        subtotal = round(float(vendor_info["mean_sub"] * rng.uniform(1.8, 2.5)), 2)
    else:
        subtotal = round(float(max(85.0, rng.normal(vendor_info["mean_sub"], vendor_info["std_sub"]))), 2)

    tax_rate = vendor_info["tax_rate"]
    tax = round(subtotal * tax_rate, 2)
    # Occasional minor legitimate rounding/fee adjustment ($0 to $2.50)
    minor_adj = round(float(rng.uniform(-1.5, 2.5)), 2) if (not fraud and rng.random() < 0.08) else 0.0
    total = round(subtotal + tax + minor_adj, 2)
    fraud_reason = "legitimate"

    if fraud:
        pattern = str(rng.choice([
            "arithmetic_mismatch",
            "price_outlier",
            "duplicate_invoice",
            "round_weekend",
        ]))
        fraud_reason = pattern
        if pattern == "arithmetic_mismatch":
            # Subtle to moderate total tampering (+$18 to +$260)
            delta = round(float(rng.uniform(18.0, 260.0)), 2)
            total = round(subtotal + tax + delta, 2)
        elif pattern == "price_outlier":
            subtotal = round(vendor_info["mean_sub"] * float(rng.uniform(1.9, 3.4)), 2)
            tax = round(subtotal * tax_rate, 2)
            total = round(subtotal + tax, 2)
        elif pattern == "duplicate_invoice" and seen_ids:
            invoice_id = str(rng.choice(seen_ids))
            subtotal = round(subtotal * float(rng.uniform(1.05, 1.35)), 2)
            tax = round(subtotal * tax_rate, 2)
            total = round(subtotal + tax, 2)
        else:
            # Round-number padding billed on a weekend
            days_to_sat = (5 - base_date.weekday()) % 7
            base_date += timedelta(days=days_to_sat)
            subtotal = float(int(rng.integers(12, 48)) * 100)
            tax = round(subtotal * tax_rate, 2)
            total = round(subtotal + tax, 2)

    item_names = LINE_ITEMS_BY_CAT[vendor_info["category"]]
    line_items = []
    running = 0.0
    for i in range(n_items):
        amt = round(subtotal * float(raw_weights[i]), 2) if i < n_items - 1 else round(subtotal - running, 2)
        running += amt
        line_items.append({"desc": item_names[i % len(item_names)], "amount": amt})

    return {
        "invoice_id": invoice_id,
        "vendor": vendor_info["name"],
        "category": vendor_info["category"],
        "vendor_mean_sub": vendor_info["mean_sub"],
        "vendor_std_sub": vendor_info["std_sub"],
        "expected_tax_rate": tax_rate,
        "date": base_date.strftime("%Y-%m-%d"),
        "day_of_week": base_date.weekday(),
        "is_weekend": int(base_date.weekday() >= 5),
        "line_items": line_items,
        "line_item_count": n_items,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "is_fraud": int(fraud),
        "fraud_reason": fraud_reason,
    }


def render_invoice_image(
    record: dict[str, Any],
    rng: np.random.Generator,
    degrade: bool = True,
) -> np.ndarray:
    """Render an invoice as an OpenCV BGR array with optional real-world scan noise/skew."""
    w, h = 900, 1100
    img = Image.new("RGB", (w, h), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(34)
    f_head = _load_font(22)
    f_body = _load_font(20)

    # Header band
    draw.rectangle([45, 45, w - 45, 130], fill=(240, 244, 248), outline=(190, 200, 212), width=2)
    draw.text((65, 65), "INVOICE", fill=(18, 32, 54), font=f_title)
    draw.text((540, 62), f"Invoice No: {record['invoice_id']}", fill=(25, 35, 50), font=f_head)
    draw.text((540, 94), f"Date: {record['date']}", fill=(55, 65, 81), font=f_body)

    # Vendor block
    draw.text((60, 165), f"Vendor: {record['vendor']}", fill=(20, 25, 35), font=f_head)
    draw.text((60, 200), f"Category: {record['category']}", fill=(70, 80, 95), font=f_body)
    draw.line([(50, 245), (w - 50, 245)], fill=(120, 130, 145), width=2)

    # Line item table header
    draw.text((65, 265), "Description", fill=(20, 25, 35), font=f_head)
    draw.text((680, 265), "Amount ($)", fill=(20, 25, 35), font=f_head)
    draw.line([(50, 300), (w - 50, 300)], fill=(160, 170, 180), width=1)

    y = 325
    for item in record["line_items"]:
        draw.text((65, y), item["desc"], fill=(30, 41, 59), font=f_body)
        draw.text((690, y), f"{item['amount']:.2f}", fill=(30, 41, 59), font=f_body)
        y += 55

    draw.line([(50, y + 25), (w - 50, y + 25)], fill=(120, 130, 145), width=2)

    # Totals section
    ty = y + 55
    draw.text((520, ty), f"Subtotal: ${record['subtotal']:.2f}", fill=(30, 41, 59), font=f_head)
    draw.text((520, ty + 45), f"Tax: ${record['tax']:.2f}", fill=(30, 41, 59), font=f_head)
    draw.rectangle([500, ty + 90, w - 55, ty + 145], fill=(242, 246, 250), outline=(45, 65, 95), width=2)
    draw.text((520, ty + 104), f"TOTAL: ${record['total']:.2f}", fill=(15, 23, 42), font=f_head)

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    if not degrade:
        return bgr

    # 1. Rotation skew (-7 to +7 degrees, avoiding near-zero)
    angle = float(rng.choice([-1, 1]) * rng.uniform(3.5, 7.5))
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    bgr = cv2.warpAffine(bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=(245, 245, 242))

    # 2. Uneven scanner shadow/illumination gradient
    grad = np.linspace(0.68, 1.02, w, dtype=np.float32)[None, :, None]
    bgr = np.clip(bgr.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # 3. Mild sensor blur + Gaussian noise
    bgr = cv2.GaussianBlur(bgr, (3, 3), 0.7)
    noise = rng.normal(0, 8.0, bgr.shape).astype(np.float32)
    bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return bgr


def canonical_truth_text(record: dict[str, Any]) -> str:
    """Reference text used to evaluate OCR Character/Word Error Rate."""
    lines = [
        f"INVOICE Invoice No: {record['invoice_id']} Date: {record['date']}",
        f"Vendor: {record['vendor']} Category: {record['category']}",
    ]
    for item in record["line_items"]:
        lines.append(f"{item['desc']} {item['amount']:.2f}")
    lines.append(f"Subtotal: ${record['subtotal']:.2f}")
    lines.append(f"Tax: ${record['tax']:.2f}")
    lines.append(f"TOTAL: ${record['total']:.2f}")
    return "\n".join(lines)
