"""
utils.py — Utility Helpers for Smart ECG Analysis Platform
============================================================
Provides:
  • PDF report generator (reportlab)
  • File upload validator
  • Serial/hardware ECG stream simulator (ESP32 + AD8232)
  • Streamlit session-state manager
  • Download helper

Author  : Smart ECG Engineering Team
License : MIT (Educational Use)
"""

import os
import io
import time
import numpy as np
from datetime import datetime

from config import (
    REPORTS_DIR, DATASET_DIR, MODEL_DIR as MODELS_DIR,
    PROJECT_TITLE, PROJECT_VERSION, DISCLAIMER,
    CLASS_NAMES, CLASS_COLORS, ACCENT_CYAN,
    MIT_BIH_RECORDS,
)


# =============================================================================
# FILE VALIDATOR
# =============================================================================

ALLOWED_EXTENSIONS = {".csv", ".txt"}
MAX_FILE_SIZE_MB   = 50


def validate_upload(uploaded_file) -> tuple[bool, str]:
    """
    Validates a Streamlit UploadedFile object for size and extension.

    Returns
    -------
    (valid: bool, message: str)
    """
    if uploaded_file is None:
        return False, "No file provided."

    ext = os.path.splitext(uploaded_file.name)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type '{ext}'. Please upload .csv or .txt."

    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File too large ({size_mb:.1f} MB). Maximum allowed: {MAX_FILE_SIZE_MB} MB."

    return True, "OK"


def load_ecg_from_upload(uploaded_file) -> np.ndarray | None:
    """
    Parses a Streamlit UploadedFile (CSV or TXT) into a 1-D NumPy array.
    Takes the first numeric column for CSV files.

    Returns None on parse error.
    """
    try:
        import pandas as pd
        ext = os.path.splitext(uploaded_file.name)[-1].lower()
        if ext == ".csv":
            df  = pd.read_csv(uploaded_file)
            # Pick first numeric column
            num_cols = df.select_dtypes(include=[float, int]).columns
            if len(num_cols) == 0:
                return None
            return df[num_cols[0]].dropna().values.astype(np.float64)
        else:
            data = np.loadtxt(uploaded_file)
            if data.ndim > 1:
                data = data[:, 0]
            return data.astype(np.float64)
    except Exception:
        return None


# =============================================================================
# PDF REPORT GENERATOR
# =============================================================================

def generate_pdf_report(
    prediction_result: dict,
    ecg_signal:        np.ndarray | None = None,
    record_name:       str = "Upload",
    patient_id:        str = "DEMO",
) -> bytes:
    """
    Generates a professional PDF diagnostic report using reportlab.

    Parameters
    ----------
    prediction_result : dict returned by ECGPredictor.predict_full_signal().
    ecg_signal        : optional preprocessed signal array (for inline chart).
    record_name       : MIT-BIH record ID or uploaded filename.
    patient_id        : patient identifier.

    Returns
    -------
    PDF file content as bytes (ready for st.download_button).
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            HRFlowable,
        )

        buffer = io.BytesIO()
        doc    = SimpleDocTemplate(
            buffer, pagesize=A4,
            leftMargin=2*cm, rightMargin=2*cm,
            topMargin=2*cm, bottomMargin=2*cm,
        )

        styles = getSampleStyleSheet()

        # Custom styles
        title_style = ParagraphStyle(
            "ECGTitle",
            parent=styles["Title"],
            fontSize=18, textColor=colors.HexColor("#00F0FF"),
            spaceAfter=4,
        )
        sub_style = ParagraphStyle(
            "ECGSub", parent=styles["Normal"],
            fontSize=11, textColor=colors.HexColor("#94A3B8"),
            spaceAfter=10,
        )
        section_style = ParagraphStyle(
            "Section", parent=styles["Heading2"],
            fontSize=13, textColor=colors.HexColor("#0F172A"),
            spaceBefore=14, spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "Body", parent=styles["Normal"],
            fontSize=10, leading=14,
        )
        warn_style = ParagraphStyle(
            "Warn", parent=styles["Normal"],
            fontSize=9, textColor=colors.HexColor("#B45309"),
            leading=13,
        )

        dom_class  = prediction_result.get("dominant_class", "N")
        dom_name   = prediction_result.get("dominant_name", "Normal")
        beats      = prediction_result.get("beat_results", [])
        avg_conf   = (np.mean([b["confidence"] for b in beats])
                      if beats else 0.0)
        risk_level = beats[0]["risk_level"] if beats else "Low"
        risk_score = beats[0]["risk_score"] if beats else 0
        intervals  = prediction_result.get("interval_metrics", {})

        recs = beats[0]["recommendation"] if beats else []

        story = []

        # --- Header ---
        story.append(Paragraph("🫀 " + PROJECT_TITLE, title_style))
        story.append(Paragraph("AI-Enabled Cardiac Diagnostic Report", sub_style))
        story.append(HRFlowable(width="100%", thickness=1,
                                color=colors.HexColor("#CBD5E1")))
        story.append(Spacer(1, 0.3*cm))

        # --- Report metadata ---
        meta_data = [
            ["Report Date",    datetime.now().strftime("%Y-%m-%d %H:%M")],
            ["Patient ID",     patient_id],
            ["Record / File",  record_name],
            ["Beats Analysed", str(prediction_result.get("total_beats", 0))],
            ["Signal Duration",f"{prediction_result.get('signal_duration_s', 0):.1f} s"],
            ["Model Used",     "Random Forest / 1D-CNN (AI)"],
            ["Platform",       f"Smart ECG v{PROJECT_VERSION}"],
        ]
        meta_table = Table(meta_data, colWidths=[4.5*cm, 10*cm])
        meta_table.setStyle(TableStyle([
            ("FONTSIZE",    (0, 0), (-1, -1), 9),
            ("TEXTCOLOR",   (0, 0), (0, -1), colors.HexColor("#64748B")),
            ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1),
             [colors.HexColor("#F8FAFC"), colors.white]),
            ("GRID",        (0, 0), (-1, -1), 0.3, colors.HexColor("#E2E8F0")),
            ("TOPPADDING",  (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 0.4*cm))

        # --- AI Diagnosis ---
        story.append(Paragraph("AI Diagnostic Result", section_style))
        diag_data = [
            ["Predicted Rhythm",   dom_name],
            ["Class Symbol",       dom_class],
            ["AI Confidence",      f"{avg_conf:.2f}%"],
            ["Risk Level",         risk_level],
            ["Risk Score",         f"{risk_score} / 100"],
        ]
        diag_table = Table(diag_data, colWidths=[4.5*cm, 10*cm])
        diag_table.setStyle(TableStyle([
            ("FONTSIZE",    (0, 0), (-1, -1), 10),
            ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME",    (1, 0), (1, -1), "Helvetica"),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1),
             [colors.HexColor("#EFF6FF"), colors.white]),
            ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#BFDBFE")),
            ("TOPPADDING",  (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ]))
        story.append(diag_table)
        story.append(Spacer(1, 0.3*cm))

        # --- Intervals ---
        if intervals:
            story.append(Paragraph("ECG Interval Metrics", section_style))
            int_data = [
                ["Heart Rate",    f"{intervals.get('heart_rate_bpm', 0):.1f} bpm"],
                ["Mean RR",       f"{intervals.get('mean_rr_ms', 0):.1f} ms"],
                ["QRS Duration",  f"{intervals.get('qrs_duration_ms', 0):.1f} ms"],
                ["PR Interval",   f"{intervals.get('pr_interval_ms', 0):.1f} ms"],
                ["QT Interval",   f"{intervals.get('qt_interval_ms', 0):.1f} ms"],
            ]
            int_table = Table(int_data, colWidths=[4.5*cm, 10*cm])
            int_table.setStyle(TableStyle([
                ("FONTSIZE",    (0, 0), (-1, -1), 10),
                ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1),
                 [colors.HexColor("#F0FDF4"), colors.white]),
                ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#BBF7D0")),
                ("TOPPADDING",  (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
            ]))
            story.append(int_table)
            story.append(Spacer(1, 0.3*cm))

        # --- Recommendations ---
        story.append(Paragraph("Clinical Decision Support", section_style))
        for i, note in enumerate(recs):
            if "DISCLAIMER" in note or "⚠️" in note:
                continue
            story.append(Paragraph(f"• {note}", body_style))
        story.append(Spacer(1, 0.3*cm))

        # --- Disclaimer ---
        story.append(HRFlowable(width="100%", thickness=0.5,
                                color=colors.HexColor("#FCA5A5")))
        story.append(Spacer(1, 0.15*cm))
        story.append(Paragraph(DISCLAIMER, warn_style))

        doc.build(story)
        return buffer.getvalue()

    except ImportError:
        # Fallback: plain text report as bytes if reportlab is missing
        lines = [
            f"SMART ECG DIAGNOSTIC REPORT",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"Patient ID: {patient_id}",
            f"Record: {record_name}",
            "",
            f"Prediction: {prediction_result.get('dominant_name', 'N/A')}",
            f"Confidence: {avg_conf:.2f}%",
            f"Risk Level: {risk_level}",
            "",
            DISCLAIMER,
        ]
        return "\n".join(lines).encode("utf-8")


# =============================================================================
# ESP32 / AD8232 STREAM SIMULATOR
# =============================================================================

def simulate_esp32_ecg_stream(noise_level: float = 0.03):
    """
    Generator that yields synthetic ECG voltage values simulating
    real-time data from an AD8232 sensor over ESP32 UART.

    Parameters
    ----------
    noise_level : float — Gaussian noise std-dev added to the signal.

    Yields
    ------
    float voltage value per call to next().
    """
    t = 0.0
    while True:
        # Simulate P-QRS-T complex using overlapping sinusoids
        sample = (
            np.sin(t) +
            0.5  * np.sin(2.5 * t) +
            0.15 * np.sin(5.0 * t) +
            np.random.normal(0, noise_level)
        )
        yield float(sample)
        t += 0.15


# =============================================================================
# MIT-BIH RECORD DOWNLOADER
# =============================================================================

def download_mit_bih_records(
    records:    list = MIT_BIH_RECORDS,
    target_dir: str  = DATASET_DIR,
) -> list:
    """
    Ensures the local dataset directory exists and attempts to download
    missing MIT-BIH records via wfdb. Falls back gracefully if offline.

    Returns the (possibly filtered) list of available record names.
    """
    os.makedirs(target_dir, exist_ok=True)
    available = []
    try:
        import wfdb
        for rec in records:
            dat_path = os.path.join(target_dir, f"{rec}.dat")
            if not os.path.exists(dat_path):
                try:
                    wfdb.dl_database("mitdb", target_dir, records=[rec])
                except Exception:
                    pass   # offline — skip quietly
            if os.path.exists(os.path.join(target_dir, f"{rec}.dat")):
                available.append(rec)
    except Exception:
        # wfdb not installed or no internet — return whatever exists
        available = [
            r for r in records
            if os.path.exists(os.path.join(target_dir, f"{r}.dat"))
        ] or records
    return available or records


# =============================================================================
# SESSION STATE MANAGER (Streamlit helpers)
# =============================================================================

def init_session_state(defaults: dict):
    """
    Initialises Streamlit session_state keys from a defaults dict.
    Only sets keys that are not already present.

    Usage
    -----
    init_session_state({"theme": "dark", "patient_id": "DEMO"})
    """
    import streamlit as st
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# =============================================================================
# ASCII ARCHITECTURE DIAGRAM
# =============================================================================

def get_architecture_ascii() -> str:
    """Returns a text-art system architecture diagram."""
    return """
╔══════════════════════════════════════════════════════════════════════════╗
║              SMART ECG — SYSTEM ARCHITECTURE (v2.0)                    ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  ┌─────────────────────────────────────────────────────────────┐         ║
║  │                DATA ACQUISITION LAYER                       │         ║
║  │  • MIT-BIH Database (.dat/.hea/.atr)  via WFDB             │         ║
║  │  • Custom CSV / TXT File Upload                             │         ║
║  │  • ESP32 + AD8232 Real-Time Serial Stream                   │         ║
║  └──────────────────────────┬──────────────────────────────────┘         ║
║                             │                                            ║
║                             ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────┐         ║
║  │           PREPROCESSING ENGINE  (preprocessing.py)          │         ║
║  │  • Bandpass Butterworth Filter  (0.5 – 45 Hz)               │         ║
║  │  • Dual Median Baseline Wander Removal                      │         ║
║  │  • Z-Score Normalization                                    │         ║
║  │  • Pan-Tompkins R-Peak Detection                            │         ║
║  └──────────────────────────┬──────────────────────────────────┘         ║
║                             │                                            ║
║                             ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────┐         ║
║  │         FEATURE EXTRACTION  (feature_extraction.py)          │         ║
║  │  • 180-Sample Heartbeat Window Segmentation                 │         ║
║  │  • 10 Time-Domain Statistical Features (RF input)           │         ║
║  │  • RR / PR / QT / QRS Interval Metrics                      │         ║
║  └──────────────────────────┬──────────────────────────────────┘         ║
║                             │                                            ║
║                             ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────┐         ║
║  │              AI INFERENCE ENGINE  (predict.py)               │         ║
║  │  • Model 1: Random Forest (150 trees, balanced weights)     │         ║
║  │  • Model 2: 1D-CNN  (Conv×3 → Dense → Softmax 5-class)     │         ║
║  │  • AAMI Class Output: N / S / V / F / Q                     │         ║
║  │  • Risk Score (0–100) + Clinical Recommendations            │         ║
║  └──────────────────────────┬──────────────────────────────────┘         ║
║                             │                                            ║
║              ┌──────────────┴─────────────┐                              ║
║              ▼                            ▼                              ║
║  ┌───────────────────┐       ┌─────────────────────────┐                 ║
║  │  SQLite Database  │       │  Streamlit Web Dashboard │                 ║
║  │  (database.py)    │       │  (app.py)                │                 ║
║  │  • Predictions    │       │  • 8 Interactive Pages   │                 ║
║  │  • Reports        │       │  • Plotly Charts         │                 ║
║  │  • Patients       │       │  • PDF Report Download   │                 ║
║  └───────────────────┘       └─────────────────────────┘                 ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝
"""
