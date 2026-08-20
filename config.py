"""
config.py — Centralized Configuration for Smart ECG Analysis Platform
=======================================================================
All project-wide constants, paths, model hyperparameters, UI theme tokens,
and AAMI class definitions live here. Import from this module everywhere else.

Author  : Smart ECG Engineering Team
License : MIT (Educational Use)
"""

import os

# =============================================================================
# BASE PATHS
# =============================================================================
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
ASSETS_DIR  = os.path.join(BASE_DIR, "assets")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
HISTORY_DIR = os.path.join(BASE_DIR, "history")
DB_PATH     = os.path.join(BASE_DIR, "ecg_data.db")
MODEL_PATH  = os.path.join(MODEL_DIR, "ecg_model.pkl")

# Ensure runtime directories exist
for _dir in [DATASET_DIR, MODEL_DIR, REPORTS_DIR, HISTORY_DIR]:
    os.makedirs(_dir, exist_ok=True)

# =============================================================================
# SIGNAL PROCESSING PARAMETERS
# =============================================================================
SAMPLING_RATE     = 360          # MIT-BIH default: 360 Hz
WINDOW_SIZE       = 180          # Heartbeat window: 90 pre + 90 post R-peak (samples)
BANDPASS_LOW      = 0.5          # Hz — lower cutoff (removes baseline wander)
BANDPASS_HIGH     = 45.0         # Hz — upper cutoff (removes EMG / high-freq noise)
BANDPASS_ORDER    = 3            # Butterworth filter order
MEDIAN_WINDOW_1   = 0.2          # seconds — 1st median filter for baseline removal
MEDIAN_WINDOW_2   = 0.6          # seconds — 2nd median filter for baseline removal
MIN_PEAK_DISTANCE = 0.4          # seconds — minimum time between two R-peaks (max 150 bpm)
PEAK_HEIGHT_FRAC  = 0.5          # fraction of max amplitude used as R-peak height threshold

# =============================================================================
# AAMI HEARTBEAT CLASSIFICATION STANDARD
# =============================================================================
# Maps raw MIT-BIH annotation symbols → AAMI 5-class standard
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # Normal
    "A": "S", "a": "S", "J": "S", "S": "S",               # Supraventricular
    "V": "V", "E": "V",                                     # Ventricular / PVC
    "F": "F",                                               # Fusion
    "/": "Q", "f": "Q", "Q": "Q",                          # Unknown / Paced
}

CLASS_LABELS = ["N", "S", "V", "F", "Q"]

CLASS_NAMES = {
    "N": "Normal Sinus Rhythm",
    "S": "Supraventricular Ectopic Beat",
    "V": "Ventricular Ectopic Beat (PVC)",
    "F": "Fusion Beat",
    "Q": "Unknown / Paced Beat",
}

CLASS_COLORS = {
    "N": "#00FF9D",   # green
    "S": "#FFAA00",   # amber
    "V": "#FF4560",   # red
    "F": "#775DD0",   # purple
    "Q": "#00B4D8",   # cyan
}

RISK_LEVELS = {
    "N": ("Low",      10, "#00FF9D"),
    "S": ("Moderate", 55, "#FFAA00"),
    "V": ("High",     85, "#FF4560"),
    "F": ("Moderate", 70, "#FFAA00"),
    "Q": ("Low",      40, "#00B4D8"),
}

# =============================================================================
# MIT-BIH SAMPLE RECORDS
# =============================================================================
MIT_BIH_RECORDS = ["100", "101", "103", "105", "106", "118", "119",
                    "200", "201", "203", "208", "212", "213"]

# =============================================================================
# RANDOM FOREST HYPERPARAMETERS
# =============================================================================
RF_N_ESTIMATORS  = 150
RF_MAX_DEPTH     = 12
RF_RANDOM_STATE  = 42
RF_CLASS_WEIGHT  = "balanced"

# =============================================================================
# 1D-CNN HYPERPARAMETERS
# =============================================================================
CNN_EPOCHS       = 20
CNN_BATCH_SIZE   = 32
CNN_VAL_SPLIT    = 0.15
CNN_INPUT_SHAPE  = (WINDOW_SIZE, 1)
CNN_NUM_CLASSES  = len(CLASS_LABELS)

# =============================================================================
# UI THEME TOKENS (used by app.py)
# =============================================================================
DARK_BG          = "#070A13"
DARK_SURFACE     = "#0F172A"
DARK_CARD        = "#1E293B"
DARK_BORDER      = "rgba(0, 240, 255, 0.18)"
DARK_TEXT        = "#F1F5F9"
DARK_MUTED       = "#94A3B8"
ACCENT_CYAN      = "#00F0FF"
ACCENT_GREEN     = "#00FF9D"
ACCENT_RED       = "#FF4560"
ACCENT_AMBER     = "#FFAA00"
ACCENT_PURPLE    = "#775DD0"

LIGHT_BG         = "#F8FAFC"
LIGHT_SURFACE    = "#FFFFFF"
LIGHT_CARD       = "#F1F5F9"
LIGHT_BORDER     = "#CBD5E1"
LIGHT_TEXT       = "#0F172A"
LIGHT_MUTED      = "#64748B"

# =============================================================================
# PROJECT METADATA
# =============================================================================
PROJECT_TITLE    = "AI-Enabled Smart ECG Analysis"
PROJECT_SUBTITLE = "Early Cardiac Disease Detection Platform"
PROJECT_VERSION  = "2.0.0"
PROJECT_COURSE   = "B.Tech Final Year Engineering Project"
PROJECT_DOMAIN   = "Healthcare AI & Biomedical Signal Processing"
DISCLAIMER       = (
    "⚠️ DISCLAIMER: This software is a clinical decision-support tool "
    "developed for educational and academic research purposes ONLY. "
    "It is NOT a replacement for professional diagnosis by a certified cardiologist."
)
