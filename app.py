"""
app.py — Smart ECG Analysis Platform — Streamlit Dashboard (v2.0)
==================================================================
8-page production-quality medical dashboard:

  🏠  Home                 — hero, objectives, architecture, live stats
  📈  ECG Analysis         — interactive Plotly waveform, preprocessing steps
  🤖  AI Prediction        — upload → predict → confidence gauge, risk meter
  📊  Statistics           — model metrics, confusion matrix, ROC, distribution
  📂  History              — SQLite-backed prediction log with search/filter
  📄  Reports              — PDF report generation & download
  ⚙   Settings             — theme, model info, DB reset
  ℹ   About                — project details, tech stack, team

Author  : Smart ECG Engineering Team
Version : 2.0.0
License : MIT (Educational Use)
"""

import os
import time
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be FIRST Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart ECG — AI Cardiac Analysis",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Smart ECG v2.0 — Educational AI platform.",
    },
)

# ─────────────────────────────────────────────────────────────
# GLOBAL CSS INJECTION
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ───────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.main, .stApp {
    background: linear-gradient(135deg, #070A13 0%, #0D1117 50%, #070A13 100%);
    color: #F1F5F9;
}

/* ── Sidebar ─────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0F1E 0%, #111827 100%);
    border-right: 1px solid rgba(0,240,255,0.12);
}
[data-testid="stSidebar"] * { color: #CBD5E1 !important; }

/* ── Headings ────────────────────────────────────────── */
h1 { color: #FFFFFF !important; font-weight: 800; letter-spacing: -0.5px; }
h2 { color: #F1F5F9 !important; font-weight: 700; }
h3 { color: #E2E8F0 !important; font-weight: 600; }

/* ── Metric cards ────────────────────────────────────── */
[data-testid="metric-container"] {
    background: rgba(15,23,42,0.8) !important;
    border: 1px solid rgba(0,240,255,0.15) !important;
    border-radius: 12px !important;
    padding: 16px !important;
}
[data-testid="metric-container"] label { color: #94A3B8 !important; font-size: 0.75rem !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #00F0FF !important; font-weight: 700 !important;
}

/* ── Buttons ─────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #00F0FF, #0088FF) !important;
    color: #000 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #00FF9D, #00F0FF) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 20px rgba(0,240,255,0.35) !important;
}

/* ── Tabs ─────────────────────────────────────────────── */
[data-testid="stTabs"] > div > div > div > button {
    color: #94A3B8 !important;
    font-weight: 600 !important;
}
[data-testid="stTabs"] > div > div > div > button[aria-selected="true"] {
    color: #00F0FF !important;
    border-bottom-color: #00F0FF !important;
}

/* ── Alerts / Banners ────────────────────────────────── */
.stAlert { border-radius: 10px !important; }
div[data-baseweb="notification"] { border-radius: 10px !important; }

/* ── Spinner ─────────────────────────────────────────── */
.stSpinner > div { border-top-color: #00F0FF !important; }

/* ── File uploader ───────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(0,240,255,0.3) !important;
    border-radius: 12px !important;
    background: rgba(15,23,42,0.5) !important;
}

/* ── Scrollbars ──────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0A0F1E; }
::-webkit-scrollbar-thumb { background: rgba(0,240,255,0.3); border-radius: 3px; }

/* ── Custom card ─────────────────────────────────────── */
.ecg-card {
    background: rgba(15,23,42,0.8);
    border: 1px solid rgba(0,240,255,0.15);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 16px;
    transition: border-color 0.3s;
}
.ecg-card:hover { border-color: rgba(0,240,255,0.4); }

.stat-pill {
    display: inline-block;
    background: rgba(0,240,255,0.08);
    border: 1px solid rgba(0,240,255,0.2);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.82rem;
    color: #00F0FF;
    margin: 3px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# IMPORTS  (after page config)
# ─────────────────────────────────────────────────────────────
from config import (
    PROJECT_TITLE, PROJECT_VERSION, DISCLAIMER,
    CLASS_LABELS, CLASS_NAMES, CLASS_COLORS,
    MIT_BIH_RECORDS, DATASET_DIR, MODEL_PATH,
    ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, ACCENT_AMBER,
    SAMPLING_RATE,
)
from preprocessing  import ECGPreprocessor
from predict        import ECGPredictor
from visualization  import (
    plot_ecg_waveform, plot_heartbeat_window, plot_preprocessing_steps,
    plot_class_distribution, plot_confusion_matrix, plot_roc_curves,
    plot_training_history, plot_confidence_gauge, plot_risk_gauge,
    plot_prediction_timeline,
)
from utils import (
    validate_upload, load_ecg_from_upload, generate_pdf_report,
    simulate_esp32_ecg_stream, init_session_state, get_architecture_ascii,
    download_mit_bih_records,
)
from database import db
import train_model as _trainer
from hardware_interface import (
    SerialECGReader, WebSocketECGReader, SimulatedECGReader,
    get_available_ports, check_dependencies,
)


# ─────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────
init_session_state({
    "theme":          "dark",
    "patient_id":     "DEMO",
    "last_analysis":  None,
    "last_pred":      None,
    "selected_model": "Auto (Best)",
    "hw_reader":      None,
    "hw_buffer":      [],
    "hw_connected":   False,
    "hw_mode":        "Simulated",
    "hw_port":        "",
    "hw_host":        "192.168.4.1",
})


# ─────────────────────────────────────────────────────────────
# CACHED RESOURCES
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_predictor() -> ECGPredictor | None:
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        return ECGPredictor(auto_save=True)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_preprocessor() -> ECGPreprocessor:
    return ECGPreprocessor()


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:16px 0 8px;">
        <div style="font-size:2.2rem; line-height:1;">🫀</div>
        <div style="font-size:1.3rem; font-weight:800; color:#00F0FF; margin-top:6px;">
            SMART ECG
        </div>
        <div style="font-size:0.75rem; color:#64748B; margin-top:2px;">
            AI Cardiac Analysis Platform
        </div>
        <div style="font-size:0.7rem; color:#334155; margin-top:4px;">v2.0.0</div>
    </div>
    <hr style="border-color:rgba(0,240,255,0.1); margin:8px 0 16px;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "🏠  Home",
            "📈  ECG Analysis",
            "🤖  AI Prediction",
            "📊  Statistics",
            "📂  History",
            "📄  Reports",
            "⚡  LIVE ECG MONITORING",
            "⚙   Settings",
            "ℹ   About",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    stats = db.get_prediction_stats()
    st.markdown(f"""
    <div style="font-size:0.75rem; color:#475569; padding:0 4px;">
        <b style="color:#64748B;">Session Stats</b><br>
        Total Predictions: <span style="color:#00F0FF;">{stats['total']}</span><br>
        Avg Confidence: <span style="color:#00FF9D;">{stats['avg_confidence']:.1f}%</span><br>
        Avg Risk Score: <span style="color:#FFAA00;">{stats['avg_risk_score']:.0f}/100</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem; color:#334155; padding:0 4px;">
        <b>Course:</b> B.Tech Final Year<br>
        <b>Domain:</b> Healthcare AI<br>
        <b>Dataset:</b> MIT-BIH Arrhythmia DB
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# HELPER: styled card
# ─────────────────────────────────────────────────────────────
def card(title: str, body: str, border_color: str = "#00F0FF"):
    st.markdown(f"""
    <div class="ecg-card" style="border-color:{border_color}22;">
        <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;
                    letter-spacing:1px;margin-bottom:4px;">{title}</div>
        <div style="font-size:1.05rem;color:#F1F5F9;">{body}</div>
    </div>
    """, unsafe_allow_html=True)


def badge(text: str, color: str = "#00F0FF"):
    return f'<span style="background:{color}22;border:1px solid {color}44;' \
           f'border-radius:6px;padding:3px 10px;font-size:0.8rem;' \
           f'color:{color};font-weight:600;">{text}</span>'


def disclaimer_box():
    st.markdown(f"""
    <div style="background:rgba(234,179,8,0.08);border:1px solid rgba(234,179,8,0.3);
                border-radius:10px;padding:12px 16px;margin-top:12px;">
        <span style="font-size:0.82rem;color:#CA8A04;">{DISCLAIMER}</span>
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ═════════════════════════════════════════════════════════════
if page == "🏠  Home":
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0F172A,#1E293B);
                border:1px solid rgba(0,240,255,0.18);border-radius:20px;
                padding:36px 40px;margin-bottom:28px;
                box-shadow:0 20px 60px rgba(0,0,0,0.5);">
        <div style="font-size:0.85rem;color:#00F0FF;text-transform:uppercase;
                    letter-spacing:3px;margin-bottom:8px;">B.Tech Final Year Engineering Project</div>
        <h1 style="color:#FFFFFF;font-size:2.4rem;font-weight:800;margin:0 0 10px;">
            🫀 AI-Enabled Smart ECG Analysis
        </h1>
        <p style="color:#94A3B8;font-size:1.1rem;margin:0 0 20px;">
            Early Cardiac Disease Detection using Machine Learning & Deep Learning
        </p>
        <div>
            <span class="stat-pill">MIT-BIH Arrhythmia Database</span>
            <span class="stat-pill">Random Forest + 1D-CNN</span>
            <span class="stat-pill">AAMI 5-Class</span>
            <span class="stat-pill">Streamlit Dashboard</span>
            <span class="stat-pill">PDF Reports</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Live statistics row
    stats = db.get_prediction_stats()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📊 Total Analyses",  stats["total"])
    c2.metric("🎯 Avg Confidence",  f"{stats['avg_confidence']:.1f}%")
    c3.metric("💓 ECG Classes",     "5 (AAMI)")
    c4.metric("🌡️ Avg Risk Score",  f"{stats['avg_risk_score']:.0f}/100")
    c5.metric("📁 Records Loaded",  str(len(MIT_BIH_RECORDS)))

    st.markdown("---")

    # Objectives + Architecture
    col_l, col_r = st.columns([1, 1], gap="large")

    with col_l:
        st.markdown("### 🎯 Project Objectives")
        objectives = [
            ("Load & Parse", "MIT-BIH Arrhythmia Database (.dat/.hea/.atr) via WFDB"),
            ("Preprocess", "Bandpass filter, baseline removal, Z-score normalization"),
            ("Detect R-Peaks", "Pan-Tompkins algorithm → 180-sample beat segmentation"),
            ("Extract Features", "10 time-domain stats + RR/PR/QT/QRS interval metrics"),
            ("Train AI Models", "Random Forest classifier + 1D Convolutional Neural Network"),
            ("Classify Beats", "AAMI 5-class: N / S / V / F / Q with confidence scores"),
            ("Risk Assessment", "0–100 cardiac risk score + clinical recommendations"),
            ("Dashboard", "Interactive Streamlit with Plotly charts + PDF reports"),
        ]
        for i, (title, desc) in enumerate(objectives):
            st.markdown(f"""
            <div style="display:flex;align-items:flex-start;margin-bottom:10px;">
                <div style="width:26px;height:26px;background:rgba(0,240,255,0.1);
                            border:1px solid rgba(0,240,255,0.3);border-radius:50%;
                            display:flex;align-items:center;justify-content:center;
                            font-size:0.7rem;color:#00F0FF;font-weight:700;
                            flex-shrink:0;margin-top:1px;">{i+1}</div>
                <div style="margin-left:10px;">
                    <span style="font-weight:600;color:#F1F5F9;">{title}</span>
                    <span style="color:#64748B;font-size:0.9rem;"> — {desc}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_r:
        st.markdown("### 🔄 System Workflow")
        workflow_steps = [
            ("📡", "Data Input",        "#00F0FF", "MIT-BIH / Upload / ESP32"),
            ("🔧", "Preprocessing",     "#775DD0", "Filter → Baseline → Normalise"),
            ("🔍", "Feature Extraction","#FFAA00", "R-peaks → 180-sample windows"),
            ("🤖", "AI Inference",      "#FF4560", "RF / 1D-CNN → AAMI class"),
            ("📋", "Output",            "#00FF9D", "Prediction + Risk + PDF Report"),
        ]
        for icon, step, color, desc in workflow_steps:
            st.markdown(f"""
            <div style="display:flex;align-items:center;margin-bottom:14px;">
                <div style="width:40px;height:40px;background:{color}15;border:1px solid {color}40;
                            border-radius:10px;display:flex;align-items:center;justify-content:center;
                            font-size:1.2rem;flex-shrink:0;">{icon}</div>
                <div style="margin-left:12px;">
                    <div style="font-weight:600;color:{color};font-size:0.9rem;">{step}</div>
                    <div style="color:#64748B;font-size:0.82rem;">{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # AAMI Class reference table
    st.markdown("### 📋 AAMI Heartbeat Classification Standard")
    aami_df = pd.DataFrame([
        {"Symbol": "N", "Class": "Normal Beat",
         "MIT-BIH Types": "N, L, R, e, j", "Risk": "Low", "Clinical Significance": "Normal cardiac conduction"},
        {"Symbol": "S", "Class": "Supraventricular Ectopic",
         "MIT-BIH Types": "A, a, J, S", "Risk": "Moderate", "Clinical Significance": "Atrial arrhythmia indicator"},
        {"Symbol": "V", "Class": "Ventricular Ectopic (PVC)",
         "MIT-BIH Types": "V, E", "Risk": "High", "Clinical Significance": "Risk for ventricular tachycardia"},
        {"Symbol": "F", "Class": "Fusion Beat",
         "MIT-BIH Types": "F", "Risk": "Moderate", "Clinical Significance": "Mixed pacemaker/ectopic conduction"},
        {"Symbol": "Q", "Class": "Unknown / Paced",
         "MIT-BIH Types": "/, f, Q", "Risk": "Low", "Clinical Significance": "Artificial pacemaker stimulus"},
    ])
    st.dataframe(
        aami_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Symbol":   st.column_config.TextColumn("Symbol", width="small"),
            "Risk":     st.column_config.TextColumn("Risk"),
        },
    )

    disclaimer_box()


# ═════════════════════════════════════════════════════════════
# PAGE 2 — ECG ANALYSIS
# ═════════════════════════════════════════════════════════════
elif page == "📈  ECG Analysis":
    st.title("📈 ECG Signal Analysis")
    st.caption("Interactive waveform analysis with preprocessing steps and R-peak detection.")

    preprocessor = _load_preprocessor()

    tab1, tab2, tab3 = st.tabs(["📂 MIT-BIH Records", "📁 Upload File", "🔧 Preprocessing Steps"])

    # ── Tab 1: MIT-BIH ──
    with tab1:
        col_ctrl, col_chart = st.columns([1, 3], gap="large")
        with col_ctrl:
            rec  = st.selectbox("Select Record:", MIT_BIH_RECORDS, index=0, key="ana_rec")
            secs = st.slider("Duration (s):", 2, 15, 5, key="ana_secs")
            btn  = st.button("▶ ANALYSE RECORD", use_container_width=True)

        raw_sig, ann = preprocessor.load_record(rec, dataset_dir=DATASET_DIR)
        clip         = raw_sig[: secs * preprocessor.fs]
        clean        = preprocessor.preprocess_raw_signal(clip)
        r_peaks      = preprocessor.detect_r_peaks(clean)
        beats, vp    = preprocessor.segment_heartbeats(clean, r_peaks)

        with col_chart:
            st.plotly_chart(
                plot_ecg_waveform(clean, r_peaks=vp,
                                  title=f"MIT-BIH Record {rec} — Preprocessed ECG"),
                use_container_width=True,
            )

        if len(beats) > 0:
            col_a, col_b = st.columns(2, gap="medium")
            with col_a:
                st.markdown("#### Segmented Beat Inspector")
                idx = st.slider("Beat index:", 0, len(beats)-1, 0, key="beat_idx")
                color = CLASS_COLORS.get(
                    CLASS_LABELS[idx % len(CLASS_LABELS)], "#00F0FF"
                )
                st.plotly_chart(
                    plot_heartbeat_window(beats[idx],
                                         label=f"Beat #{idx+1} — 180-sample window",
                                         color=color),
                    use_container_width=True,
                )

            with col_b:
                st.markdown("#### Signal Statistics")
                st.metric("R-Peaks Detected", len(r_peaks))
                st.metric("Valid Beats",       len(beats))
                from feature_extraction import ECGFeatureExtractor
                fe      = ECGFeatureExtractor()
                metrics = fe.compute_interval_metrics(vp)
                st.metric("Heart Rate",    f"{metrics['heart_rate_bpm']:.1f} bpm")
                st.metric("Mean RR",       f"{metrics['mean_rr_ms']:.0f} ms")
                st.metric("QRS Duration",  f"{metrics['qrs_duration_ms']:.0f} ms")
                st.metric("Est. PR Int.",  f"{metrics['pr_interval_ms']:.0f} ms")
                st.metric("Est. QT Int.",  f"{metrics['qt_interval_ms']:.0f} ms")

    # ── Tab 2: Upload ──
    with tab2:
        upf = st.file_uploader("Upload ECG file (.csv or .txt):",
                               type=["csv", "txt"], key="ana_upload")
        if upf:
            ok, msg = validate_upload(upf)
            if not ok:
                st.error(msg)
            else:
                sig = load_ecg_from_upload(upf)
                if sig is None:
                    st.error("Could not parse the uploaded file. Ensure numeric data.")
                else:
                    clean   = preprocessor.preprocess_raw_signal(sig)
                    r_peaks = preprocessor.detect_r_peaks(clean)
                    beats, vp = preprocessor.segment_heartbeats(clean, r_peaks)
                    st.success(f"Loaded {len(sig)} samples from '{upf.name}'.")
                    st.plotly_chart(
                        plot_ecg_waveform(clean, r_peaks=vp,
                                          title=f"ECG: {upf.name}"),
                        use_container_width=True,
                    )
                    cola, colb, colc = st.columns(3)
                    cola.metric("Samples", len(sig))
                    colb.metric("R-Peaks", len(r_peaks))
                    colc.metric("Beats",   len(beats))
        else:
            st.info("📁 Upload a .csv or .txt file containing ECG signal values.")

    # ── Tab 3: Preprocessing ──
    with tab3:
        st.markdown("#### Signal Preprocessing Pipeline Visualisation")
        rec_pp = st.selectbox("Record for demonstration:", MIT_BIH_RECORDS, key="pp_rec")
        raw_pp, _ = preprocessor.load_record(rec_pp, dataset_dir=DATASET_DIR)
        clip_pp   = raw_pp[:5 * preprocessor.fs]
        steps     = preprocessor.get_preprocessing_steps(clip_pp)
        st.plotly_chart(
            plot_preprocessing_steps(steps),
            use_container_width=True,
        )


# ═════════════════════════════════════════════════════════════
# PAGE 3 — AI PREDICTION
# ═════════════════════════════════════════════════════════════
elif page == "🤖  AI Prediction":
    st.title("🤖 AI-Powered ECG Prediction")
    st.caption("Upload an ECG file or select a MIT-BIH record for automated cardiac classification.")

    predictor = _load_predictor()

    # ── Model not trained banner ──
    if predictor is None:
        st.warning("⚠️ No trained model found. Please train the model first.")
        if st.button("🚀 Train Model Now"):
            with st.spinner("Training AI models on MIT-BIH dataset (this may take a few minutes)..."):
                try:
                    _trainer.train_and_evaluate()
                    st.cache_resource.clear()
                    st.success("✅ Training complete! Reloading predictor...")
                    st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {e}")
        st.stop()

    # ── Input selection ──
    src = st.radio("Input Source:", ["MIT-BIH Record", "Upload ECG File"],
                   horizontal=True, key="pred_src")

    preprocessor = _load_preprocessor()
    raw_sig      = None
    source_name  = ""

    if src == "MIT-BIH Record":
        col_s, _ = st.columns([1, 2])
        with col_s:
            rec_pred = st.selectbox("Record:", MIT_BIH_RECORDS, key="pred_rec")
            secs_p   = st.slider("Analyse first N seconds:", 5, 30, 10, key="pred_secs")
        raw_full, _ = preprocessor.load_record(rec_pred, dataset_dir=DATASET_DIR)
        raw_sig     = raw_full[: secs_p * preprocessor.fs]
        source_name = f"MIT-BIH {rec_pred}"
    else:
        upf2 = st.file_uploader("Upload ECG (.csv / .txt):", type=["csv","txt"], key="pred_up")
        if upf2:
            ok, msg = validate_upload(upf2)
            if not ok:
                st.error(msg)
            else:
                raw_sig     = load_ecg_from_upload(upf2)
                source_name = upf2.name if raw_sig is not None else ""
                if raw_sig is None:
                    st.error("Could not parse file.")

    pid = st.text_input("Patient ID (optional):", value=st.session_state.patient_id,
                        key="pred_pid")
    st.session_state.patient_id = pid

    run_pred = st.button("⚡ RUN AI PREDICTION", use_container_width=False)

    if run_pred and raw_sig is not None:
        with st.spinner("Running AI inference..."):
            result = predictor.predict_full_signal(
                raw_sig,
                source_file=source_name,
                patient_id=pid,
                save_to_db=True,
            )
        st.session_state.last_pred = result
        st.session_state.last_analysis = result

    result = st.session_state.get("last_pred")

    if result:
        st.markdown("---")

        # Waveform
        st.plotly_chart(
            plot_ecg_waveform(
                result["clean_signal"],
                r_peaks=result["r_peaks"],
                title=f"Analysed ECG — {source_name or 'Input Signal'}",
            ),
            use_container_width=True,
        )

        st.markdown("---")
        st.markdown("### 🔬 AI Classification Results")

        dom_class  = result["dominant_class"]
        dom_name   = result["dominant_name"]
        beats      = result["beat_results"]
        avg_conf   = np.mean([b["confidence"] for b in beats]) if beats else 0
        dom_result = beats[0] if beats else {}
        risk_level = dom_result.get("risk_level", "Low")
        risk_score = dom_result.get("risk_score", 0)
        risk_color = dom_result.get("risk_color", "#00FF9D")
        probs      = dom_result.get("probabilities", {})
        recs       = dom_result.get("recommendation", [])
        intervals  = result.get("interval_metrics", {})

        # Result cards row
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Total Beats",  result["total_beats"])
        rc2.metric("Dominant Class", dom_class)
        rc3.metric("Avg Confidence", f"{avg_conf:.1f}%")
        rc4.metric("Signal Duration", f"{result['signal_duration_s']:.1f}s")

        # Gauges + Distribution
        col_g1, col_g2, col_g3 = st.columns(3)
        with col_g1:
            st.plotly_chart(
                plot_confidence_gauge(avg_conf, dom_class),
                use_container_width=True,
            )
        with col_g2:
            st.plotly_chart(
                plot_risk_gauge(risk_score, risk_level),
                use_container_width=True,
            )
        with col_g3:
            st.plotly_chart(
                plot_class_distribution(result["class_distribution"], "donut"),
                use_container_width=True,
            )

        # Prediction summary card
        st.markdown(f"""
        <div class="ecg-card" style="border-color:{risk_color}33;">
            <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;">
                <div style="font-size:2.5rem;font-weight:800;color:{risk_color};">{dom_class}</div>
                <div>
                    <div style="font-size:1.2rem;font-weight:700;color:#F1F5F9;">{dom_name}</div>
                    <div style="margin-top:6px;">
                        {badge(f"Risk: {risk_level}", risk_color)}
                        {badge(f"Score: {risk_score}/100", risk_color)}
                        {badge(f"Confidence: {avg_conf:.1f}%", "#00F0FF")}
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Probability breakdown
        if probs:
            st.markdown("#### Class Probability Breakdown")
            for cls, prob in sorted(probs.items(), key=lambda x: -x[1]):
                color_bar = CLASS_COLORS.get(cls, "#64748B")
                st.markdown(f"""
                <div style="margin-bottom:8px;">
                    <div style="display:flex;justify-content:space-between;
                                margin-bottom:3px;font-size:0.88rem;">
                        <span style="color:#CBD5E1;font-weight:500;">
                            {cls} — {CLASS_NAMES.get(cls, cls)}
                        </span>
                        <span style="color:{color_bar};font-weight:700;">{prob:.2f}%</span>
                    </div>
                    <div style="height:8px;background:#1E293B;border-radius:4px;overflow:hidden;">
                        <div style="width:{min(prob,100):.1f}%;height:100%;
                                    background:{color_bar};border-radius:4px;
                                    transition:width 0.6s ease;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ECG Interval metrics
        if intervals:
            st.markdown("---")
            st.markdown("#### 📏 ECG Interval Metrics")
            im1, im2, im3, im4, im5 = st.columns(5)
            im1.metric("Heart Rate",    f"{intervals.get('heart_rate_bpm',0):.1f} bpm")
            im2.metric("Mean RR",       f"{intervals.get('mean_rr_ms',0):.0f} ms")
            im3.metric("QRS Duration",  f"{intervals.get('qrs_duration_ms',0):.0f} ms")
            im4.metric("PR Interval",   f"{intervals.get('pr_interval_ms',0):.0f} ms")
            im5.metric("QT Interval",   f"{intervals.get('qt_interval_ms',0):.0f} ms")

        # Clinical recommendations
        st.markdown("---")
        st.markdown("#### 💊 Clinical Decision Support")
        for note in recs:
            if "DISCLAIMER" in note:
                continue
            if "URGENT" in note or "⚠️" in note:
                st.warning(f"• {note}")
            else:
                st.info(f"• {note}")

        disclaimer_box()
    elif run_pred:
        st.error("Please select or upload a valid ECG signal first.")


# ═════════════════════════════════════════════════════════════
# PAGE 4 — STATISTICS
# ═════════════════════════════════════════════════════════════
elif page == "📊  Statistics":
    st.title("📊 Model Performance & Statistics")
    st.caption("Accuracy metrics, confusion matrix, ROC curves, and dataset statistics.")

    predictor = _load_predictor()

    if predictor is None:
        st.warning("No trained model found. Train the model first on the AI Prediction page.")
        st.stop()

    metrics = predictor.payload.get("metrics", {})
    stats   = db.get_prediction_stats()

    # Top-level metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("RF Accuracy",  f"{metrics.get('rf_accuracy', 0)*100:.2f}%")
    cnn_acc = metrics.get("cnn_accuracy")
    col2.metric("CNN Accuracy", f"{cnn_acc*100:.2f}%" if cnn_acc else "N/A (Optional)")
    col3.metric("RF F1-Score",  f"{metrics.get('rf_f1', 0):.4f}")
    col4.metric("Best Model",   predictor.model_name.split("(")[0].strip())

    st.markdown("---")
    tab_cm, tab_roc, tab_hist, tab_ds = st.tabs(
        ["🔲 Confusion Matrix", "📈 ROC Curves",
         "📉 Training History", "📦 Dataset Stats"]
    )

    with tab_cm:
        cm = np.array(metrics.get("confusion_matrix", [[100,0,0,0,0]]*5))
        st.plotly_chart(
            plot_confusion_matrix(cm, CLASS_LABELS),
            use_container_width=True,
        )

    with tab_roc:
        roc_data = metrics.get("roc_data", {})
        if roc_data:
            st.plotly_chart(plot_roc_curves(roc_data), use_container_width=True)
        else:
            st.info("ROC data not available. Retrain the model to generate ROC curves.")

    with tab_hist:
        history = metrics.get("training_history", {})
        if history:
            st.plotly_chart(plot_training_history(history), use_container_width=True)
        else:
            st.info("Training history not stored in current model payload.")

    with tab_ds:
        st.markdown("#### Prediction History Statistics")
        if stats["total"] > 0:
            col_d1, col_d2 = st.columns(2)
            with col_d1:
                st.plotly_chart(
                    plot_class_distribution(stats["class_counts"], "bar"),
                    use_container_width=True,
                )
            with col_d2:
                risk_counts = stats.get("risk_distribution", {})
                if risk_counts:
                    st.plotly_chart(
                        plot_class_distribution(risk_counts, "donut"),
                        use_container_width=True,
                    )
        else:
            st.info("No prediction history yet. Run analyses first.")

        st.markdown("#### MIT-BIH Dataset Overview")
        dataset_df = pd.DataFrame([
            {"Record": r,
             "File Size": f"{os.path.getsize(os.path.join(DATASET_DIR, r+'.dat'))//1024} KB"
                          if os.path.exists(os.path.join(DATASET_DIR, r+'.dat')) else "Not downloaded",
             "Status": "✅ Available"
                        if os.path.exists(os.path.join(DATASET_DIR, r+'.dat')) else "⬇ Missing"}
            for r in MIT_BIH_RECORDS
        ])
        st.dataframe(dataset_df, use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════
# PAGE 5 — HISTORY
# ═════════════════════════════════════════════════════════════
elif page == "📂  History":
    st.title("📂 Prediction History")
    st.caption("All AI predictions stored in the local SQLite database.")

    col_s, col_r = st.columns([3, 1])
    with col_s:
        q = st.text_input("🔍 Search (patient ID, class, risk):", key="hist_q")
    with col_r:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh"):
            st.rerun()

    preds = db.search_predictions(q) if q else db.get_all_predictions()

    if not preds:
        st.info("No prediction records found. Run analyses on the AI Prediction page.")
    else:
        # Timeline chart
        st.plotly_chart(
            plot_prediction_timeline(preds),
            use_container_width=True,
        )

        # Table
        df_hist = pd.DataFrame([{
            "ID":         p["id"],
            "Timestamp":  p["timestamp"],
            "Patient ID": p["patient_id"],
            "Source":     p["source_file"] or "—",
            "Class":      p["predicted_class"],
            "Diagnosis":  p["predicted_name"],
            "Confidence": f"{p['confidence']:.1f}%",
            "Risk Level": p["risk_level"],
            "Risk Score": p["risk_score"],
            "Beats":      p["total_beats"],
        } for p in preds])

        st.dataframe(
            df_hist,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=100, format="%.1f%%"
                ),
                "Risk Score": st.column_config.ProgressColumn(
                    "Risk Score", min_value=0, max_value=100, format="%d"
                ),
            },
        )

        # CSV export
        csv = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download History CSV",
            data=csv,
            file_name="ecg_prediction_history.csv",
            mime="text/csv",
        )


# ═════════════════════════════════════════════════════════════
# PAGE 6 — REPORTS
# ═════════════════════════════════════════════════════════════
elif page == "📄  Reports":
    st.title("📄 Generate Diagnostic Report")
    st.caption("Generate and download a PDF clinical report for any ECG analysis.")

    predictor = _load_predictor()
    if predictor is None:
        st.warning("Train the model first.")
        st.stop()

    preprocessor = _load_preprocessor()

    st.markdown("#### Configure Report")
    col_r1, col_r2, col_r3 = st.columns(3)
    with col_r1:
        rep_rec = st.selectbox("MIT-BIH Record:", MIT_BIH_RECORDS, key="rep_rec")
    with col_r2:
        rep_pid = st.text_input("Patient ID:", value="DEMO", key="rep_pid")
    with col_r3:
        rep_secs = st.slider("Duration (s):", 5, 30, 10, key="rep_secs")

    gen_btn = st.button("📄 GENERATE PDF REPORT", use_container_width=False)

    if gen_btn:
        with st.spinner("Analysing ECG and generating PDF..."):
            raw_r, _ = preprocessor.load_record(rep_rec, DATASET_DIR)
            clip_r   = raw_r[: rep_secs * preprocessor.fs]
            result_r = predictor.predict_full_signal(
                clip_r, source_file=f"MIT-BIH {rep_rec}",
                patient_id=rep_pid, save_to_db=True,
            )
            pdf_bytes = generate_pdf_report(
                prediction_result=result_r,
                record_name=rep_rec,
                patient_id=rep_pid,
            )

        fname = f"SmartECG_Report_{rep_pid}_{rep_rec}.pdf"
        ext   = ".pdf" if pdf_bytes[:4] == b"%PDF" else ".txt"
        st.success(f"✅ Report generated successfully!")

        st.download_button(
            label="⬇️ Download Diagnostic Report",
            data=pdf_bytes,
            file_name=fname,
            mime="application/pdf" if ext == ".pdf" else "text/plain",
        )

        # Preview
        st.markdown("---")
        st.markdown("#### Preview — Analysis Summary")
        dom_class = result_r["dominant_class"]
        dom_name  = result_r["dominant_name"]
        beats_r   = result_r["beat_results"]
        avg_conf  = np.mean([b["confidence"] for b in beats_r]) if beats_r else 0

        pa1, pa2, pa3 = st.columns(3)
        pa1.metric("Predicted Class", f"{dom_class} — {dom_name.split('(')[0].strip()}")
        pa2.metric("Confidence", f"{avg_conf:.1f}%")
        pa3.metric("Total Beats", result_r["total_beats"])

        st.plotly_chart(
            plot_ecg_waveform(
                result_r["clean_signal"],
                r_peaks=result_r["r_peaks"],
                title=f"ECG Report Preview — Record {rep_rec}",
                height=250,
            ),
            use_container_width=True,
        )

    # Previous reports
    prev_reports = db.get_all_reports()
    if prev_reports:
        st.markdown("---")
        st.markdown("#### Previously Generated Reports")
        rdf = pd.DataFrame([{
            "ID": r["id"],
            "Patient ID": r["patient_id"],
            "Generated": r["generated_at"],
            "File": os.path.basename(r["report_path"]),
        } for r in prev_reports])
        st.dataframe(rdf, use_container_width=True, hide_index=True)



# ═════════════════════════════════════════════════════════════
# PAGE 7 — LIVE ECG MONITORING
# ═════════════════════════════════════════════════════════════
elif page == "⚡  LIVE ECG MONITORING":
    st.title("⚡ LIVE ECG MONITORING")
    st.caption("Real-time ECG signal streaming from ESP8266 + AD8232 hardware or pre-recorded dataset.")

    predictor = _load_predictor()
    preprocessor = _load_preprocessor()

    # ── Mode Selection Header ──
    st.markdown("### 🎛️ Select Input Mode")
    input_mode = st.radio(
        "Choose Data Source:",
        ["MODE 1: Uploaded ECG / Existing Dataset", "MODE 2: Live ECG from ESP8266"],
        horizontal=True,
        key="live_input_mode",
    )

    st.markdown("---")

    # =========================================================================
    # MODE 1: UPLOADED ECG / EXISTING DATASET
    # =========================================================================
    if "MODE 1" in input_mode:
        st.markdown("#### 📁 Mode 1: Pre-recorded ECG / MIT-BIH Dataset")
        m1_tab1, m1_tab2 = st.tabs(["📂 MIT-BIH Dataset Record", "📁 Upload Custom ECG File"])

        raw_sig_m1 = None
        source_label_m1 = ""

        with m1_tab1:
            c_rec, c_sec = st.columns([1, 2])
            with c_rec:
                sel_rec = st.selectbox("Select MIT-BIH Record:", MIT_BIH_RECORDS, key="m1_rec")
            with c_sec:
                sel_sec = st.slider("Duration to analyze (seconds):", 2, 30, 10, key="m1_sec")
            raw_full, _ = preprocessor.load_record(sel_rec, dataset_dir=DATASET_DIR)
            raw_sig_m1 = raw_full[: sel_sec * preprocessor.fs]
            source_label_m1 = f"MIT-BIH Record {sel_rec}"

        with m1_tab2:
            up_m1 = st.file_uploader("Upload ECG File (.csv / .txt):", type=["csv", "txt"], key="m1_up")
            if up_m1:
                ok, msg = validate_upload(up_m1)
                if not ok:
                    st.error(msg)
                else:
                    raw_sig_m1 = load_ecg_from_upload(up_m1)
                    source_label_m1 = f"Uploaded File ({up_m1.name})"

        if raw_sig_m1 is not None and len(raw_sig_m1) > 0:
            st.markdown("---")
            st.markdown(f"#### 📈 Waveform & AI Diagnosis — {source_label_m1}")

            clean_m1 = preprocessor.preprocess_raw_signal(raw_sig_m1)
            r_peaks_m1 = preprocessor.detect_r_peaks(clean_m1)
            beats_m1, vp_m1 = preprocessor.segment_heartbeats(clean_m1, r_peaks_m1)

            st.plotly_chart(
                plot_ecg_waveform(clean_m1, r_peaks=vp_m1, title=f"ECG Waveform — {source_label_m1}"),
                use_container_width=True,
            )

            # Metrics row
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Samples", len(raw_sig_m1))
            col_m2.metric("Sampling Rate", f"{SAMPLING_RATE} Hz")
            col_m3.metric("R-Peaks Detected", len(vp_m1))
            col_m4.metric("Valid Heartbeats", len(beats_m1))

            if predictor is not None and len(beats_m1) > 0:
                res_m1 = predictor.predict_full_signal(
                    raw_sig_m1, source_file=source_label_m1, patient_id=st.session_state.patient_id, save_to_db=False
                )
                dom_class = res_m1["dominant_class"]
                dom_name = res_m1["dominant_name"]
                beats_res = res_m1["beat_results"]
                avg_conf = np.mean([b["confidence"] for b in beats_res]) if beats_res else 0.0

                st.markdown(f"""
                <div class="ecg-card" style="border-color:#00F0FF44;">
                    <div style="display:flex;align-items:center;gap:16px;">
                        <div style="font-size:2.4rem;font-weight:800;color:#00F0FF;">{dom_class}</div>
                        <div>
                            <div style="font-size:1.15rem;font-weight:700;color:#F1F5F9;">{dom_name}</div>
                            <div style="margin-top:4px;">
                                {badge(f"Confidence: {avg_conf:.1f}%", "#00FF9D")}
                                {badge("Mode 1 Dataset Analysis", "#00F0FF")}
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            elif predictor is None:
                st.warning("⚠️ Trained model not found. Train the model on the AI Prediction page.")
        else:
            st.info("Select a record or upload a valid ECG file above to visualize.")

    # =========================================================================
    # MODE 2: LIVE ECG FROM ESP8266
    # =========================================================================
    else:
        st.markdown("#### 📡 Mode 2: Live ESP8266 + AD8232 Hardware Stream")

        # Hardware connection settings
        col_c1, col_c2, col_c3, col_c4 = st.columns([1.5, 1.5, 1, 1])

        with col_c1:
            conn_type = st.selectbox(
                "Connection Method:",
                ["Wi-Fi WebSocket", "USB Serial", "Simulation (Demo)"],
                key="hw_conn_type"
            )

        with col_c2:
            if conn_type == "Wi-Fi WebSocket":
                target_host = st.text_input("ESP8266 IP Address:", value="10.36.99.70", key="hw_ip")
            elif conn_type == "USB Serial":
                avail_ports = get_available_ports()
                default_port = avail_ports[0] if avail_ports else "COM5"
                target_port = st.selectbox("COM Port:", avail_ports or ["COM5"], key="hw_com")
            else:
                st.text_input("Status:", value="Simulated Generator", disabled=True)

        with col_c3:
            window_sec = st.selectbox("Display Window:", [3, 5, 8, 10], index=1, key="hw_win_sec")

        with col_c4:
            st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
            reader = st.session_state.get("hw_reader")
            is_conn = reader is not None and getattr(reader, "connected", False)

            if not is_conn:
                if st.button("🔌 CONNECT", type="primary", use_container_width=True):
                    with st.spinner("Connecting to ESP8266..."):
                        if conn_type == "Wi-Fi WebSocket":
                            new_reader = WebSocketECGReader(host=target_host, port=81)
                        elif conn_type == "USB Serial":
                            new_reader = SerialECGReader(port=target_port, baud=115200)
                        else:
                            new_reader = SimulatedECGReader(sample_rate=SAMPLING_RATE)

                        ok = new_reader.connect()
                        if ok:
                            st.session_state.hw_reader = new_reader
                            st.session_state.hw_connected = True
                            st.session_state.hw_buffer = []
                            st.success("Connected!")
                            st.rerun()
                        else:
                            err_msg = getattr(new_reader, "last_error", "Unknown connection failure")
                            st.error(f"Connection failed: {err_msg}")
            else:
                if st.button("⏹️ DISCONNECT", type="secondary", use_container_width=True):
                    reader.disconnect()
                    st.session_state.hw_reader = None
                    st.session_state.hw_connected = False
                    st.warning("Disconnected.")
                    st.rerun()

        # ── Dashboard Status Widgets (Step 9) ──
        reader = st.session_state.get("hw_reader")
        is_active = reader is not None and getattr(reader, "connected", False)

        status_color = "#00FF9D" if is_active else "#FFAA00"
        status_text = "ESP8266 Connected" if is_active else "Waiting for ESP8266..."

        st.markdown("---")
        d_col1, d_col2, d_col3, d_col4, d_col5 = st.columns(5)
        with d_col1:
            st.markdown(f"**Connection Status**")
            st.markdown(f'<span style="color:{status_color};font-weight:700;font-size:1.05rem;">● {status_text}</span>', unsafe_allow_html=True)
        with d_col2:
            st.metric("Samples Received", len(st.session_state.hw_buffer))
        with d_col3:
            st.metric("Sampling Rate", f"{SAMPLING_RATE} Hz")
        with d_col4:
            st.metric("System Status", "Streaming" if is_active else "Standby")
        with d_col5:
            lead_off_stat = getattr(reader, "lead_off", False) if is_active else False
            st.metric("Lead Off Sensor", "⚠️ LEAD OFF" if lead_off_stat else "OK")

        # ── Live Stream Polling & Waveform Graph (Step 6) ──
        display_max_samples = window_sec * SAMPLING_RATE

        if is_active and reader:
            # Drain queue into session state buffer
            new_samples = reader.get_buffered(n=100)
            if new_samples:
                st.session_state.hw_buffer.extend(new_samples)
                # Keep rolling window max memory capped (e.g. max 3600 samples)
                if len(st.session_state.hw_buffer) > 3600:
                    st.session_state.hw_buffer = st.session_state.hw_buffer[-3600:]

        current_buf = st.session_state.get("hw_buffer", [])

        if len(current_buf) > 10:
            disp_data = current_buf[-display_max_samples:]
            raw_arr = np.array(disp_data)
            is_flatline = np.std(raw_arr) < 1e-4

            clean_disp = preprocessor.preprocess_raw_signal(raw_arr)
            r_peaks_disp = preprocessor.detect_r_peaks(clean_disp)

            st.plotly_chart(
                plot_ecg_waveform(
                    clean_disp,
                    r_peaks=r_peaks_disp,
                    title=f"LIVE ECG WAVEFORM — ESP8266 Stream ({len(disp_data)} samples)"
                ),
                use_container_width=True,
            )

            if is_flatline or lead_off_stat:
                st.warning(
                    "⚠️ **Flatline / Constant Baseline Signal Detected**\n\n"
                    "The incoming data is flat at 0.0. Check the following troubleshooting steps:\n"
                    "- 📍 **Electrode Placement:** Ensure all 3 AD8232 electrode pads (RA, LA, RL) are securely attached to body/skin.\n"
                    "- ⚡ **Lead-Off Pins (D5 / D6):** If `LO+` and `LO-` are not connected to NodeMCU D5 & D6, set `#define ENABLE_LEAD_OFF false` in `esp8266_ecg_wifi.ino` and re-upload.\n"
                    "- 🔌 **Analog Pin Wiring:** Verify AD8232 `OUTPUT` is connected to ESP8266 `A0`, and 3.3V & GND are powered.\n"
                    "- 🧪 **Demo Check:** Switch connection method to **Simulation (Demo)** to verify AI prediction with synthetic ECG signals."
                )

            # ── AI Prediction Pipeline (Step 7 & 8) ──
            if predictor is not None and len(disp_data) >= SAMPLING_RATE:
                beats_live, _ = preprocessor.segment_heartbeats(clean_disp, r_peaks_disp)

                if len(beats_live) > 0:
                    pred_res = predictor.predict_single_beat(beats_live[-1])
                    dom_class = pred_res["predicted_class"]
                    dom_name = pred_res["predicted_name"]
                    conf = pred_res["confidence"]
                    risk_lvl = pred_res["risk_level"]
                    risk_sc = pred_res["risk_score"]
                    risk_col = pred_res["risk_color"]

                    st.markdown("#### 🔬 AI Prediction (Live Stream)")
                    p_c1, p_c2, p_c3, p_c4 = st.columns(4)
                    p_c1.metric("Dominant Prediction", f"{dom_class} — {dom_name.split('(')[0].strip()}")
                    p_c2.metric("Confidence", f"{conf:.1f}%")
                    p_c3.metric("Risk Level", risk_lvl)
                    p_c4.metric("Risk Score", f"{risk_sc}/100")

                    st.markdown(f"""
                    <div class="ecg-card" style="border-color:{risk_col}44;">
                        <div style="display:flex;align-items:center;justify-content:space-between;">
                            <div>
                                <span style="font-size:1.4rem;font-weight:800;color:{risk_col};">{dom_class} — {dom_name}</span>
                                <div style="margin-top:6px;">
                                    {badge(f"Risk: {risk_lvl}", risk_col)}
                                    {badge(f"Confidence: {conf:.1f}%", "#00F0FF")}
                                </div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            elif predictor is None:
                st.warning("Train the model on the AI Prediction page to enable live classification.")
        else:
            st.info("💡 Connect to ESP8266 hardware or select Simulation mode to view live ECG stream.")

        # Live auto-refresh toggle
        if is_active:
            auto_ref = st.checkbox("Auto-refresh Live Graph (0.5s)", value=True, key="hw_auto_ref")
            if auto_ref:
                time.sleep(0.5)
                st.rerun()

    disclaimer_box()


# ═════════════════════════════════════════════════════════════
# PAGE 8 — SETTINGS
# ═════════════════════════════════════════════════════════════
elif page == "⚙   Settings":

    st.title("⚙ Settings")
    st.caption("Configure platform preferences and manage data.")

    tab_a, tab_b, tab_c = st.tabs(["🎨 Appearance", "🤖 Model", "🗄️ Data"])

    with tab_a:
        st.markdown("#### Theme")
        theme_choice = st.radio("UI Theme:", ["Dark (Default)", "Light"],
                                horizontal=True, key="theme_radio")
        st.session_state.theme = "dark" if "Dark" in theme_choice else "light"
        st.info("Theme preference saved. Note: Streamlit's base theme can also be set in `.streamlit/config.toml`.")

        st.markdown("#### Default Patient ID")
        new_pid = st.text_input("Patient ID:", value=st.session_state.patient_id, key="set_pid")
        if st.button("Save Patient ID"):
            st.session_state.patient_id = new_pid
            st.success(f"Patient ID set to '{new_pid}'.")

    with tab_b:
        predictor = _load_predictor()
        if predictor:
            st.markdown("#### Current Active Model")
            payload = predictor.payload
            st.markdown(f"""
            | Parameter | Value |
            |---|---|
            | **Model Name** | {payload.get('model_name', 'N/A')} |
            | **Model Type** | {payload.get('model_type', 'N/A').upper()} |
            | **Accuracy** | {payload.get('accuracy', 0)*100:.2f}% |
            | **Window Size** | {payload.get('window_size', 180)} samples |
            | **Trained At** | {payload.get('trained_at', 'Unknown')} |
            | **Classes** | {', '.join(payload.get('class_labels', []))} |
            """)
        else:
            st.warning("No model loaded.")

        st.markdown("---")
        st.markdown("#### Retrain Model")
        st.warning("This will retrain both RF and CNN models on the MIT-BIH dataset. "
                   "May take several minutes depending on your hardware.")
        if st.button("🚀 Start Training", type="primary"):
            with st.spinner("Training models..."):
                try:
                    _trainer.train_and_evaluate()
                    st.cache_resource.clear()
                    st.success("✅ Models retrained and saved!")
                except Exception as e:
                    st.error(f"Training failed: {e}")

    with tab_c:
        st.markdown("#### Database Information")
        stats = db.get_prediction_stats()
        st.markdown(f"""
        - **Total Predictions**: {stats['total']}
        - **Average Confidence**: {stats['avg_confidence']:.1f}%
        - **Risk Distribution**: {stats.get('risk_distribution', {})}
        """)

        st.markdown("---")
        st.markdown("#### Reset Prediction History")
        st.error("⚠️ This will permanently delete all prediction records from the database.")
        if st.button("🗑️ Reset All History", type="secondary"):
            db.delete_all_predictions()
            st.success("History cleared.")
            st.rerun()

        st.markdown("---")
        st.markdown("#### System Paths")
        from config import BASE_DIR, MODEL_PATH, DB_PATH, REPORTS_DIR
        paths_df = pd.DataFrame([
            {"Directory": "Project Root",  "Path": BASE_DIR},
            {"Directory": "Model File",    "Path": MODEL_PATH},
            {"Directory": "Database",      "Path": DB_PATH},
            {"Directory": "Reports",       "Path": REPORTS_DIR},
        ])
        st.dataframe(paths_df, use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════
# PAGE 8 — ABOUT
# ═════════════════════════════════════════════════════════════
elif page == "ℹ   About":
    st.title("ℹ About This Project")

    col_a, col_b = st.columns([1.2, 1], gap="large")

    with col_a:
        st.markdown("""
        <div class="ecg-card">
            <h3 style="color:#00F0FF;margin-top:0;">🎓 Academic Information</h3>
            <table style="width:100%;border-collapse:collapse;font-size:0.92rem;">
                <tr><td style="color:#64748B;padding:4px 0;width:40%;">Project Title</td>
                    <td style="color:#F1F5F9;font-weight:600;">AI-Enabled Smart ECG Analysis</td></tr>
                <tr><td style="color:#64748B;padding:4px 0;">Subtitle</td>
                    <td style="color:#F1F5F9;">Early Cardiac Disease Detection</td></tr>
                <tr><td style="color:#64748B;padding:4px 0;">Version</td>
                    <td style="color:#00F0FF;">2.0.0</td></tr>
                <tr><td style="color:#64748B;padding:4px 0;">Course</td>
                    <td style="color:#F1F5F9;">B.Tech Final Year Engineering</td></tr>
                <tr><td style="color:#64748B;padding:4px 0;">Domain</td>
                    <td style="color:#F1F5F9;">Healthcare AI & Biomedical Signal Processing</td></tr>
                <tr><td style="color:#64748B;padding:4px 0;">Dataset</td>
                    <td style="color:#F1F5F9;">MIT-BIH Arrhythmia Database (PhysioNet)</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="ecg-card" style="margin-top:16px;">
            <h3 style="color:#00FF9D;margin-top:0;">⚙️ Technology Stack</h3>
            <div style="columns:2;gap:20px;font-size:0.88rem;color:#CBD5E1;">
                <div>🐍 Python 3.12</div>
                <div>🎈 Streamlit ≥1.30</div>
                <div>🔥 TensorFlow/Keras</div>
                <div>🌲 scikit-learn</div>
                <div>📊 NumPy + Pandas</div>
                <div>📡 SciPy (signal)</div>
                <div>💓 WFDB (MIT-BIH)</div>
                <div>📈 Plotly</div>
                <div>🗄️ SQLite 3</div>
                <div>📄 ReportLab (PDF)</div>
                <div>💾 Joblib</div>
                <div>🔌 PySerial (ESP32)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="ecg-card">
            <h3 style="color:#FFAA00;margin-top:0;">📖 Dataset Information</h3>
            <p style="color:#CBD5E1;font-size:0.9rem;">
                The <b>MIT-BIH Arrhythmia Database</b> (Moody & Mark, 2001) is the
                gold-standard benchmark for ECG arrhythmia research.
            </p>
            <ul style="color:#CBD5E1;font-size:0.88rem;padding-left:16px;">
                <li>48 half-hour, 2-channel ECG recordings</li>
                <li>Sampled at 360 Hz with 11-bit ADC resolution</li>
                <li>Annotated by two independent cardiologists</li>
                <li>Available free on PhysioNet (physionet.org)</li>
            </ul>
        </div>

        <div class="ecg-card" style="margin-top:16px;">
            <h3 style="color:#775DD0;margin-top:0;">🔑 Key Features</h3>
            <ul style="color:#CBD5E1;font-size:0.88rem;padding-left:16px;">
                <li>Dual-model comparison (RF vs 1D-CNN)</li>
                <li>AAMI 5-class heartbeat classification</li>
                <li>Real-time ESP32 + AD8232 streaming simulation</li>
                <li>Interactive Plotly ECG waveforms</li>
                <li>SQLite prediction history</li>
                <li>PDF diagnostic report generation</li>
                <li>Clinical decision support notes</li>
                <li>0–100 cardiac risk scoring</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🏗️ System Architecture")
    st.code(get_architecture_ascii(), language="text")

    st.markdown("---")
    st.markdown("### 📚 References")
    st.markdown("""
    1. **Goldberger et al. (2000)** — PhysioNet: Components of a New Research Resource for Complex Physiological Signals. *Circulation*.
    2. **Pan & Tompkins (1985)** — A Real-Time QRS Detection Algorithm. *IEEE Trans. Biomed. Eng.*
    3. **Kiranyaz et al. (2016)** — Real-Time Patient-Specific ECG Classification by 1D CNNs. *IEEE BME*.
    4. **Kachuee et al. (2018)** — ECG Heartbeat Classification: A Deep Transferable Representation. *ICHI 2018*.
    5. **AAMI ANSI EC57:2012** — Testing and Reporting Performance Results of Cardiac Rhythm and ST-Segment Measurement Algorithms.
    """)

    disclaimer_box()
