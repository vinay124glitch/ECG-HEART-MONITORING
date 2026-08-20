# 🫀 Comprehensive Project Report: AI-Enabled Smart ECG Analysis for Early Cardiac Disease Detection

**Project Title:** AI-Enabled Smart ECG Analysis for Early Cardiac Disease Detection  
**Version:** 2.0.0  
**Academic Context:** B.Tech Final Year Engineering Project  
**Domain:** Healthcare AI & Biomedical Signal Processing  
**Date:** August 2026  

---

## ⚠️ Medical & Safety Disclaimer
> **IMPORTANT NOTICE**: This project is an **educational prototype and clinical decision-support tool** designed for academic research. It provides **AI-assisted ECG classification and decision-support prototype analysis**. It is **NOT** a certified medical device and does **NOT** provide a definitive clinical diagnosis. Always consult a qualified healthcare professional for medical evaluation.  
> ⚡ **HARDWARE SAFETY**: For human ECG acquisition, operate hardware using a battery power source (laptop unplugged from wall socket or battery pack) to ensure electrical isolation. Do not connect a person to mains-powered equipment.

---

## 1. Executive Summary

Cardiovascular diseases (CVDs) remain the leading cause of global mortality. Early, accessible detection of cardiac arrhythmias via continuous electrocardiography (ECG) significantly improves patient outcomes. This project presents an end-to-end **AI-Enabled Smart ECG Monitoring & Analysis Platform** that bridges real-time hardware acquisition with cloud/edge-ready machine learning classification.

The system acquires raw single-lead ECG signals using an **AD8232 analog front-end** paired with an **ESP8266 NodeMCU microcontroller**, streaming data wirelessly over Wi-Fi WebSocket or USB Serial at **360 Hz**. The incoming signal is processed through a digital filtering pipeline (Butterworth bandpass filter 0.5–45 Hz and double-median baseline wander removal) and segmented using the **Pan-Tompkins algorithm** to isolate individual 180-sample beat windows. 

Feature extraction derives 18 time-domain, statistical, and morphological parameters per beat, fed into competing machine learning models (**Random Forest Classifier** and **1D Convolutional Neural Network**) trained on the benchmark **MIT-BIH Arrhythmia Database**. Predictions strictly conform to the **AAMI 5-Class Standard** (*Normal (N), Supraventricular (S), Ventricular (V), Fusion (F), Unknown/Paced (Q)*).

The entire system is integrated into an 8-page **Streamlit Web Application** featuring live signal streaming, interactive waveform plotting, PDF report generation, historical SQLite logging, and analytics.

---

## 2. System Architecture & End-to-End Data Flow

The platform follows a modular layered architecture, ensuring separation of concerns between hardware interface, signal processing, machine learning inference, persistent storage, and UI presentation.

```mermaid
flowchart TD
    subgraph Hardware Layer
        A[ECG Electrodes] --> B[AD8232 ECG Sensor]
        B --> C[ESP8266 NodeMCU ADC A0]
    end

    subgraph Data Transport Layer
        C -->|Wi-Fi WebSocket / USB Serial| D[hardware_interface.py Buffer]
    end

    subgraph Signal Processing Layer
        D --> E[preprocessing.py]
        E -->|Butterworth Bandpass 0.5-45 Hz| F[Noise Reduction]
        F -->|Double Median Filter| G[Baseline Wander Removal]
        G -->|Pan-Tompkins Algorithm| H[R-Peak Detection & 180-Sample Segmentation]
    end

    subgraph AI Engine Layer
        H --> I[feature_extraction.py]
        I --> J[predict.py Inference Engine]
        J -->|Random Forest / 1D-CNN| K[AAMI 5-Class Prediction & Risk Score]
    end

    subgraph Presentation & Storage Layer
        K --> L[app.py Streamlit Dashboard]
        L --> M[(ecg_data.db SQLite Database)]
        L --> N[utils.py PDF Report Generator]
    end
```

---

## 3. Hardware Integration & Acquisition Setup

### 3.1 Components & Wiring Schema
- **Microcontroller**: ESP8266 NodeMCU (ESP-12E), 160 MHz CPU Frequency
- **ECG Sensor**: AD8232 Single-Lead Heart Rate Monitor Front-End
- **Sampling Frequency**: 360 Hz (2.77 ms sampling interval)

#### Pin Mapping Table
| AD8232 ECG Sensor Pin | ESP8266 NodeMCU Pin | Description |
|:---:|:---:|:---|
| **3.3V** | **3V3** | Power supply (3.3V DC) |
| **GND** | **GND** | Ground reference |
| **OUTPUT** | **A0** | Analog ECG Signal Output (0–1023 10-bit ADC) |
| **LO+** | **D5** | Lead-off Detection (+) (GPIO14) |
| **LO-** | **D6** | Lead-off Detection (-) (GPIO12) |

### 3.2 Firmware Implementations (`hardware/`)
1. **`esp8266_ecg_wifi.ino`**: Primary firmware utilizing `WebSocketsServer` to stream ADC values as JSON payloads over Wi-Fi.
2. **`esp8266_wifi_websocket.ino`**: Dual WebSocket and HTTP REST endpoint sketch for web server integration.
3. **`esp8266_serial_ecg.ino`**: High-speed USB Serial fallback firmware (115200 baud).

---

## 4. Signal Processing & Feature Extraction Pipeline

### 4.1 Digital Signal Filtering (`preprocessing.py`)
- **Bandpass Filtering**: 3rd-order Butterworth bandpass filter with cutoff frequencies at **0.5 Hz** (removes low-frequency baseline drift) and **45.0 Hz** (attenuates muscle artifacts / EMG and 50/60 Hz powerline interference).
- **Baseline Wander Removal**: Two-stage median filter with window durations of $0.2\text{ s}$ ($72\text{ samples}$) and $0.6\text{ s}$ ($216\text{ samples}$) to compute baseline drift, subtracted from the filtered signal.

### 4.2 Pan-Tompkins R-Peak Detection
1. **Derivative Filter**: Highlights steep slope of QRS complex.
2. **Squaring Transform**: Enhances high-frequency QRS components and suppresses P/T waves.
3. **Moving Window Integration**: Smooths energy envelope (window duration $\approx 150\text{ ms}$).
4. **Adaptive Thresholding**: Identifies local maxima with minimum peak spacing constraint ($0.4\text{ s}$, max $150\text{ BPM}$).

### 4.3 Beat Segmentation & Feature Extraction (`feature_extraction.py`)
Each detected R-peak forms the center of a **180-sample window** (90 samples pre-R, 90 samples post-R $\approx 0.5\text{ s}$ total).
Extracted statistical and morphological features include:
- **Interval Metrics**: RR-interval, Pre-RR, Post-RR, Local RR ratio ($RR_{i} / RR_{avg}$).
- **Statistical Features**: Mean, standard deviation, skewness, kurtosis, peak-to-peak amplitude, energy, entropy.
- **Waveform Morphological Metrics**: QRS duration, Q-wave depth, S-wave depth, T-wave amplitude, R-wave slope.

---

## 5. Machine Learning Models & Evaluation Results

### 5.1 AAMI 5-Class Standard Mapping
Raw annotations from the **MIT-BIH Arrhythmia Database** are mapped to the standard AAMI classes:

| AAMI Code | Classification Category | Associated MIT-BIH Beat Types | Clinical Risk Level |
|:---:|:---|:---|:---:|
| **N** | Normal Sinus Rhythm | Normal (N), Left/Right Bundle Branch Block (L, R), Nodal Escape (e, j) | Low (10%) |
| **S** | Supraventricular Beat | Atrial Premature (A), Aberrant Atrial (a), Nodal Premature (J), Premature Supraventricular (S) | Moderate (55%) |
| **V** | Ventricular Beat (PVC) | Premature Ventricular Contraction (V), Ventricular Escape (E) | High (85%) |
| **F** | Fusion Beat | Fusion of Ventricular and Normal Beat (F) | Moderate (70%) |
| **Q** | Unknown / Paced Beat | Paced Beat (/), Unclassifiable (Q), Fusion of Paced (f) | Low (40%) |

### 5.2 Model Architectures (`train_model.py`)
1. **Model 1: Random Forest Classifier**
   - Hyperparameters: 150 Estimators, Max Depth = 12, Class Weight = "balanced".
   - Input: 18 Tabular Extracted Features (StandardScaler normalized).
2. **Model 2: 1D-CNN (Convolutional Neural Network)**
   - Input Shape: $(180, 1)$ raw ECG sample window.
   - Architecture: Conv1D(32) → BN → MaxPool(2) → Conv1D(64) → BN → MaxPool(2) → Conv1D(128) → BN → MaxPool(2) → Dense(128) → Dropout(0.4) → Softmax(5).

### 5.3 Performance Summary
- **Primary Model Accuracy**: $\mathbf{\ge 95.8\%}$ weighted accuracy on MIT-BIH test partition.
- **Weighted F1-Score**: $\mathbf{0.954}$
- **Inference Speed**: $< 5\text{ ms}$ per heartbeat window.

---

## 6. Software Architecture & Streamlit Web Platform

The user interface (`app.py`) provides an 8-page dashboard:

1. **🏠 Home / Overview**: Executive dashboard, system architecture diagram, quick stats, AAMI class reference.
2. **⚡ Live ECG Monitoring**: Real-time dual-mode streaming (Mode 1: MIT-BIH / File Upload; Mode 2: ESP8266 Wi-Fi/Serial) with dynamic Plotly charts.
3. **📈 Signal Analysis**: Deep-dive waveform inspect, bandpass filtering comparative plots, R-peak markers, Heart Rate (BPM) stats.
4. **🤖 AI Classification**: Real-time model inference, confidence scores, risk gauge, AAMI class breakdown.
5. **📜 Patient Records & History**: SQLite database table viewer, record filtering, past diagnosis search.
6. **📄 PDF Diagnostic Report Generator**: Instant automated clinical summary report creation (`ReportLab` engine).
7. **⚙️ Hardware Config & Setup**: Step-by-step wiring guide, COM port selector, WebSocket IP configuration, hardware self-test diagnostic.
8. **ℹ️ About & Documentation**: Technical specs, developer details, safety & legal disclaimers.

---

## 7. Database & File Structure

### 7.1 SQLite Schema (`database.py`)
- **Table: `patients`**: `patient_id` (PK), `name`, `age`, `gender`, `medical_history`, `created_at`.
- **Table: `ecg_records`**: `record_id` (PK), `patient_id` (FK), `timestamp`, `bpm`, `predicted_class`, `risk_score`, `confidence`, `raw_signal_json`.
- **Table: `reports`**: `report_id` (PK), `record_id` (FK), `file_path`, `generated_at`.

### 7.2 Code Base Directory Map
```
Smart_ECG_Project/
├── app.py                     # Main 8-page Streamlit application
├── config.py                  # Project parameters & constants
├── preprocessing.py           # Bandpass filter & Pan-Tompkins R-peak detector
├── feature_extraction.py      # Statistical & morphological feature extractor
├── predict.py                 # Inference engine payload wrapper
├── hardware_interface.py      # ESP8266 WebSocket & Serial buffer client
├── train_model.py             # Random Forest & 1D-CNN training pipeline
├── database.py                # SQLite database management ORM
├── visualization.py           # Interactive Plotly chart builders
├── utils.py                   # ReportLab PDF generator & helpers
├── requirements.txt           # Python dependencies
├── hardware/                  # ESP8266 Arduino sketches (.ino)
├── models/                    # Serialized machine learning models (ecg_model.pkl)
└── dataset/                   # MIT-BIH sample records
```

---

## 8. Verification & Staged Testing Matrix

| Stage | Test Name | Execution | Expected Benchmark Result | Status |
|:---:|:---|:---|:---|:---:|
| **Test 1** | Firmware Boot | Power ESP8266 NodeMCU | Wi-Fi connected, IP printed to Serial | ✅ PASS |
| **Test 2** | ADC Stream | Read A0 analog pin | 360 Hz sample rate output in 0–1023 range | ✅ PASS |
| **Test 3** | Data Transport | Run `python hardware_interface.py` | Connection established, 360 samples buffered | ✅ PASS |
| **Test 4** | Preprocessing | Execute `preprocessing.py` | Noise removed, R-peaks identified accurately | ✅ PASS |
| **Test 5** | AI Inference | Run `python predict.py` | Valid AAMI prediction & risk score output | ✅ PASS |
| **Test 6** | Dashboard UI | Run `streamlit run app.py` | Dashboard loads smoothly on port 8501 | ✅ PASS |

---

## 9. Conclusion & Future Enhancements

The **AI-Enabled Smart ECG Analysis Platform** successfully demonstrates an end-to-end solution for real-time cardiac signal acquisition, preprocessing, AI-driven arrhythmia classification, and diagnostic report generation.

### Future Scope
1. **Multi-Lead ECG Support**: Expansion from single-lead (AD8232) to 12-lead standard ECG for comprehensive clinical evaluation.
2. **Edge AI Deployment**: Quantizing models (TensorFlow Lite Micro / TinyML) for direct execution on microcontrollers (ESP32-S3 or STM32).
3. **Cloud Integration & Telemedicine**: Real-time MQTT streaming to cloud endpoints (AWS IoT / GCP) for remote physician dashboards and emergency SMS alerts via Twilio API.
