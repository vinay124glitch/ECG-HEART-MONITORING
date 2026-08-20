# 🫀 AI-Enabled Smart ECG Analysis for Early Cardiac Disease Detection

**Version 2.0.0 | B.Tech Final Year Engineering Project**

> ⚠️ **IMPORTANT MEDICAL & SAFETY DISCLAIMER**:
> This project is an **educational prototype and clinical decision-support tool** designed for academic research. It provides **AI-assisted ECG classification and decision-support prototype analysis**. It is **NOT** a certified medical device and does **NOT** provide a definitive clinical diagnosis. Always consult a qualified healthcare professional for medical evaluation.
>
> ⚡ **HARDWARE SAFETY NOTICE**:
> For human ECG acquisition, operate hardware using a battery power source (laptop unplugged from wall socket or battery pack) to ensure electrical isolation. Do not connect a person to mains-powered equipment.

---

## 📌 Project Overview

An end-to-end AI-enabled platform integrating an **ESP8266 microcontroller + AD8232 ECG sensor** with a **Streamlit Web Application** for real-time cardiac signal preprocessing, heartbeat segmentation, and machine learning classification.

### Final System Flow
```
ECG Electrodes
      ↓
AD8232 ECG Sensor
      ↓
ESP8266 (Wi-Fi / Serial)
      ↓
Python / Streamlit Application
      ↓
ECG Signal Preprocessing (Bandpass Filter + Baseline Wander Removal)
      ↓
Pan-Tompkins R-Peak Detection & 180-Sample Segmentation
      ↓
ECG_MODEL.pkl (Random Forest / 1D-CNN)
      ↓
AI Classification & Risk Score
      ↓
Streamlit Dashboard Display
```

---

## 🔌 Circuit Connections (AD8232 → ESP8266 NodeMCU)

| AD8232 ECG Pin | ESP8266 NodeMCU Pin | Description |
|---|---|---|
| **3.3V** | **3V3** | Power supply (3.3V DC) |
| **GND** | **GND** | Ground reference |
| **OUTPUT** | **A0** | Analog ECG Signal Output (0 to 1023 10-bit ADC) |
| **LO+** | **D5** | Lead-off Detection (+) (GPIO14) |
| **LO-** | **D6** | Lead-off Detection (-) (GPIO12) |

---

## 📁 Project File Structure

```
Smart_ECG_Project/
│
├── app.py                     # Main Streamlit dashboard (8 pages including Live ECG Monitoring)
├── config.py                  # Project parameters, 360 Hz sampling rate, 180-sample window, AAMI labels
├── preprocessing.py           # Bandpass filtering (0.5–45 Hz), baseline removal, Pan-Tompkins R-peak detection
├── feature_extraction.py      # Time-domain statistical feature extraction & interval metrics
├── predict.py                 # AI inference engine (loads ECG_MODEL.pkl or models/ecg_model.pkl)
├── hardware_interface.py      # Real-time WebSocket & Serial reader buffers for ESP8266
├── train_model.py             # Random Forest + 1D-CNN model training pipeline
├── database.py                # SQLite database ORM for prediction logs and reports
├── visualization.py           # Interactive Plotly waveform & metric charts
├── utils.py                   # PDF diagnostic report generator & validators
├── requirements.txt           # Python environment package list
│
├── hardware/
│   ├── esp8266_ecg_wifi.ino   # Standalone Arduino sketch for Wi-Fi WebSocket streaming
│   ├── esp8266_wifi_websocket.ino # Dual WebSocket/HTTP server sketch
│   └── esp8266_serial_ecg.ino     # USB Serial backup firmware
│
├── models/
│   └── ecg_model.pkl          # Trained machine learning model payload
│
└── dataset/                   # MIT-BIH Arrhythmia Database sample records
```

---

## 🚀 Beginner Quick-Start Instructions

### Step 1: Open the Project Directory
Open **Windows PowerShell** and navigate to your project directory:
```powershell
cd C:\Users\vinay\Music\Smart_ECG_Project
```

### Step 2: Install Required Python Packages
Ensure Python 3.12 is installed, then run:
```powershell
python -m pip install -r requirements.txt
```

### Step 3: Program the ESP8266 Microcontroller
1. Open **Arduino IDE**.
2. Open the file `hardware/esp8266_ecg_wifi.ino`.
3. Configure your Wi-Fi credentials in lines 49-50:
   ```cpp
   const char* WIFI_SSID     = "YOUR_WIFI_NAME";
   const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
   ```
4. Select board in Arduino IDE: **Tools → Board → ESP8266 Boards → NodeMCU 1.0 (ESP-12E Module)**.
5. Set CPU Frequency: **Tools → CPU Frequency → 160 MHz**.
6. Select your COM Port: **Tools → Port → COMx** (e.g. `COM5`).
7. Click **Upload** (➡️ arrow button).
8. Open **Serial Monitor** at **115200 baud**.
9. Copy the IP address printed on Serial Monitor (e.g. `192.168.1.100`).

### Step 4: Run the Streamlit Application
In PowerShell, execute:
```powershell
python -m streamlit run app.py
```
Your browser will automatically launch the dashboard at `http://localhost:8501`.

---

## ⚡ Live ECG Monitoring Modes

Navigate to **"⚡ LIVE ECG MONITORING"** in the sidebar.

### MODE 1: Uploaded ECG / Existing Dataset
- Select MIT-BIH sample records or upload your own `.csv` / `.txt` file containing raw ADC/voltage values.
- Analyzes pre-recorded waveforms and evaluates AI predictions.

### MODE 2: Live ECG from ESP8266
- Select **Wi-Fi WebSocket** or **USB Serial**.
- Enter your ESP8266 IP address (e.g. `192.168.1.100`).
- Click **CONNECT**.
- View the real-time rolling ECG waveform, connection status (`ESP8266 Connected`), live sample count, and real-time AI predictions.

---

## 🧪 Staged Testing Procedure

| Stage | Test Name | Procedure | Expected Result |
|---|---|---|---|
| **Test 1** | ESP8266 Boot & Wi-Fi | Power on ESP8266 and inspect Serial Monitor | `[WIFI] Connected Successfully! IP: http://192.168.x.x` |
| **Test 2** | ESP8266 ADC Reading | Observe Serial Monitor output | ADC values between 0–1023 printed at 360 Hz |
| **Test 3** | Python Data Transport | Run `python hardware_interface.py` | `Connect: OK | Samples: 360 | Self-test PASSED OK` |
| **Test 4** | Live Waveform Graph | Connect Mode 2 in Streamlit dashboard | Continuous green ECG waveform updates dynamically |
| **Test 5** | Preprocessing & R-Peaks | Observe waveform peaks on dashboard | Red markers on R-peaks with computed Heart Rate (BPM) |
| **Test 6** | AI Model Resolution | Run `python predict.py` | `Prediction: ... | Self-test PASSED OK` |
| **Test 7** | Full Live AI Prediction | Stream hardware data and view AI Prediction card | AAMI Class (N/S/V/F/Q) & Risk Score displayed |

---

## 🩺 AAMI Heartbeat Classification Reference

| AAMI Symbol | Classification | Risk Level | Description |
|:---:|---|:---:|---|
| **N** | Normal Sinus Rhythm | Low | Normal cardiac electrical conduction |
| **S** | Supraventricular Ectopic Beat | Moderate | Atrial premature contraction |
| **V** | Ventricular Ectopic Beat (PVC) | High | Premature Ventricular Contraction |
| **F** | Fusion Beat | Moderate | Combined normal + ectopic impulse |
| **Q** | Unknown / Paced Beat | Low | Artificial pacemaker impulse |

---

## ⚖️ Educational Disclaimer & Safety Notice

This application is developed solely as an educational student prototype for B.Tech engineering coursework. Output labels represent **AI-assisted ECG classification** decision support and must be confirmed by certified clinical diagnostic procedures.
