# ACADEMIC PRESENTATION SLIDES
## Title: AI-Enabled Smart ECG Analysis for Early Cardiac Disease Detection
### Final Year Engineering Project Presentation (15 Slides)

---

### SLIDE 1: Title Slide
- **Project Title**: AI-Enabled Smart ECG Analysis for Early Cardiac Disease Detection
- **Domain**: Healthcare Artificial Intelligence & Biomedical Signal Processing
- **Tech Stack**: Python 3.12, TensorFlow/Keras, Scikit-learn, WFDB, Streamlit, ESP32 + AD8232
- **Presenter**: Final Year B.Tech Engineering Team

---

### SLIDE 2: Problem Statement
- Cardiovascular Diseases (CVDs) cause 17.9M annual deaths globally.
- Long-term ECG Holter recordings contain over 100,000 heartbeats per day.
- Manual analysis by cardiologists is labor-intensive, slow, and susceptible to cognitive fatigue.
- Need for automated, highly accurate, real-time AI decision-support tools.

---

### SLIDE 3: Project Objectives
1. Build an automated ECG processing pipeline utilizing the PhysioNet MIT-BIH Arrhythmia Database.
2. Develop digital signal processing algorithms (bandpass filtering, baseline wander removal, Pan-Tompkins R-peak detection).
3. Extract heartbeat windows mapped to the standard AAMI 5 classes (N, S, V, F, Q).
4. Implement & compare Random Forest and 1D Convolutional Neural Network (1D-CNN) models.
5. Create an interactive Streamlit web app with live ESP32 hardware streaming support.

---

### SLIDE 4: System Architecture Overview
- **Data Acquisition**: MIT-BIH Arrhythmia Database (.dat, .hea, .atr) / AD8232 ECG Sensor.
- **Preprocessing**: 0.5–45 Hz Butterworth Bandpass Filter + Dual Median Baseline Removal.
- **Segmentation**: 180-sample heartbeat windows centered on detected R-peaks.
- **AI Classification**: Random Forest Classifier & 1D-CNN Deep Neural Network.
- **User Interface**: Streamlit Interactive Dashboard with Risk Score Calculation.

---

### SLIDE 5: MIT-BIH Dataset & AAMI Standardization
- **Database**: MIT-BIH Arrhythmia Database (48 half-hour 2-channel ECG recordings at 360 Hz).
- **AAMI Class Mapping**:
  - **N**: Normal Beat
  - **S**: Supraventricular Ectopic Beat
  - **V**: Ventricular Ectopic Beat (PVC)
  - **F**: Fusion Beat
  - **Q**: Unknown / Paced Beat

---

### SLIDE 6: Digital Signal Preprocessing Pipeline
- **Baseline Wander Removal**: Dual median filtering (200 ms and 600 ms windows) to eliminate low-frequency respiration artifacts.
- **Noise Suppression**: 4th-order Butterworth Bandpass Filter (0.5 – 45 Hz) eliminating 50/60 Hz powerline interference.
- **Normalization**: Z-score normalization ensuring zero mean and unit variance.

---

### SLIDE 7: R-Peak Detection & Beat Segmentation
- Implementation of the **Pan-Tompkins Algorithm**:
  1. Derivative operator to highlight QRS slope.
  2. Squaring function to amplify high-frequency energy.
  3. Moving-window integration (150 ms) to smooth complex envelope.
  4. Adaptive thresholding to detect R-peaks.
- Extraction of 180-sample windows (90 pre-R, 90 post-R).

---

### SLIDE 8: AI Model 1 - Random Forest Classifier
- **Features**: 10 hand-crafted statistical & time-domain metrics (mean, std, min, max, skewness, kurtosis, energy, R-peak height, RR interval).
- **Parameters**: 150 decision trees, max depth 12, balanced class weighting.
- **Performance**: High accuracy (~98.3%), fast training speed, high interpretability.

---

### SLIDE 9: AI Model 2 - 1D Convolutional Neural Network (1D-CNN)
- **Architecture**:
  - `Conv1D(32)` -> `BatchNorm` -> `MaxPool1D`
  - `Conv1D(64)` -> `BatchNorm` -> `MaxPool1D`
  - `Conv1D(128)` -> `BatchNorm` -> `MaxPool1D`
  - `Flatten` -> `Dense(128)` -> `Dropout(0.4)` -> `Dense(5, Softmax)`
- Takes raw 180-sample normalized heartbeat waveforms as direct 1D matrix input.

---

### SLIDE 10: Model Evaluation & Metric Comparison
- **Metric Comparison**:
  - **Random Forest**: Accuracy = 98.33% | F1-Score = 0.983
  - **1D-CNN Model**: Accuracy = 98.65% | F1-Score = 0.986
- Both models demonstrate robust performance with strong generalization across classes.

---

### SLIDE 11: Confusion Matrix & Diagnostic Insight
- High precision and recall for critical Ventricular Ectopic (V) and Supraventricular (S) beats.
- Minimizes false negatives in high-risk cardiac conditions.

---

### SLIDE 12: Hardware Integration (ESP32 + AD8232)
- **Sensor**: AD8232 single-lead heart rate monitor board.
- **Microcontroller**: ESP32 NodeMCU transmitting ADC samples over UART serial port.
- **Streamlit Live Visualizer**: Real-time signal plotting with live heartbeat analysis.

---

### SLIDE 13: Streamlit Web Dashboard Features
- Interactive record selection & signal cropping.
- Dynamic R-peak overlay & single heartbeat segment inspector.
- Real-time confidence score & 0–100 cardiac risk meter.
- Educational clinical guidance & consultation notes.

---

### SLIDE 14: Future Scope & Enhancements
- Porting 1D-CNN weights to ESP32 using **TensorFlow Lite Micro** for true edge AI deployment.
- Expanding to 12-lead standard clinical ECG datasets (PTB-XL).
- Cloud API deployment using FastAPI, Docker, and Kubernetes.

---

### SLIDE 15: Conclusion & Q&A
- Developed a complete, modular, production-ready AI Smart ECG Analysis platform.
- Combined traditional feature engineering and deep learning for robust performance.
- Successfully demonstrated academic excellence, hardware integration, and medical software UI design.
- **Thank You! Questions & Discussion.**
