"""
predict.py — Inference Engine for Smart ECG Analysis
======================================================
Loads the trained model payload and provides:
  • predict_single_beat()  — classify one 180-sample heartbeat window
  • predict_full_signal()  — preprocess continuous ECG → detect R-peaks →
                             segment → classify all beats → aggregate

Results are automatically persisted to the SQLite database.

Author  : Smart ECG Engineering Team
License : MIT (Educational Use)
"""

import os
import numpy as np

import joblib
from preprocessing import ECGPreprocessor
from feature_extraction import ECGFeatureExtractor, CLASS_LABELS, AAMI_MAP
from config import (
    MODEL_PATH, CLASS_NAMES, CLASS_COLORS, RISK_LEVELS,
    WINDOW_SIZE, SAMPLING_RATE,
)

# Optional TensorFlow for CNN inference
try:
    from train_model import build_1d_cnn_model
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False


class ECGPredictor:
    """
    Production inference engine for the Smart ECG system.

    Loads the serialised model payload (joblib), wires up the preprocessor
    and feature extractor, and exposes a clean predict API.

    Parameters
    ----------
    model_path : str — path to the .pkl model payload file.
    auto_save  : bool — if True, every inference is persisted to SQLite.
    """

    def __init__(self, model_path: str = MODEL_PATH, auto_save: bool = True):
        # Resolve model path with fallbacks if primary path does not exist
        resolved_path = model_path
        if not os.path.exists(resolved_path):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            candidates = [
                model_path,
                os.path.join(base_dir, "ECG_MODEL.pkl"),
                os.path.join(base_dir, "ecg_model.pkl"),
                os.path.join(base_dir, "models", "ecg_model.pkl"),
                os.path.join(base_dir, "model", "ecg_model.pkl"),
            ]
            for cand in candidates:
                if cand and os.path.exists(cand):
                    resolved_path = cand
                    break

        if not os.path.exists(resolved_path):
            raise FileNotFoundError(
                f"Model file not found at '{model_path}'. Checked candidates: [ECG_MODEL.pkl, models/ecg_model.pkl, model/ecg_model.pkl].\n"
                "Run: python train_model.py"
            )
        self.payload       = joblib.load(resolved_path)
        self.model_name    = self.payload["model_name"]
        self.model_type    = self.payload["model_type"]
        self.rf_model      = self.payload["rf_model"]
        self.scaler        = self.payload["scaler"]
        self.window_size   = self.payload.get("window_size", WINDOW_SIZE)
        self.class_labels  = self.payload.get("class_labels", CLASS_LABELS)
        self.accuracy      = self.payload.get("accuracy", 0.95)
        self.auto_save     = auto_save

        self.preprocessor  = ECGPreprocessor(fs=SAMPLING_RATE)
        self.extractor     = ECGFeatureExtractor(window_size=self.window_size)

        # Load CNN weights if applicable
        self.cnn_model = None
        if self.model_type == "cnn" and TF_AVAILABLE:
            weights_path = self.payload.get("cnn_weights_path")
            if weights_path and os.path.exists(weights_path):
                self.cnn_model = build_1d_cnn_model(
                    input_shape=(self.window_size, 1),
                    num_classes=len(self.class_labels),
                )
                self.cnn_model.load_weights(weights_path)

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def predict_single_beat(self, beat_window: np.ndarray) -> dict:
        """
        Classifies a single heartbeat window.

        Parameters
        ----------
        beat_window : 1-D array of ECG samples (ideally 180 samples).
                      Will be resampled if length differs from window_size.

        Returns
        -------
        dict with keys:
            predicted_class   — AAMI symbol (N/S/V/F/Q)
            predicted_name    — full class description
            confidence        — float 0–100 (%)
            risk_score        — int 0–100
            risk_level        — Low / Moderate / High
            risk_color        — hex colour string
            probabilities     — dict class → prob (%)
            recommendation    — list of clinical notes
        """
        beat = np.asarray(beat_window, dtype=np.float64)

        # Resample if length mismatch
        if len(beat) != self.window_size:
            beat = np.interp(
                np.linspace(0, len(beat), self.window_size),
                np.arange(len(beat)),
                beat,
            )

        # Run inference
        if self.model_type == "cnn" and self.cnn_model is not None:
            inp   = beat.reshape(1, self.window_size, 1)
            probs = self.cnn_model.predict(inp, verbose=0)[0]
        else:
            feat  = self.extractor.extract_time_domain_features(beat)
            feat_s= self.scaler.transform([feat])
            probs = self.rf_model.predict_proba(feat_s)[0]

        pred_idx    = int(np.argmax(probs))
        pred_label  = self.class_labels[pred_idx]
        confidence  = float(probs[pred_idx]) * 100.0

        prob_dict = {
            self.class_labels[i]: round(float(probs[i]) * 100, 2)
            for i in range(len(self.class_labels))
        }

        risk_level, risk_score, risk_color = self._compute_risk(
            pred_label, float(probs[pred_idx]), beat
        )
        recommendation = self._get_recommendation(pred_label, confidence)

        return {
            "predicted_class":  pred_label,
            "predicted_name":   CLASS_NAMES.get(pred_label, "Unclassified"),
            "confidence":       round(confidence, 2),
            "risk_score":       risk_score,
            "risk_level":       risk_level,
            "risk_color":       risk_color,
            "probabilities":    prob_dict,
            "recommendation":   recommendation,
        }

    def predict_full_signal(
        self,
        raw_signal:  np.ndarray,
        source_file: str = "",
        patient_id:  str = "DEMO",
        save_to_db:  bool | None = None,
    ) -> dict:
        """
        End-to-end analysis of a continuous ECG signal.

        Parameters
        ----------
        raw_signal  : 1-D array of raw ECG voltage samples.
        source_file : name of the source file (for DB logging).
        patient_id  : patient identifier string.
        save_to_db  : override auto_save setting.

        Returns
        -------
        dict with keys:
            clean_signal, r_peaks, total_beats, dominant_class,
            dominant_name, class_distribution, beat_results,
            interval_metrics, signal_duration_s
        """
        clean      = self.preprocessor.preprocess_raw_signal(raw_signal)
        r_peaks    = self.preprocessor.detect_r_peaks(clean)
        beats, vp  = self.preprocessor.segment_heartbeats(
            clean, r_peaks, window_size=self.window_size
        )
        duration_s = len(raw_signal) / self.preprocessor.fs

        if len(beats) == 0:
            return {
                "clean_signal":      clean,
                "r_peaks":           [],
                "total_beats":       0,
                "dominant_class":    "N",
                "dominant_name":     "No beats detected",
                "class_distribution":{lbl: 0 for lbl in self.class_labels},
                "beat_results":      [],
                "interval_metrics":  {},
                "signal_duration_s": duration_s,
            }

        results = []
        counts  = {lbl: 0 for lbl in self.class_labels}

        for beat in beats:
            res = self.predict_single_beat(beat)
            results.append(res)
            counts[res["predicted_class"]] += 1

        dominant   = max(counts, key=counts.get)
        dom_result = max(results, key=lambda r: r["confidence"]
                         if r["predicted_class"] == dominant else 0)

        intervals = self.extractor.compute_interval_metrics(vp, self.preprocessor.fs)

        full_result = {
            "clean_signal":      clean,
            "r_peaks":           vp,
            "total_beats":       len(beats),
            "dominant_class":    dominant,
            "dominant_name":     CLASS_NAMES.get(dominant, "Unknown"),
            "class_distribution": counts,
            "beat_results":      results,
            "interval_metrics":  intervals,
            "signal_duration_s": duration_s,
        }

        # Persist to database
        should_save = save_to_db if save_to_db is not None else self.auto_save
        if should_save:
            self._save_to_db(dom_result, source_file, patient_id,
                             len(beats), duration_s)

        return full_result

    # ------------------------------------------------------------------
    # PRIVATE HELPERS
    # ------------------------------------------------------------------

    def _compute_risk(
        self,
        label:      str,
        confidence: float,
        beat:       np.ndarray,
    ) -> tuple[str, int, str]:
        """
        Computes a composite risk score (0–100) and risk level.

        Risk base by class (from clinical literature):
          N → 10   (negligible)
          S → 55   (moderate atrial ectopy)
          V → 85   (high — PVC / ventricular ectopy)
          F → 70   (moderate-high fusion beat)
          Q → 40   (unknown / paced)
        """
        risk_level_default, base, color = RISK_LEVELS.get(
            label, ("Low", 30, "#00FF9D")
        )
        p2p = float(np.max(beat) - np.min(beat))
        if p2p > 2.5:
            base += 8    # elevated amplitude → slightly higher risk

        score = int(min(100, max(5, base * (0.8 + 0.2 * confidence))))
        if score >= 70:
            level, color = "High",     "#FF4560"
        elif score >= 35:
            level, color = "Moderate", "#FFAA00"
        else:
            level, color = "Low",      "#00FF9D"

        return level, score, color

    def _get_recommendation(self, label: str, confidence: float) -> list:
        """Returns clinical decision-support notes for a given class."""
        notes = {
            "N": [
                "Normal cardiac conduction observed. No immediate clinical action required.",
                "Maintain regular cardiovascular health monitoring.",
            ],
            "S": [
                "Supraventricular ectopic beat detected. May indicate atrial premature contractions (APCs).",
                "Recommendation: Monitor frequency of ectopic beats. Evaluate for palpitation symptoms.",
                "Consider 24-hour Holter monitoring if episodes are frequent.",
            ],
            "V": [
                "⚠️ Ventricular ectopic beat / Premature Ventricular Contraction (PVC) detected.",
                "URGENT: Frequent PVCs require prompt evaluation by a cardiologist.",
                "Rule out structural heart disease, electrolyte imbalance, and ischemia.",
            ],
            "F": [
                "Fusion heartbeat detected (combined normal + ventricular ectopic impulse).",
                "Recommendation: Perform 24-hour Holter monitoring and ECG follow-up.",
                "Evaluate for underlying conduction pathway abnormalities.",
            ],
            "Q": [
                "Paced or unclassifiable heartbeat pattern identified.",
                "If patient has an implanted cardiac device, verify pacemaker settings.",
                "Consult with electrophysiology specialist for further evaluation.",
            ],
        }.get(label, ["Pattern not recognized. Consult a cardiologist."])

        notes.append(
            "⚠️ DISCLAIMER: This is an AI decision-support tool for educational purposes ONLY. "
            "It does not replace professional medical diagnosis."
        )
        return notes

    def _save_to_db(
        self,
        result:        dict,
        source_file:   str,
        patient_id:    str,
        total_beats:   int,
        signal_duration: float,
    ):
        """Saves prediction result to SQLite database (silent on failure)."""
        try:
            from database import db
            db.save_prediction(
                predicted_class  = result["predicted_class"],
                predicted_name   = result["predicted_name"],
                confidence       = result["confidence"],
                risk_level       = result["risk_level"],
                risk_score       = result["risk_score"],
                probabilities    = result["probabilities"],
                recommendation   = result["recommendation"],
                patient_id       = patient_id,
                source_file      = source_file,
                total_beats      = total_beats,
                signal_duration  = signal_duration,
            )
        except Exception as e:
            print(f"DB save warning: {e}")


# =============================================================================
# ENTRYPOINT SELF-TEST
# =============================================================================
if __name__ == "__main__":
    print("ECGPredictor self-test...")
    try:
        predictor  = ECGPredictor(auto_save=False)
        dummy_beat = np.sin(np.linspace(0, 2 * np.pi, 180))
        res        = predictor.predict_single_beat(dummy_beat)
        print(f"  Prediction : {res['predicted_name']} ({res['confidence']:.1f}%)")
        print(f"  Risk       : {res['risk_level']} (score={res['risk_score']})")
        print(f"  Probs      : {res['probabilities']}")
        print("Self-test PASSED OK")
    except Exception as e:
        print(f"Self-test FAILED: {e}")
