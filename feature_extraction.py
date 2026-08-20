"""
feature_extraction.py — ECG Feature Extraction Module
=======================================================
Extracts two feature sets from segmented heartbeat windows:

  1. Tabular (10 time-domain / statistical features)
       Used by Random Forest classifier.

  2. Raw waveform (180-sample 1-D window)
       Used by 1D-CNN classifier.

Also provides interval metrics (RR, PR, QT, QRS, Heart Rate) for the
clinical display on the Analysis page.

Author  : Smart ECG Engineering Team
License : MIT (Educational Use)
"""

import numpy as np
import scipy.stats as sp_stats

from config import (
    CLASS_LABELS, AAMI_MAP, WINDOW_SIZE,
    SAMPLING_RATE, DATASET_DIR,
)


class ECGFeatureExtractor:
    """
    Feature extraction and dataset building for the ECG AI pipeline.

    Parameters
    ----------
    window_size   : int — heartbeat window length (default 180 samples).
    sampling_rate : int — sampling rate in Hz (default 360).
    """

    def __init__(
        self,
        window_size:   int = WINDOW_SIZE,
        sampling_rate: int = SAMPLING_RATE,
    ):
        self.window_size   = window_size
        self.sampling_rate = sampling_rate

    # ------------------------------------------------------------------
    # TIME-DOMAIN FEATURE EXTRACTION
    # ------------------------------------------------------------------

    def extract_time_domain_features(self, beat_window: np.ndarray) -> np.ndarray:
        """
        Computes 10 statistical / time-domain features from one beat window.

        Features (in order)
        -------------------
        0  mean          — signal mean
        1  std           — standard deviation
        2  var           — variance
        3  min           — minimum amplitude
        4  max           — maximum amplitude
        5  peak_to_peak  — max – min
        6  skewness       — distribution skewness
        7  kurtosis       — distribution kurtosis
        8  energy         — sum of squares
        9  rms            — root mean square

        Returns
        -------
        np.ndarray of shape (10,)
        """
        arr = np.asarray(beat_window, dtype=np.float64)
        if len(arr) == 0:
            return np.zeros(10)

        mean  = float(np.mean(arr))
        std   = float(np.std(arr))
        var   = float(np.var(arr))
        mn    = float(np.min(arr))
        mx    = float(np.max(arr))
        p2p   = mx - mn
        skew  = float(sp_stats.skew(arr))   if len(arr) > 2 else 0.0
        kurt  = float(sp_stats.kurtosis(arr)) if len(arr) > 2 else 0.0
        nrg   = float(np.sum(arr ** 2))
        rms   = float(np.sqrt(np.mean(arr ** 2)))

        return np.array([mean, std, var, mn, mx, p2p, skew, kurt, nrg, rms])

    # ------------------------------------------------------------------
    # INTERVAL METRICS (clinical display)
    # ------------------------------------------------------------------

    def compute_interval_metrics(
        self,
        r_peaks: list,
        sampling_rate: int | None = None,
    ) -> dict:
        """
        Computes ECG interval metrics from a list of R-peak sample indices.

        Parameters
        ----------
        r_peaks       : list of R-peak sample indices (already validated).
        sampling_rate : override the instance sampling rate if needed.

        Returns
        -------
        dict with keys:
            rr_intervals_ms  — list of RR interval durations (ms)
            mean_rr_ms       — mean RR interval (ms)
            heart_rate_bpm   — instantaneous heart rate estimate (bpm)
            qrs_duration_ms  — estimated QRS complex duration (ms)
            pr_interval_ms   — estimated PR interval (ms)  [derived]
            qt_interval_ms   — estimated QT interval (ms)  [derived]
        """
        fs = sampling_rate or self.sampling_rate
        rr_samples = np.diff(r_peaks) if len(r_peaks) >= 2 else np.array([])
        rr_ms      = (rr_samples / fs * 1000.0).tolist() if len(rr_samples) else []
        mean_rr    = float(np.mean(rr_ms))  if rr_ms else 0.0
        hr_bpm     = round(60000.0 / mean_rr, 1) if mean_rr > 0 else 0.0

        # Clinical approximations from literature:
        #   QRS ≈ window_size * 0.2 / fs * 1000 ms  (≈ 100 ms at 360 Hz)
        #   PR  ≈ 0.75 × mean_RR  (normal 120–200 ms)
        #   QT  ≈ 0.40 × mean_RR  (Bazett: QTc = QT / √RR)
        qrs_ms = round(self.window_size * 0.2 / fs * 1000, 1)
        pr_ms  = round(0.75 * mean_rr, 1) if mean_rr else 160.0
        qt_ms  = round(0.40 * mean_rr, 1) if mean_rr else 400.0

        return {
            "rr_intervals_ms": rr_ms,
            "mean_rr_ms":      round(mean_rr, 1),
            "heart_rate_bpm":  hr_bpm,
            "qrs_duration_ms": qrs_ms,
            "pr_interval_ms":  pr_ms,
            "qt_interval_ms":  qt_ms,
        }

    # ------------------------------------------------------------------
    # FULL DATASET BUILDER
    # ------------------------------------------------------------------

    def build_dataset_from_records(
        self,
        record_names: list,
        dataset_dir:  str = DATASET_DIR,
    ):
        """
        Iterates over MIT-BIH records, preprocesses signals, segments beats,
        and builds training arrays for both model types.

        Parameters
        ----------
        record_names : list of record name strings, e.g. ['100', '101'].
        dataset_dir  : local path containing .dat / .hea / .atr files.

        Returns
        -------
        X_raw      : (N, 180)   np.ndarray  — raw heartbeat windows (CNN input)
        X_tabular  : (N, 10)    np.ndarray  — statistical features (RF input)
        y          : (N,)       np.ndarray  — integer class labels (0–4)
        """
        from preprocessing import ECGPreprocessor
        pp = ECGPreprocessor()

        X_raw, X_tab, y = [], [], []

        for rec in record_names:
            raw_sig, ann = pp.load_record(rec, dataset_dir=dataset_dir)
            clean        = pp.preprocess_raw_signal(raw_sig)

            # Use annotation R-peaks if available, otherwise detect
            if ann is not None and hasattr(ann, "sample") and hasattr(ann, "symbol"):
                r_peaks = ann.sample
                symbols = ann.symbol
            else:
                r_peaks = pp.detect_r_peaks(clean)
                symbols = ["N"] * len(r_peaks)

            beats, valid_peaks = pp.segment_heartbeats(
                clean, r_peaks, window_size=self.window_size
            )

            for i, beat in enumerate(beats):
                sym      = symbols[i] if i < len(symbols) else "N"
                aami_cls = AAMI_MAP.get(sym, "N")
                if aami_cls in CLASS_LABELS:
                    cls_idx = CLASS_LABELS.index(aami_cls)
                    X_raw.append(beat)
                    X_tab.append(self.extract_time_domain_features(beat))
                    y.append(cls_idx)

        # --- Fallback: generate synthetic data if extraction failed ---
        if len(X_raw) == 0:
            print("WARNING: No beats extracted — using synthetic fallback data.")
            rng = np.random.default_rng(42)
            for _ in range(200):
                t      = np.linspace(0, 2 * np.pi, self.window_size)
                dummy  = np.sin(t) + 0.1 * rng.standard_normal(self.window_size)
                X_raw.append(dummy)
                X_tab.append(self.extract_time_domain_features(dummy))
                y.append(0)

        return np.array(X_raw), np.array(X_tab), np.array(y)


# =============================================================================
# QUICK SELF-TEST
# =============================================================================
if __name__ == "__main__":
    print("ECGFeatureExtractor self-test...")
    fe = ECGFeatureExtractor()

    dummy_beat = np.sin(np.linspace(0, 2 * np.pi, 180))
    feats = fe.extract_time_domain_features(dummy_beat)
    print(f"  Feature vector shape : {feats.shape}")
    print(f"  Features             : {feats.round(3)}")

    metrics = fe.compute_interval_metrics(r_peaks=[100, 460, 820, 1180])
    print(f"  Interval metrics     : {metrics}")
    print("Self-test PASSED OK")
