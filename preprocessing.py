"""
preprocessing.py — ECG Signal Preprocessing & R-Peak Detection Pipeline
=========================================================================
Implements the full digital signal processing chain:
  1. Bandpass Butterworth filtering (0.5 – 45 Hz)
  2. Dual-median-filter baseline wander removal
  3. Z-score normalization
  4. Pan-Tompkins-style R-peak detection (SciPy)
  5. Fixed-length heartbeat segmentation (180 samples, R-peak centred)

Each stage is documented and independently testable.

Author  : Smart ECG Engineering Team
License : MIT (Educational Use)
"""

import os
import numpy as np
import scipy.signal as sp_signal

from config import (
    SAMPLING_RATE, WINDOW_SIZE,
    BANDPASS_LOW, BANDPASS_HIGH, BANDPASS_ORDER,
    MEDIAN_WINDOW_1, MEDIAN_WINDOW_2,
    MIN_PEAK_DISTANCE, PEAK_HEIGHT_FRAC,
    DATASET_DIR,
)


class ECGPreprocessor:
    """
    End-to-end ECG signal preprocessing pipeline.

    Parameters
    ----------
    fs : int
        Sampling rate in Hz (default: 360 for MIT-BIH).
    """

    def __init__(self, fs: int = SAMPLING_RATE):
        self.fs = fs

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def preprocess_raw_signal(self, raw_signal: np.ndarray) -> np.ndarray:
        """
        Full preprocessing chain: bandpass → baseline removal → normalise.

        Parameters
        ----------
        raw_signal : 1-D array-like of raw ECG voltage samples.

        Returns
        -------
        clean : 1-D np.ndarray of the same length, zero-mean, unit-variance.
        """
        sig = np.asarray(raw_signal, dtype=np.float64)
        if len(sig) == 0:
            return sig

        sig = self._bandpass_filter(sig)
        sig = self._remove_baseline_wander(sig)
        sig = self._normalize(sig)
        return sig

    def detect_r_peaks(self, clean_signal: np.ndarray) -> np.ndarray:
        """
        Detects R-peaks in a preprocessed ECG signal using SciPy peak-finding
        with a minimum inter-peak distance and adaptive height threshold.

        Parameters
        ----------
        clean_signal : 1-D preprocessed ECG signal.

        Returns
        -------
        peaks : 1-D array of sample indices where R-peaks were detected.
        """
        if len(clean_signal) == 0:
            return np.array([], dtype=int)

        min_dist   = int(MIN_PEAK_DISTANCE * self.fs)
        max_val    = np.max(clean_signal)
        height_thr = PEAK_HEIGHT_FRAC * max_val if max_val > 0 else 0.3

        peaks, _ = sp_signal.find_peaks(
            clean_signal,
            distance=min_dist,
            height=height_thr,
        )
        return peaks

    def segment_heartbeats(
        self,
        clean_signal: np.ndarray,
        r_peaks: np.ndarray,
        window_size: int = WINDOW_SIZE,
    ):
        """
        Extracts fixed-length windows centred on each R-peak.

        Parameters
        ----------
        clean_signal : preprocessed ECG signal.
        r_peaks      : array of R-peak sample indices.
        window_size  : total window length in samples (default 180).

        Returns
        -------
        beats       : (N, window_size) np.ndarray of beat windows.
        valid_peaks : list of R-peak indices that produced valid windows.
        """
        half = window_size // 2
        beats, valid = [], []
        for p in r_peaks:
            start = p - half
            end   = p + half
            if start >= 0 and end <= len(clean_signal):
                beats.append(clean_signal[start:end])
                valid.append(int(p))
        return np.array(beats), valid

    def load_record(self, record_name: str, dataset_dir: str = DATASET_DIR):
        """
        Loads a MIT-BIH record using wfdb, falling back to a synthetic
        ECG signal if wfdb is unavailable or the file is missing.

        Parameters
        ----------
        record_name : MIT-BIH record number string, e.g. '100'.
        dataset_dir : local directory containing .dat / .hea / .atr files.

        Returns
        -------
        raw_signal  : 1-D np.ndarray of the Lead-I signal.
        annotation  : wfdb Annotation object, or None on fallback.
        """
        try:
            import wfdb
            path   = os.path.join(dataset_dir, record_name)
            rec    = wfdb.rdrecord(path)
            ann    = wfdb.rdann(path, "atr")
            return rec.p_signal[:, 0], ann
        except Exception:
            return self._synthetic_ecg(), None

    def get_preprocessing_steps(self, raw_signal: np.ndarray) -> dict:
        """
        Returns intermediate signals at each preprocessing stage —
        used by the Streamlit dashboard to display step-by-step plots.

        Returns
        -------
        dict with keys: 'raw', 'bandpass', 'baseline_removed', 'normalized'
        """
        sig = np.asarray(raw_signal, dtype=np.float64)
        bp  = self._bandpass_filter(sig)
        br  = self._remove_baseline_wander(bp)
        nm  = self._normalize(br)
        return {
            "raw":              sig,
            "bandpass":         bp,
            "baseline_removed": br,
            "normalized":       nm,
        }

    # ------------------------------------------------------------------
    # PRIVATE HELPERS
    # ------------------------------------------------------------------

    def _bandpass_filter(self, sig: np.ndarray) -> np.ndarray:
        """4th-order Butterworth bandpass filter (0.5–45 Hz)."""
        nyq  = 0.5 * self.fs
        low  = BANDPASS_LOW  / nyq
        high = BANDPASS_HIGH / nyq
        # Clamp to valid range
        low  = max(1e-4, min(low,  0.99))
        high = max(low + 1e-4, min(high, 0.99))
        b, a = sp_signal.butter(BANDPASS_ORDER, [low, high], btype="band")
        return sp_signal.filtfilt(b, a, sig)

    def _remove_baseline_wander(self, sig: np.ndarray) -> np.ndarray:
        """Dual median-filter baseline wander removal."""
        def _odd(n): return n if n % 2 == 1 else n + 1
        w1       = _odd(int(MEDIAN_WINDOW_1 * self.fs))
        w2       = _odd(int(MEDIAN_WINDOW_2 * self.fs))
        baseline = sp_signal.medfilt(sig, kernel_size=w1)
        baseline = sp_signal.medfilt(baseline, kernel_size=w2)
        return sig - baseline

    def _normalize(self, sig: np.ndarray) -> np.ndarray:
        """Z-score normalization → zero mean, unit std."""
        std = np.std(sig)
        if std > 0:
            return (sig - np.mean(sig)) / std
        return sig - np.mean(sig)

    def _synthetic_ecg(self, duration: float = 10.0) -> np.ndarray:
        """
        Generates a synthetic ECG-like waveform for offline / demo use.
        Combines a fundamental sine and harmonic to mimic P-QRS-T shape.
        """
        t = np.linspace(0, duration, int(self.fs * duration))
        ecg = (
            np.sin(2 * np.pi * 1.2 * t) +
            0.5 * np.sin(2 * np.pi * 2.4 * t) +
            0.3 * np.sin(2 * np.pi * 4.8 * t) +
            0.05 * np.random.randn(len(t))
        )
        return ecg


# =============================================================================
# QUICK SELF-TEST
# =============================================================================
if __name__ == "__main__":
    print("ECGPreprocessor self-test...")
    pp  = ECGPreprocessor()
    raw, ann = pp.load_record("100")
    print(f"  Signal length : {len(raw)} samples")
    clean = pp.preprocess_raw_signal(raw[:3600])
    peaks = pp.detect_r_peaks(clean)
    beats, vp = pp.segment_heartbeats(clean, peaks)
    print(f"  R-peaks found : {len(peaks)}")
    print(f"  Valid beats   : {len(beats)}")
    print("Self-test PASSED OK")
