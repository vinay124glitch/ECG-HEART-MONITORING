"""
database.py — SQLite Database Layer for Smart ECG Analysis Platform
====================================================================
Manages persistent storage for:
  • Prediction history   — every AI inference result
  • Patient records      — demo patient metadata
  • Generated reports    — report file references

Uses Python's built-in sqlite3 — no extra dependencies.

Author  : Smart ECG Engineering Team
License : MIT (Educational Use)
"""

import sqlite3
import json
import os
from datetime import datetime
from config import DB_PATH


# =============================================================================
# DATABASE MANAGER CLASS
# =============================================================================

class ECGDatabase:
    """
    Singleton-style SQLite database manager.
    Call ECGDatabase() to get a connected instance; tables are auto-created.
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_schema()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        """Opens a new connection with row-factory for dict-like access."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")   # better concurrency
        return conn

    def _init_schema(self):
        """Creates all tables if they do not already exist."""
        ddl = """
        -- Prediction history: stores every AI inference result
        CREATE TABLE IF NOT EXISTS predictions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT    NOT NULL DEFAULT (datetime('now','localtime')),
            patient_id      TEXT    DEFAULT 'DEMO',
            source_file     TEXT    DEFAULT '',
            predicted_class TEXT    NOT NULL,
            predicted_name  TEXT    NOT NULL,
            confidence      REAL    NOT NULL,
            risk_level      TEXT    NOT NULL,
            risk_score      INTEGER NOT NULL,
            probabilities   TEXT    NOT NULL,   -- JSON string
            recommendation  TEXT    NOT NULL,   -- newline-separated
            total_beats     INTEGER DEFAULT 1,
            signal_duration REAL    DEFAULT 0.0
        );

        -- Demo patient records
        CREATE TABLE IF NOT EXISTS patients (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id      TEXT    UNIQUE NOT NULL,
            name            TEXT    DEFAULT 'Demo Patient',
            age             INTEGER DEFAULT 0,
            gender          TEXT    DEFAULT 'Unknown',
            created_at      TEXT    DEFAULT (datetime('now','localtime'))
        );

        -- Generated PDF report references
        CREATE TABLE IF NOT EXISTS reports (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id   INTEGER REFERENCES predictions(id),
            patient_id      TEXT    DEFAULT 'DEMO',
            report_path     TEXT    NOT NULL,
            generated_at    TEXT    DEFAULT (datetime('now','localtime'))
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)

    # ------------------------------------------------------------------
    # PREDICTIONS CRUD
    # ------------------------------------------------------------------

    def save_prediction(
        self,
        predicted_class: str,
        predicted_name: str,
        confidence: float,
        risk_level: str,
        risk_score: int,
        probabilities: dict,
        recommendation: list,
        patient_id: str = "DEMO",
        source_file: str = "",
        total_beats: int = 1,
        signal_duration: float = 0.0,
    ) -> int:
        """
        Inserts a prediction record and returns the new row ID.

        Parameters
        ----------
        predicted_class : AAMI class symbol (N / S / V / F / Q)
        predicted_name  : Full descriptive class name
        confidence      : Model confidence (0–100 %)
        risk_level      : Low / Moderate / High
        risk_score      : Integer 0–100
        probabilities   : dict mapping class → probability %
        recommendation  : list of recommendation strings
        patient_id      : Patient identifier (default: DEMO)
        source_file     : Name of uploaded file or MIT-BIH record
        total_beats     : Number of beats analysed
        signal_duration : Signal duration in seconds
        """
        sql = """
            INSERT INTO predictions
                (patient_id, source_file, predicted_class, predicted_name,
                 confidence, risk_level, risk_score, probabilities,
                 recommendation, total_beats, signal_duration)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._connect() as conn:
            cur = conn.execute(sql, (
                patient_id,
                source_file,
                predicted_class,
                predicted_name,
                round(float(confidence), 2),
                risk_level,
                int(risk_score),
                json.dumps(probabilities),
                "\n".join(recommendation),
                int(total_beats),
                float(signal_duration),
            ))
            return cur.lastrowid

    def get_all_predictions(self, limit: int = 200) -> list:
        """Returns all prediction records, newest first."""
        sql = "SELECT * FROM predictions ORDER BY id DESC LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        return [dict(r) for r in rows]

    def search_predictions(self, query: str) -> list:
        """
        Case-insensitive search across patient_id, predicted_name,
        risk_level, and source_file columns.
        """
        like = f"%{query}%"
        sql = """
            SELECT * FROM predictions
            WHERE patient_id      LIKE ?
               OR predicted_name  LIKE ?
               OR risk_level      LIKE ?
               OR source_file     LIKE ?
            ORDER BY id DESC LIMIT 100
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (like, like, like, like)).fetchall()
        return [dict(r) for r in rows]

    def get_prediction_by_id(self, pred_id: int) -> dict | None:
        """Returns a single prediction dict or None."""
        sql = "SELECT * FROM predictions WHERE id = ?"
        with self._connect() as conn:
            row = conn.execute(sql, (pred_id,)).fetchone()
        return dict(row) if row else None

    def delete_all_predictions(self):
        """Wipes the predictions table — used by Settings → Reset History."""
        with self._connect() as conn:
            conn.execute("DELETE FROM predictions")

    def get_prediction_stats(self) -> dict:
        """
        Returns aggregate statistics for the Statistics page.

        Returns
        -------
        dict with keys:
            total, class_counts (dict), avg_confidence, avg_risk_score,
            risk_distribution (dict)
        """
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            rows  = conn.execute(
                "SELECT predicted_class, COUNT(*) as cnt FROM predictions GROUP BY predicted_class"
            ).fetchall()
            class_counts = {r["predicted_class"]: r["cnt"] for r in rows}

            avg_conf = conn.execute(
                "SELECT AVG(confidence) FROM predictions"
            ).fetchone()[0] or 0.0

            avg_risk = conn.execute(
                "SELECT AVG(risk_score) FROM predictions"
            ).fetchone()[0] or 0.0

            risk_rows = conn.execute(
                "SELECT risk_level, COUNT(*) as cnt FROM predictions GROUP BY risk_level"
            ).fetchall()
            risk_dist = {r["risk_level"]: r["cnt"] for r in risk_rows}

        return {
            "total":            total,
            "class_counts":     class_counts,
            "avg_confidence":   round(float(avg_conf), 2),
            "avg_risk_score":   round(float(avg_risk), 2),
            "risk_distribution": risk_dist,
        }

    # ------------------------------------------------------------------
    # REPORTS CRUD
    # ------------------------------------------------------------------

    def save_report(self, report_path: str, prediction_id: int = None, patient_id: str = "DEMO") -> int:
        """Saves a generated report path reference."""
        sql = "INSERT INTO reports (prediction_id, patient_id, report_path) VALUES (?, ?, ?)"
        with self._connect() as conn:
            cur = conn.execute(sql, (prediction_id, patient_id, report_path))
            return cur.lastrowid

    def get_all_reports(self) -> list:
        """Returns all generated report records."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM reports ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # PATIENTS CRUD
    # ------------------------------------------------------------------

    def upsert_patient(self, patient_id: str, name: str = "Demo Patient",
                       age: int = 0, gender: str = "Unknown"):
        """Inserts or ignores a patient record."""
        sql = """
            INSERT OR IGNORE INTO patients (patient_id, name, age, gender)
            VALUES (?, ?, ?, ?)
        """
        with self._connect() as conn:
            conn.execute(sql, (patient_id, name, age, gender))

    def get_all_patients(self) -> list:
        """Returns all patient records."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM patients").fetchall()
        return [dict(r) for r in rows]


# =============================================================================
# MODULE-LEVEL SINGLETON
# =============================================================================
db = ECGDatabase()


# =============================================================================
# QUICK SELF-TEST
# =============================================================================
if __name__ == "__main__":
    print("ECGDatabase self-test...")
    db.upsert_patient("P001", "Test Patient", 45, "Male")
    pred_id = db.save_prediction(
        predicted_class="N",
        predicted_name="Normal Sinus Rhythm",
        confidence=97.5,
        risk_level="Low",
        risk_score=10,
        probabilities={"N": 97.5, "S": 1.0, "V": 0.5, "F": 0.5, "Q": 0.5},
        recommendation=["Normal cardiac conduction observed."],
        patient_id="P001",
    )
    print(f"  Saved prediction id={pred_id}")
    stats = db.get_prediction_stats()
    print(f"  Stats: {stats}")
    print("Self-test PASSED OK")
