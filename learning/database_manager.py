"""
High-level database operations for landmarks, reliability and recovery history.
"""

from __future__ import annotations

import csv
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from database.database import Database
from learning.landmark_model import LandmarkModel


class DatabaseManager:
    """
    CRUD and query layer on top of the SQLite Database.
    All public methods are transaction-safe.
    """

    def __init__(self, db: Optional[Database] = None) -> None:
        self.db = db or Database()
        self._initialized = False

    def initialize(self) -> None:
        self.db.initialize()
        self._initialized = True

    def ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    # ------------------------------------------------------------------
    # Landmarks
    # ------------------------------------------------------------------

    def insert_landmark(self, lm: LandmarkModel) -> None:
        self.ensure_initialized()
        desc_blob = None
        if lm.descriptor is not None:
            desc_blob = lm.descriptor.astype(np.float32).tobytes()

        self.db.execute(
            """
            INSERT OR REPLACE INTO landmarks (
                landmark_id, name, category, position_x, position_y,
                descriptor, descriptor_length, visibility_radius, detection_radius,
                created_time, updated_time
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lm.landmark_id, lm.name, lm.category,
                lm.position_x, lm.position_y,
                desc_blob, lm.descriptor_length,
                lm.visibility_radius, lm.detection_radius,
                lm.created_time, lm.updated_time,
            ),
        )
        self.db.execute(
            """
            INSERT OR REPLACE INTO reliability (
                landmark_id, reliability_score, confidence_score, trust_level,
                success_count, failure_count, recovery_attempts, success_rate,
                trend, avg_recovery_time, avg_pose_error, avg_confidence_gain
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lm.landmark_id, lm.reliability_score, lm.confidence_score,
                lm.trust_level, lm.success_count, lm.failure_count,
                lm.recovery_attempts, lm.success_rate, lm.trend,
                lm.avg_recovery_time, lm.avg_pose_error, lm.avg_confidence_gain,
            ),
        )

    def update_landmark(self, lm: LandmarkModel) -> None:
        lm.updated_time = time.time()
        self.insert_landmark(lm)

    def delete_landmark(self, landmark_id: str) -> None:
        self.ensure_initialized()
        self.db.execute("DELETE FROM landmarks WHERE landmark_id = ?", (landmark_id,))

    def get_landmark(self, landmark_id: str) -> Optional[LandmarkModel]:
        self.ensure_initialized()
        row = self.db.fetchone(
            """
            SELECT l.*, r.reliability_score, r.confidence_score, r.trust_level,
                   r.success_count, r.failure_count, r.recovery_attempts,
                   r.success_rate, r.trend, r.avg_recovery_time,
                   r.avg_pose_error, r.avg_confidence_gain
            FROM landmarks l
            LEFT JOIN reliability r ON l.landmark_id = r.landmark_id
            WHERE l.landmark_id = ?
            """,
            (landmark_id,),
        )
        if row is None:
            return None
        return self._row_to_model(row)

    def get_all_landmarks(self) -> List[LandmarkModel]:
        self.ensure_initialized()
        rows = self.db.fetchall(
            """
            SELECT l.*, r.reliability_score, r.confidence_score, r.trust_level,
                   r.success_count, r.failure_count, r.recovery_attempts,
                   r.success_rate, r.trend, r.avg_recovery_time,
                   r.avg_pose_error, r.avg_confidence_gain
            FROM landmarks l
            LEFT JOIN reliability r ON l.landmark_id = r.landmark_id
            ORDER BY l.name
            """
        )
        return [self._row_to_model(r) for r in rows]

    def search_by_category(self, category: str) -> List[LandmarkModel]:
        self.ensure_initialized()
        rows = self.db.fetchall(
            """
            SELECT l.*, r.reliability_score, r.confidence_score, r.trust_level,
                   r.success_count, r.failure_count, r.recovery_attempts,
                   r.success_rate, r.trend, r.avg_recovery_time,
                   r.avg_pose_error, r.avg_confidence_gain
            FROM landmarks l
            LEFT JOIN reliability r ON l.landmark_id = r.landmark_id
            WHERE l.category = ?
            """,
            (category,),
        )
        return [self._row_to_model(r) for r in rows]

    def get_nearest(
        self,
        x: float,
        y: float,
        limit: int = 5,
    ) -> List[LandmarkModel]:
        self.ensure_initialized()
        # SQLite has no built-in spatial index; compute distance in Python
        all_lms = self.get_all_landmarks()
        all_lms.sort(key=lambda lm: (lm.position_x - x) ** 2 + (lm.position_y - y) ** 2)
        return all_lms[:limit]

    def get_best_by_reliability(self, limit: int = 10) -> List[LandmarkModel]:
        self.ensure_initialized()
        rows = self.db.fetchall(
            """
            SELECT l.*, r.reliability_score, r.confidence_score, r.trust_level,
                   r.success_count, r.failure_count, r.recovery_attempts,
                   r.success_rate, r.trend, r.avg_recovery_time,
                   r.avg_pose_error, r.avg_confidence_gain
            FROM landmarks l
            JOIN reliability r ON l.landmark_id = r.landmark_id
            ORDER BY r.reliability_score DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [self._row_to_model(r) for r in rows]

    def get_best_by_success_rate(self, limit: int = 10) -> List[LandmarkModel]:
        self.ensure_initialized()
        rows = self.db.fetchall(
            """
            SELECT l.*, r.reliability_score, r.confidence_score, r.trust_level,
                   r.success_count, r.failure_count, r.recovery_attempts,
                   r.success_rate, r.trend, r.avg_recovery_time,
                   r.avg_pose_error, r.avg_confidence_gain
            FROM landmarks l
            JOIN reliability r ON l.landmark_id = r.landmark_id
            WHERE r.recovery_attempts > 0
            ORDER BY r.success_rate DESC, r.reliability_score DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [self._row_to_model(r) for r in rows]

    def get_lowest_recovery_time(self, limit: int = 10) -> List[LandmarkModel]:
        self.ensure_initialized()
        rows = self.db.fetchall(
            """
            SELECT l.*, r.reliability_score, r.confidence_score, r.trust_level,
                   r.success_count, r.failure_count, r.recovery_attempts,
                   r.success_rate, r.trend, r.avg_recovery_time,
                   r.avg_pose_error, r.avg_confidence_gain
            FROM landmarks l
            JOIN reliability r ON l.landmark_id = r.landmark_id
            WHERE r.recovery_attempts > 0
            ORDER BY r.avg_recovery_time ASC
            LIMIT ?
            """,
            (limit,),
        )
        return [self._row_to_model(r) for r in rows]

    # ------------------------------------------------------------------
    # Reliability updates
    # ------------------------------------------------------------------

    def update_reliability(self, lm: LandmarkModel) -> None:
        self.ensure_initialized()
        lm.update_success_rate()
        lm.recompute_trust()
        lm.updated_time = time.time()
        self.db.execute(
            """
            UPDATE reliability SET
                reliability_score = ?, confidence_score = ?, trust_level = ?,
                success_count = ?, failure_count = ?, recovery_attempts = ?,
                success_rate = ?, trend = ?, avg_recovery_time = ?,
                avg_pose_error = ?, avg_confidence_gain = ?
            WHERE landmark_id = ?
            """,
            (
                lm.reliability_score, lm.confidence_score, lm.trust_level,
                lm.success_count, lm.failure_count, lm.recovery_attempts,
                lm.success_rate, lm.trend, lm.avg_recovery_time,
                lm.avg_pose_error, lm.avg_confidence_gain, lm.landmark_id,
            ),
        )

    # ------------------------------------------------------------------
    # Recovery history
    # ------------------------------------------------------------------

    def record_recovery(
        self,
        landmark_id: str,
        duration: float,
        success: bool,
        failure_reason: Optional[str] = None,
        confidence_before: float = 0.0,
        confidence_after: float = 0.0,
        pose_error_before: float = 0.0,
        pose_error_after: float = 0.0,
    ) -> str:
        self.ensure_initialized()
        recovery_id = str(uuid.uuid4())[:12]
        now = time.time()
        self.db.execute(
            """
            INSERT INTO recovery_history (
                recovery_id, landmark_id, recovery_time, recovery_duration,
                success, failure_reason, confidence_before, confidence_after,
                pose_error_before, pose_error_after, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recovery_id, landmark_id, now, duration,
                1 if success else 0, failure_reason,
                confidence_before, confidence_after,
                pose_error_before, pose_error_after, now,
            ),
        )
        return recovery_id

    def get_recovery_history(
        self,
        landmark_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        self.ensure_initialized()
        if landmark_id:
            rows = self.db.fetchall(
                """
                SELECT * FROM recovery_history
                WHERE landmark_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (landmark_id, limit),
            )
        else:
            rows = self.db.fetchall(
                "SELECT * FROM recovery_history ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            )
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Learning history
    # ------------------------------------------------------------------

    def record_learning(
        self,
        landmark_id: str,
        old_reliability: float,
        new_reliability: float,
        reason: str = "",
        learning_rate: float = 0.1,
    ) -> str:
        self.ensure_initialized()
        learning_id = str(uuid.uuid4())[:12]
        now = time.time()
        self.db.execute(
            """
            INSERT INTO learning_history (
                learning_id, landmark_id, old_reliability, new_reliability,
                reason, learning_rate, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (learning_id, landmark_id, old_reliability, new_reliability,
             reason, learning_rate, now),
        )
        return learning_id

    # ------------------------------------------------------------------
    # Simulation runs
    # ------------------------------------------------------------------

    def start_run(self) -> str:
        self.ensure_initialized()
        run_id = str(uuid.uuid4())[:12]
        self.db.execute(
            "INSERT INTO simulation_runs (run_id, start_time) VALUES (?, ?)",
            (run_id, time.time()),
        )
        return run_id

    def end_run(
        self,
        run_id: str,
        recoveries: int = 0,
        successes: int = 0,
        failures: int = 0,
        avg_recovery_time: float = 0.0,
    ) -> None:
        self.ensure_initialized()
        self.db.execute(
            """
            UPDATE simulation_runs SET
                end_time = ?, recoveries = ?, successes = ?,
                failures = ?, average_recovery_time = ?
            WHERE run_id = ?
            """,
            (time.time(), recoveries, successes, failures, avg_recovery_time, run_id),
        )

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def backup(self, path: Path) -> None:
        self.db.backup(path)

    def restore(self, path: Path) -> None:
        self.db.restore(path)
        self._initialized = True

    def clear_database(self) -> None:
        self.db.clear_all()

    def export_csv(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        landmarks = self.get_all_landmarks()
        csv_path = directory / "landmarks.csv"
        if not landmarks:
            return
        fieldnames = list(landmarks[0].to_dict().keys())
        # Remove non-serialisable descriptor list for CSV simplicity
        fieldnames = [f for f in fieldnames if f != "descriptor"]
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for lm in landmarks:
                row = {k: v for k, v in lm.to_dict().items() if k != "descriptor"}
                writer.writerow(row)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _row_to_model(self, row) -> LandmarkModel:
        data = dict(row)
        desc_blob = data.pop("descriptor", None)
        descriptor = None
        if desc_blob is not None:
            descriptor = np.frombuffer(desc_blob, dtype=np.float32).copy()
        data["descriptor"] = descriptor.tolist() if descriptor is not None else None
        # Fill missing reliability fields with defaults
        for key, default in (
            ("reliability_score", 0.5),
            ("confidence_score", 0.5),
            ("trust_level", "unknown"),
            ("success_count", 0),
            ("failure_count", 0),
            ("recovery_attempts", 0),
            ("success_rate", 0.0),
            ("trend", "stable"),
            ("avg_recovery_time", 0.0),
            ("avg_pose_error", 0.0),
            ("avg_confidence_gain", 0.0),
        ):
            if data.get(key) is None:
                data[key] = default
        return LandmarkModel.from_dict(data)
