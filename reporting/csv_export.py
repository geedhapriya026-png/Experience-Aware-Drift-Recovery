"""
CSV export helpers for recovery, learning, landmark and decision history.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


class CSVExporter:
    """Writes tabular simulation data to timestamped CSV files."""

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = Path(output_dir) if output_dir else Path("reports/csv")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _timestamp(self) -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def _write(self, filename: str, rows: Sequence[Dict[str, Any]]) -> Optional[Path]:
        if not rows:
            return None
        path = self.output_dir / filename
        fieldnames = list(rows[0].keys())
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in fieldnames})
            return path
        except OSError:
            return None

    def export_recovery_history(self, rows: Sequence[Dict[str, Any]]) -> Optional[Path]:
        ts = self._timestamp()
        return self._write(f"Recovery_History_{ts}.csv", rows)

    def export_learning_history(self, rows: Sequence[Dict[str, Any]]) -> Optional[Path]:
        ts = self._timestamp()
        return self._write(f"Learning_History_{ts}.csv", rows)

    def export_landmark_reliability(self, rows: Sequence[Dict[str, Any]]) -> Optional[Path]:
        ts = self._timestamp()
        return self._write(f"Landmark_Reliability_{ts}.csv", rows)

    def export_decision_history(self, rows: Sequence[Dict[str, Any]]) -> Optional[Path]:
        ts = self._timestamp()
        return self._write(f"Decision_History_{ts}.csv", rows)

    def export_confidence_history(self, rows: Sequence[Dict[str, Any]]) -> Optional[Path]:
        ts = self._timestamp()
        return self._write(f"Confidence_History_{ts}.csv", rows)

    def export_simulation_statistics(self, stats: Dict[str, Any]) -> Optional[Path]:
        ts = self._timestamp()
        # Flatten to a single-row CSV
        flat = {k: v for k, v in stats.items() if not isinstance(v, (list, dict))}
        return self._write(f"Simulation_Statistics_{ts}.csv", [flat])

    def export_all(
        self,
        recovery: Optional[Sequence[Dict]] = None,
        learning: Optional[Sequence[Dict]] = None,
        landmarks: Optional[Sequence[Dict]] = None,
        decisions: Optional[Sequence[Dict]] = None,
        confidence: Optional[Sequence[Dict]] = None,
        statistics: Optional[Dict] = None,
    ) -> Dict[str, Optional[Path]]:
        results: Dict[str, Optional[Path]] = {}
        if recovery is not None:
            results["recovery"] = self.export_recovery_history(recovery)
        if learning is not None:
            results["learning"] = self.export_learning_history(learning)
        if landmarks is not None:
            results["landmarks"] = self.export_landmark_reliability(landmarks)
        if decisions is not None:
            results["decisions"] = self.export_decision_history(decisions)
        if confidence is not None:
            results["confidence"] = self.export_confidence_history(confidence)
        if statistics is not None:
            results["statistics"] = self.export_simulation_statistics(statistics)
        return results
