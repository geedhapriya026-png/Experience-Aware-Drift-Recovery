"""
Export manager – coordinates PDF / CSV output directories and file naming.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from reporting.csv_export import CSVExporter
from reporting.pdf_report import PDFReport
from reporting.report_statistics import ReportStatistics
from reporting.report_templates import ReportMeta, ReportType


class ExportManager:
    """
    Manages the reports/ directory tree and high-level export operations.
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else Path("reports")
        self.pdf_dir = self.base_dir / "pdf"
        self.csv_dir = self.base_dir / "csv"
        self.images_dir = self.base_dir / "images"
        self.logs_dir = self.base_dir / "logs"
        self._ensure_dirs()

        self.csv = CSVExporter(self.csv_dir)
        self._last_pdf: Optional[Path] = None
        self._last_csv: Dict[str, Optional[Path]] = {}

    def _ensure_dirs(self) -> None:
        for d in (self.pdf_dir, self.csv_dir, self.images_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _timestamp(self) -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    # ------------------------------------------------------------------
    # PDF
    # ------------------------------------------------------------------

    def export_pdf(
        self,
        stats: Dict[str, Any],
        meta: Optional[ReportMeta] = None,
        graph_paths: Optional[Dict[str, Path]] = None,
        filename: Optional[str] = None,
    ) -> Optional[Path]:
        meta = meta or ReportMeta()
        if not meta.date_str:
            meta.date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        name = filename or f"Simulation_Report_{self._timestamp()}.pdf"
        path = self.pdf_dir / name
        builder = PDFReport(meta)
        ok = builder.generate(path, stats, graph_paths=graph_paths)
        if ok:
            self._last_pdf = path
            return path
        return None

    # ------------------------------------------------------------------
    # CSV
    # ------------------------------------------------------------------

    def export_csv(
        self,
        recovery: Optional[Sequence[Dict]] = None,
        learning: Optional[Sequence[Dict]] = None,
        landmarks: Optional[Sequence[Dict]] = None,
        decisions: Optional[Sequence[Dict]] = None,
        confidence: Optional[Sequence[Dict]] = None,
        statistics: Optional[Dict] = None,
    ) -> Dict[str, Optional[Path]]:
        self._last_csv = self.csv.export_all(
            recovery=recovery,
            learning=learning,
            landmarks=landmarks,
            decisions=decisions,
            confidence=confidence,
            statistics=statistics,
        )
        return self._last_csv

    # ------------------------------------------------------------------
    # Combined
    # ------------------------------------------------------------------

    def export_all(
        self,
        stats: Dict[str, Any],
        meta: Optional[ReportMeta] = None,
        graph_paths: Optional[Dict[str, Path]] = None,
        recovery: Optional[Sequence[Dict]] = None,
        learning: Optional[Sequence[Dict]] = None,
        landmarks: Optional[Sequence[Dict]] = None,
        decisions: Optional[Sequence[Dict]] = None,
        confidence: Optional[Sequence[Dict]] = None,
    ) -> Dict[str, Any]:
        pdf = self.export_pdf(stats, meta=meta, graph_paths=graph_paths)
        csvs = self.export_csv(
            recovery=recovery,
            learning=learning,
            landmarks=landmarks,
            decisions=decisions,
            confidence=confidence,
            statistics=stats,
        )
        return {"pdf": pdf, "csv": csvs}

    def open_output_directory(self) -> bool:
        path = str(self.base_dir.resolve())
        try:
            if sys.platform == "win32":
                os.startfile(path)  # type: ignore
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
            return True
        except Exception:
            return False

    @property
    def last_pdf(self) -> Optional[Path]:
        return self._last_pdf

    @property
    def last_csv(self) -> Dict[str, Optional[Path]]:
        return dict(self._last_csv)
