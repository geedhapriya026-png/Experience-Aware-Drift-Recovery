"""
PDF report builder using ReportLab.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm, mm
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

from reporting.report_templates import ReportMeta, ReportType


class PDFReport:
    """Builds a multi-page PDF report from statistics and optional graph images."""

    def __init__(self, meta: Optional[ReportMeta] = None) -> None:
        self.meta = meta or ReportMeta()
        if not self.meta.date_str:
            self.meta.date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        self._styles = None

    def _init_styles(self) -> None:
        if not HAS_REPORTLAB or self._styles is not None:
            return
        base = getSampleStyleSheet()
        self._styles = {
            "title": ParagraphStyle(
                "Title", parent=base["Title"],
                fontSize=22, textColor=colors.HexColor("#1a1a2e"), spaceAfter=8,
            ),
            "subtitle": ParagraphStyle(
                "Subtitle", parent=base["Normal"],
                fontSize=14, textColor=colors.HexColor("#3884ff"), alignment=TA_CENTER,
                spaceAfter=20,
            ),
            "heading": ParagraphStyle(
                "Heading", parent=base["Heading1"],
                fontSize=14, textColor=colors.HexColor("#3884ff"), spaceBefore=14, spaceAfter=6,
            ),
            "body": ParagraphStyle(
                "Body", parent=base["Normal"],
                fontSize=10, leading=14, textColor=colors.HexColor("#222"),
            ),
            "small": ParagraphStyle(
                "Small", parent=base["Normal"],
                fontSize=8, textColor=colors.HexColor("#666"),
            ),
        }

    def generate(
        self,
        path: Path,
        stats: Dict[str, Any],
        graph_paths: Optional[Dict[str, Path]] = None,
        extra_sections: Optional[Dict[str, str]] = None,
    ) -> bool:
        if not HAS_REPORTLAB:
            return False
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._init_styles()

        doc = SimpleDocTemplate(
            str(path), pagesize=A4,
            leftMargin=1.8 * cm, rightMargin=1.8 * cm,
            topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        )
        story: List = []
        s = self._styles

        # Cover
        story.append(Spacer(1, 3 * cm))
        story.append(Paragraph(self.meta.title, s["title"]))
        story.append(Paragraph(self.meta.subtitle, s["subtitle"]))
        story.append(Spacer(1, 1 * cm))
        cover_info = [
            f"Date: {self.meta.date_str}",
            f"Simulation ID: {self.meta.simulation_id or 'N/A'}",
            f"Author: {self.meta.author}",
            f"Software Version: {self.meta.version}",
            f"Report Type: {self.meta.report_type.value.title()}",
        ]
        for line in cover_info:
            story.append(Paragraph(line, s["body"]))
        story.append(PageBreak())

        # Executive Summary
        story.append(Paragraph("1. Executive Summary", s["heading"]))
        story.append(Paragraph(
            f"This report summarises a simulation run of the Experience-Aware Drift Recovery "
            f"system. Total runtime: <b>{stats.get('sim_time', 0):.1f} s</b>. "
            f"Recovery success rate: <b>{stats.get('recovery_success_rate', 0) * 100:.1f}%</b>. "
            f"Learning steps completed: <b>{stats.get('learning_steps', 0)}</b>.",
            s["body"],
        ))
        story.append(Spacer(1, 6))

        # Robot Performance
        story.append(Paragraph("2. Robot Performance", s["heading"]))
        robot_data = [
            ["Metric", "Value"],
            ["Distance Travelled", f"{stats.get('total_distance', 0):.1f} px"],
            ["Average Speed", f"{stats.get('avg_speed', 0):.1f}"],
            ["Avg Pose Error", f"{stats.get('avg_pose_error', 0):.2f} px"],
            ["Max Pose Error", f"{stats.get('max_pose_error', 0):.2f} px"],
            ["Avg Heading Error", f"{stats.get('avg_heading_error', 0):.4f} rad"],
        ]
        story.append(self._table(robot_data))

        # Localization
        story.append(Paragraph("3. Localization", s["heading"]))
        loc_data = [
            ["Metric", "Value"],
            ["Average Confidence", f"{stats.get('avg_confidence', 0):.1f} %"],
            ["Minimum Confidence", f"{stats.get('min_confidence', 0):.1f} %"],
            ["Average Drift", f"{stats.get('avg_drift', 0):.1f} px"],
            ["Maximum Drift", f"{stats.get('max_drift', 0):.1f} px"],
        ]
        story.append(self._table(loc_data))

        # Recovery Analysis
        story.append(Paragraph("4. Recovery Analysis", s["heading"]))
        rec_data = [
            ["Metric", "Value"],
            ["Total Recoveries", str(stats.get("total_recoveries", 0))],
            ["Successful", str(stats.get("successful_recoveries", 0))],
            ["Failed", str(stats.get("failed_recoveries", 0))],
            ["Success Rate", f"{stats.get('recovery_success_rate', 0) * 100:.1f} %"],
            ["Avg Recovery Time", f"{stats.get('avg_recovery_time', 0):.2f} s"],
            ["Fastest Recovery", f"{stats.get('min_recovery_time', 0):.2f} s"],
            ["Slowest Recovery", f"{stats.get('max_recovery_time', 0):.2f} s"],
        ]
        story.append(self._table(rec_data))

        # Landmark Learning
        story.append(Paragraph("5. Landmark Learning", s["heading"]))
        story.append(Paragraph(
            f"Average reliability: <b>{stats.get('avg_reliability', 0):.3f}</b>. "
            f"Average learning reward: <b>{stats.get('avg_reward', 0):.3f}</b>. "
            f"Best landmark: <b>{stats.get('best_landmark', '—')}</b>. "
            f"Most improved: <b>{stats.get('most_improved', '—')}</b>.",
            s["body"],
        ))
        top = stats.get("top_landmarks") or []
        if top:
            rows = [["Rank", "Landmark", "Reliability", "Trust"]]
            for i, lm in enumerate(top[:8]):
                if isinstance(lm, dict):
                    rows.append([
                        str(i + 1),
                        str(lm.get("name", "?"))[:20],
                        f"{float(lm.get('reliability', 0)):.2f}",
                        str(lm.get("trust_level", ""))[:12],
                    ])
            story.append(Spacer(1, 4))
            story.append(self._table(rows))

        # Decision Analysis
        story.append(Paragraph("6. Decision Analysis", s["heading"]))
        story.append(Paragraph(
            f"Total decisions: <b>{stats.get('decision_count', 0)}</b>. "
            f"Decision accuracy: <b>{stats.get('decision_accuracy', 0) * 100:.1f}%</b>.",
            s["body"],
        ))

        # Analytics graphs
        story.append(Paragraph("7. Analytics", s["heading"]))
        if graph_paths:
            for key, gpath in graph_paths.items():
                gpath = Path(gpath)
                if gpath.exists():
                    try:
                        img = Image(str(gpath), width=15 * cm, height=7.5 * cm)
                        story.append(img)
                        story.append(Spacer(1, 6))
                    except Exception:
                        story.append(Paragraph(f"[Graph unavailable: {key}]", s["small"]))
        else:
            story.append(Paragraph("No graph images available for embedding.", s["small"]))

        # Conclusion
        story.append(Paragraph("8. Conclusion", s["heading"]))
        rate = stats.get("recovery_success_rate", 0) * 100
        conclusion = (
            f"The simulation demonstrated experience-aware drift recovery with a "
            f"{rate:.1f}% recovery success rate over {stats.get('total_recoveries', 0)} attempts. "
            f"Landmark reliability learning completed {stats.get('learning_steps', 0)} steps, "
            f"indicating measurable improvement in recovery selection over time. "
            f"Future work may explore multi-robot collaboration and outdoor environments."
        )
        story.append(Paragraph(conclusion, s["body"]))

        if extra_sections:
            for title, text in extra_sections.items():
                story.append(Paragraph(title, s["heading"]))
                story.append(Paragraph(text, s["body"]))

        try:
            doc.build(story)
            return True
        except Exception:
            return False

    def _table(self, data: List[List[str]]):
        t = Table(data, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3884ff")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f0f2f5"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t
