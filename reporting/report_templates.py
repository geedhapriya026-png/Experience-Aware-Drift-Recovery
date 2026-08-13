"""
Report template definitions – section structure and metadata for each report type.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List


class ReportType(Enum):
    STANDARD = "standard"
    DETAILED = "detailed"
    RESEARCH = "research"
    PRESENTATION = "presentation"


@dataclass
class ReportSection:
    key: str
    title: str
    include_graphs: bool = False
    graph_keys: List[str] = field(default_factory=list)


# Section catalogues per report type
_COMMON_SECTIONS: List[ReportSection] = [
    ReportSection("cover", "Cover Page"),
    ReportSection("executive", "Executive Summary"),
    ReportSection("robot", "Robot Performance"),
    ReportSection("localization", "Localization"),
    ReportSection("recovery", "Recovery Analysis"),
    ReportSection("landmarks", "Landmark Learning"),
    ReportSection("decisions", "Decision Analysis"),
    ReportSection("analytics", "Analytics", include_graphs=True, graph_keys=[
        "recovery_time", "confidence", "reliability", "learning_curve", "success_rate",
    ]),
    ReportSection("conclusion", "Conclusion"),
]

_DETAILED_EXTRA: List[ReportSection] = [
    ReportSection("drift", "Drift Analysis"),
    ReportSection("confidence_detail", "Confidence Detail"),
    ReportSection("raw_tables", "Data Tables"),
]

_RESEARCH_EXTRA: List[ReportSection] = [
    ReportSection("methodology", "Methodology"),
    ReportSection("discussion", "Discussion"),
    ReportSection("references", "References"),
]

TEMPLATES: Dict[ReportType, List[ReportSection]] = {
    ReportType.STANDARD: list(_COMMON_SECTIONS),
    ReportType.DETAILED: list(_COMMON_SECTIONS) + _DETAILED_EXTRA,
    ReportType.RESEARCH: list(_COMMON_SECTIONS) + _RESEARCH_EXTRA,
    ReportType.PRESENTATION: [
        ReportSection("cover", "Cover Page"),
        ReportSection("executive", "Executive Summary"),
        ReportSection("recovery", "Recovery Analysis"),
        ReportSection("landmarks", "Landmark Learning"),
        ReportSection("analytics", "Key Graphs", include_graphs=True, graph_keys=[
            "learning_curve", "success_rate", "reliability",
        ]),
        ReportSection("conclusion", "Conclusion"),
    ],
}


@dataclass
class ReportMeta:
    title: str = "Experience-Aware Drift Recovery"
    subtitle: str = "Simulation Report"
    author: str = "EADR Research Lab"
    version: str = "1.0.0"
    simulation_id: str = ""
    date_str: str = ""
    report_type: ReportType = ReportType.STANDARD

    def sections(self) -> List[ReportSection]:
        return TEMPLATES.get(self.report_type, TEMPLATES[ReportType.STANDARD])
