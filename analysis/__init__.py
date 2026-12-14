"""Document analysis package (comparison, conflict detection, impact analysis)."""

from analysis.conflict_detector import (
    detect_conflicts,
    detect_conflicts_across_documents,
    detect_conflicts_in_registry,
)
from analysis.diff_engine import compare_documents, compare_segments, compare_versions
from analysis.impact_analyzer import analyze_change_impact, analyze_version_impact

__all__ = [
    "analyze_change_impact",
    "analyze_version_impact",
    "compare_documents",
    "compare_segments",
    "compare_versions",
    "detect_conflicts",
    "detect_conflicts_across_documents",
    "detect_conflicts_in_registry",
]
