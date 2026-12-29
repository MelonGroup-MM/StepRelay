"""Boundary-aware continuity metrics. Frame indices start at zero."""

from .metrics import (
    decoded_boundaries,
    evaluate,
    evaluate_changes,
    excess_seam_ratio,
    seam_ratio,
)
from .report import rank_clips, write_csv, write_report, write_svg
from .runs import evaluate_batch, evaluate_run, evaluate_runs

__version__ = "1.0.0"

__all__ = [
    "evaluate_batch",
    "evaluate_changes",
    "rank_clips",
    "evaluate_run",
    "evaluate_runs",
    "evaluate",
    "seam_ratio",
    "excess_seam_ratio",
    "decoded_boundaries",
    "write_csv",
    "write_report",
    "write_svg",
]
