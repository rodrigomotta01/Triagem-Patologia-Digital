"""
Módulo de avaliação quantitativa, contrato CSV oficial e análise qualitativa.
"""

from .metrics import (
    compute_metrics,
    export_predictions_csv,
    load_predictions_csv,
    compute_robustness_summary,
    run_official_evaluator,
    plot_confusion_matrix,
    save_metrics,
)
from .error_analysis import (
    find_errors,
    find_success_and_error_cases,
    plot_error_examples,
    plot_success_and_error_gallery,
    plot_robustness_visual_comparison,
)

__all__ = [
    "compute_metrics",
    "export_predictions_csv",
    "load_predictions_csv",
    "compute_robustness_summary",
    "run_official_evaluator",
    "plot_confusion_matrix",
    "save_metrics",
    "find_errors",
    "find_success_and_error_cases",
    "plot_error_examples",
    "plot_success_and_error_gallery",
    "plot_robustness_visual_comparison",
]
