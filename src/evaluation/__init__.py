"""Object detection evaluation metrics, visualization, and split-isolated evaluator."""

from src.evaluation.evaluator import SonarEvaluator
from src.evaluation.metrics import (
    DetectionEvaluationResult,
    GroundTruthSample,
    PredictionSample,
    compute_ap,
    evaluate_detections,
)
from src.evaluation.visualizer import (
    draw_predictions_on_image,
    plot_confusion_matrix,
    plot_per_class_metrics,
    plot_precision_recall_curves,
    plot_qualitative_predictions,
)

__all__ = [
    "DetectionEvaluationResult",
    "GroundTruthSample",
    "PredictionSample",
    "SonarEvaluator",
    "compute_ap",
    "draw_predictions_on_image",
    "evaluate_detections",
    "plot_confusion_matrix",
    "plot_per_class_metrics",
    "plot_precision_recall_curves",
    "plot_qualitative_predictions",
]
