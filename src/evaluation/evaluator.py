"""Split-isolated evaluation orchestrator for Validation, Official Test 1, and Official Test 2."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.config.constants import UATD_CLASSES
from src.config.paths import PathConfig
from src.config.settings import EvalConfig, ValidationConfig
from src.data.dataset import UATDSonarDataset
from src.evaluation.metrics import (
    DetectionEvaluationResult,
    GroundTruthSample,
    PredictionSample,
    evaluate_detections,
)
from src.evaluation.visualizer import (
    plot_confusion_matrix,
    plot_per_class_metrics,
    plot_precision_recall_curves,
    plot_qualitative_predictions,
)
from src.models.detector import ImagePrediction, SonarDetector
from src.utils.io_utils import ensure_dir, write_csv, write_json
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import resolve_device


def _format_split_markdown(res: DetectionEvaluationResult, weights_path: str) -> str:
    ov = res.to_summary_dict()["overall"]
    imb = res.imbalance_analysis
    lines = [
        f"# Evaluation Report — Split: `{res.split_name}`",
        "",
        f"- **Checkpoint**: `{weights_path}`",
        f"- **Evaluated Images**: `{res.num_images}`",
        f"- **Ground-Truth Objects**: `{res.total_gt_objects}`",
        f"- **Operating Thresholds**: `conf >= {res.conf_threshold}`, `IoU >= {res.iou_threshold}`",
        "",
        "## 1. Overall Detection Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| **mAP@50 (Macro / Unweighted)** | `{ov['mAP@50']:.4f}` |",
        f"| **mAP@50:95 (Macro / Unweighted)** | `{ov['mAP@50:95']:.4f}` |",
        f"| Support-Weighted mAP@50 | `{ov['support_weighted_mAP@50']:.4f}` |",
        f"| Support-Weighted mAP@50:95 | `{ov['support_weighted_mAP@50:95']:.4f}` |",
        f"| **Macro Precision** | `{ov['macro_precision']:.4f}` |",
        f"| **Macro Recall** | `{ov['macro_recall']:.4f}` |",
        f"| **Macro F1** | `{ov['macro_f1']:.4f}` |",
        f"| Micro Precision | `{ov['micro_precision']:.4f}` |",
        f"| Micro Recall | `{ov['micro_recall']:.4f}` |",
        f"| Micro F1 | `{ov['micro_f1']:.4f}` |",
        f"| Weighted F1 | `{ov['weighted_f1']:.4f}` |",
        "",
        "## 2. Class-Imbalance Diagnostics",
        "",
        f"- **Support Imbalance Ratio (max/min)**: `{imb.get('support_imbalance_ratio')}`",
        f"- **Rare Classes**: `{imb.get('rare_classes', [])}` — Mean AP@50: `{imb.get('rare_mean_ap50')}`, Mean F1: `{imb.get('rare_mean_f1')}`",
        f"- **Frequent Classes**: `{imb.get('frequent_classes', [])}` — Mean AP@50: `{imb.get('frequent_mean_ap50')}`, Mean F1: `{imb.get('frequent_mean_f1')}`",
        f"- **AP@50 Imbalance Gap (Frequent - Rare)**: `{imb.get('ap50_imbalance_gap')}`",
        f"- **Macro vs Micro F1 Gap**: `{imb.get('macro_vs_micro_f1_gap')}`",
        "",
        "## 3. Per-Class Performance",
        "",
        "| Class | Support | Share (%) | TP | FP | FN | Precision | Recall | F1 | AP@50 | AP@50:95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, m in res.per_class.items():
        lines.append(
            f"| `{cname}` | {m['support']} | {100.0 * m['support_share']:.2f}% | "
            f"{m['tp']} | {m['fp']} | {m['fn']} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['ap50']:.4f} | {m['ap50_95']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


class SonarEvaluator:
    """Evaluates a trained YOLO detector strictly per split (`val`, `test1`, `test2`)."""

    def __init__(
        self,
        weights_path: Path | str,
        path_cfg: PathConfig,
        output_root: Optional[Path | str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.path_cfg = path_cfg
        self.output_root = ensure_dir(output_root or self.path_cfg.evaluation_dir)
        self.logger = get_logger("uatd.evaluator", log_file=self.output_root / "evaluation.log")
        self.detector = SonarDetector(model_source=self.weights_path)

    def _collect_split_predictions(
        self,
        split_name: str,
        imgsz: int,
        batch_size: int,
        map_conf_threshold: float,
        nms_iou_threshold: float,
        max_det: int,
        device: str,
        half: bool,
        augment_tta: bool,
    ) -> Tuple[List[GroundTruthSample], List[PredictionSample], List[ImagePrediction]]:
        dataset = UATDSonarDataset(yolo_root=self.path_cfg.yolo_dataset_dir, split=split_name)
        ground_truths: List[GroundTruthSample] = []
        image_paths: List[Path] = []

        for idx in range(len(dataset)):
            item = dataset[idx]
            ground_truths.append(
                GroundTruthSample(
                    image_id=item["image_id"],
                    image_path=item["image_path"],
                    boxes_xyxy=item["boxes_xyxy"],
                    class_ids=item["class_ids"],
                )
            )
            image_paths.append(Path(item["image_path"]))

        resolved_device = resolve_device(device)
        raw_preds = self.detector.predict(
            sources=image_paths,
            imgsz=imgsz,
            conf=map_conf_threshold,
            iou=nms_iou_threshold,
            max_det=max_det,
            device=resolved_device,
            half=half,
            augment=augment_tta,
            batch_size=batch_size,
            verbose=False,
        )

        pred_samples: List[PredictionSample] = []
        for gt, pred in zip(ground_truths, raw_preds):
            if pred.detections:
                boxes = np.asarray([d.bbox_xyxy for d in pred.detections], dtype=np.float64)
                scores = np.asarray([d.confidence for d in pred.detections], dtype=np.float64)
                cids = np.asarray([d.class_id for d in pred.detections], dtype=np.int64)
            else:
                boxes = np.zeros((0, 4), dtype=np.float64)
                scores = np.zeros((0,), dtype=np.float64)
                cids = np.zeros((0,), dtype=np.int64)
            pred_samples.append(
                PredictionSample(
                    image_id=gt.image_id,
                    boxes_xyxy=boxes,
                    scores=scores,
                    class_ids=cids,
                )
            )

        return ground_truths, pred_samples, raw_preds

    def evaluate_split(
        self,
        split_name: str,
        eval_cfg: EvalConfig,
        run_tag: Optional[str] = None,
    ) -> DetectionEvaluationResult:
        """Evaluate a single split (`val`, `test1`, or `test2`) and persist full reports & plots."""
        split_out = ensure_dir(
            self.output_root / (f"{run_tag}_{split_name}" if run_tag else split_name)
        )
        self.logger.info("Evaluating split '%s' using weights: %s", split_name, self.weights_path)

        ground_truths, pred_samples, raw_preds = self._collect_split_predictions(
            split_name=split_name,
            imgsz=eval_cfg.imgsz,
            batch_size=eval_cfg.batch_size,
            map_conf_threshold=eval_cfg.map_conf_threshold,
            nms_iou_threshold=eval_cfg.nms_iou_threshold,
            max_det=eval_cfg.max_det,
            device=eval_cfg.device,
            half=eval_cfg.half,
            augment_tta=eval_cfg.augment_tta,
        )

        result = evaluate_detections(
            ground_truths=ground_truths,
            predictions=pred_samples,
            split_name=split_name,
            class_names=UATD_CLASSES,
            conf_threshold=eval_cfg.conf_threshold,
            iou_threshold=eval_cfg.iou_threshold,
            rare_class_quantile=eval_cfg.rare_class_quantile,
        )

        # Persist structured JSON, CSV, and Markdown reports
        summary = result.to_summary_dict()
        summary["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
        summary["weights_path"] = str(self.weights_path)
        write_json(summary, split_out / "metrics_summary.json")
        (split_out / "evaluation_report.md").write_text(
            _format_split_markdown(result, str(self.weights_path)),
            encoding="utf-8",
        )

        per_class_rows = [{"class_name": cname, **vals} for cname, vals in result.per_class.items()]
        write_csv(per_class_rows, split_out / "per_class_metrics.csv")
        write_csv(result.per_image_errors, split_out / "per_image_errors.csv")

        if eval_cfg.save_predictions_json:
            filtered_preds = []
            for p in raw_preds:
                kept = [d.to_dict() for d in p.detections if d.confidence >= eval_cfg.conf_threshold]
                filtered_preds.append(
                    {
                        "image_path": p.image_path,
                        "image_width": p.image_width,
                        "image_height": p.image_height,
                        "detections": kept,
                    }
                )
            write_json(filtered_preds, split_out / "predictions.json")

        # Persist plots
        plot_confusion_matrix(
            cm=result.confusion_matrix,
            labels=result.confusion_labels,
            output_path=split_out / "confusion_matrix.png",
            title=f"UATD Confusion Matrix — {split_name}",
        )
        plot_per_class_metrics(result, split_out / "per_class_metrics.png")
        plot_precision_recall_curves(result, split_out / "pr_curves_iou50.png")
        plot_qualitative_predictions(
            ground_truths=ground_truths,
            predictions=pred_samples,
            per_image_errors=result.per_image_errors,
            output_dir=split_out / "qualitative",
            conf_threshold=eval_cfg.conf_threshold,
            num_samples=eval_cfg.num_qualitative_samples,
            include_failure_cases=eval_cfg.include_failure_cases,
        )

        self.logger.info(
            "Split '%s' complete | mAP@50=%.4f | mAP@50:95=%.4f | Macro F1=%.4f | Micro F1=%.4f",
            split_name,
            result.map50,
            result.map50_95,
            result.macro_f1,
            result.micro_f1,
        )
        return result

    def evaluate_official_tests(
        self,
        eval_cfg: EvalConfig,
        run_tag: Optional[str] = None,
    ) -> Dict[str, DetectionEvaluationResult]:
        """Evaluate official Test 1 and Test 2 strictly separately and produce a side-by-side summary."""
        results: Dict[str, DetectionEvaluationResult] = {}
        for split_name in eval_cfg.splits:
            results[split_name] = self.evaluate_split(split_name=split_name, eval_cfg=eval_cfg, run_tag=run_tag)

        if len(results) >= 2:
            comp_payload = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "weights_path": str(self.weights_path),
                "splits": {name: res.to_summary_dict()["overall"] for name, res in results.items()},
                "imbalance": {name: res.imbalance_analysis for name, res in results.items()},
            }
            comp_prefix = f"{run_tag}_" if run_tag else ""
            write_json(comp_payload, self.output_root / f"{comp_prefix}split_comparison.json")

            md_lines = [
                "# Official Test Splits Comparison (Strictly Separate Evaluation)",
                "",
                f"- **Checkpoint**: `{self.weights_path}`",
                "",
                "| Split | Images | GT Objects | mAP@50 | mAP@50:95 | Macro P | Macro R | Macro F1 | Micro F1 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for name, res in results.items():
                md_lines.append(
                    f"| `{name}` | {res.num_images} | {res.total_gt_objects} | {res.map50:.4f} | "
                    f"{res.map50_95:.4f} | {res.macro_precision:.4f} | {res.macro_recall:.4f} | "
                    f"{res.macro_f1:.4f} | {res.micro_f1:.4f} |"
                )
            md_lines.append("")
            (self.output_root / f"{comp_prefix}split_comparison.md").write_text("\n".join(md_lines), encoding="utf-8")

        return results

    def validate_with_threshold_sweep(
        self,
        val_cfg: ValidationConfig,
        run_tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate strictly on the validation split (`val`) and optionally sweep confidence thresholds.

        Never touches `test1` or `test2`, preventing hyperparameter leakage.
        """
        if val_cfg.split != "val":
            raise ValueError(
                f"Validation threshold tuning is ONLY permitted on 'val' split, not '{val_cfg.split}'."
            )

        val_out = ensure_dir(self.output_root / (f"{run_tag}_val" if run_tag else "val"))
        ground_truths, pred_samples, _ = self._collect_split_predictions(
            split_name="val",
            imgsz=val_cfg.imgsz,
            batch_size=val_cfg.batch_size,
            map_conf_threshold=val_cfg.map_conf_threshold,
            nms_iou_threshold=val_cfg.nms_iou_threshold,
            max_det=300,
            device=val_cfg.device,
            half=False,
            augment_tta=False,
        )

        sweep_rows: List[Dict[str, Any]] = []
        best_row: Optional[Dict[str, Any]] = None
        best_result: Optional[DetectionEvaluationResult] = None

        thresholds = sorted(set(list(val_cfg.sweep_conf_thresholds) + [val_cfg.conf_threshold]))
        for thr in thresholds:
            res = evaluate_detections(
                ground_truths=ground_truths,
                predictions=pred_samples,
                split_name="val",
                class_names=UATD_CLASSES,
                conf_threshold=float(thr),
                iou_threshold=val_cfg.iou_threshold,
            )
            row = {
                "conf_threshold": float(thr),
                "mAP@50": round(res.map50, 6),
                "mAP@50:95": round(res.map50_95, 6),
                "macro_precision": round(res.macro_precision, 6),
                "macro_recall": round(res.macro_recall, 6),
                "macro_f1": round(res.macro_f1, 6),
                "micro_f1": round(res.micro_f1, 6),
                "weighted_f1": round(res.weighted_f1, 6),
            }
            sweep_rows.append(row)
            if best_row is None or row["macro_f1"] > best_row["macro_f1"]:
                best_row = row
                best_result = res

        assert best_result is not None and best_row is not None
        write_csv(sweep_rows, val_out / "threshold_sweep.csv")
        write_json(
            {
                "weights_path": str(self.weights_path),
                "best_conf_by_macro_f1": best_row,
                "sweep": sweep_rows,
                "best_split_summary": best_result.to_summary_dict(),
            },
            val_out / "validation_summary.json",
        )
        (val_out / "validation_report.md").write_text(
            _format_split_markdown(best_result, str(self.weights_path)),
            encoding="utf-8",
        )
        plot_confusion_matrix(
            cm=best_result.confusion_matrix,
            labels=best_result.confusion_labels,
            output_path=val_out / "confusion_matrix.png",
            title=f"UATD Validation Confusion Matrix (conf={best_row['conf_threshold']:.2f})",
        )
        plot_per_class_metrics(best_result, val_out / "per_class_metrics.png")
        plot_precision_recall_curves(best_result, val_out / "pr_curves_iou50.png")

        return {
            "best_conf_by_macro_f1": best_row,
            "sweep": sweep_rows,
            "output_dir": str(val_out),
        }
