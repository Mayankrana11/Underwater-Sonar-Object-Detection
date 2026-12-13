"""Evaluation and inference visualizations for underwater sonar object detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config.constants import CLASS_COLORS, ID_TO_CLASS_NAME, UATD_CLASSES
from src.evaluation.metrics import DetectionEvaluationResult, GroundTruthSample, PredictionSample
from src.models.detector import Detection


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    output_path: Path | str,
    title: str = "Detection Confusion Matrix",
) -> Path:
    """Plot raw-count and row-normalized confusion matrices side by side."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8.5), dpi=150)

    for ax, mat, fmt, subtitle in (
        (axes[0], cm, "d", f"{title} (Counts)"),
        (axes[1], cm_norm, ".2f", f"{title} (Row-Normalized)"),
    ):
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
        ax.set_title(subtitle, fontsize=11)
        tick_marks = np.arange(len(labels))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Ground-Truth Class")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        thresh = float(np.max(mat)) * 0.5 if mat.size else 0.5
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if val == 0:
                    continue
                txt = f"{int(val)}" if fmt == "d" else f"{val:.2f}"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=7.5,
                )

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_class_metrics(
    eval_result: DetectionEvaluationResult,
    output_path: Path | str,
) -> Path:
    """Plot per-class AP@50, AP@50:95, Precision, Recall, F1 alongside class support."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    classes = list(eval_result.per_class.keys())
    ap50 = [eval_result.per_class[c]["ap50"] for c in classes]
    ap50_95 = [eval_result.per_class[c]["ap50_95"] for c in classes]
    f1 = [eval_result.per_class[c]["f1"] for c in classes]
    prec = [eval_result.per_class[c]["precision"] for c in classes]
    rec = [eval_result.per_class[c]["recall"] for c in classes]
    support = [eval_result.per_class[c]["support"] for c in classes]

    x = np.arange(len(classes))
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), dpi=150, sharex=True)

    # Top panel: AP@50, AP@50:95, and F1 with support overlay
    w = 0.25
    axes[0].bar(x - w, ap50, width=w, label="AP@50", color="#1f77b4")
    axes[0].bar(x, ap50_95, width=w, label="AP@50:95", color="#ff7f0e")
    axes[0].bar(x + w, f1, width=w, label=f"F1 (conf={eval_result.conf_threshold:.2f})", color="#2ca02c")
    axes[0].axhline(eval_result.map50, color="#1f77b4", linestyle="--", alpha=0.6, label=f"Macro mAP@50={eval_result.map50:.3f}")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"Per-Class Detection Performance & Support — Split: {eval_result.split_name}")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    ax_sup = axes[0].twinx()
    ax_sup.plot(x, support, color="#d62728", marker="o", linewidth=1.8, linestyle="-.", label="GT Support (count)")
    ax_sup.set_ylabel("GT Instance Count", color="#d62728")
    ax_sup.tick_params(axis="y", labelcolor="#d62728")

    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax_sup.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, ncol=2)

    # Bottom panel: Precision vs Recall
    axes[1].bar(x - 0.18, prec, width=0.36, label="Precision", color="#9467bd")
    axes[1].bar(x + 0.18, rec, width=0.36, label="Recall", color="#17becf")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{c}\n(n={s})" for c, s in zip(classes, support)], rotation=30, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Per-Class Precision and Recall (Class Imbalance View)")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_precision_recall_curves(
    eval_result: DetectionEvaluationResult,
    output_path: Path | str,
) -> Path:
    """Plot per-class Precision-Recall curves at IoU=0.50."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    for cname, curve in eval_result.pr_curves_50.items():
        ap50 = eval_result.per_class.get(cname, {}).get("ap50", 0.0)
        color = tuple(v / 255.0 for v in CLASS_COLORS.get(cname, (100, 100, 100)))
        ax.plot(curve["recall"], curve["precision"], label=f"{cname} (AP@50={ap50:.3f})", color=color, linewidth=1.8)

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(
        f"Precision-Recall Curves (IoU=0.50) — {eval_result.split_name} | mAP@50={eval_result.map50:.4f}"
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def draw_predictions_on_image(
    image: Image.Image,
    detections: Sequence[Detection],
    line_width: Optional[int] = None,
    show_confidence: bool = True,
) -> Image.Image:
    """Draw color-coded bounding boxes, class labels, and confidence scores onto a PIL image."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    lw = line_width or max(2, min(canvas.width, canvas.height) // 250)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = CLASS_COLORS.get(det.class_name, (0, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        label = f"{det.class_name} {det.confidence:.2f}" if show_confidence else det.class_name
        text_y = max(0.0, y1 - 15.0)
        box_w = max(60, len(label) * 7)
        draw.rectangle([x1, text_y, x1 + box_w, text_y + 15.0], fill=color)
        draw.text((x1 + 2, text_y + 2), label, fill=(0, 0, 0), font=font)
    return canvas


def _draw_gt_boxes(image: Image.Image, boxes_xyxy: np.ndarray, class_ids: np.ndarray) -> Image.Image:
    dets: List[Detection] = []
    for box, cid in zip(boxes_xyxy, class_ids):
        cname = ID_TO_CLASS_NAME.get(int(cid), f"class_{int(cid)}")
        dets.append(
            Detection(
                class_id=int(cid),
                class_name=cname,
                confidence=1.0,
                bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            )
        )
    return draw_predictions_on_image(image, dets, show_confidence=False)


def plot_qualitative_predictions(
    ground_truths: Sequence[GroundTruthSample],
    predictions: Sequence[PredictionSample],
    per_image_errors: Sequence[Dict[str, Any]],
    output_dir: Path | str,
    conf_threshold: float = 0.25,
    num_samples: int = 24,
    include_failure_cases: bool = True,
) -> List[Path]:
    """Save side-by-side Ground Truth vs Predicted sonar visualizations.

    Creates up to two visual grids:
        - `qualitative_samples.png`: Representative samples across the split.
        - `qualitative_failure_cases.png`: Images with highest FP + FN error counts.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_map = {g.image_id: g for g in ground_truths}
    pred_map = {p.image_id: p for p in predictions}
    saved_paths: List[Path] = []

    def _render_grid(image_ids: Sequence[str], out_file: Path, heading: str) -> Optional[Path]:
        valid_ids = [iid for iid in image_ids if iid in gt_map and Path(gt_map[iid].image_path).exists()]
        if not valid_ids:
            return None
        n = len(valid_ids)
        fig, axes = plt.subplots(n, 2, figsize=(11, 4.2 * n), dpi=130)
        if n == 1:
            axes = np.asarray([axes])

        for row_idx, iid in enumerate(valid_ids):
            gt = gt_map[iid]
            pred = pred_map.get(iid)
            with Image.open(gt.image_path) as raw:
                rgb = raw.convert("RGB")

            gt_vis = _draw_gt_boxes(rgb, gt.boxes_xyxy, gt.class_ids)
            pred_dets: List[Detection] = []
            if pred is not None and len(pred.class_ids) > 0:
                for box, score, cid in zip(pred.boxes_xyxy, pred.scores, pred.class_ids):
                    if float(score) >= conf_threshold:
                        pred_dets.append(
                            Detection(
                                class_id=int(cid),
                                class_name=ID_TO_CLASS_NAME.get(int(cid), f"class_{int(cid)}"),
                                confidence=float(score),
                                bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                            )
                        )
            pred_vis = draw_predictions_on_image(rgb, pred_dets, show_confidence=True)

            axes[row_idx, 0].imshow(gt_vis)
            axes[row_idx, 0].set_title(f"GT: {iid} ({len(gt.class_ids)} objs)", fontsize=9)
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(pred_vis)
            axes[row_idx, 1].set_title(
                f"Pred (conf≥{conf_threshold:.2f}): {iid} ({len(pred_dets)} objs)", fontsize=9
            )
            axes[row_idx, 1].axis("off")

        fig.suptitle(heading, fontsize=12, y=1.002)
        plt.tight_layout()
        fig.savefig(out_file, bbox_inches="tight")
        plt.close(fig)
        return out_file

    # Evenly spaced representative samples
    max_per_grid = max(1, min(num_samples, 12))
    if ground_truths:
        step = max(1, len(ground_truths) // max_per_grid)
        rep_ids = [ground_truths[i].image_id for i in range(0, len(ground_truths), step)][:max_per_grid]
        rep_path = _render_grid(rep_ids, out_dir / "qualitative_samples.png", "Representative Sonar Detections (GT vs Pred)")
        if rep_path:
            saved_paths.append(rep_path)

    # Hardest failure cases (highest FP + FN)
    if include_failure_cases and per_image_errors:
        hardest = sorted(per_image_errors, key=lambda r: (r["total_errors"], r["fn"], r["fp"]), reverse=True)
        fail_ids = [r["image_id"] for r in hardest if r["total_errors"] > 0][: min(8, max_per_grid)]
        if fail_ids:
            fail_path = _render_grid(
                fail_ids,
                out_dir / "qualitative_failure_cases.png",
                "Highest-Error Sonar Frames (Failure Analysis: GT vs Pred)",
            )
            if fail_path:
                saved_paths.append(fail_path)

    return saved_paths
