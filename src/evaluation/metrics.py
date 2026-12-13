"""Imbalance-aware object detection evaluation metrics (Precision, Recall, F1, mAP, Confusion Matrix).

Computes exact COCO-style AP@50 and AP@50:95, per-class AP, macro/micro/weighted
Precision/Recall/F1, rare-vs-frequent class imbalance diagnostics, and a
`(C+1) x (C+1)` detection confusion matrix (including background FP/FN).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.config.constants import UATD_CLASSES
from src.data.bbox_utils import compute_iou_matrix


COCO_IOU_THRESHOLDS: Tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))


@dataclass
class GroundTruthSample:
    """Ground-truth boxes and class IDs for a single image."""

    image_id: str
    image_path: str
    boxes_xyxy: np.ndarray  # shape (N, 4)
    class_ids: np.ndarray   # shape (N,)


@dataclass
class PredictionSample:
    """Predicted boxes, scores, and class IDs for a single image."""

    image_id: str
    boxes_xyxy: np.ndarray  # shape (M, 4)
    scores: np.ndarray      # shape (M,)
    class_ids: np.ndarray   # shape (M,)


@dataclass
class DetectionEvaluationResult:
    """Complete evaluation output for one split."""

    split_name: str
    num_images: int
    total_gt_objects: int
    total_predictions_at_conf: int
    conf_threshold: float
    iou_threshold: float
    map50: float
    map50_95: float
    weighted_map50: float
    weighted_map50_95: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    micro_precision: float
    micro_recall: float
    micro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    per_class: Dict[str, Dict[str, Any]]
    imbalance_analysis: Dict[str, Any]
    confusion_matrix: np.ndarray
    confusion_labels: List[str]
    pr_curves_50: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)
    per_image_errors: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "split_name": self.split_name,
            "num_images": self.num_images,
            "total_gt_objects": self.total_gt_objects,
            "total_predictions_at_conf": self.total_predictions_at_conf,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "overall": {
                "mAP@50": round(self.map50, 6),
                "mAP@50:95": round(self.map50_95, 6),
                "support_weighted_mAP@50": round(self.weighted_map50, 6),
                "support_weighted_mAP@50:95": round(self.weighted_map50_95, 6),
                "macro_precision": round(self.macro_precision, 6),
                "macro_recall": round(self.macro_recall, 6),
                "macro_f1": round(self.macro_f1, 6),
                "micro_precision": round(self.micro_precision, 6),
                "micro_recall": round(self.micro_recall, 6),
                "micro_f1": round(self.micro_f1, 6),
                "weighted_precision": round(self.weighted_precision, 6),
                "weighted_recall": round(self.weighted_recall, 6),
                "weighted_f1": round(self.weighted_f1, 6),
            },
            "imbalance_analysis": self.imbalance_analysis,
            "per_class": self.per_class,
            "confusion_labels": self.confusion_labels,
            "confusion_matrix": self.confusion_matrix.tolist(),
        }


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute COCO-style 101-point interpolated Average Precision.

    Matches official COCO / pycocotools interpolation: for each of the 101
    recall thresholds r in {0.00, 0.01, ..., 1.00}, take the maximum precision
    achieved at any recall >= r (or 0.0 if no point reaches recall r).
    """
    if recalls.size == 0 or precisions.size == 0:
        return 0.0

    # Right-to-left cumulative max precision envelope
    mpre = np.flip(np.maximum.accumulate(np.flip(precisions.astype(np.float64))))
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    indices = np.searchsorted(recalls, recall_thresholds, side="left")

    interp_prec = np.zeros_like(recall_thresholds, dtype=np.float64)
    valid = indices < mpre.size
    interp_prec[valid] = mpre[indices[valid]]
    return float(np.mean(interp_prec))


def _evaluate_class_at_iou(
    gt_by_image: Dict[str, np.ndarray],
    preds: List[Tuple[str, float, np.ndarray]],
    iou_thresh: float,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute AP, recall curve, and precision curve for a single class at one IoU threshold."""
    total_gt = sum(len(boxes) for boxes in gt_by_image.values())
    if total_gt == 0:
        return 0.0, np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if not preds:
        return 0.0, np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    # Sort all predictions descending by confidence score
    preds_sorted = sorted(preds, key=lambda x: x[1], reverse=True)
    matched_flags: Dict[str, np.ndarray] = {
        img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_by_image.items()
    }

    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, (img_id, _score, pred_box) in enumerate(preds_sorted):
        gt_boxes = gt_by_image.get(img_id)
        if gt_boxes is None or len(gt_boxes) == 0:
            fp[idx] = 1.0
            continue

        ious = compute_iou_matrix(pred_box[None, :], gt_boxes)[0]
        best_gt_idx = int(np.argmax(ious))
        best_iou = float(ious[best_gt_idx])

        if best_iou >= iou_thresh and not matched_flags[img_id][best_gt_idx]:
            tp[idx] = 1.0
            matched_flags[img_id][best_gt_idx] = True
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(1e-12, cum_tp + cum_fp)
    ap = compute_ap(recalls, precisions)
    return ap, recalls, precisions


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def evaluate_detections(
    ground_truths: Sequence[GroundTruthSample],
    predictions: Sequence[PredictionSample],
    split_name: str = "val",
    class_names: Sequence[str] = UATD_CLASSES,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    rare_class_quantile: float = 0.30,
) -> DetectionEvaluationResult:
    """Compute comprehensive object detection metrics and confusion matrix on one split.

    Args:
        ground_truths: Sequence of `GroundTruthSample` for every image in the split.
        predictions: Sequence of `PredictionSample` (ideally collected at a low
            confidence threshold like `0.001` so full PR curves and mAP are accurate).
        split_name: Name of evaluated split (`val`, `test1`, or `test2`).
        class_names: Ordered class names indexed by numerical class ID.
        conf_threshold: Operating confidence threshold for P/R/F1 & confusion matrix.
        iou_threshold: IoU threshold for P/R/F1 & confusion matrix matching.
        rare_class_quantile: Quantile of class support used to partition rare vs frequent classes.
    """
    num_classes = len(class_names)
    pred_map: Dict[str, PredictionSample] = {p.image_id: p for p in predictions}

    # Organize GT and all-confidence predictions per class for AP calculation
    gt_per_class: Dict[int, Dict[str, np.ndarray]] = {cid: {} for cid in range(num_classes)}
    preds_per_class: Dict[int, List[Tuple[str, float, np.ndarray]]] = {cid: [] for cid in range(num_classes)}

    total_gt_objects = 0
    total_preds_at_conf = 0

    # Confusion matrix: rows = GT (0..C-1, C=background), cols = Pred (0..C-1, C=background)
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    tp_per_class = np.zeros(num_classes, dtype=np.int64)
    fp_per_class = np.zeros(num_classes, dtype=np.int64)
    fn_per_class = np.zeros(num_classes, dtype=np.int64)
    support_per_class = np.zeros(num_classes, dtype=np.int64)

    per_image_errors: List[Dict[str, Any]] = []

    for gt in ground_truths:
        gt_boxes = np.asarray(gt.boxes_xyxy, dtype=np.float64).reshape(-1, 4)
        gt_cids = np.asarray(gt.class_ids, dtype=np.int64).reshape(-1)
        total_gt_objects += len(gt_cids)

        for cid in range(num_classes):
            mask = gt_cids == cid
            if np.any(mask):
                gt_per_class[cid][gt.image_id] = gt_boxes[mask]
                support_per_class[cid] += int(np.sum(mask))

        pred = pred_map.get(gt.image_id)
        if pred is not None and len(pred.class_ids) > 0:
            p_boxes = np.asarray(pred.boxes_xyxy, dtype=np.float64).reshape(-1, 4)
            p_scores = np.asarray(pred.scores, dtype=np.float64).reshape(-1)
            p_cids = np.asarray(pred.class_ids, dtype=np.int64).reshape(-1)

            for box, score, cid in zip(p_boxes, p_scores, p_cids):
                if 0 <= cid < num_classes:
                    preds_per_class[int(cid)].append((gt.image_id, float(score), box))

            # Operating threshold filtering for P/R/F1 & confusion matrix
            keep = p_scores >= conf_threshold
            op_boxes = p_boxes[keep]
            op_scores = p_scores[keep]
            op_cids = p_cids[keep]
        else:
            op_boxes = np.zeros((0, 4), dtype=np.float64)
            op_scores = np.zeros((0,), dtype=np.float64)
            op_cids = np.zeros((0,), dtype=np.int64)

        total_preds_at_conf += len(op_cids)

        # Sort operating predictions descending by confidence for greedy matching
        if len(op_scores) > 0:
            order = np.argsort(-op_scores)
            op_boxes = op_boxes[order]
            op_scores = op_scores[order]
            op_cids = op_cids[order]

        # 1) Class-aware matching for per-class TP / FP / FN
        img_tp = 0
        img_fp = 0
        img_fn = 0
        gt_matched_strict = np.zeros(len(gt_cids), dtype=bool)
        if len(gt_boxes) > 0 and len(op_boxes) > 0:
            iou_mat = compute_iou_matrix(op_boxes, gt_boxes)
        else:
            iou_mat = np.zeros((len(op_boxes), len(gt_boxes)), dtype=np.float64)

        for p_idx in range(len(op_cids)):
            pcid = int(op_cids[p_idx])
            if not (0 <= pcid < num_classes):
                continue
            best_gt = -1
            best_iou = iou_threshold
            for g_idx in range(len(gt_cids)):
                if gt_matched_strict[g_idx] or int(gt_cids[g_idx]) != pcid:
                    continue
                if iou_mat[p_idx, g_idx] >= best_iou:
                    best_iou = float(iou_mat[p_idx, g_idx])
                    best_gt = g_idx
            if best_gt >= 0:
                gt_matched_strict[best_gt] = True
                tp_per_class[pcid] += 1
                img_tp += 1
            else:
                fp_per_class[pcid] += 1
                img_fp += 1

        for g_idx, gcid in enumerate(gt_cids):
            if not gt_matched_strict[g_idx] and 0 <= int(gcid) < num_classes:
                fn_per_class[int(gcid)] += 1
                img_fn += 1

        # 2) Class-agnostic IoU matching for Confusion Matrix (captures inter-class confusions!)
        gt_matched_cm = np.zeros(len(gt_cids), dtype=bool)
        pred_matched_cm = np.zeros(len(op_cids), dtype=bool)
        if len(gt_boxes) > 0 and len(op_boxes) > 0:
            # Match highest IoU pairs >= iou_threshold greedily
            pairs: List[Tuple[float, int, int]] = []
            for p_idx in range(len(op_cids)):
                for g_idx in range(len(gt_cids)):
                    val = float(iou_mat[p_idx, g_idx])
                    if val >= iou_threshold:
                        pairs.append((val, p_idx, g_idx))
            pairs.sort(key=lambda x: x[0], reverse=True)
            for _iou_val, p_idx, g_idx in pairs:
                if pred_matched_cm[p_idx] or gt_matched_cm[g_idx]:
                    continue
                pred_matched_cm[p_idx] = True
                gt_matched_cm[g_idx] = True
                gcid = int(gt_cids[g_idx])
                pcid = int(op_cids[p_idx])
                if 0 <= gcid < num_classes and 0 <= pcid < num_classes:
                    cm[gcid, pcid] += 1

        # Unmatched predictions -> background FP (row = num_classes)
        for p_idx, pcid in enumerate(op_cids):
            if not pred_matched_cm[p_idx] and 0 <= int(pcid) < num_classes:
                cm[num_classes, int(pcid)] += 1

        # Unmatched ground truth -> background FN (col = num_classes)
        for g_idx, gcid in enumerate(gt_cids):
            if not gt_matched_cm[g_idx] and 0 <= int(gcid) < num_classes:
                cm[int(gcid), num_classes] += 1

        per_image_errors.append(
            {
                "image_id": gt.image_id,
                "image_path": gt.image_path,
                "gt_count": int(len(gt_cids)),
                "pred_count": int(len(op_cids)),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "total_errors": img_fp + img_fn,
            }
        )

    # Compute per-class AP@50, AP@50:95, Precision, Recall, F1
    per_class_metrics: Dict[str, Dict[str, Any]] = {}
    pr_curves_50: Dict[str, Dict[str, List[float]]] = {}

    present_cids: List[int] = []
    ap50_list: List[float] = []
    ap50_95_list: List[float] = []
    prec_list: List[float] = []
    rec_list: List[float] = []
    f1_list: List[float] = []
    weights_list: List[float] = []

    for cid, cname in enumerate(class_names):
        support = int(support_per_class[cid])
        tp_c = int(tp_per_class[cid])
        fp_c = int(fp_per_class[cid])
        fn_c = int(fn_per_class[cid])

        prec_c = _safe_div(tp_c, tp_c + fp_c)
        rec_c = _safe_div(tp_c, tp_c + fn_c)
        f1_c = _safe_div(2.0 * prec_c * rec_c, prec_c + rec_c)

        aps_by_iou: List[float] = []
        rec_curve_50: np.ndarray = np.zeros((0,), dtype=np.float64)
        prec_curve_50: np.ndarray = np.zeros((0,), dtype=np.float64)

        for iou_t in COCO_IOU_THRESHOLDS:
            ap_val, r_curve, p_curve = _evaluate_class_at_iou(
                gt_by_image=gt_per_class[cid],
                preds=preds_per_class[cid],
                iou_thresh=iou_t,
            )
            aps_by_iou.append(ap_val)
            if abs(iou_t - 0.50) < 1e-6:
                rec_curve_50 = r_curve
                prec_curve_50 = p_curve

        ap50 = float(aps_by_iou[0]) if aps_by_iou else 0.0
        ap50_95 = float(np.mean(aps_by_iou)) if aps_by_iou else 0.0

        per_class_metrics[cname] = {
            "class_id": cid,
            "support": support,
            "support_share": round(_safe_div(support, total_gt_objects), 6),
            "tp": tp_c,
            "fp": fp_c,
            "fn": fn_c,
            "precision": round(prec_c, 6),
            "recall": round(rec_c, 6),
            "f1": round(f1_c, 6),
            "ap50": round(ap50, 6),
            "ap50_95": round(ap50_95, 6),
        }

        # Subsample PR curve for compact serialization while keeping shape exact
        if rec_curve_50.size > 0:
            grid = np.linspace(0.0, 1.0, 101)
            mrec = np.concatenate(([0.0], rec_curve_50, [1.0]))
            mpre = np.concatenate(([1.0], prec_curve_50, [0.0]))
            mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
            interp_p = np.interp(grid, mrec, mpre)
            pr_curves_50[cname] = {
                "recall": [round(float(x), 4) for x in grid],
                "precision": [round(float(x), 4) for x in interp_p],
            }

        if support > 0:
            present_cids.append(cid)
            ap50_list.append(ap50)
            ap50_95_list.append(ap50_95)
            prec_list.append(prec_c)
            rec_list.append(rec_c)
            f1_list.append(f1_c)
            weights_list.append(float(support))

    # Macro (unweighted across present classes — treats rare classes equally!)
    map50 = float(np.mean(ap50_list)) if ap50_list else 0.0
    map50_95 = float(np.mean(ap50_95_list)) if ap50_95_list else 0.0
    macro_precision = float(np.mean(prec_list)) if prec_list else 0.0
    macro_recall = float(np.mean(rec_list)) if rec_list else 0.0
    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0

    # Support-weighted aggregates
    total_weight = sum(weights_list)
    if total_weight > 0:
        w_arr = np.asarray(weights_list, dtype=np.float64) / total_weight
        weighted_map50 = float(np.sum(w_arr * np.asarray(ap50_list)))
        weighted_map50_95 = float(np.sum(w_arr * np.asarray(ap50_95_list)))
        weighted_precision = float(np.sum(w_arr * np.asarray(prec_list)))
        weighted_recall = float(np.sum(w_arr * np.asarray(rec_list)))
        weighted_f1 = float(np.sum(w_arr * np.asarray(f1_list)))
    else:
        weighted_map50 = weighted_map50_95 = 0.0
        weighted_precision = weighted_recall = weighted_f1 = 0.0

    # Micro aggregates across all instances
    total_tp = int(np.sum(tp_per_class))
    total_fp = int(np.sum(fp_per_class))
    total_fn = int(np.sum(fn_per_class))
    micro_precision = _safe_div(total_tp, total_tp + total_fp)
    micro_recall = _safe_div(total_tp, total_tp + total_fn)
    micro_f1 = _safe_div(2.0 * micro_precision * micro_recall, micro_precision + micro_recall)

    # Class-imbalance analysis: compare rare vs frequent classes
    present_supports = [int(support_per_class[cid]) for cid in present_cids]
    imbalance_analysis: Dict[str, Any] = {
        "present_classes": len(present_cids),
        "absent_classes": [class_names[cid] for cid in range(num_classes) if support_per_class[cid] == 0],
        "support_imbalance_ratio": (
            round(max(present_supports) / float(min(present_supports)), 3) if present_supports else None
        ),
        "macro_vs_weighted_map50_gap": round(weighted_map50 - map50, 6),
        "macro_vs_micro_f1_gap": round(micro_f1 - macro_f1, 6),
    }

    if len(present_cids) >= 2:
        cutoff = float(np.quantile(present_supports, rare_class_quantile))
        rare_names = [class_names[cid] for cid in present_cids if support_per_class[cid] <= cutoff]
        freq_names = [class_names[cid] for cid in present_cids if support_per_class[cid] > cutoff]
        if not freq_names:
            rare_names = [class_names[present_cids[int(np.argmin(present_supports))]]]
            freq_names = [class_names[cid] for cid in present_cids if class_names[cid] not in rare_names]

        rare_ap50 = float(np.mean([per_class_metrics[n]["ap50"] for n in rare_names]))
        freq_ap50 = float(np.mean([per_class_metrics[n]["ap50"] for n in freq_names]))
        rare_f1 = float(np.mean([per_class_metrics[n]["f1"] for n in rare_names]))
        freq_f1 = float(np.mean([per_class_metrics[n]["f1"] for n in freq_names]))

        imbalance_analysis.update(
            {
                "rare_class_support_cutoff": cutoff,
                "rare_classes": rare_names,
                "frequent_classes": freq_names,
                "rare_mean_ap50": round(rare_ap50, 6),
                "frequent_mean_ap50": round(freq_ap50, 6),
                "ap50_imbalance_gap": round(freq_ap50 - rare_ap50, 6),
                "rare_mean_f1": round(rare_f1, 6),
                "frequent_mean_f1": round(freq_f1, 6),
                "f1_imbalance_gap": round(freq_f1 - rare_f1, 6),
            }
        )

    return DetectionEvaluationResult(
        split_name=split_name,
        num_images=len(ground_truths),
        total_gt_objects=total_gt_objects,
        total_predictions_at_conf=total_preds_at_conf,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        map50=map50,
        map50_95=map50_95,
        weighted_map50=weighted_map50,
        weighted_map50_95=weighted_map50_95,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        micro_precision=micro_precision,
        micro_recall=micro_recall,
        micro_f1=micro_f1,
        weighted_precision=weighted_precision,
        weighted_recall=weighted_recall,
        weighted_f1=weighted_f1,
        per_class=per_class_metrics,
        imbalance_analysis=imbalance_analysis,
        confusion_matrix=cm,
        confusion_labels=list(class_names) + ["background"],
        pr_curves_50=pr_curves_50,
        per_image_errors=per_image_errors,
    )
