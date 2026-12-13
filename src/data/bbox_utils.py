"""Bounding-box validation, format conversion (VOC <-> YOLO), and IoU utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from src.config.constants import BBOX_AREA_MEDIUM_MAX, BBOX_AREA_SMALL_MAX


@dataclass
class BBoxValidationIssue:
    """Structured description of a single bounding-box validation problem."""

    code: str
    severity: str  # "error" or "warning"
    message: str


def validate_bbox_xyxy(
    xmin: Optional[float],
    ymin: Optional[float],
    xmax: Optional[float],
    ymax: Optional[float],
    img_width: int,
    img_height: int,
    min_box_side: float = 1.0,
) -> List[BBoxValidationIssue]:
    """Validate an `[xmin, ymin, xmax, ymax]` bounding box against image dimensions.

    Detects:
        - Missing or non-finite coordinates
        - Non-positive image dimensions
        - Inverted or zero-width/zero-height boxes (`xmin >= xmax`, `ymin >= ymax`)
        - Out-of-bounds coordinates (`< 0` or `> img_width` / `> img_height`)
        - Degenerate/tiny boxes smaller than `min_box_side`
    """
    issues: List[BBoxValidationIssue] = []

    if img_width <= 0 or img_height <= 0:
        issues.append(
            BBoxValidationIssue(
                code="invalid_image_dimensions",
                severity="error",
                message=f"Image dimensions must be positive, got ({img_width}, {img_height})",
            )
        )
        return issues

    coords = (xmin, ymin, xmax, ymax)
    if any(v is None or not math.isfinite(v) for v in coords):
        issues.append(
            BBoxValidationIssue(
                code="non_finite_coordinates",
                severity="error",
                message=f"Bounding box has missing or non-finite coordinates: {coords}",
            )
        )
        return issues

    assert xmin is not None and ymin is not None and xmax is not None and ymax is not None

    if xmin < 0 or ymin < 0:
        issues.append(
            BBoxValidationIssue(
                code="negative_coordinates",
                severity="error",
                message=f"Coordinates below 0: xmin={xmin}, ymin={ymin}",
            )
        )
    if xmax > img_width or ymax > img_height:
        issues.append(
            BBoxValidationIssue(
                code="exceeds_image_bounds",
                severity="error",
                message=f"Coordinates exceed image size ({img_width}x{img_height}): xmax={xmax}, ymax={ymax}",
            )
        )

    if xmin >= xmax:
        issues.append(
            BBoxValidationIssue(
                code="inverted_or_zero_width",
                severity="error",
                message=f"xmin ({xmin}) >= xmax ({xmax})",
            )
        )
    if ymin >= ymax:
        issues.append(
            BBoxValidationIssue(
                code="inverted_or_zero_height",
                severity="error",
                message=f"ymin ({ymin}) >= ymax ({ymax})",
            )
        )

    if xmin < xmax and ymin < ymax:
        w = xmax - xmin
        h = ymax - ymin
        if w < min_box_side or h < min_box_side:
            issues.append(
                BBoxValidationIssue(
                    code="tiny_bbox",
                    severity="warning",
                    message=f"Bounding box side below {min_box_side}px: w={w:.2f}, h={h:.2f}",
                )
            )

    return issues


def clamp_bbox_xyxy(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_width: int,
    img_height: int,
) -> Tuple[float, float, float, float]:
    """Clamp an `[xmin, ymin, xmax, ymax]` box to `[0, img_width] x [0, img_height]`."""
    c_xmin = max(0.0, min(float(img_width), float(xmin)))
    c_ymin = max(0.0, min(float(img_height), float(ymin)))
    c_xmax = max(0.0, min(float(img_width), float(xmax)))
    c_ymax = max(0.0, min(float(img_height), float(ymax)))
    return c_xmin, c_ymin, c_xmax, c_ymax


def xyxy_to_yolo(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_width: int,
    img_height: int,
) -> Tuple[float, float, float, float]:
    """Convert absolute `[xmin, ymin, xmax, ymax]` to normalized YOLO `(xc, yc, w, h)`.

    Raises ValueError if coordinates or resulting normalized box are invalid.
    """
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: ({img_width}, {img_height})")
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Invalid box coordinates: ({xmin}, {ymin}, {xmax}, {ymax})")

    box_w = xmax - xmin
    box_h = ymax - ymin
    x_center = (xmin + xmax) / 2.0
    y_center = (ymin + ymax) / 2.0

    norm_xc = x_center / float(img_width)
    norm_yc = y_center / float(img_height)
    norm_w = box_w / float(img_width)
    norm_h = box_h / float(img_height)

    if not (0.0 <= norm_xc <= 1.0 and 0.0 <= norm_yc <= 1.0 and 0.0 < norm_w <= 1.0 and 0.0 < norm_h <= 1.0):
        raise ValueError(
            f"Normalized YOLO coordinates out of [0, 1] bounds: "
            f"xc={norm_xc:.6f}, yc={norm_yc:.6f}, w={norm_w:.6f}, h={norm_h:.6f}"
        )
    return norm_xc, norm_yc, norm_w, norm_h


def yolo_to_xyxy(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    img_width: int,
    img_height: int,
) -> Tuple[float, float, float, float]:
    """Convert normalized YOLO `(xc, yc, w, h)` to pixel `[xmin, ymin, xmax, ymax]`."""
    xc_px = x_center * img_width
    yc_px = y_center * img_height
    w_px = width * img_width
    h_px = height * img_height
    return (
        xc_px - w_px / 2.0,
        yc_px - h_px / 2.0,
        xc_px + w_px / 2.0,
        yc_px + h_px / 2.0,
    )


def scale_category(area_px: float) -> str:
    """Categorize bounding-box pixel area using COCO scale thresholds."""
    if area_px < BBOX_AREA_SMALL_MAX:
        return "small"
    if area_px < BBOX_AREA_MEDIUM_MAX:
        return "medium"
    return "large"


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two `[N, 4]` and `[M, 4]` xyxy box arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union_area = area_a[:, None] + area_b[None, :] - inter_area

    return np.where(union_area > 0.0, inter_area / union_area, 0.0)
