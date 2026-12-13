"""Dataset parsing, bounding-box math, stratified splitting, and YOLO dataset loading."""

from src.data.bbox_utils import (
    BBoxValidationIssue,
    clamp_bbox_xyxy,
    compute_iou_matrix,
    scale_category,
    validate_bbox_xyxy,
    xyxy_to_yolo,
    yolo_to_xyxy,
)
from src.data.dataset import (
    UATDSonarDataset,
    build_yolo_dataset_yamls,
    load_yolo_labels,
    verify_yolo_dataset_integrity,
)
from src.data.splitter import SplitAssignment, stratified_train_val_split
from src.data.xml_parser import (
    SonarMetadata,
    UATDAnnotation,
    UATDObject,
    XMLParseResult,
    parse_uatd_xml,
)

__all__ = [
    "BBoxValidationIssue",
    "SonarMetadata",
    "SplitAssignment",
    "UATDAnnotation",
    "UATDObject",
    "UATDSonarDataset",
    "XMLParseResult",
    "build_yolo_dataset_yamls",
    "clamp_bbox_xyxy",
    "compute_iou_matrix",
    "load_yolo_labels",
    "parse_uatd_xml",
    "scale_category",
    "stratified_train_val_split",
    "validate_bbox_xyxy",
    "verify_yolo_dataset_integrity",
    "xyxy_to_yolo",
    "yolo_to_xyxy",
]
