#!/usr/bin/env python3
"""Convert Official UATD XML Annotations to YOLO Detection Format.

Key Guarantees:
    - Respects official UATD splits:
        * `UATD_Training` -> deterministically stratified into `train` and `val`
          (exclusively from `UATD_Training`).
        * `UATD_Test_1` -> `test1` (strictly isolated).
        * `UATD_Test_2` -> `test2` (strictly isolated).
    - Maps all 10 UATD classes to canonical numerical IDs (`src.config.constants`).
    - Normalizes bounding boxes against actual image dimensions and checks XML size mismatches.
    - NEVER silently discards invalid bounding boxes, missing files, or unrecognized classes:
      every anomaly is explicitly recorded in `conversion_issues.csv` and `conversion_summary.json`.
    - Handles empty (0-object background) annotations explicitly as empty `.txt` files.
    - Generates YOLO dataset YAML files (`uatd_dataset.yaml`, `uatd_test1.yaml`, `uatd_test2.yaml`).

Usage (run manually in Google Colab or locally):
    python scripts/convert_annotations.py --env colab --val-ratio 0.15 --seed 42
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.constants import CLASS_NAME_TO_ID, ID_TO_CLASS_NAME, UATD_CLASSES
from src.config.paths import PathConfig, load_path_config
from src.data.bbox_utils import clamp_bbox_xyxy, validate_bbox_xyxy, xyxy_to_yolo
from src.data.dataset import build_yolo_dataset_yamls
from src.data.splitter import ImageSplitItem, stratified_train_val_split
from src.data.xml_parser import parse_uatd_xml
from src.utils.io_utils import ensure_dir, write_csv, write_json
from src.utils.logging_utils import close_file_handlers, get_logger


@dataclass
class ConversionConfig:
    """Configuration options for XML -> YOLO conversion."""

    val_ratio: float = 0.15
    seed: int = 42
    stratify_by_frequency: bool = True
    # Policy for invalid bounding boxes:
    #   - "clamp_and_log": clamp minor out-of-bounds coords and explicitly log; quarantine non-recoverable images
    #   - "quarantine": never alter coordinates; quarantine any image with an invalid box
    #   - "strict": raise an error after writing full diagnostic reports if any invalid box/class exists
    bbox_policy: str = "clamp_and_log"
    fail_on_unrecognized_class: bool = True
    link_mode: str = "symlink"  # "symlink", "hardlink", or "copy"
    min_box_side: float = 1.0
    overwrite_output: bool = False
    update_repo_yaml: bool = False


@dataclass
class PreparedSample:
    """Validated image + converted YOLO labels ready to be materialized into a split."""

    official_split: str
    stem: str
    image_path: Path
    xml_path: Path
    width: int
    height: int
    sonar_frequency: Optional[str]
    yolo_lines: List[str]
    class_ids: Tuple[int, ...]
    is_empty_background: bool


def _place_image(src: Path, dst: Path, mode: str) -> str:
    """Place an image into YOLO `images/<split>/` via symlink, hardlink, or copy."""
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    if mode == "symlink":
        try:
            os.symlink(src.resolve(), dst)
            return "symlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy_fallback"
    if mode == "hardlink":
        try:
            os.link(src.resolve(), dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy_fallback"
    shutil.copy2(src, dst)
    return "copy"


def _index_files(directory: Path, extensions: Tuple[str, ...]) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    if not directory.exists():
        return mapping
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            mapping[path.stem] = path
    return mapping


def _process_official_split(
    split_key: str,
    path_cfg: PathConfig,
    conv_cfg: ConversionConfig,
    issue_rows: List[Dict[str, Any]],
    counters: Counter[str],
) -> Tuple[List[PreparedSample], List[Dict[str, Any]]]:
    """Parse and validate all samples in one official UATD split."""
    img_dir = path_cfg.split_images_dir(split_key)
    ann_dir = path_cfg.split_annotations_dir(split_key)

    if not img_dir.exists():
        raise FileNotFoundError(f"Official split images directory not found: {img_dir}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Official split annotations directory not found: {ann_dir}")

    img_map = _index_files(img_dir, path_cfg.image_extensions)
    ann_map = _index_files(ann_dir, (path_cfg.annotation_extension,))

    all_stems = sorted(set(img_map.keys()) | set(ann_map.keys()))
    prepared: List[PreparedSample] = []
    quarantined: List[Dict[str, Any]] = []

    for stem in tqdm(all_stems, desc=f"Convert {split_key}", unit="file"):
        img_path = img_map.get(stem)
        xml_path = ann_map.get(stem)

        if img_path is not None and xml_path is None:
            counters["missing_annotations"] += 1
            issue_rows.append(
                {
                    "official_split": split_key,
                    "stem": stem,
                    "object_index": "",
                    "issue_type": "missing_annotation",
                    "action": "excluded_explicitly",
                    "detail": f"Image {img_path.name} has no corresponding XML annotation.",
                }
            )
            quarantined.append({"official_split": split_key, "stem": stem, "reason": "missing_annotation"})
            continue

        if xml_path is not None and img_path is None:
            counters["missing_images"] += 1
            issue_rows.append(
                {
                    "official_split": split_key,
                    "stem": stem,
                    "object_index": "",
                    "issue_type": "missing_image",
                    "action": "excluded_explicitly",
                    "detail": f"Annotation {xml_path.name} has no corresponding image.",
                }
            )
            quarantined.append({"official_split": split_key, "stem": stem, "reason": "missing_image"})
            continue

        assert img_path is not None and xml_path is not None

        # Verify actual image dimensions (also detects unreadable/corrupted images)
        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size
            if img_w <= 0 or img_h <= 0:
                raise ValueError(f"Non-positive image size ({img_w}, {img_h})")
        except Exception as exc:
            counters["corrupted_images"] += 1
            issue_rows.append(
                {
                    "official_split": split_key,
                    "stem": stem,
                    "object_index": "",
                    "issue_type": "corrupted_image",
                    "action": "quarantined",
                    "detail": f"Failed opening {img_path.name}: {exc}",
                }
            )
            quarantined.append({"official_split": split_key, "stem": stem, "reason": f"corrupted_image: {exc}"})
            continue

        parsed = parse_uatd_xml(xml_path)
        if not parsed.ok or parsed.annotation is None:
            counters["xml_parse_errors"] += 1
            issue_rows.append(
                {
                    "official_split": split_key,
                    "stem": stem,
                    "object_index": "",
                    "issue_type": "xml_parse_error",
                    "action": "quarantined",
                    "detail": parsed.error or "Unknown XML parse error",
                }
            )
            quarantined.append({"official_split": split_key, "stem": stem, "reason": f"xml_parse_error: {parsed.error}"})
            continue

        ann = parsed.annotation
        if ann.width != img_w or ann.height != img_h:
            counters["xml_size_mismatches"] += 1
            issue_rows.append(
                {
                    "official_split": split_key,
                    "stem": stem,
                    "object_index": "",
                    "issue_type": "xml_image_size_mismatch",
                    "action": "used_actual_image_dimensions",
                    "detail": f"XML=({ann.width}x{ann.height}) vs actual=({img_w}x{img_h}); normalizing with actual size.",
                }
            )

        yolo_lines: List[str] = []
        class_ids: List[int] = []
        sample_quarantine_reasons: List[str] = []

        if len(ann.objects) == 0:
            counters["empty_annotations"] += 1
            issue_rows.append(
                {
                    "official_split": split_key,
                    "stem": stem,
                    "object_index": "",
                    "issue_type": "empty_annotation",
                    "action": "written_as_background_empty_txt",
                    "detail": "Valid XML contains 0 objects; converted to empty YOLO label file.",
                }
            )

        for obj in ann.objects:
            counters["raw_objects"] += 1

            # 1. Check unrecognized class name
            if obj.name not in CLASS_NAME_TO_ID:
                counters["unrecognized_classes"] += 1
                msg = f"Unrecognized class '{obj.name}' (raw='{obj.raw_name}')"
                issue_rows.append(
                    {
                        "official_split": split_key,
                        "stem": stem,
                        "object_index": obj.object_index,
                        "issue_type": "unrecognized_class",
                        "action": "quarantined",
                        "detail": msg,
                    }
                )
                sample_quarantine_reasons.append(msg)
                continue

            class_id = CLASS_NAME_TO_ID[obj.name]

            # 2. Check XML coordinate parse errors
            if obj.parse_errors or not obj.has_numeric_box:
                counters["invalid_bboxes"] += 1
                msg = f"Unparseable bbox: {'; '.join(obj.parse_errors)}"
                issue_rows.append(
                    {
                        "official_split": split_key,
                        "stem": stem,
                        "object_index": obj.object_index,
                        "issue_type": "invalid_bbox_parse",
                        "action": "quarantined",
                        "detail": msg,
                    }
                )
                sample_quarantine_reasons.append(msg)
                continue

            assert obj.xmin is not None and obj.ymin is not None and obj.xmax is not None and obj.ymax is not None
            xmin, ymin, xmax, ymax = obj.xmin, obj.ymin, obj.xmax, obj.ymax

            # 3. Validate coordinate geometry & bounds
            box_issues = validate_bbox_xyxy(
                xmin,
                ymin,
                xmax,
                ymax,
                img_w,
                img_h,
                min_box_side=conv_cfg.min_box_side,
            )
            error_issues = [bi for bi in box_issues if bi.severity == "error"]
            warning_issues = [bi for bi in box_issues if bi.severity == "warning"]

            for wi in warning_issues:
                counters["bbox_warnings"] += 1
                issue_rows.append(
                    {
                        "official_split": split_key,
                        "stem": stem,
                        "object_index": obj.object_index,
                        "issue_type": f"warning_{wi.code}",
                        "action": "kept_with_warning",
                        "detail": wi.message,
                    }
                )

            if error_issues:
                codes = {ei.code for ei in error_issues}
                only_oob = codes.issubset({"negative_coordinates", "exceeds_image_bounds"})

                if conv_cfg.bbox_policy == "clamp_and_log" and only_oob:
                    c_xmin, c_ymin, c_xmax, c_ymax = clamp_bbox_xyxy(xmin, ymin, xmax, ymax, img_w, img_h)
                    recheck = [
                        bi
                        for bi in validate_bbox_xyxy(
                            c_xmin, c_ymin, c_xmax, c_ymax, img_w, img_h, min_box_side=conv_cfg.min_box_side
                        )
                        if bi.severity == "error"
                    ]
                    if not recheck:
                        counters["clamped_bboxes"] += 1
                        issue_rows.append(
                            {
                                "official_split": split_key,
                                "stem": stem,
                                "object_index": obj.object_index,
                                "issue_type": "out_of_bounds_bbox",
                                "action": "clamped_to_image_bounds",
                                "detail": (
                                    f"Clamped ({xmin},{ymin},{xmax},{ymax}) -> "
                                    f"({c_xmin},{c_ymin},{c_xmax},{c_ymax}) for {img_w}x{img_h}"
                                ),
                            }
                        )
                        xmin, ymin, xmax, ymax = c_xmin, c_ymin, c_xmax, c_ymax
                    else:
                        counters["invalid_bboxes"] += 1
                        msg = f"Out-of-bounds box collapsed after clamping: ({xmin},{ymin},{xmax},{ymax})"
                        issue_rows.append(
                            {
                                "official_split": split_key,
                                "stem": stem,
                                "object_index": obj.object_index,
                                "issue_type": "invalid_bbox_unrecoverable",
                                "action": "quarantined",
                                "detail": msg,
                            }
                        )
                        sample_quarantine_reasons.append(msg)
                        continue
                else:
                    counters["invalid_bboxes"] += 1
                    msg = "; ".join(ei.message for ei in error_issues)
                    issue_rows.append(
                        {
                            "official_split": split_key,
                            "stem": stem,
                            "object_index": obj.object_index,
                            "issue_type": "invalid_bbox",
                            "action": "quarantined" if conv_cfg.bbox_policy != "strict" else "strict_failure",
                            "detail": msg,
                        }
                    )
                    sample_quarantine_reasons.append(msg)
                    continue

            # 4. Convert to normalized YOLO coordinates
            xc, yc, bw, bh = xyxy_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
            yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            class_ids.append(class_id)
            counters["converted_objects"] += 1

        if sample_quarantine_reasons:
            counters["quarantined_samples"] += 1
            quarantined.append(
                {
                    "official_split": split_key,
                    "stem": stem,
                    "reason": " | ".join(sample_quarantine_reasons),
                }
            )
            continue

        prepared.append(
            PreparedSample(
                official_split=split_key,
                stem=stem,
                image_path=img_path,
                xml_path=xml_path,
                width=img_w,
                height=img_h,
                sonar_frequency=ann.sonar.frequency,
                yolo_lines=yolo_lines,
                class_ids=tuple(class_ids),
                is_empty_background=(len(yolo_lines) == 0),
            )
        )

    return prepared, quarantined


def _format_conversion_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# UATD XML-to-YOLO Annotation Conversion Summary",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Environment**: `{summary['environment']}`",
        f"- **Raw Dataset Root**: `{summary['extracted_dataset_dir']}`",
        f"- **YOLO Output Root**: `{summary['yolo_dataset_dir']}`",
        f"- **BBox Policy**: `{summary['config']['bbox_policy']}`",
        f"- **Validation Ratio (from UATD_Training only)**: `{summary['config']['val_ratio']}` (actual: `{summary['split_info']['val_ratio_actual']:.4f}`)",
        f"- **Random Seed**: `{summary['config']['seed']}`",
        "",
        "## 1. Split Counts (Strict Official Split Separation)",
        "",
        "| Target Split | Source Official Split | Images | Background (0-obj) | Converted Boxes |",
        "|---|---|---:|---:|---:|",
    ]
    for target_split, info in summary["target_splits"].items():
        lines.append(
            f"| `{target_split}` | `{info['source_official_split']}` | {info['images']} | "
            f"{info['empty_background_images']} | {info['boxes']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Class Distribution Across Target Splits",
            "",
            "| ID | Class Name | train | val | test1 | test2 |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for cid, name in ID_TO_CLASS_NAME.items():
        tr = summary["class_counts_by_split"].get("train", {}).get(name, 0)
        va = summary["class_counts_by_split"].get("val", {}).get(name, 0)
        t1 = summary["class_counts_by_split"].get("test1", {}).get(name, 0)
        t2 = summary["class_counts_by_split"].get("test2", {}).get(name, 0)
        lines.append(f"| {cid} | `{name}` | {tr} | {va} | {t1} | {t2} |")

    lines.extend(
        [
            "",
            "## 3. Explicit Anomaly & Quality Accounting",
            "",
        ]
    )
    for key, val in sorted(summary["counters"].items()):
        lines.append(f"- **{key}**: `{val}`")

    lines.extend(
        [
            "",
            "## 4. Generated YOLO Dataset Configuration Files",
            "",
        ]
    )
    for k, v in summary["generated_yamls"].items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    return "\n".join(lines)


def run_annotation_conversion(
    path_cfg: PathConfig,
    conv_cfg: ConversionConfig,
    report_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Convert UATD XML annotations into YOLO format and write full conversion reports."""
    out_report_dir = ensure_dir(report_dir or path_cfg.conversion_dir)
    logger = get_logger("uatd.convert_annotations", log_file=out_report_dir / "convert_annotations.log")

    if conv_cfg.bbox_policy not in {"clamp_and_log", "quarantine", "strict"}:
        raise ValueError(f"Unsupported bbox_policy '{conv_cfg.bbox_policy}'")
    if conv_cfg.link_mode not in {"symlink", "hardlink", "copy"}:
        raise ValueError(f"Unsupported link_mode '{conv_cfg.link_mode}'")

    yolo_root = path_cfg.yolo_dataset_dir
    if yolo_root.exists() and any(yolo_root.iterdir()):
        if conv_cfg.overwrite_output:
            logger.warning("Overwriting existing YOLO dataset directory: %s", yolo_root)
            shutil.rmtree(yolo_root)
        else:
            logger.info("Writing into existing YOLO dataset directory: %s (use --overwrite to clean first)", yolo_root)

    issue_rows: List[Dict[str, Any]] = []
    quarantined_rows: List[Dict[str, Any]] = []
    counters: Counter[str] = Counter()

    prepared_by_official: Dict[str, List[PreparedSample]] = {}
    for official_key in ("train", "test1", "test2"):
        samples, q_rows = _process_official_split(
            split_key=official_key,
            path_cfg=path_cfg,
            conv_cfg=conv_cfg,
            issue_rows=issue_rows,
            counters=counters,
        )
        prepared_by_official[official_key] = samples
        quarantined_rows.extend(q_rows)

    # Always write diagnostic CSVs BEFORE any strict policy check raises
    write_csv(
        issue_rows,
        out_report_dir / "conversion_issues.csv",
        fieldnames=["official_split", "stem", "object_index", "issue_type", "action", "detail"],
    )
    write_csv(
        quarantined_rows,
        out_report_dir / "quarantined_samples.csv",
        fieldnames=["official_split", "stem", "reason"],
    )

    if conv_cfg.fail_on_unrecognized_class and counters["unrecognized_classes"] > 0:
        raise ValueError(
            f"Conversion halted: detected {counters['unrecognized_classes']} unrecognized class label(s). "
            f"Inspect {out_report_dir / 'conversion_issues.csv'} before proceeding."
        )

    if conv_cfg.bbox_policy == "strict" and (
        counters["invalid_bboxes"] > 0
        or counters["xml_parse_errors"] > 0
        or counters["corrupted_images"] > 0
        or counters["missing_annotations"] > 0
        or counters["missing_images"] > 0
    ):
        raise ValueError(
            f"Strict conversion halted due to dataset anomalies ({dict(counters)}). "
            f"Inspect {out_report_dir / 'conversion_issues.csv'}."
        )

    # Stratified train/val split derived EXCLUSIVELY from UATD_Training
    train_pool = prepared_by_official["train"]
    split_items = [
        ImageSplitItem(
            image_id=sample.stem,
            class_ids=sample.class_ids,
            frequency=sample.sonar_frequency,
        )
        for sample in train_pool
    ]
    split_assignment = stratified_train_val_split(
        items=split_items,
        val_ratio=conv_cfg.val_ratio,
        seed=conv_cfg.seed,
        stratify_by_frequency=conv_cfg.stratify_by_frequency,
    )
    val_id_set = set(split_assignment.val_ids)

    target_buckets: Dict[str, Tuple[str, List[PreparedSample]]] = {
        "train": ("UATD_Training", [s for s in train_pool if s.stem not in val_id_set]),
        "val": ("UATD_Training", [s for s in train_pool if s.stem in val_id_set]),
        "test1": ("UATD_Test_1", prepared_by_official["test1"]),
        "test2": ("UATD_Test_2", prepared_by_official["test2"]),
    }

    manifest_rows: List[Dict[str, Any]] = []
    target_split_stats: Dict[str, Dict[str, Any]] = {}
    class_counts_by_split: Dict[str, Dict[str, int]] = {}
    placement_modes: Counter[str] = Counter()

    for target_split, (source_official, samples) in target_buckets.items():
        img_out_dir = ensure_dir(yolo_root / "images" / target_split)
        lbl_out_dir = ensure_dir(yolo_root / "labels" / target_split)
        cls_counter: Counter[int] = Counter()
        empty_count = 0

        for sample in tqdm(samples, desc=f"Materialize {target_split}", unit="img"):
            dst_img = img_out_dir / sample.image_path.name
            dst_lbl = lbl_out_dir / f"{sample.stem}.txt"

            used_mode = _place_image(sample.image_path, dst_img, conv_cfg.link_mode)
            placement_modes[used_mode] += 1

            label_content = "\n".join(sample.yolo_lines)
            if label_content:
                label_content += "\n"
            dst_lbl.write_text(label_content, encoding="utf-8")

            cls_counter.update(sample.class_ids)
            if sample.is_empty_background:
                empty_count += 1

            manifest_rows.append(
                {
                    "target_split": target_split,
                    "source_official_split": source_official,
                    "stem": sample.stem,
                    "image_file": sample.image_path.name,
                    "width": sample.width,
                    "height": sample.height,
                    "sonar_frequency": sample.sonar_frequency or "",
                    "num_objects": len(sample.class_ids),
                    "classes": ",".join(ID_TO_CLASS_NAME[cid] for cid in sample.class_ids),
                }
            )

        target_split_stats[target_split] = {
            "source_official_split": source_official,
            "images": len(samples),
            "empty_background_images": empty_count,
            "boxes": int(sum(cls_counter.values())),
        }
        class_counts_by_split[target_split] = {
            ID_TO_CLASS_NAME[cid]: int(cls_counter.get(cid, 0)) for cid in range(len(UATD_CLASSES))
        }

    # Build YOLO YAML files (main + separate test1/test2 YAMLs)
    repo_yaml_target = (path_cfg.repo_root / "configs" / "uatd_dataset.yaml") if conv_cfg.update_repo_yaml else None
    generated_yamls = build_yolo_dataset_yamls(
        yolo_dataset_dir=yolo_root,
        class_names=UATD_CLASSES,
        sync_repo_config_path=repo_yaml_target,
    )

    write_csv(
        manifest_rows,
        out_report_dir / "split_manifest.csv",
        fieldnames=[
            "target_split",
            "source_official_split",
            "stem",
            "image_file",
            "width",
            "height",
            "sonar_frequency",
            "num_objects",
            "classes",
        ],
    )

    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": path_cfg.environment,
        "extracted_dataset_dir": str(path_cfg.extracted_dataset_dir),
        "yolo_dataset_dir": str(yolo_root),
        "class_mapping": {name: cid for name, cid in CLASS_NAME_TO_ID.items()},
        "config": {
            "val_ratio": conv_cfg.val_ratio,
            "seed": conv_cfg.seed,
            "stratify_by_frequency": conv_cfg.stratify_by_frequency,
            "bbox_policy": conv_cfg.bbox_policy,
            "fail_on_unrecognized_class": conv_cfg.fail_on_unrecognized_class,
            "link_mode": conv_cfg.link_mode,
        },
        "split_info": {
            "val_ratio_requested": split_assignment.val_ratio_requested,
            "val_ratio_actual": split_assignment.val_ratio_actual,
            "train_count": len(split_assignment.train_ids),
            "val_count": len(split_assignment.val_ids),
        },
        "target_splits": target_split_stats,
        "class_counts_by_split": class_counts_by_split,
        "counters": {k: int(v) for k, v in counters.items()},
        "image_placement_modes": dict(placement_modes),
        "generated_yamls": {k: str(v) for k, v in generated_yamls.items()},
    }

    write_json(summary, out_report_dir / "conversion_summary.json")
    (out_report_dir / "conversion_summary.md").write_text(
        _format_conversion_markdown(summary), encoding="utf-8"
    )

    logger.info("Annotation conversion complete! Summary written to %s", out_report_dir / "conversion_summary.md")
    close_file_handlers(logger)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert UATD XML annotations to YOLO format.")
    parser.add_argument("--env", choices=["colab", "local"], default=None, help="Path profile override.")
    parser.add_argument("--paths-config", type=Path, default=None, help="Custom paths.yaml file.")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Override extracted UATD dataset directory.")
    parser.add_argument("--yolo-dir", type=Path, default=None, help="Override output YOLO dataset directory.")
    parser.add_argument("--report-dir", type=Path, default=None, help="Override conversion summary output directory.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation fraction carved from UATD_Training.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic train/val split.")
    parser.add_argument(
        "--bbox-policy",
        choices=["clamp_and_log", "quarantine", "strict"],
        default="clamp_and_log",
        help="How to handle invalid bounding boxes (never silently discarded).",
    )
    parser.add_argument(
        "--allow-unrecognized-classes",
        action="store_true",
        help="Quarantine unrecognized classes instead of halting conversion.",
    )
    parser.add_argument(
        "--link-mode",
        choices=["symlink", "hardlink", "copy"],
        default="symlink",
        help="How to place images into YOLO split directories.",
    )
    parser.add_argument("--no-freq-stratify", action="store_true", help="Disable sonar frequency stratification.")
    parser.add_argument("--overwrite", action="store_true", help="Clean existing YOLO output directory before converting.")
    parser.add_argument(
        "--update-repo-yaml",
        action="store_true",
        help="Also overwrite configs/uatd_dataset.yaml with the generated paths.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    overrides = {
        "extracted_dataset_dir": args.dataset_dir,
        "yolo_dataset_dir": args.yolo_dir,
        "conversion_dir": args.report_dir,
    }
    path_cfg = load_path_config(config_path=args.paths_config, env=args.env, overrides=overrides)
    conv_cfg = ConversionConfig(
        val_ratio=args.val_ratio,
        seed=args.seed,
        stratify_by_frequency=not args.no_freq_stratify,
        bbox_policy=args.bbox_policy,
        fail_on_unrecognized_class=not args.allow_unrecognized_classes,
        link_mode=args.link_mode,
        overwrite_output=args.overwrite,
        update_repo_yaml=args.update_repo_yaml,
    )
    run_annotation_conversion(path_cfg=path_cfg, conv_cfg=conv_cfg, report_dir=path_cfg.conversion_dir)


if __name__ == "__main__":
    main()
