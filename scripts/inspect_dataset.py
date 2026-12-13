#!/usr/bin/env python3
"""Comprehensive UATD Dataset Audit & Visualization Script.

Inspects the extracted UATD dataset (`UATD_Training`, `UATD_Test_1`, `UATD_Test_2`)
and writes structured audit reports and visualizations to `results/dataset_audit/`
(resolved through the central `configs/paths.yaml`).

Audit Coverage:
    - Total image count & annotation count (overall and per official split)
    - Class-wise object distribution, class imbalance ratios, and sonar frequency breakdown
    - Missing annotations and missing images
    - Corrupted image detection (0-byte, decode errors, XML vs actual image size mismatch)
    - Invalid bounding-box detection (out-of-bounds, inverted, non-numeric, unknown classes, empty XMLs)
    - Image resolution and aspect-ratio distributions
    - Bounding-box size, scale (small/medium/large), aspect-ratio, and spatial distributions
    - Duplicate image detection (exact SHA-256 + perceptual dHash, including cross-split checks)
    - Visualizations: class distribution, image dimensions, bbox dimensions, and sample GT overlays

Usage (run manually in Google Colab or locally):
    python scripts/inspect_dataset.py --env colab
    python scripts/inspect_dataset.py --env local --num-samples 12
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# Ensure repository root is importable when executed as a standalone script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.constants import CLASS_COLORS, CLASS_NAME_TO_ID, UATD_CLASSES
from src.config.paths import PathConfig, load_path_config
from src.data.bbox_utils import scale_category, validate_bbox_xyxy
from src.data.xml_parser import UATDAnnotation, parse_uatd_xml
from src.utils.io_utils import ensure_dir, write_csv, write_json
from src.utils.logging_utils import close_file_handlers, get_logger


@dataclass
class AuditConfig:
    """Runtime parameters for dataset auditing."""

    compute_exact_hashes: bool = True
    compute_perceptual_hashes: bool = True
    verify_pixel_decode: bool = True
    num_sample_images: int = 12
    seed: int = 42
    min_box_side: float = 1.0


def _compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference perceptual hash (dHash) for near-duplicate detection."""
    resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def _summary_stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "p95": None,
            "max": None,
            "std": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
    }


def _collect_split_files(
    directory: Path,
    allowed_extensions: Tuple[str, ...],
) -> Dict[str, List[Path]]:
    """Map filename stems -> matching paths inside a split directory."""
    by_stem: Dict[str, List[Path]] = defaultdict(list)
    if not directory.exists():
        return by_stem
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in allowed_extensions:
            by_stem[path.stem].append(path)
    return by_stem


def _plot_class_distribution(
    overall_counts: Counter[str],
    per_split_counts: Dict[str, Counter[str]],
    output_path: Path,
) -> None:
    classes = list(UATD_CLASSES)
    extra_classes = sorted(set(overall_counts.keys()) - set(classes))
    all_classes = classes + extra_classes

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=150)

    # Panel 1: Overall object counts sorted descending
    sorted_classes = sorted(all_classes, key=lambda c: overall_counts.get(c, 0), reverse=True)
    counts = [overall_counts.get(c, 0) for c in sorted_classes]
    colors = [tuple(v / 255.0 for v in CLASS_COLORS.get(c, (120, 120, 120))) for c in sorted_classes]

    bars = axes[0].bar(range(len(sorted_classes)), counts, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_xticks(range(len(sorted_classes)))
    axes[0].set_xticklabels(sorted_classes, rotation=35, ha="right", fontsize=9)
    axes[0].set_ylabel("Object Instances")
    axes[0].set_title("UATD Overall Class Distribution (All Splits)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    total = max(1, sum(counts))
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / total
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # Panel 2: Per-split proportion comparison
    split_names = list(per_split_counts.keys())
    x = np.arange(len(sorted_classes))
    bar_w = 0.8 / max(1, len(split_names))
    for idx, split_name in enumerate(split_names):
        split_total = max(1, sum(per_split_counts[split_name].values()))
        props = [100.0 * per_split_counts[split_name].get(c, 0) / split_total for c in sorted_classes]
        axes[1].bar(x + (idx - (len(split_names) - 1) / 2.0) * bar_w, props, width=bar_w, label=split_name)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sorted_classes, rotation=35, ha="right", fontsize=9)
    axes[1].set_ylabel("Share Within Split (%)")
    axes[1].set_title("Per-Split Class Share (Training vs Test 1 vs Test 2)")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_image_dimensions(
    widths: Sequence[int],
    heights: Sequence[int],
    frequencies: Counter[str],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

    if widths and heights:
        w_arr = np.asarray(widths, dtype=np.float64)
        h_arr = np.asarray(heights, dtype=np.float64)
        ar_arr = w_arr / np.maximum(1.0, h_arr)

        axes[0, 0].scatter(w_arr, h_arr, alpha=0.35, s=12, c="#1f77b4", edgecolors="none")
        axes[0, 0].set_xlabel("Image Width (px)")
        axes[0, 0].set_ylabel("Image Height (px)")
        axes[0, 0].set_title("Image Width vs Height")
        axes[0, 0].grid(True, linestyle="--", alpha=0.4)

        axes[0, 1].hist(h_arr, bins=min(40, max(5, len(set(heights)))), color="#2ca02c", edgecolor="black", alpha=0.75)
        axes[0, 1].set_xlabel("Image Height (px)")
        axes[0, 1].set_ylabel("Image Count")
        axes[0, 1].set_title("Image Height Distribution")
        axes[0, 1].grid(axis="y", linestyle="--", alpha=0.4)

        axes[1, 0].hist(ar_arr, bins=30, color="#ff7f0e", edgecolor="black", alpha=0.75)
        axes[1, 0].set_xlabel("Aspect Ratio (Width / Height)")
        axes[1, 0].set_ylabel("Image Count")
        axes[1, 0].set_title("Image Aspect Ratio Distribution")
        axes[1, 0].grid(axis="y", linestyle="--", alpha=0.4)
    else:
        for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
            ax.text(0.5, 0.5, "No valid image dimensions available", ha="center", va="center")

    # Panel 4: Sonar frequency breakdown
    if frequencies:
        freq_labels = sorted(frequencies.keys())
        freq_vals = [frequencies[k] for k in freq_labels]
        bars = axes[1, 1].bar(freq_labels, freq_vals, color="#9467bd", edgecolor="black", alpha=0.8)
        axes[1, 1].set_xlabel("Sonar Operating Frequency")
        axes[1, 1].set_ylabel("Annotation Count")
        axes[1, 1].set_title("Sonar Frequency Breakdown")
        axes[1, 1].grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, freq_vals):
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), str(val), ha="center", va="bottom")
    else:
        axes[1, 1].text(0.5, 0.5, "No sonar frequency metadata found", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_bbox_dimensions(
    bbox_records: Sequence[Dict[str, Any]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)

    if not bbox_records:
        for ax in axes.flatten():
            ax.text(0.5, 0.5, "No valid bounding boxes found", ha="center", va="center")
        plt.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return

    norm_w = np.asarray([r["norm_w"] for r in bbox_records], dtype=np.float64)
    norm_h = np.asarray([r["norm_h"] for r in bbox_records], dtype=np.float64)
    norm_xc = np.asarray([r["norm_xc"] for r in bbox_records], dtype=np.float64)
    norm_yc = np.asarray([r["norm_yc"] for r in bbox_records], dtype=np.float64)
    scale_counts = Counter(r["scale"] for r in bbox_records)

    # Panel 1: Normalized bbox width vs height
    axes[0, 0].scatter(norm_w, norm_h, alpha=0.25, s=8, c="#1f77b4", edgecolors="none")
    axes[0, 0].set_xlabel("Normalized BBox Width (w / W)")
    axes[0, 0].set_ylabel("Normalized BBox Height (h / H)")
    axes[0, 0].set_title("Normalized Bounding-Box Dimensions")
    axes[0, 0].set_xlim(0, min(1.0, float(np.percentile(norm_w, 99.5)) * 1.15 + 0.02))
    axes[0, 0].set_ylim(0, min(1.0, float(np.percentile(norm_h, 99.5)) * 1.15 + 0.02))
    axes[0, 0].grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Spatial heatmap of bbox centers
    hist2d = axes[0, 1].hist2d(norm_xc, norm_yc, bins=32, range=[[0, 1], [0, 1]], cmap="magma")
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Normalized Center X")
    axes[0, 1].set_ylabel("Normalized Center Y (top=0)")
    axes[0, 1].set_title("Spatial Distribution of Target Centers")
    fig.colorbar(hist2d[3], ax=axes[0, 1], label="Object Count")

    # Panel 3: COCO-style object scale breakdown
    scales = ["small", "medium", "large"]
    scale_vals = [scale_counts.get(s, 0) for s in scales]
    bars = axes[1, 0].bar(scales, scale_vals, color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="black")
    axes[1, 0].set_ylabel("Bounding-Box Count")
    axes[1, 0].set_title("Target Scale Breakdown (Small <32², Medium <96², Large ≥96²)")
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, scale_vals):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), str(val), ha="center", va="bottom")

    # Panel 4: Per-class pixel area boxplot
    per_class_areas: Dict[str, List[float]] = defaultdict(list)
    for rec in bbox_records:
        per_class_areas[rec["class_name"]].append(float(rec["area_px"]))
    present_classes = [c for c in UATD_CLASSES if per_class_areas.get(c)]
    if present_classes:
        data = [per_class_areas[c] for c in present_classes]
        axes[1, 1].boxplot(data, tick_labels=present_classes, showfliers=False)
        axes[1, 1].set_xticklabels(present_classes, rotation=35, ha="right", fontsize=8.5)
        axes[1, 1].set_ylabel("BBox Pixel Area (px²)")
        axes[1, 1].set_title("Per-Class Bounding-Box Area Distribution (Outliers Hidden)")
        axes[1, 1].grid(axis="y", linestyle="--", alpha=0.4)
    else:
        axes[1, 1].text(0.5, 0.5, "No per-class bbox data", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _draw_gt_overlay(image_path: Path, annotation: UATDAnnotation) -> Image.Image:
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")

    draw = ImageDraw.Draw(img)
    line_w = max(2, min(img.width, img.height) // 250)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for obj in annotation.objects:
        if not obj.has_numeric_box:
            continue
        assert obj.xmin is not None and obj.ymin is not None and obj.xmax is not None and obj.ymax is not None
        color = CLASS_COLORS.get(obj.name, (255, 255, 255))
        draw.rectangle([obj.xmin, obj.ymin, obj.xmax, obj.ymax], outline=color, width=line_w)
        label = obj.name
        text_y = max(0.0, obj.ymin - 14.0)
        draw.rectangle([obj.xmin, text_y, obj.xmin + max(55, len(label) * 7), text_y + 14], fill=color)
        draw.text((obj.xmin + 2, text_y + 1), label, fill=(0, 0, 0), font=font)

    return img


def _plot_sample_images(
    candidates: Sequence[Tuple[str, Path, UATDAnnotation]],
    num_samples: int,
    seed: int,
    output_path: Path,
) -> None:
    if not candidates or num_samples <= 0:
        return

    rng = random.Random(seed)
    # Prefer stratified coverage across classes first, then fill randomly
    selected: List[Tuple[str, Path, UATDAnnotation]] = []
    seen_paths: set[Path] = set()
    by_class: Dict[str, List[Tuple[str, Path, UATDAnnotation]]] = defaultdict(list)
    for item in candidates:
        for obj in item[2].objects:
            by_class[obj.name].append(item)

    for cls_name in UATD_CLASSES:
        pool = [c for c in by_class.get(cls_name, []) if c[1] not in seen_paths]
        if pool and len(selected) < num_samples:
            chosen = rng.choice(pool)
            selected.append(chosen)
            seen_paths.add(chosen[1])

    remaining = [c for c in candidates if c[1] not in seen_paths]
    rng.shuffle(remaining)
    while len(selected) < min(num_samples, len(candidates)) and remaining:
        chosen = remaining.pop()
        selected.append(chosen)
        seen_paths.add(chosen[1])

    n = len(selected)
    cols = min(4, max(1, n))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows), dpi=140)
    axes_arr = np.atleast_1d(axes).flatten()

    for ax, (split_key, img_path, ann) in zip(axes_arr, selected):
        overlay = _draw_gt_overlay(img_path, ann)
        ax.imshow(overlay)
        freq = ann.sonar.frequency or "n/a"
        ax.set_title(f"{split_key}/{img_path.name} ({len(ann.objects)} objs, {freq})", fontsize=9)
        ax.axis("off")

    for ax in axes_arr[n:]:
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _format_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# UATD Dataset Audit Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Environment**: `{report['environment']}`",
        f"- **Dataset Root**: `{report['dataset_root']}`",
        "",
        "## 1. Overall Summary",
        "",
        f"- **Total Images**: `{report['totals']['images']}`",
        f"- **Total XML Annotation Files**: `{report['totals']['xml_files']}`",
        f"- **Total Annotated Objects (Raw)**: `{report['totals']['objects_raw']}`",
        f"- **Total Valid Bounding Boxes**: `{report['totals']['objects_valid']}`",
        f"- **Missing Annotations (Images without XML)**: `{report['totals']['missing_annotations']}`",
        f"- **Missing Images (XML without Image)**: `{report['totals']['missing_images']}`",
        f"- **Corrupted Images**: `{report['totals']['corrupted_images']}`",
        f"- **XML Parse Errors**: `{report['totals']['xml_parse_errors']}`",
        f"- **Empty Annotations (0 objects)**: `{report['totals']['empty_annotations']}`",
        f"- **Invalid Bounding Boxes**: `{report['totals']['invalid_bboxes']}`",
        f"- **Unrecognized Class Labels**: `{report['totals']['unrecognized_classes']}`",
        f"- **XML vs Image Size Mismatches**: `{report['totals']['size_mismatches']}`",
        f"- **Exact Duplicate Image Groups**: `{report['duplicates']['exact_duplicate_groups']}`",
        f"- **Near-Duplicate Image Groups (dHash)**: `{report['duplicates']['perceptual_duplicate_groups']}`",
        f"- **Cross-Split Exact Duplicate Groups**: `{report['duplicates']['cross_split_exact_groups']}`",
        "",
        "## 2. Per-Split Breakdown",
        "",
        "| Split | Images | XMLs | Raw Objects | Valid Boxes | Missing XML | Missing Img | Corrupted | Invalid Boxes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split_key, stats in report["splits"].items():
        lines.append(
            f"| `{split_key}` ({stats['official_name']}) | {stats['images']} | {stats['xml_files']} | "
            f"{stats['objects_raw']} | {stats['objects_valid']} | {stats['missing_annotations']} | "
            f"{stats['missing_images']} | {stats['corrupted_images']} | {stats['invalid_bboxes']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Class-Wise Object Distribution & Imbalance",
            "",
            f"- **Imbalance Ratio (max / min non-zero class)**: `{report['class_distribution']['imbalance_ratio']}`",
            "",
            "| Class ID | Class Name | Total | Share (%) | Training | Test 1 | Test 2 |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    overall_cls = report["class_distribution"]["overall"]
    total_objs = max(1, sum(overall_cls.values()))
    for cls_name in UATD_CLASSES:
        cid = CLASS_NAME_TO_ID[cls_name]
        cnt = overall_cls.get(cls_name, 0)
        pct = 100.0 * cnt / total_objs
        t_cnt = report["class_distribution"]["per_split"].get("train", {}).get(cls_name, 0)
        t1_cnt = report["class_distribution"]["per_split"].get("test1", {}).get(cls_name, 0)
        t2_cnt = report["class_distribution"]["per_split"].get("test2", {}).get(cls_name, 0)
        lines.append(f"| {cid} | `{cls_name}` | {cnt} | {pct:.2f}% | {t_cnt} | {t1_cnt} | {t2_cnt} |")

    lines.extend(
        [
            "",
            "## 4. Image Resolution & Bounding-Box Statistics",
            "",
            f"- **Unique Resolutions**: `{report['image_dimensions']['unique_resolution_count']}`",
            f"- **Width (px) min / median / max**: `{report['image_dimensions']['width']['min']}` / "
            f"`{report['image_dimensions']['width']['median']}` / `{report['image_dimensions']['width']['max']}`",
            f"- **Height (px) min / median / max**: `{report['image_dimensions']['height']['min']}` / "
            f"`{report['image_dimensions']['height']['median']}` / `{report['image_dimensions']['height']['max']}`",
            f"- **BBox Scale Breakdown**: `{report['bbox_dimensions']['scale_counts']}`",
            "",
            "## 5. Generated Visualizations",
            "",
            "- `class_distribution.png`",
            "- `image_dimensions.png`",
            "- `bbox_dimensions.png`",
            "- `sample_ground_truth_boxes.png`",
            "",
        ]
    )
    return "\n".join(lines)


def run_dataset_audit(
    path_cfg: PathConfig,
    audit_cfg: AuditConfig,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute the full UATD dataset audit and write reports + plots to `output_dir`."""
    out_dir = ensure_dir(output_dir or path_cfg.audit_dir)
    logger = get_logger("uatd.inspect_dataset", log_file=out_dir / "inspect_dataset.log")
    try:
        return _run_dataset_audit_impl(path_cfg=path_cfg, audit_cfg=audit_cfg, out_dir=out_dir, logger=logger)
    finally:
        close_file_handlers(logger)


def _run_dataset_audit_impl(
    path_cfg: PathConfig,
    audit_cfg: AuditConfig,
    out_dir: Path,
    logger: Any,
) -> Dict[str, Any]:
    logger.info("Starting UATD dataset audit from: %s", path_cfg.extracted_dataset_dir)
    logger.info("Audit artifacts will be written to: %s", out_dir)

    issue_rows: List[Dict[str, Any]] = []
    per_image_rows: List[Dict[str, Any]] = []
    bbox_records: List[Dict[str, Any]] = []
    sample_candidates: List[Tuple[str, Path, UATDAnnotation]] = []

    overall_class_counts: Counter[str] = Counter()
    per_split_class_counts: Dict[str, Counter[str]] = {}
    unrecognized_class_counts: Counter[str] = Counter()
    sonar_freq_counts: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    channel_counts: Counter[str] = Counter()

    all_widths: List[int] = []
    all_heights: List[int] = []

    exact_hash_map: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    dhash_map: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    split_reports: Dict[str, Dict[str, Any]] = {}
    totals: Counter[str] = Counter()

    for split_key, official_name in path_cfg.official_splits.items():
        img_dir = path_cfg.split_images_dir(split_key)
        ann_dir = path_cfg.split_annotations_dir(split_key)
        logger.info("Auditing split '%s' (%s)...", split_key, official_name)

        if not img_dir.exists():
            issue_rows.append(
                {
                    "split": split_key,
                    "stem": "",
                    "category": "missing_split_directory",
                    "detail": f"Images directory missing: {img_dir}",
                }
            )
        if not ann_dir.exists():
            issue_rows.append(
                {
                    "split": split_key,
                    "stem": "",
                    "category": "missing_split_directory",
                    "detail": f"Annotations directory missing: {ann_dir}",
                }
            )

        img_map = _collect_split_files(img_dir, path_cfg.image_extensions)
        ann_map = _collect_split_files(ann_dir, (path_cfg.annotation_extension,))

        img_stems = set(img_map.keys())
        ann_stems = set(ann_map.keys())
        all_stems = sorted(img_stems | ann_stems)

        missing_annotations = sorted(img_stems - ann_stems)
        missing_images = sorted(ann_stems - img_stems)

        for stem in missing_annotations:
            issue_rows.append(
                {
                    "split": split_key,
                    "stem": stem,
                    "category": "missing_annotation",
                    "detail": f"No XML found for image {[p.name for p in img_map[stem]]}",
                }
            )
        for stem in missing_images:
            issue_rows.append(
                {
                    "split": split_key,
                    "stem": stem,
                    "category": "missing_image",
                    "detail": f"No image found for annotation {[p.name for p in ann_map[stem]]}",
                }
            )

        split_stats: Counter[str] = Counter()
        split_stats["images"] = sum(len(v) for v in img_map.values())
        split_stats["xml_files"] = sum(len(v) for v in ann_map.values())
        split_stats["missing_annotations"] = len(missing_annotations)
        split_stats["missing_images"] = len(missing_images)

        split_cls_counter: Counter[str] = Counter()
        per_split_class_counts[split_key] = split_cls_counter

        for stem in tqdm(all_stems, desc=f"Audit {split_key}", unit="item"):
            img_paths = img_map.get(stem, [])
            ann_paths = ann_map.get(stem, [])

            if len(img_paths) > 1:
                issue_rows.append(
                    {
                        "split": split_key,
                        "stem": stem,
                        "category": "duplicate_stem_images",
                        "detail": f"Multiple images share stem '{stem}': {[p.name for p in img_paths]}",
                    }
                )
            if len(ann_paths) > 1:
                issue_rows.append(
                    {
                        "split": split_key,
                        "stem": stem,
                        "category": "duplicate_stem_annotations",
                        "detail": f"Multiple XMLs share stem '{stem}': {[p.name for p in ann_paths]}",
                    }
                )

            img_path = img_paths[0] if img_paths else None
            ann_path = ann_paths[0] if ann_paths else None

            actual_w: Optional[int] = None
            actual_h: Optional[int] = None
            img_mode: Optional[str] = None
            image_corrupted = False
            sha256_hex: Optional[str] = None
            dhash_hex: Optional[str] = None

            if img_path is not None:
                if img_path.stat().st_size == 0:
                    image_corrupted = True
                    split_stats["corrupted_images"] += 1
                    issue_rows.append(
                        {
                            "split": split_key,
                            "stem": stem,
                            "category": "corrupted_image",
                            "detail": "Image file is 0 bytes",
                        }
                    )
                else:
                    try:
                        with Image.open(img_path) as probe:
                            probe.verify()
                        with Image.open(img_path) as img:
                            actual_w, actual_h = img.size
                            img_mode = img.mode
                            if audit_cfg.verify_pixel_decode:
                                img.load()
                            if audit_cfg.compute_perceptual_hashes:
                                dhash_hex = _compute_dhash(img)
                                dhash_map[dhash_hex].append((split_key, img_path.name))
                        if audit_cfg.compute_exact_hashes:
                            sha256_hex = _compute_sha256(img_path)
                            exact_hash_map[sha256_hex].append((split_key, img_path.name))

                        all_widths.append(actual_w)
                        all_heights.append(actual_h)
                        resolution_counts[f"{actual_w}x{actual_h}"] += 1
                        channel_counts[str(img_mode)] += 1
                    except Exception as exc:
                        image_corrupted = True
                        split_stats["corrupted_images"] += 1
                        issue_rows.append(
                            {
                                "split": split_key,
                                "stem": stem,
                                "category": "corrupted_image",
                                "detail": f"Failed to decode image {img_path.name}: {exc}",
                            }
                        )

            ann_obj_count = 0
            valid_obj_count = 0
            sonar_freq: Optional[str] = None

            if ann_path is not None:
                parsed = parse_uatd_xml(ann_path)
                if not parsed.ok or parsed.annotation is None:
                    split_stats["xml_parse_errors"] += 1
                    issue_rows.append(
                        {
                            "split": split_key,
                            "stem": stem,
                            "category": "xml_parse_error",
                            "detail": parsed.error or "Unknown XML parse error",
                        }
                    )
                else:
                    ann = parsed.annotation
                    sonar_freq = ann.sonar.frequency
                    if sonar_freq:
                        sonar_freq_counts[sonar_freq] += 1

                    for s_issue in ann.structural_issues:
                        issue_rows.append(
                            {
                                "split": split_key,
                                "stem": stem,
                                "category": "xml_structural_issue",
                                "detail": s_issue,
                            }
                        )

                    if actual_w is not None and actual_h is not None:
                        if ann.width != actual_w or ann.height != actual_h:
                            split_stats["size_mismatches"] += 1
                            issue_rows.append(
                                {
                                    "split": split_key,
                                    "stem": stem,
                                    "category": "xml_image_size_mismatch",
                                    "detail": f"XML size=({ann.width}x{ann.height}) vs actual=({actual_w}x{actual_h})",
                                }
                            )

                    ref_w = actual_w if actual_w is not None else (ann.width or 0)
                    ref_h = actual_h if actual_h is not None else (ann.height or 0)

                    ann_obj_count = len(ann.objects)
                    split_stats["objects_raw"] += ann_obj_count
                    if ann_obj_count == 0:
                        split_stats["empty_annotations"] += 1
                        issue_rows.append(
                            {
                                "split": split_key,
                                "stem": stem,
                                "category": "empty_annotation",
                                "detail": "XML contains 0 <object> elements",
                            }
                        )

                    for obj in ann.objects:
                        obj_invalid = False
                        if obj.parse_errors:
                            obj_invalid = True
                            issue_rows.append(
                                {
                                    "split": split_key,
                                    "stem": stem,
                                    "category": "invalid_bbox_parse",
                                    "detail": f"obj#{obj.object_index} ({obj.name}): {'; '.join(obj.parse_errors)}",
                                }
                            )

                        if obj.name not in CLASS_NAME_TO_ID:
                            obj_invalid = True
                            split_stats["unrecognized_classes"] += 1
                            unrecognized_class_counts[obj.name or "<empty>"] += 1
                            issue_rows.append(
                                {
                                    "split": split_key,
                                    "stem": stem,
                                    "category": "unrecognized_class",
                                    "detail": f"obj#{obj.object_index}: raw='{obj.raw_name}', cleaned='{obj.name}'",
                                }
                            )

                        box_issues = validate_bbox_xyxy(
                            obj.xmin,
                            obj.ymin,
                            obj.xmax,
                            obj.ymax,
                            ref_w,
                            ref_h,
                            min_box_side=audit_cfg.min_box_side,
                        )
                        for b_issue in box_issues:
                            if b_issue.severity == "error":
                                obj_invalid = True
                            issue_rows.append(
                                {
                                    "split": split_key,
                                    "stem": stem,
                                    "category": f"bbox_{b_issue.code}",
                                    "detail": f"obj#{obj.object_index} ({obj.name}): {b_issue.message}",
                                }
                            )

                        if obj.name:
                            overall_class_counts[obj.name] += 1
                            split_cls_counter[obj.name] += 1

                        if obj_invalid:
                            split_stats["invalid_bboxes"] += 1
                        else:
                            assert obj.xmin is not None and obj.ymin is not None
                            assert obj.xmax is not None and obj.ymax is not None
                            valid_obj_count += 1
                            split_stats["objects_valid"] += 1
                            bw = obj.xmax - obj.xmin
                            bh = obj.ymax - obj.ymin
                            area_px = bw * bh
                            bbox_records.append(
                                {
                                    "split": split_key,
                                    "stem": stem,
                                    "class_name": obj.name,
                                    "bw_px": bw,
                                    "bh_px": bh,
                                    "area_px": area_px,
                                    "aspect_ratio": bw / max(1e-6, bh),
                                    "norm_w": bw / float(ref_w),
                                    "norm_h": bh / float(ref_h),
                                    "norm_xc": ((obj.xmin + obj.xmax) / 2.0) / float(ref_w),
                                    "norm_yc": ((obj.ymin + obj.ymax) / 2.0) / float(ref_h),
                                    "norm_area": area_px / float(ref_w * ref_h),
                                    "scale": scale_category(area_px),
                                }
                            )

                    if img_path is not None and not image_corrupted and valid_obj_count > 0:
                        sample_candidates.append((split_key, img_path, ann))

            per_image_rows.append(
                {
                    "split": split_key,
                    "stem": stem,
                    "has_image": img_path is not None,
                    "has_annotation": ann_path is not None,
                    "corrupted": image_corrupted,
                    "width": actual_w,
                    "height": actual_h,
                    "mode": img_mode,
                    "sonar_frequency": sonar_freq,
                    "objects_raw": ann_obj_count,
                    "objects_valid": valid_obj_count,
                    "sha256": sha256_hex,
                    "dhash": dhash_hex,
                }
            )

        split_reports[split_key] = {
            "official_name": official_name,
            "images": int(split_stats["images"]),
            "xml_files": int(split_stats["xml_files"]),
            "objects_raw": int(split_stats["objects_raw"]),
            "objects_valid": int(split_stats["objects_valid"]),
            "missing_annotations": int(split_stats["missing_annotations"]),
            "missing_images": int(split_stats["missing_images"]),
            "corrupted_images": int(split_stats["corrupted_images"]),
            "xml_parse_errors": int(split_stats["xml_parse_errors"]),
            "empty_annotations": int(split_stats["empty_annotations"]),
            "invalid_bboxes": int(split_stats["invalid_bboxes"]),
            "unrecognized_classes": int(split_stats["unrecognized_classes"]),
            "size_mismatches": int(split_stats["size_mismatches"]),
        }
        totals.update(split_stats)

    # Duplicate analysis (exact + perceptual + cross-split)
    exact_dup_groups = {h: items for h, items in exact_hash_map.items() if len(items) > 1}
    dhash_dup_groups = {h: items for h, items in dhash_map.items() if len(items) > 1}
    cross_split_exact = {
        h: items for h, items in exact_dup_groups.items() if len({sp for sp, _ in items}) > 1
    }
    cross_split_dhash = {
        h: items for h, items in dhash_dup_groups.items() if len({sp for sp, _ in items}) > 1
    }

    duplicate_rows: List[Dict[str, Any]] = []
    for hash_val, members in exact_dup_groups.items():
        splits_involved = sorted({sp for sp, _ in members})
        duplicate_rows.append(
            {
                "type": "exact_sha256",
                "hash": hash_val,
                "count": len(members),
                "cross_split": len(splits_involved) > 1,
                "splits": ",".join(splits_involved),
                "members": "; ".join(f"{sp}/{fn}" for sp, fn in members),
            }
        )
    for hash_val, members in dhash_dup_groups.items():
        splits_involved = sorted({sp for sp, _ in members})
        duplicate_rows.append(
            {
                "type": "perceptual_dhash",
                "hash": hash_val,
                "count": len(members),
                "cross_split": len(splits_involved) > 1,
                "splits": ",".join(splits_involved),
                "members": "; ".join(f"{sp}/{fn}" for sp, fn in members),
            }
        )

    # Class imbalance ratio
    known_counts = [overall_class_counts.get(c, 0) for c in UATD_CLASSES]
    non_zero_counts = [c for c in known_counts if c > 0]
    imbalance_ratio = (
        round(max(non_zero_counts) / float(min(non_zero_counts)), 3) if non_zero_counts else None
    )

    # Per-class bounding-box stats
    per_class_bbox_stats: Dict[str, Any] = {}
    for cls_name in UATD_CLASSES:
        cls_boxes = [r for r in bbox_records if r["class_name"] == cls_name]
        per_class_bbox_stats[cls_name] = {
            "count": len(cls_boxes),
            "area_px": _summary_stats([r["area_px"] for r in cls_boxes]),
            "norm_w": _summary_stats([r["norm_w"] for r in cls_boxes]),
            "norm_h": _summary_stats([r["norm_h"] for r in cls_boxes]),
            "scale_counts": dict(Counter(r["scale"] for r in cls_boxes)),
        }

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": path_cfg.environment,
        "dataset_root": str(path_cfg.extracted_dataset_dir),
        "totals": {
            "images": int(totals["images"]),
            "xml_files": int(totals["xml_files"]),
            "objects_raw": int(totals["objects_raw"]),
            "objects_valid": int(totals["objects_valid"]),
            "missing_annotations": int(totals["missing_annotations"]),
            "missing_images": int(totals["missing_images"]),
            "corrupted_images": int(totals["corrupted_images"]),
            "xml_parse_errors": int(totals["xml_parse_errors"]),
            "empty_annotations": int(totals["empty_annotations"]),
            "invalid_bboxes": int(totals["invalid_bboxes"]),
            "unrecognized_classes": int(totals["unrecognized_classes"]),
            "size_mismatches": int(totals["size_mismatches"]),
        },
        "splits": split_reports,
        "class_distribution": {
            "overall": {c: int(overall_class_counts.get(c, 0)) for c in UATD_CLASSES},
            "per_split": {
                sp: {c: int(cnt.get(c, 0)) for c in UATD_CLASSES}
                for sp, cnt in per_split_class_counts.items()
            },
            "unrecognized": dict(unrecognized_class_counts),
            "imbalance_ratio": imbalance_ratio,
        },
        "sonar_frequencies": dict(sonar_freq_counts),
        "image_dimensions": {
            "unique_resolution_count": len(resolution_counts),
            "top_resolutions": dict(resolution_counts.most_common(25)),
            "channel_modes": dict(channel_counts),
            "width": _summary_stats(all_widths),
            "height": _summary_stats(all_heights),
            "aspect_ratio": _summary_stats(
                [w / float(h) for w, h in zip(all_widths, all_heights) if h > 0]
            ),
        },
        "bbox_dimensions": {
            "width_px": _summary_stats([r["bw_px"] for r in bbox_records]),
            "height_px": _summary_stats([r["bh_px"] for r in bbox_records]),
            "area_px": _summary_stats([r["area_px"] for r in bbox_records]),
            "norm_w": _summary_stats([r["norm_w"] for r in bbox_records]),
            "norm_h": _summary_stats([r["norm_h"] for r in bbox_records]),
            "norm_area": _summary_stats([r["norm_area"] for r in bbox_records]),
            "aspect_ratio": _summary_stats([r["aspect_ratio"] for r in bbox_records]),
            "scale_counts": dict(Counter(r["scale"] for r in bbox_records)),
            "per_class": per_class_bbox_stats,
        },
        "duplicates": {
            "exact_duplicate_groups": len(exact_dup_groups),
            "exact_duplicate_images": sum(len(v) for v in exact_dup_groups.values()),
            "cross_split_exact_groups": len(cross_split_exact),
            "perceptual_duplicate_groups": len(dhash_dup_groups),
            "perceptual_duplicate_images": sum(len(v) for v in dhash_dup_groups.values()),
            "cross_split_perceptual_groups": len(cross_split_dhash),
        },
        "issue_counts_by_category": dict(Counter(row["category"] for row in issue_rows)),
    }

    # Write structured reports
    write_json(report, out_dir / "audit_report.json")
    (out_dir / "audit_report.md").write_text(_format_markdown_report(report), encoding="utf-8")
    write_csv(
        issue_rows,
        out_dir / "issues_detail.csv",
        fieldnames=["split", "stem", "category", "detail"],
    )
    write_csv(
        duplicate_rows,
        out_dir / "duplicates.csv",
        fieldnames=["type", "hash", "count", "cross_split", "splits", "members"],
    )
    write_csv(
        per_image_rows,
        out_dir / "per_image_summary.csv",
        fieldnames=[
            "split",
            "stem",
            "has_image",
            "has_annotation",
            "corrupted",
            "width",
            "height",
            "mode",
            "sonar_frequency",
            "objects_raw",
            "objects_valid",
            "sha256",
            "dhash",
        ],
    )

    # Generate visualizations
    logger.info("Generating audit visualizations...")
    _plot_class_distribution(overall_class_counts, per_split_class_counts, out_dir / "class_distribution.png")
    _plot_image_dimensions(all_widths, all_heights, sonar_freq_counts, out_dir / "image_dimensions.png")
    _plot_bbox_dimensions(bbox_records, out_dir / "bbox_dimensions.png")
    _plot_sample_images(
        sample_candidates,
        num_samples=audit_cfg.num_sample_images,
        seed=audit_cfg.seed,
        output_path=out_dir / "sample_ground_truth_boxes.png",
    )

    logger.info("Dataset audit complete! Summary saved to %s", out_dir / "audit_report.md")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect and audit the extracted UATD sonar dataset.")
    parser.add_argument("--env", choices=["colab", "local"], default=None, help="Path profile override.")
    parser.add_argument("--paths-config", type=Path, default=None, help="Custom paths.yaml file.")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Override extracted UATD dataset directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override audit report output directory.")
    parser.add_argument("--num-samples", type=int, default=12, help="Number of sample GT images to visualize.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample visualization selection.")
    parser.add_argument("--skip-hashes", action="store_true", help="Skip SHA-256 and dHash duplicate checks.")
    parser.add_argument("--skip-pixel-decode", action="store_true", help="Check headers only without full pixel decode.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    overrides = {
        "extracted_dataset_dir": args.dataset_dir,
        "audit_dir": args.output_dir,
    }
    path_cfg = load_path_config(config_path=args.paths_config, env=args.env, overrides=overrides)
    audit_cfg = AuditConfig(
        compute_exact_hashes=not args.skip_hashes,
        compute_perceptual_hashes=not args.skip_hashes,
        verify_pixel_decode=not args.skip_pixel_decode,
        num_sample_images=args.num_samples,
        seed=args.seed,
    )
    run_dataset_audit(path_cfg=path_cfg, audit_cfg=audit_cfg, output_dir=path_cfg.audit_dir)


if __name__ == "__main__":
    main()
