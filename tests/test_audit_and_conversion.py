"""End-to-end synthetic tests for scripts/inspect_dataset.py and scripts/convert_annotations.py.

Creates a tiny temporary synthetic UATD dataset (only a few 64x64 BMP images)
in `tempfile.TemporaryDirectory()` — NEVER touches the real UATD dataset.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from scripts.convert_annotations import ConversionConfig, run_annotation_conversion
from scripts.inspect_dataset import AuditConfig, run_dataset_audit
from src.config.paths import load_path_config
from src.data.dataset import UATDSonarDataset, verify_yolo_dataset_integrity


def _write_synthetic_bmp(path: Path, size: Tuple[int, int] = (64, 64), value: int = 120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    arr[5:15, 5:15, 0] = (value + 50) % 255
    Image.fromarray(arr).save(path, format="BMP")


def _write_synthetic_xml(
    path: Path,
    folder: str,
    stem: str,
    size: Tuple[int, int],
    objects: List[Tuple[str, int, int, int, int]],
    frequency: str = "1200k",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj_blocks = []
    for name, x1, y1, x2, y2 in objects:
        obj_blocks.append(
            f"""    <object>
        <name>{name}</name>
        <bndbox>
            <xmin>{x1}</xmin>
            <ymin>{y1}</ymin>
            <xmax>{x2}</xmax>
            <ymax>{y2}</ymax>
        </bndbox>
    </object>"""
        )
    content = f"""<?xml version='1.0' encoding='utf-8'?>
<annotation>
    <sonar>
        <range>12.0</range>
        <azimuth>120</azimuth>
        <elevation>12</elevation>
        <soundspeed>1480.0</soundspeed>
        <frequency>{frequency}</frequency>
    </sonar>
    <file>
        <folder>{folder}</folder>
        <filename>{stem}</filename>
    </file>
    <size>
        <width>{size[0]}</width>
        <height>{size[1]}</height>
        <channel>3</channel>
    </size>
{chr(10).join(obj_blocks)}
</annotation>
"""
    path.write_text(content, encoding="utf-8")


def _build_tiny_synthetic_uatd(root: Path, include_anomalies: bool = True) -> None:
    # UATD_Training: 6 clean images + optional anomalies
    train_classes = ["ball", "ball", "cube", "cube", "tyre", "tyre"]
    for idx, cname in enumerate(train_classes, start=1):
        stem = f"{idx:05d}"
        _write_synthetic_bmp(root / "UATD_Training" / "images" / f"{stem}.bmp", (64, 80), value=30 + idx * 15)
        _write_synthetic_xml(
            root / "UATD_Training" / "annotations" / f"{stem}.xml",
            "UATD_Training",
            stem,
            (64, 80),
            [(cname, 10, 12, 34, 48)],
            frequency="1200k" if idx % 2 == 0 else "720k",
        )

    # Empty background image (0 objects)
    _write_synthetic_bmp(root / "UATD_Training" / "images" / "00007.bmp", (64, 80), value=210)
    _write_synthetic_xml(
        root / "UATD_Training" / "annotations" / "00007.xml",
        "UATD_Training",
        "00007",
        (64, 80),
        [],
    )

    if include_anomalies:
        # Image with slightly out-of-bounds box (clamped under clamp_and_log)
        _write_synthetic_bmp(root / "UATD_Training" / "images" / "00008.bmp", (64, 80), value=99)
        _write_synthetic_xml(
            root / "UATD_Training" / "annotations" / "00008.xml",
            "UATD_Training",
            "00008",
            (64, 80),
            [("rov", -2, 10, 68, 50)],
        )
        # Missing annotation (image without XML)
        _write_synthetic_bmp(root / "UATD_Training" / "images" / "00009.bmp", (64, 80), value=77)
        # Exact duplicate of 00001.bmp
        _write_synthetic_bmp(root / "UATD_Training" / "images" / "00010.bmp", (64, 80), value=45)
        _write_synthetic_xml(
            root / "UATD_Training" / "annotations" / "00010.xml",
            "UATD_Training",
            "00010",
            (64, 80),
            [("plane", 8, 8, 40, 40)],
        )

    # UATD_Test_1: 2 clean images (same stems 00001, 00002 to test collision isolation!)
    for idx, cname in enumerate(["metal bucket", "human body"], start=1):
        stem = f"{idx:05d}"
        _write_synthetic_bmp(root / "UATD_Test_1" / "images" / f"{stem}.bmp", (64, 64), value=60 + idx * 10)
        _write_synthetic_xml(
            root / "UATD_Test_1" / "annotations" / f"{stem}.xml",
            "UATD_Test_1",
            stem,
            (64, 64),
            [(cname, 5, 5, 30, 35)],
        )

    # UATD_Test_2: 2 clean images
    for idx, cname in enumerate(["circle cage", "square cage"], start=1):
        stem = f"{idx:05d}"
        _write_synthetic_bmp(root / "UATD_Test_2" / "images" / f"{stem}.bmp", (64, 96), value=140 + idx * 10)
        _write_synthetic_xml(
            root / "UATD_Test_2" / "annotations" / f"{stem}.xml",
            "UATD_Test_2",
            stem,
            (64, 96),
            [(cname, 12, 20, 50, 70)],
        )


class TestSyntheticAuditAndConversion(unittest.TestCase):
    def test_inspect_dataset_on_synthetic_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "extracted_dataset"
            audit_dir = tmp_path / "results" / "dataset_audit"
            _build_tiny_synthetic_uatd(raw_dir, include_anomalies=True)

            path_cfg = load_path_config(
                env="local",
                overrides={"extracted_dataset_dir": raw_dir, "audit_dir": audit_dir},
            )
            report = run_dataset_audit(
                path_cfg=path_cfg,
                audit_cfg=AuditConfig(num_sample_images=4, seed=7),
                output_dir=audit_dir,
            )

            self.assertEqual(report["totals"]["images"], 14)
            self.assertEqual(report["totals"]["missing_annotations"], 1)
            self.assertEqual(report["totals"]["empty_annotations"], 1)
            self.assertEqual(report["totals"]["invalid_bboxes"], 1)
            self.assertGreaterEqual(report["duplicates"]["exact_duplicate_groups"], 1)

            for expected_file in (
                "audit_report.json",
                "audit_report.md",
                "issues_detail.csv",
                "duplicates.csv",
                "per_image_summary.csv",
                "class_distribution.png",
                "image_dimensions.png",
                "bbox_dimensions.png",
                "sample_ground_truth_boxes.png",
            ):
                self.assertTrue((audit_dir / expected_file).exists(), f"Missing audit artifact: {expected_file}")

    def test_convert_annotations_and_verify_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "extracted_dataset"
            yolo_dir = tmp_path / "yolo_dataset"
            conv_dir = tmp_path / "results" / "annotation_conversion"
            _build_tiny_synthetic_uatd(raw_dir, include_anomalies=True)

            path_cfg = load_path_config(
                env="local",
                overrides={
                    "extracted_dataset_dir": raw_dir,
                    "yolo_dataset_dir": yolo_dir,
                    "conversion_dir": conv_dir,
                },
            )
            summary = run_annotation_conversion(
                path_cfg=path_cfg,
                conv_cfg=ConversionConfig(
                    val_ratio=0.25,
                    seed=42,
                    bbox_policy="clamp_and_log",
                    link_mode="copy",
                ),
                report_dir=conv_dir,
            )

            # 1 missing annotation excluded explicitly, 1 OOB box clamped & logged, 1 empty background kept
            self.assertEqual(summary["counters"]["missing_annotations"], 1)
            self.assertEqual(summary["counters"]["clamped_bboxes"], 1)
            self.assertEqual(summary["counters"]["empty_annotations"], 1)

            # Test 1 and Test 2 must remain strictly separate with 2 images each
            self.assertEqual(summary["target_splits"]["test1"]["images"], 2)
            self.assertEqual(summary["target_splits"]["test2"]["images"], 2)
            self.assertEqual(
                summary["target_splits"]["train"]["images"] + summary["target_splits"]["val"]["images"],
                9,
            )

            # Verify generated YOLO YAMLs and zero train/val leakage
            main_yaml = Path(summary["generated_yamls"]["main"])
            self.assertTrue(main_yaml.exists())
            self.assertTrue(Path(summary["generated_yamls"]["test1"]).exists())
            self.assertTrue(Path(summary["generated_yamls"]["test2"]).exists())
            integrity = verify_yolo_dataset_integrity(main_yaml, require_test_splits=True)
            self.assertEqual(integrity["num_classes"], 10)

            # Load back via UATDSonarDataset
            ds_test1 = UATDSonarDataset(yolo_root=yolo_dir, split="test1")
            self.assertEqual(len(ds_test1), 2)
            sample = ds_test1[0]
            self.assertEqual(sample["boxes_xyxy"].shape, (1, 4))
            self.assertEqual(sample["class_names"], ["metal bucket"])

            # Verify JSON summary is valid
            loaded = json.loads((conv_dir / "conversion_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["target_splits"]["test2"]["source_official_split"], "UATD_Test_2")


if __name__ == "__main__":
    unittest.main()
