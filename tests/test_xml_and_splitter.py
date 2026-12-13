"""Unit tests for UATD XML parsing, bounding-box math, and stratified splitting (synthetic data only)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.bbox_utils import (
    clamp_bbox_xyxy,
    compute_iou_matrix,
    scale_category,
    validate_bbox_xyxy,
    xyxy_to_yolo,
    yolo_to_xyxy,
)
from src.data.splitter import ImageSplitItem, stratified_train_val_split
from src.data.xml_parser import parse_uatd_xml


class TestXMLParserAndBBoxUtils(unittest.TestCase):
    def test_parse_valid_uatd_xml(self) -> None:
        xml_content = """<?xml version='1.0' encoding='utf-8'?>
<annotation>
    <sonar>
        <range>10.0014</range>
        <azimuth>120</azimuth>
        <elevation>12</elevation>
        <soundspeed>1466.2</soundspeed>
        <frequency>1200k</frequency>
    </sonar>
    <file>
        <folder>UATD_Training</folder>
        <filename>00001</filename>
    </file>
    <size>
        <width>1024</width>
        <height>1028</height>
        <channel>3</channel>
    </size>
    <object>
        <name>human body</name>
        <bndbox>
            <xmin>726</xmin>
            <ymin>429</ymin>
            <xmax>776</xmax>
            <ymax>500</ymax>
        </bndbox>
    </object>
    <object>
        <name>square cage</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>200</ymin>
            <xmax>250</xmax>
            <ymax>350</ymax>
        </bndbox>
    </object>
</annotation>
"""
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "00001.xml"
            xml_path.write_text(xml_content, encoding="utf-8")
            result = parse_uatd_xml(xml_path)
            self.assertTrue(result.ok)
            assert result.annotation is not None
            self.assertEqual(result.annotation.width, 1024)
            self.assertEqual(result.annotation.height, 1028)
            self.assertEqual(result.annotation.channels, 3)
            self.assertEqual(result.annotation.sonar.frequency, "1200k")
            self.assertAlmostEqual(result.annotation.sonar.range_m or 0.0, 10.0014, places=4)
            self.assertEqual(len(result.annotation.objects), 2)
            self.assertEqual(result.annotation.objects[0].name, "human body")
            self.assertEqual(result.annotation.objects[1].name, "square cage")

    def test_parse_malformed_xml_reports_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_xml = Path(tmp) / "bad.xml"
            bad_xml.write_text("<annotation><unclosed>", encoding="utf-8")
            res = parse_uatd_xml(bad_xml)
            self.assertFalse(res.ok)
            self.assertIsNotNone(res.error)

    def test_xyxy_yolo_roundtrip(self) -> None:
        xc, yc, bw, bh = xyxy_to_yolo(100, 200, 300, 500, img_width=1000, img_height=1000)
        self.assertAlmostEqual(xc, 0.2, places=6)
        self.assertAlmostEqual(yc, 0.35, places=6)
        self.assertAlmostEqual(bw, 0.2, places=6)
        self.assertAlmostEqual(bh, 0.3, places=6)
        x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, 1000, 1000)
        self.assertAlmostEqual(x1, 100.0, places=4)
        self.assertAlmostEqual(y1, 200.0, places=4)
        self.assertAlmostEqual(x2, 300.0, places=4)
        self.assertAlmostEqual(y2, 500.0, places=4)

    def test_bbox_validation_and_clamping(self) -> None:
        oob = validate_bbox_xyxy(-5, 10, 105, 50, img_width=100, img_height=100)
        codes = {i.code for i in oob}
        self.assertIn("negative_coordinates", codes)
        self.assertIn("exceeds_image_bounds", codes)

        clamped = clamp_bbox_xyxy(-5, 10, 105, 50, img_width=100, img_height=100)
        self.assertEqual(clamped, (0.0, 10.0, 100.0, 50.0))
        self.assertEqual(validate_bbox_xyxy(*clamped, img_width=100, img_height=100), [])

        inverted = validate_bbox_xyxy(50, 50, 40, 50, img_width=100, img_height=100)
        inv_codes = {i.code for i in inverted}
        self.assertIn("inverted_or_zero_width", inv_codes)
        self.assertIn("inverted_or_zero_height", inv_codes)

    def test_scale_and_iou(self) -> None:
        self.assertEqual(scale_category(500.0), "small")
        self.assertEqual(scale_category(4000.0), "medium")
        self.assertEqual(scale_category(12000.0), "large")

        a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64)
        b = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float64)
        iou = compute_iou_matrix(a, b)
        self.assertAlmostEqual(iou[0, 0], 1.0, places=6)
        self.assertAlmostEqual(iou[0, 1], 25.0 / 175.0, places=6)
        self.assertAlmostEqual(iou[1, 0], 0.0, places=6)

    def test_stratified_splitter_preserves_rare_classes_and_determinism(self) -> None:
        items = []
        # 40 frequent class 0 items, 20 class 1 items, 6 rare class 5 items
        for i in range(40):
            items.append(ImageSplitItem(f"f_{i:03d}", (0,), "1200k" if i % 2 == 0 else "720k"))
        for i in range(20):
            items.append(ImageSplitItem(f"m_{i:03d}", (1, 0), "1200k"))
        for i in range(6):
            items.append(ImageSplitItem(f"r_{i:03d}", (5,), "1200k"))

        split_a = stratified_train_val_split(items, val_ratio=0.2, seed=42)
        split_b = stratified_train_val_split(items, val_ratio=0.2, seed=42)

        self.assertEqual(split_a.train_ids, split_b.train_ids)
        self.assertEqual(split_a.val_ids, split_b.val_ids)
        self.assertEqual(set(split_a.train_ids) & set(split_a.val_ids), set())
        self.assertEqual(len(split_a.train_ids) + len(split_a.val_ids), len(items))
        # Rare class 5 must appear in BOTH train and val
        self.assertGreaterEqual(split_a.train_class_counts.get(5, 0), 1)
        self.assertGreaterEqual(split_a.val_class_counts.get(5, 0), 1)


if __name__ == "__main__":
    unittest.main()
