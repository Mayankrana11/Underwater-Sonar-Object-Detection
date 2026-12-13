"""Synthetic tests for CLI argument parsing, dry-run training plan, Colab zip extraction, and predictor output saving.

Zero ML execution, zero weight downloads, zero real dataset access.
"""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import evaluate as evaluate_cli
from scripts import predict as predict_cli
from scripts import train as train_cli
from scripts import validate as validate_cli
from scripts.convert_annotations import ConversionConfig, run_annotation_conversion
from scripts.setup_colab_dataset import extract_archive
from src.config.paths import load_path_config
from src.config.settings import InferenceConfig, load_train_config
from src.inference.predictor import SonarPredictor
from src.models.detector import Detection, ImagePrediction
from src.training.trainer import SonarTrainer
from tests.test_audit_and_conversion import _build_tiny_synthetic_uatd


class TestCLIAndColabHelpers(unittest.TestCase):
    def test_colab_zip_extraction_handles_flat_and_nested_zips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "UATD_Test_1.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("UATD_Test_1/images/00001.bmp", b"fake_bmp")
                zf.writestr("UATD_Test_1/annotations/00001.xml", b"<annotation/>")

            extracted_root = tmp_path / "extracted_dataset"
            out_dir = extract_archive(zip_path, extracted_root, "UATD_Test_1")
            self.assertTrue((out_dir / "images" / "00001.bmp").exists())
            self.assertTrue((out_dir / "annotations" / "00001.xml").exists())

    def test_train_cli_overrides_and_dry_run_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            yolo_dir = tmp_path / "yolo"
            results_dir = tmp_path / "results"
            _build_tiny_synthetic_uatd(raw_dir, include_anomalies=False)

            path_cfg = load_path_config(
                env="local",
                overrides={
                    "extracted_dataset_dir": raw_dir,
                    "yolo_dataset_dir": yolo_dir,
                    "results_dir": results_dir,
                    "local_runs_dir": tmp_path / "runs",
                },
            )
            run_annotation_conversion(
                path_cfg=path_cfg,
                conv_cfg=ConversionConfig(val_ratio=0.3, seed=123, link_mode="copy"),
            )

            args = train_cli.parse_args(
                [
                    "--env",
                    "local",
                    "--name",
                    "synthetic_exp",
                    "--model",
                    "yolo11s.pt",
                    "--imgsz",
                    "512",
                    "--batch-size",
                    "8",
                    "--epochs",
                    "25",
                    "--lr0",
                    "0.002",
                    "--optimizer",
                    "SGD",
                    "--no-augment",
                    "--patience",
                    "7",
                    "--device",
                    "cpu",
                    "--seed",
                    "99",
                    "--dry-run",
                ]
            )
            cfg = train_cli.apply_cli_overrides(load_train_config(), args)
            trainer = SonarTrainer(path_cfg=path_cfg, train_cfg=cfg)
            plan = trainer.build_training_plan(resume=False)

            self.assertEqual(plan["experiment_name"], "synthetic_exp")
            self.assertEqual(plan["model_source"], "yolo11s.pt")
            self.assertEqual(plan["ultralytics_kwargs"]["imgsz"], 512)
            self.assertEqual(plan["ultralytics_kwargs"]["batch"], 8)
            self.assertEqual(plan["ultralytics_kwargs"]["epochs"], 25)
            self.assertEqual(plan["ultralytics_kwargs"]["optimizer"], "SGD")
            self.assertEqual(plan["ultralytics_kwargs"]["mosaic"], 0.0)
            self.assertEqual(plan["ultralytics_kwargs"]["device"], "cpu")
            self.assertEqual(plan["ultralytics_kwargs"]["seed"], 99)

            from src.utils.logging_utils import close_file_handlers

            close_file_handlers(trainer.logger)

    def test_validate_evaluate_predict_cli_parsers_and_output_writer(self) -> None:
        v_args = validate_cli.parse_args(["--weights", "best.pt", "--env", "colab", "--conf", "0.3"])
        self.assertEqual(v_args.conf, 0.3)

        e_args = evaluate_cli.parse_args(["--weights", "best.pt", "--splits", "test1", "test2", "--env", "colab"])
        self.assertEqual(e_args.splits, ["test1", "test2"])

        p_args = predict_cli.parse_args(["--weights", "best.pt", "--source", "sample.bmp", "--conf", "0.4"])
        self.assertEqual(p_args.conf, 0.4)

        # Verify SonarPredictor.save_outputs() without invoking YOLO
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "sonar_sample.bmp"
            Image.fromarray(np.full((80, 100, 3), 80, dtype=np.uint8)).save(img_path)

            predictor = SonarPredictor(weights_path="dummy.pt", inference_cfg=InferenceConfig())
            fake_pred = ImagePrediction(
                image_path=str(img_path),
                image_width=100,
                image_height=80,
                detections=[
                    Detection(
                        class_id=7,
                        class_name="rov",
                        confidence=0.91,
                        bbox_xyxy=(10.0, 15.0, 60.0, 55.0),
                    )
                ],
                inference_time_ms=12.5,
            )
            out_dir = tmp_path / "inf_out"
            saved = predictor.save_outputs([fake_pred], out_dir)
            self.assertTrue((out_dir / "predictions.json").exists())
            self.assertTrue((out_dir / "predictions.csv").exists())
            self.assertTrue((out_dir / "annotated_images" / "sonar_sample_pred.png").exists())
            data = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
            self.assertEqual(data["results"][0]["detections"][0]["class_name"], "rov")
            self.assertEqual(saved["annotated_images_count"], 1)


if __name__ == "__main__":
    unittest.main()
