"""Synthetic unit tests for detection metrics, visualizations, config, checkpointing, and logging.

Uses pure synthetic tensors/arrays and dummy files — never downloads weights or runs ML training.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.config.paths import load_path_config
from src.config.settings import load_eval_config, load_inference_config, load_train_config, load_validation_config
from src.evaluation.metrics import GroundTruthSample, PredictionSample, evaluate_detections
from src.evaluation.visualizer import (
    plot_confusion_matrix,
    plot_per_class_metrics,
    plot_precision_recall_curves,
    plot_qualitative_predictions,
)
from src.training.checkpoints import CheckpointManager
from src.training.logger import ExperimentLogger


class TestMetricsConfigAndPersistence(unittest.TestCase):
    def test_load_all_yaml_configs(self) -> None:
        colab_paths = load_path_config(env="colab")
        self.assertEqual(str(colab_paths.extracted_dataset_dir).replace("\\", "/"), "/content/UATD/extracted_dataset")
        self.assertEqual(str(colab_paths.results_dir).replace("\\", "/"), "/content/drive/MyDrive/UATD/results")

        local_paths = load_path_config(env="local")
        self.assertEqual(local_paths.environment, "local")
        self.assertEqual(local_paths.audit_dir.name, "dataset_audit")

        train_cfg = load_train_config()
        train_cfg.validate()
        kwargs = train_cfg.to_ultralytics_kwargs(
            dataset_yaml=Path("uatd_dataset.yaml"),
            project_dir=Path("runs"),
            run_name="test_run",
        )
        self.assertEqual(kwargs["epochs"], train_cfg.training.epochs)
        self.assertEqual(kwargs["imgsz"], train_cfg.data.imgsz)
        self.assertEqual(kwargs["optimizer"], train_cfg.optimizer.name)

        val_cfg = load_validation_config()
        eval_cfg = load_eval_config()
        inf_cfg = load_inference_config()
        self.assertEqual(val_cfg.split, "val")
        self.assertEqual(eval_cfg.splits, ["test1", "test2"])
        self.assertGreater(inf_cfg.conf_threshold, 0.0)

    def test_evaluation_metrics_perfect_and_imperfect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img1 = tmp_path / "img1.bmp"
            img2 = tmp_path / "img2.bmp"
            Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(img1)
            Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(img2)

            gts = [
                GroundTruthSample(
                    image_id="img1",
                    image_path=str(img1),
                    boxes_xyxy=np.array([[10, 10, 40, 40], [50, 50, 80, 80]], dtype=np.float64),
                    class_ids=np.array([0, 5], dtype=np.int64),
                ),
                GroundTruthSample(
                    image_id="img2",
                    image_path=str(img2),
                    boxes_xyxy=np.array([[15, 15, 45, 45]], dtype=np.float64),
                    class_ids=np.array([0], dtype=np.int64),
                ),
            ]
            # Perfect predictions on img1 class 0 & class 5, plus 1 FP on img2 class 0 and missed GT on img2
            preds = [
                PredictionSample(
                    image_id="img1",
                    boxes_xyxy=np.array([[10, 10, 40, 40], [50, 50, 80, 80]], dtype=np.float64),
                    scores=np.array([0.95, 0.88], dtype=np.float64),
                    class_ids=np.array([0, 5], dtype=np.int64),
                ),
                PredictionSample(
                    image_id="img2",
                    boxes_xyxy=np.array([[60, 60, 90, 90]], dtype=np.float64),
                    scores=np.array([0.70], dtype=np.float64),
                    class_ids=np.array([0], dtype=np.int64),
                ),
            ]

            res = evaluate_detections(
                ground_truths=gts,
                predictions=preds,
                split_name="synthetic_test1",
                conf_threshold=0.25,
                iou_threshold=0.50,
            )

            # Class 5 (metal bucket) has 1 TP, 0 FP, 0 FN -> AP50 = 1.0, F1 = 1.0
            self.assertAlmostEqual(res.per_class["metal bucket"]["ap50"], 1.0, places=5)
            self.assertAlmostEqual(res.per_class["metal bucket"]["f1"], 1.0, places=5)
            # Class 0 (ball) has 1 TP, 1 FP, 1 FN -> Precision=0.5, Recall=0.5, F1=0.5
            self.assertAlmostEqual(res.per_class["ball"]["precision"], 0.5, places=5)
            self.assertAlmostEqual(res.per_class["ball"]["recall"], 0.5, places=5)
            self.assertAlmostEqual(res.per_class["ball"]["f1"], 0.5, places=5)
            # Confusion matrix shape must be (11, 11)
            self.assertEqual(res.confusion_matrix.shape, (11, 11))
            # Imbalance analysis must populate rare vs frequent classes
            self.assertIn("rare_classes", res.imbalance_analysis)

            # Verify all visualization helpers execute cleanly on synthetic results
            plot_dir = tmp_path / "plots"
            plot_confusion_matrix(res.confusion_matrix, res.confusion_labels, plot_dir / "cm.png")
            plot_per_class_metrics(res, plot_dir / "per_class.png")
            plot_precision_recall_curves(res, plot_dir / "pr.png")
            qual_paths = plot_qualitative_predictions(
                ground_truths=gts,
                predictions=preds,
                per_image_errors=res.per_image_errors,
                output_dir=plot_dir / "qual",
                conf_threshold=0.25,
                num_samples=2,
            )
            self.assertTrue((plot_dir / "cm.png").exists())
            self.assertTrue((plot_dir / "per_class.png").exists())
            self.assertTrue((plot_dir / "pr.png").exists())
            self.assertGreaterEqual(len(qual_paths), 1)

    def test_checkpoint_manager_and_experiment_logger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            local_run = tmp_path / "local_runs" / "exp1"
            weights_dir = local_run / "weights"
            weights_dir.mkdir(parents=True)
            persistent_ckpts = tmp_path / "drive" / "checkpoints"
            persistent_exp = tmp_path / "drive" / "experiments" / "exp1"

            # Create dummy binary weight files (not real models)
            (weights_dir / "best.pt").write_bytes(b"best_weights")
            (weights_dir / "last.pt").write_bytes(b"last_weights")
            for ep in (5, 10, 15, 20):
                (weights_dir / f"epoch{ep}.pt").write_bytes(f"ep_{ep}".encode("utf-8"))

            ckpt_mgr = CheckpointManager(
                experiment_name="exp1",
                local_run_dir=local_run,
                persistent_checkpoints_dir=persistent_ckpts,
                max_periodic_checkpoints=2,
            )
            manifest = ckpt_mgr.sync_checkpoints(epoch=20, metrics={"mAP50": 0.82})
            self.assertTrue(ckpt_mgr.persistent_best_path.exists())
            self.assertTrue(ckpt_mgr.persistent_last_path.exists())
            # Should keep only the 2 newest periodic checkpoints: epoch15.pt and epoch20.pt
            self.assertEqual(manifest["periodic_checkpoints"], ["epoch15.pt", "epoch20.pt"])
            self.assertEqual(ckpt_mgr.resolve_resume_checkpoint(), ckpt_mgr.persistent_last_path)

            exp_logger = ExperimentLogger(
                experiment_name="exp1",
                local_dir=local_run,
                persistent_dir=persistent_exp,
            )
            exp_logger.log_experiment_start(
                train_config={"epochs": 20},
                path_config={"environment": "colab"},
                dataset_info={"num_classes": 10},
            )
            exp_logger.log_epoch(1, {"train_loss": 1.2, "val_mAP50": 0.45})
            exp_logger.log_epoch(2, {"train_loss": 0.9, "val_mAP50": 0.62})
            summary_path = exp_logger.log_experiment_end(status="completed", best_checkpoint=str(ckpt_mgr.persistent_best_path))

            self.assertTrue(summary_path.exists())
            self.assertTrue((persistent_exp / "epoch_metrics.jsonl").exists())
            self.assertTrue((persistent_exp / "epoch_metrics.csv").exists())
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary_data["epochs_logged"], 2)
            self.assertEqual(summary_data["status"], "completed")


if __name__ == "__main__":
    unittest.main()
