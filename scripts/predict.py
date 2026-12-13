#!/usr/bin/env python3
"""Inference Script for UATD Underwater Sonar Object Detection.

Accepts a single sonar image or a directory of sonar images and predicts:
    - Objects present in each image
    - Their respective UATD categories
    - Bounding-box locations (`[xmin, ymin, xmax, ymax]`)
    - Confidence scores for each prediction

Saves structured JSON, CSV, and annotated sonar images to the configured
inference results directory (persistent Google Drive in Colab).

Usage (run manually in Google Colab):
    python scripts/predict.py --env colab --weights /content/drive/MyDrive/UATD/results/checkpoints/uatd_yolo11m_baseline/best.pt --source /path/to/sonar.bmp
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.paths import load_path_config
from src.config.settings import load_inference_config
from src.inference.predictor import SonarPredictor


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run underwater sonar object detection inference.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to trained YOLO weights (.pt).")
    parser.add_argument("--source", type=Path, required=True, help="Path to a sonar image file or directory of images.")
    parser.add_argument("--env", choices=["colab", "local"], default=None, help="Path profile override.")
    parser.add_argument("--paths-config", type=Path, default=None, help="Path to central paths.yaml.")
    parser.add_argument("--config", type=Path, default=None, help="Path to eval_config.yaml.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override inference output directory.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional subfolder name for this inference run.")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image resolution.")
    parser.add_argument("--conf", type=float, default=None, help="Confidence score threshold.")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU threshold.")
    parser.add_argument("--max-det", type=int, default=None, help="Maximum detections per image.")
    parser.add_argument("--device", type=str, default=None, help="Device selection ('auto', '0', 'cpu').")
    parser.add_argument("--no-images", action="store_true", help="Do not save annotated overlay images.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    path_cfg = load_path_config(
        config_path=args.paths_config,
        env=args.env,
        overrides={"inference_dir": args.output_dir},
    )
    inf_cfg = load_inference_config(args.config)
    if args.imgsz is not None:
        inf_cfg.imgsz = args.imgsz
    if args.conf is not None:
        inf_cfg.conf_threshold = args.conf
    if args.iou is not None:
        inf_cfg.nms_iou_threshold = args.iou
    if args.max_det is not None:
        inf_cfg.max_det = args.max_det
    if args.device is not None:
        inf_cfg.device = args.device
    if args.no_images:
        inf_cfg.save_annotated_images = False

    run_name = args.run_name or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    run_out_dir = path_cfg.inference_dir / run_name

    predictor = SonarPredictor(weights_path=args.weights, inference_cfg=inf_cfg)
    predictions = predictor.predict(source=args.source, output_dir=run_out_dir)

    summary = {
        "output_dir": str(run_out_dir),
        "num_images": len(predictions),
        "total_detections": sum(len(p.detections) for p in predictions),
        "predictions_preview": [p.to_dict() for p in predictions[:5]],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
