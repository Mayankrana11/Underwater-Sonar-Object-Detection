#!/usr/bin/env python3
"""Validation Script for UATD Underwater Sonar Object Detection.

Evaluates a trained checkpoint STRICTLY on the validation split (`val`), which
is derived exclusively from `UATD_Training`. Supports confidence threshold
sweeps to tune operating thresholds for macro F1 (accounting for class imbalance)
without ever touching `UATD_Test_1` or `UATD_Test_2`.

Usage (run manually in Google Colab):
    python scripts/validate.py --env colab --weights /content/drive/MyDrive/UATD/results/checkpoints/uatd_yolo11m_baseline/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.paths import load_path_config
from src.config.settings import load_validation_config
from src.evaluation.evaluator import SonarEvaluator


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a trained YOLO model strictly on the UATD val split.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to trained YOLO weights (.pt).")
    parser.add_argument("--env", choices=["colab", "local"], default=None, help="Path profile override.")
    parser.add_argument("--paths-config", type=Path, default=None, help="Path to central paths.yaml.")
    parser.add_argument("--config", type=Path, default=None, help="Path to eval_config.yaml.")
    parser.add_argument("--yolo-dir", type=Path, default=None, help="Override YOLO dataset directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override validation output directory.")
    parser.add_argument("--run-tag", type=str, default=None, help="Optional tag prefix for output subdirectory.")
    parser.add_argument("--imgsz", type=int, default=None, help="Evaluation image resolution.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size.")
    parser.add_argument("--conf", type=float, default=None, help="Operating confidence threshold.")
    parser.add_argument("--iou", type=float, default=None, help="IoU threshold for matching.")
    parser.add_argument("--device", type=str, default=None, help="Device selection ('auto', '0', 'cpu').")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    path_cfg = load_path_config(
        config_path=args.paths_config,
        env=args.env,
        overrides={
            "yolo_dataset_dir": args.yolo_dir,
            "evaluation_dir": args.output_dir,
        },
    )
    val_cfg = load_validation_config(args.config)
    if args.imgsz is not None:
        val_cfg.imgsz = args.imgsz
    if args.batch_size is not None:
        val_cfg.batch_size = args.batch_size
    if args.conf is not None:
        val_cfg.conf_threshold = args.conf
    if args.iou is not None:
        val_cfg.iou_threshold = args.iou
    if args.device is not None:
        val_cfg.device = args.device

    evaluator = SonarEvaluator(
        weights_path=args.weights,
        path_cfg=path_cfg,
        output_root=path_cfg.evaluation_dir,
    )
    summary = evaluator.validate_with_threshold_sweep(val_cfg=val_cfg, run_tag=args.run_tag)
    print(json.dumps(summary["best_conf_by_macro_f1"], indent=2))


if __name__ == "__main__":
    main()
