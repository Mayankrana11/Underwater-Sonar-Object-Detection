#!/usr/bin/env python3
"""Official Evaluation Script for UATD Underwater Sonar Object Detection.

Evaluates a trained YOLO model STRICTLY SEPARATELY on official `UATD_Test_1`
(`test1`) and `UATD_Test_2` (`test2`) splits, generating:
    - Precision, Recall, F1 (macro, micro, support-weighted, per-class)
    - mAP@50, mAP@50:95, support-weighted mAP, and per-class AP
    - Class-imbalance diagnostics (rare vs frequent classes)
    - Raw & normalized Confusion Matrices (including background FP/FN)
    - Precision-Recall curves and qualitative GT vs Prediction overlays
    - Side-by-side Test 1 vs Test 2 comparison summary

Usage (run manually in Google Colab):
    python scripts/evaluate.py --env colab --weights /content/drive/MyDrive/UATD/results/checkpoints/uatd_yolo11m_baseline/best.pt --splits test1 test2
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
from src.config.settings import load_eval_config
from src.evaluation.evaluator import SonarEvaluator


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLO detector separately on official UATD Test 1 and Test 2."
    )
    parser.add_argument("--weights", type=Path, required=True, help="Path to trained YOLO weights (.pt).")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["val", "test1", "test2"],
        default=None,
        help="Splits to evaluate separately (default from eval_config.yaml: test1 test2).",
    )
    parser.add_argument("--env", choices=["colab", "local"], default=None, help="Path profile override.")
    parser.add_argument("--paths-config", type=Path, default=None, help="Path to central paths.yaml.")
    parser.add_argument("--config", type=Path, default=None, help="Path to eval_config.yaml.")
    parser.add_argument("--yolo-dir", type=Path, default=None, help="Override YOLO dataset directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override evaluation output directory.")
    parser.add_argument("--run-tag", type=str, default=None, help="Optional tag prefix (e.g. experiment name).")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image resolution.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size.")
    parser.add_argument("--conf", type=float, default=None, help="Operating confidence threshold for P/R/F1 & CM.")
    parser.add_argument("--iou", type=float, default=None, help="IoU threshold for matching.")
    parser.add_argument("--device", type=str, default=None, help="Device selection ('auto', '0', 'cpu').")
    parser.add_argument("--num-qualitative", type=int, default=None, help="Number of qualitative samples to save.")
    parser.add_argument("--tta", action="store_true", help="Enable test-time augmentation during evaluation.")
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
    eval_cfg = load_eval_config(args.config)
    if args.splits is not None:
        eval_cfg.splits = list(args.splits)
    if args.imgsz is not None:
        eval_cfg.imgsz = args.imgsz
    if args.batch_size is not None:
        eval_cfg.batch_size = args.batch_size
    if args.conf is not None:
        eval_cfg.conf_threshold = args.conf
    if args.iou is not None:
        eval_cfg.iou_threshold = args.iou
    if args.device is not None:
        eval_cfg.device = args.device
    if args.num_qualitative is not None:
        eval_cfg.num_qualitative_samples = args.num_qualitative
    if args.tta:
        eval_cfg.augment_tta = True

    evaluator = SonarEvaluator(
        weights_path=args.weights,
        path_cfg=path_cfg,
        output_root=path_cfg.evaluation_dir,
    )
    results = evaluator.evaluate_official_tests(eval_cfg=eval_cfg, run_tag=args.run_tag)
    printable = {split: res.to_summary_dict()["overall"] for split, res in results.items()}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
