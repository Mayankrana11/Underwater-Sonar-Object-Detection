#!/usr/bin/env python3
"""Configurable Training Script for UATD Underwater Sonar Object Detection.

Supports PyTorch + Ultralytics YOLO transfer learning with full CLI overrides
over `configs/train_config.yaml`, deterministic seeding, checkpoint management,
experiment logging, and automatic Google Drive persistence in Colab.

Usage (run manually in Google Colab):
    python scripts/train.py --env colab --config configs/train_config.yaml
    python scripts/train.py --env colab --model yolo11s.pt --imgsz 640 --batch-size 16 --epochs 80 --lr0 0.001 --optimizer AdamW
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
from src.config.settings import TrainConfig, load_train_config
from src.training.trainer import SonarTrainer


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO object detector on the UATD sonar dataset.")

    # Environment & config files
    parser.add_argument("--env", choices=["colab", "local"], default=None, help="Path profile override.")
    parser.add_argument("--paths-config", type=Path, default=None, help="Path to central paths.yaml.")
    parser.add_argument("--config", type=Path, default=None, help="Path to train_config.yaml.")
    parser.add_argument("--dataset-yaml", type=Path, default=None, help="Override YOLO dataset YAML path.")
    parser.add_argument("--results-dir", type=Path, default=None, help="Override persistent results directory.")

    # Experiment & reproducibility
    parser.add_argument("--name", type=str, default=None, help="Experiment name.")
    parser.add_argument("--seed", type=int, default=None, help="Global random seed.")
    parser.add_argument("--no-deterministic", action="store_true", help="Disable deterministic cuDNN mode.")

    # Model architecture & transfer learning
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model architecture or weights (e.g., yolo11n.pt, yolo11s.pt, yolo11m.pt, yolov8m.pt).",
    )
    parser.add_argument("--no-pretrained", action="store_true", help="Train from scratch instead of pretrained weights.")
    parser.add_argument("--freeze", type=int, default=None, help="Number of backbone layers to freeze.")
    parser.add_argument("--resume", action="store_true", help="Resume training from last saved checkpoint.")
    parser.add_argument("--resume-checkpoint", type=Path, default=None, help="Explicit checkpoint path to resume from.")

    # Core training hyperparameters
    parser.add_argument("--imgsz", type=int, default=None, help="Input image resolution (multiple of 32).")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (-1 for auto batch).")
    parser.add_argument("--epochs", type=int, default=None, help="Total training epochs.")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience (epochs).")
    parser.add_argument("--device", type=str, default=None, help="Device selection ('auto', '0', '0,1', 'cpu').")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader worker count.")
    parser.add_argument("--no-amp", action="store_true", help="Disable Automatic Mixed Precision.")
    parser.add_argument("--rect", action="store_true", help="Enable rectangular training batches.")

    # Optimizer & LR schedule
    parser.add_argument(
        "--optimizer",
        type=str,
        default=None,
        choices=["auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp"],
        help="Optimizer choice.",
    )
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=None, help="Final OneCycle/Cosine LR factor.")
    parser.add_argument("--weight-decay", type=float, default=None, help="Optimizer weight decay.")

    # Data augmentation controls
    aug_group = parser.add_mutually_exclusive_group()
    aug_group.add_argument("--augment", dest="augment", action="store_true", help="Enable data augmentation.")
    aug_group.add_argument("--no-augment", dest="augment", action="store_false", help="Disable data augmentation.")
    parser.set_defaults(augment=None)
    parser.add_argument("--mosaic", type=float, default=None, help="Mosaic augmentation probability [0, 1].")
    parser.add_argument("--copy-paste", type=float, default=None, help="Copy-paste augmentation probability [0, 1].")
    parser.add_argument("--mixup", type=float, default=None, help="MixUp augmentation probability [0, 1].")
    parser.add_argument("--fliplr", type=float, default=None, help="Horizontal flip probability [0, 1].")

    # Checkpointing & validation
    parser.add_argument("--save-period", type=int, default=None, help="Save periodic checkpoint every N epochs.")
    parser.add_argument("--sync-every", type=int, default=None, help="Sync checkpoints/logs to Drive every N epochs.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs & dataset paths and print the resolved training plan without training.",
    )
    return parser.parse_args(argv)


def apply_cli_overrides(cfg: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    """Apply explicit CLI flags on top of YAML-loaded `TrainConfig`."""
    if args.name is not None:
        cfg.experiment.name = args.name
    if args.seed is not None:
        cfg.experiment.seed = args.seed
    if args.no_deterministic:
        cfg.experiment.deterministic = False

    if args.model is not None:
        cfg.model.architecture = args.model
    if args.no_pretrained:
        cfg.model.pretrained = False
    if args.freeze is not None:
        cfg.model.freeze = args.freeze
    if args.resume_checkpoint is not None:
        cfg.model.resume_checkpoint = str(args.resume_checkpoint)

    if args.dataset_yaml is not None:
        cfg.data.dataset_yaml = str(args.dataset_yaml)
    if args.imgsz is not None:
        cfg.data.imgsz = args.imgsz
    if args.workers is not None:
        cfg.data.workers = args.workers
    if args.rect:
        cfg.data.rect = True

    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.patience is not None:
        cfg.training.patience = args.patience
    if args.device is not None:
        cfg.training.device = args.device
    if args.no_amp:
        cfg.training.amp = False

    if args.optimizer is not None:
        cfg.optimizer.name = args.optimizer
    if args.lr0 is not None:
        cfg.optimizer.lr0 = args.lr0
    if args.lrf is not None:
        cfg.optimizer.lrf = args.lrf
    if args.weight_decay is not None:
        cfg.optimizer.weight_decay = args.weight_decay

    if args.augment is not None:
        cfg.augmentation.enabled = args.augment
    if args.mosaic is not None:
        cfg.augmentation.mosaic = args.mosaic
    if args.copy_paste is not None:
        cfg.augmentation.copy_paste = args.copy_paste
    if args.mixup is not None:
        cfg.augmentation.mixup = args.mixup
    if args.fliplr is not None:
        cfg.augmentation.fliplr = args.fliplr

    if args.save_period is not None:
        cfg.checkpointing.save_period = args.save_period
    if args.sync_every is not None:
        cfg.checkpointing.sync_to_drive_every_n_epochs = args.sync_every

    cfg.validate()
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    path_cfg = load_path_config(
        config_path=args.paths_config,
        env=args.env,
        overrides={"results_dir": args.results_dir},
    )
    train_cfg = load_train_config(args.config)
    train_cfg = apply_cli_overrides(train_cfg, args)

    trainer = SonarTrainer(path_cfg=path_cfg, train_cfg=train_cfg)
    if args.dry_run:
        plan = trainer.build_training_plan(resume=args.resume)
        print(json.dumps(plan, indent=2, default=str))
        return

    trainer.train(resume=args.resume)


if __name__ == "__main__":
    main()
