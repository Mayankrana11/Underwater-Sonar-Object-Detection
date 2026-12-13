"""Strongly typed configuration dataclasses for training, validation, evaluation, and inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_TRAIN_CONFIG = CONFIGS_DIR / "train_config.yaml"
DEFAULT_EVAL_CONFIG = CONFIGS_DIR / "eval_config.yaml"


@dataclass
class ExperimentConfig:
    name: str = "uatd_yolo11m_baseline"
    description: str = "Transfer learning baseline on UATD underwater sonar imagery"
    tags: List[str] = field(default_factory=lambda: ["uatd", "sonar", "object-detection"])
    seed: int = 42
    deterministic: bool = True


@dataclass
class ModelConfig:
    architecture: str = "yolo11m.pt"
    pretrained: bool = True
    freeze: int = 0
    resume_checkpoint: Optional[str] = None


@dataclass
class DataConfig:
    dataset_yaml: Optional[str] = None
    imgsz: int = 640
    rect: bool = False
    cache: Any = False
    workers: int = 4
    single_cls: bool = False


@dataclass
class TrainingParams:
    epochs: int = 100
    batch_size: int = 16
    amp: bool = True
    device: str = "auto"
    patience: int = 20
    close_mosaic: int = 10
    nbs: int = 64
    multi_scale: bool = False
    val: bool = True
    plots: bool = True


@dataclass
class OptimizerConfig:
    name: str = "AdamW"
    lr0: float = 0.001
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    cos_lr: bool = True
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1


@dataclass
class LossConfig:
    box: float = 7.5
    cls: float = 0.75
    dfl: float = 1.5


@dataclass
class AugmentationConfig:
    enabled: bool = True
    hsv_h: float = 0.005
    hsv_s: float = 0.20
    hsv_v: float = 0.30
    degrees: float = 5.0
    translate: float = 0.10
    scale: float = 0.40
    shear: float = 2.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 0.8
    mixup: float = 0.1
    copy_paste: float = 0.15
    erasing: float = 0.1


@dataclass
class CheckpointingConfig:
    save_period: int = 10
    sync_to_drive_every_n_epochs: int = 5
    max_periodic_checkpoints: int = 5


@dataclass
class LoggingConfig:
    save_json_metrics: bool = True
    save_csv_metrics: bool = True
    log_interval_epochs: int = 1
    tensorboard: bool = True
    wandb_enabled: bool = False
    wandb_project: str = "uatd-sonar-detection"


@dataclass
class TrainConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingParams = field(default_factory=TrainingParams)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    checkpointing: CheckpointingConfig = field(default_factory=CheckpointingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        """Validate training hyperparameters before starting an experiment."""
        if self.data.imgsz <= 0 or self.data.imgsz % 32 != 0:
            raise ValueError(f"imgsz must be a positive multiple of 32, got {self.data.imgsz}")
        if self.training.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.training.epochs}")
        if self.training.batch_size == 0 or self.training.batch_size < -1:
            raise ValueError(f"batch_size must be positive or -1 (auto), got {self.training.batch_size}")
        if self.optimizer.lr0 <= 0:
            raise ValueError(f"lr0 must be positive, got {self.optimizer.lr0}")
        if self.training.patience < 0:
            raise ValueError(f"patience must be >= 0, got {self.training.patience}")
        if self.model.freeze < 0:
            raise ValueError(f"freeze must be >= 0, got {self.model.freeze}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_ultralytics_kwargs(self, dataset_yaml: Path, project_dir: Path, run_name: str) -> Dict[str, Any]:
        """Convert config to keyword arguments accepted by `ultralytics.YOLO.train()`."""
        aug = self.augmentation
        kwargs: Dict[str, Any] = {
            "data": str(dataset_yaml),
            "epochs": self.training.epochs,
            "imgsz": self.data.imgsz,
            "batch": self.training.batch_size,
            "workers": self.data.workers,
            "cache": self.data.cache,
            "rect": self.data.rect,
            "single_cls": self.data.single_cls,
            "pretrained": self.model.pretrained,
            "freeze": self.model.freeze if self.model.freeze > 0 else None,
            "optimizer": self.optimizer.name,
            "lr0": self.optimizer.lr0,
            "lrf": self.optimizer.lrf,
            "momentum": self.optimizer.momentum,
            "weight_decay": self.optimizer.weight_decay,
            "cos_lr": self.optimizer.cos_lr,
            "warmup_epochs": self.optimizer.warmup_epochs,
            "warmup_momentum": self.optimizer.warmup_momentum,
            "warmup_bias_lr": self.optimizer.warmup_bias_lr,
            "box": self.loss.box,
            "cls": self.loss.cls,
            "dfl": self.loss.dfl,
            "patience": self.training.patience,
            "close_mosaic": self.training.close_mosaic,
            "nbs": self.training.nbs,
            "multi_scale": self.training.multi_scale,
            "amp": self.training.amp,
            "val": self.training.val,
            "plots": self.training.plots,
            "seed": self.experiment.seed,
            "deterministic": self.experiment.deterministic,
            "save": True,
            "save_period": self.checkpointing.save_period,
            "project": str(project_dir),
            "name": run_name,
            "exist_ok": True,
        }

        if self.training.device != "auto":
            kwargs["device"] = self.training.device

        if aug.enabled:
            kwargs.update(
                {
                    "hsv_h": aug.hsv_h,
                    "hsv_s": aug.hsv_s,
                    "hsv_v": aug.hsv_v,
                    "degrees": aug.degrees,
                    "translate": aug.translate,
                    "scale": aug.scale,
                    "shear": aug.shear,
                    "perspective": aug.perspective,
                    "flipud": aug.flipud,
                    "fliplr": aug.fliplr,
                    "mosaic": aug.mosaic,
                    "mixup": aug.mixup,
                    "copy_paste": aug.copy_paste,
                    "erasing": aug.erasing,
                }
            )
        else:
            kwargs.update(
                {
                    "hsv_h": 0.0,
                    "hsv_s": 0.0,
                    "hsv_v": 0.0,
                    "degrees": 0.0,
                    "translate": 0.0,
                    "scale": 0.0,
                    "shear": 0.0,
                    "perspective": 0.0,
                    "flipud": 0.0,
                    "fliplr": 0.0,
                    "mosaic": 0.0,
                    "mixup": 0.0,
                    "copy_paste": 0.0,
                    "erasing": 0.0,
                }
            )

        return kwargs


@dataclass
class ValidationConfig:
    split: str = "val"
    imgsz: int = 640
    batch_size: int = 16
    device: str = "auto"
    workers: int = 4
    conf_threshold: float = 0.25
    map_conf_threshold: float = 0.001
    iou_threshold: float = 0.50
    nms_iou_threshold: float = 0.60
    sweep_conf_thresholds: List[float] = field(default_factory=lambda: [0.15, 0.25, 0.35, 0.50, 0.65])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvalConfig:
    splits: List[str] = field(default_factory=lambda: ["test1", "test2"])
    imgsz: int = 640
    batch_size: int = 16
    device: str = "auto"
    workers: int = 4
    conf_threshold: float = 0.25
    map_conf_threshold: float = 0.001
    iou_threshold: float = 0.50
    nms_iou_threshold: float = 0.60
    max_det: int = 300
    half: bool = False
    augment_tta: bool = False
    rare_class_quantile: float = 0.30
    num_qualitative_samples: int = 24
    include_failure_cases: bool = True
    save_predictions_json: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceConfig:
    imgsz: int = 640
    conf_threshold: float = 0.25
    nms_iou_threshold: float = 0.50
    max_det: int = 100
    device: str = "auto"
    half: bool = False
    augment_tta: bool = False
    save_annotated_images: bool = True
    save_json: bool = True
    save_csv: bool = True
    line_width: int = 2
    show_confidence: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_dataclass(dc_cls: type, data: Optional[Dict[str, Any]]) -> Any:
    if not data:
        return dc_cls()
    valid_fields = {f.name for f in dc_cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown configuration keys for {dc_cls.__name__}: {sorted(unknown)}")
    return dc_cls(**data)


def load_train_config(config_path: Optional[Path | str] = None) -> TrainConfig:
    """Load `TrainConfig` from YAML."""
    cfg_file = Path(config_path) if config_path else DEFAULT_TRAIN_CONFIG
    if not cfg_file.exists():
        raise FileNotFoundError(f"Training config not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    cfg = TrainConfig(
        experiment=_merge_dataclass(ExperimentConfig, raw.get("experiment")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        training=_merge_dataclass(TrainingParams, raw.get("training")),
        optimizer=_merge_dataclass(OptimizerConfig, raw.get("optimizer")),
        loss=_merge_dataclass(LossConfig, raw.get("loss")),
        augmentation=_merge_dataclass(AugmentationConfig, raw.get("augmentation")),
        checkpointing=_merge_dataclass(CheckpointingConfig, raw.get("checkpointing")),
        logging=_merge_dataclass(LoggingConfig, raw.get("logging")),
    )
    cfg.validate()
    return cfg


def load_validation_config(config_path: Optional[Path | str] = None) -> ValidationConfig:
    """Load `ValidationConfig` from `eval_config.yaml`."""
    cfg_file = Path(config_path) if config_path else DEFAULT_EVAL_CONFIG
    if not cfg_file.exists():
        raise FileNotFoundError(f"Evaluation config not found: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _merge_dataclass(ValidationConfig, raw.get("validation"))


def load_eval_config(config_path: Optional[Path | str] = None) -> EvalConfig:
    """Load `EvalConfig` from `eval_config.yaml`."""
    cfg_file = Path(config_path) if config_path else DEFAULT_EVAL_CONFIG
    if not cfg_file.exists():
        raise FileNotFoundError(f"Evaluation config not found: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _merge_dataclass(EvalConfig, raw.get("evaluation"))


def load_inference_config(config_path: Optional[Path | str] = None) -> InferenceConfig:
    """Load `InferenceConfig` from `eval_config.yaml`."""
    cfg_file = Path(config_path) if config_path else DEFAULT_EVAL_CONFIG
    if not cfg_file.exists():
        raise FileNotFoundError(f"Evaluation config not found: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _merge_dataclass(InferenceConfig, raw.get("inference"))
