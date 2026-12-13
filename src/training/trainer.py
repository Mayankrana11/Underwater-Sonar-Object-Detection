"""End-to-end YOLO transfer-learning trainer for UATD sonar object detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.config.paths import PathConfig
from src.config.settings import TrainConfig
from src.data.dataset import verify_yolo_dataset_integrity
from src.models.detector import SonarDetector
from src.training.checkpoints import CheckpointManager
from src.training.logger import ExperimentLogger
from src.utils.io_utils import ensure_dir
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import resolve_device, set_global_seed


class SonarTrainer:
    """Orchestrates reproducible YOLO training with Drive checkpoint & log persistence."""

    def __init__(self, path_cfg: PathConfig, train_cfg: TrainConfig) -> None:
        self.path_cfg = path_cfg
        self.train_cfg = train_cfg
        self.train_cfg.validate()

        self.exp_name = self.train_cfg.experiment.name
        self.local_run_dir = ensure_dir(self.path_cfg.local_experiment_dir(self.exp_name))
        self.persistent_exp_dir = ensure_dir(self.path_cfg.experiment_dir(self.exp_name))

        self.logger = get_logger(
            f"uatd.trainer.{self.exp_name}",
            log_file=self.local_run_dir / "train.log",
        )
        self.checkpoint_manager = CheckpointManager(
            experiment_name=self.exp_name,
            local_run_dir=self.local_run_dir,
            persistent_checkpoints_dir=self.path_cfg.checkpoints_dir,
            max_periodic_checkpoints=self.train_cfg.checkpointing.max_periodic_checkpoints,
        )
        self.exp_logger = ExperimentLogger(
            experiment_name=self.exp_name,
            local_dir=self.local_run_dir,
            persistent_dir=self.persistent_exp_dir,
            save_json=self.train_cfg.logging.save_json_metrics,
            save_csv=self.train_cfg.logging.save_csv_metrics,
        )

    def resolve_dataset_yaml(self) -> Path:
        """Resolve the YOLO dataset YAML from train_config or central path config."""
        if self.train_cfg.data.dataset_yaml:
            return Path(self.train_cfg.data.dataset_yaml)
        return self.path_cfg.yolo_dataset_yaml()

    def build_training_plan(self, resume: bool = False) -> Dict[str, Any]:
        """Validate dataset, resolve model/device/checkpoint, and return training arguments.

        This method performs zero ML execution and can be unit-tested or used for
        `--dry-run` validation before launching GPU training in Colab.
        """
        dataset_yaml = self.resolve_dataset_yaml()
        dataset_info = verify_yolo_dataset_integrity(dataset_yaml, require_test_splits=False)

        resolved_device = resolve_device(self.train_cfg.training.device)
        resume_ckpt: Optional[Path] = None
        if resume or self.train_cfg.model.resume_checkpoint:
            resume_ckpt = self.checkpoint_manager.resolve_resume_checkpoint(
                self.train_cfg.model.resume_checkpoint
            )

        model_source = str(resume_ckpt) if resume_ckpt is not None else self.train_cfg.model.architecture

        ultralytics_kwargs = self.train_cfg.to_ultralytics_kwargs(
            dataset_yaml=dataset_yaml,
            project_dir=self.path_cfg.local_runs_dir,
            run_name=self.exp_name,
        )
        ultralytics_kwargs["device"] = resolved_device
        if resume_ckpt is not None:
            ultralytics_kwargs["resume"] = True

        return {
            "experiment_name": self.exp_name,
            "model_source": model_source,
            "resume": resume_ckpt is not None,
            "resume_checkpoint": str(resume_ckpt) if resume_ckpt else None,
            "dataset_info": dataset_info,
            "ultralytics_kwargs": ultralytics_kwargs,
            "local_run_dir": str(self.local_run_dir),
            "persistent_experiment_dir": str(self.persistent_exp_dir),
            "persistent_checkpoints_dir": str(self.checkpoint_manager.persistent_dir),
        }

    def train(self, resume: bool = False) -> Dict[str, Any]:
        """Run full transfer-learning training and persist all outputs to Drive/results."""
        set_global_seed(
            seed=self.train_cfg.experiment.seed,
            deterministic=self.train_cfg.experiment.deterministic,
        )
        plan = self.build_training_plan(resume=resume)

        self.logger.info("Experiment: %s", self.exp_name)
        self.logger.info("Model source: %s (resume=%s)", plan["model_source"], plan["resume"])
        self.logger.info("Device: %s", plan["ultralytics_kwargs"]["device"])
        self.logger.info("Local run dir: %s", self.local_run_dir)
        self.logger.info("Persistent Drive dir: %s", self.persistent_exp_dir)

        self.exp_logger.log_experiment_start(
            train_config=self.train_cfg.to_dict(),
            path_config=self.path_cfg.to_dict(),
            dataset_info=plan["dataset_info"],
        )

        detector = SonarDetector(model_source=plan["model_source"])
        sync_interval = max(1, int(self.train_cfg.checkpointing.sync_to_drive_every_n_epochs))

        def _on_fit_epoch_end(trainer: Any) -> None:
            epoch_idx = int(getattr(trainer, "epoch", 0)) + 1
            raw_metrics = getattr(trainer, "metrics", {}) or {}
            loss_items = getattr(trainer, "tloss", None)
            epoch_payload: Dict[str, Any] = dict(raw_metrics)
            if loss_items is not None:
                try:
                    epoch_payload["train_loss_mean"] = float(loss_items.mean().item())
                except Exception:
                    pass

            self.exp_logger.log_epoch(epoch=epoch_idx, metrics=epoch_payload)
            if epoch_idx % sync_interval == 0:
                self.logger.info("Epoch %d: syncing checkpoints & logs to persistent storage...", epoch_idx)
                self.checkpoint_manager.sync_checkpoints(epoch=epoch_idx, metrics=epoch_payload)
                self.exp_logger.sync_to_persistent()

        detector.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

        try:
            results = detector.train(**plan["ultralytics_kwargs"])
            final_metrics = getattr(results, "results_dict", {}) or {}
            manifest = self.checkpoint_manager.sync_checkpoints(
                epoch=self.train_cfg.training.epochs,
                metrics=final_metrics,
            )
            self.exp_logger.log_experiment_end(
                status="completed",
                best_checkpoint=manifest.get("best_checkpoint"),
                final_metrics=final_metrics,
            )
            self.logger.info("Training completed! Best checkpoint: %s", manifest.get("best_checkpoint"))
            return {
                "status": "completed",
                "checkpoint_manifest": manifest,
                "final_metrics": final_metrics,
                "persistent_experiment_dir": str(self.persistent_exp_dir),
            }
        except Exception as exc:
            self.logger.exception("Training failed with error: %s", exc)
            self.checkpoint_manager.sync_checkpoints()
            self.exp_logger.log_experiment_end(status="failed", error=str(exc))
            raise
