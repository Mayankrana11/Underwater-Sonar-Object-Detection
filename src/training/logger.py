"""Structured experiment logging with persistent Google Drive synchronization."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.io_utils import ensure_dir, sync_directory, write_json, write_yaml
from src.utils.reproducibility import collect_runtime_info


class ExperimentLogger:
    """Logs experiment metadata, hyperparameters, and per-epoch metrics to disk & Drive."""

    def __init__(
        self,
        experiment_name: str,
        local_dir: Path | str,
        persistent_dir: Path | str,
        save_json: bool = True,
        save_csv: bool = True,
    ) -> None:
        self.experiment_name = experiment_name
        self.local_dir = ensure_dir(local_dir)
        self.persistent_dir = ensure_dir(persistent_dir)
        self.save_json = save_json
        self.save_csv = save_csv

        self.started_at = datetime.now(timezone.utc).isoformat()
        self.metrics_history: List[Dict[str, Any]] = []

        self._jsonl_path = self.local_dir / "epoch_metrics.jsonl"
        self._csv_path = self.local_dir / "epoch_metrics.csv"
        self._summary_path = self.local_dir / "experiment_summary.json"

    def log_experiment_start(
        self,
        train_config: Dict[str, Any],
        path_config: Dict[str, Any],
        dataset_info: Dict[str, Any],
    ) -> Path:
        """Persist full config snapshot and runtime environment metadata."""
        payload = {
            "experiment_name": self.experiment_name,
            "started_at_utc": self.started_at,
            "runtime": collect_runtime_info(),
            "train_config": train_config,
            "path_config": path_config,
            "dataset_info": dataset_info,
        }
        cfg_yaml = write_yaml(train_config, self.local_dir / "train_config_snapshot.yaml")
        write_json(payload, self.local_dir / "experiment_metadata.json")
        self.sync_to_persistent()
        return cfg_yaml

    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Append one epoch's training/validation metrics to JSONL and CSV logs."""
        clean_metrics: Dict[str, Any] = {
            "epoch": int(epoch),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        for key, value in metrics.items():
            if isinstance(value, (int, float, str, bool)) or value is None:
                clean_metrics[str(key)] = value
            else:
                try:
                    clean_metrics[str(key)] = float(value)
                except (TypeError, ValueError):
                    clean_metrics[str(key)] = str(value)

        self.metrics_history.append(clean_metrics)

        if self.save_json:
            with self._jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(clean_metrics) + "\n")

        if self.save_csv:
            self._rewrite_csv()

    def _rewrite_csv(self) -> None:
        if not self.metrics_history:
            return
        all_keys: List[str] = []
        seen: set[str] = set()
        for row in self.metrics_history:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    all_keys.append(k)
        tmp = self._csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(self.metrics_history)
        tmp.replace(self._csv_path)

    def log_experiment_end(
        self,
        status: str,
        best_checkpoint: Optional[str] = None,
        final_metrics: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Path:
        """Write final experiment summary and sync all artifacts to persistent storage."""
        summary = {
            "experiment_name": self.experiment_name,
            "status": status,
            "started_at_utc": self.started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "epochs_logged": len(self.metrics_history),
            "best_checkpoint": best_checkpoint,
            "final_metrics": final_metrics or {},
            "error": error,
        }
        write_json(summary, self._summary_path)
        self.sync_to_persistent()
        return self.persistent_dir / "experiment_summary.json"

    def sync_to_persistent(self) -> int:
        """Sync local run logs and plots to persistent Google Drive directory."""
        return sync_directory(self.local_dir, self.persistent_dir)
