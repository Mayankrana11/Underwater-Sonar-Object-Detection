"""Checkpoint management with persistent Google Drive synchronization."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.io_utils import ensure_dir, safe_copy_file, write_json


EPOCH_WEIGHT_PATTERN = re.compile(r"^epoch(\d+)\.pt$")


class CheckpointManager:
    """Manages local (ephemeral Colab) and persistent (Google Drive) model checkpoints.

    Responsibilities:
        - Resolve resume checkpoints (`last.pt` or explicit path) across Drive & local storage.
        - Sync `best.pt`, `last.pt`, and periodic `epoch*.pt` weights to persistent Drive.
        - Prune old periodic checkpoints to prevent filling Google Drive quota.
        - Maintain a machine-readable `checkpoint_manifest.json`.
    """

    def __init__(
        self,
        experiment_name: str,
        local_run_dir: Path | str,
        persistent_checkpoints_dir: Path | str,
        max_periodic_checkpoints: int = 5,
    ) -> None:
        self.experiment_name = experiment_name
        self.local_run_dir = Path(local_run_dir)
        self.local_weights_dir = self.local_run_dir / "weights"
        self.persistent_dir = ensure_dir(Path(persistent_checkpoints_dir) / experiment_name)
        self.max_periodic_checkpoints = max(0, int(max_periodic_checkpoints))
        self.manifest_path = self.persistent_dir / "checkpoint_manifest.json"

    @property
    def persistent_best_path(self) -> Path:
        return self.persistent_dir / "best.pt"

    @property
    def persistent_last_path(self) -> Path:
        return self.persistent_dir / "last.pt"

    def resolve_resume_checkpoint(self, explicit_checkpoint: Optional[str | Path] = None) -> Optional[Path]:
        """Locate the checkpoint to resume from (explicit path -> persistent last.pt -> local last.pt)."""
        if explicit_checkpoint:
            ckpt = Path(explicit_checkpoint)
            if not ckpt.exists():
                raise FileNotFoundError(f"Requested resume checkpoint does not exist: {ckpt}")
            return ckpt

        if self.persistent_last_path.exists():
            return self.persistent_last_path

        local_last = self.local_weights_dir / "last.pt"
        if local_last.exists():
            return local_last

        return None

    def sync_checkpoints(
        self,
        epoch: Optional[int] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Copy available checkpoints from local run weights dir into persistent storage."""
        synced_files: List[str] = []

        if self.local_weights_dir.exists():
            for filename in ("best.pt", "last.pt"):
                src = self.local_weights_dir / filename
                if src.exists():
                    safe_copy_file(src, self.persistent_dir / filename)
                    synced_files.append(filename)

            # Sync periodic epoch checkpoints
            periodic_files = sorted(
                (p for p in self.local_weights_dir.iterdir() if EPOCH_WEIGHT_PATTERN.match(p.name)),
                key=lambda p: int(EPOCH_WEIGHT_PATTERN.match(p.name).group(1)),  # type: ignore[union-attr]
            )
            for p in periodic_files:
                dst = self.persistent_dir / p.name
                if not dst.exists() or dst.stat().st_size != p.stat().st_size:
                    safe_copy_file(p, dst)
                    synced_files.append(p.name)

        pruned = self.prune_periodic_checkpoints()

        manifest = {
            "experiment_name": self.experiment_name,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "last_synced_epoch": epoch,
            "best_checkpoint": str(self.persistent_best_path) if self.persistent_best_path.exists() else None,
            "last_checkpoint": str(self.persistent_last_path) if self.persistent_last_path.exists() else None,
            "periodic_checkpoints": [p.name for p in self.list_periodic_checkpoints()],
            "synced_files_last_pass": synced_files,
            "pruned_files_last_pass": pruned,
            "latest_metrics": metrics or {},
        }
        write_json(manifest, self.manifest_path)
        return manifest

    def list_periodic_checkpoints(self) -> List[Path]:
        """Return periodic `epoch<N>.pt` checkpoints stored in persistent dir sorted by epoch."""
        if not self.persistent_dir.exists():
            return []
        matches = [p for p in self.persistent_dir.iterdir() if EPOCH_WEIGHT_PATTERN.match(p.name)]
        return sorted(
            matches,
            key=lambda p: int(EPOCH_WEIGHT_PATTERN.match(p.name).group(1)),  # type: ignore[union-attr]
        )

    def prune_periodic_checkpoints(self) -> List[str]:
        """Keep at most `max_periodic_checkpoints` most recent periodic weights in persistent storage."""
        if self.max_periodic_checkpoints <= 0:
            return []
        periodic = self.list_periodic_checkpoints()
        if len(periodic) <= self.max_periodic_checkpoints:
            return []

        to_remove = periodic[: len(periodic) - self.max_periodic_checkpoints]
        removed_names: List[str] = []
        for ckpt in to_remove:
            ckpt.unlink(missing_ok=True)
            removed_names.append(ckpt.name)
        return removed_names
