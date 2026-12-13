"""Centralized path configuration supporting Google Colab and local environments."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml


DEFAULT_PATHS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"
REPO_ROOT = Path(__file__).resolve().parents[2]


def is_colab_runtime() -> bool:
    """Return True if running inside a Google Colab runtime."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    try:
        import google.colab  # type: ignore[import-not-found]  # noqa: F401

        return True
    except ImportError:
        return False


def detect_environment(explicit_env: Optional[str] = None) -> str:
    """Determine active runtime environment ('colab' or 'local').

    Priority:
        1. Explicit CLI/function override (`explicit_env`)
        2. Environment variable `UATD_ENV`
        3. Automatic Google Colab detection
    """
    candidate = explicit_env or os.environ.get("UATD_ENV")
    if candidate:
        normalized = candidate.strip().lower()
        if normalized not in {"colab", "local"}:
            raise ValueError(f"Unsupported environment '{candidate}'. Expected 'colab' or 'local'.")
        return normalized
    return "colab" if is_colab_runtime() else "local"


def _resolve_path(raw_path: str, base_dir: Path, preserve_posix: bool = False) -> Path:
    """Resolve an absolute or repo-relative path string."""
    if not raw_path:
        return base_dir
    expanded_str = os.path.expandvars(os.path.expanduser(raw_path))
    if preserve_posix and expanded_str.startswith("/"):
        return Path(expanded_str)
    expanded = Path(expanded_str)
    if expanded.is_absolute():
        return expanded
    return (base_dir / expanded).resolve()


@dataclass
class PathConfig:
    """Strongly typed path configuration for the entire UATD ML pipeline."""

    environment: str
    repo_root: Path
    repo_url: str
    google_drive_folder_url: str
    google_drive_folder_id: str
    archives: Dict[str, str]
    official_splits: Dict[str, str]
    images_subdir: str
    annotations_subdir: str
    image_extensions: Tuple[str, ...]
    annotation_extension: str

    drive_mount_root: Optional[Path]
    drive_archives_dir: Path
    workspace_root: Path
    extracted_dataset_dir: Path
    yolo_dataset_dir: Path
    local_runs_dir: Path
    results_dir: Path
    audit_dir: Path
    conversion_dir: Path
    experiments_dir: Path
    checkpoints_dir: Path
    evaluation_dir: Path
    inference_dir: Path
    logs_dir: Path

    raw_config: Dict[str, Any] = field(default_factory=dict, repr=False)

    def split_dir(self, split_key: str) -> Path:
        """Return the extracted raw directory for an official UATD split."""
        if split_key not in self.official_splits:
            raise KeyError(
                f"Unknown official split '{split_key}'. Expected one of {list(self.official_splits)}."
            )
        return self.extracted_dataset_dir / self.official_splits[split_key]

    def split_images_dir(self, split_key: str) -> Path:
        """Return the raw images directory for an official UATD split."""
        return self.split_dir(split_key) / self.images_subdir

    def split_annotations_dir(self, split_key: str) -> Path:
        """Return the raw annotations directory for an official UATD split."""
        return self.split_dir(split_key) / self.annotations_subdir

    def yolo_dataset_yaml(self) -> Path:
        """Return the resolved YOLO dataset YAML path inside the converted dataset directory."""
        return self.yolo_dataset_dir / "uatd_dataset.yaml"

    def yolo_split_yaml(self, split_name: str) -> Path:
        """Return a split-specific YOLO evaluation YAML (e.g., for test1 or test2)."""
        return self.yolo_dataset_dir / f"uatd_{split_name}.yaml"

    def experiment_dir(self, experiment_name: str) -> Path:
        """Return persistent experiment output directory."""
        return self.experiments_dir / experiment_name

    def local_experiment_dir(self, experiment_name: str) -> Path:
        """Return fast local run directory (ephemeral in Colab)."""
        return self.local_runs_dir / experiment_name

    def ensure_output_dirs(self) -> None:
        """Create standard persistent output directories if they do not exist."""
        for directory in (
            self.results_dir,
            self.audit_dir,
            self.conversion_dir,
            self.experiments_dir,
            self.checkpoints_dir,
            self.evaluation_dir,
            self.inference_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize resolved paths to plain strings for logging and reports."""
        return {
            "environment": self.environment,
            "repo_root": str(self.repo_root),
            "repo_url": self.repo_url,
            "google_drive_folder_url": self.google_drive_folder_url,
            "google_drive_folder_id": self.google_drive_folder_id,
            "drive_mount_root": str(self.drive_mount_root) if self.drive_mount_root else None,
            "drive_archives_dir": str(self.drive_archives_dir),
            "workspace_root": str(self.workspace_root),
            "extracted_dataset_dir": str(self.extracted_dataset_dir),
            "yolo_dataset_dir": str(self.yolo_dataset_dir),
            "local_runs_dir": str(self.local_runs_dir),
            "results_dir": str(self.results_dir),
            "audit_dir": str(self.audit_dir),
            "conversion_dir": str(self.conversion_dir),
            "experiments_dir": str(self.experiments_dir),
            "checkpoints_dir": str(self.checkpoints_dir),
            "evaluation_dir": str(self.evaluation_dir),
            "inference_dir": str(self.inference_dir),
            "logs_dir": str(self.logs_dir),
        }


def load_path_config(
    config_path: Optional[Path | str] = None,
    env: Optional[str] = None,
    overrides: Optional[Dict[str, Optional[Path | str]]] = None,
) -> PathConfig:
    """Load central path configuration from YAML with optional environment and CLI overrides.

    Args:
        config_path: Path to `paths.yaml`. Defaults to `configs/paths.yaml`.
        env: Environment profile ('colab' or 'local'). Auto-detected when None.
        overrides: Optional dict overriding individual path fields (e.g.
            `extracted_dataset_dir`, `yolo_dataset_dir`, `results_dir`, `audit_dir`).
    """
    cfg_file = Path(config_path) if config_path else DEFAULT_PATHS_CONFIG
    if not cfg_file.exists():
        raise FileNotFoundError(f"Central path configuration not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    active_env = detect_environment(env)
    env_cfg = raw.get("environments", {}).get(active_env)
    if not env_cfg:
        raise KeyError(f"Environment profile '{active_env}' missing in {cfg_file}")

    repo_cfg = raw.get("repository", {})
    ds_cfg = raw.get("dataset", {})

    base_dir = REPO_ROOT if active_env == "local" else Path("/")
    preserve_posix = active_env == "colab"

    def pick(key: str) -> str:
        env_var = f"UATD_{key.upper()}"
        if overrides and overrides.get(key) is not None:
            return str(overrides[key])
        if os.environ.get(env_var):
            return os.environ[env_var]
        return str(env_cfg.get(key, ""))

    results_dir = _resolve_path(pick("results_dir"), base_dir, preserve_posix=preserve_posix)

    # If results_dir was overridden explicitly without overriding its subdirs, rebase them
    results_overridden = bool(
        (overrides and overrides.get("results_dir") is not None)
        or os.environ.get("UATD_RESULTS_DIR")
    )

    def pick_result_subdir(key: str, default_leaf: str) -> Path:
        env_var = f"UATD_{key.upper()}"
        if overrides and overrides.get(key) is not None:
            return _resolve_path(str(overrides[key]), base_dir, preserve_posix=preserve_posix)
        if os.environ.get(env_var):
            return _resolve_path(os.environ[env_var], base_dir, preserve_posix=preserve_posix)
        if results_overridden:
            return results_dir / default_leaf
        return _resolve_path(str(env_cfg.get(key, "")), base_dir, preserve_posix=preserve_posix)

    drive_mount_raw = pick("drive_mount_root")
    drive_mount_root = (
        _resolve_path(drive_mount_raw, base_dir, preserve_posix=preserve_posix) if drive_mount_raw else None
    )

    return PathConfig(
        environment=active_env,
        repo_root=REPO_ROOT,
        repo_url=str(repo_cfg.get("url", "")),
        google_drive_folder_url=str(ds_cfg.get("google_drive_folder_url", "")),
        google_drive_folder_id=str(ds_cfg.get("google_drive_folder_id", "")),
        archives=dict(ds_cfg.get("archives", {})),
        official_splits=dict(ds_cfg.get("official_splits", {})),
        images_subdir=str(ds_cfg.get("images_subdir", "images")),
        annotations_subdir=str(ds_cfg.get("annotations_subdir", "annotations")),
        image_extensions=tuple(ext.lower() for ext in ds_cfg.get("image_extensions", [".bmp"])),
        annotation_extension=str(ds_cfg.get("annotation_extension", ".xml")).lower(),
        drive_mount_root=drive_mount_root,
        drive_archives_dir=_resolve_path(pick("drive_archives_dir"), base_dir, preserve_posix=preserve_posix),
        workspace_root=_resolve_path(pick("workspace_root"), base_dir, preserve_posix=preserve_posix),
        extracted_dataset_dir=_resolve_path(pick("extracted_dataset_dir"), base_dir, preserve_posix=preserve_posix),
        yolo_dataset_dir=_resolve_path(pick("yolo_dataset_dir"), base_dir, preserve_posix=preserve_posix),
        local_runs_dir=_resolve_path(pick("local_runs_dir"), base_dir, preserve_posix=preserve_posix),
        results_dir=results_dir,
        audit_dir=pick_result_subdir("audit_dir", "dataset_audit"),
        conversion_dir=pick_result_subdir("conversion_dir", "annotation_conversion"),
        experiments_dir=pick_result_subdir("experiments_dir", "experiments"),
        checkpoints_dir=pick_result_subdir("checkpoints_dir", "checkpoints"),
        evaluation_dir=pick_result_subdir("evaluation_dir", "evaluation"),
        inference_dir=pick_result_subdir("inference_dir", "inference"),
        logs_dir=pick_result_subdir("logs_dir", "logs"),
        raw_config=raw,
    )
