#!/usr/bin/env python3
"""Google Colab Dataset Extraction & Persistence Setup Helper.

Prepares the fast ephemeral Colab workspace (`/content/UATD/extracted_dataset`)
from the three UATD zip archives stored in Google Drive:
    - UATD_Training.zip
    - UATD_Test_1.zip
    - UATD_Test_2.zip

Also ensures persistent Google Drive output folders exist under:
    /content/drive/MyDrive/UATD/results

Supports two archive acquisition modes:
    1. Local/Mounted Google Drive directory (`--archives-dir /content/drive/MyDrive/UATD/archives`)
    2. Direct download from the shared Google Drive folder URL via `gdown` (`--download-from-shared-link`)

Usage (run manually in Google Colab after mounting Google Drive):
    python scripts/setup_colab_dataset.py --env colab --archives-dir /content/drive/MyDrive/UATD/archives
    python scripts/setup_colab_dataset.py --env colab --download-from-shared-link
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.paths import PathConfig, load_path_config
from src.utils.io_utils import ensure_dir
from src.utils.logging_utils import get_logger


def _normalize_extracted_split_dir(extracted_root: Path, expected_split_name: str) -> Path:
    """Normalize nested zip structures so `<extracted_root>/<expected_split_name>/{images,annotations}` exists."""
    target_dir = extracted_root / expected_split_name
    if (target_dir / "images").exists() and (target_dir / "annotations").exists():
        return target_dir

    # Handle case where zip contained an extra nested folder (e.g., UATD_Training/UATD_Training/images)
    nested = target_dir / expected_split_name
    if (nested / "images").exists() and (nested / "annotations").exists():
        for child in list(nested.iterdir()):
            dst = target_dir / child.name
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            shutil.move(str(child), str(dst))
        nested.rmdir()
        return target_dir

    return target_dir


def extract_archive(zip_path: Path, extracted_root: Path, expected_split_name: str, force: bool = False) -> Path:
    """Extract a single UATD zip archive into `extracted_root` safely."""
    target_dir = extracted_root / expected_split_name
    if (target_dir / "images").exists() and (target_dir / "annotations").exists() and not force:
        return target_dir

    if not zip_path.exists():
        raise FileNotFoundError(f"Expected UATD archive not found: {zip_path}")

    ensure_dir(extracted_root)
    with zipfile.ZipFile(zip_path, "r") as zf:
        top_names = {Path(m).parts[0] for m in zf.namelist() if Path(m).parts}
        if expected_split_name in top_names:
            zf.extractall(extracted_root)
        else:
            ensure_dir(target_dir)
            zf.extractall(target_dir)

    return _normalize_extracted_split_dir(extracted_root, expected_split_name)


def setup_colab_dataset(
    path_cfg: PathConfig,
    archives_dir: Optional[Path] = None,
    download_from_shared_link: bool = False,
    force_extract: bool = False,
) -> Dict[str, str]:
    """Ensure persistent results directories exist and extract all three UATD archives."""
    logger = get_logger("uatd.setup_colab_dataset")
    path_cfg.ensure_output_dirs()
    logger.info("Verified persistent results directory: %s", path_cfg.results_dir)

    src_archives_dir = Path(archives_dir) if archives_dir else path_cfg.drive_archives_dir

    if download_from_shared_link:
        src_archives_dir = ensure_dir(path_cfg.workspace_root / "downloaded_archives")
        logger.info(
            "Downloading UATD archives from shared Google Drive folder (%s) into %s...",
            path_cfg.google_drive_folder_url,
            src_archives_dir,
        )
        cmd = [
            sys.executable,
            "-m",
            "gdown",
            "--folder",
            path_cfg.google_drive_folder_url,
            "-O",
            str(src_archives_dir),
            "--remaining-ok",
        ]
        subprocess.run(cmd, check=True)

    extracted_paths: Dict[str, str] = {}
    for split_key, archive_name in path_cfg.archives.items():
        official_name = path_cfg.official_splits[split_key]
        zip_path = src_archives_dir / archive_name
        # Search one level deeper in case gdown created a subfolder
        if not zip_path.exists() and src_archives_dir.exists():
            matches = list(src_archives_dir.rglob(archive_name))
            if matches:
                zip_path = matches[0]

        logger.info("Extracting %s -> %s/%s ...", zip_path, path_cfg.extracted_dataset_dir, official_name)
        out_dir = extract_archive(
            zip_path=zip_path,
            extracted_root=path_cfg.extracted_dataset_dir,
            expected_split_name=official_name,
            force=force_extract,
        )
        extracted_paths[split_key] = str(out_dir)

    logger.info("All UATD archives extracted successfully: %s", extracted_paths)
    return extracted_paths


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract UATD zip archives for Google Colab execution.")
    parser.add_argument("--env", choices=["colab", "local"], default="colab", help="Path profile.")
    parser.add_argument("--paths-config", type=Path, default=None, help="Path to central paths.yaml.")
    parser.add_argument("--archives-dir", type=Path, default=None, help="Directory containing UATD_*.zip archives.")
    parser.add_argument(
        "--download-from-shared-link",
        action="store_true",
        help="Download zip archives directly from the configured Google Drive shared link using gdown.",
    )
    parser.add_argument("--force", action="store_true", help="Re-extract even if target directories already exist.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    path_cfg = load_path_config(config_path=args.paths_config, env=args.env)
    setup_colab_dataset(
        path_cfg=path_cfg,
        archives_dir=args.archives_dir,
        download_from_shared_link=args.download_from_shared_link,
        force_extract=args.force,
    )


if __name__ == "__main__":
    main()
