"""Dataset loading, YOLO label reading, YAML generation, and split-leakage verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image

from src.config.constants import ID_TO_CLASS_NAME, SUPPORTED_IMAGE_EXTENSIONS, UATD_CLASSES
from src.data.bbox_utils import yolo_to_xyxy
from src.utils.io_utils import write_yaml


@dataclass
class SampleRecord:
    """Single image + ground-truth record in a YOLO-formatted UATD split."""

    image_path: Path
    label_path: Path
    image_id: str
    split: str


def load_yolo_labels(
    label_path: Path | str,
    img_width: int,
    img_height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read a YOLO `.txt` label file into `(boxes_xyxy, class_ids)`.

    Returns:
        boxes_xyxy: float64 array of shape `(N, 4)` in pixel coordinates.
        class_ids: int64 array of shape `(N,)`.
    """
    path = Path(label_path)
    if not path.exists():
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    boxes: List[Tuple[float, float, float, float]] = []
    class_ids: List[int] = []

    with path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 5:
                raise ValueError(f"Malformed YOLO label at {path}:{line_num}: expected 5 fields, got {len(parts)}")
            cid = int(parts[0])
            xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            boxes.append(yolo_to_xyxy(xc, yc, w, h, img_width, img_height))
            class_ids.append(cid)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    return np.asarray(boxes, dtype=np.float64), np.asarray(class_ids, dtype=np.int64)


class UATDSonarDataset:
    """PyTorch-compatible dataset wrapper over a YOLO-formatted UATD split.

    Useful for custom evaluation, qualitative visualization, and dataset integrity
    checks without coupling to Ultralytics internals.
    """

    def __init__(
        self,
        yolo_root: Path | str,
        split: str,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.yolo_root = Path(yolo_root)
        self.split = split
        self.class_names = list(class_names) if class_names is not None else list(UATD_CLASSES)
        self.images_dir = self.yolo_root / "images" / split
        self.labels_dir = self.yolo_root / "labels" / split

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Split images directory not found: {self.images_dir}")

        self.records: List[SampleRecord] = []
        for img_path in sorted(self.images_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                lbl_path = self.labels_dir / f"{img_path.stem}.txt"
                self.records.append(
                    SampleRecord(
                        image_path=img_path,
                        label_path=lbl_path,
                        image_id=img_path.stem,
                        split=split,
                    )
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        with Image.open(record.image_path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            image_np = np.asarray(rgb)

        boxes_xyxy, class_ids = load_yolo_labels(record.label_path, width, height)
        class_labels = [
            self.class_names[cid] if 0 <= cid < len(self.class_names) else f"unknown_{cid}"
            for cid in class_ids.tolist()
        ]
        return {
            "image_id": record.image_id,
            "image_path": str(record.image_path),
            "label_path": str(record.label_path),
            "split": record.split,
            "image": image_np,
            "width": width,
            "height": height,
            "boxes_xyxy": boxes_xyxy,
            "class_ids": class_ids,
            "class_names": class_labels,
        }


def build_yolo_dataset_yamls(
    yolo_dataset_dir: Path | str,
    class_names: Optional[Sequence[str]] = None,
    sync_repo_config_path: Optional[Path | str] = None,
) -> Dict[str, Path]:
    """Generate the main YOLO dataset YAML and separate evaluation YAMLs for Test 1 and Test 2.

    Ultralytics' `model.val(data=..., split='test')` reads the `test` key from the
    provided YAML. Writing dedicated `uatd_test1.yaml` and `uatd_test2.yaml` files
    guarantees Test 1 and Test 2 are always evaluated strictly separately.
    """
    root = Path(yolo_dataset_dir).resolve()
    names_list = list(class_names) if class_names is not None else list(UATD_CLASSES)
    names_map = {idx: name for idx, name in enumerate(names_list)}

    main_yaml_data = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test1",
        "test1": "images/test1",
        "test2": "images/test2",
        "nc": len(names_map),
        "names": names_map,
    }
    main_yaml_path = write_yaml(main_yaml_data, root / "uatd_dataset.yaml")

    test1_yaml_data = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test1",
        "nc": len(names_map),
        "names": names_map,
    }
    test1_yaml_path = write_yaml(test1_yaml_data, root / "uatd_test1.yaml")

    test2_yaml_data = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test2",
        "nc": len(names_map),
        "names": names_map,
    }
    test2_yaml_path = write_yaml(test2_yaml_data, root / "uatd_test2.yaml")

    if sync_repo_config_path is not None:
        write_yaml(main_yaml_data, Path(sync_repo_config_path))

    return {
        "main": main_yaml_path,
        "test1": test1_yaml_path,
        "test2": test2_yaml_path,
    }


def verify_yolo_dataset_integrity(
    dataset_yaml_path: Path | str,
    require_test_splits: bool = True,
) -> Dict[str, Any]:
    """Verify YOLO dataset structure, class definitions, and strict train/val/test separation.

    Checks:
        - YAML exists and defines the expected 10 UATD classes.
        - `images/train`, `images/val` (and optionally `test1`, `test2`) exist and are non-empty.
        - `train` and `val` share zero image filenames.
        - Neither `train` nor `val` paths point into `test1` or `test2`.
    """
    yaml_path = Path(dataset_yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"YOLO dataset YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()

    train_rel = str(cfg.get("train", ""))
    val_rel = str(cfg.get("val", ""))
    if "test" in train_rel.lower() or "test" in val_rel.lower():
        raise ValueError(
            f"Data leakage guard triggered: train ('{train_rel}') or val ('{val_rel}') references a test split!"
        )

    names = cfg.get("names", {})
    if isinstance(names, list):
        names_dict = {i: n for i, n in enumerate(names)}
    else:
        names_dict = {int(k): str(v) for k, v in names.items()}

    if len(names_dict) != len(ID_TO_CLASS_NAME):
        raise ValueError(f"Expected {len(ID_TO_CLASS_NAME)} UATD classes, found {len(names_dict)}: {names_dict}")

    split_counts: Dict[str, Dict[str, int]] = {}
    splits_to_check = ["train", "val"]
    if require_test_splits:
        splits_to_check.extend(["test1", "test2"])

    split_stems: Dict[str, set[str]] = {}
    for split_name in splits_to_check:
        img_dir = root / "images" / split_name
        lbl_dir = root / "labels" / split_name
        if not img_dir.exists():
            raise FileNotFoundError(f"Missing YOLO images directory for split '{split_name}': {img_dir}")
        if not lbl_dir.exists():
            raise FileNotFoundError(f"Missing YOLO labels directory for split '{split_name}': {lbl_dir}")

        imgs = {p.stem for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS}
        lbls = {p.stem for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}
        if not imgs:
            raise ValueError(f"YOLO split '{split_name}' contains 0 images at {img_dir}")
        missing_lbls = imgs - lbls
        if missing_lbls:
            raise ValueError(
                f"YOLO split '{split_name}' has {len(missing_lbls)} images without label files "
                f"(first 5: {sorted(missing_lbls)[:5]})"
            )
        split_stems[split_name] = imgs
        split_counts[split_name] = {"images": len(imgs), "labels": len(lbls)}

    train_val_overlap = split_stems["train"].intersection(split_stems["val"])
    if train_val_overlap:
        raise ValueError(
            f"Data leakage detected: {len(train_val_overlap)} image stems appear in both train and val!"
        )

    return {
        "dataset_yaml": str(yaml_path),
        "dataset_root": str(root),
        "num_classes": len(names_dict),
        "names": names_dict,
        "splits": split_counts,
    }
