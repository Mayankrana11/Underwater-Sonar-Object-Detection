"""Canonical constants for the UATD (Underwater Acoustic Target Detection) dataset."""

from __future__ import annotations

from typing import Dict, Tuple

# Canonical 10 UATD object categories verified directly from official XML annotations.
# Sorted alphabetically for deterministic numerical ID mapping.
UATD_CLASSES: Tuple[str, ...] = (
    "ball",
    "circle cage",
    "cube",
    "cylinder",
    "human body",
    "metal bucket",
    "plane",
    "rov",
    "square cage",
    "tyre",
)

NUM_CLASSES: int = len(UATD_CLASSES)

CLASS_NAME_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(UATD_CLASSES)}
ID_TO_CLASS_NAME: Dict[int, str] = {idx: name for idx, name in enumerate(UATD_CLASSES)}

# Official UATD directory names
OFFICIAL_SPLITS: Dict[str, str] = {
    "train": "UATD_Training",
    "test1": "UATD_Test_1",
    "test2": "UATD_Test_2",
}

# Supported image extensions (UATD ships .bmp images)
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")

# Distinct, high-contrast RGB palette for sonar bounding-box visualization
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "ball": (255, 99, 71),        # Tomato red
    "circle cage": (0, 212, 255), # Bright cyan
    "cube": (50, 205, 50),        # Lime green
    "cylinder": (255, 215, 0),    # Gold
    "human body": (255, 64, 180), # Magenta
    "metal bucket": (255, 140, 0),# Dark orange
    "plane": (147, 112, 219),     # Medium purple
    "rov": (0, 255, 160),         # Spring mint
    "square cage": (70, 160, 255),# Sky blue
    "tyre": (240, 230, 140),      # Khaki yellow
}

# COCO-style bounding-box area scale thresholds (in pixels^2)
BBOX_AREA_SMALL_MAX: float = 32.0 * 32.0
BBOX_AREA_MEDIUM_MAX: float = 96.0 * 96.0
