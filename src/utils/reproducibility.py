"""Reproducibility seeding and device resolution helpers."""

from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def resolve_device(requested_device: str = "auto") -> str:
    """Resolve device specification ('auto', '0', 'cpu', etc.) to an Ultralytics-compatible string."""
    req = str(requested_device).strip()
    if req.lower() != "auto":
        return req
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
    except ImportError:
        pass
    return "cpu"


def collect_runtime_info() -> Dict[str, Any]:
    """Collect lightweight hardware and software metadata for experiment logs."""
    info: Dict[str, Any] = {
        "python_version": os.sys.version.split()[0],
        "platform": os.sys.platform,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_count"] = int(torch.cuda.device_count())
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except ImportError:
        info["torch_version"] = None
        info["cuda_available"] = False

    try:
        import ultralytics

        info["ultralytics_version"] = getattr(ultralytics, "__version__", "unknown")
    except ImportError:
        info["ultralytics_version"] = None

    return info
