"""Modular PyTorch + Ultralytics YOLO detector wrapper.

Encapsulates Ultralytics behind a clean, architecture-agnostic interface so
model backbones (e.g., `yolo11n.pt`, `yolo11m.pt`, `yolov8m.pt`, custom `.yaml`)
can be swapped via configuration without changing training, evaluation, or
inference pipelines.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.config.constants import ID_TO_CLASS_NAME


@dataclass
class Detection:
    """Single predicted underwater object instance."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]

    def to_dict(self) -> Dict[str, Any]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return {
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 6),
            "bbox_xyxy": [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)],
        }


@dataclass
class ImagePrediction:
    """Structured predictions for a single sonar image."""

    image_path: str
    image_width: int
    image_height: int
    detections: List[Detection] = field(default_factory=list)
    inference_time_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "num_detections": len(self.detections),
            "inference_time_ms": self.inference_time_ms,
            "detections": [d.to_dict() for d in self.detections],
        }


class SonarDetector:
    """Wrapper over Ultralytics YOLO supporting transfer learning, validation, and inference.

    Note: The underlying Ultralytics `YOLO` model is instantiated lazily (only when
    `load()` or a runtime method is explicitly called by the user). Importing or
    constructing this wrapper never downloads weights or executes ML operations.
    """

    def __init__(
        self,
        model_source: str | Path,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.model_source = str(model_source)
        self.class_names: Dict[int, str] = dict(class_names) if class_names is not None else dict(ID_TO_CLASS_NAME)
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        """Instantiate the Ultralytics YOLO model on demand."""
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_source)
        return self._model

    def add_callback(self, event: str, callback: Callable[..., Any]) -> None:
        """Register an Ultralytics lifecycle callback (e.g., `on_fit_epoch_end`)."""
        model = self.load()
        model.add_callback(event, callback)

    def train(self, **ultralytics_kwargs: Any) -> Any:
        """Launch Ultralytics transfer learning with explicit keyword arguments."""
        model = self.load()
        return model.train(**ultralytics_kwargs)

    def validate(self, **ultralytics_kwargs: Any) -> Any:
        """Run Ultralytics validation on a configured split (`val` or `test`)."""
        model = self.load()
        return model.val(**ultralytics_kwargs)

    def predict(
        self,
        sources: Sequence[str | Path] | str | Path,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.50,
        max_det: int = 100,
        device: str = "auto",
        half: bool = False,
        augment: bool = False,
        batch_size: int = 16,
        verbose: bool = False,
    ) -> List[ImagePrediction]:
        """Run object detection on one or more sonar images and return structured results."""
        model = self.load()
        if isinstance(sources, (str, Path)):
            source_arg: Any = str(sources)
        else:
            source_arg = [str(s) for s in sources]

        predict_kwargs: Dict[str, Any] = {
            "source": source_arg,
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "max_det": max_det,
            "half": half,
            "augment": augment,
            "batch": batch_size,
            "verbose": verbose,
            "stream": True,
        }
        if device != "auto":
            predict_kwargs["device"] = device

        predictions: List[ImagePrediction] = []
        for res in model.predict(**predict_kwargs):
            orig_h, orig_w = int(res.orig_shape[0]), int(res.orig_shape[1])
            names_map = getattr(res, "names", None) or self.class_names

            detections: List[Detection] = []
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.detach().cpu().numpy()
                conf_arr = boxes.conf.detach().cpu().numpy()
                cls_arr = boxes.cls.detach().cpu().numpy().astype(int)

                for box, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
                    cname = str(names_map.get(int(cid), self.class_names.get(int(cid), f"class_{int(cid)}")))
                    detections.append(
                        Detection(
                            class_id=int(cid),
                            class_name=cname,
                            confidence=float(score),
                            bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        )
                    )

            speed = getattr(res, "speed", None)
            inf_ms = float(speed.get("inference")) if isinstance(speed, dict) and "inference" in speed else None
            predictions.append(
                ImagePrediction(
                    image_path=str(getattr(res, "path", "")),
                    image_width=orig_w,
                    image_height=orig_h,
                    detections=detections,
                    inference_time_ms=inf_ms,
                )
            )
        return predictions

    def export(self, fmt: str = "onnx", **export_kwargs: Any) -> Any:
        """Export a trained checkpoint to deployment format (ONNX, TorchScript, etc.)."""
        model = self.load()
        return model.export(format=fmt, **export_kwargs)
