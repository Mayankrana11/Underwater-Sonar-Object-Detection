"""Inference runner for predicting underwater objects from sonar imagery."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from src.config.constants import SUPPORTED_IMAGE_EXTENSIONS
from src.config.settings import InferenceConfig
from src.evaluation.visualizer import draw_predictions_on_image
from src.models.detector import ImagePrediction, SonarDetector
from src.utils.io_utils import ensure_dir, write_csv, write_json
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import resolve_device


def collect_image_inputs(source: Path | str | Sequence[Path | str]) -> List[Path]:
    """Collect image file paths from a single file, directory, or sequence of paths."""
    if isinstance(source, (str, Path)):
        src_path = Path(source)
        if not src_path.exists():
            raise FileNotFoundError(f"Inference input path does not exist: {src_path}")
        if src_path.is_file():
            return [src_path]
        if src_path.is_dir():
            imgs = sorted(
                p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            if not imgs:
                raise ValueError(f"No supported sonar images found in directory: {src_path}")
            return imgs
        raise ValueError(f"Unsupported input path: {src_path}")

    collected: List[Path] = []
    for item in source:
        collected.extend(collect_image_inputs(item))
    return collected


class SonarPredictor:
    """Accepts sonar images and outputs predicted categories, bounding boxes, and confidence scores."""

    def __init__(
        self,
        weights_path: Path | str,
        inference_cfg: Optional[InferenceConfig] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.cfg = inference_cfg or InferenceConfig()
        self.detector = SonarDetector(model_source=self.weights_path)
        self.logger = get_logger("uatd.predictor")

    def predict(
        self,
        source: Path | str | Sequence[Path | str],
        output_dir: Optional[Path | str] = None,
    ) -> List[ImagePrediction]:
        """Run detection on sonar image(s) and optionally persist annotated overlays + JSON/CSV."""
        image_paths = collect_image_inputs(source)
        resolved_device = resolve_device(self.cfg.device)
        self.logger.info("Running inference on %d sonar image(s) using %s", len(image_paths), self.weights_path)

        predictions = self.detector.predict(
            sources=image_paths,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf_threshold,
            iou=self.cfg.nms_iou_threshold,
            max_det=self.cfg.max_det,
            device=resolved_device,
            half=self.cfg.half,
            augment=self.cfg.augment_tta,
            verbose=False,
        )

        if output_dir is not None:
            self.save_outputs(predictions, Path(output_dir))

        return predictions

    def save_outputs(self, predictions: Sequence[ImagePrediction], output_dir: Path) -> Dict[str, Any]:
        """Persist annotated images, structured JSON, and flat CSV detection table."""
        out_dir = ensure_dir(output_dir)
        saved: Dict[str, Any] = {"output_dir": str(out_dir)}

        if self.cfg.save_json:
            payload = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "weights_path": str(self.weights_path),
                "conf_threshold": self.cfg.conf_threshold,
                "nms_iou_threshold": self.cfg.nms_iou_threshold,
                "num_images": len(predictions),
                "results": [p.to_dict() for p in predictions],
            }
            saved["json"] = str(write_json(payload, out_dir / "predictions.json"))

        if self.cfg.save_csv:
            rows: List[Dict[str, Any]] = []
            for pred in predictions:
                if not pred.detections:
                    rows.append(
                        {
                            "image_path": pred.image_path,
                            "image_width": pred.image_width,
                            "image_height": pred.image_height,
                            "class_id": "",
                            "class_name": "",
                            "confidence": "",
                            "xmin": "",
                            "ymin": "",
                            "xmax": "",
                            "ymax": "",
                        }
                    )
                for det in pred.detections:
                    x1, y1, x2, y2 = det.bbox_xyxy
                    rows.append(
                        {
                            "image_path": pred.image_path,
                            "image_width": pred.image_width,
                            "image_height": pred.image_height,
                            "class_id": det.class_id,
                            "class_name": det.class_name,
                            "confidence": round(det.confidence, 6),
                            "xmin": round(x1, 2),
                            "ymin": round(y1, 2),
                            "xmax": round(x2, 2),
                            "ymax": round(y2, 2),
                        }
                    )
            saved["csv"] = str(write_csv(rows, out_dir / "predictions.csv"))

        if self.cfg.save_annotated_images:
            vis_dir = ensure_dir(out_dir / "annotated_images")
            vis_count = 0
            for pred in predictions:
                img_path = Path(pred.image_path)
                if not img_path.exists():
                    continue
                with Image.open(img_path) as raw:
                    rendered = draw_predictions_on_image(
                        raw,
                        pred.detections,
                        line_width=self.cfg.line_width,
                        show_confidence=self.cfg.show_confidence,
                    )
                rendered.save(vis_dir / f"{img_path.stem}_pred.png")
                vis_count += 1
            saved["annotated_images_dir"] = str(vis_dir)
            saved["annotated_images_count"] = vis_count

        return saved
