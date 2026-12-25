"""Local person detection wrapper powered by Ultralytics YOLO."""

from __future__ import annotations

import numpy as np

from accountability.zones import Detection


PERSON_CLASS_ID = 0


class PersonDetector:
    """Runs YOLO person detection locally and returns normalized Detection boxes."""

    def __init__(self, model_name: str = "yolo11n.pt", imgsz: int = 640) -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed. Run `pip install -r requirements.txt` "
                "to enable local person detection."
            ) from exc

        self.model_name = model_name
        self.imgsz = imgsz
        self._model = YOLO(model_name)

    def detect(
        self,
        frame: np.ndarray,
        min_confidence: float = 0.15,
        roi: tuple[float, float, float, float] | None = None,
    ) -> list[Detection]:
        """Run YOLO person detection on the full frame or a normalized ROI (x1, y1, x2, y2)."""
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            return []

        if roi is not None:
            rx1 = max(0, min(width - 1, int(np.floor(roi[0] * width))))
            ry1 = max(0, min(height - 1, int(np.floor(roi[1] * height))))
            rx2 = max(rx1 + 1, min(width, int(np.ceil(roi[2] * width))))
            ry2 = max(ry1 + 1, min(height, int(np.ceil(roi[3] * height))))
            source = frame[ry1:ry2, rx1:rx2]
            offset_x, offset_y = rx1, ry1
        else:
            source = frame
            offset_x, offset_y = 0, 0

        results = self._model.predict(
            source=source,
            classes=[PERSON_CLASS_ID],
            conf=min_confidence,
            imgsz=self.imgsz,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy_list = boxes.xyxy.cpu().numpy()
            conf_list = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), conf in zip(xyxy_list, conf_list):
                detections.append(
                    Detection(
                        x1=max(0.0, min(1.0, (float(x1) + offset_x) / width)),
                        y1=max(0.0, min(1.0, (float(y1) + offset_y) / height)),
                        x2=max(0.0, min(1.0, (float(x2) + offset_x) / width)),
                        y2=max(0.0, min(1.0, (float(y2) + offset_y) / height)),
                        confidence=float(conf),
                    )
                )
        return detections
