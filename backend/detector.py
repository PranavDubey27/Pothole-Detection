"""Latest Ultralytics YOLO26 inference engine for potholes and road/vehicle objects."""

from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Literal

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent.parent / "data" / "ultralytics_config"),
)

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import ultralytics

DetectionMode = Literal["pothole_only", "dual_road", "all_objects"]

ROAD_CONTEXT_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "train",
    "truck",
    "traffic light",
    "stop sign",
}

SEVERITY_COLORS_BGR = {
    "critical": (68, 68, 239),   # Red #ef4444
    "moderate": (11, 158, 245),  # Amber #f59e0b
    "low": (129, 185, 16),       # Emerald #10b981
    "context": (246, 130, 59),   # Blue #3b82f6
}


def compute_pothole_severity(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    confidence: float,
) -> tuple[str, float]:
    """
    Score pothole severity ('low', 'moderate', 'critical') from relative box size,
    proximity in lower vehicle/mobile FOV, and confidence.
    """
    area_ratio = max(0.0, ((x2 - x1) * (y2 - y1)) / max(1.0, float(img_w * img_h)))
    bottom_proximity = min(1.0, max(0.0, y2 / max(1.0, float(img_h))))

    # Larger area and closer to bottom of dashcam/mobile frame = higher risk
    risk_score = (area_ratio * 12.0) + (bottom_proximity * 0.45) + (confidence * 0.25)

    if area_ratio >= 0.045 or (area_ratio >= 0.02 and bottom_proximity >= 0.72) or risk_score >= 0.95:
        return "critical", round(min(1.0, risk_score), 3)
    if area_ratio >= 0.014 or bottom_proximity >= 0.58 or risk_score >= 0.62:
        return "moderate", round(min(1.0, risk_score), 3)
    return "low", round(min(1.0, risk_score), 3)


def estimate_lane_zone(cx: float, img_w: int) -> str:
    """Estimate horizontal position relative to vehicle/camera heading."""
    norm_x = cx / max(1.0, float(img_w))
    if norm_x < 0.33:
        return "left"
    if norm_x > 0.67:
        return "right"
    return "center"


@dataclass
class DetectionConfig:
    mode: DetectionMode = "dual_road"
    conf: float = 0.28
    road_conf: float = 0.35
    iou: float = 0.45
    imgsz: int = 640


class PotholeYoloEngine:
    """Thread-safe wrapper around Ultralytics YOLO26 pothole & road-context models."""

    def __init__(self, pothole_weights: Path, road_weights: Path) -> None:
        self.device = "0" if torch.cuda.is_available() else "cpu"
        self.device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.pothole_weights = pothole_weights
        self.road_weights = road_weights

        self._lock = threading.Lock()
        self.pothole_model = YOLO(str(pothole_weights))
        self.road_model = YOLO(str(road_weights))

        # Warm up both models with tiny dummy image so first live frame is fast
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        self.pothole_model.predict(dummy, imgsz=320, verbose=False, device=self.device)
        self.road_model.predict(dummy, imgsz=320, verbose=False, device=self.device)

    def metadata(self) -> dict:
        return {
            "ultralytics_version": ultralytics.__version__,
            "architecture": "YOLO26",
            "pothole_model": self.pothole_weights.name,
            "road_context_model": self.road_weights.name,
            "device": self.device_label,
            "cuda_available": torch.cuda.is_available(),
            "pothole_classes": list(self.pothole_model.names.values()),
        }

    def predict_frame(self, frame_bgr: np.ndarray, config: DetectionConfig) -> dict:
        """Run YOLO26 inference on a BGR OpenCV frame and return structured detections."""
        t0 = time.perf_counter()
        img_h, img_w = frame_bgr.shape[:2]
        detections: list[dict] = []

        with self._lock:
            pothole_results = self.pothole_model.predict(
                frame_bgr,
                conf=config.conf,
                iou=config.iou,
                imgsz=config.imgsz,
                verbose=False,
                device=self.device,
            )

            road_results = None
            if config.mode in ("dual_road", "all_objects"):
                road_results = self.road_model.predict(
                    frame_bgr,
                    conf=config.road_conf,
                    iou=config.iou,
                    imgsz=config.imgsz,
                    verbose=False,
                    device=self.device,
                )

        if pothole_results and len(pothole_results[0].boxes) > 0:
            boxes = pothole_results[0].boxes
            names = pothole_results[0].names
            for i in range(len(boxes)):
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
                conf = float(boxes.conf[i].item())
                cls_id = int(boxes.cls[i].item())
                label = str(names.get(cls_id, "pothole"))
                severity, risk_score = compute_pothole_severity(x1, y1, x2, y2, img_w, img_h, conf)
                zone = estimate_lane_zone((x1 + x2) / 2.0, img_w)
                detections.append(
                    {
                        "id": f"p_{i}",
                        "label": label,
                        "category": "pothole",
                        "confidence": round(conf, 4),
                        "severity": severity,
                        "risk_score": risk_score,
                        "lane_zone": zone,
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "bbox_norm": [
                            round(x1 / img_w, 4),
                            round(y1 / img_h, 4),
                            round(x2 / img_w, 4),
                            round(y2 / img_h, 4),
                        ],
                    }
                )

        if road_results and len(road_results[0].boxes) > 0:
            boxes = road_results[0].boxes
            names = road_results[0].names
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                label = str(names.get(cls_id, "object"))
                if config.mode == "dual_road" and label not in ROAD_CONTEXT_CLASSES:
                    continue
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
                conf = float(boxes.conf[i].item())
                zone = estimate_lane_zone((x1 + x2) / 2.0, img_w)
                detections.append(
                    {
                        "id": f"r_{i}",
                        "label": label,
                        "category": "road_object",
                        "confidence": round(conf, 4),
                        "severity": "context",
                        "risk_score": round(conf, 3),
                        "lane_zone": zone,
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "bbox_norm": [
                            round(x1 / img_w, 4),
                            round(y1 / img_h, 4),
                            round(x2 / img_w, 4),
                            round(y2 / img_h, 4),
                        ],
                    }
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        potholes = [d for d in detections if d["category"] == "pothole"]
        road_objs = [d for d in detections if d["category"] == "road_object"]

        return {
            "width": img_w,
            "height": img_h,
            "latency_ms": latency_ms,
            "pothole_count": len(potholes),
            "road_object_count": len(road_objs),
            "detections": detections,
        }

    @staticmethod
    def annotate_frame(frame_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
        """Draw bounding boxes and labels onto a copy of the BGR frame."""
        canvas = frame_bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            sev = det.get("severity", "low")
            color = SEVERITY_COLORS_BGR.get(sev, (16, 185, 129))
            thickness = 3 if det["category"] == "pothole" else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            conf_pct = int(round(det["confidence"] * 100))
            if det["category"] == "pothole":
                text = f"{det['label'].upper()} {conf_pct}% [{sev.upper()}]"
            else:
                text = f"{det['label']} {conf_pct}%"

            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y1 = max(0, y1 - th - 10)
            label_y2 = max(th + 10, y1)
            cv2.rectangle(canvas, (x1, label_y1), (x1 + tw + 10, label_y2), color, -1)
            cv2.putText(
                canvas,
                text,
                (x1 + 5, label_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return canvas

    @staticmethod
    def encode_jpeg(frame_bgr: np.ndarray, quality: int = 85) -> bytes:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise ValueError("Failed to encode frame as JPEG")
        return buf.tobytes()

    @staticmethod
    def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid or unsupported image data")
        return img
