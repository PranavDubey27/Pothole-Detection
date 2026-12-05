"""Download and verify latest Ultralytics YOLO26 models for pothole and road object detection."""

import os
from pathlib import Path
import shutil

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent / "data" / "ultralytics_config"),
)

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def ensure_models() -> dict[str, Path]:
    """Download YOLO26 pothole and COCO road-context models if not already cached."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    pothole_dest = MODELS_DIR / "yolo26_pothole.pt"
    if not pothole_dest.exists():
        print("Downloading YOLO26 pothole detection weights (DanielsStulpe/pothole-detection)...")
        cached = hf_hub_download(
            repo_id="DanielsStulpe/pothole-detection",
            filename="yolo26_best.pt",
        )
        shutil.copy2(cached, pothole_dest)
        print(f"Saved pothole model to {pothole_dest}")
    else:
        print(f"Pothole model already present: {pothole_dest}")

    coco_dest = MODELS_DIR / "yolo26n.pt"
    if not coco_dest.exists():
        print("Downloading official Ultralytics YOLO26n weights...")
        # YOLO('yolo26n.pt') downloads into current working directory if not found
        model = YOLO(str(coco_dest))
        _ = model.names
        print(f"Saved YOLO26n model to {coco_dest}")
    else:
        print(f"YOLO26n model already present: {coco_dest}")

    # Verify both models load cleanly
    p_model = YOLO(str(pothole_dest))
    c_model = YOLO(str(coco_dest))
    print(f"Verified YOLO26 Pothole classes: {p_model.names}")
    print(f"Verified YOLO26n COCO classes count: {len(c_model.names)}")

    return {
        "pothole": pothole_dest,
        "road_context": coco_dest,
    }


if __name__ == "__main__":
    ensure_models()
