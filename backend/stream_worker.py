"""RTSP / HTTP MJPEG / IP Dashcam stream reader using OpenCV."""

from urllib.parse import urlparse
import cv2
import numpy as np


def validate_stream_url(url: str) -> str:
    """Validate that the provided dashcam stream URL uses a supported scheme."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"rtsp", "rtsps", "http", "https"}:
        raise ValueError("Stream URL must start with rtsp://, http://, or https://")
    if not parsed.netloc:
        raise ValueError("Stream URL must include a valid host or IP address")
    return cleaned


def open_video_capture(url: str) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture for RTSP/HTTP dashcam streams with low buffering."""
    validated = validate_stream_url(url)
    cap = cv2.VideoCapture(validated)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        raise ConnectionError(f"Could not connect to camera stream: {validated}")
    return cap


def read_latest_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
    """Read a frame from an open VideoCapture, returning None if stream ended."""
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame
