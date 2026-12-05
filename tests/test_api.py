"""End-to-end tests for PotholeVision FastAPI + Ultralytics YOLO26 backend."""

import io
import json
from pathlib import Path
import tempfile

import cv2
from fastapi.testclient import TestClient
import pytest

from backend import main
from backend.ssl_helper import ensure_self_signed_cert
from backend.storage import IncidentStore

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_store = IncidentStore(
        db_path=tmp_path / "test_incidents.db",
        snapshots_dir=tmp_path / "snapshots",
    )
    monkeypatch.setattr(main, "store", test_store)
    with TestClient(main.app) as c:
        yield c


def test_health_and_samples(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model"]["architecture"] == "YOLO26"
    assert "pothole" in [c.lower() for c in body["model"]["pothole_classes"]]

    samples_res = client.get("/api/samples")
    assert samples_res.status_code == 200
    names = {s["filename"] for s in samples_res.json()["samples"]}
    assert {"pothole_road.jpg", "pothole_big.jpg", "street_vehicles.jpg"}.issubset(names)


def test_detect_pothole_image_and_persist(client: TestClient):
    img_bytes = (SAMPLES_DIR / "pothole_road.jpg").read_bytes()
    res = client.post(
        "/api/detect/image",
        files={"file": ("pothole_road.jpg", img_bytes, "image/jpeg")},
        data={
            "mode": "dual_road",
            "conf": "0.25",
            "save_incident": "true",
            "source_type": "mobile_camera",
            "camera_label": "Pixel Rear Cam",
            "latitude": "37.7749",
            "longitude": "-122.4194",
            "speed_kmh": "32.5",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["pothole_count"] >= 1
    assert data["annotated_image_b64"]
    assert data["incident"] is not None
    inc_id = data["incident"]["id"]
    snap_url = data["incident"]["snapshot_url"]
    assert snap_url

    snap_res = client.get(snap_url)
    assert snap_res.status_code == 200
    assert snap_res.headers["content-type"] == "image/jpeg"

    list_res = client.get("/api/incidents")
    assert list_res.status_code == 200
    assert len(list_res.json()["incidents"]) == 1

    csv_res = client.get("/api/export/csv")
    assert csv_res.status_code == 200
    assert inc_id in csv_res.text

    json_res = client.get("/api/export/json")
    assert json_res.status_code == 200
    assert json_res.json()["stats"]["total_potholes"] >= 1

    del_res = client.delete(f"/api/incidents/{inc_id}")
    assert del_res.status_code == 200
    assert client.get("/api/incidents").json()["incidents"] == []


def test_detect_road_objects_without_false_potholes(client: TestClient):
    img_bytes = (SAMPLES_DIR / "street_vehicles.jpg").read_bytes()
    res = client.post(
        "/api/detect/image",
        files={"file": ("street_vehicles.jpg", img_bytes, "image/jpeg")},
        data={"mode": "dual_road", "conf": "0.28", "road_conf": "0.35", "save_incident": "true"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["pothole_count"] == 0
    assert data["road_object_count"] >= 2
    labels = {d["label"] for d in data["detections"]}
    assert "bus" in labels or "person" in labels
    assert data["incident"] is None


def test_websocket_live_camera_stream(client: TestClient):
    img_bytes = (SAMPLES_DIR / "pothole_big.jpg").read_bytes()
    with client.websocket_connect("/ws/detect") as ws:
        ws.send_text(
            json.dumps(
                {
                    "type": "config",
                    "mode": "dual_road",
                    "conf": 0.25,
                    "imgsz": 640,
                    "auto_log": True,
                    "source_type": "mobile_camera",
                    "camera_label": "Test Live Cam",
                    "latitude": 12.9716,
                    "longitude": 77.5946,
                }
            )
        )
        ack = ws.receive_json()
        assert ack["type"] == "ack"

        ws.send_bytes(img_bytes)
        det = ws.receive_json()
        assert det["type"] == "detections"
        assert det["pothole_count"] >= 1
        assert det["logged_incident"] is not None
        assert det["logged_incident"]["latitude"] == 12.9716


def test_detect_dashcam_video(client: TestClient):
    img1 = cv2.imread(str(SAMPLES_DIR / "pothole_road.jpg"))
    img2 = cv2.imread(str(SAMPLES_DIR / "pothole_big.jpg"))
    assert img1 is not None and img2 is not None
    h, w = 480, 640
    f1 = cv2.resize(img1, (w, h))
    f2 = cv2.resize(img2, (w, h))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        vid_path = Path(tmp.name)

    try:
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
        for _ in range(5):
            writer.write(f1)
        for _ in range(5):
            writer.write(f2)
        writer.release()

        res = client.post(
            "/api/detect/video",
            files={"file": ("dashcam_test.mp4", vid_path.read_bytes(), "video/mp4")},
            data={"mode": "dual_road", "conf": "0.25", "sample_fps": "2.0", "max_frames": "10"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["processed_frames"] >= 2
        assert body["total_pothole_detections"] >= 2
        assert len(body["frames"]) == body["processed_frames"]
        assert body["frames"][0]["image_b64"]
    finally:
        vid_path.unlink(missing_ok=True)


def test_ssl_cert_generation(tmp_path: Path):
    cert_path, key_path = ensure_self_signed_cert(tmp_path / "certs")
    assert cert_path.exists()
    assert key_path.exists()
    assert "BEGIN CERTIFICATE" in cert_path.read_text()
    assert "BEGIN RSA PRIVATE KEY" in key_path.read_text()
