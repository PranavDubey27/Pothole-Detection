"""FastAPI backend for PotholeVision — Real-time Vehicle & Mobile YOLO26 Pothole Detection."""

import asyncio
import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile
import time
from typing import Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.detector import DetectionConfig, PotholeYoloEngine
from backend.storage import IncidentStore
from backend.stream_worker import open_video_capture, read_latest_frame
from download_models import ensure_models

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
SAMPLES_DIR = BASE_DIR / "samples"
DATA_DIR = BASE_DIR / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
DB_PATH = DATA_DIR / "incidents.db"

engine: PotholeYoloEngine | None = None
store = IncidentStore(db_path=DB_PATH, snapshots_dir=SNAPSHOTS_DIR)


def get_engine() -> PotholeYoloEngine:
    global engine
    if engine is None:
        model_paths = ensure_models()
        engine = PotholeYoloEngine(
            pothole_weights=model_paths["pothole"],
            road_weights=model_paths["road_context"],
        )
    return engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="PotholeVision YOLO26 API",
    description="Real-time pothole and road hazard detection for vehicles and mobile cameras using Ultralytics YOLO26.",
    version="1.0.0",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
async def health():
    det_engine = get_engine()
    return {
        "status": "ok",
        "model": det_engine.metadata(),
        "stats": store.get_stats(),
    }


@app.get("/api/samples")
async def list_samples():
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    allowed = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(
        [p.name for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in allowed]
    )
    return {
        "samples": [
            {"filename": name, "url": f"/api/samples/{name}"}
            for name in files
        ]
    }


@app.get("/api/samples/{filename}")
async def get_sample(filename: str):
    safe_name = Path(filename).name
    target = SAMPLES_DIR / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(target)


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    mode: str = Form("dual_road"),
    conf: float = Form(0.28),
    road_conf: float = Form(0.35),
    iou: float = Form(0.45),
    imgsz: int = Form(640),
    save_incident: bool = Form(True),
    source_type: str = Form("upload"),
    camera_label: str = Form("Uploaded Image"),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    accuracy_m: Optional[float] = Form(None),
    speed_kmh: Optional[float] = Form(None),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    det_engine = get_engine()
    try:
        frame = det_engine.decode_image_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cfg = DetectionConfig(
        mode=mode if mode in ("pothole_only", "dual_road", "all_objects") else "dual_road",
        conf=max(0.05, min(0.95, conf)),
        road_conf=max(0.05, min(0.95, road_conf)),
        iou=max(0.1, min(0.9, iou)),
        imgsz=imgsz if imgsz in (320, 480, 640) else 640,
    )

    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, det_engine.predict_frame, frame, cfg)
    annotated = det_engine.annotate_frame(frame, result["detections"])
    annotated_jpeg = det_engine.encode_jpeg(annotated, quality=88)

    incident = None
    if save_incident and result["pothole_count"] > 0:
        incident = store.save_incident(
            source_type=source_type,
            camera_label=camera_label,
            detections=result["detections"],
            latitude=latitude,
            longitude=longitude,
            accuracy_m=accuracy_m,
            speed_kmh=speed_kmh,
            snapshot_jpeg=annotated_jpeg,
        )

    return {
        **result,
        "annotated_image_b64": base64.b64encode(annotated_jpeg).decode("ascii"),
        "incident": incident,
    }


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    mode: str = Form("dual_road"),
    conf: float = Form(0.28),
    road_conf: float = Form(0.35),
    imgsz: int = Form(640),
    sample_fps: float = Form(3.0),
    max_frames: int = Form(45),
    save_incidents: bool = Form(True),
    camera_label: str = Form("Vehicle Dashcam Clip"),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty video uploaded")

    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    det_engine = get_engine()
    cfg = DetectionConfig(
        mode=mode if mode in ("pothole_only", "dual_road", "all_objects") else "dual_road",
        conf=max(0.05, min(0.95, conf)),
        road_conf=max(0.05, min(0.95, road_conf)),
        imgsz=imgsz if imgsz in (320, 480, 640) else 640,
    )

    def _process_video() -> dict:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            tmp_path.unlink(missing_ok=True)
            raise ValueError("Could not decode uploaded video file")

        try:
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(1, int(round(native_fps / max(0.5, min(10.0, sample_fps)))))

            timeline_frames = []
            logged_incidents = []
            total_potholes = 0
            total_road_objects = 0
            last_logged_sec = -10.0

            frame_idx = 0
            processed_count = 0
            while processed_count < max(5, min(90, max_frames)):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_idx % stride == 0:
                    timestamp_s = round(frame_idx / native_fps, 2)
                    res = det_engine.predict_frame(frame, cfg)
                    annotated = det_engine.annotate_frame(frame, res["detections"])

                    # Resize preview frame if huge so payload stays snappy
                    h, w = annotated.shape[:2]
                    if w > 960:
                        scale = 960.0 / w
                        annotated = cv2.resize(annotated, (960, int(round(h * scale))))

                    jpeg_bytes = det_engine.encode_jpeg(annotated, quality=80)
                    total_potholes += res["pothole_count"]
                    total_road_objects += res["road_object_count"]

                    if save_incidents and res["pothole_count"] > 0 and (timestamp_s - last_logged_sec) >= 2.5:
                        last_logged_sec = timestamp_s
                        inc = store.save_incident(
                            source_type="dashcam_video",
                            camera_label=f"{camera_label} (@{timestamp_s}s)",
                            detections=res["detections"],
                            latitude=latitude,
                            longitude=longitude,
                            snapshot_jpeg=jpeg_bytes,
                        )
                        logged_incidents.append(inc)

                    timeline_frames.append(
                        {
                            "frame_index": frame_idx,
                            "timestamp_s": timestamp_s,
                            "latency_ms": res["latency_ms"],
                            "pothole_count": res["pothole_count"],
                            "road_object_count": res["road_object_count"],
                            "detections": res["detections"],
                            "image_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
                        }
                    )
                    processed_count += 1
                frame_idx += 1

            return {
                "native_fps": round(native_fps, 2),
                "total_source_frames": total_frames,
                "processed_frames": len(timeline_frames),
                "total_pothole_detections": total_potholes,
                "total_road_object_detections": total_road_objects,
                "logged_incidents": logged_incidents,
                "frames": timeline_frames,
            }
        finally:
            cap.release()
            tmp_path.unlink(missing_ok=True)

    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(None, _process_video)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/ws/detect")
async def ws_detect(websocket: WebSocket):
    """Real-time WebSocket stream for mobile cameras, webcams, and USB vehicle dashcams."""
    await websocket.accept()
    det_engine = get_engine()
    loop = asyncio.get_running_loop()

    state = {
        "mode": "dual_road",
        "conf": 0.28,
        "road_conf": 0.35,
        "iou": 0.45,
        "imgsz": 640,
        "auto_log": True,
        "source_type": "mobile_camera",
        "camera_label": "Live Camera",
        "latitude": None,
        "longitude": None,
        "accuracy_m": None,
        "speed_kmh": None,
        "last_log_ts": 0.0,
    }

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message and message["text"]:
                payload = json.loads(message["text"])
                if payload.get("type") == "config":
                    for key in (
                        "mode",
                        "conf",
                        "road_conf",
                        "iou",
                        "imgsz",
                        "auto_log",
                        "source_type",
                        "camera_label",
                        "latitude",
                        "longitude",
                        "accuracy_m",
                        "speed_kmh",
                    ):
                        if key in payload:
                            state[key] = payload[key]
                    await websocket.send_json({"type": "ack", "config": state})
                elif payload.get("type") == "frame" and payload.get("image"):
                    raw_b64 = payload["image"].split(",")[-1]
                    raw_bytes = base64.b64decode(raw_b64)
                    await _handle_ws_frame(websocket, det_engine, loop, raw_bytes, state)
            elif "bytes" in message and message["bytes"]:
                await _handle_ws_frame(websocket, det_engine, loop, message["bytes"], state)
    except WebSocketDisconnect:
        pass


async def _handle_ws_frame(
    websocket: WebSocket,
    det_engine: PotholeYoloEngine,
    loop: asyncio.AbstractEventLoop,
    raw_bytes: bytes,
    state: dict,
) -> None:
    try:
        frame = det_engine.decode_image_bytes(raw_bytes)
    except ValueError:
        await websocket.send_json({"type": "error", "detail": "Invalid JPEG frame"})
        return

    mode = state["mode"] if state["mode"] in ("pothole_only", "dual_road", "all_objects") else "dual_road"
    imgsz = int(state["imgsz"]) if int(state["imgsz"]) in (320, 480, 640) else 640
    cfg = DetectionConfig(
        mode=mode,
        conf=max(0.05, min(0.95, float(state["conf"]))),
        road_conf=max(0.05, min(0.95, float(state["road_conf"]))),
        iou=max(0.1, min(0.9, float(state["iou"]))),
        imgsz=imgsz,
    )

    result = await loop.run_in_executor(None, det_engine.predict_frame, frame, cfg)

    logged_incident = None
    now = time.time()
    if state["auto_log"] and result["pothole_count"] > 0 and (now - state["last_log_ts"]) >= 4.0:
        state["last_log_ts"] = now
        annotated = det_engine.annotate_frame(frame, result["detections"])
        snap_bytes = det_engine.encode_jpeg(annotated, quality=85)
        logged_incident = store.save_incident(
            source_type=str(state["source_type"]),
            camera_label=str(state["camera_label"]),
            detections=result["detections"],
            latitude=state["latitude"],
            longitude=state["longitude"],
            accuracy_m=state["accuracy_m"],
            speed_kmh=state["speed_kmh"],
            snapshot_jpeg=snap_bytes,
        )

    await websocket.send_json(
        {
            "type": "detections",
            **result,
            "logged_incident": logged_incident,
        }
    )


@app.websocket("/ws/dashcam-stream")
async def ws_dashcam_stream(websocket: WebSocket):
    """Connect backend to a vehicle RTSP / HTTP MJPEG dashcam URL and stream annotated frames."""
    await websocket.accept()
    det_engine = get_engine()
    loop = asyncio.get_running_loop()
    cap = None

    try:
        init_msg = await websocket.receive_json()
        stream_url = str(init_msg.get("url", "")).strip()
        mode = init_msg.get("mode", "dual_road")
        conf = float(init_msg.get("conf", 0.28))
        road_conf = float(init_msg.get("road_conf", 0.35))
        imgsz = int(init_msg.get("imgsz", 640))
        auto_log = bool(init_msg.get("auto_log", True))
        camera_label = str(init_msg.get("camera_label") or "Vehicle IP Dashcam")
        latitude = init_msg.get("latitude")
        longitude = init_msg.get("longitude")

        cap = await loop.run_in_executor(None, open_video_capture, stream_url)
        await websocket.send_json({"type": "connected", "url": stream_url})

        last_log_ts = 0.0
        cfg = DetectionConfig(
            mode=mode if mode in ("pothole_only", "dual_road", "all_objects") else "dual_road",
            conf=max(0.05, min(0.95, conf)),
            road_conf=max(0.05, min(0.95, road_conf)),
            imgsz=imgsz if imgsz in (320, 480, 640) else 640,
        )

        while True:
            # Non-blocking check if client closed or sent config/stop
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                data = json.loads(msg)
                if data.get("type") == "stop":
                    break
                if data.get("type") == "config":
                    cfg.mode = data.get("mode", cfg.mode)
                    cfg.conf = float(data.get("conf", cfg.conf))
                    cfg.road_conf = float(data.get("road_conf", cfg.road_conf))
                    auto_log = bool(data.get("auto_log", auto_log))
            except asyncio.TimeoutError:
                pass

            frame = await loop.run_in_executor(None, read_latest_frame, cap)
            if frame is None:
                await websocket.send_json({"type": "error", "detail": "Stream ended or frame unavailable"})
                break

            res = await loop.run_in_executor(None, det_engine.predict_frame, frame, cfg)
            annotated = det_engine.annotate_frame(frame, res["detections"])
            jpeg_bytes = det_engine.encode_jpeg(annotated, quality=80)

            logged_incident = None
            now = time.time()
            if auto_log and res["pothole_count"] > 0 and (now - last_log_ts) >= 4.0:
                last_log_ts = now
                logged_incident = store.save_incident(
                    source_type="vehicle_dashcam",
                    camera_label=camera_label,
                    detections=res["detections"],
                    latitude=latitude,
                    longitude=longitude,
                    snapshot_jpeg=jpeg_bytes,
                )

            await websocket.send_json(
                {
                    "type": "dashcam_frame",
                    **res,
                    "image_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
                    "logged_incident": logged_incident,
                }
            )
            await asyncio.sleep(0.03)
    except (ValueError, ConnectionError) as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        if cap is not None:
            cap.release()


@app.get("/api/incidents")
async def list_incidents(severity: str = Query("all"), limit: int = Query(100, ge=1, le=500)):
    return {"incidents": store.list_incidents(severity=severity, limit=limit)}


@app.get("/api/stats")
async def get_stats():
    return store.get_stats()


@app.delete("/api/incidents/{incident_id}")
async def delete_incident(incident_id: str):
    if not store.delete_incident(incident_id):
        raise HTTPException(status_code=404, detail="Incident not found")
    return {"deleted": incident_id}


@app.delete("/api/incidents")
async def clear_incidents():
    count = store.clear_all()
    return {"cleared": count}


@app.get("/api/snapshots/{filename}")
async def get_snapshot(filename: str):
    safe_name = Path(filename).name
    target = store.snapshots_dir / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(target, media_type="image/jpeg")


@app.get("/api/export/csv")
async def export_csv():
    csv_text = store.export_csv()
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=pothole_incidents.csv"},
    )


@app.get("/api/export/json")
async def export_json():
    data = {"stats": store.get_stats(), "incidents": store.list_incidents(limit=1000)}
    return Response(
        content=json.dumps(data, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=pothole_incidents.json"},
    )


app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
