# PotholeVision — Real-Time Vehicle & Mobile YOLO26 Pothole Detector

Full-stack web application for detecting potholes and road hazards in real time from **mobile cameras**, **vehicle dashcams (USB / RTSP / HTTP MJPEG)**, and **uploaded road photos or dashcam videos**, powered by **Ultralytics YOLO26**.

## Features

- **Latest Ultralytics YOLO26 Engine (`ultralytics >= 8.4`)**:
  - **Pothole Detector (`yolo26_pothole.pt`)**: Optimized YOLO26 model trained specifically for pothole detection (`DanielsStulpe/pothole-detection`).
  - **Road & Vehicle Context (`yolo26n.pt`)**: Official Ultralytics YOLO26n model detecting cars, trucks, buses, motorcycles, bicycles, pedestrians, traffic lights, and stop signs simultaneously (`Dual YOLO26` mode).
- **Three Input Modes**:
  1. **Live Mobile / Webcam Stream**: Real-time WebSocket frame streaming (`getUserMedia` with rear `environment` camera support + mobile photo capture fallback).
  2. **Vehicle Dashcam URL**: Server-side RTSP / HTTP MJPEG stream ingestion for vehicle dashcams and phone IP-webcam apps.
  3. **Image & Dashcam Video Upload**: Single-frame detection and scrubbable multi-frame video timeline playback.
- **Severity Scoring & Audio Alerts**: Classifies potholes into `low`, `moderate`, or `critical` based on bounding box area, proximity in the lower vehicle field of view, and confidence, with optional voice/beep warnings.
- **GPS Hazard Map & Incident Log**: Uses browser Geolocation (`latitude`, `longitude`, `speed`) to plot logged incidents on an interactive Leaflet OpenStreetMap, backed by SQLite (`data/incidents.db`) and JPEG snapshots (`data/snapshots/`), with CSV and JSON export.

## Quick Start

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Download / verify YOLO26 models (automatic on first run too)
python download_models.py

# 3. Start the web server (HTTP)
python run.py

# 3b. Or start with HTTPS for live mobile camera access over LAN Wi-Fi
python run.py --https
```

Open `http://localhost:8000` (or `https://<your-local-ip>:8000` on your phone when using `--https`).

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
