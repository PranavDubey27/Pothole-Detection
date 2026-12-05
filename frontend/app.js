/* PotholeVision Client Application — Live Camera, Dashcam Stream, Media Analysis, GPS & Hazard Map */

const els = {
  modelBadge: document.getElementById("model-badge"),
  deviceBadge: document.getElementById("device-badge"),
  gpsBadge: document.getElementById("gps-badge"),
  navIncidentCount: document.getElementById("nav-incident-count"),
  kpiPotholes: document.getElementById("kpi-potholes"),
  kpiCritical: document.getElementById("kpi-critical"),
  kpiRoadObjects: document.getElementById("kpi-road-objects"),
  kpiLatency: document.getElementById("kpi-latency"),
  kpiFps: document.getElementById("kpi-fps"),

  navBtns: document.querySelectorAll(".nav-btn"),
  views: document.querySelectorAll(".view"),
  sourceTabs: document.querySelectorAll(".source-tab"),
  toolbarCamera: document.getElementById("toolbar-camera"),
  toolbarDashcam: document.getElementById("toolbar-dashcam"),
  toolbarUpload: document.getElementById("toolbar-upload"),

  cameraSelect: document.getElementById("camera-select"),
  btnRefreshCams: document.getElementById("btn-refresh-cams"),
  btnStartCam: document.getElementById("btn-start-cam"),
  btnStopCam: document.getElementById("btn-stop-cam"),
  btnSnapLog: document.getElementById("btn-snap-log"),
  btnQuickStart: document.getElementById("btn-quick-start"),
  btnGoSamples: document.getElementById("btn-go-samples"),
  mobileCaptureInput: document.getElementById("mobile-capture-input"),

  dashcamUrl: document.getElementById("dashcam-url"),
  dashcamLabel: document.getElementById("dashcam-label"),
  btnConnectDashcam: document.getElementById("btn-connect-dashcam"),
  btnStopDashcam: document.getElementById("btn-stop-dashcam"),

  mediaUploadInput: document.getElementById("media-upload-input"),
  uploadFilename: document.getElementById("upload-filename"),
  btnRunUpload: document.getElementById("btn-run-upload"),

  cameraWarning: document.getElementById("camera-warning"),
  criticalAlert: document.getElementById("critical-alert"),
  criticalAlertText: document.getElementById("critical-alert-text"),

  hudState: document.getElementById("hud-state"),
  hudCounts: document.getElementById("hud-counts"),
  hudGpsLive: document.getElementById("hud-gps-live"),
  mediaWrap: document.getElementById("media-wrap"),
  liveVideo: document.getElementById("live-video"),
  resultImage: document.getElementById("result-image"),
  overlayCanvas: document.getElementById("overlay-canvas"),
  emptyStage: document.getElementById("empty-stage"),

  videoPlayerBar: document.getElementById("video-player-bar"),
  btnVideoPlay: document.getElementById("btn-video-play"),
  videoScrubber: document.getElementById("video-scrubber"),
  videoTimeLabel: document.getElementById("video-time-label"),

  modeSelect: document.getElementById("mode-select"),
  confSlider: document.getElementById("conf-slider"),
  confValue: document.getElementById("conf-value"),
  roadConfSlider: document.getElementById("road-conf-slider"),
  roadConfValue: document.getElementById("road-conf-value"),
  imgszSelect: document.getElementById("imgsz-select"),
  toggleAutolog: document.getElementById("toggle-autolog"),
  toggleGps: document.getElementById("toggle-gps"),
  toggleAudio: document.getElementById("toggle-audio"),

  detSummaryBadge: document.getElementById("det-summary-badge"),
  detectionList: document.getElementById("detection-list"),

  severityFilter: document.getElementById("severity-filter"),
  incidentList: document.getElementById("incident-list"),
  btnClearIncidents: document.getElementById("btn-clear-incidents"),
  mapStatus: document.getElementById("map-status"),

  sampleGrid: document.getElementById("sample-grid"),
  btnRefreshSamples: document.getElementById("btn-refresh-samples"),

  snapshotDialog: document.getElementById("snapshot-dialog"),
  dialogTitle: document.getElementById("dialog-title"),
  dialogImg: document.getElementById("dialog-img"),
  dialogMeta: document.getElementById("dialog-meta"),
  btnCloseDialog: document.getElementById("btn-close-dialog"),
  toastStack: document.getElementById("toast-stack"),
};

const state = {
  activeSource: "camera",
  stream: null,
  ws: null,
  dashcamWs: null,
  streamingActive: false,
  awaitingFrame: false,
  selectedFile: null,
  captureCanvas: document.createElement("canvas"),
  gps: { lat: null, lon: null, accuracy: null, speedKmh: null, watchId: null },
  lastAudioAlertTs: 0,
  fpsWindow: [],
  videoFrames: [],
  videoTimer: null,
  videoIdx: 0,
  map: null,
  markerLayer: null,
};

const COLORS = {
  critical: "#ef4444",
  moderate: "#f59e0b",
  low: "#10b981",
  context: "#38bdf8",
};

function wsUrl(path) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${path}`;
}

function showToast(message, tone = "ok") {
  const node = document.createElement("div");
  node.className = `toast ${tone}`;
  node.textContent = message;
  els.toastStack.appendChild(node);
  setTimeout(() => node.remove(), 4200);
}

/* ---------- Navigation & Tabs ---------- */
function switchView(viewName) {
  els.navBtns.forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
  els.views.forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
  if (viewName === "incidents") {
    initMapIfNeeded();
    loadIncidents();
    setTimeout(() => state.map && state.map.invalidateSize(), 120);
  } else if (viewName === "samples") {
    loadSamples();
  }
}

els.navBtns.forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

els.btnGoSamples.addEventListener("click", () => switchView("samples"));

function switchSource(src) {
  state.activeSource = src;
  els.sourceTabs.forEach((t) => {
    const active = t.dataset.source === src;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", String(active));
  });
  els.toolbarCamera.classList.toggle("hidden", src !== "camera");
  els.toolbarDashcam.classList.toggle("hidden", src !== "dashcam");
  els.toolbarUpload.classList.toggle("hidden", src !== "upload");
}

els.sourceTabs.forEach((tab) => {
  tab.addEventListener("click", () => switchSource(tab.dataset.source));
});

/* ---------- Health & Stats ---------- */
async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const m = data.model || {};
    els.modelBadge.textContent = `${m.architecture || "YOLO26"} · Ultralytics ${m.ultralytics_version || ""}`;
    els.deviceBadge.textContent = `Device: ${m.device || "CPU"}`;
    updateKpis(data.stats);
  } catch {
    els.modelBadge.textContent = "Backend Offline";
  }
}

function updateKpis(stats) {
  if (!stats) return;
  els.kpiPotholes.textContent = stats.total_potholes ?? 0;
  els.kpiCritical.textContent = stats.severity_breakdown?.critical ?? 0;
  els.kpiRoadObjects.textContent = stats.total_road_objects ?? 0;
  els.navIncidentCount.textContent = stats.total_incidents ?? 0;
}

/* ---------- Geolocation ---------- */
function startGpsWatch() {
  if (!("geolocation" in navigator) || !els.toggleGps.checked) {
    stopGpsWatch();
    return;
  }
  if (state.gps.watchId !== null) return;
  state.gps.watchId = navigator.geolocation.watchPosition(
    (pos) => {
      state.gps.lat = Number(pos.coords.latitude.toFixed(6));
      state.gps.lon = Number(pos.coords.longitude.toFixed(6));
      state.gps.accuracy = Math.round(pos.coords.accuracy || 0);
      state.gps.speedKmh =
        pos.coords.speed !== null && !Number.isNaN(pos.coords.speed)
          ? Number((pos.coords.speed * 3.6).toFixed(1))
          : null;

      const speedText = state.gps.speedKmh !== null ? ` · ${state.gps.speedKmh} km/h` : "";
      els.gpsBadge.textContent = `GPS: ${state.gps.lat}, ${state.gps.lon}`;
      els.gpsBadge.classList.add("active");
      els.hudGpsLive.textContent = `GPS ${state.gps.lat}, ${state.gps.lon}${speedText}`;
      syncWsConfig();
    },
    () => {
      els.gpsBadge.textContent = "GPS: Unavailable";
      els.gpsBadge.classList.remove("active");
      els.hudGpsLive.textContent = "GPS: Permission denied/unavailable";
    },
    { enableHighAccuracy: true, maximumAge: 3000, timeout: 10000 }
  );
}

function stopGpsWatch() {
  if (state.gps.watchId !== null && "geolocation" in navigator) {
    navigator.geolocation.clearWatch(state.gps.watchId);
  }
  state.gps.watchId = null;
  state.gps.lat = null;
  state.gps.lon = null;
  els.gpsBadge.textContent = "GPS: Off";
  els.gpsBadge.classList.remove("active");
  els.hudGpsLive.textContent = "GPS: Off";
}

els.toggleGps.addEventListener("change", () => {
  if (els.toggleGps.checked) startGpsWatch();
  else stopGpsWatch();
});

/* ---------- Audio Alert ---------- */
function triggerCriticalAlert(potholes) {
  const critical = potholes.filter((d) => d.severity === "critical");
  if (critical.length === 0) {
    els.criticalAlert.classList.add("hidden");
    return;
  }
  const zones = [...new Set(critical.map((d) => d.lane_zone.toUpperCase()))].join(" / ");
  els.criticalAlertText.textContent = `CRITICAL POTHOLE DETECTED (${zones} LANE) — ${critical.length} HAZARD(S)`;
  els.criticalAlert.classList.remove("hidden");

  if (!els.toggleAudio.checked) return;
  const now = Date.now();
  if (now - state.lastAudioAlertTs < 3500) return;
  state.lastAudioAlertTs = now;

  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      const ctx = new AudioCtx();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(880, ctx.currentTime);
      gain.gain.setValueAtTime(0.18, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.26);
    }
    if ("speechSynthesis" in window) {
      const utt = new SpeechSynthesisUtterance("Caution, pothole ahead");
      utt.rate = 1.1;
      window.speechSynthesis.speak(utt);
    }
  } catch {
    // Ignore audio context blocks
  }
}

/* ---------- Canvas Bounding Box Overlay ---------- */
function syncOverlayToElement(mediaEl) {
  const rect = mediaEl.getBoundingClientRect();
  const wrapRect = els.mediaWrap.getBoundingClientRect();
  const canvas = els.overlayCanvas;
  canvas.width = Math.max(1, Math.round(rect.width));
  canvas.height = Math.max(1, Math.round(rect.height));
  canvas.style.left = `${rect.left - wrapRect.left}px`;
  canvas.style.top = `${rect.top - wrapRect.top}px`;
  canvas.style.width = `${rect.width}px`;
  canvas.style.height = `${rect.height}px`;
  return canvas;
}

function drawDetectionsOverlay(mediaEl, detections, srcW, srcH) {
  if (!mediaEl || mediaEl.classList.contains("hidden")) return;
  const canvas = syncOverlayToElement(mediaEl);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!detections || detections.length === 0) return;

  const scaleX = canvas.width / Math.max(1, srcW);
  const scaleY = canvas.height / Math.max(1, srcH);

  ctx.font = "700 12px system-ui, -apple-system, sans-serif";
  ctx.textBaseline = "top";

  for (const det of detections) {
    const [bx1, by1, bx2, by2] = det.bbox;
    const x = bx1 * scaleX;
    const y = by1 * scaleY;
    const w = (bx2 - bx1) * scaleX;
    const h = (by2 - by1) * scaleY;

    const sev = det.severity || "low";
    const color = COLORS[sev] || COLORS.low;

    ctx.strokeStyle = color;
    ctx.lineWidth = det.category === "pothole" ? 3 : 2;
    ctx.strokeRect(x, y, w, h);

    if (det.category === "pothole") {
      ctx.fillStyle = `${color}22`;
      ctx.fillRect(x, y, w, h);
    }

    const pct = Math.round((det.confidence || 0) * 100);
    const label =
      det.category === "pothole"
        ? `${det.label.toUpperCase()} ${pct}% · ${sev.toUpperCase()}`
        : `${det.label} ${pct}%`;

    const padX = 6;
    const textW = ctx.measureText(label).width;
    const boxH = 20;
    const labelY = y >= boxH ? y - boxH : y;

    ctx.fillStyle = color;
    ctx.fillRect(x, labelY, textW + padX * 2, boxH);
    ctx.fillStyle = "#0a0e14";
    ctx.fillText(label, x + padX, labelY + 3);
  }
}

function clearOverlay() {
  const ctx = els.overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, els.overlayCanvas.width, els.overlayCanvas.height);
}

function renderDetectionsList(detections, latencyMs, potholeCount, roadObjectCount) {
  els.hudCounts.textContent = `${potholeCount} Potholes · ${roadObjectCount} Road Objects`;
  els.detSummaryBadge.textContent = `${detections.length} items`;
  if (latencyMs !== undefined) {
    els.kpiLatency.textContent = `${latencyMs} ms`;
  }

  const potholes = detections.filter((d) => d.category === "pothole");
  triggerCriticalAlert(potholes);

  if (detections.length === 0) {
    els.detectionList.innerHTML = `<li class="detection-empty">Clear road — no objects above confidence threshold.</li>`;
    return;
  }

  const sorted = [...detections].sort((a, b) => {
    if (a.category !== b.category) return a.category === "pothole" ? -1 : 1;
    return b.confidence - a.confidence;
  });

  els.detectionList.innerHTML = sorted
    .map((d) => {
      const sev = d.severity || "low";
      const pct = Math.round(d.confidence * 100);
      const badgeLabel = d.category === "pothole" ? sev : "road";
      return `
        <li class="detection-item sev-${sev}">
          <div>
            <div class="det-title">${d.label}</div>
            <div class="det-sub">Confidence ${pct}% · Zone: ${d.lane_zone}</div>
          </div>
          <span class="sev-pill ${sev}">${badgeLabel}</span>
        </li>
      `;
    })
    .join("");
}

/* ---------- Settings & WebSocket Config Sync ---------- */
function currentSettings() {
  return {
    mode: els.modeSelect.value,
    conf: Number(els.confSlider.value),
    road_conf: Number(els.roadConfSlider.value),
    imgsz: Number(els.imgszSelect.value),
    auto_log: els.toggleAutolog.checked,
    latitude: state.gps.lat,
    longitude: state.gps.lon,
    accuracy_m: state.gps.accuracy,
    speed_kmh: state.gps.speedKmh,
  };
}

function syncWsConfig() {
  const cfgMsg = JSON.stringify({ type: "config", ...currentSettings() });
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(cfgMsg);
  }
  if (state.dashcamWs && state.dashcamWs.readyState === WebSocket.OPEN) {
    state.dashcamWs.send(cfgMsg);
  }
}

els.confSlider.addEventListener("input", () => {
  els.confValue.textContent = Number(els.confSlider.value).toFixed(2);
  syncWsConfig();
});
els.roadConfSlider.addEventListener("input", () => {
  els.roadConfValue.textContent = Number(els.roadConfSlider.value).toFixed(2);
  syncWsConfig();
});
[els.modeSelect, els.imgszSelect, els.toggleAutolog].forEach((el) => {
  el.addEventListener("change", syncWsConfig);
});

/* ---------- Camera Enumeration & Live Mobile/Webcam Streaming ---------- */
async function populateCameras() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    const prev = els.cameraSelect.value;
    els.cameraSelect.innerHTML = `<option value="">Default Rear / Environment Camera</option>`;
    cams.forEach((cam, idx) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${idx + 1}`;
      els.cameraSelect.appendChild(opt);
    });
    if (prev) els.cameraSelect.value = prev;
  } catch {
    // Ignore until permission granted
  }
}

els.btnRefreshCams.addEventListener("click", populateCameras);

function stopAllStreams() {
  state.streamingActive = false;
  state.awaitingFrame = false;
  if (state.videoTimer) {
    clearInterval(state.videoTimer);
    state.videoTimer = null;
  }
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }
  if (state.dashcamWs) {
    try {
      state.dashcamWs.send(JSON.stringify({ type: "stop" }));
    } catch {}
    state.dashcamWs.close();
    state.dashcamWs = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  els.liveVideo.srcObject = null;
  els.btnStartCam.classList.remove("hidden");
  els.btnStopCam.classList.add("hidden");
  els.btnSnapLog.disabled = true;
  els.btnConnectDashcam.classList.remove("hidden");
  els.btnStopDashcam.classList.add("hidden");
  els.hudState.textContent = "STANDBY";
  els.hudState.classList.remove("live");
  els.kpiFps.textContent = "0.0 FPS";
}

async function startLiveCamera() {
  stopAllStreams();
  els.cameraWarning.classList.add("hidden");
  els.videoPlayerBar.classList.add("hidden");

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    els.cameraWarning.textContent =
      "Live browser camera requires HTTPS or localhost. On mobile over LAN, restart the server with `python run.py --https` OR use the 'Mobile Photo Snap' button above.";
    els.cameraWarning.classList.remove("hidden");
    showToast("Camera API requires HTTPS on non-localhost devices", "warn");
    return;
  }

  const deviceId = els.cameraSelect.value;
  const constraints = {
    audio: false,
    video: deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
      : { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
  };

  try {
    state.stream = await navigator.mediaDevices.getUserMedia(constraints);
    await populateCameras();
  } catch (err) {
    els.cameraWarning.textContent = `Unable to access camera (${err.message}). Check browser permissions or use 'Mobile Photo Snap'.`;
    els.cameraWarning.classList.remove("hidden");
    showToast("Camera permission denied or unavailable", "danger");
    return;
  }

  els.emptyStage.classList.add("hidden");
  els.resultImage.classList.add("hidden");
  els.liveVideo.classList.remove("hidden");
  els.liveVideo.srcObject = state.stream;
  await els.liveVideo.play();

  const activeTrack = state.stream.getVideoTracks()[0];
  const camLabel = activeTrack?.label || "Mobile / Vehicle Camera";

  els.btnStartCam.classList.add("hidden");
  els.btnStopCam.classList.remove("hidden");
  els.btnSnapLog.disabled = false;
  els.hudState.textContent = "LIVE STREAM";
  els.hudState.classList.add("live");

  const ws = new WebSocket(wsUrl("/ws/detect"));
  state.ws = ws;
  state.streamingActive = true;
  state.fpsWindow = [];

  ws.onopen = () => {
    ws.send(
      JSON.stringify({
        type: "config",
        ...currentSettings(),
        source_type: "mobile_camera",
        camera_label: camLabel,
      })
    );
    state.awaitingFrame = false;
    pumpNextCameraFrame();
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "detections") {
      state.awaitingFrame = false;
      const now = performance.now();
      state.fpsWindow.push(now);
      state.fpsWindow = state.fpsWindow.filter((t) => now - t <= 2000);
      const fps = state.fpsWindow.length / 2.0;
      els.kpiFps.textContent = `${fps.toFixed(1)} FPS`;

      drawDetectionsOverlay(els.liveVideo, msg.detections, msg.width, msg.height);
      renderDetectionsList(msg.detections, msg.latency_ms, msg.pothole_count, msg.road_object_count);

      if (msg.logged_incident) {
        showToast(
          `Logged ${msg.logged_incident.max_severity.toUpperCase()} pothole incident (${msg.logged_incident.pothole_count})`,
          msg.logged_incident.max_severity === "critical" ? "danger" : "warn"
        );
        loadHealth();
      }

      if (state.streamingActive) {
        requestAnimationFrame(pumpNextCameraFrame);
      }
    }
  };

  ws.onclose = () => {
    if (state.streamingActive) {
      stopAllStreams();
    }
  };
}

function pumpNextCameraFrame() {
  if (!state.streamingActive || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
  if (state.awaitingFrame) return;
  const video = els.liveVideo;
  if (video.readyState < 2 || video.videoWidth === 0) {
    setTimeout(pumpNextCameraFrame, 80);
    return;
  }

  const maxW = 720;
  const scale = Math.min(1, maxW / video.videoWidth);
  const w = Math.round(video.videoWidth * scale);
  const h = Math.round(video.videoHeight * scale);
  state.captureCanvas.width = w;
  state.captureCanvas.height = h;
  const ctx = state.captureCanvas.getContext("2d");
  ctx.drawImage(video, 0, 0, w, h);

  state.awaitingFrame = true;
  state.captureCanvas.toBlob(
    (blob) => {
      if (blob && state.ws && state.ws.readyState === WebSocket.OPEN && state.streamingActive) {
        state.ws.send(blob);
      } else {
        state.awaitingFrame = false;
      }
    },
    "image/jpeg",
    0.78
  );
}

els.btnStartCam.addEventListener("click", startLiveCamera);
els.btnQuickStart.addEventListener("click", startLiveCamera);
els.btnStopCam.addEventListener("click", () => {
  stopAllStreams();
  clearOverlay();
});

els.btnSnapLog.addEventListener("click", async () => {
  if (!state.stream || els.liveVideo.videoWidth === 0) return;
  const c = state.captureCanvas;
  c.width = els.liveVideo.videoWidth;
  c.height = els.liveVideo.videoHeight;
  c.getContext("2d").drawImage(els.liveVideo, 0, 0, c.width, c.height);
  c.toBlob(async (blob) => {
    if (!blob) return;
    await analyzeImageBlob(blob, "live_snapshot.jpg", "mobile_camera", "Manual Live Snapshot", true);
  }, "image/jpeg", 0.92);
});

els.mobileCaptureInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  stopAllStreams();
  await analyzeImageBlob(file, file.name, "mobile_photo", "Mobile Photo Capture", true);
  e.target.value = "";
});

/* ---------- Vehicle Dashcam RTSP/HTTP Stream ---------- */
els.btnConnectDashcam.addEventListener("click", () => {
  const url = els.dashcamUrl.value.trim();
  if (!url) {
    showToast("Enter a valid RTSP or HTTP MJPEG dashcam URL", "warn");
    return;
  }
  stopAllStreams();
  els.emptyStage.classList.add("hidden");
  els.liveVideo.classList.add("hidden");
  els.videoPlayerBar.classList.add("hidden");
  els.resultImage.classList.remove("hidden");
  clearOverlay();

  els.btnConnectDashcam.classList.add("hidden");
  els.btnStopDashcam.classList.remove("hidden");
  els.hudState.textContent = "CONNECTING…";

  const ws = new WebSocket(wsUrl("/ws/dashcam-stream"));
  state.dashcamWs = ws;
  state.fpsWindow = [];

  ws.onopen = () => {
    ws.send(
      JSON.stringify({
        url,
        camera_label: els.dashcamLabel.value.trim() || "Vehicle Dashcam",
        ...currentSettings(),
      })
    );
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "connected") {
      els.hudState.textContent = "DASHCAM LIVE";
      els.hudState.classList.add("live");
      showToast("Connected to vehicle dashcam stream", "ok");
    } else if (msg.type === "dashcam_frame") {
      els.resultImage.src = `data:image/jpeg;base64,${msg.image_b64}`;
      const now = performance.now();
      state.fpsWindow.push(now);
      state.fpsWindow = state.fpsWindow.filter((t) => now - t <= 2000);
      els.kpiFps.textContent = `${(state.fpsWindow.length / 2.0).toFixed(1)} FPS`;
      renderDetectionsList(msg.detections, msg.latency_ms, msg.pothole_count, msg.road_object_count);
      if (msg.logged_incident) loadHealth();
    } else if (msg.type === "error") {
      showToast(msg.detail || "Dashcam stream error", "danger");
      stopAllStreams();
    }
  };

  ws.onclose = () => {
    if (!els.btnStopDashcam.classList.contains("hidden")) {
      stopAllStreams();
    }
  };
});

els.btnStopDashcam.addEventListener("click", stopAllStreams);

/* ---------- Upload Image or Dashcam Video ---------- */
els.mediaUploadInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  state.selectedFile = file || null;
  els.uploadFilename.textContent = file ? `${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)` : "No file selected";
  els.btnRunUpload.disabled = !file;
});

els.btnRunUpload.addEventListener("click", async () => {
  const file = state.selectedFile;
  if (!file) return;
  stopAllStreams();

  if (file.type.startsWith("video/")) {
    await analyzeVideoFile(file);
  } else {
    await analyzeImageBlob(file, file.name, "upload", file.name, true);
  }
});

async function analyzeImageBlob(blob, filename, sourceType, cameraLabel, saveIncident) {
  els.hudState.textContent = "ANALYZING…";
  els.videoPlayerBar.classList.add("hidden");
  clearOverlay();

  const form = new FormData();
  form.append("file", blob, filename);
  const cfg = currentSettings();
  form.append("mode", cfg.mode);
  form.append("conf", String(cfg.conf));
  form.append("road_conf", String(cfg.road_conf));
  form.append("imgsz", String(cfg.imgsz));
  form.append("save_incident", String(saveIncident));
  form.append("source_type", sourceType);
  form.append("camera_label", cameraLabel);
  if (cfg.latitude !== null) form.append("latitude", String(cfg.latitude));
  if (cfg.longitude !== null) form.append("longitude", String(cfg.longitude));
  if (cfg.accuracy_m !== null) form.append("accuracy_m", String(cfg.accuracy_m));
  if (cfg.speed_kmh !== null) form.append("speed_kmh", String(cfg.speed_kmh));

  try {
    const res = await fetch("/api/detect/image", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || "Detection failed");
    const data = await res.json();

    els.emptyStage.classList.add("hidden");
    els.liveVideo.classList.add("hidden");
    els.resultImage.classList.remove("hidden");
    els.resultImage.onload = () => {
      // Annotated JPEG already has boxes drawn cleanly by backend, clear client overlay
      clearOverlay();
    };
    els.resultImage.src = `data:image/jpeg;base64,${data.annotated_image_b64}`;

    els.hudState.textContent = "IMAGE ANALYZED";
    els.hudState.classList.remove("live");
    renderDetectionsList(data.detections, data.latency_ms, data.pothole_count, data.road_object_count);

    if (data.incident) {
      showToast(`Detected & logged ${data.pothole_count} pothole(s)`, "ok");
      loadHealth();
    } else if (data.pothole_count === 0) {
      showToast(`Analyzed: ${data.road_object_count} road object(s), 0 potholes`, "ok");
    }
  } catch (err) {
    els.hudState.textContent = "ERROR";
    showToast(err.message, "danger");
  }
}

async function analyzeVideoFile(file) {
  els.hudState.textContent = "PROCESSING VIDEO…";
  els.btnRunUpload.disabled = true;
  clearOverlay();

  const form = new FormData();
  form.append("file", file, file.name);
  const cfg = currentSettings();
  form.append("mode", cfg.mode);
  form.append("conf", String(cfg.conf));
  form.append("road_conf", String(cfg.road_conf));
  form.append("imgsz", String(cfg.imgsz));
  form.append("sample_fps", "3.0");
  form.append("max_frames", "45");
  form.append("save_incidents", String(cfg.auto_log));
  form.append("camera_label", file.name);
  if (cfg.latitude !== null) form.append("latitude", String(cfg.latitude));
  if (cfg.longitude !== null) form.append("longitude", String(cfg.longitude));

  try {
    const res = await fetch("/api/detect/video", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || "Video analysis failed");
    const data = await res.json();

    state.videoFrames = data.frames || [];
    state.videoIdx = 0;

    if (state.videoFrames.length === 0) {
      showToast("No frames could be decoded from video", "warn");
      els.hudState.textContent = "STANDBY";
      return;
    }

    els.emptyStage.classList.add("hidden");
    els.liveVideo.classList.add("hidden");
    els.resultImage.classList.remove("hidden");
    els.videoPlayerBar.classList.remove("hidden");
    els.videoScrubber.max = String(state.videoFrames.length - 1);
    els.videoScrubber.value = "0";
    showVideoFrame(0);
    els.hudState.textContent = `VIDEO (${state.videoFrames.length} FRAMES)`;
    showToast(
      `Processed ${data.processed_frames} frames · ${data.total_pothole_detections} pothole hits`,
      "ok"
    );
    loadHealth();
  } catch (err) {
    els.hudState.textContent = "ERROR";
    showToast(err.message, "danger");
  } finally {
    els.btnRunUpload.disabled = false;
  }
}

function showVideoFrame(idx) {
  const frame = state.videoFrames[idx];
  if (!frame) return;
  state.videoIdx = idx;
  els.videoScrubber.value = String(idx);
  els.videoTimeLabel.textContent = `${frame.timestamp_s}s`;
  els.resultImage.src = `data:image/jpeg;base64,${frame.image_b64}`;
  renderDetectionsList(frame.detections, frame.latency_ms, frame.pothole_count, frame.road_object_count);
}

els.videoScrubber.addEventListener("input", () => {
  showVideoFrame(Number(els.videoScrubber.value));
});

els.btnVideoPlay.addEventListener("click", () => {
  if (state.videoTimer) {
    clearInterval(state.videoTimer);
    state.videoTimer = null;
    els.btnVideoPlay.textContent = "Play";
    return;
  }
  els.btnVideoPlay.textContent = "Pause";
  state.videoTimer = setInterval(() => {
    if (state.videoFrames.length === 0) return;
    const next = (state.videoIdx + 1) % state.videoFrames.length;
    showVideoFrame(next);
  }, 330);
});

/* ---------- Hazard Map & Incident Log ---------- */
function initMapIfNeeded() {
  if (state.map || typeof L === "undefined") {
    if (typeof L === "undefined") {
      els.mapStatus.textContent = "Map library offline — showing incident list";
    }
    return;
  }
  state.map = L.map("hazard-map").setView([20.5937, 78.9629], 4);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 19,
  }).addTo(state.map);
  state.markerLayer = L.layerGroup().addTo(state.map);
}

function updateMapMarkers(incidents) {
  if (!state.map || !state.markerLayer) return;
  state.markerLayer.clearLayers();
  const geo = incidents.filter((i) => i.latitude !== null && i.longitude !== null);
  els.mapStatus.textContent = `${geo.length} geotagged incident(s) on map`;

  const bounds = [];
  for (const inc of geo) {
    const color = COLORS[inc.max_severity] || COLORS.moderate;
    const marker = L.circleMarker([inc.latitude, inc.longitude], {
      radius: inc.max_severity === "critical" ? 10 : 7,
      color,
      fillColor: color,
      fillOpacity: 0.75,
      weight: 2,
    });
    const timeStr = new Date(inc.created_at).toLocaleString();
    const imgHtml = inc.snapshot_url
      ? `<img src="${inc.snapshot_url}" style="width:180px;border-radius:6px;margin-top:6px;display:block;" />`
      : "";
    marker.bindPopup(
      `<strong>${inc.max_severity.toUpperCase()} POTHOLE (${inc.pothole_count})</strong><br/>` +
        `${inc.camera_label}<br/><small>${timeStr}</small>${imgHtml}`
    );
    marker.addTo(state.markerLayer);
    bounds.push([inc.latitude, inc.longitude]);
  }
  if (bounds.length > 0) {
    state.map.fitBounds(bounds, { padding: [30, 30], maxZoom: 16 });
  }
}

async function loadIncidents() {
  const sev = els.severityFilter.value;
  try {
    const res = await fetch(`/api/incidents?severity=${encodeURIComponent(sev)}&limit=150`);
    const data = await res.json();
    const incidents = data.incidents || [];
    updateMapMarkers(incidents);
    loadHealth();

    if (incidents.length === 0) {
      els.incidentList.innerHTML = `<p class="detection-empty">No matching pothole incidents logged.</p>`;
      return;
    }

    els.incidentList.innerHTML = incidents
      .map((inc) => {
        const dt = new Date(inc.created_at).toLocaleString();
        const gpsStr =
          inc.latitude !== null && inc.longitude !== null
            ? `${inc.latitude}, ${inc.longitude}`
            : "No GPS";
        const confPct = Math.round((inc.max_confidence || 0) * 100);
        const thumb = inc.snapshot_url
          ? `<img class="incident-thumb" src="${inc.snapshot_url}" alt="Snapshot ${inc.id}" data-open-id="${inc.id}" />`
          : `<div class="incident-thumb"></div>`;
        return `
          <article class="incident-card">
            ${thumb}
            <div class="incident-meta">
              <strong>
                <span class="sev-pill ${inc.max_severity}">${inc.max_severity}</span>
                <span>${inc.pothole_count} pothole(s) · ${confPct}% conf</span>
              </strong>
              <span>${inc.camera_label} (${inc.source_type})</span>
              <span>${dt} · GPS: ${gpsStr}</span>
            </div>
            <button class="btn btn-secondary" type="button" data-delete-id="${inc.id}">Delete</button>
          </article>
        `;
      })
      .join("");

    els.incidentList.querySelectorAll("[data-open-id]").forEach((img) => {
      img.addEventListener("click", () => {
        const found = incidents.find((x) => x.id === img.dataset.openId);
        if (found) openSnapshotModal(found);
      });
    });

    els.incidentList.querySelectorAll("[data-delete-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/incidents/${btn.dataset.deleteId}`, { method: "DELETE" });
        loadIncidents();
      });
    });
  } catch {
    showToast("Failed to load incidents", "danger");
  }
}

function openSnapshotModal(inc) {
  els.dialogTitle.textContent = `${inc.max_severity.toUpperCase()} Pothole Incident — ${inc.camera_label}`;
  els.dialogImg.src = inc.snapshot_url || "";
  els.dialogMeta.textContent = `Logged: ${new Date(inc.created_at).toLocaleString()} | Potholes: ${inc.pothole_count} | Road Objects: ${inc.road_object_count} | Max Confidence: ${Math.round(inc.max_confidence * 100)}%`;
  els.snapshotDialog.showModal();
}

els.btnCloseDialog.addEventListener("click", () => els.snapshotDialog.close());
els.snapshotDialog.addEventListener("click", (e) => {
  if (e.target === els.snapshotDialog) els.snapshotDialog.close();
});

els.severityFilter.addEventListener("change", loadIncidents);
els.btnClearIncidents.addEventListener("click", async () => {
  await fetch("/api/incidents", { method: "DELETE" });
  showToast("Cleared all logged incidents", "ok");
  loadIncidents();
});

/* ---------- Sample Test Lab ---------- */
async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const samples = data.samples || [];
    if (samples.length === 0) {
      els.sampleGrid.innerHTML = `<p class="detection-empty">No sample images found in /samples folder.</p>`;
      return;
    }
    els.sampleGrid.innerHTML = samples
      .map(
        (s) => `
        <article class="sample-card">
          <img src="${s.url}" alt="${s.filename}" loading="lazy" />
          <div class="sample-card-footer">
            <span title="${s.filename}">${s.filename}</span>
            <button class="btn btn-amber" type="button" data-sample-url="${s.url}" data-sample-name="${s.filename}">
              Detect
            </button>
          </div>
        </article>
      `
      )
      .join("");

    els.sampleGrid.querySelectorAll("[data-sample-url]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const url = btn.dataset.sampleUrl;
        const name = btn.dataset.sampleName;
        const resp = await fetch(url);
        const blob = await resp.blob();
        switchView("detector");
        switchSource("upload");
        await analyzeImageBlob(blob, name, "sample", `Sample: ${name}`, true);
      });
    });
  } catch {
    els.sampleGrid.innerHTML = `<p class="detection-empty">Could not load sample images.</p>`;
  }
}

els.btnRefreshSamples.addEventListener("click", loadSamples);

window.addEventListener("resize", () => {
  if (!els.liveVideo.classList.contains("hidden")) {
    syncOverlayToElement(els.liveVideo);
  }
});

/* ---------- Init ---------- */
loadHealth();
populateCameras();
startGpsWatch();
