"""SQLite incident storage, snapshot saving, and analytics queries."""

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import threading
import uuid


class IncidentStore:
    """Thread-safe SQLite store for detected pothole and road hazard incidents."""

    def __init__(self, db_path: Path, snapshots_dir: Path) -> None:
        self.db_path = db_path
        self.snapshots_dir = snapshots_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    camera_label TEXT NOT NULL,
                    pothole_count INTEGER NOT NULL,
                    road_object_count INTEGER NOT NULL,
                    max_severity TEXT NOT NULL,
                    max_confidence REAL NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    accuracy_m REAL,
                    speed_kmh REAL,
                    detections_json TEXT NOT NULL,
                    snapshot_filename TEXT
                )
                """
            )
            conn.commit()

    def save_incident(
        self,
        *,
        source_type: str,
        camera_label: str,
        detections: list[dict],
        latitude: float | None = None,
        longitude: float | None = None,
        accuracy_m: float | None = None,
        speed_kmh: float | None = None,
        snapshot_jpeg: bytes | None = None,
    ) -> dict:
        """Persist a detection event and optional annotated snapshot JPEG."""
        incident_id = str(uuid.uuid4())[:12]
        created_at = datetime.now(timezone.utc).isoformat()

        potholes = [d for d in detections if d.get("category") == "pothole"]
        road_objects = [d for d in detections if d.get("category") != "pothole"]

        severity_rank = {"none": 0, "low": 1, "moderate": 2, "critical": 3}
        max_severity = "none"
        max_conf = 0.0
        for det in potholes or detections:
            sev = det.get("severity", "low")
            if severity_rank.get(sev, 0) > severity_rank.get(max_severity, 0):
                max_severity = sev
            if det.get("confidence", 0.0) > max_conf:
                max_conf = float(det.get("confidence", 0.0))

        snapshot_filename = None
        if snapshot_jpeg:
            snapshot_filename = f"{incident_id}.jpg"
            (self.snapshots_dir / snapshot_filename).write_bytes(snapshot_jpeg)

        row_data = {
            "id": incident_id,
            "created_at": created_at,
            "source_type": source_type,
            "camera_label": camera_label,
            "pothole_count": len(potholes),
            "road_object_count": len(road_objects),
            "max_severity": max_severity,
            "max_confidence": round(max_conf, 4),
            "latitude": latitude,
            "longitude": longitude,
            "accuracy_m": accuracy_m,
            "speed_kmh": speed_kmh,
            "detections_json": json.dumps(detections),
            "snapshot_filename": snapshot_filename,
        }

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO incidents (
                    id, created_at, source_type, camera_label,
                    pothole_count, road_object_count, max_severity, max_confidence,
                    latitude, longitude, accuracy_m, speed_kmh,
                    detections_json, snapshot_filename
                ) VALUES (
                    :id, :created_at, :source_type, :camera_label,
                    :pothole_count, :road_object_count, :max_severity, :max_confidence,
                    :latitude, :longitude, :accuracy_m, :speed_kmh,
                    :detections_json, :snapshot_filename
                )
                """,
                row_data,
            )
            conn.commit()

        return self._format_row(row_data)

    def _format_row(self, row: dict | sqlite3.Row) -> dict:
        item = dict(row)
        item["detections"] = json.loads(item.pop("detections_json"))
        filename = item.get("snapshot_filename")
        item["snapshot_url"] = f"/api/snapshots/{filename}" if filename else None
        return item

    def list_incidents(self, severity: str | None = None, limit: int = 100) -> list[dict]:
        """Return recent incidents ordered newest first."""
        with self._lock, self._connect() as conn:
            if severity and severity != "all":
                rows = conn.execute(
                    "SELECT * FROM incidents WHERE max_severity = ? ORDER BY created_at DESC LIMIT ?",
                    (severity, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM incidents ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._format_row(r) for r in rows]

    def get_stats(self) -> dict:
        """Compute summary metrics across all logged incidents."""
        with self._lock, self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_incidents,
                    COALESCE(SUM(pothole_count), 0) AS total_potholes,
                    COALESCE(SUM(road_object_count), 0) AS total_road_objects,
                    SUM(CASE WHEN max_severity = 'critical' THEN 1 ELSE 0 END) AS critical_count,
                    SUM(CASE WHEN max_severity = 'moderate' THEN 1 ELSE 0 END) AS moderate_count,
                    SUM(CASE WHEN max_severity = 'low' THEN 1 ELSE 0 END) AS low_count,
                    SUM(CASE WHEN latitude IS NOT NULL AND longitude IS NOT NULL THEN 1 ELSE 0 END) AS geotagged_count
                FROM incidents
                """
            ).fetchone()
        return {
            "total_incidents": totals["total_incidents"] or 0,
            "total_potholes": totals["total_potholes"] or 0,
            "total_road_objects": totals["total_road_objects"] or 0,
            "severity_breakdown": {
                "critical": totals["critical_count"] or 0,
                "moderate": totals["moderate_count"] or 0,
                "low": totals["low_count"] or 0,
            },
            "geotagged_count": totals["geotagged_count"] or 0,
        }

    def delete_incident(self, incident_id: str) -> bool:
        """Delete a single incident and its snapshot file."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT snapshot_filename FROM incidents WHERE id = ?",
                (incident_id,),
            ).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM incidents WHERE id = ?", (incident_id,))
            conn.commit()
        if row["snapshot_filename"]:
            snap = self.snapshots_dir / row["snapshot_filename"]
            snap.unlink(missing_ok=True)
        return True

    def clear_all(self) -> int:
        """Delete all stored incidents and snapshots."""
        with self._lock, self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            conn.execute("DELETE FROM incidents")
            conn.commit()
        for snap in self.snapshots_dir.glob("*.jpg"):
            snap.unlink(missing_ok=True)
        return int(count)

    def export_csv(self) -> str:
        """Serialize all incidents to CSV text."""
        incidents = self.list_incidents(limit=5000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "created_at",
                "source_type",
                "camera_label",
                "pothole_count",
                "road_object_count",
                "max_severity",
                "max_confidence",
                "latitude",
                "longitude",
                "accuracy_m",
                "speed_kmh",
            ]
        )
        for inc in incidents:
            writer.writerow(
                [
                    inc["id"],
                    inc["created_at"],
                    inc["source_type"],
                    inc["camera_label"],
                    inc["pothole_count"],
                    inc["road_object_count"],
                    inc["max_severity"],
                    inc["max_confidence"],
                    inc["latitude"] if inc["latitude"] is not None else "",
                    inc["longitude"] if inc["longitude"] is not None else "",
                    inc["accuracy_m"] if inc["accuracy_m"] is not None else "",
                    inc["speed_kmh"] if inc["speed_kmh"] is not None else "",
                ]
            )
        return buf.getvalue()
