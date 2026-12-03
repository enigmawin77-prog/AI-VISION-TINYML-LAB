"""
Servidor Fog (FastAPI + SQLite + Tablero Web) para el Ejercicio 4.
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

Recibe eventos JSON desde los nodos Edge (visual y movimiento), previene duplicados
mediante restriccion PRIMARY KEY sobre `event_id` en SQLite, conserva el historial
completo y expone un tablero web de monitoreo en tiempo real.
"""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from common_schema import EdgeEvent


EJ4_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = EJ4_DIR / "templates"
DEFAULT_DB = EJ4_DIR / "salidas" / "fog_data.db"
STATIONS = ("P01", "P02", "P03", "P04")


def create_app(db_path: Path = DEFAULT_DB) -> FastAPI:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="Fog Server - Semana 16 Edge & TinyML")

    @contextmanager
    def get_conn():
        conn = sqlite3.connect(str(db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db() -> None:
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    source TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    station_code TEXT,
                    result TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    simulated INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    received_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dedup_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    blocked_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    init_db()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "mode": "SIMULACION_PC", "db": str(db_path)}

    @app.post("/api/events")
    def ingest_event(ev: EdgeEvent) -> dict:
        received_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")
        with get_conn() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO events
                (event_id, source, event_type, timestamp, station_code, result, confidence,
                 model_version, simulated, metadata_json, received_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.event_id,
                    ev.source,
                    ev.event_type,
                    ev.timestamp,
                    ev.station_code,
                    ev.result,
                    ev.confidence,
                    ev.model_version,
                    1 if ev.simulated else 0,
                    json.dumps(ev.metadata, ensure_ascii=False),
                    received_at,
                ),
            )
            if cur.rowcount == 0:
                conn.execute(
                    "INSERT INTO dedup_audit (event_id, source, blocked_at) VALUES (?, ?, ?)",
                    (ev.event_id, ev.source, received_at),
                )
                conn.commit()
                return {
                    "status": "duplicate",
                    "event_id": ev.event_id,
                    "received_at": received_at,
                }
            conn.commit()
        return {
            "status": "accepted",
            "event_id": ev.event_id,
            "received_at": received_at,
        }

    @app.get("/api/state")
    def get_state() -> dict:
        with get_conn() as conn:
            total_unique = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            visual_cnt = int(
                conn.execute("SELECT COUNT(*) FROM events WHERE event_type = 'visual_post_state'").fetchone()[0]
            )
            motion_cnt = int(
                conn.execute("SELECT COUNT(*) FROM events WHERE event_type = 'motion_state'").fetchone()[0]
            )
            dup_cnt = int(conn.execute("SELECT COUNT(*) FROM dedup_audit").fetchone()[0])

            stations_latest: Dict[str, dict] = {}
            counts = {"LIBRE": 0, "OCUPADO": 0, "MANTENIMIENTO": 0, "SIN_SENAL": 0}
            for pid in STATIONS:
                row = conn.execute(
                    """
                    SELECT event_id, source, timestamp, station_code, result, confidence, model_version, received_at
                    FROM events
                    WHERE event_type = 'visual_post_state' AND station_code = ?
                    ORDER BY seq_id DESC LIMIT 1
                    """,
                    (pid,),
                ).fetchone()
                if row:
                    d = dict(row)
                    stations_latest[pid] = d
                    counts[d["result"]] = counts.get(d["result"], 0) + 1
                else:
                    stations_latest[pid] = None
                    counts["SIN_SENAL"] += 1

            m_row = conn.execute(
                """
                SELECT event_id, source, timestamp, result, confidence, model_version, received_at
                FROM events
                WHERE event_type = 'motion_state'
                ORDER BY seq_id DESC LIMIT 1
                """
            ).fetchone()

        return {
            "mode": "SIMULACION_PC",
            "total_unique_events": total_unique,
            "visual_events_count": visual_cnt,
            "motion_events_count": motion_cnt,
            "duplicate_attempts_blocked": dup_cnt,
            "stations": stations_latest,
            "station_counts": counts,
            "latest_motion": dict(m_row) if m_row else None,
        }

    @app.get("/api/history")
    def get_history(limit: int = Query(default=30, ge=1, le=500)) -> dict:
        with get_conn() as conn:
            recent = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM events ORDER BY seq_id DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
            motion_hist = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM events WHERE event_type = 'motion_state' ORDER BY seq_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            ]
        return {"recent_events": recent, "motion_history": motion_hist}

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        html_path = TEMPLATES_DIR / "dashboard.html"
        return html_path.read_text(encoding="utf-8")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor Fog Edge-Fog Semana 16")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    args = parser.parse_args()

    app = create_app(Path(args.db))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
