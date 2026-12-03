"""
Esquema compartido de eventos JSON y cola local persistente con reintentos (Edge -> Fog).
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML (Ejercicio 4 - Simulacion PC).
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from pydantic import BaseModel, Field


class EdgeEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source: str
    event_type: str  # "visual_post_state" | "motion_state"
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")
    )
    station_code: Optional[str] = None  # P01..P04 cuando corresponda; null para movimiento global
    result: str
    confidence: float = Field(ge=0.0, le=1.0)
    model_version: str
    simulated: bool = True
    metadata: Dict[str, object] = Field(default_factory=dict)


class PersistentEdgeOutbox:
    """
    Cola local persistente en SQLite para nodos Edge.
    Garantiza conservacion de eventos ante cortes de red, reintentos automaticos
    y medicion exacta de latencia desde la creacion/envio hasta la confirmacion (ACK).
    """

    def __init__(self, db_path: Path, fog_url: str, timeout_s: float = 2.0) -> None:
        self.db_path = db_path
        self.fog_url = fog_url.rstrip("/")
        self.timeout_s = timeout_s
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_queue (
                    event_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    station_code TEXT,
                    result TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_mono REAL NOT NULL,
                    created_iso TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    acked INTEGER NOT NULL DEFAULT 0,
                    ack_mono REAL,
                    ack_status TEXT,
                    send_to_ack_ms REAL,
                    end_to_end_ms REAL,
                    last_error TEXT
                )
                """
            )
            conn.commit()

    def enqueue(self, event: EdgeEvent) -> None:
        payload_json = event.model_dump_json()
        now_mono = time.perf_counter()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO pending_queue
                (event_id, source, event_type, station_code, result, payload_json, created_mono, created_iso)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.source,
                    event.event_type,
                    event.station_code,
                    event.result,
                    payload_json,
                    now_mono,
                    event.timestamp,
                ),
            )
            conn.commit()

    def pending_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pending_queue WHERE acked = 0").fetchone()
            return int(row["cnt"])

    def flush_pending(self, session: Optional[requests.Session] = None) -> Tuple[int, int]:
        """Intenta enviar todos los eventos pendientes; devuelve (confirmados_ahora, pendientes_restantes)."""
        http = session or requests
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT event_id, payload_json, created_mono, attempts FROM pending_queue WHERE acked = 0 ORDER BY created_mono ASC"
            ).fetchall()

        acked_now = 0
        for row in rows:
            ev_id = row["event_id"]
            payload = json.loads(row["payload_json"])
            created_mono = float(row["created_mono"])
            attempts = int(row["attempts"]) + 1
            t_send = time.perf_counter()
            try:
                resp = http.post(f"{self.fog_url}/api/events", json=payload, timeout=self.timeout_s)
                t_ack = time.perf_counter()
                if resp.status_code == 200:
                    data = resp.json()
                    ack_status = str(data.get("status", "accepted"))
                    send_to_ack_ms = (t_ack - t_send) * 1000.0
                    e2e_ms = (t_ack - created_mono) * 1000.0
                    with self._connect() as conn:
                        conn.execute(
                            """
                            UPDATE pending_queue
                            SET attempts = ?, acked = 1, ack_mono = ?, ack_status = ?,
                                send_to_ack_ms = ?, end_to_end_ms = ?, last_error = NULL
                            WHERE event_id = ?
                            """,
                            (attempts, t_ack, ack_status, send_to_ack_ms, e2e_ms, ev_id),
                        )
                        conn.commit()
                    acked_now += 1
                else:
                    with self._connect() as conn:
                        conn.execute(
                            "UPDATE pending_queue SET attempts = ?, last_error = ? WHERE event_id = ?",
                            (attempts, f"HTTP {resp.status_code}", ev_id),
                        )
                        conn.commit()
            except requests.RequestException as exc:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE pending_queue SET attempts = ?, last_error = ? WHERE event_id = ?",
                        (attempts, type(exc).__name__, ev_id),
                    )
                    conn.commit()
                # Si el enlace esta caido, evitar bloquear intentando toda la cola repetidamente
                break

        return acked_now, self.pending_count()

    def fetch_all_records(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM pending_queue ORDER BY created_mono ASC").fetchall()
            return [dict(r) for r in rows]
