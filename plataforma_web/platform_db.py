"""
Persistencia SQLite para la plataforma web:
  - activity_log: historial real de acciones ejecutadas por el usuario.
  - test_results: estado real de validacion en el Centro de Pruebas.
  - jobs: seguimiento en vivo de tareas asincronas (entrenamiento, generacion, pruebas largas).
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


PLATFORM_DIR = Path(__file__).resolve().parent
DB_PATH = PLATFORM_DIR / "platform_state.db"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class PlatformDB:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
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
                CREATE TABLE IF NOT EXISTS activity_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    module TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS test_results (
                    exercise_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    executed_at TEXT,
                    metric_summary TEXT,
                    passed_checks INTEGER NOT NULL DEFAULT 0,
                    total_checks INTEGER NOT NULL DEFAULT 0,
                    detail_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL,
                    logs_json TEXT NOT NULL DEFAULT '[]',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    started_at TEXT NOT NULL,
                    finished_at TEXT
                )
                """
            )
            # Inicializar registros base del Centro de Pruebas sin marcarlos aprobados hasta ejecutarse
            defaults = [
                ("ej1", "Ejercicio 1 – Inspección visual OpenCV (48 estados)", "pending", 0, 4),
                ("ej2", "Ejercicio 2 – Clasificador CNN y TFLite float32/INT8", "pending", 0, 5),
                ("ej3", "Ejercicio 3 – TinyML Acelerómetro (Simulación PC)", "pending", 0, 5),
                ("ej4", "Ejercicio 4 – Sistema Edge y Fog (Corte 30 s + SQLite)", "pending", 0, 5),
            ]
            for eid, name, st, p_chk, t_chk in defaults:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO test_results
                    (exercise_id, name, status, passed_checks, total_checks)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (eid, name, st, p_chk, t_chk),
                )
            conn.commit()

    def log_activity(self, module: str, action: str, status: str, detail: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO activity_log (timestamp, module, action, status, detail) VALUES (?, ?, ?, ?, ?)",
                (now_iso(), module, action, status, detail),
            )
            conn.commit()

    def get_recent_activity(self, limit: int = 25) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM activity_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_test_result(
        self,
        exercise_id: str,
        name: str,
        status: str,
        metric_summary: str,
        passed_checks: int,
        total_checks: int,
        detail: Dict[str, Any],
        error_message: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO test_results
                (exercise_id, name, status, executed_at, metric_summary, passed_checks, total_checks, detail_json, error_message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exercise_id) DO UPDATE SET
                    name = excluded.name,
                    status = excluded.status,
                    executed_at = excluded.executed_at,
                    metric_summary = excluded.metric_summary,
                    passed_checks = excluded.passed_checks,
                    total_checks = excluded.total_checks,
                    detail_json = excluded.detail_json,
                    error_message = excluded.error_message
                """,
                (
                    exercise_id,
                    name,
                    status,
                    now_iso(),
                    metric_summary,
                    passed_checks,
                    total_checks,
                    json.dumps(detail, ensure_ascii=False),
                    error_message,
                ),
            )
            conn.commit()

    def get_test_results(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM test_results ORDER BY exercise_id ASC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["detail"] = json.loads(d.pop("detail_json") or "{}")
                out.append(d)
            return out

    def create_job(self, job_id: str, job_type: str, message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, job_type, status, progress, message, logs_json, result_json, started_at)
                VALUES (?, ?, 'running', 5, ?, '[]', '{}', ?)
                """,
                (job_id, job_type, message, now_iso()),
            )
            conn.commit()

    def update_job(
        self,
        job_id: str,
        progress: Optional[int] = None,
        message: Optional[str] = None,
        append_log: Optional[str] = None,
        status: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return
            logs = json.loads(row["logs_json"] or "[]")
            if append_log is not None:
                logs.append(append_log)
                if len(logs) > 250:
                    logs = logs[-250:]
            new_prog = progress if progress is not None else int(row["progress"])
            new_msg = message if message is not None else row["message"]
            new_st = status if status is not None else row["status"]
            new_res = json.dumps(result, ensure_ascii=False) if result is not None else row["result_json"]
            fin_at = now_iso() if new_st in ("completed", "failed") else row["finished_at"]
            conn.execute(
                """
                UPDATE jobs
                SET progress = ?, message = ?, logs_json = ?, status = ?, result_json = ?, finished_at = ?
                WHERE job_id = ?
                """,
                (new_prog, new_msg, json.dumps(logs, ensure_ascii=False), new_st, new_res, fin_at, job_id),
            )
            conn.commit()

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["logs"] = json.loads(d.pop("logs_json") or "[]")
            d["result"] = json.loads(d.pop("result_json") or "{}")
            return d

    def get_recent_jobs(self, limit: int = 12) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["logs"] = json.loads(d.pop("logs_json") or "[]")
                d["result"] = json.loads(d.pop("result_json") or "{}")
                out.append(d)
            return out
