"""
Gestor de trabajos en segundo plano para tareas pesadas (entrenamientos TF/TinyML,
generacion masiva de datos y ejecucion de pruebas largas sin bloquear FastAPI).
"""

from __future__ import annotations

import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .platform_db import PlatformDB


BASE_DIR = Path(__file__).resolve().parent.parent


class JobRunner:
    def __init__(self, db: PlatformDB) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._active_types: Dict[str, str] = {}

    def is_running(self, job_type: str) -> Optional[str]:
        with self._lock:
            jid = self._active_types.get(job_type)
            if not jid:
                return None
            job = self.db.get_job(jid)
            if job and job["status"] == "running":
                return jid
            self._active_types.pop(job_type, None)
            return None

    def start_script_job(
        self,
        job_type: str,
        module_name: str,
        title: str,
        commands: List[List[str]],
        on_success: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> str:
        existing = self.is_running(job_type)
        if existing:
            return existing

        job_id = str(uuid.uuid4())[:12]
        self.db.create_job(job_id, job_type, f"Iniciando: {title}")
        with self._lock:
            self._active_types[job_type] = job_id

        def _worker() -> None:
            try:
                total_cmds = len(commands)
                for idx, cmd in enumerate(commands):
                    step_base = int(10 + (idx / max(1, total_cmds)) * 80)
                    self.db.update_job(
                        job_id,
                        progress=step_base,
                        message=f"Ejecutando paso {idx + 1}/{total_cmds}: {' '.join(cmd)}",
                        append_log=f"$ {' '.join(cmd)}",
                    )
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(BASE_DIR),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    assert proc.stdout is not None
                    line_count = 0
                    for line in proc.stdout:
                        clean = line.rstrip("\r\n")
                        if clean:
                            line_count += 1
                            prog = min(92, step_base + min(75 // max(1, total_cmds), line_count))
                            self.db.update_job(job_id, progress=prog, append_log=clean)
                    rc = proc.wait()
                    if rc != 0:
                        raise RuntimeError(f"El proceso termino con codigo {rc}: {' '.join(cmd)}")

                res_payload: Dict[str, Any] = {"ok": True}
                if on_success is not None:
                    res_payload = on_success()

                self.db.update_job(
                    job_id,
                    progress=100,
                    status="completed",
                    message=f"Completado: {title}",
                    result=res_payload,
                )
                self.db.log_activity(module_name, title, "success", f"Trabajo {job_id} finalizado correctamente.")
            except Exception as exc:
                self.db.update_job(
                    job_id,
                    progress=100,
                    status="failed",
                    message=f"Error: {exc}",
                    append_log=f"[ERROR] {exc}",
                    result={"ok": False, "error": str(exc)},
                )
                self.db.log_activity(module_name, title, "error", str(exc))
            finally:
                with self._lock:
                    self._active_types.pop(job_type, None)

        threading.Thread(target=_worker, daemon=True).start()
        return job_id

    def start_python_callable_job(
        self,
        job_type: str,
        module_name: str,
        title: str,
        fn: Callable[[Callable[[int, str], None]], Dict[str, Any]],
    ) -> str:
        existing = self.is_running(job_type)
        if existing:
            return existing

        job_id = str(uuid.uuid4())[:12]
        self.db.create_job(job_id, job_type, f"Iniciando: {title}")
        with self._lock:
            self._active_types[job_type] = job_id

        def _report(prog: int, msg: str) -> None:
            self.db.update_job(job_id, progress=prog, message=msg, append_log=msg)

        def _worker() -> None:
            try:
                res = fn(_report)
                self.db.update_job(
                    job_id,
                    progress=100,
                    status="completed",
                    message=f"Completado: {title}",
                    result=res,
                )
                self.db.log_activity(module_name, title, "success", f"Trabajo {job_id} completado.")
            except Exception as exc:
                self.db.update_job(
                    job_id,
                    progress=100,
                    status="failed",
                    message=f"Error: {exc}",
                    append_log=f"[ERROR] {exc}",
                    result={"ok": False, "error": str(exc)},
                )
                self.db.log_activity(module_name, title, "error", str(exc))
            finally:
                with self._lock:
                    self._active_types.pop(job_type, None)

        threading.Thread(target=_worker, daemon=True).start()
        return job_id


def py_exe() -> str:
    return sys.executable
