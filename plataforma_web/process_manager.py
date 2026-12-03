"""
Gestor real de procesos independientes para el Ejercicio 4 (Edge & Fog):
  - fog_server.py (puerto 8096)
  - edge_visual_node.py
  - edge_motion_node.py
Incluye generacion manual de eventos, simulacion de corte de red de 30 s,
recuperacion automatica y verificacion de deduplicacion por event_id.
"""

from __future__ import annotations

from contextlib import closing
import atexit
import csv
import importlib
import json
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import requests

from .platform_db import PlatformDB


BASE_DIR = Path(__file__).resolve().parent.parent
EJ4_DIR = BASE_DIR / "ejercicio4_edge_fog"
SALIDAS_DIR = EJ4_DIR / "salidas"
FOG_DB = SALIDAS_DIR / "fog_data.db"
Q_VIS_DB = SALIDAS_DIR / "queue_visual.db"
Q_MOT_DB = SALIDAS_DIR / "queue_motion.db"
FOG_PORT = 8096
FOG_URL = f"http://127.0.0.1:{FOG_PORT}"

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(EJ4_DIR))
sys.path.insert(0, str(BASE_DIR / "ejercicio1_opencv"))

_common_schema = importlib.import_module("common_schema")
EdgeEvent = _common_schema.EdgeEvent
PersistentEdgeOutbox = _common_schema.PersistentEdgeOutbox


class EdgeFogProcessManager:
    def __init__(self, db: PlatformDB) -> None:
        self.db = db
        self._lock = threading.Lock()
        self.fog_proc: Optional[subprocess.Popen] = None
        self.vis_proc: Optional[subprocess.Popen] = None
        self.mot_proc: Optional[subprocess.Popen] = None

        self.outage_active: bool = False
        self.outage_remaining_s: int = 0
        self.last_recovery_ms: Optional[float] = None
        self.last_dedup_check: Optional[dict] = None
        self._outage_cancel = threading.Event()
        self._scene_cursor = 0
        self._win_cursor = 0

        atexit.register(self.stop_all)

    def _is_alive(self, proc: Optional[subprocess.Popen]) -> bool:
        return proc is not None and proc.poll() is None

    def _wait_fog_ready(self, timeout_s: float = 12.0) -> bool:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            try:
                r = requests.get(f"{FOG_URL}/health", timeout=0.6)
                if r.status_code == 200:
                    return True
            except requests.RequestException:
                pass
            time.sleep(0.2)
        return False

    def start_fog(self) -> dict:
        with self._lock:
            # Si ya responde en 8096 (por ejemplo de otra instancia), adoptarlo/informar
            if self._is_alive(self.fog_proc) or self._wait_fog_ready(timeout_s=0.4):
                return {"started": True, "message": "Servidor Fog ya estaba en ejecucion.", "pid": self.fog_proc.pid if self.fog_proc else None}
            SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
            self.fog_proc = subprocess.Popen(
                [sys.executable, str(EJ4_DIR / "fog_server.py"), "--port", str(FOG_PORT), "--db", str(FOG_DB)],
                cwd=str(EJ4_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        ok = self._wait_fog_ready(timeout_s=12.0)
        if not ok:
            raise RuntimeError("No se pudo iniciar el servidor Fog en puerto 8096.")
        self.db.log_activity("ej4", "Iniciar Servidor Fog", "success", f"Servidor Fog activo en {FOG_URL} (PID {self.fog_proc.pid}).")
        return {"started": True, "pid": self.fog_proc.pid, "url": FOG_URL}

    def stop_fog(self) -> dict:
        with self._lock:
            if self._is_alive(self.fog_proc):
                self.fog_proc.terminate()
                try:
                    self.fog_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.fog_proc.kill()
                self.fog_proc = None
        self.db.log_activity("ej4", "Detener Servidor Fog", "warning", "Servidor Fog detenido.")
        return {"stopped": True}

    def start_edge_visual(self) -> dict:
        with self._lock:
            if self._is_alive(self.vis_proc):
                return {"started": True, "message": "Nodo Edge Visual ya estaba activo.", "pid": self.vis_proc.pid}
            self.vis_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(EJ4_DIR / "edge_visual_node.py"),
                    "--fog-url",
                    FOG_URL,
                    "--queue-db",
                    str(Q_VIS_DB),
                    "--total-events",
                    "0",
                    "--interval",
                    "3.2",
                ],
                cwd=str(EJ4_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        self.db.log_activity("ej4", "Iniciar Nodo Edge Visual", "success", f"edge_visual_node.py activo (PID {self.vis_proc.pid}).")
        return {"started": True, "pid": self.vis_proc.pid}

    def stop_edge_visual(self) -> dict:
        with self._lock:
            if self._is_alive(self.vis_proc):
                self.vis_proc.terminate()
                try:
                    self.vis_proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    self.vis_proc.kill()
                self.vis_proc = None
        self.db.log_activity("ej4", "Detener Nodo Edge Visual", "info", "Nodo Edge Visual detenido.")
        return {"stopped": True}

    def start_edge_motion(self) -> dict:
        with self._lock:
            if self._is_alive(self.mot_proc):
                return {"started": True, "message": "Nodo Edge Movimiento ya estaba activo.", "pid": self.mot_proc.pid}
            self.mot_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(EJ4_DIR / "edge_motion_node.py"),
                    "--fog-url",
                    FOG_URL,
                    "--queue-db",
                    str(Q_MOT_DB),
                    "--total-events",
                    "0",
                    "--interval",
                    "3.8",
                ],
                cwd=str(EJ4_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        self.db.log_activity("ej4", "Iniciar Nodo Edge Movimiento", "success", f"edge_motion_node.py activo (PID {self.mot_proc.pid}).")
        return {"started": True, "pid": self.mot_proc.pid}

    def stop_edge_motion(self) -> dict:
        with self._lock:
            if self._is_alive(self.mot_proc):
                self.mot_proc.terminate()
                try:
                    self.mot_proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    self.mot_proc.kill()
                self.mot_proc = None
        self.db.log_activity("ej4", "Detener Nodo Edge Movimiento", "info", "Nodo Edge Movimiento detenido.")
        return {"stopped": True}

    def stop_all(self) -> dict:
        self._outage_cancel.set()
        self.outage_active = False
        self.outage_remaining_s = 0
        self.stop_edge_visual()
        self.stop_edge_motion()
        self.stop_fog()
        # Tambien detener procesos huerfanos del Ej. 4 si fueron lanzados desde otra consola
        try:
            import psutil

            targets = ("fog_server.py", "edge_visual_node.py", "edge_motion_node.py")
            for proc in psutil.process_iter(["pid", "cmdline"]):
                cmdline = " ".join(proc.info.get("cmdline") or [])
                if any(t in cmdline for t in targets):
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except psutil.TimeoutExpired:
                        proc.kill()
        except Exception:
            pass
        return {"stopped_all": True}

    def generate_manual_events(self) -> dict:
        """
        Genera un lote real inmediato (4 eventos visuales P01..P04 con OpenCV+TFLite INT8
        y 2 eventos de movimiento con movimiento.tflite) y los coloca en las colas Edge.
        Si Fog esta activo se entregan de inmediato; si esta en corte se retienen en SQLite.
        """
        ej1_mod = importlib.import_module("ejercicio1_opencv")
        vis_mod = importlib.import_module("edge_visual_node")
        mot_mod = importlib.import_module("edge_motion_node")
        CANONICAL_SLOT_BOXES = ej1_mod.CANONICAL_SLOT_BOXES
        STATIONS = ej1_mod.STATIONS
        apply_gray_world_and_clahe = ej1_mod.apply_gray_world_and_clahe
        detect_board_and_rectify = ej1_mod.detect_board_and_rectify
        LocalVisualTFLiteClassifier = vis_mod.LocalVisualTFLiteClassifier
        SCENES_DIR = vis_mod.SCENES_DIR
        TFLITE_VISUAL_PATH = vis_mod.TFLITE_VISUAL_PATH
        load_scene_list = vis_mod.load_scene_list
        ACCEL_CSV = mot_mod.ACCEL_CSV
        LocalMotionTinyMLClassifier = mot_mod.LocalMotionTinyMLClassifier
        TFLITE_MOTION_PATH = mot_mod.TFLITE_MOTION_PATH
        load_test_windows = mot_mod.load_test_windows

        if not TFLITE_VISUAL_PATH.exists():
            raise FileNotFoundError("Falta modelo_tarjetas_int8.tflite. Entrena/convierte el Ejercicio 2 primero.")
        if not TFLITE_MOTION_PATH.exists():
            raise FileNotFoundError("Falta movimiento.tflite. Entrena el Ejercicio 3 primero.")

        scenes = load_scene_list()
        fname = scenes[self._scene_cursor % len(scenes)]
        self._scene_cursor += 1
        scene_bgr = cv2.imread(str(SCENES_DIR / fname))
        rectified, _, _ = detect_board_and_rectify(scene_bgr)
        norm_board = apply_gray_world_and_clahe(rectified)

        vis_clf = LocalVisualTFLiteClassifier(TFLITE_VISUAL_PATH)
        vis_box = PersistentEdgeOutbox(Q_VIS_DB, fog_url=FOG_URL, timeout_s=1.0)
        generated_events: List[dict] = []

        for pid in STATIONS:
            x0, y0, x1, y1 = CANONICAL_SLOT_BOXES[pid]
            pred_label, conf = vis_clf.predict_roi(norm_board[y0:y1, x0:x1])
            ev = EdgeEvent(
                source="edge-visual-01",
                event_type="visual_post_state",
                station_code=pid,
                result=pred_label,
                confidence=round(conf, 4),
                model_version="modelo_tarjetas_int8.tflite",
                simulated=True,
                metadata={"scene_file": fname, "trigger": "manual_web"},
            )
            vis_box.enqueue(ev)
            generated_events.append(ev.model_dump())

        mot_clf = LocalMotionTinyMLClassifier(TFLITE_MOTION_PATH)
        mot_box = PersistentEdgeOutbox(Q_MOT_DB, fog_url=FOG_URL, timeout_s=1.0)
        windows = load_test_windows(ACCEL_CSV)
        for _ in range(2):
            wid, arr, ref_lbl = windows[self._win_cursor % len(windows)]
            self._win_cursor += 1
            pred_lbl, conf = mot_clf.predict_window(arr)
            ev = EdgeEvent(
                source="edge-motion-01",
                event_type="motion_state",
                station_code=None,
                result=pred_lbl,
                confidence=round(conf, 4),
                model_version="movimiento.tflite",
                simulated=True,
                metadata={"window_id": wid, "expected_synthetic": ref_lbl, "trigger": "manual_web"},
            )
            mot_box.enqueue(ev)
            generated_events.append(ev.model_dump())

        acked_v, pend_v = vis_box.flush_pending()
        acked_m, pend_m = mot_box.flush_pending()

        self.db.log_activity(
            "ej4",
            "Generar eventos manuales",
            "success",
            f"Generados {len(generated_events)} eventos (confirmados={acked_v + acked_m}, en cola={pend_v + pend_m}).",
        )
        return {
            "generated_count": len(generated_events),
            "acked_now": acked_v + acked_m,
            "pending_total": pend_v + pend_m,
            "events": generated_events,
        }

    def simulate_outage_30s(self, duration_s: int = 30) -> dict:
        if self.outage_active:
            return {"already_active": True, "remaining_s": self.outage_remaining_s}

        self._outage_cancel.clear()
        self.outage_active = True
        self.outage_remaining_s = duration_s
        self.stop_fog()
        self.db.log_activity("ej4", f"Corte de red ({duration_s}s)", "warning", f"Servidor Fog detenido durante {duration_s} segundos. Los nodos Edge encolan eventos localmente.")

        def _countdown_and_restore() -> None:
            try:
                for rem in range(duration_s, 0, -1):
                    if self._outage_cancel.is_set():
                        return
                    self.outage_remaining_s = rem
                    time.sleep(1.0)
                if not self._outage_cancel.is_set():
                    self.restore_connection_now()
            finally:
                self.outage_active = False
                self.outage_remaining_s = 0

        threading.Thread(target=_countdown_and_restore, daemon=True).start()
        return {"started": True, "duration_s": duration_s}

    def restore_connection_now(self) -> dict:
        self._outage_cancel.set()
        self.outage_active = False
        self.outage_remaining_s = 0
        self.start_fog()

        t0 = time.perf_counter()
        vis_box = PersistentEdgeOutbox(Q_VIS_DB, fog_url=FOG_URL, timeout_s=1.5)
        mot_box = PersistentEdgeOutbox(Q_MOT_DB, fog_url=FOG_URL, timeout_s=1.5)
        av, pv = vis_box.flush_pending()
        am, pm = mot_box.flush_pending()
        # Esperar brevemente si los procesos Edge estan drenando tambien
        deadline = time.perf_counter() + 6.0
        while (vis_box.pending_count() + mot_box.pending_count()) > 0 and time.perf_counter() < deadline:
            vis_box.flush_pending()
            mot_box.flush_pending()
            time.sleep(0.25)
        recovery_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_recovery_ms = recovery_ms
        self.db.log_activity(
            "ej4",
            "Restablecer conexión Fog",
            "success",
            f"Enlace restaurado y cola drenada en {recovery_ms} ms (recuperados={av + am}).",
        )
        return {
            "restored": True,
            "drained_count": av + am,
            "pending_remaining": vis_box.pending_count() + mot_box.pending_count(),
            "recovery_ms": recovery_ms,
        }

    def resend_duplicate_and_verify(self) -> dict:
        if not self._wait_fog_ready(timeout_s=0.6):
            raise RuntimeError("El Servidor Fog debe estar activo para verificar reenvio de duplicados.")
        if not FOG_DB.exists():
            raise RuntimeError("No hay eventos registrados aun en fog_data.db.")

        with closing(sqlite3.connect(str(FOG_DB), timeout=10.0)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM events ORDER BY seq_id DESC LIMIT 1").fetchone()
            if not row:
                raise RuntimeError("No hay eventos en fog_data.db. Genera eventos primero.")

        payload = {
            "event_id": row["event_id"],
            "source": row["source"],
            "event_type": row["event_type"],
            "timestamp": row["timestamp"],
            "station_code": row["station_code"],
            "result": row["result"],
            "confidence": float(row["confidence"]),
            "model_version": row["model_version"],
            "simulated": bool(row["simulated"]),
            "metadata": json.loads(row["metadata_json"]),
        }
        resp = requests.post(f"{FOG_URL}/api/events", json=payload, timeout=3.0).json()
        with closing(sqlite3.connect(str(FOG_DB), timeout=10.0)) as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM events WHERE event_id = ?", (row["event_id"],)).fetchone()[0])

        res = {
            "tested_event_id": row["event_id"],
            "server_response": resp.get("status"),
            "rows_in_sqlite_for_id": cnt,
            "deduplication_verified": (resp.get("status") == "duplicate" and cnt == 1),
        }
        self.last_dedup_check = res
        self.db.log_activity(
            "ej4",
            "Verificar prevención de duplicados",
            "success" if res["deduplication_verified"] else "error",
            f"Reenvio de {row['event_id'][:12]}... -> respuesta={resp.get('status')}, filas={cnt}",
        )
        return res

    def get_snapshot(self) -> dict:
        fog_up = self._wait_fog_ready(timeout_s=0.35)
        vis_up = self._is_alive(self.vis_proc)
        mot_up = self._is_alive(self.mot_proc)

        state = {
            "total_unique_events": 0,
            "visual_events_count": 0,
            "motion_events_count": 0,
            "duplicate_attempts_blocked": 0,
            "stations": {"P01": None, "P02": None, "P03": None, "P04": None},
            "station_counts": {"LIBRE": 0, "OCUPADO": 0, "MANTENIMIENTO": 0, "SIN_SENAL": 4},
            "latest_motion": None,
        }
        recent_events: List[dict] = []

        if fog_up:
            try:
                state = requests.get(f"{FOG_URL}/api/state", timeout=1.2).json()
                hist = requests.get(f"{FOG_URL}/api/history?limit=16", timeout=1.2).json()
                recent_events = hist.get("recent_events", [])
            except requests.RequestException:
                fog_up = False
        elif FOG_DB.exists():
            # Leer ultimo estado guardado en SQLite aun cuando Fog esta detenido en corte
            with closing(sqlite3.connect(str(FOG_DB), timeout=5.0)) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    state["total_unique_events"] = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
                    state["visual_events_count"] = int(conn.execute("SELECT COUNT(*) FROM events WHERE event_type='visual_post_state'").fetchone()[0])
                    state["motion_events_count"] = int(conn.execute("SELECT COUNT(*) FROM events WHERE event_type='motion_state'").fetchone()[0])
                    state["duplicate_attempts_blocked"] = int(conn.execute("SELECT COUNT(*) FROM dedup_audit").fetchone()[0])
                    counts = {"LIBRE": 0, "OCUPADO": 0, "MANTENIMIENTO": 0, "SIN_SENAL": 0}
                    for pid in ("P01", "P02", "P03", "P04"):
                        r = conn.execute(
                            "SELECT event_id, source, timestamp, station_code, result, confidence, model_version, received_at FROM events WHERE event_type='visual_post_state' AND station_code=? ORDER BY seq_id DESC LIMIT 1",
                            (pid,),
                        ).fetchone()
                        if r:
                            d = dict(r)
                            state["stations"][pid] = d
                            counts[d["result"]] = counts.get(d["result"], 0) + 1
                        else:
                            counts["SIN_SENAL"] += 1
                    state["station_counts"] = counts
                    mr = conn.execute(
                        "SELECT event_id, source, timestamp, result, confidence, model_version, received_at FROM events WHERE event_type='motion_state' ORDER BY seq_id DESC LIMIT 1"
                    ).fetchone()
                    state["latest_motion"] = dict(mr) if mr else None
                    recent_events = [dict(r) for r in conn.execute("SELECT * FROM events ORDER BY seq_id DESC LIMIT 16").fetchall()]
                except sqlite3.Error:
                    pass

        def _queue_stats(qdb: Path) -> dict:
            if not qdb.exists():
                return {"pending": 0, "acked": 0, "latencies": [], "mean_ms": 0.0}
            with closing(sqlite3.connect(str(qdb), timeout=5.0)) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    pend = int(conn.execute("SELECT COUNT(*) FROM pending_queue WHERE acked=0").fetchone()[0])
                    ackd = int(conn.execute("SELECT COUNT(*) FROM pending_queue WHERE acked=1").fetchone()[0])
                    rows = conn.execute(
                        "SELECT event_id, send_to_ack_ms, end_to_end_ms, created_iso FROM pending_queue WHERE acked=1 ORDER BY created_mono DESC LIMIT 30"
                    ).fetchall()
                    lats = [dict(r) for r in reversed(rows)]
                    vals = [float(r["send_to_ack_ms"]) for r in lats if r["send_to_ack_ms"] is not None]
                    return {
                        "pending": pend,
                        "acked": ackd,
                        "latencies": lats,
                        "mean_ms": round(float(np.mean(vals)), 2) if vals else 0.0,
                    }
                except sqlite3.Error:
                    return {"pending": 0, "acked": 0, "latencies": [], "mean_ms": 0.0}

        q_vis = _queue_stats(Q_VIS_DB)
        q_mot = _queue_stats(Q_MOT_DB)
        all_vals = [float(x["send_to_ack_ms"]) for x in (q_vis["latencies"] + q_mot["latencies"]) if x.get("send_to_ack_ms") is not None]

        return {
            "processes": {
                "fog_server": {"running": fog_up, "pid": self.fog_proc.pid if self._is_alive(self.fog_proc) else None, "url": FOG_URL},
                "edge_visual": {"running": vis_up, "pid": self.vis_proc.pid if vis_up else None},
                "edge_motion": {"running": mot_up, "pid": self.mot_proc.pid if mot_up else None},
            },
            "outage": {
                "active": self.outage_active,
                "remaining_s": self.outage_remaining_s,
                "last_recovery_ms": self.last_recovery_ms,
            },
            "queues": {
                "visual": q_vis,
                "motion": q_mot,
                "total_pending": q_vis["pending"] + q_mot["pending"],
                "mean_latency_ms": round(float(np.mean(all_vals)), 2) if all_vals else 0.0,
            },
            "fog_state": state,
            "recent_events": recent_events,
            "last_dedup_check": self.last_dedup_check,
        }
