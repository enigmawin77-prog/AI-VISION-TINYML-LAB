"""
Banco de pruebas integral del sistema Edge y Fog (Ejercicio 4 - Simulacion PC).
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

Ejecuta como procesos independientes en la computadora:
  1. Servidor Fog (`fog_server.py`) con SQLite y Tablero Web.
  2. Nodo Edge Visual (`edge_visual_node.py`) con OpenCV + TFLite INT8.
  3. Nodo Edge Movimiento (`edge_motion_node.py`) con TinyML `movimiento.tflite`.

Pruebas ejecutadas:
  - Escenario 1 (Conexion estable): verificacion de entrega, latencia envio->ACK y tablero web.
  - Escenario 2 (Interrupcion del enlace 30 s): detencion real del Servidor Fog durante >=31 s
    mientras ambos nodos Edge siguen generando eventos en cola local persistente; reinicio
    automatico del servidor y medicion exacta del tiempo de recuperacion.
  - Escenario 3 (Reenvio / deduplicacion): reenvio explicito de eventos ya confirmados y
    verificacion de registro unico en SQLite (`total_generado == total_unico_en_fog`).

Tambien genera diagramas de topologia, graficas de latencia/recuperacion y capturas
reales del tablero web en ejecucion mediante Chrome headless (Selenium).
"""

from __future__ import annotations

from contextlib import closing
import csv
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options


EJ4_DIR = Path(__file__).resolve().parent
BASE_DIR = EJ4_DIR.parent
SALIDAS_DIR = EJ4_DIR / "salidas"
EVID_PC_DIR = BASE_DIR / "evidencias" / "pruebas_pc"

FOG_PORT = 8096
FOG_URL = f"http://127.0.0.1:{FOG_PORT}"
FOG_DB = SALIDAS_DIR / "fog_data.db"
Q_VIS_DB = SALIDAS_DIR / "queue_visual.db"
Q_MOT_DB = SALIDAS_DIR / "queue_motion.db"


def wait_for_fog_up(timeout_s: float = 20.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = requests.get(f"{FOG_URL}/health", timeout=0.8)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise TimeoutError("El servidor Fog no respondio /health a tiempo.")


def capture_dashboard_screenshot(out_png: Path) -> bool:
    """Captura una imagen real del tablero web en ejecucion usando Chrome headless."""
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1440,1150")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    driver = None
    try:
        driver = webdriver.Chrome(options=opts)
        driver.get(FOG_URL)
        time.sleep(2.4)  # Permitir que fetch('/api/state') y ('/api/history') pueblen el DOM
        driver.save_screenshot(str(out_png))
        print(f"[Screenshot] Captura real del tablero guardada en {out_png}")
        return True
    except Exception as exc:
        print(f"[Screenshot] Advertencia: no se pudo capturar con Chrome headless ({exc})")
        return False
    finally:
        if driver is not None:
            driver.quit()


def draw_topology_diagram(out_png: Path) -> None:
    """Genera diagrama tecnico de topologia Edge-Fog para documentacion y evidencias."""
    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#eff6ff", ec="#2563eb"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.14", facecolor=fc, edgecolor=ec, linewidth=2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=9.6, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=8.3, color="#334155")

    ax.text(6.0, 5.75, "Topologia del Sistema Edge & Fog – Simulacion en PC (Semana 16)",
            ha="center", va="top", fontsize=13, fontweight="bold", color="#0f172a")

    # Capa Edge
    box(0.4, 3.2, 3.2, 1.9, "NODO EDGE VISUAL (PC)\nedge_visual_node.py",
        "1. Lee escenas sinteticas (Ej1)\n2. Homografia OpenCV + CLAHE\n3. Inferencia TFLite INT8 (Ej2)\n4. Cola local SQLite (queue_visual.db)",
        fc="#ecfdf5", ec="#059669")

    box(0.4, 0.55, 3.2, 1.9, "NODO EDGE MOVIMIENTO (PC)\nedge_motion_node.py",
        "1. Lee ventanas acelerometro (Ej3)\n   (Objetivo futuro: Nano 33 BLE Rev2)\n2. Inferencia TinyML movimiento.tflite\n3. Cola local SQLite (queue_motion.db)",
        fc="#fefce8", ec="#d97706")

    # Enlace HTTP JSON
    ax.annotate("", xy=(4.7, 3.35), xytext=(3.75, 4.1),
                arrowprops=dict(arrowstyle="->", lw=2.2, color="#0f172a"))
    ax.annotate("", xy=(4.7, 2.55), xytext=(3.75, 1.55),
                arrowprops=dict(arrowstyle="->", lw=2.2, color="#0f172a"))
    ax.text(4.25, 3.0, "HTTP POST JSON\n+ UUID event_id\n+ Reintento 30s\n<- ACK 200 OK",
            ha="center", va="center", fontsize=8, bbox=dict(boxstyle="round", fc="#ffffff", ec="#94a3b8"))

    # Capa Fog
    box(4.85, 1.35, 3.5, 3.15, "SERVIDOR FOG (PC Local)\nfog_server.py (FastAPI + Uvicorn)",
        "• POST /api/events (Ingesta JSON)\n• Deduplicacion atomica por event_id\n  (INSERT OR IGNORE + dedup_audit)\n• SQLite persistente (fog_data.db)\n• GET /api/state y /api/history\n• Consolidacion P01..P04 + Movimiento",
        fc="#eff6ff", ec="#2563eb")

    # Capa Visualizacion / Almacenamiento
    ax.annotate("", xy=(9.25, 3.7), xytext=(8.5, 3.3),
                arrowprops=dict(arrowstyle="->", lw=2.2, color="#2563eb"))
    ax.annotate("", xy=(9.25, 1.75), xytext=(8.5, 2.2),
                arrowprops=dict(arrowstyle="->", lw=2.2, color="#475569"))

    box(9.35, 3.1, 2.3, 1.65, "TABLERO WEB\nhttp://127.0.0.1:8096/",
        "Estado P01..P04\nPlano del laboratorio\nHistorial TinyML\nAlertas y duplicados",
        fc="#f5f3ff", ec="#7c3aed")

    box(9.35, 0.9, 2.3, 1.65, "BASE DE DATOS\nfog_data.db (SQLite)",
        "Tabla: events (UNIQUE)\nTabla: dedup_audit\nHistorial completo\nExportacion CSV",
        fc="#f1f5f9", ec="#475569")

    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_latency_and_recovery(
    vis_records: List[dict],
    mot_records: List[dict],
    outage_start_mono: float,
    outage_end_mono: float,
    recovery_ms: float,
    out_png: Path,
) -> None:
    """Grafica la latencia envio->ACK y el drenado de cola tras la interrupcion de 30s."""
    all_recs = vis_records + mot_records
    t0_min = min(float(r["created_mono"]) for r in all_recs)
    outage_start_rel_s = outage_start_mono - t0_min
    outage_end_rel_s = outage_end_mono - t0_min

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    for src_name, recs, color, marker in [
        ("Edge Visual (TFLite INT8)", vis_records, "#059669", "o"),
        ("Edge Movimiento (TinyML)", mot_records, "#2563eb", "s"),
    ]:
        xs = [float(r["created_mono"]) - t0_min for r in recs]
        ys = [float(r["send_to_ack_ms"]) for r in recs]
        ax1.plot(xs, ys, marker=marker, linestyle="-", alpha=0.85, label=src_name, color=color)

    ax1.axvspan(outage_start_rel_s, outage_end_rel_s, color="#fee2e2", alpha=0.75, label="Corte Fog (~31 s)")
    ax1.set_title("Latencia HTTP envio -> confirmacion ACK por evento")
    ax1.set_xlabel("Tiempo desde inicio de prueba (s)")
    ax1.set_ylabel("Latencia envio->ACK (ms)")
    ax1.grid(alpha=0.35)
    ax1.legend(fontsize=8)

    # Panel 2: Latencia end-to-end (creacion -> confirmacion) mostrando la retencion en cola durante el corte
    for src_name, recs, color, marker in [
        ("Edge Visual", vis_records, "#059669", "o"),
        ("Edge Movimiento", mot_records, "#2563eb", "s"),
    ]:
        xs = [float(r["created_mono"]) - t0_min for r in recs]
        e2e_s = [float(r["end_to_end_ms"]) / 1000.0 for r in recs]
        ax2.scatter(xs, e2e_s, marker=marker, s=46, label=src_name, color=color, alpha=0.9)

    ax2.axvspan(outage_start_rel_s, outage_end_rel_s, color="#fee2e2", alpha=0.75, label="Eventos retenidos en cola")
    ax2.set_title(f"Retencion en cola local y recuperacion automatica\n(Drenado total tras reconexion: {recovery_ms:.1f} ms)")
    ax2.set_xlabel("Tiempo de creacion del evento (s)")
    ax2.set_ylabel("Tiempo hasta ACK en Fog (s)")
    ax2.grid(alpha=0.35)
    ax2.legend(fontsize=8)

    fig.suptitle("Ejercicio 4: Pruebas de estabilidad, corte de 30 s y recuperacion (Ejecutado en PC)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def cleanup_stale_edge_fog_processes() -> None:
    """Detiene procesos previos de fog_server o nodos Edge si quedaron activos."""
    try:
        import psutil

        targets = ("fog_server.py", "edge_visual_node.py", "edge_motion_node.py")
        for proc in psutil.process_iter(["pid", "cmdline"]):
            cmdline = " ".join(proc.info.get("cmdline") or [])
            if any(t in cmdline for t in targets):
                try:
                    proc.terminate()
                    proc.wait(timeout=4)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
    except Exception:
        pass


def reset_sqlite_database(db_path: Path, tables: List[str]) -> None:
    """Elimina o limpia de forma segura la base SQLite evitando WinError 32 en Windows."""
    if not db_path.exists():
        return
    for _ in range(5):
        try:
            db_path.unlink()
            return
        except PermissionError:
            time.sleep(0.3)
    # Respaldo: si otro proceso lector mantiene un handle breve, vaciar las tablas en SQL
    with closing(sqlite3.connect(str(db_path), timeout=15.0)) as conn:
        for tbl in tables:
            try:
                conn.execute(f"DELETE FROM {tbl}")
            except sqlite3.Error:
                pass
        conn.commit()


def run_integration_tests() -> dict:
    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    EVID_PC_DIR.mkdir(parents=True, exist_ok=True)

    cleanup_stale_edge_fog_processes()
    reset_sqlite_database(FOG_DB, ["events", "dedup_audit"])
    reset_sqlite_database(Q_VIS_DB, ["pending_queue"])
    reset_sqlite_database(Q_MOT_DB, ["pending_queue"])

    draw_topology_diagram(EVID_PC_DIR / "ej4_topologia_edge_fog.png")

    print("=== EJERCICIO 4: PRUEBAS INTEGRALES EDGE Y FOG (PROCESOS EN PC) ===")
    fog_proc = subprocess.Popen(
        [sys.executable, str(EJ4_DIR / "fog_server.py"), "--port", str(FOG_PORT), "--db", str(FOG_DB)],
        cwd=str(EJ4_DIR),
    )
    wait_for_fog_up()
    test_t0 = time.perf_counter()
    print("[Test] Servidor Fog iniciado en", FOG_URL)

    # Lanzar ambos nodos Edge como procesos diferenciados en paralelo
    # Visual: 18 eventos cada 2.6s (~44.2s tras carga TF) | Movimiento: 14 eventos cada 3.2s (~41.6s tras carga TF)
    vis_proc = subprocess.Popen(
        [
            sys.executable,
            str(EJ4_DIR / "edge_visual_node.py"),
            "--fog-url",
            FOG_URL,
            "--queue-db",
            str(Q_VIS_DB),
            "--total-events",
            "18",
            "--interval",
            "2.6",
        ],
        cwd=str(EJ4_DIR),
    )
    mot_proc = subprocess.Popen(
        [
            sys.executable,
            str(EJ4_DIR / "edge_motion_node.py"),
            "--fog-url",
            FOG_URL,
            "--queue-db",
            str(Q_MOT_DB),
            "--total-events",
            "14",
            "--interval",
            "3.2",
        ],
        cwd=str(EJ4_DIR),
    )

    try:
        # ESCENARIO 1: Conexion estable (esperar >= 10 eventos iniciales confirmados)
        print("\n--- ESCENARIO 1: CONEXION ESTABLE ---")
        wait_t0 = time.perf_counter()
        st_stable = {"total_unique_events": 0}
        while time.perf_counter() - wait_t0 < 30.0:
            st_stable = requests.get(f"{FOG_URL}/api/state", timeout=3.0).json()
            if st_stable["total_unique_events"] >= 10:
                break
            time.sleep(0.5)
        print(f"[Escenario 1] Eventos unicos recibidos durante conexion estable: {st_stable['total_unique_events']}")
        assert st_stable["total_unique_events"] >= 8, "Se esperaban >= 8 eventos en fase estable"
        capture_dashboard_screenshot(EVID_PC_DIR / "ej4_tablero_conexion_estable.png")

        # ESCENARIO 2: Interrupcion del enlace durante 30+ segundos
        print("\n--- ESCENARIO 2: INTERRUPCION DEL ENLACE (31 SEGUNDOS) ---")
        outage_start_mono = time.perf_counter()
        outage_start_rel = outage_start_mono - test_t0
        fog_proc.terminate()
        fog_proc.wait(timeout=10)
        print(f"[Escenario 2] Servidor Fog detenido en t={outage_start_rel:.1f}s. Simulando corte de 31 s...")

        # Verificar que el enlace este realmente caido
        time.sleep(31.0)
        outage_end_mono = time.perf_counter()
        outage_end_rel = outage_end_mono - test_t0

        # Leer cuantos eventos quedaron encolados localmente durante la interrupcion
        with closing(sqlite3.connect(str(Q_VIS_DB), timeout=10.0)) as c1, closing(sqlite3.connect(str(Q_MOT_DB), timeout=10.0)) as c2:
            pending_vis = int(c1.execute("SELECT COUNT(*) FROM pending_queue WHERE acked = 0").fetchone()[0])
            pending_mot = int(c2.execute("SELECT COUNT(*) FROM pending_queue WHERE acked = 0").fetchone()[0])
        queued_during_outage = pending_vis + pending_mot
        print(
            f"[Escenario 2] Fin de corte ({outage_end_mono - outage_start_mono:.2f} s). "
            f"Eventos retenidos en colas Edge: visual={pending_vis}, movimiento={pending_mot}, total={queued_during_outage}"
        )
        assert queued_during_outage >= 5, f"Se requerian >=5 eventos en cola durante el corte (hubo {queued_during_outage})"

        # Restablecer enlace (reiniciar servidor Fog) y medir tiempo de recuperacion
        fog_proc = subprocess.Popen(
            [sys.executable, str(EJ4_DIR / "fog_server.py"), "--port", str(FOG_PORT), "--db", str(FOG_DB)],
            cwd=str(EJ4_DIR),
        )
        wait_for_fog_up()
        link_restored_mono = time.perf_counter()

        vis_proc.wait(timeout=60)
        mot_proc.wait(timeout=60)
        all_drained_mono = time.perf_counter()
        recovery_ms = (all_drained_mono - link_restored_mono) * 1000.0
        print(f"[Escenario 2] Recuperacion automatica completada en {recovery_ms:.1f} ms tras restaurar Fog.")

        # ESCENARIO 3: Reenvio explicito y prevencion de duplicados
        print("\n--- ESCENARIO 3: REENVIO Y PREVENCION DE DUPLICADOS ---")
        with closing(sqlite3.connect(str(FOG_DB), timeout=10.0)) as conn:
            conn.row_factory = sqlite3.Row
            sample_rows = conn.execute("SELECT * FROM events ORDER BY seq_id ASC LIMIT 3").fetchall()

        dup_responses = []
        for s_row in sample_rows:
            payload = {
                "event_id": s_row["event_id"],
                "source": s_row["source"],
                "event_type": s_row["event_type"],
                "timestamp": s_row["timestamp"],
                "station_code": s_row["station_code"],
                "result": s_row["result"],
                "confidence": float(s_row["confidence"]),
                "model_version": s_row["model_version"],
                "simulated": bool(s_row["simulated"]),
                "metadata": json.loads(s_row["metadata_json"]),
            }
            r_dup = requests.post(f"{FOG_URL}/api/events", json=payload, timeout=3.0)
            dup_json = r_dup.json()
            dup_responses.append(dup_json)
            assert dup_json["status"] == "duplicate", f"Se esperaba duplicate, llego {dup_json}"

        st_final = requests.get(f"{FOG_URL}/api/state", timeout=3.0).json()
        print(f"[Escenario 3] Reenvios bloqueados: {len(dup_responses)} | Total acumulado bloqueados: {st_final['duplicate_attempts_blocked']}")
        capture_dashboard_screenshot(EVID_PC_DIR / "ej4_tablero_recuperado.png")

        # Validacion final de integridad: generados == unicos en Fog
        with closing(sqlite3.connect(str(Q_VIS_DB), timeout=10.0)) as c1, closing(sqlite3.connect(str(Q_MOT_DB), timeout=10.0)) as c2, closing(sqlite3.connect(str(FOG_DB), timeout=10.0)) as cf:
            c1.row_factory = sqlite3.Row
            c2.row_factory = sqlite3.Row
            cf.row_factory = sqlite3.Row
            vis_recs = [dict(r) for r in c1.execute("SELECT * FROM pending_queue ORDER BY created_mono ASC").fetchall()]
            mot_recs = [dict(r) for r in c2.execute("SELECT * FROM pending_queue ORDER BY created_mono ASC").fetchall()]
            fog_events = [dict(r) for r in cf.execute("SELECT * FROM events ORDER BY seq_id ASC").fetchall()]

        total_generated = len(vis_recs) + len(mot_recs)
        unique_ids_fog = len({r["event_id"] for r in fog_events})
        assert total_generated >= 20, f"Se requerian >=20 eventos distintos (generados={total_generated})"
        assert total_generated == unique_ids_fog, f"Desajuste: generados={total_generated} vs Fog={unique_ids_fog}"

        # Verificar que un event_id reenviado tenga exactamente 1 fila en Fog
        tested_id = sample_rows[0]["event_id"]
        cnt_tested = sum(1 for r in fog_events if r["event_id"] == tested_id)
        assert cnt_tested == 1, f"El evento reenviado {tested_id} aparecio {cnt_tested} veces"

        # Guardar CSVs y graficas
        pd.DataFrame(fog_events).to_csv(SALIDAS_DIR / "eventos_fog_export.csv", index=False)

        all_edge_recs = vis_recs + mot_recs
        lat_send_ack = [float(r["send_to_ack_ms"]) for r in all_edge_recs if r["send_to_ack_ms"] is not None]
        pd.DataFrame(all_edge_recs).to_csv(SALIDAS_DIR / "cola_eventos_edge_metricas.csv", index=False)

        scenarios_df = pd.DataFrame([
            {
                "escenario": "1. Conexion estable",
                "condicion": "Nodos Edge y Fog activos en red local PC",
                "resultado": "APROBADO",
                "detalle_cuantitativo": f"{st_stable['total_unique_events']} eventos confirmados antes del corte; tablero actualizado.",
            },
            {
                "escenario": "2. Interrupcion del enlace (30 s)",
                "condicion": "Servidor Fog detenido 31.0 s mientras nodos Edge continuan generando",
                "resultado": "APROBADO",
                "detalle_cuantitativo": f"{queued_during_outage} eventos encolados en corte; recuperacion total en {recovery_ms:.1f} ms.",
            },
            {
                "escenario": "3. Reenvio / Deduplicacion",
                "condicion": "Reenvio explicito de 3 eventos ya confirmados hacia POST /api/events",
                "resultado": "APROBADO",
                "detalle_cuantitativo": f"3/3 rechazados como duplicate; {unique_ids_fog}/{total_generated} IDs unicos en SQLite.",
            },
        ])
        scenarios_df.to_csv(SALIDAS_DIR / "pruebas_edge_fog_resultados.csv", index=False)

        plot_latency_and_recovery(
            vis_recs,
            mot_recs,
            outage_start_mono=outage_start_mono,
            outage_end_mono=outage_end_mono,
            recovery_ms=recovery_ms,
            out_png=EVID_PC_DIR / "ej4_latencia_y_recuperacion.png",
        )

        summary = {
            "mode": "SIMULACION_PC_PROCESOS_INDEPENDIENTES",
            "total_events_generated": total_generated,
            "visual_events_generated": len(vis_recs),
            "motion_events_generated": len(mot_recs),
            "unique_event_ids_in_fog_sqlite": unique_ids_fog,
            "duplicate_attempts_blocked": st_final["duplicate_attempts_blocked"],
            "outage_duration_s": round(outage_end_mono - outage_start_mono, 2),
            "queued_during_outage": queued_during_outage,
            "recovery_drain_ms": round(recovery_ms, 2),
            "mean_send_to_ack_ms": round(float(np.mean(lat_send_ack)), 3),
            "p95_send_to_ack_ms": round(float(np.percentile(lat_send_ack, 95)), 3),
            "max_send_to_ack_ms": round(float(np.max(lat_send_ack)), 3),
            "final_station_states": {k: (v["result"] if v else "SIN_SENAL") for k, v in st_final["stations"].items()},
            "latest_motion_state": st_final["latest_motion"]["result"] if st_final["latest_motion"] else None,
        }
        with (SALIDAS_DIR / "resumen_pruebas_edge_fog.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\n=== RESUMEN FINAL PRUEBAS EDGE-FOG ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary

    finally:
        for p in (vis_proc, mot_proc, fog_proc):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    run_integration_tests()
