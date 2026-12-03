"""Pruebas reales de integracion de todos los endpoints del Backend FastAPI."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plataforma_web.app import app, proc_mgr


def run_backend_checks() -> None:
    client = TestClient(app)

    print("1. Verificando /api/health y /api/overview ...")
    assert client.get("/api/health").status_code == 200
    ov = client.get("/api/overview").json()
    assert ov["total_exercises"] == 4
    print(f"   Overview OK: {ov['total_test_images']} imgs, models_ready={ov['models_ready_count']}/4")

    print("2. Verificando Ejercicio 1 (estado, carga de imagen, prueba individual y completa) ...")
    st1 = client.get("/api/ej1/state").json()
    assert len(st1["scenes"]) >= 12
    r_single = client.post("/api/ej1/run-test", json={"target_id": "synth/oblicua_01.png", "stations": ["P01", "P04"]})
    assert r_single.status_code == 200 and len(r_single.json()["rows"]) == 2
    r_all = client.post("/api/ej1/run-test", json={"target_id": "ALL", "stations": ["P01", "P02", "P03", "P04"]})
    assert r_all.status_code == 200 and r_all.json()["accuracy_b_pct"] == 100.0
    # Probar subida real de imagen PNG
    sample_png = (ROOT / "datos" / "ej1_escenas_prueba" / "frontal_01.png").read_bytes()
    r_up = client.post("/api/ej1/upload", files={"file": ("test_up.png", io.BytesIO(sample_png), "image/png")})
    assert r_up.status_code == 200
    up_id = r_up.json()["id"]
    r_up_test = client.post("/api/ej1/run-test", json={"target_id": up_id, "stations": ["P01", "P02", "P03", "P04"]})
    assert r_up_test.status_code == 200 and len(r_up_test.json()["rows"]) == 4
    # Limpiar imagen temporal subida
    (ROOT / "plataforma_web" / "uploads" / "ej1" / r_up.json()["name"]).unlink(missing_ok=True)
    print("   Ej1 API OK.")

    print("3. Verificando Ejercicio 2 (estado, conversion TFLite y prediccion en 3 versiones) ...")
    st2 = client.get("/api/ej2/status").json()
    assert st2["total_images"] == 480
    r_conv = client.post("/api/ej2/convert-tflite")
    assert r_conv.status_code == 200 and len(r_conv.json()["comparison"]) == 3
    r_p2 = client.post("/api/ej2/predict-sample", json={"sample_path": "sesion_4/LIBRE/sint_sesion_4_libre_001.png"})
    assert r_p2.status_code == 200 and r_p2.json()["tflite_int8"]["predicted_class"] == "LIBRE"
    print(f"   Ej2 API OK: INT8 pred={r_p2.json()['tflite_int8']['predicted_class']}")

    print("4. Verificando Ejercicio 3 (estado TinyML y prediccion de ventana) ...")
    st3 = client.get("/api/ej3/status").json()
    assert len(st3["test_windows"]) == 90
    r_p3 = client.post("/api/ej3/predict", json={"window_id": "WIN_0271"})
    assert r_p3.status_code == 200 and "SIMULACIÓN" in r_p3.json()["simulation_banner"]
    print(f"   Ej3 API OK: WIN_0271 -> {r_p3.json()['predicted_class']}")

    print("5. Verificando Ejercicio 4 (arranque Fog, generar eventos, duplicado, parada) ...")
    try:
        assert client.post("/api/ej4/process/fog/start").status_code == 200
        r_gen = client.post("/api/ej4/generate-events")
        assert r_gen.status_code == 200 and r_gen.json()["generated_count"] == 6
        r_dup = client.post("/api/ej4/resend-duplicate")
        assert r_dup.status_code == 200 and r_dup.json()["deduplication_verified"] is True
        snap = client.get("/api/ej4/snapshot").json()
        assert snap["processes"]["fog_server"]["running"] is True
        print(f"   Ej4 API OK: uniques={snap['fog_state']['total_unique_events']}, dedup_ok={r_dup.json()['deduplication_verified']}")
    finally:
        proc_mgr.stop_all()

    print("6. Verificando Centro de Pruebas y Descargas ...")
    r_t = client.post("/api/tests/run/ej1")
    assert r_t.status_code == 200
    jid = r_t.json()["job_id"]
    for _ in range(30):
        jb = client.get(f"/api/jobs/{jid}").json()
        if jb["status"] in ("completed", "failed"):
            break
        time.sleep(0.3)
    assert jb["status"] == "completed"
    r_exp = client.post("/api/tests/export")
    assert r_exp.status_code == 200
    cat = client.get("/api/deliverables").json()["items"]
    assert len(cat) == 10
    for key in ("word_report", "pptx_slides", "source_zip", "tflite_zip", "csv_zip", "tests_report_csv"):
        dl = client.get(f"/api/download/{key}")
        assert dl.status_code == 200 and len(dl.content) > 100
    # Verificar proteccion contra path traversal
    assert client.get("/api/preview-image/ej1_synth/../../README.md").status_code in (403, 404)
    print("   Centro de Pruebas y Descargas OK.")
    print("=== TODAS LAS PRUEBAS DEL BACKEND APROBADAS ===")


if __name__ == "__main__":
    run_backend_checks()
