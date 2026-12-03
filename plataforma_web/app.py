"""
Servidor principal de la Plataforma Web Integral:
  SEMANA 16 - AI VISION & TINYML LAB

Ejecucion local:
  python plataforma_web/app.py
Abrir en el navegador:
  http://127.0.0.1:8000/
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import matplotlib
matplotlib.use("Agg")
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


PLATFORM_DIR = Path(__file__).resolve().parent
BASE_DIR = PLATFORM_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from plataforma_web.job_runner import JobRunner  # noqa: E402
from plataforma_web.platform_db import PlatformDB  # noqa: E402
from plataforma_web.process_manager import EdgeFogProcessManager  # noqa: E402
from plataforma_web.services import PlatformServices, UPLOADS_EJ1, UPLOADS_EJ2  # noqa: E402


db = PlatformDB()
jobs = JobRunner(db)
proc_mgr = EdgeFogProcessManager(db)
svc = PlatformServices(db, jobs, proc_mgr)

(PLATFORM_DIR / "static" / "css").mkdir(parents=True, exist_ok=True)
(PLATFORM_DIR / "static" / "js").mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SEMANA 16 – AI VISION & TINYML LAB")
app.mount("/static", StaticFiles(directory=str(PLATFORM_DIR / "static")), name="static")


class Ej1RunRequest(BaseModel):
    target_id: str = "ALL"
    stations: List[str] = ["P01", "P02", "P03", "P04"]


class Ej2PredictRequest(BaseModel):
    sample_path: str


class Ej3PredictRequest(BaseModel):
    window_id: str


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (PLATFORM_DIR / "templates" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "platform": "SEMANA 16 – AI VISION & TINYML LAB"}


@app.get("/api/overview")
def api_overview() -> dict:
    return svc.get_overview()


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict:
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado")
    return job


# ---- PREVIEW IMAGES (SEGURAS) ----
@app.get("/api/preview-image/{bucket}/{filepath:path}")
def api_preview_image(bucket: str, filepath: str) -> FileResponse:
    bucket_roots = {
        "ej1_synth": (BASE_DIR / "datos" / "ej1_escenas_prueba").resolve(),
        "ej1_upload": UPLOADS_EJ1.resolve(),
        "ej1_annotated": (BASE_DIR / "ejercicio1_opencv" / "salidas" / "escenas_rotuladas").resolve(),
        "ej2_cut": (BASE_DIR / "datos" / "ej2_recortes_tarjetas").resolve(),
        "ej2_upload": UPLOADS_EJ2.resolve(),
        "platform_preview": (PLATFORM_DIR / "previews").resolve(),
        "evidencias": (BASE_DIR / "evidencias").resolve(),
    }
    if bucket not in bucket_roots:
        raise HTTPException(status_code=404, detail="Bucket de imagen invalido")
    root = bucket_roots[bucket]
    target = (root / filepath).resolve()
    if root not in target.parents and target != root:
        raise HTTPException(status_code=403, detail="Ruta no permitida")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Imagen no encontrada")
    return FileResponse(path=str(target))


# ---- EJERCICIO 1: OPENCV ----
@app.get("/api/ej1/state")
def api_ej1_state() -> dict:
    return svc.get_ej1_state()


@app.post("/api/ej1/generate")
def api_ej1_generate() -> dict:
    try:
        return svc.generate_ej1_synthetic()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/ej1/upload")
async def api_ej1_upload(file: UploadFile = File(...)) -> dict:
    ext = Path(file.filename or "upload.png").suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        raise HTTPException(status_code=400, detail="Formato no soportado. Usa PNG, JPG, BMP o WEBP.")
    safe_name = f"usr_{int(time.time())}_{Path(file.filename or 'img.png').name.replace(' ', '_')}"
    dest = UPLOADS_EJ1 / safe_name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    db.log_activity("ej1", "Cargar imagen desde PC", "success", f"Imagen subida: {safe_name}")
    return {"id": f"upload/{safe_name}", "name": safe_name, "url": f"/api/preview-image/ej1_upload/{safe_name}"}


@app.post("/api/ej1/run-test")
def api_ej1_run_test(req: Ej1RunRequest) -> dict:
    try:
        return svc.run_ej1_test(req.target_id, req.stations)
    except Exception as exc:
        db.log_activity("ej1", "Error al ejecutar prueba", "error", str(exc))
        raise HTTPException(status_code=400, detail=str(exc))


# ---- EJERCICIO 2: TENSORFLOW ----
@app.get("/api/ej2/status")
def api_ej2_status() -> dict:
    return svc.get_ej2_status()


@app.post("/api/ej2/train")
def api_ej2_train() -> dict:
    job_id = svc.start_ej2_train_job()
    return {"job_id": job_id}


@app.post("/api/ej2/convert-tflite")
def api_ej2_convert() -> dict:
    try:
        return svc.convert_ej2_tflite()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/ej2/predict-sample")
def api_ej2_predict_sample(req: Ej2PredictRequest) -> dict:
    root = (BASE_DIR / "datos" / "ej2_recortes_tarjetas").resolve()
    target = (root / req.sample_path).resolve()
    if root not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Muestra no encontrada")
    try:
        res = svc.predict_ej2_image(target)
        res["image_url"] = f"/api/preview-image/ej2_cut/{req.sample_path}"
        return res
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/ej2/predict-upload")
async def api_ej2_predict_upload(file: UploadFile = File(...)) -> dict:
    ext = Path(file.filename or "cut.png").suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        raise HTTPException(status_code=400, detail="Formato de imagen no soportado.")
    safe_name = f"cut_{int(time.time())}_{Path(file.filename or 'cut.png').name.replace(' ', '_')}"
    dest = UPLOADS_EJ2 / safe_name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        res = svc.predict_ej2_image(dest)
        res["image_url"] = f"/api/preview-image/ej2_upload/{safe_name}"
        return res
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


# ---- EJERCICIO 3: TINYML ----
@app.get("/api/ej3/status")
def api_ej3_status() -> dict:
    return svc.get_ej3_status()


@app.post("/api/ej3/generate")
def api_ej3_generate() -> dict:
    try:
        return svc.generate_ej3_signals()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/ej3/train")
def api_ej3_train() -> dict:
    job_id = svc.start_ej3_train_job()
    return {"job_id": job_id}


@app.post("/api/ej3/predict")
def api_ej3_predict(req: Ej3PredictRequest) -> dict:
    try:
        return svc.predict_ej3_window(req.window_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---- EJERCICIO 4: EDGE & FOG ----
@app.get("/api/ej4/snapshot")
def api_ej4_snapshot() -> dict:
    return proc_mgr.get_snapshot()


@app.post("/api/ej4/process/{target}/{action}")
def api_ej4_process(target: str, action: str) -> dict:
    try:
        if target == "fog" and action == "start":
            return proc_mgr.start_fog()
        if target == "fog" and action == "stop":
            return proc_mgr.stop_fog()
        if target == "edge_visual" and action == "start":
            return proc_mgr.start_edge_visual()
        if target == "edge_visual" and action == "stop":
            return proc_mgr.stop_edge_visual()
        if target == "edge_motion" and action == "start":
            return proc_mgr.start_edge_motion()
        if target == "edge_motion" and action == "stop":
            return proc_mgr.stop_edge_motion()
        if target == "all" and action == "stop":
            return proc_mgr.stop_all()
        raise HTTPException(status_code=400, detail="Accion de proceso invalida")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/ej4/generate-events")
def api_ej4_generate_events() -> dict:
    try:
        return proc_mgr.generate_manual_events()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ej4/outage-30s")
def api_ej4_outage() -> dict:
    return proc_mgr.simulate_outage_30s(30)


@app.post("/api/ej4/restore")
def api_ej4_restore() -> dict:
    return proc_mgr.restore_connection_now()


@app.post("/api/ej4/resend-duplicate")
def api_ej4_resend_duplicate() -> dict:
    try:
        return proc_mgr.resend_duplicate_and_verify()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ej4/full-test")
def api_ej4_full_test() -> dict:
    job_id = svc.start_ej4_full_test_job()
    return {"job_id": job_id}


# ---- CENTRO DE PRUEBAS Y VALIDACION ----
@app.get("/api/tests/status")
def api_tests_status() -> dict:
    return {
        "tests": db.get_test_results(),
        "files_check": svc.verify_generated_files(),
        "recent_jobs": db.get_recent_jobs(10),
        "activity": db.get_recent_activity(20),
    }


@app.post("/api/tests/run/{target}")
def api_tests_run(target: str) -> dict:
    if target not in ("ej1", "ej2", "ej3", "ej4", "all"):
        raise HTTPException(status_code=400, detail="Objetivo invalido")
    job_id = svc.start_validation_job(target)
    return {"job_id": job_id}


@app.post("/api/tests/export")
def api_tests_export() -> dict:
    rep = svc.export_test_center_reports()
    return {
        "exported": True,
        "csv_url": "/api/download/tests_report_csv",
        "json_url": "/api/download/tests_report_json",
        "report": rep,
    }


# ---- INFORMES Y DESCARGAS ----
@app.get("/api/deliverables")
def api_deliverables() -> dict:
    return {"items": svc.get_deliverables_catalog()}


@app.post("/api/deliverables/regenerate")
def api_deliverables_regenerate() -> dict:
    try:
        return svc.regenerate_documents()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/download/{key}")
def api_download(key: str) -> FileResponse:
    try:
        path = svc.resolve_download(key)
        return FileResponse(path=str(path), filename=path.name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor Web Integral – SEMANA 16 AI VISION & TINYML LAB")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"Iniciando SEMANA 16 - AI VISION & TINYML LAB en http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
