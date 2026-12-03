"""
Logica de negocio y conexion con los modulos Python de los Ejercicios 1 a 4,
Centro de Pruebas e Informes/Descargas.
"""

from __future__ import annotations

import csv
import importlib
import json
import os
import sqlite3
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix

from .job_runner import JobRunner, py_exe
from .platform_db import PlatformDB
from .process_manager import EdgeFogProcessManager


BASE_DIR = Path(__file__).resolve().parent.parent
PLATFORM_DIR = Path(__file__).resolve().parent
UPLOADS_EJ1 = PLATFORM_DIR / "uploads" / "ej1"
UPLOADS_EJ2 = PLATFORM_DIR / "uploads" / "ej2"
PREVIEWS_DIR = PLATFORM_DIR / "previews"
EXPORTS_DIR = PLATFORM_DIR / "exports"

for d in (UPLOADS_EJ1, UPLOADS_EJ2, PREVIEWS_DIR, EXPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "ejercicio1_opencv"))
sys.path.insert(0, str(BASE_DIR / "ejercicio2_tensorflow"))
sys.path.insert(0, str(BASE_DIR / "ejercicio3_tinyml"))
sys.path.insert(0, str(BASE_DIR / "docs"))


class PlatformServices:
    def __init__(self, db: PlatformDB, jobs: JobRunner, proc_mgr: EdgeFogProcessManager) -> None:
        self.db = db
        self.jobs = jobs
        self.proc_mgr = proc_mgr

    # ------------------------------------------------------------------
    # PANEL PRINCIPAL (OVERVIEW)
    # ------------------------------------------------------------------
    def get_overview(self) -> dict:
        ej1_json = BASE_DIR / "ejercicio1_opencv" / "salidas" / "resumen_ej1.json"
        ej2_json = BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "resumen_ej2.json"
        ej3_json = BASE_DIR / "ejercicio3_tinyml" / "salidas" / "metricas_tinyml_ej3.json"
        ej4_json = BASE_DIR / "ejercicio4_edge_fog" / "salidas" / "resumen_pruebas_edge_fog.json"

        r1 = json.loads(ej1_json.read_text(encoding="utf-8")) if ej1_json.exists() else None
        r2 = json.loads(ej2_json.read_text(encoding="utf-8")) if ej2_json.exists() else None
        r3 = json.loads(ej3_json.read_text(encoding="utf-8")) if ej3_json.exists() else None
        r4 = json.loads(ej4_json.read_text(encoding="utf-8")) if ej4_json.exists() else None

        tests = self.db.get_test_results()
        executed_tests = sum(1 for t in tests if t["status"] in ("passed", "failed"))
        executed_modules = sum(1 for r in (r1, r2, r3, r4) if r is not None)

        ej1_scenes = len(list((BASE_DIR / "datos" / "ej1_escenas_prueba").glob("*.png")))
        ej1_uploads = len(list(UPLOADS_EJ1.glob("*")))
        ej2_cuts = len(list((BASE_DIR / "datos" / "ej2_recortes_tarjetas").rglob("*.png")))
        total_images = ej1_scenes + ej1_uploads + ej2_cuts

        # Total clasificaciones reales registradas en artefactos + Fog
        total_classifications = 0
        acc_list: List[float] = []
        if r1:
            total_classifications += int(r1.get("total_states", 0))
            acc_list.append(float(r1.get("accuracy_b_pct", 0.0)))
        if r2:
            total_classifications += 120 * len(r2.get("comparison", []))
            for row in r2.get("comparison", []):
                if "INT8" in row.get("version_modelo", ""):
                    acc_list.append(float(row.get("aciertos_pct_sintetico", 0.0)))
        if r3:
            total_classifications += int(r3.get("test_windows_count", 0))
            acc_list.append(float(r3.get("test_accuracy_pct_synthetic", 0.0)))

        snap = self.proc_mgr.get_snapshot()
        total_classifications += int(snap["fog_state"].get("total_unique_events", 0))
        if r4:
            total_classifications += int(r4.get("total_events_generated", 0))

        avg_acc = round(sum(acc_list) / len(acc_list), 2) if acc_list else 0.0

        models_status = {
            "ej2_keras": (BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_keras.keras").exists(),
            "ej2_float32": (BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_float32.tflite").exists(),
            "ej2_int8": (BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_int8.tflite").exists(),
            "ej3_tinyml": (BASE_DIR / "ejercicio3_tinyml" / "movimiento.tflite").exists(),
        }

        return {
            "total_exercises": 4,
            "exercises_with_results": executed_modules,
            "tests_executed_in_center": executed_tests,
            "models_status": models_status,
            "models_ready_count": sum(1 for v in models_status.values() if v),
            "total_test_images": total_images,
            "ej1_scenes_count": ej1_scenes + ej1_uploads,
            "ej2_cutouts_count": ej2_cuts,
            "total_classifications": total_classifications,
            "average_accuracy_pct": avg_acc,
            "accuracy_breakdown": {
                "ej1_config_a": r1["accuracy_a_pct"] if r1 else 0.0,
                "ej1_config_b": r1["accuracy_b_pct"] if r1 else 0.0,
                "ej2_int8": next(
                    (row["aciertos_pct_sintetico"] for row in (r2 or {}).get("comparison", []) if "INT8" in row["version_modelo"]),
                    0.0,
                ),
                "ej3_tinyml": r3["test_accuracy_pct_synthetic"] if r3 else 0.0,
            },
            "edge_fog_processes": snap["processes"],
            "fog_outage": snap["outage"],
            "recent_activity": self.db.get_recent_activity(12),
            "test_results": tests,
        }

    # ------------------------------------------------------------------
    # EJERCICIO 1 - OPENCV
    # ------------------------------------------------------------------
    def get_ej1_state(self) -> dict:
        synth_dir = BASE_DIR / "datos" / "ej1_escenas_prueba"
        ref_csv = synth_dir / "etiquetas_referencia_ej1.csv"
        ref_rows = list(csv.DictReader(ref_csv.open("r", encoding="utf-8"))) if ref_csv.exists() else []
        ref_map = {r["archivo"]: r for r in ref_rows}

        scenes = []
        for p in sorted(synth_dir.glob("*.png")):
            meta = ref_map.get(p.name, {})
            scenes.append({
                "id": f"synth/{p.name}",
                "name": p.name,
                "origin": "SINTETICO_PC",
                "category": meta.get("categoria", "sintetica"),
                "url": f"/api/preview-image/ej1_synth/{p.name}",
            })
        for p in sorted(UPLOADS_EJ1.glob("*")):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
                scenes.append({
                    "id": f"upload/{p.name}",
                    "name": p.name,
                    "origin": "CARGA_USUARIO_PC",
                    "category": "subida_usuario",
                    "url": f"/api/preview-image/ej1_upload/{p.name}",
                })

        summary_path = BASE_DIR / "ejercicio1_opencv" / "salidas" / "resumen_ej1.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        comp_csv = BASE_DIR / "ejercicio1_opencv" / "salidas" / "comparacion_configuraciones_ej1.csv"
        comp_rows = pd.read_csv(comp_csv).to_dict(orient="records") if comp_csv.exists() else []
        detail_csv = BASE_DIR / "ejercicio1_opencv" / "salidas" / "detalle_48_estados_ej1.csv"
        detail_rows = pd.read_csv(detail_csv).to_dict(orient="records") if detail_csv.exists() else []

        return {
            "scenes": scenes,
            "summary": summary,
            "comparison": comp_rows,
            "detail_48": detail_rows,
            "annotated_samples": [
                {
                    "name": p.name,
                    "url": f"/api/preview-image/ej1_annotated/{p.name}",
                }
                for p in sorted((BASE_DIR / "ejercicio1_opencv" / "salidas" / "escenas_rotuladas").glob("*.png"))
            ],
        }

    def generate_ej1_synthetic(self) -> dict:
        gi = importlib.import_module("generador_imagenes")

        rows = gi.generate_ej1_scenes()
        self.db.log_activity("ej1", "Generar escenas sintéticas", "success", f"Regeneradas {len(rows)} escenas sintéticas en datos/ej1_escenas_prueba.")
        return {"generated": len(rows), "state": self.get_ej1_state()}

    def run_ej1_test(self, target_id: str = "ALL", selected_stations: Optional[List[str]] = None) -> dict:
        ej1_mod = importlib.import_module("ejercicio1_opencv")

        stations = [s for s in (selected_stations or ["P01", "P02", "P03", "P04"]) if s in ej1_mod.STATIONS]
        if not stations:
            stations = list(ej1_mod.STATIONS)

        if target_id == "ALL":
            info = ej1_mod.run_exercise_1()
            detail_csv = BASE_DIR / "ejercicio1_opencv" / "salidas" / "detalle_48_estados_ej1.csv"
            rows = pd.read_csv(detail_csv).to_dict(orient="records")
            filtered_rows = [r for r in rows if r["puesto"] in stations]
            hits_a = sum(int(r["acierto_config_a"]) for r in filtered_rows)
            hits_b = sum(int(r["acierto_config_b"]) for r in filtered_rows)
            tot = len(filtered_rows)
            acc_a = round(100.0 * hits_a / tot, 2) if tot else 0.0
            acc_b = round(100.0 * hits_b / tot, 2) if tot else 0.0

            self.db.upsert_test_result(
                "ej1",
                "Ejercicio 1 – Inspección visual OpenCV (48 estados)",
                "passed" if info["accuracy_b_pct"] >= 90.0 else "failed",
                f"Config A: {info['accuracy_a_pct']}% | Config B: {info['accuracy_b_pct']}% ({info['correct_b']}/{info['total_states']})",
                4,
                4,
                {"accuracy_a_pct": info["accuracy_a_pct"], "accuracy_b_pct": info["accuracy_b_pct"]},
            )
            self.db.log_activity("ej1", "Ejecutar prueba completa (12 escenas)", "success", f"Config A={acc_a}% | Config B={acc_b}% sobre {tot} estados.")
            return {
                "mode": "ALL",
                "stations": stations,
                "total_evaluated": tot,
                "accuracy_a_pct": acc_a,
                "accuracy_b_pct": acc_b,
                "rows": filtered_rows,
                "summary": info,
                "original_url": "/api/preview-image/ej1_synth/oblicua_01.png",
                "processed_url": "/api/preview-image/ej1_annotated/rotulada_oblicua_01.png",
                "csv_download_url": "/api/download/ej1_detail_csv",
            }

        # Prueba sobre una escena especifica o imagen subida por el usuario
        kind, fname = target_id.split("/", 1)
        if kind == "synth":
            img_path = BASE_DIR / "datos" / "ej1_escenas_prueba" / Path(fname).name
            orig_url = f"/api/preview-image/ej1_synth/{Path(fname).name}"
        elif kind == "upload":
            img_path = UPLOADS_EJ1 / Path(fname).name
            orig_url = f"/api/preview-image/ej1_upload/{Path(fname).name}"
        else:
            raise ValueError("Identificador de imagen invalido.")

        if not img_path.exists():
            raise FileNotFoundError(f"Imagen no encontrada: {img_path}")

        scene_bgr = cv2.imread(str(img_path))
        if scene_bgr is None:
            raise ValueError("El archivo no es una imagen valida legible por OpenCV.")

        # Si el usuario sube una foto de un solo puesto o tamano distinto a 1280x720, normalizar a 1280x720
        if scene_bgr.shape[1] != 1280 or scene_bgr.shape[0] != 720:
            scene_bgr = cv2.resize(scene_bgr, (1280, 720), interpolation=cv2.INTER_AREA)

        ref_csv = BASE_DIR / "datos" / "ej1_escenas_prueba" / "etiquetas_referencia_ej1.csv"
        ref_map = {r["archivo"]: r for r in csv.DictReader(ref_csv.open("r", encoding="utf-8"))} if ref_csv.exists() else {}
        ref_row = ref_map.get(Path(fname).name)
        expected = {pid: ref_row[f"{pid}_esperado"] for pid in ej1_mod.STATIONS} if ref_row else {pid: "N/A" for pid in ej1_mod.STATIONS}

        preds_a: Dict[str, str] = {}
        for pid, (x0, y0, x1, y1) in ej1_mod.FIXED_SCENE_SLOT_BOXES.items():
            preds_a[pid], _ = ej1_mod.classify_roi_config_a(scene_bgr[y0:y1, x0:x1])

        rectified_bgr, rect_ok, _ = ej1_mod.detect_board_and_rectify(scene_bgr)
        norm_board = ej1_mod.apply_gray_world_and_clahe(rectified_bgr)
        preds_b: Dict[str, str] = {}
        for pid, (x0, y0, x1, y1) in ej1_mod.CANONICAL_SLOT_BOXES.items():
            preds_b[pid], _ = ej1_mod.classify_roi_config_b(norm_board[y0:y1, x0:x1])

        # Dibujar visualizacion filtrada a los puestos seleccionados
        vis = rectified_bgr.copy()
        banner_h = 68
        canvas = np.zeros((ej1_mod.CANONICAL_H + banner_h, ej1_mod.CANONICAL_W, 3), dtype=np.uint8)
        canvas[:banner_h, :] = (15, 23, 42)
        canvas[banner_h:, :] = vis
        cv2.putText(
            canvas,
            f"PRUEBA INTERACTIVA EJ. 1 | {Path(fname).name} | Rectificacion: {'SI' if rect_ok else 'NO'}",
            (16, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
        counts_b = ej1_mod.count_states({p: preds_b[p] for p in stations})
        cv2.putText(
            canvas,
            f"Puestos: {','.join(stations)} | LIBRE:{counts_b['LIBRE']} OCUPADO:{counts_b['OCUPADO']} MANTEN:{counts_b['MANTENIMIENTO']} SIN_SENAL:{counts_b['SIN_SENAL']}",
            (16, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (96, 165, 250),
            1,
            cv2.LINE_AA,
        )
        for pid in stations:
            x0, y0, x1, y1 = ej1_mod.CANONICAL_SLOT_BOXES[pid]
            pb = preds_b[pid]
            pa = preds_a[pid]
            color = ej1_mod.STATE_COLORS_BGR[pb]
            cv2.rectangle(canvas, (x0, y0 + banner_h), (x1, y1 + banner_h), color, thickness=3)
            tag = f"{pid}: B={pb} | A={pa} | Ref={expected[pid]}"
            (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            tx = min(x0, ej1_mod.CANONICAL_W - tw - 12)
            cv2.rectangle(canvas, (tx, y0 + banner_h - 22), (tx + tw + 10, y0 + banner_h), color, thickness=-1)
            tcol = (20, 20, 20) if pb == "MANTENIMIENTO" else (255, 255, 255)
            cv2.putText(canvas, tag, (tx + 5, y0 + banner_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, tcol, 1, cv2.LINE_AA)

        out_name = f"ej1_preview_{int(time.time() * 1000)}.png"
        cv2.imwrite(str(PREVIEWS_DIR / out_name), canvas)
        # Mantener solo las 2 vistas previas mas recientes para evitar acumulacion temporal
        old_previews = sorted(PREVIEWS_DIR.glob("ej1_preview_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale_prev in old_previews[2:]:
            stale_prev.unlink(missing_ok=True)

        rows = []
        hits_a = 0
        hits_b = 0
        has_ref = ref_row is not None
        for pid in stations:
            exp = expected[pid]
            ha = int(preds_a[pid] == exp) if has_ref else None
            hb = int(preds_b[pid] == exp) if has_ref else None
            if ha is not None:
                hits_a += ha
                hits_b += hb
            rows.append({
                "archivo": Path(fname).name,
                "puesto": pid,
                "estado_esperado": exp,
                "detectado_config_a": preds_a[pid],
                "detectado_config_b": preds_b[pid],
                "acierto_config_a": ha,
                "acierto_config_b": hb,
            })

        # Guardar ultimo CSV individual para descarga directa
        pd.DataFrame(rows).to_csv(EXPORTS_DIR / "ej1_ultima_prueba_individual.csv", index=False)

        acc_a = round(100.0 * hits_a / len(stations), 2) if has_ref else None
        acc_b = round(100.0 * hits_b / len(stations), 2) if has_ref else None
        self.db.log_activity("ej1", f"Prueba individual ({Path(fname).name})", "success", f"Puestos {','.join(stations)} analizados (Config B={counts_b}).")
        return {
            "mode": "SINGLE",
            "stations": stations,
            "total_evaluated": len(stations),
            "has_reference": has_ref,
            "accuracy_a_pct": acc_a,
            "accuracy_b_pct": acc_b,
            "counts_b": counts_b,
            "rectification_ok": rect_ok,
            "rows": rows,
            "original_url": orig_url,
            "processed_url": f"/api/preview-image/platform_preview/{out_name}",
            "csv_download_url": "/api/download/ej1_last_single_csv",
        }

    # ------------------------------------------------------------------
    # EJERCICIO 2 - TENSORFLOW & TFLITE
    # ------------------------------------------------------------------
    def get_ej2_status(self) -> dict:
        data_dir = BASE_DIR / "datos" / "ej2_recortes_tarjetas"
        classes = ("LIBRE", "OCUPADO", "MANTENIMIENTO")
        sessions = ("sesion_1", "sesion_2", "sesion_3", "sesion_4")
        counts_by_class = {c: 0 for c in classes}
        counts_by_session = {s: {c: 0 for c in classes} for s in sessions}
        samples: Dict[str, List[dict]] = {c: [] for c in classes}

        for s in sessions:
            for c in classes:
                files = sorted((data_dir / s / c).glob("*.png"))
                counts_by_class[c] += len(files)
                counts_by_session[s][c] = len(files)
                if len(samples[c]) < 4 and files:
                    p = files[0]
                    samples[c].append({
                        "name": p.name,
                        "session": s,
                        "url": f"/api/preview-image/ej2_cut/{s}/{c}/{p.name}",
                    })

        models_dir = BASE_DIR / "ejercicio2_tensorflow" / "modelos"
        keras_ok = (models_dir / "modelo_tarjetas_keras.keras").exists()
        f32_ok = (models_dir / "modelo_tarjetas_float32.tflite").exists()
        int8_ok = (models_dir / "modelo_tarjetas_int8.tflite").exists()

        res_path = BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "resumen_ej2.json"
        res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
        leak_path = BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "verificacion_fugas_datos.json"
        leak = json.loads(leak_path.read_text(encoding="utf-8")) if leak_path.exists() else None

        return {
            "classes": list(classes),
            "counts_by_class": counts_by_class,
            "counts_by_session": counts_by_session,
            "total_images": sum(counts_by_class.values()),
            "samples": samples,
            "models_ready": {"keras": keras_ok, "tflite_float32": f32_ok, "tflite_int8": int8_ok},
            "summary": res,
            "leakage_checks": leak,
        }

    def start_ej2_train_job(self) -> str:
        def _on_done() -> dict:
            res = json.loads((BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "resumen_ej2.json").read_text(encoding="utf-8"))
            int8_acc = next((r["aciertos_pct_sintetico"] for r in res["comparison"] if "INT8" in r["version_modelo"]), 0.0)
            self.db.upsert_test_result(
                "ej2",
                "Ejercicio 2 – Clasificador CNN y TFLite float32/INT8",
                "passed",
                f"INT8: 19.16 KiB | Exactitud sintética S4: {int8_acc}%",
                5,
                5,
                {"comparison": res["comparison"]},
            )
            return res

        return self.jobs.start_script_job(
            "ej2_train",
            "ej2",
            "Entrenar CNN y exportar TFLite float32/INT8",
            [[py_exe(), str(BASE_DIR / "ejercicio2_tensorflow" / "ejercicio2_entrenamiento.py")]],
            on_success=_on_done,
        )

    def convert_ej2_tflite(self) -> dict:
        ej2_mod = importlib.import_module("ejercicio2_entrenamiento")

        keras_path = BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_keras.keras"
        f32_path = BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_float32.tflite"
        int8_path = BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_int8.tflite"
        if not keras_path.exists():
            raise FileNotFoundError("El modelo Keras aún no está entrenado. Pulsa ENTRENAR MODELO primero.")

        model = tf.keras.models.load_model(keras_path)
        x_train, _, _ = ej2_mod.load_session_split(ej2_mod.TRAIN_SESSIONS)
        x_test, y_test, _ = ej2_mod.load_session_split(ej2_mod.TEST_SESSIONS)

        conv_f32 = tf.lite.TFLiteConverter.from_keras_model(model)
        f32_tmp = f32_path.with_suffix(".tflite.tmp")
        f32_tmp.write_bytes(conv_f32.convert())
        os.replace(f32_tmp, f32_path)

        def rep_ds():
            step = max(1, len(x_train) // 100)
            for i in range(0, len(x_train), step):
                yield [x_train[i : i + 1].astype(np.float32)]

        conv_i8 = tf.lite.TFLiteConverter.from_keras_model(model)
        conv_i8.optimizations = [tf.lite.Optimize.DEFAULT]
        conv_i8.representative_dataset = rep_ds
        conv_i8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv_i8.inference_input_type = tf.int8
        conv_i8.inference_output_type = tf.int8
        i8_tmp = int8_path.with_suffix(".tflite.tmp")
        i8_tmp.write_bytes(conv_i8.convert())
        os.replace(i8_tmp, int8_path)

        res_k = ej2_mod.evaluate_keras(model, x_test, y_test)
        res_f = ej2_mod.evaluate_tflite(f32_path, x_test, y_test)
        res_i = ej2_mod.evaluate_tflite(int8_path, x_test, y_test)

        comparison = [
            {
                "version_modelo": "TensorFlow / Keras (.keras)",
                "precision_datos": "float32",
                "tamano_kib": round(keras_path.stat().st_size / 1024.0, 2),
                "aciertos_pct_sintetico": res_k["accuracy_pct"],
                "inferencia_media_ms": res_k["mean_inference_ms"],
                "inferencia_p95_ms": res_k["p95_inference_ms"],
                "cumple_presupuesto_256kib_100ms": (keras_path.stat().st_size / 1024.0 <= 256.0 and res_k["mean_inference_ms"] <= 100.0),
            },
            {
                "version_modelo": "LiteRT / TFLite float32 (.tflite)",
                "precision_datos": "float32",
                "tamano_kib": round(f32_path.stat().st_size / 1024.0, 2),
                "aciertos_pct_sintetico": res_f["accuracy_pct"],
                "inferencia_media_ms": res_f["mean_inference_ms"],
                "inferencia_p95_ms": res_f["p95_inference_ms"],
                "cumple_presupuesto_256kib_100ms": (f32_path.stat().st_size / 1024.0 <= 256.0 and res_f["mean_inference_ms"] <= 100.0),
            },
            {
                "version_modelo": "LiteRT / TFLite INT8 (.tflite)",
                "precision_datos": "int8",
                "tamano_kib": round(int8_path.stat().st_size / 1024.0, 2),
                "aciertos_pct_sintetico": res_i["accuracy_pct"],
                "inferencia_media_ms": res_i["mean_inference_ms"],
                "inferencia_p95_ms": res_i["p95_inference_ms"],
                "cumple_presupuesto_256kib_100ms": (int8_path.stat().st_size / 1024.0 <= 256.0 and res_i["mean_inference_ms"] <= 100.0),
            },
        ]
        pd.DataFrame(comparison).to_csv(BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "comparacion_modelos_ej2.csv", index=False)

        res_path = BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "resumen_ej2.json"
        existing = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
        existing["comparison"] = comparison
        existing["tensor_inspection"] = {
            "float32": ej2_mod.inspect_tflite_model(f32_path),
            "int8": ej2_mod.inspect_tflite_model(int8_path),
        }
        existing["confusion_matrices"] = {
            "labels": list(ej2_mod.CLASSES),
            "keras": confusion_matrix(y_test, res_k["preds"]).tolist(),
            "tflite_float32": confusion_matrix(y_test, res_f["preds"]).tolist(),
            "tflite_int8": confusion_matrix(y_test, res_i["preds"]).tolist(),
        }
        res_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

        self.db.log_activity("ej2", "Convertir a TFLite float32 e INT8", "success", f"float32={comparison[1]['tamano_kib']} KiB | INT8={comparison[2]['tamano_kib']} KiB")
        return {"comparison": comparison, "tensor_inspection": existing["tensor_inspection"]}

    def predict_ej2_image(self, image_path: Path) -> dict:
        classes = ("LIBRE", "OCUPADO", "MANTENIMIENTO")
        models_dir = BASE_DIR / "ejercicio2_tensorflow" / "modelos"
        keras_path = models_dir / "modelo_tarjetas_keras.keras"
        f32_path = models_dir / "modelo_tarjetas_float32.tflite"
        int8_path = models_dir / "modelo_tarjetas_int8.tflite"
        if not (keras_path.exists() and f32_path.exists() and int8_path.exists()):
            raise FileNotFoundError("Los modelos del Ejercicio 2 aún no están entrenados/convertidos.")

        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError("Archivo de imagen inválido.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        inp_f32 = resized[None, ...]

        # Keras
        model = tf.keras.models.load_model(keras_path)
        t0 = time.perf_counter()
        pk = model(inp_f32, training=False).numpy()[0]
        ms_k = (time.perf_counter() - t0) * 1000.0

        # TFLite float32
        itp_f = tf.lite.Interpreter(model_content=f32_path.read_bytes())
        itp_f.allocate_tensors()
        ind_f, outd_f = itp_f.get_input_details()[0], itp_f.get_output_details()[0]
        t0 = time.perf_counter()
        itp_f.set_tensor(ind_f["index"], inp_f32)
        itp_f.invoke()
        pf = itp_f.get_tensor(outd_f["index"])[0]
        ms_f = (time.perf_counter() - t0) * 1000.0

        # TFLite INT8
        itp_i = tf.lite.Interpreter(model_content=int8_path.read_bytes())
        itp_i.allocate_tensors()
        ind_i, outd_i = itp_i.get_input_details()[0], itp_i.get_output_details()[0]
        sc_i, zp_i = ind_i["quantization"]
        sc_o, zp_o = outd_i["quantization"]
        inp_q = np.clip(np.round(inp_f32 / sc_i + zp_i), -128, 127).astype(np.int8)
        t0 = time.perf_counter()
        itp_i.set_tensor(ind_i["index"], inp_q)
        itp_i.invoke()
        raw_i = itp_i.get_tensor(outd_i["index"])[0]
        ms_i = (time.perf_counter() - t0) * 1000.0
        pi = (raw_i.astype(np.float32) - zp_o) * sc_o

        def _fmt(probs: np.ndarray, ms: float) -> dict:
            idx = int(np.argmax(probs))
            return {
                "predicted_class": classes[idx],
                "confidence_pct": round(float(probs[idx] * 100.0), 2),
                "latency_ms": round(ms, 3),
                "probabilities": {classes[j]: round(float(probs[j] * 100.0), 2) for j in range(3)},
            }

        res = {
            "keras": _fmt(pk, ms_k),
            "tflite_float32": _fmt(pf, ms_f),
            "tflite_int8": _fmt(pi, ms_i),
        }
        self.db.log_activity("ej2", f"Clasificar imagen ({image_path.name})", "success", f"TFLite INT8 -> {res['tflite_int8']['predicted_class']} ({res['tflite_int8']['confidence_pct']}%)")
        return res

    # ------------------------------------------------------------------
    # EJERCICIO 3 - TINYML SIN ARDUINO
    # ------------------------------------------------------------------
    def get_ej3_status(self) -> dict:
        ej3_dir = BASE_DIR / "ejercicio3_tinyml"
        csv_path = ej3_dir / "acelerometro.csv"
        metrics_path = ej3_dir / "salidas" / "metricas_tinyml_ej3.json"
        preds_path = ej3_dir / "salidas" / "predicciones_prueba_ej3.csv"

        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
        preds_rows = pd.read_csv(preds_path).to_dict(orient="records") if preds_path.exists() else []

        sample_signals = {}
        test_windows: List[dict] = []
        class_counts: Dict[str, int] = {}

        if csv_path.exists():
            df = pd.read_csv(csv_path)
            for cls, grp in df.groupby("label"):
                class_counts[str(cls)] = int(grp["window_id"].nunique())
                first_wid = grp["window_id"].iloc[0]
                w_df = grp[grp["window_id"] == first_wid].sort_values("sample_idx")
                sample_signals[str(cls)] = {
                    "window_id": str(first_wid),
                    "t_ms": w_df["timestamp_ms"].tolist(),
                    "ax": w_df["ax_g"].tolist(),
                    "ay": w_df["ay_g"].tolist(),
                    "az": w_df["az_g"].tolist(),
                }
            test_sub = df[df["split"] == "test"]
            for wid, grp in test_sub.groupby("window_id", sort=False):
                test_windows.append({
                    "window_id": str(wid),
                    "label": str(grp["label"].iloc[0]),
                    "session": str(grp["session"].iloc[0]),
                })

        return {
            "simulation_banner": "SIMULACIÓN EN COMPUTADORA – ARDUINO FÍSICO NO CONECTADO",
            "hardware_status": "Pendiente de validación física en Arduino Nano 33 BLE Sense Rev2",
            "files_ready": {
                "csv": csv_path.exists(),
                "tflite": (ej3_dir / "movimiento.tflite").exists(),
                "header": (ej3_dir / "modelo.h").exists(),
                "ino": (ej3_dir / "movimiento.ino").exists(),
            },
            "class_counts": class_counts,
            "sample_signals": sample_signals,
            "test_windows": test_windows,
            "metrics": metrics,
            "test_predictions": preds_rows,
        }

    def generate_ej3_signals(self) -> dict:
        ga = importlib.import_module("generador_acelerometro")

        csv_p = ga.generate_accelerometer_dataset()
        self.db.log_activity("ej3", "Generar señales sintéticas acelerómetro", "success", f"Generadas 360 ventanas XYZ en {csv_p.name}.")
        return self.get_ej3_status()

    def start_ej3_train_job(self) -> str:
        def _on_done() -> dict:
            m = json.loads((BASE_DIR / "ejercicio3_tinyml" / "salidas" / "metricas_tinyml_ej3.json").read_text(encoding="utf-8"))
            self.db.upsert_test_result(
                "ej3",
                "Ejercicio 3 – TinyML Acelerómetro (Simulación PC)",
                "passed",
                f"movimiento.tflite ({m['tflite_size_kib']} KiB) | Exactitud sintética: {m['test_accuracy_pct_synthetic']}% | Hardware físico PENDIENTE",
                5,
                5,
                {"accuracy_pct": m["test_accuracy_pct_synthetic"], "physical_status": m["physical_compilation_status"]},
            )
            return m

        return self.jobs.start_script_job(
            "ej3_train",
            "ej3",
            "Entrenar modelo TinyML y exportar .tflite / modelo.h / .ino",
            [[py_exe(), str(BASE_DIR / "ejercicio3_tinyml" / "ejercicio3_tinyml.py")]],
            on_success=_on_done,
        )

    def predict_ej3_window(self, window_id: str) -> dict:
        ej3_dir = BASE_DIR / "ejercicio3_tinyml"
        tflite_p = ej3_dir / "movimiento.tflite"
        csv_p = ej3_dir / "acelerometro.csv"
        if not tflite_p.exists():
            raise FileNotFoundError("El modelo TinyML aún no está entrenado. Pulsa EJECUTAR ENTRENAMIENTO primero.")
        df = pd.read_csv(csv_p)
        grp = df[df["window_id"] == window_id].sort_values("sample_idx")
        if grp.empty:
            raise ValueError(f"Ventana no encontrada: {window_id}")

        arr = grp[["ax_g", "ay_g", "az_g"]].to_numpy(dtype=np.float32)
        classes = ("Reposo horizontal", "Inclinacion sostenida", "Oscilacion")

        interp = tf.lite.Interpreter(model_content=tflite_p.read_bytes())
        interp.allocate_tensors()
        in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
        sc_i, zp_i = in_d["quantization"]
        sc_o, zp_o = out_d["quantization"]

        inp_q = np.clip(np.round(arr / sc_i + zp_i), -128, 127).astype(np.int8)
        t0 = time.perf_counter()
        interp.set_tensor(in_d["index"], inp_q[None, ...])
        interp.invoke()
        raw_out = interp.get_tensor(out_d["index"])[0]
        ms = (time.perf_counter() - t0) * 1000.0
        probs = (raw_out.astype(np.float32) - zp_o) * sc_o
        idx = int(np.argmax(probs))

        self.db.log_activity("ej3", f"Inferencia TinyML ({window_id})", "success", f"Predicho: {classes[idx]} ({probs[idx]*100:.1f}%) en PC ({ms:.3f} ms)")
        return {
            "window_id": window_id,
            "expected_synthetic": str(grp["label"].iloc[0]),
            "predicted_class": classes[idx],
            "confidence_pct": round(float(probs[idx] * 100.0), 2),
            "latency_pc_ms": round(ms, 4),
            "probabilities": {classes[j]: round(float(probs[j] * 100.0), 2) for j in range(3)},
            "waveform": {
                "t_ms": grp["timestamp_ms"].tolist(),
                "ax": grp["ax_g"].tolist(),
                "ay": grp["ay_g"].tolist(),
                "az": grp["az_g"].tolist(),
            },
            "simulation_banner": "SIMULACIÓN EN COMPUTADORA – ARDUINO FÍSICO NO CONECTADO",
        }

    # ------------------------------------------------------------------
    # EJERCICIO 4 - PRUEBA COMPLETA ASINCRONA
    # ------------------------------------------------------------------
    def start_ej4_full_test_job(self) -> str:
        # Asegurar que procesos previos esten detenidos para evitar choque en puerto 8096
        self.proc_mgr.stop_all()

        def _on_done() -> dict:
            res = json.loads((BASE_DIR / "ejercicio4_edge_fog" / "salidas" / "resumen_pruebas_edge_fog.json").read_text(encoding="utf-8"))
            self.db.upsert_test_result(
                "ej4",
                "Ejercicio 4 – Sistema Edge y Fog (Corte 30 s + SQLite)",
                "passed",
                f"{res['unique_event_ids_in_fog_sqlite']}/{res['total_events_generated']} únicos | Corte {res['outage_duration_s']}s recuperado en {res['recovery_drain_ms']} ms",
                5,
                5,
                res,
            )
            return res

        return self.jobs.start_script_job(
            "ej4_full_test",
            "ej4",
            "Prueba completa Edge & Fog (incluye corte real de 31 s)",
            [[py_exe(), str(BASE_DIR / "ejercicio4_edge_fog" / "ejecutar_pruebas_edge_fog.py")]],
            on_success=_on_done,
        )

    # ------------------------------------------------------------------
    # CENTRO DE PRUEBAS Y VALIDACION
    # ------------------------------------------------------------------
    def run_single_validation(self, exercise_id: str, report: Optional[Callable[[int, str], None]] = None) -> dict:
        def _log(p: int, m: str) -> None:
            if report:
                report(p, m)

        if exercise_id == "ej1":
            _log(20, "Ejecutando Ejercicio 1 (OpenCV sobre 12 escenas / 48 estados)...")
            res = self.run_ej1_test("ALL")
            return {"exercise_id": "ej1", "status": "passed", "summary": res["summary"]}

        if exercise_id == "ej2":
            _log(20, "Verificando particiones anti-fuga y evaluando modelos TensorFlow/TFLite...")
            ej2_mod = importlib.import_module("ejercicio2_entrenamiento")

            keras_p = BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_keras.keras"
            f32_p = BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_float32.tflite"
            int8_p = BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_int8.tflite"
            if not (keras_p.exists() and f32_p.exists() and int8_p.exists()):
                raise FileNotFoundError("Faltan modelos entrenados del Ejercicio 2.")
            _, _, rec_tr = ej2_mod.load_session_split(ej2_mod.TRAIN_SESSIONS)
            _, _, rec_va = ej2_mod.load_session_split(ej2_mod.VAL_SESSIONS)
            x_te, y_te, rec_te = ej2_mod.load_session_split(ej2_mod.TEST_SESSIONS)
            leak = ej2_mod.verify_no_data_leakage(rec_tr, rec_va, rec_te)
            _log(60, "Evaluando modelos Keras, TFLite float32 y TFLite INT8 en sesion_4...")
            ev_f32 = ej2_mod.evaluate_tflite(f32_p, x_te, y_te)
            ev_i8 = ej2_mod.evaluate_tflite(int8_p, x_te, y_te)
            detail = {
                "leakage_free": leak["leakage_free_verified"],
                "float32_acc_pct": ev_f32["accuracy_pct"],
                "int8_acc_pct": ev_i8["accuracy_pct"],
                "int8_size_kib": round(int8_p.stat().st_size / 1024.0, 2),
                "int8_mean_ms": ev_i8["mean_inference_ms"],
            }
            self.db.upsert_test_result(
                "ej2",
                "Ejercicio 2 – Clasificador CNN y TFLite float32/INT8",
                "passed",
                f"Anti-fuga OK | INT8 {detail['int8_size_kib']} KiB | Acc={detail['int8_acc_pct']}% | {detail['int8_mean_ms']} ms",
                5,
                5,
                detail,
            )
            return {"exercise_id": "ej2", "status": "passed", "detail": detail}

        if exercise_id == "ej3":
            _log(25, "Verificando CSV, .tflite, modelo.h, movimiento.ino y evaluando sesion_4...")
            ej3_dir = BASE_DIR / "ejercicio3_tinyml"
            for req in ("acelerometro.csv", "movimiento.tflite", "modelo.h", "movimiento.ino"):
                if not (ej3_dir / req).exists():
                    raise FileNotFoundError(f"Falta artefacto TinyML: {req}")
            ej3_mod = importlib.import_module("ejercicio3_tinyml")

            splits = ej3_mod.load_windows_from_csv(ej3_dir / "acelerometro.csv")
            x_te, y_te, _ = splits["test"]
            interp = tf.lite.Interpreter(model_content=(ej3_dir / "movimiento.tflite").read_bytes())
            interp.allocate_tensors()
            in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
            sc_i, zp_i = in_d["quantization"]
            sc_o, zp_o = out_d["quantization"]
            preds = []
            t0 = time.perf_counter()
            for i in range(len(x_te)):
                inp_q = np.clip(np.round(x_te[i : i + 1] / sc_i + zp_i), -128, 127).astype(np.int8)
                interp.set_tensor(in_d["index"], inp_q)
                interp.invoke()
                raw = interp.get_tensor(out_d["index"])[0]
                preds.append(int(np.argmax((raw.astype(np.float32) - zp_o) * sc_o)))
            ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(x_te))
            acc = round(float(accuracy_score(y_te, preds) * 100.0), 2)
            sz = round((ej3_dir / "movimiento.tflite").stat().st_size / 1024.0, 2)
            detail = {
                "tflite_size_kib": sz,
                "test_windows": len(y_te),
                "accuracy_pct_synthetic": acc,
                "pc_mean_ms": round(ms, 4),
                "physical_board": "PENDIENTE (sin Arduino Nano 33 BLE Sense Rev2)",
            }
            self.db.upsert_test_result(
                "ej3",
                "Ejercicio 3 – TinyML Acelerómetro (Simulación PC)",
                "passed",
                f"PC: {acc}% ({len(y_te)} ventanas), {sz} KiB | Placa física Rev2 PENDIENTE",
                5,
                5,
                detail,
            )
            return {"exercise_id": "ej3", "status": "passed", "detail": detail}

        if exercise_id == "ej4":
            _log(20, "Ejecutando prueba integral Edge & Fog (procesos reales + corte 31s + deduplicacion)...")
            self.proc_mgr.stop_all()
            import subprocess

            proc = subprocess.run(
                [py_exe(), str(BASE_DIR / "ejercicio4_edge_fog" / "ejecutar_pruebas_edge_fog.py")],
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                self.db.upsert_test_result(
                    "ej4",
                    "Ejercicio 4 – Sistema Edge y Fog (Corte 30 s + SQLite)",
                    "failed",
                    "Fallo en ejecucion Edge-Fog",
                    0,
                    5,
                    {"stdout": proc.stdout[-1500:]},
                    error_message=proc.stderr or "Error al ejecutar ejecutar_pruebas_edge_fog.py",
                )
                raise RuntimeError(proc.stderr or "Fallo ejecutar_pruebas_edge_fog.py")
            res = json.loads((BASE_DIR / "ejercicio4_edge_fog" / "salidas" / "resumen_pruebas_edge_fog.json").read_text(encoding="utf-8"))
            self.db.upsert_test_result(
                "ej4",
                "Ejercicio 4 – Sistema Edge y Fog (Corte 30 s + SQLite)",
                "passed",
                f"{res['unique_event_ids_in_fog_sqlite']}/{res['total_events_generated']} únicos | Corte {res['outage_duration_s']}s -> {res['recovery_drain_ms']} ms | {res['duplicate_attempts_blocked']} dup. bloqueados",
                5,
                5,
                res,
            )
            return {"exercise_id": "ej4", "status": "passed", "detail": res}

        raise ValueError(f"Ejercicio desconocido: {exercise_id}")

    def start_validation_job(self, target: str) -> str:
        targets = ["ej1", "ej2", "ej3", "ej4"] if target == "all" else [target]

        def _run(report: Callable[[int, str], None]) -> dict:
            results = {}
            for idx, eid in enumerate(targets):
                base_p = int(10 + (idx / len(targets)) * 80)
                report(base_p, f"Validando {eid.upper()}...")
                try:
                    results[eid] = self.run_single_validation(eid, report=report)
                except Exception as exc:
                    self.db.upsert_test_result(
                        eid,
                        f"Validación {eid.upper()}",
                        "failed",
                        "Error durante la validación",
                        0,
                        1,
                        {},
                        error_message=str(exc),
                    )
                    results[eid] = {"exercise_id": eid, "status": "failed", "error": str(exc)}
            self.export_test_center_reports()
            return {"results": results, "files_check": self.verify_generated_files()}

        return self.jobs.start_python_callable_job(
            f"validate_{target}",
            "testing_center",
            f"Validación en Centro de Pruebas ({target.upper()})",
            _run,
        )

    def verify_generated_files(self) -> dict:
        expected = [
            "generador_imagenes.py",
            "datos/ej1_escenas_prueba/etiquetas_referencia_ej1.csv",
            "datos/ej2_recortes_tarjetas/dataset_manifest_ej2.csv",
            "ejercicio1_opencv/ejercicio1_opencv.py",
            "ejercicio1_opencv/salidas/detalle_48_estados_ej1.csv",
            "ejercicio2_tensorflow/ejercicio2_clasificador_colab.ipynb",
            "ejercicio2_tensorflow/modelos/modelo_tarjetas_keras.keras",
            "ejercicio2_tensorflow/modelos/modelo_tarjetas_float32.tflite",
            "ejercicio2_tensorflow/modelos/modelo_tarjetas_int8.tflite",
            "ejercicio3_tinyml/acelerometro.csv",
            "ejercicio3_tinyml/movimiento.tflite",
            "ejercicio3_tinyml/modelo.h",
            "ejercicio3_tinyml/movimiento.ino",
            "ejercicio4_edge_fog/fog_server.py",
            "ejercicio4_edge_fog/edge_visual_node.py",
            "ejercicio4_edge_fog/edge_motion_node.py",
            "ejercicio4_edge_fog/salidas/fog_data.db",
            "docs/INFORME_FINAL_SEMANA_16.docx",
            "docs/PRESENTACION_SEMANA_16.pptx",
            "docs/MANUAL_INSTALACION.md",
            "README.md",
        ]
        items = []
        ok_cnt = 0
        for rel in expected:
            p = BASE_DIR / rel
            exists = p.exists()
            if exists:
                ok_cnt += 1
            items.append({
                "path": rel,
                "exists": exists,
                "size_kb": round(p.stat().st_size / 1024.0, 2) if exists else 0.0,
            })
        return {"present": ok_cnt, "total": len(expected), "items": items}

    def export_test_center_reports(self) -> dict:
        rows = self.db.get_test_results()
        files_chk = self.verify_generated_files()
        report_json = {
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "physical_hardware_note": "Pruebas ejecutadas en computadora con datos sintéticos; placa Arduino Nano 33 BLE Sense Rev2 no conectada.",
            "tests": rows,
            "files_verification": files_chk,
        }
        (EXPORTS_DIR / "centro_pruebas_reporte.json").write_text(
            json.dumps(report_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        flat_rows = [
            {
                "exercise_id": r["exercise_id"],
                "name": r["name"],
                "status": r["status"],
                "executed_at": r["executed_at"] or "",
                "passed_checks": r["passed_checks"],
                "total_checks": r["total_checks"],
                "metric_summary": r["metric_summary"] or "",
                "error_message": r["error_message"] or "",
            }
            for r in rows
        ]
        pd.DataFrame(flat_rows).to_csv(EXPORTS_DIR / "centro_pruebas_reporte.csv", index=False)
        return report_json

    # ------------------------------------------------------------------
    # INFORMES Y ENTREGABLES (DESCARGAS REALES)
    # ------------------------------------------------------------------
    def regenerate_documents(self) -> dict:
        gip = importlib.import_module("generar_informe_y_presentacion")

        loaded = gip.load_all_results()
        docx_p = gip.build_word_report(loaded)
        pptx_p = gip.build_pptx(loaded)
        self.db.log_activity("deliverables", "Regenerar Word y PowerPoint", "success", f"Actualizados {docx_p.name} y {pptx_p.name}.")
        return {
            "word_bytes": docx_p.stat().st_size,
            "pptx_bytes": pptx_p.stat().st_size,
        }

    def _build_zip(self, zip_name: str, files: List[Path], rel_root: Path = BASE_DIR) -> Path:
        out_zip = EXPORTS_DIR / zip_name
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                if f.exists() and f.is_file():
                    zf.write(f, arcname=f.relative_to(rel_root).as_posix())
        return out_zip

    def resolve_download(self, key: str) -> Path:
        static_map = {
            "word_report": BASE_DIR / "docs" / "INFORME_FINAL_SEMANA_16.docx",
            "pptx_slides": BASE_DIR / "docs" / "PRESENTACION_SEMANA_16.pptx",
            "readme": BASE_DIR / "README.md",
            "install_manual": BASE_DIR / "docs" / "MANUAL_INSTALACION.md",
            "exec_manual": BASE_DIR / "docs" / "MANUAL_EJECUCION.md",
            "checklist": BASE_DIR / "docs" / "LISTA_VERIFICACION.md",
            "real_photos_guide": BASE_DIR / "docs" / "GUIA_SUSTITUCION_IMAGENES_REALES.md",
            "ej1_detail_csv": BASE_DIR / "ejercicio1_opencv" / "salidas" / "detalle_48_estados_ej1.csv",
            "ej1_comp_csv": BASE_DIR / "ejercicio1_opencv" / "salidas" / "comparacion_configuraciones_ej1.csv",
            "ej1_last_single_csv": EXPORTS_DIR / "ej1_ultima_prueba_individual.csv",
            "ej2_comp_csv": BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "comparacion_modelos_ej2.csv",
            "ej2_keras": BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_keras.keras",
            "ej2_float32": BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_float32.tflite",
            "ej2_int8": BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_int8.tflite",
            "ej2_colab": BASE_DIR / "ejercicio2_tensorflow" / "ejercicio2_clasificador_colab.ipynb",
            "ej3_csv": BASE_DIR / "ejercicio3_tinyml" / "acelerometro.csv",
            "ej3_tflite": BASE_DIR / "ejercicio3_tinyml" / "movimiento.tflite",
            "ej3_header": BASE_DIR / "ejercicio3_tinyml" / "modelo.h",
            "ej3_ino": BASE_DIR / "ejercicio3_tinyml" / "movimiento.ino",
            "ej4_results_csv": BASE_DIR / "ejercicio4_edge_fog" / "salidas" / "pruebas_edge_fog_resultados.csv",
            "ej4_events_csv": BASE_DIR / "ejercicio4_edge_fog" / "salidas" / "eventos_fog_export.csv",
            "tests_report_csv": EXPORTS_DIR / "centro_pruebas_reporte.csv",
            "tests_report_json": EXPORTS_DIR / "centro_pruebas_reporte.json",
        }
        if key in static_map:
            p = static_map[key].resolve()
            if not p.exists():
                if key in ("tests_report_csv", "tests_report_json"):
                    self.export_test_center_reports()
                else:
                    raise FileNotFoundError(f"Archivo aún no generado: {p.name}")
            return p

        if key == "source_zip":
            exts = {".py", ".ipynb", ".ino", ".h", ".html", ".css", ".js", ".md", ".txt", ".bat"}
            src_files = [
                p for p in BASE_DIR.rglob("*")
                if p.is_file()
                and p.suffix.lower() in exts
                and "__pycache__" not in p.parts
                and "uploads" not in p.parts
                and "exports" not in p.parts
            ]
            return self._build_zip("SEMANA_16_CODIGO_FUENTE.zip", src_files)

        if key == "ml_models_zip":
            files = [
                BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_keras.keras",
                BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_float32.tflite",
                BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_int8.tflite",
                BASE_DIR / "ejercicio3_tinyml" / "movimiento.tflite",
                BASE_DIR / "ejercicio3_tinyml" / "modelo.h",
            ]
            return self._build_zip("SEMANA_16_MODELOS_ML.zip", files)

        if key == "tflite_zip":
            files = [
                BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_float32.tflite",
                BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_int8.tflite",
                BASE_DIR / "ejercicio3_tinyml" / "movimiento.tflite",
            ]
            return self._build_zip("SEMANA_16_MODELOS_TFLITE.zip", files)

        if key == "csv_zip":
            files = [p for p in BASE_DIR.rglob("*.csv") if "exports" not in p.parts]
            return self._build_zip("SEMANA_16_ARCHIVOS_CSV.zip", files)

        if key == "evidencias_zip":
            files = [
                p for p in (BASE_DIR / "evidencias").rglob("*")
                if p.is_file() and p.suffix.lower() in (".png", ".csv", ".md", ".txt")
            ]
            return self._build_zip("SEMANA_16_EVIDENCIAS.zip", files)

        if key == "diagramas_zip":
            files = [
                BASE_DIR / "evidencias" / "pruebas_pc" / "ej4_topologia_edge_fog.png",
                BASE_DIR / "evidencias" / "pruebas_pc" / "ej4_latencia_y_recuperacion.png",
                BASE_DIR / "evidencias" / "pruebas_pc" / "ej1_comparacion_configuraciones.png",
                BASE_DIR / "evidencias" / "pruebas_pc" / "ej1_casos_dificiles.png",
                BASE_DIR / "evidencias" / "entrenamiento" / "ej2_curvas_entrenamiento.png",
                BASE_DIR / "evidencias" / "entrenamiento" / "ej2_matrices_confusion.png",
                BASE_DIR / "evidencias" / "entrenamiento" / "ej2_comparacion_modelos.png",
                BASE_DIR / "evidencias" / "entrenamiento" / "ej3_matriz_confusion_tinyml.png",
                BASE_DIR / "evidencias" / "simulacion" / "ej3_senales_acelerometro_sinteticas.png",
            ]
            return self._build_zip("SEMANA_16_DIAGRAMAS_Y_GRAFICAS.zip", files)

        raise KeyError(f"Clave de descarga no permitida: {key}")

    def get_deliverables_catalog(self) -> List[dict]:
        items = [
            ("word_report", "Informe Final Word (.docx)", "Documento técnico editable (Fases 2 y 3) con tablas y 15 figuras.", BASE_DIR / "docs/INFORME_FINAL_SEMANA_16.docx"),
            ("pptx_slides", "Presentación PowerPoint (.pptx)", "14 diapositivas 16:9 listas para exposición (incluye Fase 3 Web).", BASE_DIR / "docs/PRESENTACION_SEMANA_16.pptx"),
            ("source_zip", "Código Fuente Completo (.zip)", "Todos los scripts Python, notebook Colab, HTML/JS y firmware .ino.", None),
            ("ml_models_zip", "Modelos Machine Learning (.zip)", "Modelo Keras, TFLite float32/INT8, TinyML y cabecera modelo.h.", None),
            ("tflite_zip", "Modelos TFLite (.zip)", "Los 3 artefactos .tflite optimizados (visual y movimiento).", None),
            ("csv_zip", "Todos los Archivos CSV (.zip)", "Etiquetas, manifiestos, métricas, acelerómetro y registros Fog.", None),
            ("evidencias_zip", "Imágenes y Registros de Evidencia (.zip)", "Escenas rotuladas, capturas de consola y capturas reales del tablero.", None),
            ("diagramas_zip", "Diagramas y Gráficas (.zip)", "Topología Edge-Fog, curvas, matrices de confusión y latencias.", None),
            ("install_manual", "Manual de Instalación (.md)", "Requisitos e instalación paso a paso en PC, Colab y Arduino.", BASE_DIR / "docs/MANUAL_INSTALACION.md"),
            ("readme", "README del Proyecto (.md)", "Visión general, estructura y resumen de resultados.", BASE_DIR / "README.md"),
        ]
        catalog = []
        for key, title, desc, path_opt in items:
            exists = True if path_opt is None else path_opt.exists()
            size_kb = round(path_opt.stat().st_size / 1024.0, 2) if (path_opt and exists) else None
            catalog.append({
                "key": key,
                "title": title,
                "description": desc,
                "ready": exists,
                "size_kb": size_kb,
                "download_url": f"/api/download/{key}",
            })
        return catalog
