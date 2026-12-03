"""
Script de verificacion integral de todos los entregables, datos, modelos,
bases de datos y documentos del proyecto SEMANA_16_VISION_COMPUTADORA_TINYML.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import docx
import nbformat
import pandas as pd
import pptx


ROOT = Path(__file__).resolve().parent


def verify_all() -> None:
    required_files = [
        "README.md",
        "requirements.txt",
        "generador_imagenes.py",
        "datos/README_DATOS_SINTETICOS.md",
        "datos/ej1_escenas_prueba/etiquetas_referencia_ej1.csv",
        "datos/ej1_escenas_prueba/metadatos_escenas_ej1.csv",
        "datos/ej2_recortes_tarjetas/dataset_manifest_ej2.csv",
        "datos/ej3_acelerometro/acelerometro.csv",
        "ejercicio1_opencv/ejercicio1_opencv.py",
        "ejercicio1_opencv/salidas/detalle_48_estados_ej1.csv",
        "ejercicio1_opencv/salidas/comparacion_configuraciones_ej1.csv",
        "ejercicio2_tensorflow/ejercicio2_clasificador_colab.ipynb",
        "ejercicio2_tensorflow/ejercicio2_entrenamiento.py",
        "ejercicio2_tensorflow/modelos/modelo_tarjetas_keras.keras",
        "ejercicio2_tensorflow/modelos/modelo_tarjetas_float32.tflite",
        "ejercicio2_tensorflow/modelos/modelo_tarjetas_int8.tflite",
        "ejercicio2_tensorflow/salidas/comparacion_modelos_ej2.csv",
        "ejercicio2_tensorflow/salidas/verificacion_fugas_datos.json",
        "ejercicio3_tinyml/generador_acelerometro.py",
        "ejercicio3_tinyml/ejercicio3_tinyml.py",
        "ejercicio3_tinyml/movimiento.tflite",
        "ejercicio3_tinyml/modelo.h",
        "ejercicio3_tinyml/movimiento.ino",
        "ejercicio3_tinyml/acelerometro.csv",
        "ejercicio3_tinyml/arduino_sketch/movimiento/movimiento.ino",
        "ejercicio3_tinyml/arduino_sketch/movimiento/modelo.h",
        "ejercicio3_tinyml/salidas/requisitos_compilacion_arduino.md",
        "ejercicio4_edge_fog/common_schema.py",
        "ejercicio4_edge_fog/fog_server.py",
        "ejercicio4_edge_fog/edge_visual_node.py",
        "ejercicio4_edge_fog/edge_motion_node.py",
        "ejercicio4_edge_fog/ejecutar_pruebas_edge_fog.py",
        "ejercicio4_edge_fog/templates/dashboard.html",
        "ejercicio4_edge_fog/salidas/fog_data.db",
        "ejercicio4_edge_fog/salidas/pruebas_edge_fog_resultados.csv",
        "ejercicio4_edge_fog/salidas/eventos_fog_export.csv",
        "evidencias/registro_evidencias.csv",
        "evidencias/registro_evidencias.md",
        "evidencias/simulacion/muestra_datos_sinteticos_ej1_ej2.png",
        "evidencias/simulacion/ej3_senales_acelerometro_sinteticas.png",
        "evidencias/entrenamiento/ej2_curvas_entrenamiento.png",
        "evidencias/entrenamiento/ej2_matrices_confusion.png",
        "evidencias/entrenamiento/ej2_comparacion_modelos.png",
        "evidencias/entrenamiento/ej3_matriz_confusion_tinyml.png",
        "evidencias/pruebas_pc/ej1_comparacion_configuraciones.png",
        "evidencias/pruebas_pc/ej1_casos_dificiles.png",
        "evidencias/pruebas_pc/ej4_topologia_edge_fog.png",
        "evidencias/pruebas_pc/ej4_latencia_y_recuperacion.png",
        "evidencias/pruebas_pc/ej4_tablero_conexion_estable.png",
        "evidencias/pruebas_pc/ej4_tablero_recuperado.png",
        "evidencias/capturas_consola/captura_ejecucion_ej1.png",
        "evidencias/capturas_consola/captura_ejecucion_ej2_ej3_ej4.png",
        "docs/MANUAL_INSTALACION.md",
        "docs/MANUAL_EJECUCION.md",
        "docs/GUIA_SUSTITUCION_IMAGENES_REALES.md",
        "docs/LISTA_VERIFICACION.md",
        "docs/INFORME_FINAL_SEMANA_16.docx",
        "docs/PRESENTACION_SEMANA_16.pptx",
        "plataforma_web/app.py",
        "plataforma_web/services.py",
        "plataforma_web/process_manager.py",
        "plataforma_web/job_runner.py",
        "plataforma_web/platform_db.py",
        "plataforma_web/templates/index.html",
        "plataforma_web/static/css/app.css",
        "plataforma_web/static/js/app.js",
        "iniciar_plataforma.bat",
        "evidencias/pruebas_pc/fase3_panel_principal.png",
        "evidencias/pruebas_pc/fase3_ej3_tinyml.png",
        "evidencias/pruebas_pc/fase3_ej4_edge_fog.png",
        "evidencias/pruebas_pc/fase3_centro_pruebas.png",
    ]
    missing = [f for f in required_files if not (ROOT / f).exists()]
    assert not missing, f"Archivos faltantes: {missing}"
    print(f"[OK] {len(required_files)}/{len(required_files)} archivos obligatorios presentes.")

    ej1_imgs = list((ROOT / "datos/ej1_escenas_prueba").glob("*.png"))
    ej1_ann = list((ROOT / "ejercicio1_opencv/salidas/escenas_rotuladas").glob("*.png"))
    ej2_imgs = list((ROOT / "datos/ej2_recortes_tarjetas").rglob("*.png"))
    assert len(ej1_imgs) == 12 and len(ej1_ann) == 12 and len(ej2_imgs) == 480
    print(f"[OK] Imagenes sinteticas: Ej1={len(ej1_imgs)}, rotuladas={len(ej1_ann)}, Ej2={len(ej2_imgs)}")

    df48 = pd.read_csv(ROOT / "ejercicio1_opencv/salidas/detalle_48_estados_ej1.csv")
    sin_cnt = int((df48["estado_esperado"] == "SIN_SENAL").sum())
    assert len(df48) == 48 and sin_cnt >= 2
    print(f"[OK] Ej1 estados evaluados={len(df48)}, SIN_SENAL={sin_cnt}")

    nb = nbformat.read(ROOT / "ejercicio2_tensorflow/ejercicio2_clasificador_colab.ipynb", as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    exec_cells = [c for c in code_cells if c.get("execution_count") is not None]
    assert len(code_cells) == len(exec_cells)
    leak = json.loads((ROOT / "ejercicio2_tensorflow/salidas/verificacion_fugas_datos.json").read_text(encoding="utf-8"))
    assert leak["leakage_free_verified"] is True
    print(f"[OK] Colab notebook ejecutado ({len(exec_cells)}/{len(code_cells)} celdas) y control anti-fuga verificado.")

    df_acc = pd.read_csv(ROOT / "ejercicio3_tinyml/acelerometro.csv")
    assert df_acc["window_id"].nunique() == 360 and df_acc["session"].nunique() == 4
    print(f"[OK] Ej3 acelerometro: {len(df_acc)} muestras, {df_acc['window_id'].nunique()} ventanas en {df_acc['session'].nunique()} sesiones.")

    with sqlite3.connect(ROOT / "ejercicio4_edge_fog/salidas/fog_data.db") as conn:
        u_cnt = conn.execute("SELECT COUNT(DISTINCT event_id) FROM events").fetchone()[0]
        t_cnt = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        d_cnt = conn.execute("SELECT COUNT(*) FROM dedup_audit").fetchone()[0]
    assert u_cnt == t_cnt and u_cnt >= 20 and d_cnt >= 1
    print(f"[OK] Fog SQLite: {t_cnt} filas, {u_cnt} event_id unicos, {d_cnt} duplicados bloqueados.")

    d = docx.Document(ROOT / "docs/INFORME_FINAL_SEMANA_16.docx")
    p = pptx.Presentation(ROOT / "docs/PRESENTACION_SEMANA_16.pptx")
    assert len(d.inline_shapes) == 15 and len(p.slides) == 14
    for idx, slide in enumerate(p.slides, 1):
        for sh in slide.shapes:
            right = (sh.left + sh.width) / 914400.0
            bottom = (sh.top + sh.height) / 914400.0
            assert right <= 13.45 and bottom <= 7.6, f"Desborde slide {idx}: right={right:.2f}, bottom={bottom:.2f}"
    print(f"[OK] Word ({len(d.tables)} tablas, {len(d.inline_shapes)} figuras) y PPTX ({len(p.slides)} diapositivas sin desbordes) validados.")
    print("=== VERIFICACION INTEGRAL COMPLETADA SIN ERRORES ===")


if __name__ == "__main__":
    verify_all()
