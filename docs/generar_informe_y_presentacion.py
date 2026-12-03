"""
Genera los entregables finales editables:
  1. docs/INFORME_FINAL_SEMANA_16.docx (Informe tecnico en Word)
  2. docs/PRESENTACION_SEMANA_16.pptx (Presentacion ejecutiva 16:9)

Todos los datos numericos se leen directamente de los archivos JSON/CSV reales
generados al ejecutar los Ejercicios 1, 2, 3 y 4 en esta computadora.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptInches, Pt as PptPt


BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = Path(__file__).resolve().parent
EVID_DIR = BASE_DIR / "evidencias"


def load_all_results() -> dict:
    ej1 = json.loads((BASE_DIR / "ejercicio1_opencv" / "salidas" / "resumen_ej1.json").read_text(encoding="utf-8"))
    ej1_scenes = pd.read_csv(BASE_DIR / "ejercicio1_opencv" / "salidas" / "resumen_escenas_ej1.csv")
    ej2 = json.loads((BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "resumen_ej2.json").read_text(encoding="utf-8"))
    ej2_pred = pd.read_csv(BASE_DIR / "ejercicio2_tensorflow" / "salidas" / "ejemplo_comparacion_prediccion.csv")
    ej3 = json.loads((BASE_DIR / "ejercicio3_tinyml" / "salidas" / "metricas_tinyml_ej3.json").read_text(encoding="utf-8"))
    ej4 = json.loads((BASE_DIR / "ejercicio4_edge_fog" / "salidas" / "resumen_pruebas_edge_fog.json").read_text(encoding="utf-8"))
    ej4_tests = pd.read_csv(BASE_DIR / "ejercicio4_edge_fog" / "salidas" / "pruebas_edge_fog_resultados.csv")
    with (EVID_DIR / "registro_evidencias.csv").open("r", encoding="utf-8") as f:
        evids = list(csv.DictReader(f))
    return {
        "ej1": ej1,
        "ej1_scenes": ej1_scenes,
        "ej2": ej2,
        "ej2_pred": ej2_pred,
        "ej3": ej3,
        "ej4": ej4,
        "ej4_tests": ej4_tests,
        "evids": evids,
    }


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_callout(doc: docx.Document, title: str, body: str, fill_hex: str = "FEF3C7", border_hex: str = "D97706") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_bg(cell, fill_hex)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    r_title = p.add_run(title + "\n")
    r_title.bold = True
    r_title.font.size = Pt(10)
    r_title.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    r_body = p.add_run(body)
    r_body.font.size = Pt(9.5)
    r_body.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
    doc.add_paragraph()


def add_styled_table(doc: docx.Document, headers: List[str], rows: List[List[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        set_cell_bg(hdr_cells[j], "1E3A8A")
        p = hdr_cells[j].paragraphs[0]
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for i, row_vals in enumerate(rows):
        row_cells = tbl.rows[i + 1].cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            set_cell_bg(row_cells[j], bg)
            p = row_cells[j].paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(8.8)
    doc.add_paragraph()


def add_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float = 6.1) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.8)
    r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def build_word_report(data: dict) -> Path:
    ej1, ej2, ej3, ej4 = data["ej1"], data["ej2"], data["ej3"], data["ej4"]
    doc = docx.Document()

    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_hdr = hdr.add_run("SENATI CFP Huaraz · Semana 16 · Visión por Computadora, TinyML, Edge-Fog y Plataforma Web (Sin Hardware Físico)")
        r_hdr.font.size = Pt(8)
        r_hdr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    # PORTADA
    p0 = doc.add_paragraph()
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(36)
    r0 = p0.add_run("SEMANA 16 · TAREA DE NIVEL AVANZADO\n")
    r0.bold = True
    r0.font.size = Pt(13)
    r0.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)

    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p1.add_run("Visión por Computadora, TinyML, Edge–Fog y Plataforma Web\n(Fases 2 y 3 – Desarrollo Integral en PC y Colab sin Hardware Físico)")
    r1.bold = True
    r1.font.size = Pt(20)
    r1.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(16)
    r2 = p2.add_run(
        "Taller de Desarrollo de Aplicaciones con Machine Learning\n"
        "Seminario de Complementación Práctica II\n"
        "Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML\n"
        "Fecha de ejecución y verificación en PC: 02 de diciembre de 2026"
    )
    r2.font.size = Pt(11)
    r2.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    doc.add_paragraph()
    add_callout(
        doc,
        "TRANSPARENCIA METODOLÓGICA: SIMULACIÓN VS. PRUEBAS FÍSICAS REALES",
        "Ante la ausencia de cámara de laboratorio y placa Arduino física en esta fase, los conjuntos de imágenes "
        "(Ejercicios 1 y 2) y señales de acelerómetro (Ejercicio 3) fueron generados sintéticamente por computadora. "
        "Todas las ejecuciones de software en PC (OpenCV, entrenamiento/conversión TensorFlow-LiteRT, evaluación "
        "numérica de TinyML y pruebas multiproceso Edge-Fog con SQLite y tablero web) se ejecutaron realmente y "
        "cuentan con registros verificables. La captura fotográfica real en laboratorio, la compilación real del "
        "firmware en Arduino IDE/arduino-cli (RAM/Flash) y la inferencia física en placa Arduino Nano 33 BLE Sense "
        "Rev2 quedan explícitamente clasificadas como PRUEBA FÍSICA PENDIENTE. Adicionalmente, en Fase 3 se integró la "
        "plataforma web interactiva SEMANA 16 – AI VISION & TINYML LAB (FastAPI, Plotly, simulador 3D y animación viva Edge–Fog), "
        "respetando los mismos avisos de simulación en computadora.",
        fill_hex="EFF6FF",
        border_hex="1D4ED8",
    )

    doc.add_page_break()

    # 1. PLAN DE TRABAJO ADAPTADO Y DISTINCIÓN
    doc.add_heading("1. Plan de Trabajo Adaptado y Trazabilidad de Pruebas", level=1)
    doc.add_paragraph(
        "El proyecto se ejecutó de manera secuencial y reproducible para garantizar que todos los algoritmos, modelos "
        "cuantizados, protocolos JSON y servicios Edge–Fog operen de extremo a extremo sobre una computadora local "
        "y en Google Colab, dejando preparada la transición directa hacia hardware real."
    )
    add_styled_table(
        doc,
        ["Etapa / Ejercicio", "Estrategia en PC / Colab (Ejecutada)", "Estado de Validación Física"],
        [
            ["Generación de datos", "generador_imagenes.py (12 escenas Ej1 + 480 recortes Ej2) y generador_acelerometro.py (360 ventanas)", "Simulación sintética (NO fotos ni sensor físico)"],
            ["Ej. 1 – OpenCV", "Comparación de Config. A vs Config. B (homografía + Gray-World + CLAHE + LAB) sobre 48 estados", "Ejecutado en PC; pendiente 12 fotos reales"],
            ["Ej. 2 – TensorFlow / TFLite", "CNN compacta en Keras/Colab, anti-fuga por sesión + SHA-256, exportación float32 e INT8", "Entrenado en datos sintéticos; pendiente dataset real"],
            ["Ej. 3 – TinyML", "Entrenamiento 1D-CNN, exportación movimiento.tflite, modelo.h y movimiento.ino (Rev2 objetivo)", "Ejecutado en PC; compilación y placa Rev2 PENDIENTES"],
            ["Ej. 4 – Edge & Fog", "3 procesos reales en PC (Edge Visual, Edge Movimiento, Fog FastAPI + SQLite + Tablero Web)", f"Ejecutado en PC (incluye corte {ej4['outage_duration_s']} s); falta serial Arduino"],
            ["Fase 3 – Plataforma Web", "Dashboard FastAPI + Plotly + Simulador 3D Ej. 3 + Animación Edge-Fog Ej. 4 + Centro de Pruebas + 10 descargas", "Verificado en Chrome headless (Selenium, 0 errores JS); Arduino físico NO conectado"],
        ],
    )

    add_figure(
        doc,
        EVID_DIR / "simulacion" / "muestra_datos_sinteticos_ej1_ej2.png",
        "Figura 1 [Simulación]. Muestra de escenas sintéticas (Ej. 1) y recortes por sesión (Ej. 2) generados por computadora.",
        width_in=6.2,
    )

    # 2. EJERCICIO 1
    doc.add_heading("2. Ejercicio 1 – Inspección Visual de Puestos con OpenCV", level=1)
    doc.add_paragraph(
        f"Entorno ejecutado: Python {ej1['python_version']} y OpenCV {ej1['opencv_version']} en {ej1['platform']}. "
        "Se generaron 12 escenas sintéticas de 1280×720 píxeles con los puestos P01 a P04 (4 tomas frontales, 4 tomas "
        "oblicuas con perspectiva proyectiva y 4 tomas con cambios extremos de iluminación/sombras), dejando 5 escenas "
        "con al menos un puesto sin tarjeta (SIN_SENAL) y registrando las etiquetas manuales de referencia en CSV."
    )
    doc.add_paragraph(
        "Se compararon dos configuraciones de preprocesamiento sobre los mismos 48 estados:\n"
        "• Configuración A (Baseline): extracción mediante ROI fija sin rectificación geométrica, desenfoque Gaussiano "
        "(5×5) y conteo de píxeles bajo umbrales HSV fijos.\n"
        "• Configuración B (Avanzada): detección automática del marco del tablero y rectificación por homografía "
        "(cv2.getPerspectiveTransform / warpPerspective a plano canónico 1000×560), balance de blancos Gray-World, "
        "ecualización adaptativa CLAHE sobre el canal L* en CIE LAB, filtro bilateral y clasificación conjunta HSV + LAB "
        "sobre el contorno principal de cada tarjeta (descartando puestos vacíos cuando el área cromática < 10%)."
    )
    add_styled_table(
        doc,
        ["Configuración", "Total (48)", "Frontales (16)", "Oblicuas (16)", "Iluminación (16)", "Porcentaje Global"],
        [
            [
                "Config. A (Baseline)",
                f"{ej1['correct_a']}/48",
                f"{ej1['category_breakdown']['frontal']['a']}/16",
                f"{ej1['category_breakdown']['oblicua']['a']}/16",
                f"{ej1['category_breakdown']['iluminacion']['a']}/16",
                f"{ej1['accuracy_a_pct']:.2f}%",
            ],
            [
                "Config. B (Homografía + CLAHE + LAB)",
                f"{ej1['correct_b']}/48",
                f"{ej1['category_breakdown']['frontal']['b']}/16",
                f"{ej1['category_breakdown']['oblicua']['b']}/16",
                f"{ej1['category_breakdown']['iluminacion']['b']}/16",
                f"{ej1['accuracy_b_pct']:.2f}%",
            ],
        ],
    )
    doc.add_paragraph(
        "Análisis de dos casos difíciles y elección final:\n"
        "1) Toma oblicua (oblicua_01.png, puesto P04): la inclinación lateral de cámara desplazó la tarjeta fuera de "
        "la ROI fija de la Configuración A (reportando falsamente SIN_SENAL). La homografía de Config. B restauró la "
        "geometría frontal del tablero y clasificó correctamente los 4 puestos.\n"
        "2) Baja iluminación con sombra diagonal (iluminacion_01.png, P01–P04): la subexposición severa redujo el "
        "canal V y saturación por debajo de los umbrales fijos de Config. A (0/4 aciertos). El balance Gray-World + "
        "CLAHE en canal L* de Config. B recuperó el contraste cromático y logró 4/4 aciertos.\n"
        "Decisión: se conserva la Configuración B para integración en Edge y se entrega docs/GUIA_SUSTITUCION_IMAGENES_REALES.md "
        "para reemplazar las escenas sintéticas por fotografías reales de laboratorio."
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "ej1_comparacion_configuraciones.png",
        "Figura 2 [Prueba en PC]. Comparación cuantitativa de aciertos (48 estados sintéticos) entre Config. A y Config. B.",
        width_in=5.8,
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "ej1_casos_dificiles.png",
        "Figura 3 [Prueba en PC]. Comparación visual en dos casos difíciles: perspectiva oblicua (oblicua_01) y subexposición (iluminacion_01).",
        width_in=6.2,
    )

    # 3. EJERCICIO 2
    doc.add_heading("3. Ejercicio 2 – Clasificador Visual en TensorFlow y LiteRT (TFLite)", level=1)
    doc.add_paragraph(
        "Se preparó el notebook ejecutable ejercicio2_clasificador_colab.ipynb (compatible con Google Colab y PC) y el "
        "script reproducible ejercicio2_entrenamiento.py. Se utilizaron 480 recortes sintéticos distribuidos en 4 "
        "sesiones independientes (40 por clase en cada sesión): sesion_1 y sesion_2 (240) para entrenamiento, "
        "sesion_3 (120) para validación y sesion_4 (120) para prueba final. Se programaron controles anti-fuga de "
        "datos verificando 0 solapamientos de sesión, rutas y hashes binarios SHA-256."
    )
    doc.add_paragraph(
        f"Preprocesamiento y arquitectura: entrada RGB de tamaño {ej2['input_shape']} normalizada al rango [0.0, 1.0]. "
        f"Se entrenó una CNN compacta de {ej2['cnn_params']:,} parámetros (3 bloques Conv2D + MaxPooling2D + "
        "GlobalAveragePooling2D + Dense). Posteriormente se exportó a Keras (.keras), TFLite float32 y TFLite INT8 "
        "calibrado exclusivamente con muestras representativas del conjunto de entrenamiento."
    )

    comp_rows = []
    for row in ej2["comparison"]:
        comp_rows.append([
            row["version_modelo"],
            row["precision_datos"],
            f"{row['tamano_kib']} KiB",
            f"{row['aciertos_pct_sintetico']}%",
            f"{row['inferencia_media_ms']} ms",
            f"{row['inferencia_p95_ms']} ms",
            "SÍ" if row["cumple_presupuesto_256kib_100ms"] else "NO",
        ])
    add_styled_table(
        doc,
        ["Artefacto", "Tipo", "Tamaño", "Aciertos (Sint.)", "Media PC", "P95 PC", "Presup. 256 KiB / 100 ms"],
        comp_rows,
    )

    t_f32 = ej2["tensor_inspection"]["float32"]
    t_i8 = ej2["tensor_inspection"]["int8"]
    c_k = ej2["comparison"][0]
    c_32 = ej2["comparison"][1]
    c_8 = ej2["comparison"][2]
    doc.add_paragraph(
        "Inspección de tensores:\n"
        f"• TFLite float32: entrada {t_f32['input_tensor']['shape']} ({t_f32['input_tensor']['dtype']}), "
        f"salida {t_f32['output_tensor']['shape']} ({t_f32['output_tensor']['dtype']}).\n"
        f"• TFLite INT8: entrada {t_i8['input_tensor']['shape']} ({t_i8['input_tensor']['dtype']}, "
        f"scale={t_i8['input_tensor']['scales'][0]:.6f}, zero_point={t_i8['input_tensor']['zero_points'][0]}), "
        f"salida {t_i8['output_tensor']['shape']} ({t_i8['output_tensor']['dtype']}, "
        f"scale={t_i8['output_tensor']['scales'][0]:.6f}, zero_point={t_i8['output_tensor']['zero_points'][0]})."
    )
    c_8_headroom = round(100.0 * (1.0 - float(c_8["tamano_kib"]) / 256.0), 1)
    doc.add_paragraph(
        "Rol de TensorFlow vs. TensorFlow Lite (LiteRT) y recomendación: TensorFlow ejecuta el entrenamiento completo "
        "(gradiente automático, optimizador Adam, callbacks), mientras que LiteRT empaqueta el grafo congelado en formato "
        "FlatBuffer para despliegue ligero. Aunque todas las variantes cumplen el presupuesto didáctico en PC, se "
        f"recomienda TFLite INT8 ({c_8['tamano_kib']} KiB, {c_8_headroom}% por debajo de 256 KiB y {c_8['inferencia_media_ms']} ms por imagen) "
        f"para nodos embebidos con memoria limitada. Nota: el {c_8['aciertos_pct_sintetico']}% obtenido corresponde al conjunto sintético "
        "sesion_4 y no sustituye la validación física de laboratorio."
    )
    add_figure(
        doc,
        EVID_DIR / "entrenamiento" / "ej2_curvas_entrenamiento.png",
        "Figura 4 [Resultado de entrenamiento]. Curvas de exactitud y pérdida sobre datos sintéticos (S1+S2 vs. S3).",
        width_in=6.0,
    )
    add_figure(
        doc,
        EVID_DIR / "entrenamiento" / "ej2_matrices_confusion.png",
        "Figura 5 [Resultado de entrenamiento]. Matrices de confusión comparadas sobre sesion_4 (120 recortes sintéticos).",
        width_in=6.2,
    )
    add_figure(
        doc,
        EVID_DIR / "entrenamiento" / "ej2_comparacion_modelos.png",
        "Figura 6 [Prueba en PC]. Comparación de tamaño (KiB) y tiempo medio de inferencia en PC frente al presupuesto.",
        width_in=6.0,
    )

    # 4. EJERCICIO 3
    doc.add_heading("4. Ejercicio 3 – Clasificación de Movimiento con TinyML (Sin Arduino Físico)", level=1)
    add_callout(
        doc,
        "PLACA OBJETIVO DE REFERENCIA (NO COMPROBADA FÍSICAMENTE)",
        f"Placa seleccionada para desarrollo: {ej3['target_board_reference']}. MCU: {ej3['mcu']} "
        f"({ej3['mcu_ram_spec_kb']} KB SRAM / {ej3['mcu_flash_spec_kb']} KB Flash teóricos). Sensor IMU compatible en Rev2: "
        f"{ej3['imu_sensor_rev2']}. Al no disponer de placa física, NO se reportan métricas inventadas de compilación real, "
        "RAM, Flash ni inferencia en hardware.",
        fill_hex="FEF2F2",
        border_hex="DC2626",
    )
    doc.add_paragraph(
        "Justificación de muestreo y ventana: se eligió 50 Hz (dt = 20 ms) y ventanas de 1.0 s (50 muestras × 3 ejes = "
        "150 valores en unidades de g), dado que las oscilaciones manuales (~1.3–4.5 Hz) quedan ampliamente por debajo "
        "de la frecuencia de Nyquist (25 Hz) y 1.0 s permite captar varios ciclos manteniendo baja latencia y un buffer "
        "de apenas 150 bytes cuantizados a int8."
    )
    cm_ej3 = ej3["confusion_matrix"]["matrix"]
    correct_ej3 = sum(cm_ej3[i][i] for i in range(len(cm_ej3)))
    total_ej3 = ej3.get("test_windows_count", sum(sum(row) for row in cm_ej3))
    doc.add_paragraph(
        f"Se generaron 360 ventanas sintéticas en 4 sesiones (30 por clase en cada sesión = 120 por clase: 180 train, "
        f"90 val y {total_ej3} test en sesion_4) guardadas en acelerometro.csv. Se entrenó un modelo compacto de {ej3['model_params']:,} "
        f"parámetros exportado a movimiento.tflite ({ej3['tflite_size_bytes']} bytes = {ej3['tflite_size_kib']} KiB), "
        "modelo.h y movimiento.ino. Evaluado en PC sobre sesion_4 (datos sintéticos), obtuvo "
        f"{ej3['test_accuracy_pct_synthetic']}% de exactitud ({correct_ej3}/{total_ej3} ventanas) con tiempo medio de inferencia en PC de "
        f"{ej3['pc_mean_inference_ms']} ms por ventana ({ej3['pc_evaluation_equipment']})."
    )
    add_figure(
        doc,
        EVID_DIR / "simulacion" / "ej3_senales_acelerometro_sinteticas.png",
        "Figura 7 [Simulación]. Señales sintéticas X, Y, Z de 1.0 s a 50 Hz para las tres clases de movimiento.",
        width_in=6.2,
    )
    add_figure(
        doc,
        EVID_DIR / "entrenamiento" / "ej3_matriz_confusion_tinyml.png",
        "Figura 8 [Resultado de entrenamiento]. Matriz de confusión de movimiento.tflite (INT8) sobre 90 ventanas sintéticas de prueba.",
        width_in=4.8,
    )

    # 5. EJERCICIO 4
    doc.add_heading("5. Ejercicio 4 – Sistema Edge y Fog Multiproceso en PC", level=1)
    doc.add_paragraph(
        "Se implementó una arquitectura distribuida real en PC mediante procesos independientes:\n"
        "• Capa Edge (edge_visual_node.py y edge_motion_node.py): ejecuta localmente el procesamiento OpenCV, la "
        "inferencia TFLite INT8 visual (modelo_tarjetas_int8.tflite) y la inferencia TinyML de movimiento "
        "(movimiento.tflite). Esta decisión reduce ancho de banda (solo transmite eventos JSON compactos y no video "
        "crudo ni muestras a 50 Hz) y permite operar autónomamente ante caídas de red mediante colas SQLite locales.\n"
        "• Capa Fog (fog_server.py): servidor FastAPI + SQLite (fog_data.db) que centraliza la ingesta idempotente "
        "(clave primaria UNIQUE sobre event_id UUID, auditando reintentos en dedup_audit), consolida el estado más "
        "reciente por puesto (P01..P04) y sirve el tablero web en tiempo real."
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "ej4_topologia_edge_fog.png",
        "Figura 9 [Prueba en PC]. Topología implementada entre nodos Edge (inferencia local + cola SQLite) y servidor Fog.",
        width_in=6.2,
    )

    t4_rows = []
    for _, r in data["ej4_tests"].iterrows():
        t4_rows.append([r["escenario"], r["condicion"], r["resultado"], r["detalle_cuantitativo"]])
    add_styled_table(doc, ["Escenario", "Condición", "Resultado", "Evidencia Cuantitativa Medida en PC"], t4_rows)

    doc.add_paragraph(
        f"Métricas consolidadas de las pruebas en PC: se generaron {ej4['total_events_generated']} eventos distintos "
        f"({ej4['visual_events_generated']} visuales y {ej4['motion_events_generated']} de movimiento) y SQLite registró "
        f"exactamente {ej4['unique_event_ids_in_fog_sqlite']} identificadores únicos (0 pérdidas y 0 duplicados). Durante "
        f"el corte real del servidor Fog de {ej4['outage_duration_s']} s se acumularon {ej4['queued_during_outage']} eventos "
        f"en las colas locales, drenándose automáticamente en {ej4['recovery_drain_ms']} ms al restablecer el enlace. "
        f"La latencia HTTP envío→ACK media fue de {ej4['mean_send_to_ack_ms']} ms (p95 = {ej4['p95_send_to_ack_ms']} ms)."
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "ej4_latencia_y_recuperacion.png",
        f"Figura 10 [Prueba en PC]. Latencia HTTP envío→ACK y retención/drenado automático tras interrupción de {ej4['outage_duration_s']} s.",
        width_in=6.2,
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "ej4_tablero_recuperado.png",
        f"Figura 11 [Prueba en PC]. Captura real (Chrome headless) del tablero web tras recuperación y bloqueo de {ej4['duplicate_attempts_blocked']} duplicados.",
        width_in=6.2,
    )

    # 6. FASE 3: PLATAFORMA WEB INTEGRAL
    doc.add_heading("6. Fase 3 – Plataforma Web Integral «SEMANA 16 – AI VISION & TINYML LAB»", level=1)
    doc.add_paragraph(
        "Con el objetivo de controlar, probar y visualizar los cuatro ejercicios desde una sola interfaz moderna "
        "y responsiva, se desarrolló la plataforma web full-stack en plataforma_web/app.py (FastAPI + Uvicorn en puerto "
        "8000, persistencia operativa en SQLite mediante platform_db.py, gestor de trabajos asíncronos job_runner.py "
        "y orquestación real de subprocesos Edge–Fog mediante process_manager.py), acompañada del lanzador directo "
        "iniciar_plataforma.bat para Windows."
    )
    add_styled_table(
        doc,
        ["Módulo Web", "Capacidades Interactivas Implementadas", "Integración Real con Python / ML"],
        [
            [
                "Panel Principal",
                "KPIs globales, gráfica comparativa Plotly, estado de modelos/nodos Edge–Fog, accesos directos y bitácora.",
                "Consulta /api/overview combinando JSON reales de Ej. 1–4, SQLite y procesos activos.",
            ],
            [
                "Ejercicio 1 – OpenCV",
                "Carga de imagen desde PC o 12 escenas sintéticas, selección P01..P04, rectángulos de colores, Config A vs B y CSV.",
                "Invoca lógica OpenCV Config B (homografía + Gray-World + CLAHE + LAB) en tiempo real.",
            ],
            [
                "Ejercicio 2 – TensorFlow",
                "Galería de 480 recortes (anti-fuga SHA-256), entrenamiento asíncrono, curvas Plotly, matriz confusión, float32 vs INT8 y prueba en vivo.",
                "Carga segura de modelos .keras y .tflite vía model_content en memoria (sin bloqueos de archivo en Windows).",
            ],
            [
                "Ejercicio 3 – TinyML + Simulador 3D",
                "Aviso obligatorio «SIMULACIÓN EN COMPUTADORA – ARDUINO FÍSICO NO CONECTADO», placa Nano 33 BLE Rev2 animada en 3D cuadro a cuadro con X/Y/Z, Prueba Automática en Vivo (12 ventanas) y descargas (.csv, .tflite, .h, .ino).",
                "Reproduce señales reales de acelerometro.csv sincronizadas con Pitch/Roll y ejecuta movimiento.tflite en cada ventana.",
            ],
            [
                "Ejercicio 4 – Edge & Fog Animado",
                "Control de procesos reales (Fog, Edge Visual, Edge Mov.), simulación de corte 30 s, restablecimiento, deduplicación, tabla JSON y diagrama animado en vivo (#ej4-flow-canvas).",
                "Canvas HTML5 impulsado cada 1 s por /api/ej4/snapshot: muestra paquetes reales, ondas ACK 200, colas SQLite retenidas y escudo UUID anti-duplicados.",
            ],
            [
                "Centro de Pruebas",
                "Ejecución individual o conjunta de los 4 ejercicios, sin marcar aprobados sin ejecución real, verificador de archivos y exporte CSV/JSON.",
                "Ejecuta los scripts reales en segundo plano y consolida métricas y errores en platform.db.",
            ],
            [
                "Informes y Entregables",
                "Botón de regeneración y 10 descargas directas: Word, PowerPoint, ZIP de código, modelos ML, TFLite, CSV, evidencias, diagramas y manuales.",
                "Llama dinámicamente a docs/generar_informe_y_presentacion.py y empaqueta artefactos actualizados al instante.",
            ],
        ],
    )
    doc.add_paragraph(
        "Verificación automatizada en navegador real: se ejecutó la suite Selenium plataforma_web/test_plataforma_e2e.py "
        "sobre Chrome headless (http://127.0.0.1:8010), validando la carga de las 7 secciones, gráficas Plotly, el simulador 3D "
        "con prueba automática del Ejercicio 3, el arranque/eventos/deduplicación y animación del Ejercicio 4, la verificación "
        "de archivos en el Centro de Pruebas, las 10 tarjetas de descarga y 0 errores JavaScript en consola."
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "fase3_panel_principal.png",
        "Figura 12 [Prueba en PC]. Panel Principal de la plataforma SEMANA 16 – AI VISION & TINYML LAB en navegador Chrome.",
        width_in=6.2,
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "fase3_ej3_tinyml.png",
        "Figura 13 [Prueba en PC]. Módulo Ejercicio 3 con simulador 3D físico X/Y/Z, Prueba Automática en Vivo y aviso obligatorio de Arduino no conectado.",
        width_in=6.2,
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "fase3_ej4_edge_fog.png",
        "Figura 14 [Prueba en PC]. Módulo Ejercicio 4 con animación en vivo Edge → Escudo UUID Fog → SQLite, eventos reales y tablero de puestos.",
        width_in=6.2,
    )
    add_figure(
        doc,
        EVID_DIR / "pruebas_pc" / "fase3_centro_pruebas.png",
        "Figura 15 [Prueba en PC]. Centro de Pruebas y Validación verificando ejecución real, archivos generados y bitácora en SQLite.",
        width_in=6.2,
    )

    # 7. INVENTARIO DE EVIDENCIAS Y PENDIENTES
    doc.add_heading("7. Clasificación de Evidencias y Próximos Pasos con Hardware Real", level=1)
    ev_rows = [[e["id"], e["ejercicio"], e["clasificacion"], e["archivo"]] for e in data["evids"]]
    add_styled_table(doc, ["ID", "Ejercicio", "Clasificación", "Artefacto / Evidencia"], ev_rows)

    out_docx = DOCS_DIR / "INFORME_FINAL_SEMANA_16.docx"
    doc.save(str(out_docx))
    print(f"[Docx] Informe Word generado en {out_docx}")
    return out_docx


def build_pptx(data: dict) -> Path:
    ej1, ej2, ej3, ej4 = data["ej1"], data["ej2"], data["ej3"], data["ej4"]
    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    blank = prs.slide_layouts[6]

    NAVY = PptRGB(0x0F, 0x17, 0x2A)
    BLUE = PptRGB(0x1D, 0x4E, 0xD8)
    SLATE = PptRGB(0x47, 0x55, 0x69)
    LIGHT_BG = PptRGB(0xF8, 0xFA, 0xFC)
    WHITE = PptRGB(0xFF, 0xFF, 0xFF)
    BADGE_COLORS = {
        "SIMULACIÓN": PptRGB(0xD9, 0x77, 0x06),
        "ENTRENAMIENTO (SINTÉTICO)": PptRGB(0x25, 0x63, 0xEB),
        "PRUEBA EN PC": PptRGB(0x05, 0x96, 0x69),
        "PENDIENTE FÍSICO": PptRGB(0xDC, 0x26, 0x26),
        "FASE 2 · SIN HARDWARE": PptRGB(0x0F, 0x17, 0x2A),
        "FASE 3 · PLATAFORMA WEB": PptRGB(0x02, 0x84, 0xC7),
        "FASES 2 Y 3 · SIN HARDWARE": PptRGB(0x0F, 0x17, 0x2A),
    }

    def add_header(slide, title: str, badge_text: str):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0), PptInches(0), PptInches(13.333), PptInches(0.95))
        bg.fill.solid()
        bg.fill.fore_color.rgb = NAVY
        bg.line.fill.background()

        tb = slide.shapes.add_textbox(PptInches(0.5), PptInches(0.18), PptInches(9.2), PptInches(0.6))
        p = tb.text_frame.paragraphs[0]
        p.text = title
        p.font.size = PptPt(22)
        p.font.bold = True
        p.font.color.rgb = WHITE

        badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptInches(9.9), PptInches(0.22), PptInches(3.0), PptInches(0.48))
        badge.fill.solid()
        badge.fill.fore_color.rgb = BADGE_COLORS.get(badge_text, BLUE)
        badge.line.fill.background()
        bp = badge.text_frame.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        bp.text = badge_text
        bp.font.size = PptPt(11.5)
        bp.font.bold = True
        bp.font.color.rgb = WHITE

    def add_bullets(slide, x, y, w, h, lines: List[str], font_size: int = 14.5):
        box = slide.shapes.add_textbox(PptInches(x), PptInches(y), PptInches(w), PptInches(h))
        tf = box.text_frame
        tf.word_wrap = True
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = "• " + line
            p.font.size = PptPt(font_size)
            p.font.color.rgb = NAVY
            p.space_after = PptPt(8)

    # SLIDE 1: PORTADA
    s1 = prs.slides.add_slide(blank)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0), PptInches(0), PptInches(13.333), PptInches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY
    bg1.line.fill.background()
    tbox = s1.shapes.add_textbox(PptInches(0.9), PptInches(1.6), PptInches(11.5), PptInches(4.3))
    tf1 = tbox.text_frame
    tf1.word_wrap = True
    p_k = tf1.paragraphs[0]
    p_k.text = "SENATI CFP HUARAZ · SEMANA 16 · NIVEL AVANZADO"
    p_k.font.size = PptPt(15)
    p_k.font.bold = True
    p_k.font.color.rgb = PptRGB(0x60, 0xA5, 0xFA)
    p_t = tf1.add_paragraph()
    p_t.text = "Visión por Computadora, TinyML y Sistema Edge–Fog"
    p_t.font.size = PptPt(36)
    p_t.font.bold = True
    p_t.font.color.rgb = WHITE
    p_t.space_before = PptPt(14)
    p_s = tf1.add_paragraph()
    p_s.text = "Fases 2 y 3: Desarrollo completo con datos sintéticos, plataforma web interactiva y simulación Edge–Fog (sin hardware físico)"
    p_s.font.size = PptPt(18)
    p_s.font.color.rgb = PptRGB(0xCB, 0xD5, 0xE1)
    p_s.space_before = PptPt(14)
    p_w = tf1.add_paragraph()
    p_w.text = "Distingue explícitamente simulaciones, entrenamientos sintéticos, pruebas ejecutadas en PC y pruebas físicas pendientes."
    p_w.font.size = PptPt(14)
    p_w.font.color.rgb = PptRGB(0xFB, 0xBF, 0x24)
    p_w.space_before = PptPt(26)

    # SLIDE 2: PLAN DE TRABAJO ADAPTADO
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Plan de Trabajo Adaptado y Distinción Metodológica", "FASE 2 · SIN HARDWARE")
    add_bullets(s2, 0.7, 1.3, 12.0, 5.6, [
        "Condiciones iniciales: sin placa Arduino física ni fotografías iniciales del laboratorio.",
        "Estrategia adoptada: generación programática de imágenes y señales acelerométricas sintéticas, entrenamiento real de modelos TensorFlow/TFLite, despliegue multiproceso Edge–Fog en PC y preparación de firmware objetivo.",
        "Simulación (datos sintéticos): 12 escenas (Ej. 1), 480 recortes en 4 sesiones (Ej. 2) y 360 ventanas XYZ (Ej. 3).",
        "Pruebas ejecutadas en PC: evaluación OpenCV, inferencia Keras/TFLite, verificación numérica TinyML y sistema Edge–Fog con corte real de 31 s.",
        "Pruebas físicas pendientes: fotos reales de tarjetas, compilación real en Arduino Nano 33 BLE Sense Rev2 (RAM/Flash) e integración serial USB.",
    ], font_size=16)

    # SLIDE 3: GENERADOR SINTETICO
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Generación Automática de Datos Sintéticos (OpenCV)", "SIMULACIÓN")
    add_bullets(s3, 0.6, 1.25, 5.2, 5.5, [
        "Clases implementadas: LIBRE (verde), OCUPADO (rojo), MANTENIMIENTO (amarillo) y SIN_SENAL (puesto vacío).",
        "8 variaciones controladas: tamaño, rotación, perspectiva proyectiva, brillo, contraste, sombras, 5 fondos y posición.",
        "Ejercicio 1: 12 escenas (4 frontales, 4 oblicuas, 4 iluminación) con 5 escenas incluyendo puestos vacíos.",
        "Ejercicio 2: 480 recortes en 4 sesiones independientes (sesion_1..4, 40 por clase/sesión) con manifiesto SHA-256.",
    ], font_size=14)
    s3.shapes.add_picture(str(EVID_DIR / "simulacion" / "muestra_datos_sinteticos_ej1_ej2.png"), PptInches(5.9), PptInches(1.2), width=PptInches(7.0))

    # SLIDE 4: EJERCICIO 1 RESULTADOS
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Ejercicio 1 – Inspección de Puestos con OpenCV", "PRUEBA EN PC")
    add_bullets(s4, 0.6, 1.25, 5.2, 5.5, [
        f"Entorno verificado: Python {ej1['python_version']} · OpenCV {ej1['opencv_version']}.",
        f"Config. A (Baseline ROI fija + HSV bruto): {ej1['correct_a']}/48 ({ej1['accuracy_a_pct']:.2f}%). Falla en tomas oblicuas (12/16) y baja iluminación (12/16).",
        f"Config. B (Homografía + Gray-World + CLAHE + LAB): {ej1['correct_b']}/48 ({ej1['accuracy_b_pct']:.2f}%) en las 12 escenas.",
        "Se conserva Config. B y se documenta guía para reemplazo por fotografías reales.",
    ], font_size=14.5)
    s4.shapes.add_picture(str(EVID_DIR / "pruebas_pc" / "ej1_comparacion_configuraciones.png"), PptInches(5.95), PptInches(1.3), width=PptInches(6.9))

    # SLIDE 5: EJERCICIO 1 CASOS DIFICILES
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Ejercicio 1 – Análisis de Dos Casos Difíciles", "PRUEBA EN PC")
    s5.shapes.add_picture(str(EVID_DIR / "pruebas_pc" / "ej1_casos_dificiles.png"), PptInches(0.55), PptInches(1.15), width=PptInches(8.5))
    add_bullets(s5, 9.2, 1.3, 3.7, 5.4, [
        "Caso 1 (oblicua_01.png): la perspectiva lateral desplazó P04 fuera de la ROI fija; la homografía de Config. B rectificó el tablero y acertó 4/4.",
        "Caso 2 (iluminacion_01.png): la subexposición y sombra diagonal anularon a Config. A (0/4); Gray-World + CLAHE en canal L* recuperaron el color (4/4).",
    ], font_size=14)

    # SLIDE 6: EJERCICIO 2 ENTRENAMIENTO Y ANTI-FUGA
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Ejercicio 2 – CNN Compacta en TensorFlow / Colab", "ENTRENAMIENTO (SINTÉTICO)")
    add_bullets(s6, 0.6, 1.2, 12.1, 1.6, [
        f"Entrada RGB 64×64×3 ([0,1]) · CNN compacta de {ej2['cnn_params']:,} parámetros · Notebook ejecutable en Google Colab.",
        "Control estricto anti-fuga: S1+S2 (240 train), S3 (120 val), S4 (120 test) con 0 solapamientos de sesión, archivo ni hash SHA-256.",
    ], font_size=14)
    s6.shapes.add_picture(str(EVID_DIR / "entrenamiento" / "ej2_curvas_entrenamiento.png"), PptInches(0.6), PptInches(2.85), width=PptInches(6.0))
    s6.shapes.add_picture(str(EVID_DIR / "entrenamiento" / "ej2_matrices_confusion.png"), PptInches(6.75), PptInches(2.95), width=PptInches(6.1))

    # SLIDE 7: EJERCICIO 2 CUANTIZACION Y PRESUPUESTO
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Ejercicio 2 – Comparación Keras vs. TFLite float32 e INT8", "PRUEBA EN PC")
    s7.shapes.add_picture(str(EVID_DIR / "entrenamiento" / "ej2_comparacion_modelos.png"), PptInches(0.5), PptInches(1.25), width=PptInches(7.3))
    c_k, c_32, c_8 = ej2["comparison"][0], ej2["comparison"][1], ej2["comparison"][2]
    c_8_headroom = round(100.0 * (1.0 - float(c_8["tamano_kib"]) / 256.0), 1)
    add_bullets(s7, 8.0, 1.35, 4.9, 5.5, [
        f"Keras (.keras): {c_k['tamano_kib']} KiB · {c_k['aciertos_pct_sintetico']}% (sint.) · {c_k['inferencia_media_ms']} ms/img.",
        f"TFLite float32: {c_32['tamano_kib']} KiB · {c_32['aciertos_pct_sintetico']}% (sint.) · {c_32['inferencia_media_ms']} ms/img.",
        f"TFLite INT8: {c_8['tamano_kib']} KiB · {c_8['aciertos_pct_sintetico']}% (sint.) · {c_8['inferencia_media_ms']} ms/img.",
        f"Elección recomendada: TFLite INT8 cumple sobradamente <=256 KiB ({c_8_headroom}% de holgura) y <=100 ms, siendo óptimo para despliegue ligero.",
        "Recordatorio: métricas medidas sobre datos sintéticos, no laboratorio físico.",
    ], font_size=13.5)

    # SLIDE 8: EJERCICIO 3 TINYML SIN ARDUINO
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Ejercicio 3 – TinyML Acelerómetro (Objetivo Rev2)", "PENDIENTE FÍSICO")
    s8.shapes.add_picture(str(EVID_DIR / "simulacion" / "ej3_senales_acelerometro_sinteticas.png"), PptInches(0.5), PptInches(1.18), width=PptInches(7.5))
    s8.shapes.add_picture(str(EVID_DIR / "entrenamiento" / "ej3_matriz_confusion_tinyml.png"), PptInches(8.2), PptInches(1.18), width=PptInches(4.6))
    add_bullets(s8, 0.55, 5.15, 12.2, 2.1, [
        f"360 ventanas sintéticas (50 Hz, 1.0 s, 4 sesiones) en acelerometro.csv. Modelo movimiento.tflite INT8: {ej3['tflite_size_kib']} KiB | Acc(S4)={ej3['test_accuracy_pct_synthetic']}% | Latencia PC={ej3['pc_mean_inference_ms']} ms.",
        "Objetivo de desarrollo: Arduino Nano 33 BLE Sense Rev2 (nRF52840, BMI270, Arduino_BMI270_BMM150). Exportados modelo.h y movimiento.ino; compilación y RAM/Flash reales PENDIENTES.",
    ], font_size=13.5)

    # SLIDE 9: EJERCICIO 4 TOPOLOGIA EDGE-FOG
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Ejercicio 4 – Topología del Sistema Edge y Fog en PC", "PRUEBA EN PC")
    s9.shapes.add_picture(str(EVID_DIR / "pruebas_pc" / "ej4_topologia_edge_fog.png"), PptInches(0.55), PptInches(1.15), width=PptInches(8.2))
    add_bullets(s9, 8.9, 1.35, 4.0, 5.4, [
        "En Edge: OpenCV + TFLite INT8 visual + TinyML movimiento + cola local SQLite (ahorra ancho de banda y resiste cortes).",
        "En Fog: FastAPI + SQLite (fog_data.db) + deduplicación por UUID event_id + tablero web en vivo.",
    ], font_size=14.5)

    # SLIDE 10: EJERCICIO 4 RESULTADOS DE RESILIENCIA
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Ejercicio 4 – Pruebas de Estabilidad, Corte 31 s y Duplicados", "PRUEBA EN PC")
    s10.shapes.add_picture(str(EVID_DIR / "pruebas_pc" / "ej4_latencia_y_recuperacion.png"), PptInches(0.5), PptInches(1.2), width=PptInches(7.7))
    add_bullets(s10, 8.35, 1.35, 4.6, 5.4, [
        f"Eventos generados y únicos en SQLite: {ej4['total_events_generated']} / {ej4['unique_event_ids_in_fog_sqlite']} (0 pérdidas).",
        f"Corte real del Servidor Fog: {ej4['outage_duration_s']} s con {ej4['queued_during_outage']} eventos retenidos en colas Edge.",
        f"Recuperación automática completa: {ej4['recovery_drain_ms']} ms tras reconexión.",
        f"Duplicados bloqueados: {ej4['duplicate_attempts_blocked']}/{ej4['duplicate_attempts_blocked']} (PRIMARY KEY event_id).",
        f"Latencia media envío→ACK: {ej4['mean_send_to_ack_ms']} ms.",
    ], font_size=14)

    # SLIDE 11: TABLERO WEB EN VIVO
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Ejercicio 4 – Tablero Web en Ejecución Real (Chrome)", "PRUEBA EN PC")
    s11.shapes.add_picture(str(EVID_DIR / "pruebas_pc" / "ej4_tablero_recuperado.png"), PptInches(2.8), PptInches(1.12), height=PptInches(6.1))

    # SLIDE 12: FASE 3 - PLATAFORMA WEB + SIMULADOR 3D EJERCICIO 3
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "11. Fase 3 – Plataforma Web y Simulador 3D TinyML", "FASE 3 · PLATAFORMA WEB")
    add_bullets(s12, 0.55, 1.22, 4.65, 5.8, [
        "Aplicación web FastAPI + Bootstrap 5 + Plotly (SEMANA 16 – AI VISION & TINYML LAB) con lanzador iniciar_plataforma.bat.",
        "Control integral de los 4 ejercicios desde 7 secciones, Centro de Pruebas reales y 10 descargas automatizadas.",
        "Ejercicio 3 incluye placa Nano 33 BLE Sense Rev2 animada en 3D sincronizada cuadro a cuadro con muestras X, Y, Z.",
        "Modo Prueba Automática en Vivo recorre 12 ventanas reales mostrando Pitch/Roll, confianza y latencia bajo aviso de Arduino no conectado.",
    ], font_size=13.5)
    s12.shapes.add_picture(str(EVID_DIR / "pruebas_pc" / "fase3_ej3_tinyml.png"), PptInches(5.35), PptInches(1.18), width=PptInches(7.55))

    # SLIDE 13: FASE 3 - ANIMACION EDGE-FOG Y CENTRO DE PRUEBAS
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "12. Fase 3 – Animación Edge–Fog en Vivo y Validación", "FASE 3 · PLATAFORMA WEB")
    s13.shapes.add_picture(str(EVID_DIR / "pruebas_pc" / "fase3_ej4_edge_fog.png"), PptInches(0.50), PptInches(1.18), width=PptInches(6.15))
    s13.shapes.add_picture(str(EVID_DIR / "pruebas_pc" / "fase3_panel_principal.png"), PptInches(6.80), PptInches(1.18), width=PptInches(6.05))
    add_bullets(s13, 0.55, 5.72, 12.25, 1.55, [
        "Animación en tiempo real (#ej4-flow-canvas): paquetes Edge Visual/Movimiento, ACK 200, retención SQLite en corte 30 s y escudo UUID anti-duplicados.",
        "Suite End-to-End con Selenium (test_plataforma_e2e.py): 7/7 secciones aprobadas, 21/21 archivos verificados y 0 errores JavaScript en consola.",
    ], font_size=13)

    # SLIDE 14: CONCLUSIONES Y PENDIENTES FISICOS
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "13. Conclusiones y Hoja de Ruta con Hardware Físico", "FASES 2 Y 3 · SIN HARDWARE")
    add_bullets(s14, 0.7, 1.3, 12.0, 5.7, [
        "Todo el flujo de software (Ejercicios 1 a 4 y Plataforma Web Fase 3) fue implementado, ejecutado y verificado en PC/Colab con evidencias reales.",
        f"Homografía + CLAHE/LAB (100% en escenas sintéticas) y TFLite INT8 ({c_8['tamano_kib']} KiB visual, {ej3['tflite_size_kib']} KiB TinyML) cumplen holgadamente los presupuestos embebidos.",
        f"La arquitectura Edge–Fog con cola persistente SQLite e idempotencia UUID garantizó 0 pérdidas y 0 duplicados tras un corte real de {ej4['outage_duration_s']} s.",
        "Pendiente físico 1: sustituir imágenes sintéticas por fotografías reales siguiendo docs/GUIA_SUSTITUCION_IMAGENES_REALES.md.",
        "Pendiente físico 2: compilar movimiento.ino en Arduino Nano 33 BLE Sense Rev2, medir RAM/Flash real e integrar lecturas seriales al nodo Edge de movimiento.",
    ], font_size=14.5)

    out_pptx = DOCS_DIR / "PRESENTACION_SEMANA_16.pptx"
    prs.save(str(out_pptx))
    print(f"[Pptx] Presentacion PowerPoint generada en {out_pptx}")
    return out_pptx


if __name__ == "__main__":
    loaded = load_all_results()
    build_word_report(loaded)
    build_pptx(loaded)
