"""
Genera laminas visuales de datos sinteticos reales, capturas de ejecucion real
en consola y el registro clasificado de todas las evidencias del proyecto.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import List

import cv2
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent.parent
EVID_DIR = Path(__file__).resolve().parent
SIM_DIR = EVID_DIR / "simulacion"
TRAIN_DIR = EVID_DIR / "entrenamiento"
PC_DIR = EVID_DIR / "pruebas_pc"
CONS_DIR = EVID_DIR / "capturas_consola"


def create_synthetic_samples_montage() -> None:
    """Crea una lamina comparativa a partir de las imagenes sinteticas reales generadas."""
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    scenes = [
        ("Escena Ej1: frontal_03.png (P03 SIN_SENAL)", BASE_DIR / "datos/ej1_escenas_prueba/frontal_03.png"),
        ("Escena Ej1: oblicua_02.png (P02 SIN_SENAL)", BASE_DIR / "datos/ej1_escenas_prueba/oblicua_02.png"),
        ("Escena Ej1: iluminacion_01.png (Baja luz)", BASE_DIR / "datos/ej1_escenas_prueba/iluminacion_01.png"),
        ("Escena Ej1: iluminacion_02.png (Tungsteno)", BASE_DIR / "datos/ej1_escenas_prueba/iluminacion_02.png"),
    ]
    cuts = [
        ("Recorte Ej2 S1: LIBRE", BASE_DIR / "datos/ej2_recortes_tarjetas/sesion_1/LIBRE/sint_sesion_1_libre_001.png"),
        ("Recorte Ej2 S2: OCUPADO", BASE_DIR / "datos/ej2_recortes_tarjetas/sesion_2/OCUPADO/sint_sesion_2_ocupado_003.png"),
        ("Recorte Ej2 S3: MANTEN.", BASE_DIR / "datos/ej2_recortes_tarjetas/sesion_3/MANTENIMIENTO/sint_sesion_3_mantenimiento_004.png"),
        ("Recorte Ej2 S4: MANTEN.", BASE_DIR / "datos/ej2_recortes_tarjetas/sesion_4/MANTENIMIENTO/sint_sesion_4_mantenimiento_005.png"),
    ]

    fig = plt.figure(figsize=(13, 6.8))
    for i, (title, p) in enumerate(scenes, start=1):
        ax = fig.add_subplot(2, 4, i)
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(title, fontsize=8.5)
        ax.axis("off")

    for i, (title, p) in enumerate(cuts, start=5):
        ax = fig.add_subplot(2, 4, i)
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(title, fontsize=8.5)
        ax.axis("off")

    fig.suptitle(
        "Muestra de Datos Sinteticos Generados por Computadora (Ejercicios 1 y 2) – NO son fotos reales de laboratorio",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(SIM_DIR / "muestra_datos_sinteticos_ej1_ej2.png", dpi=160)
    plt.close(fig)


def render_console_capture(title: str, command_str: str, output_text: str, out_png: Path) -> None:
    """Renderiza la salida real capturada por subprocess en una imagen de terminal legible."""
    CONS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"PS {BASE_DIR}> {command_str}", "-" * 96]
    for raw_line in output_text.splitlines():
        # Cortar lineas muy largas para no desbordar
        while len(raw_line) > 108:
            lines.append(raw_line[:108])
            raw_line = "  " + raw_line[108:]
        lines.append(raw_line)

    line_h = 19
    width = 1120
    height = max(240, 68 + len(lines) * line_h + 24)

    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Barra superior de ventana de terminal
    draw.rectangle([0, 0, width, 42], fill=(30, 41, 59))
    try:
        font = ImageFont.truetype("consola.ttf", 14)
        font_hdr = ImageFont.truetype("segoeuib.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        font_hdr = font

    draw.text((16, 12), f"CAPTURA REAL DE EJECUCION EN PC | {title}", fill=(248, 250, 252), font=font_hdr)

    y = 54
    for idx, ln in enumerate(lines):
        color = (56, 189, 248) if idx == 0 else ((148, 163, 184) if idx == 1 else (226, 232, 240))
        draw.text((16, y), ln, fill=color, font=font)
        y += line_h

    img.save(out_png)


def capture_real_executions() -> None:
    """Ejecuta comandos reales de verificacion y captura su salida real en PNG y TXT."""
    # 1. Captura real de Ejercicio 1
    cmd1 = [sys.executable, str(BASE_DIR / "ejercicio1_opencv" / "ejercicio1_opencv.py")]
    res1 = subprocess.run(cmd1, cwd=str(BASE_DIR), capture_output=True, text=True, check=True)
    (CONS_DIR / "salida_real_ej1.txt").write_text(res1.stdout, encoding="utf-8")
    render_console_capture(
        "Ejercicio 1 - OpenCV (48 estados sinteticos)",
        "python ejercicio1_opencv/ejercicio1_opencv.py",
        res1.stdout,
        CONS_DIR / "captura_ejecucion_ej1.png",
    )

    # 2. Captura real de resumen de artefactos y metricas reales guardadas de Ej2, Ej3 y Ej4
    inspect_code = (
        "import json, pandas as pd; "
        "print('=== RESUMEN REAL EJERCICIO 2 (DATOS SINTETICOS) ==='); "
        "print(pd.read_csv('ejercicio2_tensorflow/salidas/comparacion_modelos_ej2.csv').to_string(index=False)); "
        "m3 = json.load(open('ejercicio3_tinyml/salidas/metricas_tinyml_ej3.json', encoding='utf-8')); "
        "print('\\n=== RESUMEN REAL EJERCICIO 3 (TINYML SIMULADO EN PC) ==='); "
        "print(f\"Modelo: {m3['tflite_file']} ({m3['tflite_size_bytes']} B = {m3['tflite_size_kib']} KiB) | Acc(S4)={m3['test_accuracy_pct_synthetic']}% | Latencia PC={m3['pc_mean_inference_ms']} ms\"); "
        "print(f\"Objetivo: {m3['target_board_reference']} | Estado fisico: {m3['physical_compilation_status']}\"); "
        "m4 = json.load(open('ejercicio4_edge_fog/salidas/resumen_pruebas_edge_fog.json', encoding='utf-8')); "
        "print('\\n=== RESUMEN REAL EJERCICIO 4 (PRUEBA MULTIPROCESO PC) ==='); "
        "print(f\"Generados={m4['total_events_generated']} | Unicos SQLite={m4['unique_event_ids_in_fog_sqlite']} | Duplicados bloqueados={m4['duplicate_attempts_blocked']}\"); "
        "print(f\"Corte={m4['outage_duration_s']} s | Encolados={m4['queued_during_outage']} | Recuperacion={m4['recovery_drain_ms']} ms | Media ACK={m4['mean_send_to_ack_ms']} ms\")"
    )
    res_all = subprocess.run([sys.executable, "-c", inspect_code], cwd=str(BASE_DIR), capture_output=True, text=True, check=True)
    (CONS_DIR / "salida_real_ej2_ej3_ej4.txt").write_text(res_all.stdout, encoding="utf-8")
    render_console_capture(
        "Verificacion de resultados reales Ejercicios 2, 3 y 4",
        "python -c \"<verificacion metricas Ej2, Ej3 y Ej4>\"",
        res_all.stdout,
        CONS_DIR / "captura_ejecucion_ej2_ej3_ej4.png",
    )


def write_evidence_registry() -> None:
    """Clasifica todas las evidencias del proyecto en las 4 categorias exigidas."""
    rows: List[dict] = [
        # Simulacion
        {
            "id": "EV-01",
            "ejercicio": "Ejercicios 1 y 2",
            "archivo": "datos/ej1_escenas_prueba/ (12 PNG + CSV)",
            "clasificacion": "Simulación",
            "descripcion": "12 escenas sinteticas de 4 puestos (4 frontales, 4 oblicuas, 4 iluminacion; 3 con puesto sin tarjeta) y etiquetas manuales de referencia.",
        },
        {
            "id": "EV-02",
            "ejercicio": "Ejercicio 2",
            "archivo": "datos/ej2_recortes_tarjetas/ (480 PNG + manifest CSV)",
            "clasificacion": "Simulación",
            "descripcion": "480 recortes sinteticos de tarjetas en 4 sesiones independientes (40/clase/sesion) con variaciones de tamano, rotacion, perspectiva, brillo, contraste, sombras y fondos.",
        },
        {
            "id": "EV-03",
            "ejercicio": "Ejercicios 1 y 2",
            "archivo": "evidencias/simulacion/muestra_datos_sinteticos_ej1_ej2.png",
            "clasificacion": "Simulación",
            "descripcion": "Lamina visual de escenas y recortes sinteticos generados por computadora.",
        },
        {
            "id": "EV-04",
            "ejercicio": "Ejercicio 3",
            "archivo": "ejercicio3_tinyml/acelerometro.csv",
            "clasificacion": "Simulación",
            "descripcion": "360 ventanas sinteticas de acelerometro (50 Hz, 1.0 s, 3 ejes X/Y/Z, 4 sesiones) para Reposo horizontal, Inclinacion sostenida y Oscilacion.",
        },
        {
            "id": "EV-05",
            "ejercicio": "Ejercicio 3",
            "archivo": "evidencias/simulacion/ej3_senales_acelerometro_sinteticas.png",
            "clasificacion": "Simulación",
            "descripcion": "Grafica de senales sinteticas X, Y, Z por clase de movimiento (NO sensor fisico BMI270).",
        },
        # Resultado de entrenamiento
        {
            "id": "EV-06",
            "ejercicio": "Ejercicio 2",
            "archivo": "evidencias/entrenamiento/ej2_curvas_entrenamiento.png",
            "clasificacion": "Resultado de entrenamiento",
            "descripcion": "Curvas de exactitud y perdida de la CNN compacta entrenada y validada sobre recortes sinteticos (sin fugas de datos).",
        },
        {
            "id": "EV-07",
            "ejercicio": "Ejercicio 2",
            "archivo": "evidencias/entrenamiento/ej2_matrices_confusion.png",
            "clasificacion": "Resultado de entrenamiento",
            "descripcion": "Matrices de confusion en sesion_4 (120 recortes sinteticos) para Keras, TFLite float32 y TFLite INT8.",
        },
        {
            "id": "EV-08",
            "ejercicio": "Ejercicio 2",
            "archivo": "evidencias/entrenamiento/ej2_comparacion_modelos.png",
            "clasificacion": "Resultado de entrenamiento",
            "descripcion": "Comparacion de tamano en KiB y latencia media en PC frente al presupuesto didactico de 256 KiB y 100 ms.",
        },
        {
            "id": "EV-09",
            "ejercicio": "Ejercicio 2",
            "archivo": "ejercicio2_tensorflow/modelos/ (.keras, float32.tflite, int8.tflite) + salidas CSV/JSON",
            "clasificacion": "Resultado de entrenamiento",
            "descripcion": "Modelos exportados, inspeccion de tensores, verificacion anti-fuga y ejemplo comparativo de prediccion.",
        },
        {
            "id": "EV-10",
            "ejercicio": "Ejercicio 3",
            "archivo": "evidencias/entrenamiento/ej3_matriz_confusion_tinyml.png",
            "clasificacion": "Resultado de entrenamiento",
            "descripcion": "Matriz de confusion del modelo TinyML movimiento.tflite (INT8) evaluado sobre 90 ventanas sinteticas de prueba.",
        },
        {
            "id": "EV-11",
            "ejercicio": "Ejercicio 3",
            "archivo": "ejercicio3_tinyml/movimiento.tflite y modelo.h",
            "clasificacion": "Resultado de entrenamiento",
            "descripcion": "Modelo TinyML cuantizado INT8 (8,696 bytes) y cabecera C lista para integracion en sketch Arduino.",
        },
        # Prueba ejecutada en computadora
        {
            "id": "EV-12",
            "ejercicio": "Ejercicio 1",
            "archivo": "evidencias/pruebas_pc/ej1_comparacion_configuraciones.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Comparacion ejecutada en PC de Configuracion A (40/48 = 83.33%) vs Configuracion B (48/48 = 100.00%) sobre las 12 escenas sinteticas.",
        },
        {
            "id": "EV-13",
            "ejercicio": "Ejercicio 1",
            "archivo": "evidencias/pruebas_pc/ej1_casos_dificiles.png y ej1_rotulada_*.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Escenas rotuladas reales de la ejecucion OpenCV y lamina comparativa de casos dificiles (perspectiva oblicua y baja iluminacion).",
        },
        {
            "id": "EV-14",
            "ejercicio": "Ejercicio 1",
            "archivo": "ejercicio1_opencv/salidas/ (detalle_48_estados_ej1.csv, comparacion_configuraciones_ej1.csv)",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Registros CSV completos de los 48 estados esperados vs detectados por puesto en PC.",
        },
        {
            "id": "EV-15",
            "ejercicio": "Ejercicio 4",
            "archivo": "evidencias/pruebas_pc/ej4_tablero_conexion_estable.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Captura real en Chrome headless del tablero web en ejecucion durante fase estable (Edge visual + Edge movimiento -> Fog SQLite).",
        },
        {
            "id": "EV-16",
            "ejercicio": "Ejercicio 4",
            "archivo": "evidencias/pruebas_pc/ej4_tablero_recuperado.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Captura real en Chrome headless tras recuperacion del corte real (~31 s) y prueba de deduplicacion por UUID en SQLite.",
        },
        {
            "id": "EV-17",
            "ejercicio": "Ejercicio 4",
            "archivo": "evidencias/pruebas_pc/ej4_latencia_y_recuperacion.png y ej4_topologia_edge_fog.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Topologia implementada en PC y medicion real de latencia envio->ACK y drenado automatico de colas Edge.",
        },
        {
            "id": "EV-18",
            "ejercicio": "Ejercicios 1-4",
            "archivo": "evidencias/capturas_consola/captura_ejecucion_ej1.png y captura_ejecucion_ej2_ej3_ej4.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Capturas de consola con salidas reales de ejecucion verificada en esta computadora.",
        },
        # Fase 3: Plataforma Web Integral
        {
            "id": "EV-22",
            "ejercicio": "Fase 3 - Web (Panel, Ej. 1 y 2)",
            "archivo": "evidencias/pruebas_pc/fase3_panel_principal.png, fase3_ej1_opencv.png y fase3_ej2_tensorflow.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Capturas reales en Chrome de la plataforma SEMANA 16 - AI VISION & TINYML LAB (KPIs, OpenCV interactivo y clasificador TFLite INT8 en vivo).",
        },
        {
            "id": "EV-23",
            "ejercicio": "Fase 3 - Web (Ej. 3 Simulador 3D)",
            "archivo": "evidencias/pruebas_pc/fase3_ej3_tinyml.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Simulador 3D fisico en vivo sincronizado con senales X/Y/Z, prueba automatica de 12 ventanas y aviso de Arduino fisico no conectado.",
        },
        {
            "id": "EV-24",
            "ejercicio": "Fase 3 - Web (Ej. 4 Animacion)",
            "archivo": "evidencias/pruebas_pc/fase3_ej4_edge_fog.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Animacion en tiempo real del flujo Edge -> Escudo UUID Fog -> SQLite, colas locales ante cortes de 30 s, ACK y tablero en vivo.",
        },
        {
            "id": "EV-25",
            "ejercicio": "Fase 3 - Web (Pruebas y Entregables)",
            "archivo": "evidencias/pruebas_pc/fase3_centro_pruebas.png y fase3_entregables.png",
            "clasificacion": "Prueba ejecutada en computadora",
            "descripcion": "Centro de Pruebas con exporte CSV/JSON, auditoria de archivos y 10 entregables descargables verificados via Selenium (0 errores JS).",
        },
        # Prueba fisica pendiente
        {
            "id": "EV-19",
            "ejercicio": "Ejercicio 1 y 2",
            "archivo": "docs/GUIA_SUSTITUCION_IMAGENES_REALES.md",
            "clasificacion": "Prueba física pendiente",
            "descripcion": "Captura de 12 escenas reales y 4 sesiones de fotografias reales de tarjetas fisicas en el laboratorio.",
        },
        {
            "id": "EV-20",
            "ejercicio": "Ejercicio 3",
            "archivo": "ejercicio3_tinyml/movimiento.ino y salidas/requisitos_compilacion_arduino.md",
            "clasificacion": "Prueba física pendiente",
            "descripcion": "Compilacion real, lectura de RAM/Flash real e inferencia fisica con sensor BMI270 en placa Arduino Nano 33 BLE Sense Rev2.",
        },
        {
            "id": "EV-21",
            "ejercicio": "Ejercicio 4",
            "archivo": "Integracion serial desde Arduino fisico al Nodo Edge de Movimiento",
            "clasificacion": "Prueba física pendiente",
            "descripcion": "Reemplazo del emulador de ventanas CSV por lectura serial USB real desde la placa Arduino Nano 33 BLE Sense Rev2.",
        },
    ]

    csv_path = EVID_DIR / "registro_evidencias.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Registro Clasificado de Evidencias (Fases 2 y 3 – Sin Hardware Físico)",
        "",
        "| ID | Ejercicio | Archivo / Artefacto | Clasificación | Descripción |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(f"| {r['id']} | {r['ejercicio']} | `{r['archivo']}` | **{r['clasificacion']}** | {r['descripcion']} |")

    (EVID_DIR / "registro_evidencias.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    create_synthetic_samples_montage()
    capture_real_executions()
    write_evidence_registry()
    print("[Evidencias] Generadas muestras, capturas reales de consola y registro_evidencias.csv/.md")
