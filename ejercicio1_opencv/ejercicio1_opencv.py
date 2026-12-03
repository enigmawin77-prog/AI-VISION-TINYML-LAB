"""
Ejercicio 1 - Inspeccion visual de puestos con OpenCV (Fase 2 - Datos Sinteticos).
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

Compara dos configuraciones de preprocesamiento sobre las 12 escenas sinteticas
(48 estados totales de P01 a P04):
  - Configuracion A (Baseline): ROI fija sin rectificacion ni normalizacion luminica.
  - Configuracion B (Avanzada): Rectificacion de perspectiva por homografia +
    balance Gray-World + CLAHE en LAB + filtro bilateral + segmentacion por contorno.

Nota de trazabilidad: Todas las imagenes de entrada son DATOS SINTETICOS generados
por computadora (no fotografias reales de laboratorio).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datos" / "ej1_escenas_prueba"
OUT_DIR = Path(__file__).resolve().parent / "salidas"
ANNOTATED_DIR = OUT_DIR / "escenas_rotuladas"
EVID_PC_DIR = BASE_DIR / "evidencias" / "pruebas_pc"

STATIONS = ("P01", "P02", "P03", "P04")
VALID_STATES = ("LIBRE", "OCUPADO", "MANTENIMIENTO", "SIN_SENAL")

STATE_COLORS_BGR = {
    "LIBRE": (60, 175, 60),
    "OCUPADO": (50, 50, 220),
    "MANTENIMIENTO": (30, 195, 235),
    "SIN_SENAL": (128, 128, 128),
}

# Coordenadas normalizadas (x0, y0, x1, y1) dentro del tablero canonico 1000x560
CANONICAL_W, CANONICAL_H = 1000, 560
CANONICAL_SLOT_BOXES: Dict[str, Tuple[int, int, int, int]] = {
    "P01": (65, 56, 435, 256),
    "P02": (565, 56, 935, 256),
    "P03": (65, 320, 435, 520),
    "P04": (565, 320, 935, 520),
}

# En la escena 1280x720 frontal estandar, la Config A usa ROIs fijas estrechas sobre el soporte nominal
FIXED_SCENE_SLOT_BOXES: Dict[str, Tuple[int, int, int, int]] = {
    "P01": (140 + 250 - 115, 60 + 157 - 75, 140 + 250 + 115, 60 + 157 + 75),
    "P02": (140 + 750 - 115, 60 + 157 - 75, 140 + 750 + 115, 60 + 157 + 75),
    "P03": (140 + 250 - 115, 60 + 420 - 75, 140 + 250 + 115, 60 + 420 + 75),
    "P04": (140 + 750 - 115, 60 + 420 - 75, 140 + 750 + 115, 60 + 420 + 75),
}


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Ordena 4 vertices como [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_board_and_rectify(scene_bgr: np.ndarray) -> Tuple[np.ndarray, bool, Optional[np.ndarray]]:
    """
    Detecta el marco exterior del tablero de puestos y aplica transformacion de
    perspectiva hacia el plano canonico (1000x560).
    """
    h, w = scene_bgr.shape[:2]
    # Ignorar la franja inferior de etiqueta sintetica (ultimos 38 px)
    work = scene_bgr[: h - 38, :].copy()
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (5, 5), 0)

    min_area = 0.25 * (w * (h - 38))
    best_quad: Optional[np.ndarray] = None

    # Probar detector de bordes Canny cerrado y umbral binario del marco oscuro
    edges = cv2.Canny(blur, 30, 110)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    dark_frame = (clahe < 75).astype(np.uint8) * 255
    dark_frame = cv2.morphologyEx(dark_frame, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=1)

    for candidate_mask in (edges, dark_frame):
        contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for cnt in contours[:10]:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.04, 0.05, 0.06):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    best_quad = order_quad_points(approx.reshape(4, 2).astype(np.float32))
                    break
            if best_quad is not None:
                break
        if best_quad is not None:
            break

    if best_quad is None:
        # Respaldo: recorte nominal frontal si no se halla cuadrilatero
        fallback = scene_bgr[60 : 60 + CANONICAL_H, 140 : 140 + CANONICAL_W]
        if fallback.shape[:2] != (CANONICAL_H, CANONICAL_W):
            fallback = cv2.resize(fallback, (CANONICAL_W, CANONICAL_H))
        return fallback, False, None

    dst = np.float32([
        [0, 0],
        [CANONICAL_W - 1, 0],
        [CANONICAL_W - 1, CANONICAL_H - 1],
        [0, CANONICAL_H - 1],
    ])
    M = cv2.getPerspectiveTransform(best_quad, dst)
    rectified = cv2.warpPerspective(scene_bgr, M, (CANONICAL_W, CANONICAL_H), flags=cv2.INTER_LINEAR)
    return rectified, True, best_quad


def apply_gray_world_and_clahe(bgr: np.ndarray) -> np.ndarray:
    """Normaliza temperatura de color (Gray-World) y luminancia local (CLAHE en LAB)."""
    img_f = bgr.astype(np.float32)
    channel_means = np.mean(img_f, axis=(0, 1)) + 1e-6
    gray_mean = float(np.mean(channel_means))
    scales = np.clip(gray_mean / channel_means, 0.65, 1.45)
    balanced = np.clip(img_f * scales.reshape(1, 1, 3), 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    lab_eq = cv2.merge([l_eq, a_ch, b_ch])
    norm_bgr = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    return cv2.bilateralFilter(norm_bgr, d=7, sigmaColor=45, sigmaSpace=45)


def classify_roi_config_a(roi_bgr: np.ndarray) -> Tuple[str, dict]:
    """
    Configuracion A (Baseline):
    - Sin rectificacion de perspectiva ni balance de blancos.
    - Suavizado Gaussiano (5,5) + conteo de pixeles en rangos HSV fijos.
    """
    blurred = cv2.GaussianBlur(roi_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Rangos HSV rigidos de linea base
    mask_green = cv2.inRange(hsv, np.array([38, 65, 55]), np.array([85, 255, 255]))
    mask_yellow = cv2.inRange(hsv, np.array([18, 80, 75]), np.array([35, 255, 255]))
    mask_red_1 = cv2.inRange(hsv, np.array([0, 80, 60]), np.array([10, 255, 255]))
    mask_red_2 = cv2.inRange(hsv, np.array([168, 80, 60]), np.array([180, 255, 255]))
    mask_red = cv2.bitwise_or(mask_red_1, mask_red_2)

    total_px = float(roi_bgr.shape[0] * roi_bgr.shape[1])
    ratios = {
        "LIBRE": int(cv2.countNonZero(mask_green)) / total_px,
        "MANTENIMIENTO": int(cv2.countNonZero(mask_yellow)) / total_px,
        "OCUPADO": int(cv2.countNonZero(mask_red)) / total_px,
    }
    best_cls = max(ratios, key=ratios.get)
    best_ratio = ratios[best_cls]

    if best_ratio < 0.25:
        return "SIN_SENAL", {"max_ratio": round(best_ratio, 4), "ratios": ratios}
    return best_cls, {"max_ratio": round(best_ratio, 4), "ratios": ratios}


def classify_roi_config_b(roi_norm_bgr: np.ndarray) -> Tuple[str, dict]:
    """
    Configuracion B (Avanzada):
    - Opera sobre ROI rectificada, balanceada (Gray-World + CLAHE) y filtrada.
    - Segmenta tarjeta por saturacion + morfologia + area minima de contorno.
    - Clasifica color usando mediana robusta en HSV y espacio CIE LAB (a*, b*)
      sobre los pixeles cromaticos de la tarjeta detectada.
    """
    hsv = cv2.cvtColor(roi_norm_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_norm_bgr, cv2.COLOR_BGR2LAB)

    # Mascara de alta cromaticidad (tarjetas vs fondo neutro del puesto)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    sat_mask = ((s_ch >= 42) & (v_ch >= 35)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    clean_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_px = float(roi_norm_bgr.shape[0] * roi_norm_bgr.shape[1])

    if not contours:
        return "SIN_SENAL", {"card_area_ratio": 0.0}

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    area_ratio = area / total_px

    if area_ratio < 0.10:
        return "SIN_SENAL", {"card_area_ratio": round(area_ratio, 4)}

    # Construir mascara rellena de la tarjeta y erosionar levemente para evitar bordes
    card_mask = np.zeros(clean_mask.shape, dtype=np.uint8)
    cv2.drawContours(card_mask, [largest], -1, 255, thickness=-1)
    inner_mask = cv2.erode(card_mask, np.ones((5, 5), np.uint8), iterations=1)
    if cv2.countNonZero(inner_mask) < 150:
        inner_mask = card_mask

    # Filtrar solo pixeles suficientemente saturados dentro de la tarjeta (excluye texto blanco/negro)
    chroma_mask = (inner_mask > 0) & (s_ch >= 45)
    if int(np.sum(chroma_mask)) < 80:
        return "SIN_SENAL", {"card_area_ratio": round(area_ratio, 4)}

    h_vals = hsv[:, :, 0][chroma_mask]
    a_vals = lab[:, :, 1][chroma_mask].astype(np.float32) - 128.0  # >0 rojo, <0 verde
    b_vals = lab[:, :, 2][chroma_mask].astype(np.float32) - 128.0  # >0 amarillo

    med_h = float(np.median(h_vals))
    med_a = float(np.median(a_vals))
    med_b = float(np.median(b_vals))

    # Regla conjunta LAB + HSV resistente a cambios de exposicion y temperatura
    if med_a < -14.0 and 33.0 <= med_h <= 92.0:
        pred = "LIBRE"
    elif med_a > 18.0 and (med_h <= 14.0 or med_h >= 162.0):
        pred = "OCUPADO"
    elif med_b > 22.0 and 12.0 < med_h < 38.0:
        pred = "MANTENIMIENTO"
    else:
        # Desempate por distancia al eje cromatico dominante en LAB
        if med_a <= -8.0:
            pred = "LIBRE"
        elif med_a >= 16.0 and med_a > 0.65 * med_b:
            pred = "OCUPADO"
        elif med_b >= 15.0:
            pred = "MANTENIMIENTO"
        else:
            pred = "SIN_SENAL"

    return pred, {
        "card_area_ratio": round(area_ratio, 4),
        "med_h": round(med_h, 1),
        "med_a": round(med_a, 1),
        "med_b": round(med_b, 1),
    }


def count_states(preds: Dict[str, str]) -> Dict[str, int]:
    counts = {st: 0 for st in VALID_STATES}
    for st in preds.values():
        counts[st] = counts.get(st, 0) + 1
    return counts


def annotate_scene(
    rectified_bgr: np.ndarray,
    scene_id: str,
    category: str,
    expected: Dict[str, str],
    preds_a: Dict[str, str],
    preds_b: Dict[str, str],
    rectified_ok: bool,
) -> np.ndarray:
    """Dibuja recuadros P01..P04, estado detectado vs esperado y totales en el tablero."""
    vis = rectified_bgr.copy()
    # Agregar barra superior con totales por estado (Config B)
    banner_h = 74
    canvas = np.zeros((CANONICAL_H + banner_h, CANONICAL_W, 3), dtype=np.uint8)
    canvas[:banner_h, :] = (24, 30, 38)
    canvas[banner_h:, :] = vis

    counts_b = count_states(preds_b)
    ok_b = sum(1 for p in STATIONS if preds_b[p] == expected[p])
    ok_a = sum(1 for p in STATIONS if preds_a[p] == expected[p])

    cv2.putText(
        canvas,
        f"EJERCICIO 1 (DATO SINTETICO) | {scene_id} [{category.upper()}] | Rectif: {'SI' if rectified_ok else 'NO'}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 242, 248),
        1,
        cv2.LINE_AA,
    )
    summary_txt = (
        f"Totales Config B -> LIBRE:{counts_b['LIBRE']} | OCUPADO:{counts_b['OCUPADO']} | "
        f"MANTEN:{counts_b['MANTENIMIENTO']} | SIN_SENAL:{counts_b['SIN_SENAL']}   "
        f"[Aciertos A:{ok_a}/4 | B:{ok_b}/4]"
    )
    cv2.putText(
        canvas,
        summary_txt,
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (135, 220, 255),
        1,
        cv2.LINE_AA,
    )

    for pid, (x0, y0, x1, y1) in CANONICAL_SLOT_BOXES.items():
        pb = preds_b[pid]
        pa = preds_a[pid]
        exp = expected[pid]
        color = STATE_COLORS_BGR[pb]
        match_b = pb == exp
        box_y0, box_y1 = y0 + banner_h, y1 + banner_h
        cv2.rectangle(canvas, (x0, box_y0), (x1, box_y1), color, thickness=3)

        tag = f"{pid}: B={pb} ({'OK' if match_b else 'ERR'}) | A={pa} | Ref={exp}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        tag_x0 = min(x0, CANONICAL_W - tw - 14)
        cv2.rectangle(canvas, (tag_x0, box_y0 - 22), (tag_x0 + tw + 10, box_y0), color, thickness=-1)
        txt_col = (20, 20, 20) if pb == "MANTENIMIENTO" else (255, 255, 255)
        cv2.putText(
            canvas,
            tag,
            (tag_x0 + 5, box_y0 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            txt_col,
            1,
            cv2.LINE_AA,
        )
    return canvas


def run_exercise_1() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    EVID_PC_DIR.mkdir(parents=True, exist_ok=True)

    ref_csv = DATA_DIR / "etiquetas_referencia_ej1.csv"
    with ref_csv.open("r", encoding="utf-8") as f:
        scenes = list(csv.DictReader(f))

    detail_rows: List[dict] = []
    scene_summary_rows: List[dict] = []
    correct_a_total = 0
    correct_b_total = 0
    total_states = 0

    cat_stats = {
        "frontal": {"total": 0, "a": 0, "b": 0},
        "oblicua": {"total": 0, "a": 0, "b": 0},
        "iluminacion": {"total": 0, "a": 0, "b": 0},
    }

    representative_to_copy = {"frontal_03.png", "oblicua_02.png", "iluminacion_02.png", "iluminacion_03.png"}

    for row in scenes:
        fname = row["archivo"]
        scene_id = fname.replace(".png", "")
        category = row["categoria"]
        img_path = DATA_DIR / fname
        scene_bgr = cv2.imread(str(img_path))
        if scene_bgr is None:
            raise FileNotFoundError(f"No se pudo leer {img_path}")

        expected = {pid: row[f"{pid}_esperado"] for pid in STATIONS}

        # Config A: ROI fija directa sobre la escena sin rectificar ni equilibrar
        preds_a: Dict[str, str] = {}
        info_a: Dict[str, dict] = {}
        for pid, (x0, y0, x1, y1) in FIXED_SCENE_SLOT_BOXES.items():
            roi_a = scene_bgr[y0:y1, x0:x1]
            pred_a, meta_a = classify_roi_config_a(roi_a)
            preds_a[pid] = pred_a
            info_a[pid] = meta_a

        # Config B: rectificacion geometrica + Gray-World + CLAHE + bilateral + contorno
        rectified_bgr, rect_ok, _ = detect_board_and_rectify(scene_bgr)
        norm_board = apply_gray_world_and_clahe(rectified_bgr)
        preds_b: Dict[str, str] = {}
        info_b: Dict[str, dict] = {}
        for pid, (x0, y0, x1, y1) in CANONICAL_SLOT_BOXES.items():
            roi_b = norm_board[y0:y1, x0:x1]
            pred_b, meta_b = classify_roi_config_b(roi_b)
            preds_b[pid] = pred_b
            info_b[pid] = meta_b

        scene_ok_a = 0
        scene_ok_b = 0
        for pid in STATIONS:
            exp = expected[pid]
            pa = preds_a[pid]
            pb = preds_b[pid]
            hit_a = int(pa == exp)
            hit_b = int(pb == exp)
            correct_a_total += hit_a
            correct_b_total += hit_b
            scene_ok_a += hit_a
            scene_ok_b += hit_b
            total_states += 1

            cat_stats[category]["total"] += 1
            cat_stats[category]["a"] += hit_a
            cat_stats[category]["b"] += hit_b

            detail_rows.append({
                "archivo": fname,
                "categoria": category,
                "puesto": pid,
                "estado_esperado": exp,
                "detectado_config_a": pa,
                "acierto_config_a": hit_a,
                "detectado_config_b": pb,
                "acierto_config_b": hit_b,
                "rectificacion_tablero": rect_ok,
                "detalle_a": json.dumps(info_a[pid], ensure_ascii=False),
                "detalle_b": json.dumps(info_b[pid], ensure_ascii=False),
                "tipo_dato": "SINTETICO_PC",
            })

        counts_b = count_states(preds_b)
        scene_summary_rows.append({
            "archivo": fname,
            "categoria": category,
            "rectificacion_ok": rect_ok,
            "aciertos_config_a_de_4": scene_ok_a,
            "aciertos_config_b_de_4": scene_ok_b,
            "total_libre_b": counts_b["LIBRE"],
            "total_ocupado_b": counts_b["OCUPADO"],
            "total_mantenimiento_b": counts_b["MANTENIMIENTO"],
            "total_sin_senal_b": counts_b["SIN_SENAL"],
        })

        annotated = annotate_scene(rectified_bgr, scene_id, category, expected, preds_a, preds_b, rect_ok)
        ann_path = ANNOTATED_DIR / f"rotulada_{fname}"
        cv2.imwrite(str(ann_path), annotated)
        if fname in representative_to_copy:
            cv2.imwrite(str(EVID_PC_DIR / f"ej1_rotulada_{fname}"), annotated)

    acc_a = 100.0 * correct_a_total / total_states
    acc_b = 100.0 * correct_b_total / total_states

    # Guardar detalle de 48 estados
    with (OUT_DIR / "detalle_48_estados_ej1.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    # Guardar resumen por escena
    with (OUT_DIR / "resumen_escenas_ej1.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(scene_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scene_summary_rows)

    # Guardar comparacion de configuraciones
    comp_rows = [
        {
            "configuracion": "Configuracion A (Baseline: ROI fija + HSV bruto)",
            "estados_evaluados": total_states,
            "aciertos_totales": correct_a_total,
            "porcentaje_aciertos": round(acc_a, 2),
            "aciertos_frontales_16": cat_stats["frontal"]["a"],
            "aciertos_oblicuas_16": cat_stats["oblicua"]["a"],
            "aciertos_iluminacion_16": cat_stats["iluminacion"]["a"],
        },
        {
            "configuracion": "Configuracion B (Propuesta: Homografia + Gray-World + CLAHE + LAB)",
            "estados_evaluados": total_states,
            "aciertos_totales": correct_b_total,
            "porcentaje_aciertos": round(acc_b, 2),
            "aciertos_frontales_16": cat_stats["frontal"]["b"],
            "aciertos_oblicuas_16": cat_stats["oblicua"]["b"],
            "aciertos_iluminacion_16": cat_stats["iluminacion"]["b"],
        },
    ]
    with (OUT_DIR / "comparacion_configuraciones_ej1.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    # Grafico comparativo para evidencias
    categories_lbl = ["Total (48 estados)", "Frontales (16)", "Oblicuas (16)", "Iluminacion (16)"]
    vals_a = [
        acc_a,
        100.0 * cat_stats["frontal"]["a"] / 16,
        100.0 * cat_stats["oblicua"]["a"] / 16,
        100.0 * cat_stats["iluminacion"]["a"] / 16,
    ]
    vals_b = [
        acc_b,
        100.0 * cat_stats["frontal"]["b"] / 16,
        100.0 * cat_stats["oblicua"]["b"] / 16,
        100.0 * cat_stats["iluminacion"]["b"] / 16,
    ]
    x = np.arange(len(categories_lbl))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - width / 2, vals_a, width, label="Config. A (Baseline)", color="#d97757")
    b2 = ax.bar(x + width / 2, vals_b, width, label="Config. B (Homografia + CLAHE + LAB)", color="#2b8a6e")
    ax.set_ylabel("Porcentaje de aciertos (%)")
    ax.set_title("Ejercicio 1 (Datos Sinteticos PC): Comparacion Configuracion A vs B (48 estados)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories_lbl)
    ax.set_ylim(0, 122)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, frameon=True)
    for rect in list(b1) + list(b2):
        h_val = rect.get_height()
        ax.annotate(
            f"{h_val:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h_val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(EVID_PC_DIR / "ej1_comparacion_configuraciones.png", dpi=160)
    plt.close(fig)

    # Lamina visual de 2 casos dificiles: oblicua_01 (perspectiva) e iluminacion_01 (baja luz + sombra)
    difficult_ids = ["oblicua_01.png", "iluminacion_01.png"]
    fig_d, axes_d = plt.subplots(2, 2, figsize=(12, 6.8))
    for r_idx, d_name in enumerate(difficult_ids):
        raw_img = cv2.cvtColor(cv2.imread(str(DATA_DIR / d_name)), cv2.COLOR_BGR2RGB)
        ann_img = cv2.cvtColor(cv2.imread(str(ANNOTATED_DIR / f"rotulada_{d_name}")), cv2.COLOR_BGR2RGB)
        axes_d[r_idx, 0].imshow(raw_img)
        axes_d[r_idx, 0].set_title(f"Entrada sintetica original: {d_name}")
        axes_d[r_idx, 0].axis("off")
        axes_d[r_idx, 1].imshow(ann_img)
        axes_d[r_idx, 1].set_title(f"Salida rectificada y normalizada (Config B): {d_name}")
        axes_d[r_idx, 1].axis("off")
    fig_d.suptitle("Ejercicio 1: Analisis visual de dos casos dificiles (Datos Sinteticos PC)", fontsize=12)
    fig_d.tight_layout()
    fig_d.savefig(EVID_PC_DIR / "ej1_casos_dificiles.png", dpi=160)
    plt.close(fig_d)

    env_info = {
        "python_version": sys.version.split()[0],
        "opencv_version": cv2.__version__,
        "platform": platform.platform(),
        "total_states": total_states,
        "correct_a": correct_a_total,
        "accuracy_a_pct": round(acc_a, 2),
        "correct_b": correct_b_total,
        "accuracy_b_pct": round(acc_b, 2),
        "category_breakdown": cat_stats,
        "errors_a": [r for r in detail_rows if r["acierto_config_a"] == 0],
        "errors_b": [r for r in detail_rows if r["acierto_config_b"] == 0],
    }
    with (OUT_DIR / "resumen_ej1.json").open("w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)

    print("=== EJERCICIO 1: INSPECCION VISUAL CON OPENCV (DATOS SINTETICOS) ===")
    print(f"Python: {env_info['python_version']} | OpenCV: {env_info['opencv_version']}")
    print(f"Configuracion A (Baseline): {correct_a_total}/{total_states} ({acc_a:.2f}%)")
    print(f"Configuracion B (Avanzada): {correct_b_total}/{total_states} ({acc_b:.2f}%)")
    print("Desglose por categoria:")
    for cat, st in cat_stats.items():
        print(f"  - {cat:12s}: Config A = {st['a']}/{st['total']} | Config B = {st['b']}/{st['total']}")
    if env_info["errors_a"]:
        print(f"Errores Config A ({len(env_info['errors_a'])} casos):")
        for e in env_info["errors_a"][:8]:
            print(f"  * {e['archivo']} [{e['puesto']}]: esperado={e['estado_esperado']}, det_A={e['detectado_config_a']}")
    if env_info["errors_b"]:
        print(f"Errores Config B ({len(env_info['errors_b'])} casos):")
        for e in env_info["errors_b"]:
            print(f"  * {e['archivo']} [{e['puesto']}]: esperado={e['estado_esperado']}, det_B={e['detectado_config_b']}")
    print(f"Escenas rotuladas guardadas en: {ANNOTATED_DIR}")
    return env_info


def show_annotated_scenes() -> None:
    """Muestra en pantalla las 12 escenas rotuladas con OpenCV (tecla = siguiente, ESC/q = salir)."""
    files = sorted(ANNOTATED_DIR.glob("rotulada_*.png"))
    if not files:
        print("No hay escenas rotuladas para mostrar.")
        return
    print(f"\nMostrando {len(files)} escenas rotuladas en ventana OpenCV (pulse cualquier tecla para avanzar, ESC/q para salir)...")
    win_name = "Ejercicio 1 OpenCV - Escenas Rotuladas (Tecla=Siguiente, ESC=Salir)"
    for idx, p in enumerate(files, start=1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        disp = img.copy()
        cv2.putText(
            disp,
            f"[{idx}/{len(files)}] Pulse una tecla para siguiente | ESC para cerrar",
            (16, disp.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(win_name, disp)
        key = cv2.waitKey(0) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ejercicio 1 - Inspeccion visual con OpenCV")
    parser.add_argument("--ver", action="store_true", help="Abre ventana interactiva con las 12 escenas rotuladas")
    args = parser.parse_args()
    run_exercise_1()
    if args.ver:
        show_annotated_scenes()
