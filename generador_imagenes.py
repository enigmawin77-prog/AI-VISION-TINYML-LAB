"""
Generador automatico de imagenes sinteticas para la Fase 2 (sin hardware fisico).
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

IMPORTANTE:
Todas las imagenes generadas por este script son DATOS SINTETICOS creados por
computadora con fines de demostracion y entrenamiento inicial. NO corresponden
a fotografias reales tomadas en un laboratorio fisico.
"""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
EJ1_DIR = BASE_DIR / "datos" / "ej1_escenas_prueba"
EJ2_DIR = BASE_DIR / "datos" / "ej2_recortes_tarjetas"

CLASSES = ("LIBRE", "OCUPADO", "MANTENIMIENTO")

# Colores base en BGR con variaciones realistas por clase
CLASS_BGR_PALETTES: Dict[str, List[Tuple[int, int, int]]] = {
    "LIBRE": [
        (68, 178, 52),    # Verde intenso
        (82, 165, 64),    # Verde medio
        (55, 152, 45),    # Verde oscuro
        (95, 190, 78),    # Verde claro
    ],
    "OCUPADO": [
        (52, 54, 212),    # Rojo vivo
        (45, 42, 188),    # Rojo carmesi
        (66, 68, 224),    # Rojo coral oscuro
        (40, 48, 172),    # Rojo mate
    ],
    "MANTENIMIENTO": [
        (38, 206, 232),   # Amarillo estandar
        (50, 216, 240),   # Amarillo brillante
        (32, 185, 218),   # Amarillo ocre claro
        (64, 222, 242),   # Amarillo pastel intenso
    ],
}

CARD_TEXT_MAP = {
    "LIBRE": "LIBRE",
    "OCUPADO": "OCUPADO",
    "MANTENIMIENTO": "MANTEN.",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_textured_background(
    width: int,
    height: int,
    bg_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Genera fondos sinteticos realistas (pared, metal, madera, mesa)."""
    y_grad = np.linspace(-10, 10, height, dtype=np.float32)[:, None]
    x_grad = np.linspace(-8, 8, width, dtype=np.float32)[None, :]

    if bg_type == "pared_clara":
        base = np.array([216, 220, 222], dtype=np.float32)
        img = np.ones((height, width, 3), dtype=np.float32) * base
        img += y_grad[..., None] * 0.7 + x_grad[..., None] * 0.4
        noise = rng.normal(0, 4.5, (height, width, 3)).astype(np.float32)
        img += noise
    elif bg_type == "metal_cepillado":
        base = np.array([158, 154, 148], dtype=np.float32)
        img = np.ones((height, width, 3), dtype=np.float32) * base
        streak = rng.normal(0, 6.0, (height, 1, 1)).astype(np.float32)
        img += np.repeat(streak, width, axis=1)
        img += rng.normal(0, 2.5, (height, width, 3)).astype(np.float32)
    elif bg_type == "madera_clara":
        base = np.array([128, 168, 202], dtype=np.float32)
        img = np.ones((height, width, 3), dtype=np.float32) * base
        yy = np.linspace(0, 18 * math.pi, height, dtype=np.float32)[:, None]
        grain = 9.0 * np.sin(yy + rng.uniform(0, 3.14)) + 4.0 * np.sin(2.7 * yy)
        img += grain[..., None]
        img += rng.normal(0, 3.5, (height, width, 3)).astype(np.float32)
    elif bg_type == "mesa_oscura":
        base = np.array([76, 74, 70], dtype=np.float32)
        img = np.ones((height, width, 3), dtype=np.float32) * base
        speck = rng.normal(0, 6.5, (height, width, 1)).astype(np.float32)
        img += speck
    else:  # tablero_beige
        base = np.array([186, 202, 214], dtype=np.float32)
        img = np.ones((height, width, 3), dtype=np.float32) * base
        img += y_grad[..., None] * 0.6
        img += rng.normal(0, 4.0, (height, width, 3)).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def create_card_sprite(
    card_class: str,
    card_w: int,
    card_h: int,
    rng: np.random.Generator,
    include_label_text: bool = True,
) -> np.ndarray:
    """Crea una tarjeta sintetica realista con textura de papel/plastico y marco."""
    palette = CLASS_BGR_PALETTES[card_class]
    base_bgr = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32)
    # Pequena variacion organica en el pigmento
    base_bgr += rng.uniform(-10, 10, size=3).astype(np.float32)
    base_bgr = np.clip(base_bgr, 15, 245)

    card = np.ones((card_h, card_w, 3), dtype=np.float32) * base_bgr
    # Gradiente sutil de iluminacion sobre la tarjeta
    gy = np.linspace(1.06, 0.93, card_h, dtype=np.float32)[:, None, None]
    gx = np.linspace(0.96, 1.04, card_w, dtype=np.float32)[None, :, None]
    card = card * gy * gx
    # Textura de fibra de papel/cartulina
    card += rng.normal(0, 4.0, (card_h, card_w, 3)).astype(np.float32)
    card_u8 = np.clip(card, 0, 255).astype(np.uint8)

    # Borde blanco/gris fino de tarjeta plastificada
    border_t = max(2, min(card_w, card_h) // 30)
    cv2.rectangle(
        card_u8,
        (border_t, border_t),
        (card_w - border_t - 1, card_h - border_t - 1),
        (242, 242, 242),
        thickness=max(1, border_t // 2),
    )

    # Banda superior sutil y texto minimo realista (simulando tarjeta impresa)
    if include_label_text:
        band_h = max(14, int(card_h * 0.22))
        overlay = card_u8.copy()
        cv2.rectangle(
            overlay,
            (border_t * 2, border_t * 2),
            (card_w - border_t * 2, band_h + border_t),
            (250, 250, 250),
            thickness=-1,
        )
        cv2.addWeighted(overlay, 0.22, card_u8, 0.78, 0, card_u8)

        label = CARD_TEXT_MAP[card_class]
        font_scale = max(0.32, min(card_w, card_h) / 170.0)
        thickness = 1 if card_w < 130 else 2
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        tx = max(4, (card_w - text_size[0]) // 2)
        ty = max(text_size[1] + 4, int(card_h * 0.56))
        text_color = (35, 35, 35) if card_class == "MANTENIMIENTO" else (248, 248, 248)
        cv2.putText(
            card_u8,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )
        # Linea decorativa inferior tipo ficha tecnica de puesto
        line_y = int(card_h * 0.75)
        cv2.line(
            card_u8,
            (int(card_w * 0.18), line_y),
            (int(card_w * 0.82), line_y),
            text_color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return card_u8


def apply_shadow_and_lighting(
    img: np.ndarray,
    brightness_delta: float,
    contrast_alpha: float,
    shadow_strength: float,
    color_temp_bgr: Tuple[float, float, float],
    glare_strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Aplica variaciones de brillo, contraste, temperatura de color, sombras y reflejos."""
    out = img.astype(np.float32)

    # Brillo y contraste
    out = out * contrast_alpha + brightness_delta

    # Temperatura de color (ej. tungsteno calido o fluorescente frio)
    temp = np.array(color_temp_bgr, dtype=np.float32).reshape(1, 1, 3)
    out = out * temp

    h, w = out.shape[:2]

    # Sombra direccional / poligonal
    if shadow_strength > 0.01:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        angle = rng.uniform(0, 2 * math.pi)
        proj = (xx / max(1, w) - 0.5) * math.cos(angle) + (yy / max(1, h) - 0.5) * math.sin(angle)
        offset = rng.uniform(-0.15, 0.15)
        mask = 1.0 / (1.0 + np.exp(-9.0 * (proj - offset)))  # transicion suave [0..1]
        shadow_map = 1.0 - shadow_strength * mask
        out = out * shadow_map[..., None]

    # Reflejo especular / deslumbramiento localizado
    if glare_strength > 0.01:
        cx = rng.uniform(0.25 * w, 0.75 * w)
        cy = rng.uniform(0.20 * h, 0.80 * h)
        sigma = rng.uniform(0.18, 0.35) * max(w, h)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        glare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        out += glare[..., None] * (glare_strength * 140.0)

    # Ruido sensor simulado leve
    out += rng.normal(0, 2.2, out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def warp_card_onto_canvas(
    canvas: np.ndarray,
    card: np.ndarray,
    center_xy: Tuple[int, int],
    scale: float,
    angle_deg: float,
    perspective_strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Coloca una tarjeta con rotacion, escala, perspectiva y sombra proyectada."""
    ch, cw = canvas.shape[:2]
    kh, kw = card.shape[:2]
    tw = max(16, int(kw * scale))
    th = max(16, int(kh * scale))
    resized = cv2.resize(card, (tw, th), interpolation=cv2.INTER_AREA)

    # Crear mascara solida de la tarjeta para composicion limpia
    src_pts = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    cx, cy = float(center_xy[0]), float(center_xy[1])

    # Rotacion en torno al centro
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    half_w, half_h = tw / 2.0, th / 2.0
    local_corners = np.array(
        [[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]],
        dtype=np.float32,
    )
    rot_mat = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    dst_pts = local_corners @ rot_mat.T + np.array([cx, cy], dtype=np.float32)

    # Perturbacion perspectiva de las 4 esquinas
    if perspective_strength > 0.0:
        jitter_x = rng.uniform(-perspective_strength * tw, perspective_strength * tw, size=(4, 1))
        jitter_y = rng.uniform(-perspective_strength * th, perspective_strength * th, size=(4, 1))
        dst_pts += np.hstack([jitter_x, jitter_y]).astype(np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_card = cv2.warpPerspective(resized, M, (cw, ch), flags=cv2.INTER_LINEAR)

    card_mask_src = np.ones((th, tw), dtype=np.uint8) * 255
    warped_mask = cv2.warpPerspective(card_mask_src, M, (cw, ch), flags=cv2.INTER_NEAREST)

    # Sombra de contacto sutil detras de la tarjeta
    shadow_offset_pts = dst_pts + np.array([4.0, 5.0], dtype=np.float32)
    M_sh = cv2.getPerspectiveTransform(src_pts, shadow_offset_pts)
    sh_mask = cv2.warpPerspective(card_mask_src, M_sh, (cw, ch), flags=cv2.INTER_LINEAR)
    sh_blur = cv2.GaussianBlur(sh_mask, (9, 9), 0).astype(np.float32) / 255.0

    out = canvas.astype(np.float32)
    out *= (1.0 - 0.30 * sh_blur[..., None])

    alpha = cv2.GaussianBlur(warped_mask, (3, 3), 0).astype(np.float32)[..., None] / 255.0
    out = out * (1.0 - alpha) + warped_card.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_ej1_scenes(seed: int = 202616) -> List[dict]:
    """
    Genera 12 escenas sinteticas de prueba para el Ejercicio 1:
    - 4 frontales
    - 4 oblicuas
    - 4 con cambios de iluminacion
    En al menos 2 escenas falta una tarjeta ('SIN_SENAL').
    """
    EJ1_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Definicion explicita de las 12 escenas (48 estados en total: 12 x 4 puestos)
    scenes_spec = [
        # 4 FRONTALES
        {
            "scene_id": "frontal_01",
            "category": "frontal",
            "states": {"P01": "LIBRE", "P02": "OCUPADO", "P03": "MANTENIMIENTO", "P04": "LIBRE"},
            "bg": "pared_clara",
            "perspective_board": None,
            "brightness": 2.0,
            "contrast": 1.02,
            "shadow": 0.08,
            "temp": (1.00, 1.00, 1.00),
            "glare": 0.0,
            "notes": "Toma frontal estandar con cuatro tarjetas visibles.",
        },
        {
            "scene_id": "frontal_02",
            "category": "frontal",
            "states": {"P01": "OCUPADO", "P02": "MANTENIMIENTO", "P03": "LIBRE", "P04": "OCUPADO"},
            "bg": "tablero_beige",
            "perspective_board": None,
            "brightness": -4.0,
            "contrast": 1.05,
            "shadow": 0.10,
            "temp": (0.99, 1.00, 1.01),
            "glare": 0.0,
            "notes": "Toma frontal con ligera rotacion individual de tarjetas.",
        },
        {
            "scene_id": "frontal_03",
            "category": "frontal",
            "states": {"P01": "LIBRE", "P02": "LIBRE", "P03": "SIN_SENAL", "P04": "MANTENIMIENTO"},
            "bg": "metal_cepillado",
            "perspective_board": None,
            "brightness": 4.0,
            "contrast": 1.00,
            "shadow": 0.12,
            "temp": (1.01, 1.00, 0.99),
            "glare": 0.05,
            "notes": "Toma frontal con puesto P03 vacio (Sin senal).",
        },
        {
            "scene_id": "frontal_04",
            "category": "frontal",
            "states": {"P01": "MANTENIMIENTO", "P02": "OCUPADO", "P03": "OCUPADO", "P04": "LIBRE"},
            "bg": "madera_clara",
            "perspective_board": None,
            "brightness": 0.0,
            "contrast": 1.03,
            "shadow": 0.06,
            "temp": (1.00, 1.00, 1.00),
            "glare": 0.0,
            "notes": "Toma frontal sobre fondo tipo madera clara.",
        },
        # 4 OBLICUAS (perspectiva de camara desplazada sobre todo el tablero)
        {
            "scene_id": "oblicua_01",
            "category": "oblicua",
            "states": {"P01": "LIBRE", "P02": "MANTENIMIENTO", "P03": "OCUPADO", "P04": "LIBRE"},
            "bg": "pared_clara",
            "perspective_board": "left_yaw",
            "brightness": 0.0,
            "contrast": 1.02,
            "shadow": 0.16,
            "temp": (1.00, 1.00, 1.00),
            "glare": 0.0,
            "notes": "Toma oblicua lateral izquierda (~32 grados) con desplazamiento en encuadre.",
        },
        {
            "scene_id": "oblicua_02",
            "category": "oblicua",
            "states": {"P01": "OCUPADO", "P02": "SIN_SENAL", "P03": "LIBRE", "P04": "MANTENIMIENTO"},
            "bg": "tablero_beige",
            "perspective_board": "right_yaw",
            "brightness": -4.0,
            "contrast": 1.04,
            "shadow": 0.18,
            "temp": (0.98, 1.00, 1.02),
            "glare": 0.0,
            "notes": "Toma oblicua lateral derecha (~32 grados) con P02 sin tarjeta.",
        },
        {
            "scene_id": "oblicua_03",
            "category": "oblicua",
            "states": {"P01": "MANTENIMIENTO", "P02": "LIBRE", "P03": "MANTENIMIENTO", "P04": "OCUPADO"},
            "bg": "metal_cepillado",
            "perspective_board": "low_pitch",
            "brightness": 3.0,
            "contrast": 1.03,
            "shadow": 0.18,
            "temp": (1.00, 1.00, 1.00),
            "glare": 0.08,
            "notes": "Toma oblicua en contrapicado con fuerte convergencia vertical.",
        },
        {
            "scene_id": "oblicua_04",
            "category": "oblicua",
            "states": {"P01": "LIBRE", "P02": "OCUPADO", "P03": "LIBRE", "P04": "SIN_SENAL"},
            "bg": "madera_clara",
            "perspective_board": "compound",
            "brightness": -8.0,
            "contrast": 1.06,
            "shadow": 0.24,
            "temp": (1.02, 1.00, 0.97),
            "glare": 0.05,
            "notes": "Toma oblicua compuesta (giro + inclinacion) con P04 sin tarjeta.",
        },
        # 4 CON ILUMINACION DIFERENTE
        {
            "scene_id": "iluminacion_01",
            "category": "iluminacion",
            "states": {"P01": "OCUPADO", "P02": "LIBRE", "P03": "MANTENIMIENTO", "P04": "OCUPADO"},
            "bg": "pared_clara",
            "perspective_board": None,
            "brightness": -62.0,
            "contrast": 0.68,
            "shadow": 0.48,
            "temp": (1.04, 0.99, 0.95),
            "glare": 0.0,
            "notes": "Escena subexpuesta (baja iluminacion severa) con sombra diagonal intensa.",
        },
        {
            "scene_id": "iluminacion_02",
            "category": "iluminacion",
            "states": {"P01": "LIBRE", "P02": "MANTENIMIENTO", "P03": "OCUPADO", "P04": "LIBRE"},
            "bg": "tablero_beige",
            "perspective_board": "slight_yaw",
            "brightness": 10.0,
            "contrast": 0.92,
            "shadow": 0.22,
            "temp": (0.72, 0.98, 1.28),
            "glare": 0.06,
            "notes": "Luz calida tipo tungsteno (fuerte sesgo amarillo-naranja) y leve angulo.",
        },
        {
            "scene_id": "iluminacion_03",
            "category": "iluminacion",
            "states": {"P01": "SIN_SENAL", "P02": "MANTENIMIENTO", "P03": "LIBRE", "P04": "OCUPADO"},
            "bg": "metal_cepillado",
            "perspective_board": None,
            "brightness": -18.0,
            "contrast": 1.16,
            "shadow": 0.55,
            "temp": (1.18, 1.02, 0.86),
            "glare": 0.30,
            "notes": "Luz fria LED con sombra dura de 55%, reflejo especular y P01 vacio.",
        },
        {
            "scene_id": "iluminacion_04",
            "category": "iluminacion",
            "states": {"P01": "MANTENIMIENTO", "P02": "OCUPADO", "P03": "SIN_SENAL", "P04": "LIBRE"},
            "bg": "mesa_oscura",
            "perspective_board": "slight_pitch",
            "brightness": 52.0,
            "contrast": 0.72,
            "shadow": 0.18,
            "temp": (1.00, 1.02, 1.05),
            "glare": 0.42,
            "notes": "Sobreexposicion severa con destello central, bajo contraste y P03 vacio.",
        },
    ]

    W, H = 1280, 720
    # Geometria canonica del tablero de 4 puestos dentro del lienzo 1280x720
    board_x0, board_y0 = 140, 60
    board_w, board_h = 1000, 560

    # Centros de los 4 puestos dentro del tablero (coordenadas locales del tablero)
    slot_centers = {
        "P01": (int(board_w * 0.25), int(board_h * 0.28)),
        "P02": (int(board_w * 0.75), int(board_h * 0.28)),
        "P03": (int(board_w * 0.25), int(board_h * 0.75)),
        "P04": (int(board_w * 0.75), int(board_h * 0.75)),
    }

    metadata_rows: List[dict] = []
    ref_rows_wide: List[dict] = []

    for spec in scenes_spec:
        # 1) Construir el fondo exterior completo
        scene = make_textured_background(W, H, spec["bg"], rng)

        # 2) Construir el tablero canonico del laboratorio (1000 x 560)
        board = np.ones((board_h, board_w, 3), dtype=np.uint8) * np.array([232, 235, 238], dtype=np.uint8)
        board = np.clip(
            board.astype(np.float32) + rng.normal(0, 3.0, board.shape), 0, 255
        ).astype(np.uint8)

        # Borde oscuro distintivo del marco del tablero (permite rectificacion geometrica)
        cv2.rectangle(board, (0, 0), (board_w - 1, board_h - 1), (36, 40, 46), thickness=14)
        # Cuatro marcadores fiduciales en las esquinas del tablero
        for fx, fy in [(18, 18), (board_w - 42, 18), (18, board_h - 42), (board_w - 42, board_h - 42)]:
            cv2.rectangle(board, (fx, fy), (fx + 24, fy + 24), (25, 28, 32), thickness=-1)
            cv2.rectangle(board, (fx + 5, fy + 5), (fx + 19, fy + 19), (240, 240, 240), thickness=-1)

        # Dibujar compartimentos P01..P04 y sus tarjetas
        for pid, (sx, sy) in slot_centers.items():
            # Marco del puesto en el tablero
            box_w, box_h = 370, 200
            bx0, by0 = sx - box_w // 2, sy - box_h // 2
            bx1, by1 = sx + box_w // 2, sy + box_h // 2
            cv2.rectangle(board, (bx0, by0), (bx1, by1), (195, 200, 206), thickness=2)
            # Etiqueta del puesto arriba del compartimento
            cv2.putText(
                board,
                f"PUESTO {pid}",
                (bx0 + 10, by0 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (52, 58, 66),
                2,
                cv2.LINE_AA,
            )
            # Soporte vacio en el centro (visible cuando falta la tarjeta)
            cv2.rectangle(board, (sx - 75, sy - 42), (sx + 75, sy + 42), (206, 210, 214), thickness=-1)
            cv2.rectangle(board, (sx - 75, sy - 42), (sx + 75, sy + 42), (165, 170, 176), thickness=2)

            state = spec["states"][pid]
            if state != "SIN_SENAL":
                card = create_card_sprite(state, 220, 138, rng, include_label_text=True)
                jx = int(rng.integers(-18, 19))
                jy = int(rng.integers(-12, 13))
                scale = float(rng.uniform(0.86, 1.08))
                angle = float(rng.uniform(-7.5, 7.5))
                persp = float(rng.uniform(0.01, 0.045))
                board = warp_card_onto_canvas(
                    board, card, (sx + jx, sy + jy), scale, angle, persp, rng
                )

        # 3) Proyectar el tablero completo sobre la escena (frontal u oblicua)
        src_board = np.float32([[0, 0], [board_w - 1, 0], [board_w - 1, board_h - 1], [0, board_h - 1]])
        p_mode = spec["perspective_board"]
        if p_mode is None:
            dst_board = np.float32([
                [board_x0, board_y0],
                [board_x0 + board_w, board_y0],
                [board_x0 + board_w, board_y0 + board_h],
                [board_x0, board_y0 + board_h],
            ])
        elif p_mode == "left_yaw":
            dst_board = np.float32([
                [120, 38],
                [995, 138],
                [945, 530],
                [92, 645],
            ])
        elif p_mode == "right_yaw":
            dst_board = np.float32([
                [285, 135],
                [1160, 42],
                [1190, 642],
                [335, 535],
            ])
        elif p_mode == "low_pitch":
            dst_board = np.float32([
                [340, 56],
                [940, 56],
                [1210, 635],
                [70, 635],
            ])
        elif p_mode == "compound":
            dst_board = np.float32([
                [320, 118],
                [1185, 48],
                [1080, 565],
                [95, 640],
            ])
        elif p_mode == "slight_yaw":
            dst_board = np.float32([
                [175, 65],
                [1125, 90],
                [1110, 595],
                [165, 620],
            ])
        else:  # slight_pitch
            dst_board = np.float32([
                [195, 68],
                [1085, 68],
                [1145, 615],
                [135, 615],
            ])

        M_board = cv2.getPerspectiveTransform(src_board, dst_board)
        warped_board = cv2.warpPerspective(board, M_board, (W, H), flags=cv2.INTER_LINEAR)
        board_mask = cv2.warpPerspective(
            np.ones((board_h, board_w), dtype=np.uint8) * 255, M_board, (W, H), flags=cv2.INTER_NEAREST
        )
        mask_3 = (board_mask > 0)[..., None]
        scene = np.where(mask_3, warped_board, scene)

        # 4) Aplicar iluminacion, contraste, temperatura y sombras globales
        scene = apply_shadow_and_lighting(
            scene,
            brightness_delta=spec["brightness"],
            contrast_alpha=spec["contrast"],
            shadow_strength=spec["shadow"],
            color_temp_bgr=spec["temp"],
            glare_strength=spec["glare"],
            rng=rng,
        )

        # 5) Cintillo inferior explicito indicando origen sintetico (fuera del tablero)
        cv2.rectangle(scene, (0, H - 34), (W, H), (22, 26, 32), thickness=-1)
        cv2.putText(
            scene,
            f"DATO SINTETICO (SIMULACION PC) | Escena: {spec['scene_id']} | Categoria: {spec['category'].upper()}",
            (18, H - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (225, 232, 240),
            1,
            cv2.LINE_AA,
        )

        fname = f"{spec['scene_id']}.png"
        out_path = EJ1_DIR / fname
        cv2.imwrite(str(out_path), scene)

        ref_rows_wide.append({
            "archivo": fname,
            "categoria": spec["category"],
            "P01_esperado": spec["states"]["P01"],
            "P02_esperado": spec["states"]["P02"],
            "P03_esperado": spec["states"]["P03"],
            "P04_esperado": spec["states"]["P04"],
            "origen_datos": "SINTETICO_GENERADO_PC",
            "observacion": spec["notes"],
        })
        metadata_rows.append({
            "archivo": fname,
            "categoria": spec["category"],
            "fondo": spec["bg"],
            "perspectiva_tablero": str(spec["perspective_board"] or "frontal"),
            "brillo_delta": spec["brightness"],
            "contraste_alpha": spec["contrast"],
            "sombra_intensidad": spec["shadow"],
            "temperatura_bgr": str(spec["temp"]),
            "reflejo_intensidad": spec["glare"],
            "sha256": sha256_file(out_path),
            "origen_datos": "SINTETICO_GENERADO_PC",
        })

    # Guardar CSV de etiquetas de referencia (formato ancho + formato largo por puesto)
    ref_csv = EJ1_DIR / "etiquetas_referencia_ej1.csv"
    with ref_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "archivo",
                "categoria",
                "P01_esperado",
                "P02_esperado",
                "P03_esperado",
                "P04_esperado",
                "origen_datos",
                "observacion",
            ],
        )
        writer.writeheader()
        writer.writerows(ref_rows_wide)

    meta_csv = EJ1_DIR / "metadatos_escenas_ej1.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metadata_rows)

    print(f"[Ej1] Generadas {len(ref_rows_wide)} escenas sinteticas en {EJ1_DIR}")
    return ref_rows_wide


def generate_ej2_cutouts(
    samples_per_class_per_session: int = 40,
    seed: int = 202699,
) -> List[dict]:
    """
    Genera el conjunto de recortes sinteticos para el Ejercicio 2:
    - 4 sesiones independientes (sesion_1, sesion_2 -> train; sesion_3 -> val; sesion_4 -> test)
    - Todas las clases presentes en cada sesion (40 por clase/sesion = 120/sesion = 480 total)
    - Variaciones de tamano, rotacion, perspectiva, brillo, contraste, sombras, fondos y posicion.
    """
    EJ2_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    sessions_cfg = [
        {
            "session": "sesion_1",
            "split": "train",
            "bgs": ["pared_clara", "tablero_beige", "madera_clara"],
            "brightness_range": (-14, 16),
            "contrast_range": (0.88, 1.12),
            "shadow_prob": 0.35,
            "temp_choices": [(1.0, 1.0, 1.0), (0.96, 1.0, 1.04)],
            "glare_prob": 0.15,
        },
        {
            "session": "sesion_2",
            "split": "train",
            "bgs": ["metal_cepillado", "mesa_oscura", "pared_clara"],
            "brightness_range": (-22, 20),
            "contrast_range": (0.82, 1.18),
            "shadow_prob": 0.45,
            "temp_choices": [(1.05, 1.0, 0.94), (0.90, 0.99, 1.12)],
            "glare_prob": 0.20,
        },
        {
            "session": "sesion_3",
            "split": "val",
            "bgs": ["tablero_beige", "metal_cepillado", "madera_clara", "mesa_oscura"],
            "brightness_range": (-26, 22),
            "contrast_range": (0.80, 1.20),
            "shadow_prob": 0.55,
            "temp_choices": [(1.08, 1.01, 0.92), (0.86, 0.98, 1.15), (1.0, 1.0, 1.0)],
            "glare_prob": 0.25,
        },
        {
            "session": "sesion_4",
            "split": "test",
            "bgs": ["pared_clara", "metal_cepillado", "madera_clara", "mesa_oscura", "tablero_beige"],
            "brightness_range": (-30, 26),
            "contrast_range": (0.78, 1.22),
            "shadow_prob": 0.60,
            "temp_choices": [(0.82, 0.98, 1.18), (1.12, 1.01, 0.90), (1.0, 1.0, 1.0)],
            "glare_prob": 0.30,
        },
    ]

    manifest_rows: List[dict] = []
    size = 128

    for s_cfg in sessions_cfg:
        s_name = s_cfg["session"]
        for cls in CLASSES:
            cls_dir = EJ2_DIR / s_name / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(1, samples_per_class_per_session + 1):
                bg_type = str(rng.choice(s_cfg["bgs"]))
                canvas = make_textured_background(size, size, bg_type, rng)

                # Tamano y forma base del recorte de tarjeta
                card = create_card_sprite(
                    cls,
                    card_w=92,
                    card_h=66,
                    rng=rng,
                    include_label_text=bool(rng.random() > 0.25),
                )

                scale = float(rng.uniform(0.72, 1.15))
                angle = float(rng.uniform(-24.0, 24.0))
                persp = float(rng.uniform(0.02, 0.14))
                cx = int(size // 2 + rng.integers(-12, 13))
                cy = int(size // 2 + rng.integers(-12, 13))

                img = warp_card_onto_canvas(canvas, card, (cx, cy), scale, angle, persp, rng)

                b_delta = float(rng.uniform(*s_cfg["brightness_range"]))
                c_alpha = float(rng.uniform(*s_cfg["contrast_range"]))
                sh_str = float(rng.uniform(0.18, 0.48)) if rng.random() < s_cfg["shadow_prob"] else 0.0
                temp = tuple(s_cfg["temp_choices"][int(rng.integers(0, len(s_cfg["temp_choices"])))])
                gl_str = float(rng.uniform(0.10, 0.30)) if rng.random() < s_cfg["glare_prob"] else 0.0

                img = apply_shadow_and_lighting(
                    img, b_delta, c_alpha, sh_str, temp, gl_str, rng
                )

                fname = f"sint_{s_name}_{cls.lower()}_{idx:03d}.png"
                out_path = cls_dir / fname
                cv2.imwrite(str(out_path), img)

                rel_path = out_path.relative_to(BASE_DIR).as_posix()
                manifest_rows.append({
                    "relative_path": rel_path,
                    "filename": fname,
                    "session": s_name,
                    "split": s_cfg["split"],
                    "class_label": cls,
                    "background_type": bg_type,
                    "scale": round(scale, 3),
                    "rotation_deg": round(angle, 2),
                    "perspective_strength": round(persp, 3),
                    "brightness_delta": round(b_delta, 2),
                    "contrast_alpha": round(c_alpha, 3),
                    "shadow_strength": round(sh_str, 3),
                    "pos_xy": f"({cx},{cy})",
                    "sha256": sha256_file(out_path),
                    "data_origin": "SINTETICO_GENERADO_PC",
                })

    manifest_csv = EJ2_DIR / "dataset_manifest_ej2.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"[Ej2] Generados {len(manifest_rows)} recortes sinteticos en {EJ2_DIR}")
    return manifest_rows


if __name__ == "__main__":
    print("=== GENERADOR DE IMAGENES SINTETICAS (FASE 2 - SIN HARDWARE) ===")
    generate_ej1_scenes()
    generate_ej2_cutouts()
    print("=== GENERACION COMPLETADA ===")
