"""
Generador de senales sinteticas de acelerometro de 3 ejes (X, Y, Z) para el Ejercicio 3.
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

NOTA IMPORTANTE:
Estas senales son DATOS SINTETICOS generados por computadora (unidades en g,
donde 1 g ~ 9.80665 m/s^2) y NO corresponden a capturas reales de un sensor
BMI270 fisico en placa Arduino.

Parametros de muestreo justificados:
- Frecuencia de muestreo: 50 Hz (dt = 20 ms)
- Duracion de ventana: 1.0 s (50 muestras x 3 ejes = 150 valores por ventana)
- Sesiones: 4 sesiones independientes (sesion_1, sesion_2 -> train; sesion_3 -> val; sesion_4 -> test)
- Ventanas: 15 ventanas por clase y por sesion = 60 ventanas/clase = 180 ventanas totales (9,000 filas).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_EJ3_DIR = BASE_DIR / "datos" / "ej3_acelerometro"
EJ3_DIR = Path(__file__).resolve().parent

CLASSES = ("Reposo horizontal", "Inclinacion sostenida", "Oscilacion")
FS_HZ = 50
WINDOW_SAMPLES = 50  # 1.0 s a 50 Hz
DT_MS = 20

SESSIONS_SPLIT = [
    ("sesion_1", "train"),
    ("sesion_2", "train"),
    ("sesion_3", "val"),
    ("sesion_4", "test"),
]


def simulate_window(
    cls_name: str,
    session_bias: np.ndarray,
    noise_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Genera una ventana (50, 3) en unidades de g para la clase especificada."""
    t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / float(FS_HZ)

    if cls_name == "Reposo horizontal":
        # Placa apoyada horizontalmente con ligera tolerancia de superficie (<= 4 deg)
        roll = math.radians(float(rng.uniform(-4.0, 4.0)))
        pitch = math.radians(float(rng.uniform(-4.0, 4.0)))
        gx = math.sin(pitch)
        gy = -math.sin(roll) * math.cos(pitch)
        gz = math.cos(roll) * math.cos(pitch)
        base = np.tile(np.array([gx, gy, gz], dtype=np.float32), (WINDOW_SAMPLES, 1))
        # Micro-deriva de baja frecuencia
        drift = rng.uniform(-0.008, 0.008, size=(1, 3)).astype(np.float32) * (t[:, None] - 0.5)
        sig = base + drift

    elif cls_name == "Inclinacion sostenida":
        # Inclinacion estatica sostenida entre 24 y 68 grados en ejes X/Y
        tilt_angle = math.radians(float(rng.uniform(24.0, 68.0)))
        azim = float(rng.uniform(0.0, 2.0 * math.pi))
        gx = math.sin(tilt_angle) * math.cos(azim)
        gy = math.sin(tilt_angle) * math.sin(azim)
        gz = math.cos(tilt_angle) * (1.0 if rng.random() > 0.15 else -1.0)
        base = np.tile(np.array([gx, gy, gz], dtype=np.float32), (WINDOW_SAMPLES, 1))
        # Pequena vibracion o ajuste de sujecion (<= 0.03 g)
        wobble = 0.015 * np.sin(2 * math.pi * rng.uniform(0.3, 0.8) * t[:, None] + rng.uniform(0, 6.28, (1, 3)))
        sig = base + wobble.astype(np.float32)

    elif cls_name == "Oscilacion":
        # Oscilacion periodica (1.3 a 4.5 Hz) combinada con vector de gravedad inclinado/horizontal
        base_tilt = math.radians(float(rng.uniform(0.0, 25.0)))
        azim = float(rng.uniform(0.0, 2.0 * math.pi))
        gx = math.sin(base_tilt) * math.cos(azim)
        gy = math.sin(base_tilt) * math.sin(azim)
        gz = math.cos(base_tilt)

        freq = float(rng.uniform(1.3, 4.5))
        amp_x = float(rng.uniform(0.28, 0.95)) * (1.0 if rng.random() > 0.3 else 0.25)
        amp_y = float(rng.uniform(0.28, 0.95)) * (1.0 if rng.random() > 0.3 else 0.25)
        # Asegurar energia oscilatoria minima en al menos un eje horizontal o Z
        if max(amp_x, amp_y) < 0.35:
            amp_x = float(rng.uniform(0.45, 0.90))
        amp_z = float(rng.uniform(0.15, 0.55))

        ph = rng.uniform(0.0, 2.0 * math.pi, size=3)
        osc_x = amp_x * np.sin(2 * math.pi * freq * t + ph[0]) + 0.12 * amp_x * np.sin(4 * math.pi * freq * t)
        osc_y = amp_y * np.sin(2 * math.pi * freq * t + ph[1])
        osc_z = amp_z * np.cos(2 * math.pi * freq * t + ph[2])
        sig = np.column_stack([gx + osc_x, gy + osc_y, gz + osc_z]).astype(np.float32)

    else:
        raise ValueError(f"Clase no soportada: {cls_name}")

    noise = rng.normal(0.0, noise_sigma, size=(WINDOW_SAMPLES, 3)).astype(np.float32)
    return sig + session_bias.reshape(1, 3) + noise


def generate_accelerometer_dataset(
    windows_per_class_per_session: int = 30,
    seed: int = 202633,
) -> Path:
    """Genera `acelerometro.csv` con 360 ventanas (120/clase, 30/clase/sesion) en 4 sesiones."""
    DATA_EJ3_DIR.mkdir(parents=True, exist_ok=True)
    EJ3_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    rows: List[dict] = []
    window_counter = 0

    for sess_name, split_name in SESSIONS_SPLIT:
        # Cada sesion simula ligera variacion de calibracion termica/offset del sensor
        sess_bias = rng.uniform(-0.018, 0.018, size=3).astype(np.float32)
        noise_sigma = float(rng.uniform(0.014, 0.026))
        for cls_name in CLASSES:
            for _ in range(windows_per_class_per_session):
                window_counter += 1
                win_id = f"WIN_{window_counter:04d}"
                arr = simulate_window(cls_name, sess_bias, noise_sigma, rng)
                for idx in range(WINDOW_SAMPLES):
                    rows.append({
                        "window_id": win_id,
                        "session": sess_name,
                        "split": split_name,
                        "sample_idx": idx,
                        "timestamp_ms": idx * DT_MS,
                        "ax_g": round(float(arr[idx, 0]), 5),
                        "ay_g": round(float(arr[idx, 1]), 5),
                        "az_g": round(float(arr[idx, 2]), 5),
                        "label": cls_name,
                        "data_origin": "SINTETICO_GENERADO_PC",
                    })

    csv_paths = [
        DATA_EJ3_DIR / "acelerometro.csv",
        EJ3_DIR / "acelerometro.csv",
    ]
    fieldnames = list(rows[0].keys())
    for out_csv in csv_paths:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(
        f"[Ej3] Generadas {window_counter} ventanas ({len(rows)} muestras) "
        f"en {csv_paths[0]} y {csv_paths[1]}"
    )
    return csv_paths[1]


if __name__ == "__main__":
    generate_accelerometer_dataset()
