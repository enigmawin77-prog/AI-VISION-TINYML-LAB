"""
Nodo Edge Visual (Proceso independiente) - Ejercicio 4.
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

Ejecuta inferencia local en PC combinando:
  - Rectificacion y segmentacion OpenCV (Ejercicio 1)
  - Clasificador CNN cuantizado `modelo_tarjetas_int8.tflite` (Ejercicio 2)
Emite eventos JSON unicos (P01..P04) hacia una cola local SQLite persistente y
los sincroniza con el Servidor Fog con confirmacion (ACK) y recuperacion automatica.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "ejercicio1_opencv"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejercicio1_opencv import (  # noqa: E402
    CANONICAL_SLOT_BOXES,
    STATIONS,
    apply_gray_world_and_clahe,
    detect_board_and_rectify,
)
from common_schema import EdgeEvent, PersistentEdgeOutbox  # noqa: E402


SCENES_DIR = BASE_DIR / "datos" / "ej1_escenas_prueba"
TFLITE_VISUAL_PATH = BASE_DIR / "ejercicio2_tensorflow" / "modelos" / "modelo_tarjetas_int8.tflite"
DEFAULT_QUEUE_DB = Path(__file__).resolve().parent / "salidas" / "queue_visual.db"
VISUAL_CLASSES = ("LIBRE", "OCUPADO", "MANTENIMIENTO")


class LocalVisualTFLiteClassifier:
    def __init__(self, model_path: Path) -> None:
        self.interpreter = tf.lite.Interpreter(model_content=model_path.read_bytes())
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()[0]
        self.out_det = self.interpreter.get_output_details()[0]
        self.in_scale, self.in_zp = self.in_det["quantization"]
        self.out_scale, self.out_zp = self.out_det["quantization"]

    def predict_roi(self, roi_norm_bgr: np.ndarray) -> Tuple[str, float]:
        """Verifica presencia de tarjeta y clasifica el recorte con TFLite INT8."""
        hsv = cv2.cvtColor(roi_norm_bgr, cv2.COLOR_BGR2HSV)
        sat_mask = ((hsv[:, :, 1] >= 42) & (hsv[:, :, 2] >= 35)).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        clean = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total_px = float(roi_norm_bgr.shape[0] * roi_norm_bgr.shape[1])

        if not contours:
            return "SIN_SENAL", 0.99
        largest = max(contours, key=cv2.contourArea)
        area_ratio = float(cv2.contourArea(largest)) / total_px
        if area_ratio < 0.10:
            return "SIN_SENAL", 0.99

        x, y, w, h = cv2.boundingRect(largest)
        pad = 12
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(roi_norm_bgr.shape[1], x + w + pad)
        y1 = min(roi_norm_bgr.shape[0], y + h + pad)
        crop_bgr = roi_norm_bgr[y0:y1, x0:x1]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(crop_rgb, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        inp_q = np.clip(np.round(resized / self.in_scale + self.in_zp), -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.in_det["index"], inp_q[None, ...])
        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self.out_det["index"])[0]
        probs = (raw_out.astype(np.float32) - self.out_zp) * self.out_scale
        idx = int(np.argmax(probs))
        conf = float(np.clip(probs[idx], 0.0, 1.0))
        return VISUAL_CLASSES[idx], conf


def load_scene_list() -> List[str]:
    ref_csv = SCENES_DIR / "etiquetas_referencia_ej1.csv"
    with ref_csv.open("r", encoding="utf-8") as f:
        return [r["archivo"] for r in csv.DictReader(f)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Nodo Edge Visual TFLite INT8")
    parser.add_argument("--fog-url", default="http://127.0.0.1:8096")
    parser.add_argument("--queue-db", default=str(DEFAULT_QUEUE_DB))
    parser.add_argument("--total-events", type=int, default=16)
    parser.add_argument("--interval", type=float, default=2.6)
    args = parser.parse_args()

    outbox = PersistentEdgeOutbox(Path(args.queue_db), fog_url=args.fog_url, timeout_s=1.5)
    clf = LocalVisualTFLiteClassifier(TFLITE_VISUAL_PATH)
    scenes = load_scene_list()

    stop_sender = threading.Event()

    def sender_loop() -> None:
        import requests

        sess = requests.Session()
        while not (stop_sender.is_set() and outbox.pending_count() == 0):
            outbox.flush_pending(session=sess)
            time.sleep(0.35)

    t_sender = threading.Thread(target=sender_loop, daemon=True)
    t_sender.start()

    lbl_total = "continuo" if args.total_events <= 0 else str(args.total_events)
    print(f"[edge-visual-01] Iniciado. Emitiendo {lbl_total} eventos cada {args.interval}s -> {args.fog_url}", flush=True)
    emitted = 0
    scene_idx = 0

    while args.total_events <= 0 or emitted < args.total_events:
        fname = scenes[scene_idx % len(scenes)]
        scene_bgr = cv2.imread(str(SCENES_DIR / fname))
        rectified, _, _ = detect_board_and_rectify(scene_bgr)
        norm_board = apply_gray_world_and_clahe(rectified)

        for pid in STATIONS:
            if args.total_events > 0 and emitted >= args.total_events:
                break
            x0, y0, x1, y1 = CANONICAL_SLOT_BOXES[pid]
            roi = norm_board[y0:y1, x0:x1]
            pred_label, conf = clf.predict_roi(roi)

            ev = EdgeEvent(
                source="edge-visual-01",
                event_type="visual_post_state",
                station_code=pid,
                result=pred_label,
                confidence=round(conf, 4),
                model_version="modelo_tarjetas_int8.tflite",
                simulated=True,
                metadata={"scene_file": fname, "seq_emitted": emitted + 1},
            )
            outbox.enqueue(ev)
            emitted += 1
            print(
                f"[edge-visual-01] #{emitted:02d} {pid}={pred_label} (conf={conf:.2f}) "
                f"| pendientes={outbox.pending_count()}",
                flush=True,
            )
            if args.total_events <= 0 or emitted < args.total_events:
                time.sleep(args.interval)
        scene_idx += 1

    stop_sender.set()
    t_sender.join(timeout=120.0)
    print(f"[edge-visual-01] Finalizado. Cola pendiente final={outbox.pending_count()}")


if __name__ == "__main__":
    main()
