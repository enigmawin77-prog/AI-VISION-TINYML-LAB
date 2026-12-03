"""
Nodo Edge de Movimiento TinyML (Proceso independiente) - Ejercicio 4.
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

Ejecuta inferencia local sobre ventanas sinteticas del acelerometro (`acelerometro.csv`,
sesion_4) utilizando el modelo cuantizado `movimiento.tflite` (Ejercicio 3) y envia
eventos JSON al Servidor Fog mediante cola local persistente con recuperacion automatica.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_schema import EdgeEvent, PersistentEdgeOutbox  # noqa: E402


BASE_DIR = Path(__file__).resolve().parent.parent
ACCEL_CSV = BASE_DIR / "ejercicio3_tinyml" / "acelerometro.csv"
TFLITE_MOTION_PATH = BASE_DIR / "ejercicio3_tinyml" / "movimiento.tflite"
DEFAULT_QUEUE_DB = Path(__file__).resolve().parent / "salidas" / "queue_motion.db"
MOTION_CLASSES = ("Reposo horizontal", "Inclinacion sostenida", "Oscilacion")


class LocalMotionTinyMLClassifier:
    def __init__(self, model_path: Path) -> None:
        self.interpreter = tf.lite.Interpreter(model_content=model_path.read_bytes())
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()[0]
        self.out_det = self.interpreter.get_output_details()[0]
        self.in_scale, self.in_zp = self.in_det["quantization"]
        self.out_scale, self.out_zp = self.out_det["quantization"]

    def predict_window(self, win_xyz: np.ndarray) -> Tuple[str, float]:
        inp_q = np.clip(np.round(win_xyz / self.in_scale + self.in_zp), -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.in_det["index"], inp_q[None, ...])
        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self.out_det["index"])[0]
        probs = (raw_out.astype(np.float32) - self.out_zp) * self.out_scale
        idx = int(np.argmax(probs))
        conf = float(np.clip(probs[idx], 0.0, 1.0))
        return MOTION_CLASSES[idx], conf


def load_test_windows(csv_path: Path) -> List[Tuple[str, np.ndarray, str]]:
    df = pd.read_csv(csv_path)
    sub = df[df["split"] == "test"]
    windows: List[Tuple[str, np.ndarray, str]] = []
    # Intercalar por clase para que la simulacion recorra los 3 estados de movimiento
    by_class = {}
    for wid, grp in sub.groupby("window_id", sort=False):
        grp_s = grp.sort_values("sample_idx")
        lbl = str(grp_s["label"].iloc[0])
        arr = grp_s[["ax_g", "ay_g", "az_g"]].to_numpy(dtype=np.float32)
        by_class.setdefault(lbl, []).append((str(wid), arr, lbl))

    max_len = max(len(v) for v in by_class.values())
    for i in range(max_len):
        for cls in MOTION_CLASSES:
            if i < len(by_class.get(cls, [])):
                windows.append(by_class[cls][i])
    return windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Nodo Edge Movimiento TinyML")
    parser.add_argument("--fog-url", default="http://127.0.0.1:8096")
    parser.add_argument("--queue-db", default=str(DEFAULT_QUEUE_DB))
    parser.add_argument("--total-events", type=int, default=12)
    parser.add_argument("--interval", type=float, default=3.4)
    args = parser.parse_args()

    outbox = PersistentEdgeOutbox(Path(args.queue_db), fog_url=args.fog_url, timeout_s=1.5)
    clf = LocalMotionTinyMLClassifier(TFLITE_MOTION_PATH)
    windows = load_test_windows(ACCEL_CSV)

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
    print(f"[edge-motion-01] Iniciado. Emitiendo {lbl_total} eventos cada {args.interval}s -> {args.fog_url}", flush=True)
    i = 0
    while args.total_events <= 0 or i < args.total_events:
        wid, arr, ref_lbl = windows[i % len(windows)]
        pred_lbl, conf = clf.predict_window(arr)

        ev = EdgeEvent(
            source="edge-motion-01",
            event_type="motion_state",
            station_code=None,
            result=pred_lbl,
            confidence=round(conf, 4),
            model_version="movimiento.tflite",
            simulated=True,
            metadata={"window_id": wid, "expected_synthetic": ref_lbl, "seq_emitted": i + 1},
        )
        outbox.enqueue(ev)
        i += 1
        print(
            f"[edge-motion-01] #{i:02d} mov={pred_lbl} (conf={conf:.2f}, win={wid}) "
            f"| pendientes={outbox.pending_count()}",
            flush=True,
        )
        if args.total_events <= 0 or i < args.total_events:
            time.sleep(args.interval)

    stop_sender.set()
    t_sender.join(timeout=120.0)
    print(f"[edge-motion-01] Finalizado. Cola pendiente final={outbox.pending_count()}")


if __name__ == "__main__":
    main()
