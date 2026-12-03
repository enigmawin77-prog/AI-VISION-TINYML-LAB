"""
Ejercicio 2 - Conversion y cuantizacion de un clasificador visual con TensorFlow y LiteRT (TFLite).
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

NOTA IMPORTANTE:
Todas las imagenes utilizadas en este entrenamiento y evaluacion corresponden a
DATOS SINTETICOS generados por computadora (`datos/ej2_recortes_tarjetas/`).
Las metricas obtenidas reflejan el desempeno sobre datos sinteticos y NO constituyen
una validacion real en condiciones fisicas de laboratorio.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datos" / "ej2_recortes_tarjetas"
EJ2_DIR = Path(__file__).resolve().parent
MODELS_DIR = EJ2_DIR / "modelos"
OUT_DIR = EJ2_DIR / "salidas"
EVID_TRAIN_DIR = BASE_DIR / "evidencias" / "entrenamiento"

CLASSES = ("LIBRE", "OCUPADO", "MANTENIMIENTO")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = (64, 64)
SEED = 202616

TRAIN_SESSIONS = ("sesion_1", "sesion_2")
VAL_SESSIONS = ("sesion_3",)
TEST_SESSIONS = ("sesion_4",)


def set_reproducibility(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_session_split(sessions: Tuple[str, ...]) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Carga imagenes RGB redimensionadas a 64x64 y normalizadas en [0, 1] desde sesiones indicadas."""
    images: List[np.ndarray] = []
    labels: List[int] = []
    records: List[dict] = []

    for sess in sessions:
        for cls in CLASSES:
            cls_dir = DATA_DIR / sess / cls
            if not cls_dir.exists():
                raise FileNotFoundError(f"Carpeta faltante: {cls_dir}")
            files = sorted(cls_dir.glob("*.png"))
            for p in files:
                bgr = cv2.imread(str(p))
                if bgr is None:
                    raise ValueError(f"No se pudo leer imagen: {p}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
                norm = resized.astype(np.float32) / 255.0
                images.append(norm)
                labels.append(CLASS_TO_IDX[cls])
                records.append({
                    "path": str(p),
                    "relative_path": p.relative_to(BASE_DIR).as_posix(),
                    "session": sess,
                    "class_label": cls,
                    "class_idx": CLASS_TO_IDX[cls],
                    "sha256": file_sha256(p),
                })
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int32), records


def verify_no_data_leakage(
    train_rec: List[dict],
    val_rec: List[dict],
    test_rec: List[dict],
) -> dict:
    """
    Controles estrictos anti-fuga de datos:
    1) Disjuncion total de sesiones entre train, val y test.
    2) Disjuncion total de rutas relativas.
    3) Disjuncion total de hashes SHA-256 de contenido binario.
    """
    s_train = {r["session"] for r in train_rec}
    s_val = {r["session"] for r in val_rec}
    s_test = {r["session"] for r in test_rec}

    p_train = {r["relative_path"] for r in train_rec}
    p_val = {r["relative_path"] for r in val_rec}
    p_test = {r["relative_path"] for r in test_rec}

    h_train = {r["sha256"] for r in train_rec}
    h_val = {r["sha256"] for r in val_rec}
    h_test = {r["sha256"] for r in test_rec}

    checks = {
        "train_sessions": sorted(s_train),
        "val_sessions": sorted(s_val),
        "test_sessions": sorted(s_test),
        "session_overlap_train_val": len(s_train & s_val),
        "session_overlap_train_test": len(s_train & s_test),
        "session_overlap_val_test": len(s_val & s_test),
        "path_overlap_any": len(p_train & p_val) + len(p_train & p_test) + len(p_val & p_test),
        "sha256_overlap_train_val": len(h_train & h_val),
        "sha256_overlap_train_test": len(h_train & h_test),
        "sha256_overlap_val_test": len(h_val & h_test),
        "counts_per_split": {
            "train": len(train_rec),
            "val": len(val_rec),
            "test": len(test_rec),
        },
    }
    assert checks["session_overlap_train_val"] == 0, "Fuga de sesion train-val"
    assert checks["session_overlap_train_test"] == 0, "Fuga de sesion train-test"
    assert checks["session_overlap_val_test"] == 0, "Fuga de sesion val-test"
    assert checks["path_overlap_any"] == 0, "Fuga de archivos entre particiones"
    assert (
        checks["sha256_overlap_train_val"]
        + checks["sha256_overlap_train_test"]
        + checks["sha256_overlap_val_test"]
    ) == 0, "Fuga por imagenes identicas (SHA-256) entre particiones"
    checks["leakage_free_verified"] = True
    return checks


def build_compact_cnn(input_shape: Tuple[int, int, int] = (64, 64, 3), num_classes: int = 3) -> tf.keras.Model:
    """Construye una CNN compacta disenada para presupuesto didactico <= 256 KiB."""
    inputs = tf.keras.Input(shape=input_shape, name="rgb_64x64")
    x = tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(24, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.Dense(24, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="clase_tarjeta")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="cnn_compacta_tarjetas")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def inspect_tflite_model(tflite_path: Path) -> dict:
    """Inspecciona forma, tipo de dato y parametros de cuantizacion de tensores E/S."""
    interpreter = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    def _fmt(det: dict) -> dict:
        qp = det.get("quantization_parameters", {})
        scales = [float(v) for v in qp.get("scales", [])]
        zps = [int(v) for v in qp.get("zero_points", [])]
        return {
            "name": det["name"],
            "shape": [int(v) for v in det["shape"]],
            "dtype": str(np.dtype(det["dtype"]).name),
            "quantization_tuple": [float(det["quantization"][0]), int(det["quantization"][1])],
            "scales": scales,
            "zero_points": zps,
        }

    return {
        "file": tflite_path.name,
        "size_bytes": tflite_path.stat().st_size,
        "size_kib": round(tflite_path.stat().st_size / 1024.0, 2),
        "input_tensor": _fmt(in_det),
        "output_tensor": _fmt(out_det),
    }


def evaluate_keras(model: tf.keras.Model, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    # Warm-up
    _ = model(x_test[:1], training=False).numpy()
    latencies_ms: List[float] = []
    probs_list: List[np.ndarray] = []
    for i in range(len(x_test)):
        sample = x_test[i : i + 1]
        t0 = time.perf_counter()
        p = model(sample, training=False).numpy()[0]
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        probs_list.append(p)
    probs = np.asarray(probs_list, dtype=np.float32)
    preds = np.argmax(probs, axis=1)
    return {
        "probs": probs,
        "preds": preds,
        "accuracy_pct": round(float(accuracy_score(y_test, preds) * 100.0), 2),
        "mean_inference_ms": round(float(np.mean(latencies_ms)), 4),
        "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 4),
    }


def evaluate_tflite(tflite_path: Path, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    interpreter = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_idx = in_det["index"]
    out_idx = out_det["index"]
    in_dtype = in_det["dtype"]
    out_dtype = out_det["dtype"]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    def _prepare_input(sample_f32: np.ndarray) -> np.ndarray:
        if in_dtype == np.int8:
            q = np.round(sample_f32 / in_scale + in_zp)
            return np.clip(q, -128, 127).astype(np.int8)
        if in_dtype == np.uint8:
            q = np.round(sample_f32 / in_scale + in_zp)
            return np.clip(q, 0, 255).astype(np.uint8)
        return sample_f32.astype(np.float32)

    # Warm-up
    interpreter.set_tensor(in_idx, _prepare_input(x_test[0:1]))
    interpreter.invoke()
    _ = interpreter.get_tensor(out_idx)

    latencies_ms: List[float] = []
    probs_list: List[np.ndarray] = []
    for i in range(len(x_test)):
        inp = _prepare_input(x_test[i : i + 1])
        t0 = time.perf_counter()
        interpreter.set_tensor(in_idx, inp)
        interpreter.invoke()
        raw_out = interpreter.get_tensor(out_idx)[0]
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        if out_dtype in (np.int8, np.uint8):
            probs_list.append((raw_out.astype(np.float32) - out_zp) * out_scale)
        else:
            probs_list.append(raw_out.astype(np.float32))

    probs = np.asarray(probs_list, dtype=np.float32)
    preds = np.argmax(probs, axis=1)
    return {
        "probs": probs,
        "preds": preds,
        "accuracy_pct": round(float(accuracy_score(y_test, preds) * 100.0), 2),
        "mean_inference_ms": round(float(np.mean(latencies_ms)), 4),
        "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 4),
    }


def run_exercise_2() -> dict:
    set_reproducibility()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EVID_TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    print("=== EJERCICIO 2: CNN Y CUANTIZACION TFLITE (DATOS SINTETICOS) ===")
    x_train, y_train, rec_train = load_session_split(TRAIN_SESSIONS)
    x_val, y_val, rec_val = load_session_split(VAL_SESSIONS)
    x_test, y_test, rec_test = load_session_split(TEST_SESSIONS)

    leakage_report = verify_no_data_leakage(rec_train, rec_val, rec_test)
    with (OUT_DIR / "verificacion_fugas_datos.json").open("w", encoding="utf-8") as f:
        json.dump(leakage_report, f, indent=2, ensure_ascii=False)
    print(f"Control anti-fuga verificado: {leakage_report['counts_per_split']}")

    # Barajar unicamente el conjunto de entrenamiento
    perm = np.random.default_rng(SEED).permutation(len(x_train))
    x_train_shuf, y_train_shuf = x_train[perm], y_train[perm]

    model = build_compact_cnn(input_shape=(64, 64, 3), num_classes=len(CLASSES))
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=6, restore_best_weights=True
    )
    history = model.fit(
        x_train_shuf,
        y_train_shuf,
        validation_data=(x_val, y_val),
        epochs=25,
        batch_size=16,
        callbacks=[early_stop],
        verbose=2,
    )

    keras_path = MODELS_DIR / "modelo_tarjetas_keras.keras"
    model.save(keras_path)

    # Exportar TFLite float32
    conv_f32 = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_f32 = conv_f32.convert()
    f32_path = MODELS_DIR / "modelo_tarjetas_float32.tflite"
    f32_tmp = MODELS_DIR / "modelo_tarjetas_float32.tflite.tmp"
    f32_tmp.write_bytes(tflite_f32)
    os.replace(f32_tmp, f32_path)

    # Exportar TFLite INT8 usando UNICAMENTE muestras representativas del entrenamiento
    def representative_dataset():
        # 100 muestras balanceadas del conjunto de entrenamiento (nunca val ni test)
        step = max(1, len(x_train) // 100)
        for i in range(0, len(x_train), step):
            yield [x_train[i : i + 1].astype(np.float32)]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    tflite_int8 = conv_int8.convert()
    int8_path = MODELS_DIR / "modelo_tarjetas_int8.tflite"
    int8_tmp = MODELS_DIR / "modelo_tarjetas_int8.tflite.tmp"
    int8_tmp.write_bytes(tflite_int8)
    os.replace(int8_tmp, int8_path)

    # Inspeccion de tensores
    tensor_info = {
        "float32": inspect_tflite_model(f32_path),
        "int8": inspect_tflite_model(int8_path),
    }
    with (OUT_DIR / "inspeccion_tensores_tflite.json").open("w", encoding="utf-8") as f:
        json.dump(tensor_info, f, indent=2, ensure_ascii=False)

    # Evaluacion comparativa en el mismo equipo y con el mismo conjunto de prueba (sesion_4)
    res_keras = evaluate_keras(model, x_test, y_test)
    res_f32 = evaluate_tflite(f32_path, x_test, y_test)
    res_int8 = evaluate_tflite(int8_path, x_test, y_test)

    keras_kib = round(keras_path.stat().st_size / 1024.0, 2)
    f32_kib = round(f32_path.stat().st_size / 1024.0, 2)
    int8_kib = round(int8_path.stat().st_size / 1024.0, 2)

    comp_df = pd.DataFrame([
        {
            "version_modelo": "TensorFlow / Keras (.keras)",
            "precision_datos": "float32",
            "tamano_kib": keras_kib,
            "aciertos_pct_sintetico": res_keras["accuracy_pct"],
            "inferencia_media_ms": res_keras["mean_inference_ms"],
            "inferencia_p95_ms": res_keras["p95_inference_ms"],
            "cumple_presupuesto_256kib_100ms": (keras_kib <= 256.0 and res_keras["mean_inference_ms"] <= 100.0),
        },
        {
            "version_modelo": "LiteRT / TFLite float32 (.tflite)",
            "precision_datos": "float32",
            "tamano_kib": f32_kib,
            "aciertos_pct_sintetico": res_f32["accuracy_pct"],
            "inferencia_media_ms": res_f32["mean_inference_ms"],
            "inferencia_p95_ms": res_f32["p95_inference_ms"],
            "cumple_presupuesto_256kib_100ms": (f32_kib <= 256.0 and res_f32["mean_inference_ms"] <= 100.0),
        },
        {
            "version_modelo": "LiteRT / TFLite INT8 (.tflite)",
            "precision_datos": "int8",
            "tamano_kib": int8_kib,
            "aciertos_pct_sintetico": res_int8["accuracy_pct"],
            "inferencia_media_ms": res_int8["mean_inference_ms"],
            "inferencia_p95_ms": res_int8["p95_inference_ms"],
            "cumple_presupuesto_256kib_100ms": (int8_kib <= 256.0 and res_int8["mean_inference_ms"] <= 100.0),
        },
    ])
    comp_df.to_csv(OUT_DIR / "comparacion_modelos_ej2.csv", index=False)

    # Ejemplo comparativo de prediccion de las 3 versiones sobre muestras de prueba
    sample_indices = [0, 15, 40, 55, 80, 105]
    sample_rows = []
    for idx in sample_indices:
        if idx >= len(rec_test):
            continue
        rec = rec_test[idx]
        sample_rows.append({
            "archivo": Path(rec["relative_path"]).name,
            "clase_real_sintetica": rec["class_label"],
            "pred_keras": CLASSES[int(res_keras["preds"][idx])],
            "conf_keras": round(float(np.max(res_keras["probs"][idx])), 4),
            "pred_tflite_float32": CLASSES[int(res_f32["preds"][idx])],
            "conf_tflite_float32": round(float(np.max(res_f32["probs"][idx])), 4),
            "pred_tflite_int8": CLASSES[int(res_int8["preds"][idx])],
            "conf_tflite_int8": round(float(np.max(res_int8["probs"][idx])), 4),
        })
    pd.DataFrame(sample_rows).to_csv(OUT_DIR / "ejemplo_comparacion_prediccion.csv", index=False)

    # Reporte de clasificacion textual
    rep_lines = [
        "=== REPORTE DE CLASIFICACION EJERCICIO 2 (DATOS SINTETICOS) ===",
        f"Equipo de medicion: {platform.platform()} | Python {platform.python_version()} | TF {tf.__version__}",
        f"Parametros totales CNN: {model.count_params()}",
        "",
        "--- Keras (.keras) ---",
        classification_report(y_test, res_keras["preds"], target_names=CLASSES, digits=4),
        "--- TFLite float32 ---",
        classification_report(y_test, res_f32["preds"], target_names=CLASSES, digits=4),
        "--- TFLite INT8 ---",
        classification_report(y_test, res_int8["preds"], target_names=CLASSES, digits=4),
    ]
    (OUT_DIR / "reporte_clasificacion_ej2.txt").write_text("\n".join(rep_lines), encoding="utf-8")

    # Grafica 1: Curvas de entrenamiento
    hist = history.history
    epochs_range = range(1, len(hist["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.plot(epochs_range, hist["accuracy"], "o-", label="Entrenamiento (S1+S2)")
    ax1.plot(epochs_range, hist["val_accuracy"], "s-", label="Validacion (S3)")
    ax1.set_title("Exactitud de entrenamiento (Datos Sinteticos)")
    ax1.set_xlabel("Epoca")
    ax1.set_ylabel("Accuracy")
    ax1.grid(alpha=0.35)
    ax1.legend()

    ax2.plot(epochs_range, hist["loss"], "o-", label="Perdida Entrenamiento")
    ax2.plot(epochs_range, hist["val_loss"], "s-", label="Perdida Validacion")
    ax2.set_title("Perdida de entrenamiento (Datos Sinteticos)")
    ax2.set_xlabel("Epoca")
    ax2.set_ylabel("Loss")
    ax2.grid(alpha=0.35)
    ax2.legend()
    fig.suptitle("Ejercicio 2: Curvas de entrenamiento CNN compacta (NO validacion real de laboratorio)", fontsize=11)
    fig.tight_layout()
    fig.savefig(EVID_TRAIN_DIR / "ej2_curvas_entrenamiento.png", dpi=160)
    plt.close(fig)

    # Grafica 2: Matrices de confusion lado a lado (Keras, TFLite float32, TFLite INT8)
    short_cls = ["LIBRE", "OCUPADO", "MANTEN."]
    fig_cm, axes_cm = plt.subplots(1, 3, figsize=(13.8, 4.4))
    for ax, title, preds_arr in zip(
        axes_cm,
        [
            f"Keras (.keras)\nAcc={res_keras['accuracy_pct']}%",
            f"TFLite float32\nAcc={res_f32['accuracy_pct']}%",
            f"TFLite INT8\nAcc={res_int8['accuracy_pct']}%",
        ],
        [res_keras["preds"], res_f32["preds"], res_int8["preds"]],
    ):
        cm = confusion_matrix(y_test, preds_arr)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_cls,
            yticklabels=short_cls,
            ax=ax,
        )
        ax.tick_params(axis="y", rotation=0, labelsize=9)
        ax.tick_params(axis="x", rotation=0, labelsize=9)
        ax.set_title(title)
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real (Sintetico)")
    fig_cm.suptitle("Ejercicio 2: Matrices de confusion en sesion_4 (120 recortes sinteticos)", fontsize=11)
    fig_cm.tight_layout(w_pad=2.5)
    fig_cm.savefig(EVID_TRAIN_DIR / "ej2_matrices_confusion.png", dpi=160)
    plt.close(fig_cm)

    # Grafica 3: Comparacion de tamano (KiB) y latencia (ms) frente al presupuesto 256 KiB / 100 ms
    fig_cmp, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(11, 4.3))
    labels_short = ["Keras", "TFLite float32", "TFLite INT8"]
    sizes = [keras_kib, f32_kib, int8_kib]
    times = [res_keras["mean_inference_ms"], res_f32["mean_inference_ms"], res_int8["mean_inference_ms"]]
    colors = ["#5c7cfa", "#20c997", "#2b8a6e"]

    bars_s = ax_s.bar(labels_short, sizes, color=colors)
    ax_s.axhline(256.0, color="crimson", linestyle="--", label="Limite 256 KiB")
    ax_s.set_title("Tamano del artefacto (KiB)")
    ax_s.set_ylabel("KiB")
    ax_s.set_ylim(0, max(290.0, max(sizes) * 1.18))
    ax_s.legend()
    ax_s.grid(axis="y", alpha=0.35)
    for b in bars_s:
        ax_s.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                      xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    bars_t = ax_t.bar(labels_short, times, color=colors)
    ax_t.set_title("Tiempo medio de inferencia en PC (ms)")
    ax_t.set_ylabel("ms / imagen")
    ax_t.set_ylim(0, max(times) * 1.25)
    ax_t.grid(axis="y", alpha=0.35)
    for b in bars_t:
        ax_t.annotate(f"{b.get_height():.3f} ms", (b.get_x() + b.get_width() / 2, b.get_height()),
                      xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    fig_cmp.suptitle("Ejercicio 2: Comparacion de tamano y latencia (presupuesto: <=256 KiB y <=100 ms)", fontsize=11)
    fig_cmp.tight_layout()
    fig_cmp.savefig(EVID_TRAIN_DIR / "ej2_comparacion_modelos.png", dpi=160)
    plt.close(fig_cmp)

    summary = {
        "data_origin": "SINTETICO_GENERADO_PC",
        "tensorflow_version": tf.__version__,
        "input_shape": [64, 64, 3],
        "preprocessing": "RGB resize 64x64, normalizado [0.0, 1.0] float32 (cuantizado a int8 con scale/zero_point en modelo INT8)",
        "cnn_params": int(model.count_params()),
        "epochs_trained": len(hist["accuracy"]),
        "history": {
            "accuracy": [round(float(v), 4) for v in hist["accuracy"]],
            "val_accuracy": [round(float(v), 4) for v in hist["val_accuracy"]],
            "loss": [round(float(v), 4) for v in hist["loss"]],
            "val_loss": [round(float(v), 4) for v in hist["val_loss"]],
        },
        "confusion_matrices": {
            "labels": list(CLASSES),
            "keras": confusion_matrix(y_test, res_keras["preds"]).tolist(),
            "tflite_float32": confusion_matrix(y_test, res_f32["preds"]).tolist(),
            "tflite_int8": confusion_matrix(y_test, res_int8["preds"]).tolist(),
        },
        "leakage_checks": leakage_report,
        "comparison": comp_df.to_dict(orient="records"),
        "tensor_inspection": tensor_info,
    }
    with (OUT_DIR / "resumen_ej2.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nTabla comparativa (datos sinteticos):")
    print(comp_df.to_string(index=False))
    print("\nInspeccion de tensores TFLite:")
    print(json.dumps(tensor_info, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_exercise_2()
