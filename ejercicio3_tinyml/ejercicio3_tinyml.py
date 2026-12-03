"""
Ejercicio 3 - Clasificacion de movimiento con TinyML (Simulacion sin hardware Arduino).
Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML

Entrena un clasificador compacto de ventanas de acelerometro (50 muestras x 3 ejes)
para distinguir:
  0: Reposo horizontal
  1: Inclinacion sostenida
  2: Oscilacion

Exporta:
  - movimiento.tflite (cuantizado INT8 para microcontroladores)
  - modelo.h (arreglo C alignas(16) listo para #include)
  - movimiento.ino (sketch objetivo para Arduino Nano 33 BLE Sense Rev2)
  - salidas/metricas_tinyml_ej3.json y salidas/requisitos_compilacion_arduino.md

IMPORTANTE:
No dispone de placa fisica Arduino Nano 33 BLE Sense Rev2; la revision es una
seleccion de desarrollo de referencia y NO un hardware comprobado. No se reportan
metricas inventadas de compilacion, RAM ni Flash en placa real.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


BASE_DIR = Path(__file__).resolve().parent.parent
EJ3_DIR = Path(__file__).resolve().parent
CSV_PATH = EJ3_DIR / "acelerometro.csv"
OUT_DIR = EJ3_DIR / "salidas"
ARDUINO_SKETCH_DIR = EJ3_DIR / "arduino_sketch" / "movimiento"
EVID_SIM_DIR = BASE_DIR / "evidencias" / "simulacion"
EVID_TRAIN_DIR = BASE_DIR / "evidencias" / "entrenamiento"

CLASSES = ("Reposo horizontal", "Inclinacion sostenida", "Oscilacion")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
WINDOW_SAMPLES = 50
NUM_AXES = 3
SEED = 202633


def load_windows_from_csv(csv_path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]:
    df = pd.read_csv(csv_path)
    splits: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}

    # Verificar que no haya solapamiento de window_id ni session entre splits
    sess_by_split = {sp: set(df[df["split"] == sp]["session"].unique()) for sp in ("train", "val", "test")}
    assert len(sess_by_split["train"] & sess_by_split["val"]) == 0
    assert len(sess_by_split["train"] & sess_by_split["test"]) == 0
    assert len(sess_by_split["val"] & sess_by_split["test"]) == 0

    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        xs, ys, wids = [], [], []
        for wid, grp in sub.groupby("window_id", sort=False):
            grp_s = grp.sort_values("sample_idx")
            arr = grp_s[["ax_g", "ay_g", "az_g"]].to_numpy(dtype=np.float32)
            assert arr.shape == (WINDOW_SAMPLES, NUM_AXES), f"Forma invalida en {wid}: {arr.shape}"
            xs.append(arr)
            ys.append(CLASS_TO_IDX[str(grp_s["label"].iloc[0])])
            wids.append(str(wid))
        splits[split_name] = (np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32), wids)
    return splits


def build_tinyml_motion_model() -> tf.keras.Model:
    """
    Arquitectura compacta usando unicamente operadores nucleares estaticos de TensorFlow Lite Micro:
    RESHAPE -> CONV_2D -> MAX_POOL_2D -> MEAN (GlobalAveragePooling2D) -> FULLY_CONNECTED -> SOFTMAX.
    """
    inputs = tf.keras.Input(shape=(WINDOW_SAMPLES, NUM_AXES), name="accel_xyz_50x3")
    x = tf.keras.layers.Reshape((WINDOW_SAMPLES, 1, NUM_AXES))(inputs)
    x = tf.keras.layers.Conv2D(12, (5, 1), padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 1))(x)
    x = tf.keras.layers.Conv2D(20, (5, 1), padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="estado_movimiento")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tinyml_movimiento_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2.0e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def export_c_header(tflite_bytes: bytes, header_path: Path) -> None:
    hex_bytes = [f"0x{b:02x}" for b in tflite_bytes]
    lines = [
        "// Archivo generado automaticamente a partir de movimiento.tflite (Fase 2 - Sin hardware fisico)",
        "// Objetivo de referencia: Arduino Nano 33 BLE Sense Rev2 (nRF52840, BMI270)",
        "#ifndef MODELO_MOVIMIENTO_H_",
        "#define MODELO_MOVIMIENTO_H_",
        "",
        "#include <stdint.h>",
        "",
        "alignas(16) const unsigned char g_movimiento_model_data[] = {",
    ]
    for i in range(0, len(hex_bytes), 12):
        chunk = ", ".join(hex_bytes[i : i + 12])
        suffix = "," if i + 12 < len(hex_bytes) else ""
        lines.append(f"  {chunk}{suffix}")
    lines.extend([
        "};",
        f"const unsigned int g_movimiento_model_data_len = {len(tflite_bytes)};",
        "",
        "#endif  // MODELO_MOVIMIENTO_H_",
        "",
    ])
    header_path.write_text("\n".join(lines), encoding="utf-8")


def write_arduino_sketch(
    ino_path: Path,
    in_scale: float,
    in_zp: int,
    out_scale: float,
    out_zp: int,
    ops_list: List[str],
) -> None:
    ops_comment = ", ".join(ops_list)
    sketch = f"""/*
 * Ejercicio 3 - Prototipo TinyML de clasificacion de movimiento
 * Proyecto: SEMANA_16_VISION_COMPUTADORA_TINYML (Fase 2 - Sin hardware fisico)
 *
 * PLACA OBJETIVO DE REFERENCIA (NO COMPROBADA FISICAMENTE EN ESTA FASE):
 *   - Placa: Arduino Nano 33 BLE Sense Rev2 (seleccion de desarrollo)
 *   - Microcontrolador: Nordic nRF52840 (ARM Cortex-M4F @ 64 MHz)
 *   - Memoria teorica: 256 KB SRAM, 1 MB Flash
 *   - Sensor IMU Rev2: Bosch BMI270 + BMM150 (Libreria: Arduino_BMI270_BMM150)
 *     (Nota: la Rev1 usaba ST LSM9DS1 con Arduino_LSM9DS1)
 *
 * ADVERTENCIA DE TRAZABILIDAD:
 *   Este codigo fue preparado para compilacion futura con Arduino IDE / arduino-cli.
 *   No se ejecutaron pruebas fisicas ni compilacion real en esta computadora sin hardware.
 *
 * Operadores TFLite detectados en movimiento.tflite:
 *   {ops_comment}
 */

#include <Arduino_BMI270_BMM150.h>
#include <TensorFlowLite.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "modelo.h"

namespace {{
constexpr int kSampleRateHz = 50;
constexpr unsigned long kSampleIntervalMs = 1000 / kSampleRateHz;  // 20 ms
constexpr int kWindowSamples = 50;                                  // 1.0 s por ventana
constexpr int kNumAxes = 3;
constexpr int kNumClasses = 3;

// Parametros exactos de cuantizacion INT8 extraidos de movimiento.tflite
constexpr float kInputScale = {in_scale:.10f}f;
constexpr int kInputZeroPoint = {in_zp};
constexpr float kOutputScale = {out_scale:.10f}f;
constexpr int kOutputZeroPoint = {out_zp};

const char* kClassLabels[kNumClasses] = {{
  "Reposo horizontal",
  "Inclinacion sostenida",
  "Oscilacion"
}};

// Arena de tensores estimada para el grafo compacto (ajustar si cambia arquitectura)
constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* tfl_model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;
tflite::AllOpsResolver resolver;
}}  // namespace

void setup() {{
  Serial.begin(115200);
  while (!Serial) {{
    delay(10);
  }}

  Serial.println("=== EJERCICIO 3: TINYML MOVIMIENTO (OBJETIVO NANO 33 BLE SENSE REV2) ===");

  if (!IMU.begin()) {{
    Serial.println("ERROR: No se pudo inicializar el sensor BMI270.");
    while (true) {{
      delay(100);
    }}
  }}

  tfl_model = tflite::GetModel(g_movimiento_model_data);
  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {{
    Serial.println("ERROR: Version de esquema TFLite incompatible.");
    while (true) {{
      delay(100);
    }}
  }}

  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {{
    Serial.println("ERROR: Fallo AllocateTensors() en tensor_arena.");
    while (true) {{
      delay(100);
    }}
  }}

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  Serial.println("Inicializacion completada. Iniciando captura a 50 Hz (ventanas de 1.0 s)...");
}}

static int8_t quantize_accel(float val_g) {{
  int32_t q = static_cast<int32_t>(roundf(val_g / kInputScale)) + kInputZeroPoint;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return static_cast<int8_t>(q);
}}

void loop() {{
  int samples_collected = 0;
  unsigned long last_sample_ms = millis();

  while (samples_collected < kWindowSamples) {{
    unsigned long now = millis();
    if (now - last_sample_ms >= kSampleIntervalMs) {{
      last_sample_ms += kSampleIntervalMs;
      float ax = 0.0f, ay = 0.0f, az = 0.0f;
      if (IMU.accelerationAvailable()) {{
        IMU.readAcceleration(ax, ay, az);
      }}
      int base_idx = samples_collected * kNumAxes;
      input_tensor->data.int8[base_idx + 0] = quantize_accel(ax);
      input_tensor->data.int8[base_idx + 1] = quantize_accel(ay);
      input_tensor->data.int8[base_idx + 2] = quantize_accel(az);
      samples_collected++;
    }}
  }}

  unsigned long t0_us = micros();
  TfLiteStatus invoke_status = interpreter->Invoke();
  unsigned long t1_us = micros();

  if (invoke_status != kTfLiteOk) {{
    Serial.println("ERROR: Fallo en interpreter->Invoke()");
    return;
  }}

  int best_idx = 0;
  float best_prob = -1.0f;
  float probs[kNumClasses];

  for (int c = 0; c < kNumClasses; c++) {{
    float p = (static_cast<int>(output_tensor->data.int8[c]) - kOutputZeroPoint) * kOutputScale;
    probs[c] = p;
    if (p > best_prob) {{
      best_prob = p;
      best_idx = c;
    }}
  }}

  // Formato JSON serial compatible con pasarela hacia Nodo Edge / Servidor Fog
  Serial.print("{{\\"source\\":\\"arduino-nano33-rev2\\",\\"prediction\\":\\"");
  Serial.print(kClassLabels[best_idx]);
  Serial.print("\\",\\"confidence\\":");
  Serial.print(best_prob, 4);
  Serial.print(",\\"inference_us\\":");
  Serial.print(t1_us - t0_us);
  Serial.println("}}");
}}
"""
    ino_path.write_text(sketch, encoding="utf-8")


def write_compilation_guide(guide_path: Path, tflite_size_bytes: int, ops_list: List[str]) -> None:
    content = f"""# Requisitos de Compilación y Prueba Física Posterior (Ejercicio 3)

> **Estado actual:** **PRUEBA FÍSICA PENDIENTE** (No se dispone de placa Arduino en esta fase).  
> La placa objetivo seleccionada para desarrollo es **Arduino Nano 33 BLE Sense Rev2**.

## 1. Especificaciones de la Placa Objetivo de Referencia
- **Placa seleccionada:** Arduino Nano 33 BLE Sense Rev2 *(selección de desarrollo; no comprobada físicamente)*.
- **Microcontrolador:** Nordic nRF52840 (ARM Cortex-M4F @ 64 MHz, FPU).
- **Memoria teórica del MCU:** 256 KB SRAM / 1 MB Flash.
- **Sensor inercial integrado en Rev2:** Bosch **BMI270** (acelerómetro/giroscopio de 6 ejes) + **BMM150** (magnetómetro de 3 ejes).  
  *(Diferencia crítica: la Rev1 original utilizaba `LSM9DS1` con la librería `Arduino_LSM9DS1`; la Rev2 requiere `Arduino_BMI270_BMM150`).*
- **Modelo exportado:** `movimiento.tflite` ({tflite_size_bytes} bytes = {tflite_size_bytes / 1024.0:.2f} KiB) y `modelo.h`.
- **Operadores del grafo cuantizado:** `{', '.join(ops_list)}`.

## 2. Librerías Necesarias para Compilación en Hardware Real
1. **Core de placa (Arduino Board Manager):**
   - `Arduino Mbed OS Nano Boards` (FQBN: `arduino:mbed_nano:nano33ble`).
2. **Librería de captura IMU compatible con Rev2:**
   - `Arduino_BMI270_BMM150` (disponible en el Gestor de Librerías de Arduino).
3. **Motor de inferencia LiteRT / TensorFlow Lite Micro:**
   - `Chirale_TensorFlowLite` (o `Arduino_TensorFlowLite` compatible con Mbed OS / API `AllOpsResolver` y `MicroInterpreter`).

## 3. Pasos para Compilar y Probar con Placa Física (Cuando esté disponible)
### Opción A – Arduino IDE 2.x
1. Abra el proyecto preparado en `ejercicio3_tinyml/arduino_sketch/movimiento/movimiento.ino` (contiene junto a él su copia de `modelo.h`).
2. Seleccione **Tools -> Board -> Arduino Mbed OS Nano Boards -> Arduino Nano 33 BLE**.
3. Instale desde el Library Manager: `Arduino_BMI270_BMM150` y `Chirale_TensorFlowLite`.
4. Pulse **Verify / Compile** y anote el uso real de **Flash (Program storage space)** y **RAM (Dynamic memory)** reportado por el compilador `arm-none-eabi-gcc`.
5. Conecte la placa por USB, cargue el firmware (**Upload**), abra el **Serial Monitor a 115200 baud** y ejecute las tres posturas (reposo horizontal, inclinación sostenida y oscilación), registrando los JSON impresos y la latencia `inference_us`.

### Opción B – `arduino-cli`
```bash
arduino-cli core update-index
arduino-cli core install arduino:mbed_nano
arduino-cli lib install "Arduino_BMI270_BMM150"
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble ejercicio3_tinyml/arduino_sketch/movimiento
arduino-cli upload -p COMx --fqbn arduino:mbed_nano:nano33ble ejercicio3_tinyml/arduino_sketch/movimiento
arduino-cli monitor -p COMx -c baudrate=115200
```
"""
    guide_path.write_text(content, encoding="utf-8")


def plot_sample_signals(splits: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]) -> None:
    """Genera grafica de las senales sinteticas X, Y, Z por cada clase."""
    x_tr, y_tr, _ = splits["train"]
    t_ms = np.arange(WINDOW_SAMPLES) * 20
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    for cls_idx, cls_name in enumerate(CLASSES):
        sample_idx = int(np.where(y_tr == cls_idx)[0][0])
        sig = x_tr[sample_idx]
        ax = axes[cls_idx]
        ax.plot(t_ms, sig[:, 0], label="Eje X (g)", linewidth=1.8)
        ax.plot(t_ms, sig[:, 1], label="Eje Y (g)", linewidth=1.8)
        ax.plot(t_ms, sig[:, 2], label="Eje Z (g)", linewidth=1.8)
        ax.set_title(f"{cls_name}\n(Ventana sintetica 50 Hz, 1.0 s)")
        ax.set_xlabel("Tiempo (ms)")
        if cls_idx == 0:
            ax.set_ylabel("Aceleracion (g)")
        ax.grid(alpha=0.35)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle("Ejercicio 3: Senales sinteticas del acelerometro (NO sensor fisico BMI270)", fontsize=11)
    fig.tight_layout()
    fig.savefig(EVID_SIM_DIR / "ej3_senales_acelerometro_sinteticas.png", dpi=160)
    plt.close(fig)


def run_exercise_3() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARDUINO_SKETCH_DIR.mkdir(parents=True, exist_ok=True)
    EVID_SIM_DIR.mkdir(parents=True, exist_ok=True)
    EVID_TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    splits = load_windows_from_csv(CSV_PATH)
    x_train, y_train, _ = splits["train"]
    x_val, y_val, _ = splits["val"]
    x_test, y_test, wid_test = splits["test"]

    print("=== EJERCICIO 3: TINYML ACELEROMETRO (SIMULACION EN PC) ===")
    print(f"Ventanas -> train={len(x_train)}, val={len(x_val)}, test={len(x_test)}")

    plot_sample_signals(splits)

    perm = np.random.default_rng(SEED).permutation(len(x_train))
    model = build_tinyml_motion_model()
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)
    hist = model.fit(
        x_train[perm],
        y_train[perm],
        validation_data=(x_val, y_val),
        epochs=60,
        batch_size=16,
        callbacks=[es],
        verbose=2,
    )

    # Cuantizacion INT8 para microcontroladores usando SOLO ventanas de entrenamiento
    def rep_gen():
        for i in range(len(x_train)):
            yield [x_train[i : i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()

    tflite_path = EJ3_DIR / "movimiento.tflite"
    tmp_tflite = EJ3_DIR / "movimiento.tflite.tmp"
    tmp_tflite.write_bytes(tflite_bytes)
    os.replace(tmp_tflite, tflite_path)

    # Inspeccion de tensores y operadores (desde memoria para no bloquear el archivo en Windows)
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = float(in_det["quantization"][0]), int(in_det["quantization"][1])
    out_scale, out_zp = float(out_det["quantization"][0]), int(out_det["quantization"][1])

    # Extraer operadores reales del grafo TFLite
    op_details = interp._get_ops_details()
    ops_list = sorted({str(op["op_name"]) for op in op_details})

    # Exportar modelo.h y movimiento.ino
    header_path = EJ3_DIR / "modelo.h"
    export_c_header(tflite_bytes, header_path)
    ino_path = EJ3_DIR / "movimiento.ino"
    write_arduino_sketch(ino_path, in_scale, in_zp, out_scale, out_zp, ops_list)

    # Copiar a carpeta lista para Arduino IDE (arduino_sketch/movimiento/)
    shutil.copy2(header_path, ARDUINO_SKETCH_DIR / "modelo.h")
    shutil.copy2(ino_path, ARDUINO_SKETCH_DIR / "movimiento.ino")

    write_compilation_guide(OUT_DIR / "requisitos_compilacion_arduino.md", len(tflite_bytes), ops_list)

    # Evaluar modelo TFLite INT8 en PC sobre sesion_4 (45 ventanas)
    def prep_in(arr: np.ndarray) -> np.ndarray:
        return np.clip(np.round(arr / in_scale + in_zp), -128, 127).astype(np.int8)

    interp.set_tensor(in_det["index"], prep_in(x_test[0:1]))
    interp.invoke()

    lat_ms: List[float] = []
    preds_int8: List[int] = []
    confs_int8: List[float] = []
    pred_rows: List[dict] = []

    for i in range(len(x_test)):
        inp = prep_in(x_test[i : i + 1])
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], inp)
        interp.invoke()
        raw_out = interp.get_tensor(out_det["index"])[0]
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000.0
        lat_ms.append(ms)
        probs = (raw_out.astype(np.float32) - out_zp) * out_scale
        p_idx = int(np.argmax(probs))
        preds_int8.append(p_idx)
        confs_int8.append(float(probs[p_idx]))
        pred_rows.append({
            "window_id": wid_test[i],
            "real_sintetico": CLASSES[int(y_test[i])],
            "predicho_tflite_int8": CLASSES[p_idx],
            "confianza": round(float(probs[p_idx]), 4),
            "inferencia_pc_ms": round(ms, 4),
            "acierto": int(p_idx == int(y_test[i])),
        })

    pd.DataFrame(pred_rows).to_csv(OUT_DIR / "predicciones_prueba_ej3.csv", index=False)

    acc_test = float(accuracy_score(y_test, preds_int8) * 100.0)
    mean_ms = float(np.mean(lat_ms))
    p95_ms = float(np.percentile(lat_ms, 95))

    # Matriz de confusion
    short_lbls = ["Reposo\nhoriz.", "Inclinacion\nsostenida", "Oscilacion"]
    cm = confusion_matrix(y_test, preds_int8)
    fig_cm, ax_cm = plt.subplots(figsize=(6.2, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        cbar=False,
        xticklabels=short_lbls,
        yticklabels=short_lbls,
        ax=ax_cm,
    )
    ax_cm.tick_params(axis="y", rotation=0)
    ax_cm.set_title(f"Ejercicio 3: Matriz de confusion TFLite INT8 en sesion_4\n({len(y_test)} ventanas sinteticas | Acc={acc_test:.2f}%)")
    ax_cm.set_xlabel("Predicho")
    ax_cm.set_ylabel("Real (Sintetico)")
    fig_cm.tight_layout()
    fig_cm.savefig(EVID_TRAIN_DIR / "ej3_matriz_confusion_tinyml.png", dpi=160)
    plt.close(fig_cm)

    metrics = {
        "data_origin": "SINTETICO_GENERADO_PC",
        "target_board_reference": "Arduino Nano 33 BLE Sense Rev2 (seleccion de desarrollo, NO probada fisicamente)",
        "mcu": "Nordic nRF52840 (ARM Cortex-M4F @ 64 MHz)",
        "mcu_ram_spec_kb": 256,
        "mcu_flash_spec_kb": 1024,
        "imu_sensor_rev2": "Bosch BMI270 + BMM150 (Libreria: Arduino_BMI270_BMM150)",
        "sampling_rate_hz": 50,
        "window_duration_s": 1.0,
        "window_shape": [WINDOW_SAMPLES, NUM_AXES],
        "model_params": int(model.count_params()),
        "tflite_file": "movimiento.tflite",
        "tflite_size_bytes": len(tflite_bytes),
        "tflite_size_kib": round(len(tflite_bytes) / 1024.0, 2),
        "tflite_ops": ops_list,
        "input_quantization": {"scale": in_scale, "zero_point": in_zp, "dtype": "int8"},
        "output_quantization": {"scale": out_scale, "zero_point": out_zp, "dtype": "int8"},
        "pc_evaluation_equipment": f"{platform.platform()} | CPU: {platform.processor()} | Python {platform.python_version()}",
        "test_windows_count": len(y_test),
        "test_accuracy_pct_synthetic": round(acc_test, 2),
        "pc_mean_inference_ms": round(mean_ms, 4),
        "pc_p95_inference_ms": round(p95_ms, 4),
        "physical_compilation_status": "PENDIENTE (sin placa Arduino fisica; no se reporta RAM/Flash compilada real)",
        "confusion_matrix": {
            "labels": list(CLASSES),
            "matrix": cm.tolist(),
        },
        "classification_report": classification_report(y_test, preds_int8, target_names=CLASSES, output_dict=True),
    }
    with (OUT_DIR / "metricas_tinyml_ej3.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"Tamano movimiento.tflite (INT8): {len(tflite_bytes)} bytes ({metrics['tflite_size_kib']} KiB)")
    print(f"Operadores TFLite: {ops_list}")
    print(f"Exactitud en sesion_4 (datos sinteticos, n={len(y_test)}): {acc_test:.2f}%")
    print(f"Latencia media por ventana en PC: {mean_ms:.4f} ms (p95: {p95_ms:.4f} ms)")
    print("Estado fisico: Compilacion e inferencia real en Arduino PENDIENTE (sin hardware).")
    return metrics


if __name__ == "__main__":
    run_exercise_3()
