/*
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
 *   CONV_2D, DELEGATE, FULLY_CONNECTED, MAX_POOL_2D, MEAN, PACK, RESHAPE, SHAPE, SOFTMAX, STRIDED_SLICE
 */

#include <Arduino_BMI270_BMM150.h>
#include <TensorFlowLite.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "modelo.h"

namespace {
constexpr int kSampleRateHz = 50;
constexpr unsigned long kSampleIntervalMs = 1000 / kSampleRateHz;  // 20 ms
constexpr int kWindowSamples = 50;                                  // 1.0 s por ventana
constexpr int kNumAxes = 3;
constexpr int kNumClasses = 3;

// Parametros exactos de cuantizacion INT8 extraidos de movimiento.tflite
constexpr float kInputScale = 0.0106533719f;
constexpr int kInputZeroPoint = -21;
constexpr float kOutputScale = 0.0039062500f;
constexpr int kOutputZeroPoint = -128;

const char* kClassLabels[kNumClasses] = {
  "Reposo horizontal",
  "Inclinacion sostenida",
  "Oscilacion"
};

// Arena de tensores estimada para el grafo compacto (ajustar si cambia arquitectura)
constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* tfl_model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;
tflite::AllOpsResolver resolver;
}  // namespace

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    delay(10);
  }

  Serial.println("=== EJERCICIO 3: TINYML MOVIMIENTO (OBJETIVO NANO 33 BLE SENSE REV2) ===");

  if (!IMU.begin()) {
    Serial.println("ERROR: No se pudo inicializar el sensor BMI270.");
    while (true) {
      delay(100);
    }
  }

  tfl_model = tflite::GetModel(g_movimiento_model_data);
  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: Version de esquema TFLite incompatible.");
    while (true) {
      delay(100);
    }
  }

  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: Fallo AllocateTensors() en tensor_arena.");
    while (true) {
      delay(100);
    }
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  Serial.println("Inicializacion completada. Iniciando captura a 50 Hz (ventanas de 1.0 s)...");
}

static int8_t quantize_accel(float val_g) {
  int32_t q = static_cast<int32_t>(roundf(val_g / kInputScale)) + kInputZeroPoint;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return static_cast<int8_t>(q);
}

void loop() {
  int samples_collected = 0;
  unsigned long last_sample_ms = millis();

  while (samples_collected < kWindowSamples) {
    unsigned long now = millis();
    if (now - last_sample_ms >= kSampleIntervalMs) {
      last_sample_ms += kSampleIntervalMs;
      float ax = 0.0f, ay = 0.0f, az = 0.0f;
      if (IMU.accelerationAvailable()) {
        IMU.readAcceleration(ax, ay, az);
      }
      int base_idx = samples_collected * kNumAxes;
      input_tensor->data.int8[base_idx + 0] = quantize_accel(ax);
      input_tensor->data.int8[base_idx + 1] = quantize_accel(ay);
      input_tensor->data.int8[base_idx + 2] = quantize_accel(az);
      samples_collected++;
    }
  }

  unsigned long t0_us = micros();
  TfLiteStatus invoke_status = interpreter->Invoke();
  unsigned long t1_us = micros();

  if (invoke_status != kTfLiteOk) {
    Serial.println("ERROR: Fallo en interpreter->Invoke()");
    return;
  }

  int best_idx = 0;
  float best_prob = -1.0f;
  float probs[kNumClasses];

  for (int c = 0; c < kNumClasses; c++) {
    float p = (static_cast<int>(output_tensor->data.int8[c]) - kOutputZeroPoint) * kOutputScale;
    probs[c] = p;
    if (p > best_prob) {
      best_prob = p;
      best_idx = c;
    }
  }

  // Formato JSON serial compatible con pasarela hacia Nodo Edge / Servidor Fog
  Serial.print("{\"source\":\"arduino-nano33-rev2\",\"prediction\":\"");
  Serial.print(kClassLabels[best_idx]);
  Serial.print("\",\"confidence\":");
  Serial.print(best_prob, 4);
  Serial.print(",\"inference_us\":");
  Serial.print(t1_us - t0_us);
  Serial.println("}");
}
