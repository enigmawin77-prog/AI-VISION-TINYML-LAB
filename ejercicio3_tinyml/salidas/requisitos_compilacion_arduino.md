# Requisitos de Compilación y Prueba Física Posterior (Ejercicio 3)

> **Estado actual:** **PRUEBA FÍSICA PENDIENTE** (No se dispone de placa Arduino en esta fase).  
> La placa objetivo seleccionada para desarrollo es **Arduino Nano 33 BLE Sense Rev2**.

## 1. Especificaciones de la Placa Objetivo de Referencia
- **Placa seleccionada:** Arduino Nano 33 BLE Sense Rev2 *(selección de desarrollo; no comprobada físicamente)*.
- **Microcontrolador:** Nordic nRF52840 (ARM Cortex-M4F @ 64 MHz, FPU).
- **Memoria teórica del MCU:** 256 KB SRAM / 1 MB Flash.
- **Sensor inercial integrado en Rev2:** Bosch **BMI270** (acelerómetro/giroscopio de 6 ejes) + **BMM150** (magnetómetro de 3 ejes).  
  *(Diferencia crítica: la Rev1 original utilizaba `LSM9DS1` con la librería `Arduino_LSM9DS1`; la Rev2 requiere `Arduino_BMI270_BMM150`).*
- **Modelo exportado:** `movimiento.tflite` (8696 bytes = 8.49 KiB) y `modelo.h`.
- **Operadores del grafo cuantizado:** `CONV_2D, DELEGATE, FULLY_CONNECTED, MAX_POOL_2D, MEAN, PACK, RESHAPE, SHAPE, SOFTMAX, STRIDED_SLICE`.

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
