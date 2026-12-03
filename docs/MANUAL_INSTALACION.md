# Manual de Instalación – Proyecto Semana 16 (PC Local, Google Colab y Arduino Futuro)

## 1. Requisitos de Software en Computadora (PC)
- **Sistema operativo probado:** Windows 11 (compatible con Linux y macOS).
- **Python probado:** `3.14.7` (recomendado Python `3.10+`).
- **Navegador para capturas automatizadas del tablero web:** Google Chrome (para pruebas automatizadas con Selenium; para uso manual sirve cualquier navegador moderno).

### Instalación de dependencias en PC
Desde la carpeta raíz `SEMANA_16_VISION_COMPUTADORA_TINYML`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Verificación rápida de librerías instaladas:
```powershell
python -c "import cv2, tensorflow, fastapi, uvicorn, docx, pptx, selenium; print('OK:', cv2.__version__, tensorflow.__version__)"
```

---

## 2. Configuración en Google Colab (Ejercicio 2)
1. Abra [Google Colab](https://colab.research.google.com/).
2. Suba el archivo `ejercicio2_tensorflow/ejercicio2_clasificador_colab.ipynb`.
3. Suba la carpeta `datos/ej2_recortes_tarjetas/` a su sesión de Colab (o a Google Drive y descomente `drive.mount` en la celda 2).
   - *Nota:* El notebook también incluye un respaldo automático de generación sintética si se ejecuta de forma aislada en Colab sin subir la carpeta previa.
4. Ejecute **Entorno de ejecución -> Ejecutar todas** (`Runtime -> Run all`). La primera celda instala automáticamente las dependencias necesarias en Colab.

---

## 3. Preparación Futura para Hardware Real (Arduino Nano 33 BLE Sense Rev2)
*(No requerido en la Fase 2 sin hardware; documentado para la fase física posterior).*

1. Instale **Arduino IDE 2.x** o **`arduino-cli`**.
2. En el **Gestor de Placas (Boards Manager)** instale:
   - **`Arduino Mbed OS Nano Boards`** (`arduino:mbed_nano`).
3. En el **Gestor de Librerías (Library Manager)** instale:
   - **`Arduino_BMI270_BMM150`** *(específica para la Rev2; no usar `Arduino_LSM9DS1`, que corresponde a la Rev1)*.
   - **`Chirale_TensorFlowLite`** (o librería LiteRT/TensorFlow Lite Micro compatible con nRF52840 / `AllOpsResolver`).
4. Abra la carpeta `ejercicio3_tinyml/arduino_sketch/movimiento/` (que contiene `movimiento.ino` y `modelo.h` juntos).
