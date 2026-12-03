# SEMANA 16 – Visión por Computadora, TinyML, Edge-Fog y Plataforma Web (Sin Hardware Físico)

Proyecto integral del taller **Visión por Computadora y TinyML (Semana 16 – Nivel Avanzado)** adaptado para ejecución completa en **computadora (PC) y Google Colab** mediante **datos sintéticos**, dejando preparada la integración futura con cámara física y placa **Arduino Nano 33 BLE Sense Rev2**.

> **DISTINCIÓN METODOLÓGICA CRÍTICA:**  
> Todos los conjuntos de imágenes (Ejercicios 1 y 2) y señales de acelerómetro (Ejercicio 3) son **datos sintéticos creados por computadora**. Las métricas de exactitud corresponden a validación sobre datos sintéticos y **no representan validación física de laboratorio**. Las pruebas ejecutadas en PC (OpenCV, TensorFlow/TFLite y sistema multiproceso Edge-Fog) sí fueron ejecutadas y verificadas en computadora real; la compilación, RAM/Flash real e inferencia física sobre placa Arduino permanecen en estado **Prueba física pendiente**.

---

## Estructura del Proyecto

```text
SEMANA_16_VISION_COMPUTADORA_TINYML/
├── README.md
├── requirements.txt
├── generador_imagenes.py                    # Generador sintetico OpenCV (Ej1 y Ej2)
├── datos/
│   ├── README_DATOS_SINTETICOS.md
│   ├── ej1_escenas_prueba/                  # 12 escenas sinteticas (48 estados) + CSVs
│   ├── ej2_recortes_tarjetas/               # 480 recortes en 4 sesiones + manifest CSV
│   └── ej3_acelerometro/acelerometro.csv    # 360 ventanas sinteticas X/Y/Z (4 sesiones)
├── ejercicio1_opencv/
│   ├── ejercicio1_opencv.py                 # Compara Config. A (Baseline) vs Config. B (Homografia+CLAHE+LAB)
│   └── salidas/                             # CSVs de 48 estados y 12 escenas rotuladas
├── ejercicio2_tensorflow/
│   ├── ejercicio2_clasificador_colab.ipynb  # Notebook ejecutable en Google Colab y local
│   ├── ejercicio2_entrenamiento.py          # Entrenamiento CNN + exportacion float32 / INT8
│   ├── crear_y_ejecutar_notebook.py         # Generador/ejecutor automatizado del .ipynb
│   ├── modelos/                             # .keras, .tflite float32 y .tflite INT8
│   └── salidas/                             # Comparacion KiB/ms, inspeccion de tensores, anti-fuga
├── ejercicio3_tinyml/
│   ├── generador_acelerometro.py            # Generador sintetico de ventanas 50 Hz (1.0 s)
│   ├── ejercicio3_tinyml.py                 # Entrenamiento TinyML y exportacion embebida
│   ├── movimiento.tflite                    # Modelo cuantizado INT8 (8.49 KiB)
│   ├── modelo.h                             # Arreglo C alignas(16) para microcontrolador
│   ├── movimiento.ino                       # Sketch objetivo para Arduino Nano 33 BLE Sense Rev2
│   ├── acelerometro.csv                     # Copia local del dataset sintetico
│   ├── arduino_sketch/movimiento/           # Carpeta lista para Arduino IDE (.ino + .h)
│   └── salidas/                             # Metricas PC, predicciones y guia de compilacion
├── ejercicio4_edge_fog/
│   ├── common_schema.py                     # Esquema JSON y cola SQLite persistente en Edge
│   ├── fog_server.py                        # Servidor FastAPI + SQLite + Tablero Web
│   ├── edge_visual_node.py                  # Nodo Edge visual (OpenCV + TFLite INT8)
│   ├── edge_motion_node.py                  # Nodo Edge movimiento (TinyML movimiento.tflite)
│   ├── ejecutar_pruebas_edge_fog.py         # Suite multiproceso (estable, corte 31s, deduplicacion)
│   ├── templates/dashboard.html             # Interfaz web en tiempo real
│   └── salidas/                             # fog_data.db, colas Edge y CSV/JSON de pruebas
├── evidencias/
│   ├── registro_evidencias.csv / .md        # Inventario clasificado en 4 categorias
│   ├── simulacion/                          # Muestras sinteticas y senales X/Y/Z
│   ├── entrenamiento/                       # Curvas, matrices de confusion, comparativas
│   ├── pruebas_pc/                          # Tablero web real, rotulaciones, topologia, latencias
│   └── capturas_consola/                    # Salidas reales capturadas de ejecucion en PC
├── docs/
│   ├── MANUAL_INSTALACION.md
│   ├── MANUAL_EJECUCION.md
│   ├── GUIA_SUSTITUCION_IMAGENES_REALES.md
│   ├── LISTA_VERIFICACION.md
│   ├── INFORME_FINAL_SEMANA_16.docx
│   └── PRESENTACION_SEMANA_16.pptx
├── plataforma_web/                          # Fase 3: Plataforma Web Integral (FastAPI + Bootstrap + Plotly)
│   ├── app.py                               # Servidor web principal (puerto 8000)
│   ├── services.py, job_runner.py, process_manager.py, platform_db.py
│   ├── test_backend_api.py, test_plataforma_e2e.py
│   ├── templates/index.html
│   └── static/ (css/app.css, js/app.js)
├── .gitignore                               # Exclusion de caches Python, locks Word y temporales
├── iniciar_plataforma.bat                   # Lanzador directo en Windows para la plataforma web
├── menu_pruebas.bat                         # Menu interactivo de consola
└── verificar_proyecto.py                    # Auditoria automatizada de archivos y salidas
```

---

## Fase 3 – Plataforma Web Integral (`SEMANA 16 – AI VISION & TINYML LAB`)
1. Instale dependencias: `pip install -r requirements.txt`
2. Inicie la plataforma con doble clic en `iniciar_plataforma.bat` o ejecutando:
   ```bat
   cd /d C:\Users\Lab301pc03\Downloads\TAREA9\SEMANA_16_VISION_COMPUTADORA_TINYML
   python plataforma_web\app.py
   ```
3. Abra en su navegador: **`http://127.0.0.1:8000/`**
4. Para detener la plataforma: presione `Ctrl + C` en la terminal (y use **Detener Todos** en Ejercicio 4 si dejó nodos activos).

---

## Resumen de Resultados Verificados (Datos Sintéticos y Ejecución en PC)

| Ejercicio | Alcance Verificado en PC / Colab | Resultados Observados | Estado Físico |
|---|---|---|---|
| **Ej. 1 – OpenCV** | 12 escenas sintéticas (48 estados `P01..P04`) | Config. A: `40/48` (`83.33%`) · Config. B: `48/48` (`100.00%`) | Pendiente captura con cámara real |
| **Ej. 2 – TensorFlow / TFLite** | 480 recortes en 4 sesiones (sin fugas de datos) | `.keras` (`185.55 KiB`, `95.0%`), `float32` (`50.37 KiB`, `95.0%`), `INT8` (`19.16 KiB`, `94.17%`) en `sesion_4` | Pendiente validación con tarjetas reales |
| **Ej. 3 – TinyML** | 360 ventanas sintéticas (`90` prueba `sesion_4`) + simulador 3D en vivo | `movimiento.tflite` INT8 (`8.49 KiB`), `95.56%` (`86/90`), `0.0124 ms` en CPU PC | **Pendiente** compilación e inferencia en **Nano 33 BLE Sense Rev2** |
| **Ej. 4 – Edge & Fog** | 3 procesos reales en PC + SQLite + animación en tiempo real | `32` eventos únicos (`32/32`), corte real `31.01 s` (`17` encolados, recuperación en `1428.17 ms`), `3/3` duplicados bloqueados, media ACK `30.352 ms` | Pendiente lectura serial USB desde Arduino real |
| **Fase 3 – Web** | Dashboard FastAPI (`AI VISION & TINYML LAB`) + Chrome/Selenium | 7 secciones operativas, simulador 3D, animación Edge→Fog→SQLite, Centro de Pruebas y 10 descargas (`0` errores JS) | En uso en PC (`iniciar_plataforma.bat`) |

---

## Documentación Principal
- [Manual de Instalación](docs/MANUAL_INSTALACION.md)
- [Manual de Ejecución](docs/MANUAL_EJECUCION.md)
- [Guía para Sustituir Imágenes Sintéticas por Reales](docs/GUIA_SUSTITUCION_IMAGENES_REALES.md)
- [Lista de Verificación de los 4 Ejercicios](docs/LISTA_VERIFICACION.md)
- [Registro Clasificado de Evidencias](evidencias/registro_evidencias.md)
- Informe editable: `docs/INFORME_FINAL_SEMANA_16.docx` (incluye Fases 2 y 3, 15 figuras)
- Presentación: `docs/PRESENTACION_SEMANA_16.pptx` (14 diapositivas 16:9)
