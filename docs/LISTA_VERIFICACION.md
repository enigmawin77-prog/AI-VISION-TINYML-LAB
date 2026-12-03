# Lista de Verificación – Proyecto Semana 16 (Fases 2 y 3 Sin Hardware Físico)

Leyenda de estado:
- **[VERIFICADO EN PC / COLAB]**: Código ejecutado, medido y comprobado en computadora / notebook.
- **[SIMULACIÓN]**: Basado en datos sintéticos generados por computadora (no fotografías ni sensores físicos reales).
- **[PENDIENTE FÍSICO]**: Requiere cámara o placa física `Arduino Nano 33 BLE Sense Rev2` para validación real de laboratorio.

---

## Generación Automática de Imágenes
- [x] **[VERIFICADO EN PC · SIMULACIÓN]** Script `generador_imagenes.py` con Python + OpenCV.
- [x] **[VERIFICADO EN PC · SIMULACIÓN]** Clases implementadas: `LIBRE` (verde), `OCUPADO` (rojo), `MANTENIMIENTO` (amarillo) y `SIN_SENAL`.
- [x] **[VERIFICADO EN PC · SIMULACIÓN]** Variaciones aplicadas: tamaño, rotación, perspectiva, brillo, contraste, sombras, fondos y posición.
- [x] **[VERIFICADO EN PC · SIMULACIÓN]** 12 escenas de prueba (`4` frontales, `4` oblicuas, `4` iluminación diferente) con puestos `P01..P04` y falta de tarjeta en 5 escenas (`frontal_03`, `oblicua_02`, `oblicua_04`, `iluminacion_03`, `iluminacion_04`).
- [x] **[VERIFICADO EN PC · SIMULACIÓN]** Etiquetas manuales de referencia guardadas en `etiquetas_referencia_ej1.csv` identificando explícitamente los datos como sintéticos.

## Ejercicio 1 – OpenCV
- [x] **[VERIFICADO EN PC]** Consignadas versiones reales: Python `3.14.7`, OpenCV `5.0.0`.
- [x] **[VERIFICADO EN PC]** Delimitación `P01..P04` y rectificación geométrica por homografía para tomas oblicuas.
- [x] **[VERIFICADO EN PC]** Comparación de 2 configuraciones sobre 48 estados (`Config A: 40/48 = 83.33%` vs `Config B: 48/48 = 100.00%`).
- [x] **[VERIFICADO EN PC]** Análisis de 2 casos difíciles (`oblicua_01.png` e `iluminacion_01.png`) y justificación de Config. B.
- [x] **[VERIFICADO EN PC]** Imágenes rotuladas (`12` en salidas y `4` seleccionadas en `evidencias/pruebas_pc/`), CSV de 48 estados y guía de sustitución por fotografías reales (`docs/GUIA_SUSTITUCION_IMAGENES_REALES.md`).
- [ ] **[PENDIENTE FÍSICO]** Repetir captura y evaluación con 12 fotografías reales tomadas en laboratorio.

## Ejercicio 2 – TensorFlow y LiteRT (TFLite)
- [x] **[VERIFICADO EN PC / COLAB]** 480 recortes sintéticos en 4 sesiones independientes (`sesion_1`, `sesion_2` -> entrenamiento; `sesion_3` -> validación; `sesion_4` -> prueba).
- [x] **[VERIFICADO EN PC / COLAB]** Notebook `ejercicio2_clasificador_colab.ipynb` ejecutado con instalación de dependencias, verificación de clases, curvas, matrices de confusión y tabla comparativa.
- [x] **[VERIFICADO EN PC / COLAB]** Controles anti-fuga de datos (disjunción de sesiones, rutas y hashes SHA-256 = `0` solapamientos).
- [x] **[VERIFICADO EN PC]** Exportación e inspección de tensores de `.keras` (`185.55 KiB`), `float32.tflite` (`50.37 KiB`) e `int8.tflite` (`19.16 KiB`), con exactitud en `sesion_4` sintética (`95.0%` Keras/`float32` y `94.17%` `INT8`) y latencias sub-milisegundo en TFLite PC.
- [x] **[VERIFICADO EN PC]** Evaluación frente a presupuesto didáctico (`<= 256 KiB` y `<= 100 ms`) y distinción explícita entre métricas sintéticas y validación real.
- [ ] **[PENDIENTE FÍSICO]** Reentrenar y medir desempeño sobre fotografías reales de laboratorio.

## Ejercicio 3 – TinyML sin Arduino
- [x] **[VERIFICADO EN PC · SIMULACIÓN]** Señales sintéticas de 3 ejes (`X`, `Y`, `Z`) en 4 sesiones (`360` ventanas totales: `120` por clase, `50 Hz`, `1.0 s`), registradas en `acelerometro.csv`.
- [x] **[VERIFICADO EN PC]** Entrenamiento y exportación de `movimiento.tflite` (`8,696 bytes = 8.49 KiB`), `modelo.h` y `movimiento.ino`.
- [x] **[VERIFICADO EN PC]** Matriz de confusión sobre `sesion_4` (`90` ventanas sintéticas, `95.56%` de exactitud = `86/90`) y latencia media en PC (`0.0124 ms`).
- [x] **[VERIFICADO EN PC]** Documentación técnica de placa objetivo de referencia (**Arduino Nano 33 BLE Sense Rev2** – nRF52840, 256 KB RAM, 1 MB Flash, sensor `BMI270` con `Arduino_BMI270_BMM150`), aclarando que es una selección de desarrollo no comprobada físicamente.
- [ ] **[PENDIENTE FÍSICO]** Compilar con Arduino IDE / `arduino-cli` para obtener RAM/Flash real del binario y validar inferencia serial en vivo con placa física.

## Ejercicio 4 – Sistema Edge y Fog
- [x] **[VERIFICADO EN PC]** Procesos diferenciados ejecutados en PC: `fog_server.py` (FastAPI + SQLite + Tablero Web), `edge_visual_node.py` (OpenCV + `modelo_tarjetas_int8.tflite`) y `edge_motion_node.py` (`movimiento.tflite`).
- [x] **[VERIFICADO EN PC]** Eventos JSON con `event_id` UUID único, origen, marca temporal, resultado, confianza y `station_code` cuando corresponde.
- [x] **[VERIFICADO EN PC]** Cola persistente en SQLite en Edge, confirmación ACK y prevención idempotente de duplicados en Fog (`PRIMARY KEY` sobre `event_id`).
- [x] **[VERIFICADO EN PC]** Prueba de conexión estable, corte real del servidor Fog durante `31.01 s` (`17` eventos encolados en Edge, recuperación automática en `1428.17 ms`), reenvío duplicado (`3/3` bloqueados) y `32/32` eventos únicos confirmados (`media ACK = 30.352 ms`).
- [x] **[VERIFICADO EN PC]** Capturas reales del tablero web en Chrome headless (`ej4_tablero_conexion_estable.png` y `ej4_tablero_recuperado.png`).
- [ ] **[PENDIENTE FÍSICO]** Conectar lectura serial real del Arduino Nano 33 BLE Sense Rev2 al nodo Edge de movimiento.

## Fase 3 – Plataforma Web (`SEMANA 16 – AI VISION & TINYML LAB`) y Entregables
- [x] **[VERIFICADO EN PC]** Plataforma web FastAPI + Bootstrap + Plotly (`plataforma_web/app.py` + `iniciar_plataforma.bat`) con los 4 ejercicios interactivos, Centro de Pruebas reales y 10 descargas.
- [x] **[VERIFICADO EN PC]** Simulador 3D de placa Arduino Nano 33 BLE Sense Rev2 con Prueba Automática en Vivo (Ej. 3) bajo aviso `SIMULACIÓN EN COMPUTADORA – ARDUINO FÍSICO NO CONECTADO`.
- [x] **[VERIFICADO EN PC]** Animación en tiempo real Edge → Escudo UUID Fog → SQLite (`#ej4-flow-canvas`, Ej. 4) y suite Selenium `test_plataforma_e2e.py` (7/7 vistas, `0` errores JS).
- [x] **[VERIFICADO EN PC]** Registro de evidencias clasificado (`evidencias/registro_evidencias.csv` y `.md`, `EV-01` a `EV-25`).
- [x] **[VERIFICADO EN PC]** `README.md`, `MANUAL_INSTALACION.md`, `MANUAL_EJECUCION.md`, `GUIA_SUSTITUCION_IMAGENES_REALES.md` y `LISTA_VERIFICACION.md`.
- [x] **[VERIFICADO EN PC]** Informe final editable en Word (`docs/INFORME_FINAL_SEMANA_16.docx`, 15 figuras) y presentación en PowerPoint (`docs/PRESENTACION_SEMANA_16.pptx`, 14 diapositivas).
