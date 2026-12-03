# Guía para Sustituir las Imágenes Sintéticas por Fotografías Reales de Laboratorio

Esta guía detalla el procedimiento para reemplazar los datos sintéticos de la **Fase 2** (`datos/ej1_escenas_prueba/` y `datos/ej2_recortes_tarjetas/`) por fotografías reales capturadas en el laboratorio físico cuando se disponga de cámara y tarjetas físicas.

---

## 1. Requisitos de Captura Física para el Ejercicio 1 (12 Escenas)

1. **Preparación física de tarjetas y puestos:**
   - Imprima o coloque tarjetas mate (evitar papel brillante para reducir reflejos especulares) con los colores asignados:
     - **Verde (`LIBRE`)**
     - **Rojo (`OCUPADO`)**
     - **Amarillo (`MANTENIMIENTO`)**
   - Delimite un tablero o pared con los 4 puestos **P01, P02, P03 y P04** en disposición 2×2.
   - **Recomendación clave para rectificación oblicua:** coloque un marco oscuro continuo o 4 marcadores fiduciales en las esquinas del tablero para que `detect_board_and_rectify()` detecte automáticamente el cuadrilátero exterior.
2. **Protocolo de las 12 fotografías reales (`1280x720` o superior):**
   - **4 tomas frontales** (`frontal_01.jpg` .. `frontal_04.jpg` o `.png`).
   - **4 tomas oblicuas** (`oblicua_01.jpg` .. `oblicua_04.jpg`), variando el ángulo lateral (~20°–35°) y vertical.
   - **4 tomas con variaciones de iluminación** (`iluminacion_01.jpg` .. `iluminacion_04.jpg`: luz tenue, luz cálida/fría, sombra parcial, luz intensa).
   - **Al menos 2 escenas** con uno o más puestos sin tarjeta (`SIN_SENAL`).
3. **Sustitución de archivos y etiquetas:**
   - Reemplace los archivos en `datos/ej1_escenas_prueba/`.
   - Actualice `datos/ej1_escenas_prueba/etiquetas_referencia_ej1.csv` registrando manualmente el estado real de `P01_esperado` .. `P04_esperado` y cambiando la columna `origen_datos` de `SINTETICO_GENERADO_PC` a `CAPTURA_REAL_LABORATORIO`.
4. **Ajuste geométrico si la disposición física cambia:**
   - En `ejercicio1_opencv/ejercicio1_opencv.py`, ajuste `CANONICAL_SLOT_BOXES` si los puestos físicos están en fila horizontal (`1x4`) en lugar de matriz `2x2`, y verifique los primeros 38 píxeles inferiores (`work = scene_bgr[:h - 38, :]`, que solo se usaba para excluir el cintillo sintético; con fotos reales puede usar la altura completa `scene_bgr` o calibrar manualmente los 4 vértices).
   - Ejecute nuevamente:
     ```bash
     python ejercicio1_opencv/ejercicio1_opencv.py
     ```

---

## 2. Requisitos de Captura Física para el Ejercicio 2 (Recortes en 4 Sesiones)

1. **Separación estricta por sesiones para evitar fugas de datos:**
   - Realice **4 sesiones físicas independientes** (en distintos horarios/días o ubicaciones del laboratorio):
     - `datos/ej2_recortes_tarjetas/sesion_1/` → Entrenamiento (≥ 30 recortes por clase).
     - `datos/ej2_recortes_tarjetas/sesion_2/` → Entrenamiento (≥ 30 recortes por clase).
     - `datos/ej2_recortes_tarjetas/sesion_3/` → Validación (≥ 30 recortes por clase).
     - `datos/ej2_recortes_tarjetas/sesion_4/` → Prueba final (≥ 30 recortes por clase).
   - Asegure que en **cada sesión** existan subcarpetas `LIBRE/`, `OCUPADO/` y `MANTENIMIENTO/`.
2. **Regeneración del manifiesto:**
   - Actualice o genere un manifiesto con rutas relativas, sesión, clase y `sha256` (para verificar cero duplicados entre sesiones) y cambie `data_origin` a `CAPTURA_REAL_LABORATORIO`.
3. **Reentrenamiento en Google Colab o PC:**
   - Ejecute `ejercicio2_tensorflow/ejercicio2_entrenamiento.py` o el notebook `ejercicio2_clasificador_colab.ipynb` apuntando a la nueva carpeta de recortes reales y compare la precisión real de laboratorio contra los resultados preliminares sobre datos sintéticos.
