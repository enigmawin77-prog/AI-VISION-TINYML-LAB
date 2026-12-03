# Manual de Ejecución – Proyecto Semana 16 (Orden Paso a Paso)

Ejecute todos los comandos desde la carpeta raíz `SEMANA_16_VISION_COMPUTADORA_TINYML`.

---

## Etapa 1: Generación de Datos Sintéticos (Ejercicios 1 y 2)
```powershell
python generador_imagenes.py
```
**Salidas esperadas:**
- `datos/ej1_escenas_prueba/`: 12 escenas (`frontal_01..04.png`, `oblicua_01..04.png`, `iluminacion_01..04.png`), `etiquetas_referencia_ej1.csv` y `metadatos_escenas_ej1.csv`.
- `datos/ej2_recortes_tarjetas/`: 480 recortes en `sesion_1..sesion_4` (40 por clase y sesión) y `dataset_manifest_ej2.csv`.

---

## Etapa 2: Ejercicio 1 – Inspección Visual con OpenCV
```powershell
python ejercicio1_opencv/ejercicio1_opencv.py
```
**Salidas esperadas en `ejercicio1_opencv/salidas/` y `evidencias/pruebas_pc/`:**
- `detalle_48_estados_ej1.csv`, `resumen_escenas_ej1.csv`, `comparacion_configuraciones_ej1.csv`, `resumen_ej1.json`.
- 12 imágenes rotuladas en `ejercicio1_opencv/salidas/escenas_rotuladas/`.
- Gráficas `ej1_comparacion_configuraciones.png` y `ej1_casos_dificiles.png`.

---

## Etapa 3: Ejercicio 2 – Entrenamiento CNN y Cuantización TFLite
### Opción A – Script reproducible local
```powershell
python ejercicio2_tensorflow/ejercicio2_entrenamiento.py
```
### Opción B – Reconstrucción y ejecución completa del Notebook Colab
```powershell
python ejercicio2_tensorflow/crear_y_ejecutar_notebook.py
```
**Salidas esperadas:**
- `ejercicio2_tensorflow/modelos/`: `modelo_tarjetas_keras.keras`, `modelo_tarjetas_float32.tflite`, `modelo_tarjetas_int8.tflite`.
- `ejercicio2_tensorflow/salidas/`: `comparacion_modelos_ej2.csv`, `ejemplo_comparacion_prediccion.csv`, `inspeccion_tensores_tflite.json`, `verificacion_fugas_datos.json`, `reporte_clasificacion_ej2.txt`.
- `evidencias/entrenamiento/`: curvas de entrenamiento, matrices de confusión y comparación de tamaño/latencia.

---

## Etapa 4: Ejercicio 3 – Simulación TinyML (Sin Placa Arduino)
```powershell
python ejercicio3_tinyml/generador_acelerometro.py
python ejercicio3_tinyml/ejercicio3_tinyml.py
```
**Salidas esperadas en `ejercicio3_tinyml/`:**
- `acelerometro.csv` (y copia en `datos/ej3_acelerometro/acelerometro.csv`).
- `movimiento.tflite` (modelo INT8 cuantizado), `modelo.h` y `movimiento.ino`.
- `arduino_sketch/movimiento/` (copia empaquetada para Arduino IDE).
- `salidas/metricas_tinyml_ej3.json`, `salidas/predicciones_prueba_ej3.csv` y `salidas/requisitos_compilacion_arduino.md`.

---

## Etapa 5: Ejercicio 4 – Sistema Multiproceso Edge y Fog + Tablero Web
### Ejecución automatizada completa (3 escenarios, incluido corte real de 31 s)
```powershell
python ejercicio4_edge_fog/ejecutar_pruebas_edge_fog.py
```
*(Demora ~65 segundos porque ejecuta una interrupción real de 31 segundos del Servidor Fog mientras los nodos Edge encolan eventos en SQLite y luego se recuperan automáticamente).*

### Ejecución manual interactiva en terminales separadas (para observar en vivo en el navegador)
- Terminal 1 (Servidor Fog): `python ejercicio4_edge_fog/fog_server.py --port 8096`
- Terminal 2 (Edge Visual): `python ejercicio4_edge_fog/edge_visual_node.py --total-events 20 --interval 2.0`
- Terminal 3 (Edge Movimiento): `python ejercicio4_edge_fog/edge_motion_node.py --total-events 15 --interval 2.5`
- Abra en su navegador: `http://127.0.0.1:8096/`

---

## Etapa 6: Regeneración de Evidencias, Informe Word y Presentación
```powershell
python evidencias/generar_evidencias_y_registro.py
python docs/generar_informe_y_presentacion.py
```

---

## Fase 3: Plataforma Web Integral (`SEMANA 16 – AI VISION & TINYML LAB`)

1. **Instalar dependencias:** `pip install -r requirements.txt`
2. **Iniciar el servidor:** doble clic en `iniciar_plataforma.bat` o desde consola dentro de `SEMANA_16_VISION_COMPUTADORA_TINYML`:
   ```bat
   python plataforma_web\app.py
   ```
3. **Abrir en el navegador:** `http://127.0.0.1:8000/`
4. **Ejecutar cada módulo desde la web:**
   - **Ejercicio 1 (OpenCV):** sube una imagen o elige una escena, marca `P01..P04` y pulsa **REALIZAR PRUEBA**.
   - **Ejercicio 2 (TensorFlow):** pulsa **ENTRENAR MODELO**, **CONVERTIR A TFLITE** y prueba el clasificador con cualquier recorte o imagen cargada.
   - **Ejercicio 3 (TinyML):** genera señales X/Y/Z, entrena el modelo y prueba ventanas de `sesion_4` (siempre bajo el aviso `SIMULACIÓN EN COMPUTADORA – ARDUINO FÍSICO NO CONECTADO`).
   - **Ejercicio 4 (Edge & Fog):** inicia/detiene procesos reales, genera eventos, simula cortes de 30 s, comprueba duplicados o pulsa **EJECUTAR PRUEBA COMPLETA**.
   - **Centro de Pruebas:** ejecuta validaciones individuales o completas y exporta el reporte CSV/JSON.
5. **Descargar resultados:** usa la sección **Informes y Entregables** para descargar `.docx`, `.pptx`, ZIP de código fuente, modelos `.keras`/`.tflite`, CSVs, evidencias y manuales.
6. **Detener la aplicación:** en la ventana donde corre `app.py`, presiona `Ctrl + C`.
