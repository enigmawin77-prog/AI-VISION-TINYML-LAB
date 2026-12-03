# Aviso sobre Datos Sintéticos (Simulación por Computadora)

Todos los archivos contenidos en la carpeta `datos/` fueron **generados sintéticamente por computadora** mediante scripts en Python (`generador_imagenes.py` y `generador_acelerometro.py`) como parte de la **Fase 2 sin hardware físico**.

## Clasificación de origen de datos
- `ej1_escenas_prueba/`: 12 escenas sintéticas de 4 puestos (`P01` a `P04`) generadas con OpenCV y NumPy. **NO son fotografías reales tomadas en un laboratorio.**
- `ej2_recortes_tarjetas/`: 480 recortes sintéticos en 4 sesiones (`sesion_1` a `sesion_4`) con 40 imágenes por clase (`LIBRE`, `OCUPADO`, `MANTENIMIENTO`) en cada sesión. **NO provienen de una cámara física real.**
- `ej3_acelerometro/`: Señales sintéticas de acelerómetro de 3 ejes (`X`, `Y`, `Z`) en 3 sesiones para las clases `Reposo horizontal`, `Inclinacion sostenida` y `Oscilacion`. **NO provienen de un sensor BMI270/LSM9DS1 físico en Arduino.**

## Reemplazo futuro por datos reales
Para sustituir estos datos por capturas físicas reales de laboratorio, siga el documento `docs/GUIA_SUSTITUCION_IMAGENES_REALES.md`.
