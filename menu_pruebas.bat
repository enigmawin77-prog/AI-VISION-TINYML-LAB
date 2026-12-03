@echo off
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"

:MENU
cls
echo ============================================================================
echo   SEMANA 16 - VISION POR COMPUTADORA, TINYML Y EDGE-FOG (MODO PC)
echo ============================================================================
echo.
echo   1. Regenerar datos sinteticos (12 escenas Ej1 + 480 recortes Ej2)
echo   2. Ejecutar Ejercicio 1 (OpenCV) y VER las 12 escenas rotuladas en pantalla
echo   3. Ejecutar Ejercicio 2 (Entrenamiento CNN + TFLite float32 e INT8)
echo   4. Ejecutar Ejercicio 3 (Generador acelerometro + TinyML + .tflite/.h/.ino)
echo   5. Ejecutar Ejercicio 4 - Prueba automatica completa (corte 31s + reporte)
echo   6. Ejecutar Ejercicio 4 - Modo EN VIVO en tu navegador (http://127.0.0.1:8096)
echo   7. Verificar todos los archivos y resultados del proyecto
echo   0. Salir
echo.
set /p OPC="Seleccione una opcion (0-7): "

if "%OPC%"=="1" (
    python generador_imagenes.py
    pause
    goto MENU
)
if "%OPC%"=="2" (
    python ejercicio1_opencv\ejercicio1_opencv.py --ver
    pause
    goto MENU
)
if "%OPC%"=="3" (
    python ejercicio2_tensorflow\ejercicio2_entrenamiento.py
    pause
    goto MENU
)
if "%OPC%"=="4" (
    python ejercicio3_tinyml\generador_acelerometro.py
    python ejercicio3_tinyml\ejercicio3_tinyml.py
    pause
    goto MENU
)
if "%OPC%"=="5" (
    python ejercicio4_edge_fog\ejecutar_pruebas_edge_fog.py
    pause
    goto MENU
)
if "%OPC%"=="6" (
    echo Iniciando Servidor Fog en ventana aparte...
    start "Servidor Fog (Puerto 8096)" cmd /k "cd /d "%~dp0" && python ejercicio4_edge_fog\fog_server.py --port 8096"
    timeout /t 2 >nul
    start "" http://127.0.0.1:8096/
    start "Nodo Edge Visual" cmd /k "cd /d "%~dp0" && python ejercicio4_edge_fog\edge_visual_node.py --total-events 30 --interval 2.0"
    start "Nodo Edge Movimiento" cmd /k "cd /d "%~dp0" && python ejercicio4_edge_fog\edge_motion_node.py --total-events 20 --interval 2.5"
    echo Tablero abierto en http://127.0.0.1:8096/ y nodos Edge lanzados.
    pause
    goto MENU
)
if "%OPC%"=="7" (
    python verificar_proyecto.py
    pause
    goto MENU
)
if "%OPC%"=="0" exit /b 0
goto MENU
