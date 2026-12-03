@echo off
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
echo ============================================================================
echo   SEMANA 16 - AI VISION ^& TINYML LAB (PLATAFORMA WEB INTEGRAL)
echo ============================================================================
echo.
echo Iniciando servidor en http://127.0.0.1:8000/ ...
echo Para detener la plataforma presiona Ctrl + C en esta ventana.
echo.
start "" http://127.0.0.1:8000/
python plataforma_web\app.py --host 127.0.0.1 --port 8000
pause
