"""
Prueba integral End-to-End en navegador real (Chrome headless via Selenium)
de la plataforma web SEMANA 16 - AI VISION & TINYML LAB.

Verifica:
  - Carga del servidor real uvicorn (plataforma_web/app.py)
  - Ausencia de errores criticos en consola JS
  - Navegacion e interaccion real en las 7 secciones y botones principales
  - Renderizado de graficas Plotly, tablas, predicciones y control Edge-Fog
  - Capturas reales del funcionamiento en evidencias/pruebas_pc/fase3_*.png
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By


ROOT = Path(__file__).resolve().parent.parent
EVID_PC = ROOT / "evidencias" / "pruebas_pc"
PORT = 8010
BASE_URL = f"http://127.0.0.1:{PORT}"


def wait_server_up(timeout_s: float = 25.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = requests.get(f"{BASE_URL}/api/health", timeout=0.8)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.3)
    raise TimeoutError("El servidor web de la plataforma no respondio a tiempo.")


def run_e2e_browser_tests() -> None:
    EVID_PC.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen(
        [sys.executable, str(ROOT / "plataforma_web" / "app.py"), "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    driver = None
    try:
        wait_server_up()
        print("[E2E] Servidor plataforma iniciado en", BASE_URL)

        opts = Options()
        opts.add_argument("--headless=new")
        opts.add_argument("--window-size=1440,1040")
        opts.add_argument("--disable-gpu")
        opts.add_argument("--no-sandbox")
        opts.set_capability("goog:loggingPrefs", {"browser": "ALL"})

        driver = webdriver.Chrome(options=opts)
        driver.get(BASE_URL)
        time.sleep(2.2)

        # 1. Panel Principal
        assert "SEMANA 16" in driver.title
        ov_ex = driver.find_element(By.ID, "ov-exercises").text
        assert ov_ex == "4", f"Se esperaba 4, llego {ov_ex}"
        assert len(driver.find_elements(By.CSS_SELECTOR, "#plot-overview-acc .main-svg")) > 0, "Grafica Plotly overview no renderizo"
        driver.save_screenshot(str(EVID_PC / "fase3_panel_principal.png"))
        print("[E2E] 1. Panel Principal OK")

        # 2. Ejercicio 1 - OpenCV
        driver.find_element(By.CSS_SELECTOR, '.nav-link[data-target="ej1"]').click()
        time.sleep(1.5)
        driver.find_element(By.ID, "btn-ej1-run").click()
        time.sleep(2.5)
        acc_txt = driver.find_element(By.ID, "ej1-acc-badge").text
        assert "100" in acc_txt, f"Texto inesperado Ej1: {acc_txt}"
        driver.save_screenshot(str(EVID_PC / "fase3_ej1_opencv.png"))
        print(f"[E2E] 2. Ejercicio 1 OK ({acc_txt})")

        # 3. Ejercicio 2 - TensorFlow
        driver.find_element(By.CSS_SELECTOR, '.nav-link[data-target="ej2"]').click()
        time.sleep(1.8)
        thumbs = driver.find_elements(By.CSS_SELECTOR, "#ej2-samples-gallery .thumb-cutout")
        assert len(thumbs) >= 3, "No se cargaron miniaturas de muestra Ej2"
        thumbs[0].click()
        time.sleep(1.8)
        pred_out = driver.find_element(By.ID, "ej2-predict-output").text
        assert "TFLite INT8" in pred_out and ("LIBRE" in pred_out or "OCUPADO" in pred_out or "MANTENIMIENTO" in pred_out), pred_out
        assert len(driver.find_elements(By.CSS_SELECTOR, "#plot-ej2-acc .main-svg")) > 0, "Curva Ej2 no renderizo"
        driver.save_screenshot(str(EVID_PC / "fase3_ej2_tensorflow.png"))
        print("[E2E] 3. Ejercicio 2 OK (clasificador vivo + Plotly)")

        # 4. Ejercicio 3 - TinyML (incluye prueba automatica y animacion 3D en vivo)
        driver.find_element(By.CSS_SELECTOR, '.nav-link[data-target="ej3"]').click()
        time.sleep(2.0)
        banner_txt = driver.find_element(By.ID, "sec-ej3").text
        assert "ARDUINO FÍSICO NO CONECTADO" in banner_txt, "Falta banner obligatorio de simulacion Arduino"
        driver.find_element(By.ID, "btn-ej3-auto").click()
        time.sleep(3.8)
        auto_score = driver.find_element(By.ID, "ej3-auto-score").text
        assert "Progreso automático" in auto_score or "aciertos" in auto_score.lower(), auto_score
        assert len(driver.find_elements(By.CSS_SELECTOR, "#plot-ej3-xyz .main-svg")) > 0, "Grafica XYZ Ej3 no renderizo"
        driver.save_screenshot(str(EVID_PC / "fase3_ej3_tinyml.png"))
        driver.find_element(By.ID, "btn-ej3-auto-stop").click()
        time.sleep(0.5)
        print(f"[E2E] 4. Ejercicio 3 OK (animacion 3D + prueba automatica: {auto_score.splitlines()[0]})")

        # 5. Ejercicio 4 - Edge & Fog
        driver.find_element(By.CSS_SELECTOR, '.nav-link[data-target="ej4"]').click()
        time.sleep(1.2)
        driver.find_element(By.ID, "btn-ej4-fog-start").click()
        time.sleep(2.5)
        driver.find_element(By.ID, "btn-ej4-gen-ev").click()
        time.sleep(0.55)
        driver.find_element(By.ID, "btn-ej4-dedup").click()
        time.sleep(0.65)
        fog_st = driver.find_element(By.ID, "ej4-fog-st").text
        assert "EN LÍNEA" in fog_st, f"Fog deberia estar EN LINEA, llego {fog_st}"
        assert driver.find_element(By.ID, "ej4-flow-canvas").size["width"] > 0
        driver.save_screenshot(str(EVID_PC / "fase3_ej4_edge_fog.png"))
        driver.find_element(By.ID, "btn-ej4-stop-all").click()
        time.sleep(1.2)
        print("[E2E] 5. Ejercicio 4 OK (Fog real + eventos + deduplicacion + parada)")

        # 6. Centro de Pruebas
        driver.find_element(By.CSS_SELECTOR, '.nav-link[data-target="tests"]').click()
        time.sleep(1.2)
        driver.find_element(By.CSS_SELECTOR, '.run-one-test[data-eid="ej1"]').click()
        time.sleep(3.5)
        files_badge = driver.find_element(By.ID, "files-ok-badge").text
        assert "21/21" in files_badge, f"Se esperaba 21/21 archivos, llego {files_badge}"
        driver.save_screenshot(str(EVID_PC / "fase3_centro_pruebas.png"))
        print(f"[E2E] 6. Centro de Pruebas OK ({files_badge})")

        # 7. Informes y Entregables
        driver.find_element(By.CSS_SELECTOR, '.nav-link[data-target="deliverables"]').click()
        time.sleep(1.2)
        cards = driver.find_elements(By.CSS_SELECTOR, "#deliverables-grid .panel-card")
        assert len(cards) == 10, f"Se esperaban 10 tarjetas de descarga, hubo {len(cards)}"
        driver.save_screenshot(str(EVID_PC / "fase3_entregables.png"))
        print("[E2E] 7. Informes y Entregables OK (10 descargas activas)")

        # Verificar consola JS sin errores SEVERE propios
        logs = driver.get_log("browser")
        severe = [l for l in logs if l["level"] == "SEVERE" and "favicon" not in l["message"]]
        assert not severe, f"Errores JS detectados: {severe}"
        print("[E2E] Consola del navegador limpia (0 errores JS).")
        print("=== PRUEBA INTEGRAL END-TO-END DE LA PLATAFORMA WEB APROBADA ===")
    finally:
        if driver is not None:
            driver.quit()
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


if __name__ == "__main__":
    run_e2e_browser_tests()
